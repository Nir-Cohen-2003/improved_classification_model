import lmdb
import pickle
import os
import torch
import numpy as np
import polars as pl
from torch_geometric.data import Dataset, Data, Batch
from torch_geometric import EdgeIndex
from concurrent.futures import ProcessPoolExecutor
from typing import Optional, Dict


def _to_scalar(val):
    if torch.is_tensor(val):
        return val.item()
    return val


def _graph_to_numpy_dict(graph: Data) -> dict:
    """Extract raw numpy arrays and scalars from a Data object for storage."""
    energy = _to_scalar(getattr(graph, "energy", 0.0))
    spectrum_id = _to_scalar(getattr(graph, "spectrum_id", -1))
    mass = _to_scalar(getattr(graph, "mass", 0.0))
    mol_label = _to_scalar(getattr(graph, "mol_label", -1))

    # edge_attr might be empty or missing
    edge_attr_np = None
    if hasattr(graph, "edge_attr") and graph.edge_attr is not None:
        edge_attr_np = graph.edge_attr.cpu().numpy()

    raw = {
        "x": graph.x.cpu().numpy(),
        "ei": graph.edge_index.cpu().numpy(),
        "ea": edge_attr_np,
        "e": float(energy),
        "sid": int(spectrum_id),
        "m": float(mass),
    }
    # Note: mol_annotation (y) is NO LONGER stored in the graph LMDB
    if hasattr(graph, "mol_label"):
        raw["ml"] = int(mol_label)

    return raw


def _serialize_graph_to_bytes(graph: Data) -> bytes:
    return pickle.dumps(_graph_to_numpy_dict(graph))


class LMDBGraphDataset(Dataset):
    """
    Stores PyG graphs in LMDB.
    This version is annotation-free; it only stores spectral/structural data.
    """


    def __init__(self, lmdb_path: str, readonly: bool = True):
        super().__init__()
        self.lmdb_path = lmdb_path
        self.readonly = readonly
        self.env = None  # Lazily opened in each process
        self.edge_attr_dim = 0

        # Read length once and close
        tmp_env = lmdb.open(
            lmdb_path, map_size=2**40, subdir=False, readonly=readonly, lock=not readonly
        )
        with tmp_env.begin() as txn:
            length_bytes = txn.get(b"__len__")
            self.length = pickle.loads(length_bytes) if length_bytes else 0
            
            # infer edge_attr_dim
            for i in range(min(100, self.length)):
                graph_bytes = txn.get(str(i).encode())
                if graph_bytes:
                    raw = pickle.loads(graph_bytes)
                    if raw.get("ea") is not None and raw["ea"].size > 0:
                        self.edge_attr_dim = raw["ea"].shape[1]
                        break
        tmp_env.close()

    def _ensure_env(self):
        if self.env is None:
            self.env = lmdb.open(
                self.lmdb_path,
                map_size=2**40,
                subdir=False,
                readonly=self.readonly,
                lock=not self.readonly,
            )

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        self._ensure_env()
        with self.env.begin() as txn:
            graph_bytes = txn.get(str(idx).encode())
            if graph_bytes is None:
                raise IndexError(
                    f"Index {idx} out of range for LMDB dataset of length {self.length}"
                )

            raw = pickle.loads(graph_bytes)

            # Reconstruct Data object
            x = torch.from_numpy(raw["x"])
            edge_index = EdgeIndex(torch.from_numpy(raw["ei"]))
            if raw.get("ea") is not None:
                edge_attr = torch.from_numpy(raw["ea"])
            else:
                edge_attr = torch.empty((edge_index.shape[1], self.edge_attr_dim), dtype=torch.float32)

            g = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                energy=torch.tensor(raw["e"], dtype=torch.float32),
                spectrum_id=torch.tensor(raw["sid"], dtype=torch.int64),
                mass=torch.tensor(raw["m"], dtype=torch.float32),
            )

            if "ml" in raw:
                g.mol_label = torch.tensor(raw["ml"], dtype=torch.int64)

            return g

    def __getstate__(self):
        # Remove environment handle for pickling (needed for DataLoader workers)
        state = self.__dict__.copy()
        state["env"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.env = None

    @staticmethod
    def from_graphs(graphs, lmdb_path, append=False):
        """Save a list of PyG Data objects to LMDB."""
        num_graphs = len(graphs)
        SERIALIZE_PARALLEL_THRESHOLD = 500

        if num_graphs > SERIALIZE_PARALLEL_THRESHOLD:
            max_workers = min(os.cpu_count() or 4, 8)
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                serialized = list(executor.map(_serialize_graph_to_bytes, graphs))
        else:
            serialized = [_serialize_graph_to_bytes(g) for g in graphs]

        env = lmdb.open(lmdb_path, map_size=2**40, subdir=False, lock=True)
        with env.begin(write=True) as txn:
            length_bytes = txn.get(b"__len__")
            start_idx = pickle.loads(length_bytes) if (append and length_bytes) else 0

            for i, graph_bytes in enumerate(serialized):
                txn.put(str(start_idx + i).encode(), graph_bytes)

            txn.put(b"__len__", pickle.dumps(start_idx + num_graphs))
        env.close()


class AnnotatedLMDBGraphDataset(Dataset):
    """
    Wrapper that injects molecular annotations into graphs at load time.
    Uses spectrum_id for robust joining between graph data and parquet annotations.
    """

    def __init__(
        self,
        lmdb_dataset: LMDBGraphDataset,
        annotation_df: pl.DataFrame,
        train_annotation: str,
        possible_targets_df: Optional[pl.DataFrame] = None,
    ):
        super().__init__()
        self.lmdb_dataset = lmdb_dataset
        self.train_annotation = train_annotation

        from .mol_annotation import annotation_column_name

        col_name = annotation_column_name(train_annotation)

        # Build lookup: spectrum_id -> annotation vector
        print(f"[AnnotatedLMDBGraphDataset] Building lookup for {col_name}...")
        self._lookup = {
            int(sid): np.array(ann, dtype=np.float32)
            for sid, ann in zip(
                annotation_df["spectrum_id"].to_list(),
                annotation_df[col_name].to_list(),
            )
        }

        # Build lookup for possible_targets if available
        self._possible_targets_lookup = None
        if (
            possible_targets_df is not None
            and "possible_targets" in possible_targets_df.columns
        ):
            print("[AnnotatedLMDBGraphDataset] Building lookup for possible_targets...")
            self._possible_targets_lookup = {
                int(sid): np.array(pt, dtype=np.float32)
                for sid, pt in zip(
                    possible_targets_df["spectrum_id"].to_list(),
                    possible_targets_df["possible_targets"].to_list(),
                )
            }

        print(
            f"[AnnotatedLMDBGraphDataset] Initialized with {len(self._lookup)} annotations."
        )

    def __len__(self):
        return len(self.lmdb_dataset)

    def __getitem__(self, idx):
        g = self.lmdb_dataset[idx]
        sid = int(g.spectrum_id.item())

        # Inject target y
        if sid in self._lookup:
            g.y = torch.from_numpy(self._lookup[sid]).float().unsqueeze(0)
        else:
            # Fallback for missing annotations (should not happen in clean runs)
            # Find a representative dim from the lookup
            first_val = next(iter(self._lookup.values()))
            g.y = torch.zeros((1, len(first_val)), dtype=torch.float32)

        # Inject possible_targets if available
        if self._possible_targets_lookup and sid in self._possible_targets_lookup:
            g.possible_targets = (
                torch.from_numpy(self._possible_targets_lookup[sid])
                .float()
                .unsqueeze(0)
            )

        return g



if __name__ == "__main__":
    # Example usage

    # Create some dummy PyG graphs
    import torch
    from torch_geometric.loader import DataLoader


    graphs = []
    for i in range(10):
        x = torch.randn((5, 3))  # 5 nodes, 3 features
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        edge_attr = torch.randn((4, 2))  # 4 edges, 2 features
        graphs.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr, id_val=i))

    lmdb_path = "example_graphs.lmdb"

    # Save graphs to LMDB
    LMDBGraphDataset.from_graphs(graphs, lmdb_path, append=False)

    # Load dataset from LMDB
    dataset = LMDBGraphDataset(lmdb_path, readonly=True)

    # Create PyG DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=2)

    # Iterate over batches
    for batch in loader:
        print(batch)
        print("Batch node feature shape:", batch.x.shape)
        print("Batch edge index shape:", batch.edge_index.shape)
