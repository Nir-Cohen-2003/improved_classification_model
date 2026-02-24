import lmdb
import pickle
import os
import torch
from torch_geometric.data import Dataset, Data, Batch
from torch_geometric import EdgeIndex
from concurrent.futures import ProcessPoolExecutor


def _to_scalar(val):
    if torch.is_tensor(val):
        return val.item()
    return val


def _graph_to_numpy_dict(graph: Data) -> dict:
    edge_attr = getattr(graph, "edge_attr", None)
    edge_attr_np = None
    if edge_attr is not None:
        edge_attr_np = edge_attr.cpu().numpy()

    raw = {
        "x": graph.x.cpu().numpy(),
        "ei": graph.edge_index.cpu().numpy(),
        "ea": edge_attr_np,
        "e": float(_to_scalar(graph.energy)),
        "sid": int(_to_scalar(graph.spectrum_id)),
        "m": float(_to_scalar(graph.mass)),
    }

    if hasattr(graph, "y"):
        raw["y"] = graph.y.cpu().numpy()
    if hasattr(graph, "mol_label"):
        raw["ml"] = int(_to_scalar(graph.mol_label))
    if hasattr(graph, "possible_targets"):
        raw["pt"] = graph.possible_targets.cpu().numpy()

    return raw


def _serialize_graph_to_bytes(graph: Data) -> bytes:
    return pickle.dumps(_graph_to_numpy_dict(graph))


class LMDBGraphDataset(Dataset):
    """
    Stores PyG graphs in LMDB. Opens LMDB environment lazily per process to avoid
    inheriting C-level handles across multiprocessing forks (common cause of segfaults).

    Graphs are stored in LMDB as dictionaries of numpy arrays and scalars, then
    reconstructed into torch_geometric.data.Data at load time. This avoids the
    large pickle overhead of serializing Data objects directly.
    """
    def __init__(self, lmdb_path, readonly=True, possible_targets_path: str | None = None):
        super().__init__()
        # keep path/flags for lazy open; do NOT keep env handle across process boundaries
        self.lmdb_path = lmdb_path
        self.readonly = readonly
        self.env = None  # will be opened lazily in the current process
        self.possible_targets_path = possible_targets_path
        self.pt_array = None
        if self.possible_targets_path is not None:
            import numpy as np
            self.pt_array = np.load(self.possible_targets_path, mmap_mode='r')
        
        # read length once (open temporary env and close immediately)
        tmp_env = lmdb.open(lmdb_path, map_size=2**40, subdir=False, readonly=readonly, lock=not readonly)
        with tmp_env.begin() as txn:
            length_bytes = txn.get(b'__len__')
            self.length = pickle.loads(length_bytes) if length_bytes else 0
        tmp_env.close()

    def _ensure_env(self):
        if self.env is None:
            # open env for the current process / worker
            self.env = lmdb.open(self.lmdb_path, map_size=2**40, subdir=False, readonly=self.readonly, lock=not self.readonly)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # ensure env is opened in this process (worker or main)
        self._ensure_env()
        with self.env.begin() as txn:
            graph_bytes = txn.get(str(idx).encode())
            if graph_bytes is None:
                raise IndexError(f"Index {idx} out of range for LMDB dataset of length {self.length}")
            raw = pickle.loads(graph_bytes)
            x = torch.from_numpy(raw["x"])
            edge_index = EdgeIndex(torch.from_numpy(raw["ei"]))
            edge_attr_np = raw.get("ea")
            if edge_attr_np is not None:
                edge_attr = torch.from_numpy(edge_attr_np)
            else:
                edge_attr = torch.empty((edge_index.shape[1], 0), dtype=torch.float32)

            g = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                energy=torch.tensor(raw["e"], dtype=x.dtype),
                mass=torch.tensor(raw["m"], dtype=x.dtype),
                spectrum_id=torch.tensor(raw["sid"], dtype=torch.int64),
            )

            if "y" in raw:
                g.y = torch.from_numpy(raw["y"])
            if "ml" in raw:
                g.mol_label = torch.tensor(raw["ml"], dtype=torch.int64)
            if "pt" in raw:
                g.possible_targets = torch.from_numpy(raw["pt"])
            elif self.pt_array is not None:
                g.possible_targets = torch.from_numpy(self.pt_array[idx])

            return g

    def __getstate__(self):
        """
        Remove non-picklable / process-local handles when the dataset is pickled
        (e.g. when DataLoader spawns worker processes). Workers will reopen env.
        """
        state = self.__dict__.copy()
        state["env"] = None
        state["pt_array"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.env = None
        self.pt_array = None
        if self.possible_targets_path is not None:
            import numpy as np
            self.pt_array = np.load(self.possible_targets_path, mmap_mode='r')

    @staticmethod
    def from_graphs(graphs, lmdb_path, append=False):
        """
        Save a list of PyG Data objects to LMDB.
        If append=True, adds to existing DB.

        Graphs are converted to dictionaries of numpy arrays and scalars before
        pickling, which is significantly faster and smaller than pickling Data
        objects directly.

        For batches > 500 graphs, pickle serialization is parallelized across
        multiple processes. The LMDB write itself remains sequential (single
        write transaction) but is fast since it's just byte copies.
        """
        num_graphs = len(graphs)

        # Parallel pickle serialization for large batches
        SERIALIZE_PARALLEL_THRESHOLD = 500
        if num_graphs > SERIALIZE_PARALLEL_THRESHOLD:
            max_workers = min(os.cpu_count() or 4, 8)
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                serialized = list(executor.map(_serialize_graph_to_bytes, graphs))
        else:
            serialized = [_serialize_graph_to_bytes(g) for g in graphs]

        # Sequential LMDB write (single write transaction — fast byte copies)
        env = lmdb.open(lmdb_path, map_size=2**40, subdir=False, lock=True)
        with env.begin(write=True) as txn:
            # Get current length if appending
            length_bytes = txn.get(b'__len__')
            start_idx = pickle.loads(length_bytes) if (append and length_bytes) else 0
            for i, graph_bytes in enumerate(serialized):
                txn.put(str(start_idx + i).encode(), graph_bytes)
            txn.put(b'__len__', pickle.dumps(start_idx + num_graphs))
        env.close()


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
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)

    # Iterate over batches
    for batch in loader:
        print(batch)
        print("Batch node feature shape:", batch.x.shape)
        print("Batch edge index shape:", batch.edge_index.shape)
