import lmdb
import pickle
import os
import torch
from torch_geometric.data import Dataset, Data, Batch
from torch_geometric import EdgeIndex
from concurrent.futures import ProcessPoolExecutor


class LMDBGraphDataset(Dataset):
    """
    Stores PyG graphs in LMDB. Opens LMDB environment lazily per process to avoid
    inheriting C-level handles across multiprocessing forks (common cause of segfaults).

    Edge indices are stored as plain torch.Tensor in LMDB and wrapped in EdgeIndex
    at load time. This avoids pickle roundtrip issues with EdgeIndex (a torch.Tensor
    subclass) across torch 2.7 + PyG 2.6.
    """
    def __init__(self, lmdb_path, readonly=True):
        super().__init__()
        # keep path/flags for lazy open; do NOT keep env handle across process boundaries
        self.lmdb_path = lmdb_path
        self.readonly = readonly
        self.env = None  # will be opened lazily in the current process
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
            graph = pickle.loads(graph_bytes)
            # Wrap edge_index in EdgeIndex at load time.
            # Graphs are stored with plain torch.Tensor edge indices to avoid
            # pickle issues with the EdgeIndex tensor subclass.
            graph.edge_index = EdgeIndex(graph.edge_index)
            return graph

    def __getstate__(self):
        """
        Remove non-picklable / process-local handles when the dataset is pickled
        (e.g. when DataLoader spawns worker processes). Workers will reopen env.
        """
        state = self.__dict__.copy()
        state["env"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.env = None

    @staticmethod
    def from_graphs(graphs, lmdb_path, append=False):
        """
        Save a list of PyG Data objects to LMDB.
        If append=True, adds to existing DB.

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
                serialized = list(executor.map(pickle.dumps, graphs))
        else:
            serialized = [pickle.dumps(g) for g in graphs]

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
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=2)

    # Iterate over batches
    for batch in loader:
        print(batch)
        print("Batch node feature shape:", batch.x.shape)
        print("Batch edge index shape:", batch.edge_index.shape)
