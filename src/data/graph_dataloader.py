import lmdb
import pickle
import torch
from torch_geometric.data import Dataset, Data, Batch
from torch_geometric.loader import DataLoader

class LMDBGraphDataset(Dataset):
    """
    Stores PyG graphs in LMDB. Supports appending and reading.
    """
    def __init__(self, lmdb_path, readonly=True):
        super().__init__()
        self.env = lmdb.open(lmdb_path, map_size=2**40, subdir=False, readonly=readonly, lock=not readonly)
        with self.env.begin() as txn:
            length_bytes = txn.get(b'__len__')
            self.length = pickle.loads(length_bytes) if length_bytes else 0

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        with self.env.begin() as txn:
            graph_bytes = txn.get(str(idx).encode())
            graph = pickle.loads(graph_bytes)
            return graph

    @staticmethod
    def from_graphs(graphs, lmdb_path, append=False):
        """
        Save a list of PyG Data objects to LMDB.
        If append=True, adds to existing DB.
        """
        env = lmdb.open(lmdb_path, map_size=2**40, subdir=False, lock=True)
        with env.begin(write=True) as txn:
            # Get current length if appending
            length_bytes = txn.get(b'__len__')
            start_idx = pickle.loads(length_bytes) if (append and length_bytes) else 0
            for i, graph in enumerate(graphs):
                txn.put(str(start_idx + i).encode(), pickle.dumps(graph))
            txn.put(b'__len__', pickle.dumps(start_idx + len(graphs)))
        env.close()

class LMDBGraphDataLoader(DataLoader):
    """
    PyG DataLoader for LMDBGraphDataset.
    """
    def __init__(self, dataset, batch_size=32, shuffle=True, num_workers=4, prefetch_factor=2, persistent_workers=True):
        super().__init__(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            collate_fn=self.collate_graphs
        )

    @staticmethod
    def collate_graphs(batch):
        # Use PyG's Batch.from_data_list for batching
        return Batch.from_data_list(batch)

if __name__ == "__main__":
    # Example usage

    # Create some dummy PyG graphs
    from torch_geometric.data import Data
    import torch

    graphs = []
    for i in range(10):
        x = torch.randn((5, 3))  # 5 nodes, 3 features
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        graphs.append(Data(x=x, edge_index=edge_index,id_val=i))

    lmdb_path = "example_graphs.lmdb"

    # Save graphs to LMDB
    LMDBGraphDataset.from_graphs(graphs, lmdb_path, append=False)

    # Load dataset from LMDB
    dataset = LMDBGraphDataset(lmdb_path, readonly=True)

    # Create PyG DataLoader
    loader = LMDBGraphDataLoader(dataset, batch_size=4, shuffle=True, num_workers=2)

    # Iterate over batches
    for batch in loader:
        print(batch)
        print("Batch node feature shape:", batch.x.shape)
        print("Batch edge index shape:", batch.edge_index.shape)