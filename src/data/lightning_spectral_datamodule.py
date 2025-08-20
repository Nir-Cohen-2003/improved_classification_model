import polars as pl
import pytorch_lightning as pl_lightning
from torch_geometric.data import Dataset
from pathlib import Path
from typing import Optional, Callable
from src.data.graph_dataloader import LMDBGraphDataset, LMDBGraphDataLoader
from src.data.graph_builder import get_graphs
from src.data.data_preprocessing import prepare_NIST, split_by_given_column

class SpectralLightningDataModule(pl_lightning.LightningDataModule):
    def __init__(
        self,
        spectral_library_path: str,
        data_config,
        graph_config,
        split_column: str = "base_InChIKey",
        test_fraction: float = 0.1,
        val_fraction: float = 0.1,
        batch_size: int = 32,
        lmdb_dir: str = "data/lmdb_splits",
        classification_fn: Optional[Callable] = None,
        force_rebuild: bool = False,
    ):
        super().__init__()
        self.spectral_library_path = Path(spectral_library_path)
        self.data_config = data_config
        self.graph_config = graph_config
        self.split_column = split_column
        self.test_fraction = test_fraction
        self.val_fraction = val_fraction
        self.batch_size = batch_size
        self.lmdb_dir = Path(lmdb_dir)
        self.classification_fn = classification_fn or self.default_classification
        self.force_rebuild = force_rebuild

        self.lmdb_paths = {
            "train": self.lmdb_dir / "train.lmdb",
            "val": self.lmdb_dir / "val.lmdb",
            "test": self.lmdb_dir / "test.lmdb",
        }
        self.datasets = {}

    def prepare_data(self):
        self.lmdb_dir.mkdir(exist_ok=True, parents=True)
        if all(p.exists() and not self.force_rebuild for p in self.lmdb_paths.values()):
            print("LMDB files already exist, skipping graph generation.")
            return

        print("Loading and preparing spectral library...")
        df = pl.read_parquet(self.spectral_library_path)
        df = prepare_NIST(df)
        df = self.add_classification(df)

        print("Splitting data...")
        train_df, val_df, test_df = split_by_given_column(
            df, column=self.split_column, test_fraction=self.test_fraction, validate_fraction=self.val_fraction
        )

        print("Building graphs and saving to LMDB...")
        for split, split_df in zip(["train", "val", "test"], [train_df, val_df, test_df]):
            graphs = get_graphs(split_df, self.graph_config, inference=False)
            LMDBGraphDataset.from_graphs(graphs, str(self.lmdb_paths[split]), append=False)
            print(f"Saved {len(graphs)} graphs to {self.lmdb_paths[split]}")

    def setup(self, stage=None):
        for split in ["train", "val", "test"]:
            self.datasets[split] = LMDBGraphDataset(str(self.lmdb_paths[split]), readonly=True)

    def train_dataloader(self, batch_size=None):
        return LMDBGraphDataLoader(self.datasets["train"], batch_size=batch_size or self.batch_size)

    def val_dataloader(self, batch_size=None):
        return LMDBGraphDataLoader(self.datasets["val"], batch_size=batch_size or self.batch_size)

    def test_dataloader(self, batch_size=None):
        return LMDBGraphDataLoader(self.datasets["test"], batch_size=batch_size or self.batch_size)

    def add_classification(self, df: pl.DataFrame) -> pl.DataFrame:
        # Example: binary classification for is_maphetamine
        def classify(row):
            # Replace with your logic
            return [1, 0] if "amphetamine" in row["CanonicalSMILES"] else [0, 1]
        df = df.with_columns(
            pl.col("CanonicalSMILES").map_batches(classify).alias("classification_vector")
        )
        return df

    @staticmethod
    def default_classification(row):
        # Example: binary vector, extend for multi-class
        return [1, 0] if "amphetamine" in row["CanonicalSMILES"] else [0, 1]

# Usage example:
# from src.config import DataConfig, ModelConfig
# dm = SpectralLightningDataModule(
#     spectral_library_path="data/NIST_with_CID_mock.parquet",
#     data_config=DataConfig(),
#     graph_config=ModelConfig(),
#     batch_size=32,
# )
# dm.prepare_data()
# dm.setup()
# train_loader = dm.train_dataloader(batch_size=64)