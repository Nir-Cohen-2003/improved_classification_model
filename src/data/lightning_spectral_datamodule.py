import polars as pl
import lightning as pl_lightning
from torch_geometric.data import Dataset
from pathlib import Path
import rdkit.Chem as Chem
import numpy as np
from typing import Optional, Callable, Literal
from .graph_dataloader import LMDBGraphDataset, LMDBGraphDataLoader
from .data_preprocessing import prepare_spectral_library
from .mol_annotation import is_amphetamine_polars
from .dataset_splitting import split_by_given_column
from .graph_building.graph_builder import get_graphs
class SpectralLightningDataModule(pl_lightning.LightningDataModule):
    def __init__(
        self,
        spectral_library_path: str|Path,
        pubchem_path: str|Path,
        data_config,
        graph_config,
        split_column: str = "base_inchikey",
        test_fraction: float = 0.1,
        val_fraction: float = 0.1,
        batch_size: int = 32,
        lmdb_dir: str = "data/lmdb_splits",
        classification_method: Literal["amphetamine"] = "amphetamine",
        force_rebuild: bool = False,
    ):
        super().__init__()
        self.spectral_library_path = Path(spectral_library_path)
        self.pubchem_path = Path(pubchem_path)
        self.data_config = data_config
        self.graph_config = graph_config
        self.split_column = split_column
        self.test_fraction = test_fraction
        self.val_fraction = val_fraction
        self.batch_size = batch_size
        self.lmdb_dir = Path(lmdb_dir)
        self.classification_method = classification_method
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
        df = prepare_spectral_library(spectral_library=df,pubchem=pl.scan_parquet(self.pubchem_path))
        df = self.add_annotation(df)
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

    def add_annotation(self, df: pl.DataFrame) -> pl.DataFrame:
        match self.classification_method:
            case "amphetamine":
                df = df.with_columns(pl.col('SMILES').map_batches(function=is_amphetamine_polars, return_dtype=pl.Array(inner=pl.Float32, shape=(2,)), is_elementwise=True).alias('mol_annotation'))
            case _:
                raise ValueError(f"Unknown classification method: {self.classification_method}")

        return df
