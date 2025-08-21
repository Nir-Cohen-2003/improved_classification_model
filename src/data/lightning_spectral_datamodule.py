import polars as pl
import lightning as pl_lightning
from torch_geometric.data import Dataset, Batch
from torch_geometric.loader import DataLoader as PyGDataLoader
from pathlib import Path
import rdkit.Chem as Chem
import numpy as np
from typing import Optional, Callable, Literal
from .graph_dataloader import LMDBGraphDataset
from .data_preprocessing import prepare_spectral_library
from .mol_annotation import is_amphetamine_polars
from .dataset_splitting import split_by_given_column_balanced_positives
from .graph_building.graph_builder import get_graphs
from time import perf_counter
import os
import gc
import hashlib
import json
import uuid
import torch


DEBUG = False
if DEBUG:
    print("[SpectralLightningDataModule] Debug mode is ON, and we will run a shortened version, so DON'T use this in production. Verbose logging enabled.")
class SpectralLightningDataModule(pl_lightning.LightningDataModule):
    def __init__(
        self,
        spectral_library_path: str|Path,
        pubchem_path: str|Path,
        data_config,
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
        self.split_column = "base_inchikey"
        self.test_fraction = test_fraction
        self.val_fraction = val_fraction
        self.batch_size = batch_size
        # treat provided lmdb_dir as base runs directory
        self._base_lmdb_dir = Path(lmdb_dir)
        self.classification_method = classification_method
        self.force_rebuild = force_rebuild

        # choose or create run directory (uuid'd) based on args fingerprint
        self._select_or_create_run_dir()

        # worker / batch sizing will be computed automatically at runtime based on data size and CPUs
        # (do not rely on fixed settings in constructor)
        self.lmdb_paths = {
            "train": self.lmdb_dir / "train.lmdb",
            "val": self.lmdb_dir / "val.lmdb",
            "test": self.lmdb_dir / "test.lmdb",
        }
        self.datasets = {}

        print(f"[SpectralLightningDataModule] __init__ completed — split_column={self.split_column}, "
              f"batch_size={self.batch_size}, lmdb_dir={self.lmdb_dir}, force_rebuild={self.force_rebuild}")

    # new helper: fingerprint args and pick/create a run directory
    def _select_or_create_run_dir(self):
        self._base_lmdb_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "spectral_library_path": str(self.spectral_library_path.resolve()),
            "pubchem_path": str(self.pubchem_path.resolve()),
            "data_config": self.data_config,
            "test_fraction": self.test_fraction,
            "val_fraction": self.val_fraction,
            "batch_size": self.batch_size,
            "classification_method": self.classification_method,
        }
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]

        if not self.force_rebuild:
            # search for an existing run directory that starts with the fingerprint
            for child in self._base_lmdb_dir.iterdir():
                if child.is_dir() and child.name.startswith(fingerprint + "_"):
                    self.lmdb_dir = child
                    print(f"[SpectralLightningDataModule] Reusing existing run directory: {self.lmdb_dir}")
                    return

        # create a new run directory with a uuid suffix
        new_dir = self._base_lmdb_dir / f"{fingerprint}_{uuid.uuid4().hex[:8]}"
        new_dir.mkdir(parents=True, exist_ok=True)
        self.lmdb_dir = new_dir
        print(f"[SpectralLightningDataModule] Created new run directory: {self.lmdb_dir}")

    # helper to robustly extract class index from a label-like object
    def _class_idx_from_y(self, y) -> Optional[int]:
        try:
            # torch tensors
            if hasattr(y, "dim") and getattr(y, "dim")() > 0:
                if y.dim() == 1:
                    if y.numel() > 1:
                        return int(torch.argmax(y).item())
                    return int(y.view(-1).long().item())
                else:
                    return int(torch.argmax(y, dim=-1).item())

            # numpy / lists / scalars
            arr = np.array(y)
            if arr.ndim == 0:
                return int(arr)
            if arr.ndim == 1:
                return int(np.argmax(arr))
            return int(np.argmax(arr, axis=-1))
        except Exception:
            try:
                return int(y.item()) if hasattr(y, "item") else int(y)
            except Exception:
                return None

    def prepare_data(self):
        t0 = perf_counter()
        print("[SpectralLightningDataModule] prepare_data: START")
        self.lmdb_dir.mkdir(exist_ok=True, parents=True)
        if all(p.exists() and not self.force_rebuild for p in self.lmdb_paths.values()):
            print("[SpectralLightningDataModule] prepare_data: LMDB files already exist, skipping graph generation.")
            elapsed = perf_counter() - t0
            print(f"[SpectralLightningDataModule] prepare_data: END (skipped) — took {elapsed:.3f}s")
            return

        print("[SpectralLightningDataModule] prepare_data: Loading and preparing spectral library...")
        t_prep = perf_counter()
        df = pl.read_parquet(self.spectral_library_path)

        if DEBUG:
            df = df.head(100000)  # Limit to 1000 rows for debugging
            print(f"[SpectralLightningDataModule] prepare_data: Debug mode ON, using only {df.height} rows for testing.")
        df = prepare_spectral_library(spectral_library=df,pubchem=pl.scan_parquet(self.pubchem_path))
        prep_elapsed = perf_counter() - t_prep
        print(f"[SpectralLightningDataModule] prepare_data: Spectral library prepared (rows={len(df)}) — took {prep_elapsed:.3f}s")

        df = self.add_annotation(df)
        #here save the dataframe as parquet
        df.write_parquet(self.lmdb_dir / "full_dataset.parquet")
        print("[SpectralLightningDataModule] prepare_data: Splitting data...")
        train_df, val_df, test_df = split_by_given_column_balanced_positives(
            df, column=self.split_column, test_fraction=self.test_fraction, validate_fraction=self.val_fraction
        )
        #here save the dataframes as parquet
        train_df.write_parquet(self.lmdb_dir / "train.parquet")
        val_df.write_parquet(self.lmdb_dir / "val.parquet")
        test_df.write_parquet(self.lmdb_dir / "test.parquet")

        print("[SpectralLightningDataModule] prepare_data: Building graphs and saving to LMDB (batched)...")

        # Helper to submit get_graphs tasks in a controlled window and write results as they complete.
        def process_split_batched(split_name: str, split_df: pl.DataFrame):
            num_rows = len(split_df)
            if num_rows == 0:
                print(f"[SpectralLightningDataModule] prepare_data: split='{split_name}' is empty, skipping.")
                return

            # fixed large batch size as requested
            batch_size = min(200_000, num_rows)
            print(f"[SpectralLightningDataModule] prepare_data: Building graphs for split='{split_name}' (rows={num_rows}) "
                  f"seq_batch_size={batch_size}")

            path_str = str(self.lmdb_paths[split_name])
            first_write = True

            # accumulate label counts across batches so we can save metadata and avoid rescanning LMDB
            counts = {}
            total = 0

            start_idx = 0
            while start_idx < num_rows:
                end = min(start_idx + batch_size, num_rows)
                batch = split_df.slice(start_idx, end - start_idx)
                try:
                    graphs = get_graphs(batch, self.data_config, False)
                except Exception as exc:
                    print(f"[SpectralLightningDataModule] prepare_data: Error building graphs for "
                          f"split={split_name} batch_start={start_idx}: {exc}")
                    raise

                # update counts from returned graphs
                for g in graphs:
                    y = None
                    for attr in ("y", "label", "labels", "target"):
                        if hasattr(g, attr):
                            y = getattr(g, attr)
                            break
                    if y is None:
                        continue
                    class_idx = self._class_idx_from_y(y)
                    if class_idx is None:
                        continue
                    counts[class_idx] = counts.get(class_idx, 0) + 1
                    total += 1

                # write this batch to LMDB (append after the first write)
                LMDBGraphDataset.from_graphs(graphs, path_str, append=not first_write)
                print(f"[SpectralLightningDataModule] prepare_data: split='{split_name}' "
                      f"wrote {len(graphs)} graphs (batch_start={start_idx}) to {path_str}")
                first_write = False

                # free memory for graphs and batch
                try:
                    del graphs
                except Exception:
                    pass
                try:
                    del batch
                except Exception:
                    pass
                gc.collect()

                start_idx = end

            print(f"[SpectralLightningDataModule] prepare_data: Finished writing split='{split_name}'")

            # write metadata for this split (counts, totals, computed positive/negative)
            meta = {"counts": counts, "total": total}
            if total > 0:
                max_idx = max(counts.keys())
                num_classes = max_idx + 1
                neg_idx = num_classes - 1
                neg_count = counts.get(neg_idx, 0)
                pos_count = total - neg_count
                meta.update({"num_classes": num_classes, "neg_idx": neg_idx, "neg_count": neg_count, "pos_count": pos_count})
            meta_path = self.lmdb_dir / f"{split_name}_meta.json"
            try:
                with open(meta_path, "w") as fh:
                    json.dump(meta, fh)
                print(f"[SpectralLightningDataModule] prepare_data: Wrote metadata for split='{split_name}' to {meta_path}")
            except Exception as exc:
                print(f"[SpectralLightningDataModule] prepare_data: Warning writing metadata for split='{split_name}': {exc}")

        for split, split_df in zip(["train", "val", "test"], [train_df, val_df, test_df]):
            process_split_batched(split, split_df)

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] prepare_data: END — took {elapsed:.3f}s")

    def setup(self, stage=None):
        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] setup: START (stage={stage})")
        for split in ["train", "val", "test"]:
            print(f"[SpectralLightningDataModule] setup: Loading LMDB dataset for split='{split}' from {self.lmdb_paths[split]}")
            self.datasets[split] = LMDBGraphDataset(str(self.lmdb_paths[split]), readonly=True)

            # try to load precomputed metadata (written during prepare_data) to avoid scanning LMDB
            meta_path = self.lmdb_dir / f"{split}_meta.json"
            meta_loaded = False
            if meta_path.exists():
                try:
                    with open(meta_path, "r") as fh:
                        meta = json.load(fh)
                    total = meta.get("total", 0)
                    pos = meta.get("pos_count")
                    neg = meta.get("neg_count")
                    if pos is None or neg is None:
                        # fallback to compute pos/neg from counts if available
                        counts = meta.get("counts", {})
                        if counts:
                            max_idx = max(int(k) for k in counts.keys())
                            num_classes = max_idx + 1
                            neg_idx = num_classes - 1
                            # counts keys might be strings or ints
                            neg = counts.get(str(neg_idx), counts.get(neg_idx, 0))
                            pos = total - neg
                    if total == 0:
                        print(f"[SpectralLightningDataModule] setup: split='{split}' - no labeled examples found (metadata).")
                    else:
                        print(f"[SpectralLightningDataModule] setup: split='{split}' total={total} positives={pos} negatives={neg} (loaded from metadata)")
                    meta_loaded = True
                except Exception as exc:
                    print(f"[SpectralLightningDataModule] setup: Warning reading metadata for split='{split}': {exc} — falling back to scanning dataset.")
                    meta_loaded = False

            # fallback: if metadata is absent or failed to load, scan dataset (slow)
            if not meta_loaded:
                try:
                    counts = {}
                    max_idx = -1
                    total = 0
                    ds = self.datasets[split]
                    for i in range(len(ds)):
                        item = ds[i]
                        y = None
                        for attr in ("y", "label", "labels", "target"):
                            if hasattr(item, attr):
                                y = getattr(item, attr)
                                break
                        if y is None:
                            continue
                        class_idx = self._class_idx_from_y(y)
                        if class_idx is None:
                            continue
                        counts[class_idx] = counts.get(class_idx, 0) + 1
                        max_idx = max(max_idx, class_idx)
                        total += 1

                    if total == 0:
                        print(f"[SpectralLightningDataModule] setup: split='{split}' - no labeled examples found.")
                    else:
                        num_classes = max_idx + 1
                        neg_idx = num_classes - 1
                        neg_count = counts.get(neg_idx, 0)
                        pos_count = total - neg_count
                        print(f"[SpectralLightningDataModule] setup: split='{split}' total={total} positives={pos_count} negatives={neg_count} (neg_idx={neg_idx})")
                except Exception as exc:
                    print(f"[SpectralLightningDataModule] setup: Warning counting labels for split='{split}': {exc}")
        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] setup: END — took {elapsed:.3f}s")

    def train_dataloader(self, batch_size=None):
        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] train_dataloader: requested batch_size={batch_size or self.batch_size}")
        # enable shuffling for training
        dl = PyGDataLoader(
            self.datasets["train"],
            batch_size=batch_size or self.batch_size,
            shuffle=True,
            num_workers=4,  # use >0 after confirming worker-safety
            prefetch_factor=4,  # prefetch batches to speed up training
            collate_fn=Batch.from_data_list,
            persistent_workers=True,
        )
        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] train_dataloader: returning dataloader — took {elapsed:.3f}s")
        return dl

    def val_dataloader(self, batch_size=None):
        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] val_dataloader: requested batch_size={batch_size or self.batch_size}")
        # do NOT shuffle validation dataloader (recommended)
        dl = PyGDataLoader(
            self.datasets["val"],
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            num_workers=2,
            prefetch_factor=4,
            collate_fn=Batch.from_data_list,
            persistent_workers=True,
        )
        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] val_dataloader: returning dataloader — took {elapsed:.3f}s")
        return dl

    def test_dataloader(self, batch_size=None):
        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] test_dataloader: requested batch_size={batch_size or self.batch_size}")
        # do NOT shuffle test dataloader (recommended)
        dl = PyGDataLoader(
            self.datasets["test"],
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            num_workers=2,
            prefetch_factor=4,
            collate_fn=Batch.from_data_list,
            persistent_workers=True,
        )
        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] test_dataloader: returning dataloader — took {elapsed:.3f}s")
        return dl

    def add_annotation(self, df: pl.DataFrame) -> pl.DataFrame:
        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] add_annotation: START (method={self.classification_method})")
        match self.classification_method:
            case "amphetamine":
                df = df.with_columns(
                    pl.col('SMILES').map_batches(
                        function=is_amphetamine_polars,
                        return_dtype=pl.Array(inner=pl.Float32, shape=(2,)),
                        is_elementwise=True
                    ).over(pl.col('SMILES')).alias('mol_annotation')
                )
                print("[SpectralLightningDataModule] add_annotation: Applied 'amphetamine' annotation")
            case _:
                raise ValueError(f"Unknown classification method: {self.classification_method}")

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] add_annotation: END — took {elapsed:.3f}s")
        return df
