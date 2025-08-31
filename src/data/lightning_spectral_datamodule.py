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

        # store per-split metadata loaded during setup (so trainers can reuse without rescanning)
        self.split_meta: dict = {}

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

        # --- NEW: compute featurizer metadata from prepared dataframe ---
        
            

        featurizer_meta = self.compute_featurizer_meta(df, self.data_config.formula_length)
        # save global featurizer metadata
        with open(self.lmdb_dir / "featurizer_meta.json", "w") as fh:
            json.dump(featurizer_meta, fh)
        print(f"[SpectralLightningDataModule] prepare_data: Wrote featurizer metadata to {self.lmdb_dir / 'featurizer_meta.json'}")
        

        df = self.add_annotation(df)
        # Restrict negative-class examples to the numeric bounds observed in positive-class examples.
        # This keeps negatives only if their precursor formula vectors and DBE lie within the min/max
        # ranges computed from positive-class rows.
        df = self.restrict_negatives_to_positive_bounds(df)
        #now print the size of the df after
        print(f"[SpectralLightningDataModule] prepare_data: Size of full dataset after restricting negative class to the formula bound of the positive class: {df.shape}")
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
        # load featurizer metadata if present
        self.featurizer_meta = None
        meta_path = self.lmdb_dir / "featurizer_meta.json"
        with open(meta_path, "r") as fh:
            self.featurizer_meta = json.load(fh)
        print(f"[SpectralLightningDataModule] setup: Loaded featurizer metadata from {meta_path}")
            

        for split in ["train", "val", "test"]:
            print(f"[SpectralLightningDataModule] setup: Loading LMDB dataset for split='{split}' from {self.lmdb_paths[split]}")
            self.datasets[split] = LMDBGraphDataset(str(self.lmdb_paths[split]), readonly=True)

            # try to load precomputed metadata (written during prepare_data) to avoid scanning LMDB
            meta_path = self.lmdb_dir / f"{split}_meta.json"
            meta_loaded = False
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
            # store loaded metadata for external consumers (trainer, etc.)
            self.split_meta[split] = meta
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

    def restrict_negatives_to_positive_bounds(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Compute per-position min/max of 'Formula_array' and min/max 'DBE' across positive-class rows,
        then filter the negative-class rows to only those whose Formula_array (per-position) and DBE
        fall within those positive-class bounds. Returns a new dataframe containing all positive rows
        plus the filtered negative rows.
        """
        t0 = perf_counter()
        print("[SpectralLightningDataModule] restrict_negatives_to_positive_bounds: START")

        pos_class = df.filter(pl.col("mol_annotation").arr.get(index=-1) == 0.0)
        max_formula = pos_class.select(pl.col("Formula_array")).to_series().to_numpy().max(axis=0)
        min_formula = pos_class.select(pl.col("Formula_array")).to_series().to_numpy().min(axis=0)
        max_dbe = pos_class.select(pl.col("DBE").max()).item(row=0,column=0)
        min_dbe = pos_class.select(pl.col("DBE").min()).item(row=0,column=0)

        df = df.filter(
            pl.col("Formula_array").map_batches(lambda arrs: self.is_in_bounds(arrs, min_formula, max_formula), return_dtype=pl.Boolean, is_elementwise=True).alias("in_bounds_formula"),
            pl.col("DBE").ge(min_dbe),
            pl.col("DBE").le(max_dbe)
        )
        return df

    @staticmethod
    def is_in_bounds(formula_arrays, min_arr, max_arr):
        is_in_bounds = np.empty(len(formula_arrays), dtype=bool)
        formula_arrays = np.array(formula_arrays)
        for i in range(len(formula_arrays)):
            if np.all(np.greater_equal(formula_arrays[i],min_arr))  and np.all(np.greater_equal(max_arr,formula_arrays[i])):
                is_in_bounds[i] = True
            else:
                is_in_bounds[i] = False
        return is_in_bounds

    @staticmethod
    def compute_featurizer_meta(df: pl.DataFrame, formula_length: int):
        """
        Compute featurizer metadata using only the precursor 'Formula_array' (no fragment explosion).
        Returns dict with formula_length, norm_vec_formula_elements, max_dbe_val, max_intensity.
        """
        # precursor max across Formula_array (no fragment usage)
        prec_max = [0] * formula_length
        try:
            # prefer vectorized polars max per position
            for i in range(formula_length):
                m = df.select(pl.col("Formula_array").arr.get(i).max()).to_series()[0]
                prec_max[i] = int(m) if m is not None else 0
        except Exception:
            # fallback python-side
            for row in df["Formula_array"]:
                for i in range(min(len(row), formula_length)):
                    prec_max[i] = max(prec_max[i], int(row[i]))

        norm_vec = prec_max

        # max DBE from precursor DBE only (no fragment DBE)
        max_dbe = 0.0
        try:
            m1 = df.select(pl.col("DBE").max()).to_series()[0]
            if m1 is not None:
                max_dbe = float(m1)
        except Exception:
            for v in df["DBE"]:
                try:
                    max_dbe = max(max_dbe, float(v))
                except Exception:
                    continue

        # intensities are normalized in pipeline; keep diagnostic default 1.0
        max_intensity = 1.0

        return {
            "formula_length": formula_length,
            "norm_vec_formula_elements": norm_vec,
            "max_dbe_val": float(max_dbe),
            "max_intensity": float(max_intensity)
        }