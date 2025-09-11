import polars as pl
import lightning as pl_lightning
from torch_geometric.loader import DataLoader as PyGDataLoader
from pathlib import Path
import numpy as np
from typing import Optional, Callable, Literal, Dict
from .graph_dataloader import LMDBGraphDataset
from .data_preprocessing import prepare_spectral_library, apply_bounds_filter
from .mol_annotation import is_amphetamine_polars
from .dataset_splitting import split_by_given_column_balanced_positives
from .graph_building.graph_builder import get_graphs
from time import perf_counter
import gc
import hashlib
import json
import uuid
import torch
import yaml
from ..inference.fragmentation_rules import fragments_like_amphetamine
from rdkit import Chem
from rdkit.Chem import AllChem


DEBUG = False
if DEBUG:
    print("[SpectralLightningDataModule] Debug mode is ON, and we will run a shortened version, so DON'T use this in production. Verbose logging enabled.")
class SpectralLightningDataModule(pl_lightning.LightningDataModule):
    def __init__(
        self,
        spectral_library_path: str|Path,
        pubchem_path: str|Path|None,
        data_config,
        data_preparation_mode: Literal["fingerprint", "classify_all", "classify_bounded", "classify_fragment_match"] = "classify_bounded",
        test_fraction: float = 0.1,
        val_fraction: float = 0.1,
        batch_size: int = 32,
        lmdb_dir: str = "data/lmdb_splits",
        force_rebuild: bool = False,
    ):
        super().__init__()
        self.spectral_library_path = Path(spectral_library_path)
        self.pubchem_path = Path(pubchem_path) if pubchem_path is not None else None
        self.data_config = data_config
        self.data_preparation_mode = data_preparation_mode
        self.split_column = "base_inchikey"
        self.test_fraction = test_fraction
        self.val_fraction = val_fraction
        self.batch_size = batch_size
        # treat provided lmdb_dir as base runs directory
        self._base_lmdb_dir = Path(lmdb_dir)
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
        # expose bounds (loaded / computed)
        self.bounds: dict | None = None

        print(f"[SpectralLightningDataModule] __init__ completed — split_column={self.split_column}, "
              f"batch_size={self.batch_size}, lmdb_dir={self.lmdb_dir}, force_rebuild={self.force_rebuild}")

    # new helper: fingerprint args and pick/create a run directory
    def _select_or_create_run_dir(self):
        self._base_lmdb_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "spectral_library_path": str(self.spectral_library_path.resolve()),
            "pubchem_path": str(self.pubchem_path.resolve()) if self.pubchem_path is not None else None,
            "data_config": self.data_config,
            "data_preparation_mode": getattr(self, "data_preparation_mode", None),
            "test_fraction": self.test_fraction,
            "val_fraction": self.val_fraction,
            "batch_size": self.batch_size,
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
        # Renaming spectral library columns to fit the schema
        if "NIST_ID" in df.columns: #NIST
            df = df.rename(
                {
                    "NIST_ID": "spectrum_id",
                    "PrecursorMZ": "precursor_mass"
                }
            )
        if "FEATURE_ID" in df.columns: #MSnLib
            raise NotImplementedError("MSnLib support not implemented yet- need to find a spectrum key to use there")

        if DEBUG:
            df = df.head(100000)  # Limit to 1000 rows for debugging
            print(f"[SpectralLightningDataModule] prepare_data: Debug mode ON, using only {df.height} rows for testing.")
        df = prepare_spectral_library(spectral_library=df,pubchem_path=self.pubchem_path)
        prep_elapsed = perf_counter() - t_prep
        print(f"[SpectralLightningDataModule] prepare_data: Spectral library prepared (rows={len(df)}) — took {prep_elapsed:.3f}s")

        df = self.add_annotation(df)

        # Optional: fragment-match filtering depending on mode and class rules registry
        if self.data_preparation_mode == "classify_fragment_match":
            rules_registry: Dict[str, Callable[[pl.DataFrame], pl.DataFrame]] = {
                "amphetamine": fragments_like_amphetamine,
            }
            rule_fn = rules_registry.get(getattr(self.data_config, "mol_annotation", ""))
            if rule_fn is None:
                raise AssertionError(f"No fragmentation rule registered for class '{self.data_config.mol_annotation}'.")
            before = df.height
            df = rule_fn(df)
            print(f"[SpectralLightningDataModule] prepare_data: Fragment-match filter '{self.data_config.mol_annotation}' reduced rows from {before} to {df.height}")

        # Bounds logic depends on mode
        if self.data_preparation_mode in ("fingerprint", "classify_all"):
            # Skip bounds computation but persist a null-bounds file for downstream consistency
            bounds = {"min_formula": None, "max_formula": None, "min_dbe": None, "max_dbe": None}
            with open(self.lmdb_dir / "bounds_meta.yaml", "w", encoding="utf-8") as f:
                yaml.safe_dump(bounds, f, sort_keys=False)
            self.bounds = bounds
        elif self.data_preparation_mode == "classify_bounded":
            # Calculate bounds from positive class, unless override provided
            if getattr(self.data_config, "bounds_override", None) is not None:
                bo = self.data_config.bounds_override
                # Validate override shape/types quickly; fail fast
                assert isinstance(bo.min_formula, (list, type(None)))
                assert isinstance(bo.max_formula, (list, type(None)))
                # If provided, ensure lengths match formula_length
                fl = int(getattr(self.data_config, "formula_length", 0))
                if bo.min_formula is not None:
                    assert len(bo.min_formula) == fl, (
                        f"bounds_override.min_formula length {len(bo.min_formula)} != formula_length {fl}"
                    )
                if bo.max_formula is not None:
                    assert len(bo.max_formula) == fl, (
                        f"bounds_override.max_formula length {len(bo.max_formula)} != formula_length {fl}"
                    )
                bounds = {
                    "min_formula": bo.min_formula,
                    "max_formula": bo.max_formula,
                    "min_dbe": bo.min_dbe,
                    "max_dbe": bo.max_dbe,
                }
                with open(self.lmdb_dir / "bounds_meta.yaml", "w", encoding="utf-8") as f:
                    yaml.safe_dump(bounds, f, sort_keys=False)
                print("[SpectralLightningDataModule] prepare_data: Using explicit bounds_override from DataConfig.")
            else:
                bounds = self._calculate_and_save_bounds(df)
            self.bounds = bounds
            df = apply_bounds_filter(df, bounds)
            print(f"[SpectralLightningDataModule] prepare_data: Size after bounds filter: {df.shape}")
        elif self.data_preparation_mode == "classify_fragment_match":
            # For fragment-match we keep only rule-passing spectra and skip bounds
            bounds = {"min_formula": None, "max_formula": None, "min_dbe": None, "max_dbe": None}
            with open(self.lmdb_dir / "bounds_meta.yaml", "w", encoding="utf-8") as f:
                yaml.safe_dump(bounds, f, sort_keys=False)
            self.bounds = bounds
        else:
            raise AssertionError(f"Unknown data_preparation_mode: {self.data_preparation_mode}")

        # Save the possibly-filtered dataframe for traceability
        df.write_parquet(self.lmdb_dir / "full_dataset.parquet")


        featurizer_meta = self.compute_featurizer_meta(df, self.data_config.formula_length)
        # save global featurizer metadata (YAML for human readability & repo consistency)
        with open(self.lmdb_dir / "featurizer_meta.yaml", "w", encoding="utf-8") as fh:
            # Why: YAML is easier to inspect/edit and matches repo-wide helpers.
            yaml.safe_dump(featurizer_meta, fh, sort_keys=False)
        print(f"[SpectralLightningDataModule] prepare_data: Wrote featurizer metadata to {self.lmdb_dir / 'featurizer_meta.yaml'}")

        print("[SpectralLightningDataModule] prepare_data: Splitting data...")
        train_df, val_df, test_df = split_by_given_column_balanced_positives(
            df, column=self.split_column, test_fraction=self.test_fraction, validate_fraction=self.val_fraction
        )
        #here save the dataframes as parquet
        # Fail-fast: ensure splits are valid DataFrames before writing
        assert isinstance(train_df, pl.DataFrame), "train_df must be a Polars DataFrame"
        assert isinstance(val_df, pl.DataFrame), "val_df must be a Polars DataFrame"
        assert isinstance(test_df, pl.DataFrame), "test_df must be a Polars DataFrame"
        train_df.write_parquet(self.lmdb_dir / "train.parquet")
        val_df.write_parquet(self.lmdb_dir / "val.parquet") 
        test_df.write_parquet(self.lmdb_dir / "test.parquet")

        print("[SpectralLightningDataModule] prepare_data: Building graphs and saving to LMDB (batched)...")

        for split, split_df in zip(["train", "val", "test"], [train_df, val_df, test_df]):
            self._process_split_batched(split, split_df)

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] prepare_data: END — took {elapsed:.3f}s")

    def _process_split_batched(self, split_name: str, split_df: pl.DataFrame):
        """Helper to build graphs for a split and write them to LMDB."""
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
        meta_path = self.lmdb_dir / f"{split_name}_meta.yaml"
        try:
            with open(meta_path, "w", encoding="utf-8") as fh:
                yaml.safe_dump(meta, fh, sort_keys=False)
            print(f"[SpectralLightningDataModule] prepare_data: Wrote metadata for split='{split_name}' to {meta_path}")
        except Exception as exc:
            print(f"[SpectralLightningDataModule] prepare_data: Warning writing metadata for split='{split_name}': {exc}")

    def setup(self, stage=None):
        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] setup: START (stage={stage})")
        # load featurizer metadata if present
        meta_path = self.lmdb_dir / "featurizer_meta.yaml"
        if not meta_path.exists():
            raise AssertionError(f"Missing featurizer metadata: {meta_path}")  # fail-fast per repo guidelines
        with open(meta_path, "r", encoding="utf-8") as fh:
            self.featurizer_meta = yaml.safe_load(fh)
        print(f"[SpectralLightningDataModule] setup: Loaded featurizer metadata from {meta_path}")
            

        for split in ["train", "val", "test"]:
            print(f"[SpectralLightningDataModule] setup: Loading LMDB dataset for split='{split}' from {self.lmdb_paths[split]}")
            self.datasets[split] = LMDBGraphDataset(str(self.lmdb_paths[split]), readonly=True)

            # try to load precomputed metadata (written during prepare_data) to avoid scanning LMDB
            meta_path = self.lmdb_dir / f"{split}_meta.yaml"
            if not meta_path.exists():
                raise AssertionError(f"Missing split metadata: {meta_path}")
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = yaml.safe_load(fh)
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

        # load bounds (ensure exposed after resume)
        bounds_path = self.lmdb_dir / "bounds_meta.yaml"
        if not bounds_path.exists():
            raise AssertionError(f"Missing bounds metadata: {bounds_path}")
        with open(bounds_path, "r", encoding="utf-8") as fh:
            self.bounds = yaml.safe_load(fh)
        print(f"[SpectralLightningDataModule] setup: Loaded bounds from {bounds_path}")
    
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
            # collate_fn=Batch.from_data_list,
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
            # collate_fn=Batch.from_data_list,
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
            # collate_fn=Batch.from_data_list,
            persistent_workers=True,
        )
        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] test_dataloader: returning dataloader — took {elapsed:.3f}s")
        return dl

    def add_annotation(self, df: pl.DataFrame) -> pl.DataFrame:
        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] add_annotation: START (method={self.data_config.mol_annotation})")
        match self.data_config.mol_annotation:
            case "amphetamine":
                df = df.with_columns(
                    pl.col('SMILES').map_batches(
                        function=is_amphetamine_polars,
                        return_dtype=pl.Array(inner=pl.Float32, shape=(2,)),
                        is_elementwise=True
                    ).over(pl.col('SMILES')).alias('mol_annotation')
                )
                print("[SpectralLightningDataModule] add_annotation: Applied 'amphetamine' annotation")
            case "fingerprint":
                # Compute RDKit Morgan fingerprints as float array per row (0/1 floats)
                # Prefer parameters from data_config.fingerprint_params when available
                fp_params = getattr(self.data_config, "fingerprint_params", None)
                n_bits = int(getattr(fp_params, "nBits", getattr(fp_params, "n_bits", 1024)) if fp_params is not None else 1024)
                radius = int(getattr(fp_params, "radius", 2) if fp_params is not None else 2)

                def smiles_to_fp(series: pl.Series) -> pl.Series:
                    out: list[list[float]] = []
                    for s in series:
                        try:
                            mol = Chem.MolFromSmiles(s) if s is not None else None
                            if mol is None:
                                out.append([0.0] * n_bits)
                                continue
                            bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                            arr = [float(bv.GetBit(i)) for i in range(n_bits)]
                            out.append(arr)
                        except Exception:
                            out.append([0.0] * n_bits)
                    return pl.Series(values=out, dtype=pl.Array(inner=pl.Float32, shape=(n_bits,)))

                df = df.with_columns(
                    pl.col('SMILES').map_batches(
                        function=smiles_to_fp,
                        return_dtype=pl.Array(inner=pl.Float32, shape=(n_bits,)),
                        is_elementwise=True
                    ).alias('mol_annotation')
                )
                print(f"[SpectralLightningDataModule] add_annotation: Applied 'fingerprint' annotation with n_bits={n_bits}, radius={radius}")
            case _:
                raise ValueError(f"Unknown classification method: {self.data_config.mol_annotation}")

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] add_annotation: END — took {elapsed:.3f}s")
        return df

    def _calculate_and_save_bounds(self, df: pl.DataFrame) -> dict:
        """
        Calculates formula and DBE bounds from the positive class and saves them to a JSON file.
        Returns the bounds dictionary.
        """
        t0 = perf_counter()
        print("[SpectralLightningDataModule] Calculating and saving positive-class bounds...")
        pos_class = df.filter(pl.col("mol_annotation").arr.get(index=-1) == 0.0)

        if pos_class.height == 0:
            print("[WARNING] No positive class examples found to calculate bounds. Bounds will not be restrictive.")
            bounds = {"min_formula": None, "max_formula": None, "min_dbe": None, "max_dbe": None}
        else:
            bounds = {
                "min_formula": pos_class.select(pl.col("Formula_array")).to_series().to_numpy().min(axis=0).tolist(),
                "max_formula": pos_class.select(pl.col("Formula_array")).to_series().to_numpy().max(axis=0).tolist(),
                "min_dbe": pos_class.select(pl.col("DBE")).min().item(),
                "max_dbe": pos_class.select(pl.col("DBE")).max().item(),
            }

        bounds_path = self.lmdb_dir / "bounds_meta.yaml"
        with open(bounds_path, "w", encoding="utf-8") as f:
            # Why: YAML is human-friendly and consistent with trainer's config saving.
            yaml.safe_dump(bounds, f, sort_keys=False)
        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] Saved bounds to {bounds_path} — took {elapsed:.3f}s")
        return bounds

    def restrict_negatives_to_positive_bounds(self, df: pl.DataFrame, bounds: dict) -> pl.DataFrame:
        """
        Compute per-position min/max of 'Formula_array' and min/max 'DBE' across positive-class rows,
        then filter the negative-class rows to only those whose Formula_array (per-position) and DBE
        fall within those positive-class bounds. Returns a new dataframe containing all positive rows
        plus the filtered negative rows.
        """
        t0 = perf_counter()
        print("[SpectralLightningDataModule] restrict_negatives_to_positive_bounds: START")

        min_formula, max_formula = bounds.get("min_formula"), bounds.get("max_formula")
        min_dbe, max_dbe = bounds.get("min_dbe"), bounds.get("max_dbe")

        # If bounds are not valid, return the original dataframe
        if any(b is None for b in [min_formula, max_formula, min_dbe, max_dbe]):
            print("[WARNING] Invalid bounds provided; skipping restriction.")
            return df

        # This filter effectively applies only to the negative class, since the positive class defines the bounds.
        filtered_df = df.filter(
            (pl.col("mol_annotation").arr.get(-1) == 0.0) | # Keep all positive examples
            (
                pl.col("Formula_array").map_elements(lambda arr: np.all(arr >= min_formula) and np.all(arr <= max_formula), return_dtype=pl.Boolean) &
                pl.col("DBE").is_between(min_dbe, max_dbe)
            )
        )
        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] restrict_negatives_to_positive_bounds: END (rows reduced from {df.height} to {filtered_df.height}) — took {elapsed:.3f}s")
        return filtered_df

    @staticmethod
    def compute_featurizer_meta(df: pl.DataFrame, formula_length: int):
        """
        Compute featurizer metadata using only the precursor 'Formula_array' (no fragment explosion).
        Returns dict with formula_length, norm_vec_formula_elements, max_dbe_val, max_intensity.
        """
        # precursor max across Formula_array (no fragment usage)
        prec_max = df.select(pl.col("Formula_array")).to_series().to_numpy().max(axis=0).astype(float)
        assert prec_max.shape == (formula_length,)
        norm_vec = list(prec_max)
        max_dbe = df.select(pl.col("DBE")).max().item(row=0,column=0)

        # intensities are normalized in pipeline; keep diagnostic default 1.0
        max_intensity = 1.0

        return {
            "formula_length": formula_length,
            "norm_vec_formula_elements": norm_vec,
            "max_dbe_val": float(max_dbe),
            "max_intensity": float(max_intensity)
        }