"""
Thin ``LightningDataModule`` wrapper around :class:`TokenDataEngine`.

The heavy lifting (token LMDB building, splitting, annotation, validation)
lives in :class:`src.data.token_datamodule.TokenDataEngine`. This module
keeps the public surface of ``SpectralLightningDataModule`` compatible with
the existing trainer code (``dm.train_dataset``, ``dm.featurizer_meta``,
``dm.split_meta``, ``dm.bounds``, ``dm.batch_size``, ``dm.lmdb_dir``,
etc.) by delegating to the engine and mirroring the relevant attributes.

The ``mask_logic`` argument is supplied externally (from the model config)
because the data pipeline no longer owns that field — it is an attribute
of the model, not the data config. It is forwarded to the engine so it
participates in token-LMDB cache hashing and is used during token build.
"""

import json
from pathlib import Path
from time import perf_counter

import lightning as pl_lightning

from typing import Optional

from ..configs.definitions import EncoderPretrainDataConfig, FinetuneDataConfig
from .logging_utils import log_function
from .cv_split_manifest import CVNativePublication
from .token_datamodule import TokenDataEngine, TokenDataSpec


class SpectralLightningDataModule(pl_lightning.LightningDataModule):
    """Thin ``LightningDataModule`` coordinator for the token data engine."""

    def __init__(
        self,
        spectral_library_path: str | Path,
        pubchem_path: str | Path | None,
        data_config: EncoderPretrainDataConfig | FinetuneDataConfig,
        mask_logic: str,
        test_fraction: float = 0.1,
        val_fraction: float = 0.1,
        batch_size: int = 32,
        lmdb_dir: str = "data/lmdb_splits",
        barlow_exclusive_batches: bool = False,
        train_annotation: str | None = None,
        target_classes: list[str] | None = None,
        multi_target: list[str] | None = None,
        pooling_strategy: Optional[str] = None,
        cv_heldout_fold: Optional[int] = None,
        cv_native_root: str | Path | None = None,
        cv_native_publication: CVNativePublication | None = None,
    ):
        super().__init__()
        self.pooling_strategy = pooling_strategy

        # Annotation configuration for graph/target separation
        # Priority: 1) explicit train_annotation, 2) first item from annotations_to_generate
        if train_annotation:
            resolved_annotation = train_annotation
        elif data_config.annotations_to_generate:
            resolved_annotation = data_config.annotations_to_generate[0]
        else:
            raise ValueError(
                f"Cannot determine train_annotation: neither train_annotation parameter provided "
                f"nor annotations_to_generate found in data_config. data_config type: {type(data_config).__name__}"
            )

        # Build the spec consumed by the engine. Paths are coerced up front so
        # downstream code never has to deal with str.
        spec = TokenDataSpec(
            spectral_library_path=Path(spectral_library_path),
            pubchem_path=Path(pubchem_path) if pubchem_path is not None else None,
            data_config=data_config,
            train_annotation=resolved_annotation,
            mask_logic=mask_logic,
            target_classes=target_classes,
            multi_target=multi_target,
            test_fraction=test_fraction,
            val_fraction=val_fraction,
            batch_size=batch_size,
            barlow_exclusive_batches=barlow_exclusive_batches,
            pooling_strategy=pooling_strategy,
            lmdb_base_dir=Path(lmdb_dir),
            cv_heldout_fold=cv_heldout_fold,
            cv_native_root=Path(cv_native_root) if cv_native_root is not None else None,
            cv_native_publication=cv_native_publication,
        )
        self.engine = TokenDataEngine(spec)
        try:
            # Mirror the engine's run-directory / config attributes on self for
            # backward compatibility with existing trainer code.  The engine
            # owns a concrete CV stage by this point, so construction failures
            # after this assignment must dispose of that exact owner.
            self.spectral_library_path = spec.spectral_library_path
            self.pubchem_path = spec.pubchem_path
            self.data_config = data_config
            self.train_annotation = self.engine.train_annotation
            self.mask_logic = self.engine.mask_logic
            self.target_classes = target_classes
            self.multi_target = self.engine.multi_target
            self.test_fraction = test_fraction
            self.val_fraction = val_fraction
            self.batch_size = batch_size
            self.barlow_exclusive_batches = barlow_exclusive_batches
            self.graph_dir = self.engine.graph_dir
            self.split_dir = self.engine.split_dir
            self.lmdb_dir = self.engine.lmdb_dir
            self.lmdb_paths = self.engine.lmdb_paths
            self.full_tokens_path = self.engine.full_tokens_path

            # Token-only attribute (no equivalent in the graph version).
            self.full_graphs_path = None

            # Lazy state mirrors
            self.datasets: dict = {}
            self.split_meta: dict = {}
            self.featurizer_meta: dict = {}
            self.bounds: dict = {}

            print(
                f"[SpectralLightningDataModule] __init__ completed — fixed molecule key=base_inchikey, "
                f"batch_size={self.batch_size}, lmdb_dir={self.lmdb_dir}"
            )
        except BaseException as original_error:
            try:
                self.engine.teardown(stage=None)
            except BaseException as teardown_error:
                original_error.add_note(
                    "SpectralLightningDataModule construction teardown also failed: "
                    f"type={type(teardown_error).__name__}, error={teardown_error}"
                )
            raise

    # ------------------------------------------------------------------
    # LightningDataModule hooks — delegate to the engine.
    # ------------------------------------------------------------------

    @log_function
    def prepare_data(self) -> None:
        self.engine.prepare_data()

    def _sync_engine_state(self) -> None:
        """Mirror engine state onto self so trainer code can read it directly."""
        self.featurizer_meta = self.engine.featurizer_meta
        self.split_meta = self.engine.split_meta
        self.bounds = self.engine.bounds
        self.datasets = self.engine.datasets

    @log_function
    def setup(self, stage=None):
        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] setup: START (stage={stage})")
        self.engine.setup(stage=stage)
        # Refresh mirrors AFTER the engine has loaded metadata / datasets.
        self._sync_engine_state()
        # Also reload the featurizer_meta from disk for the legacy ``self.featurizer_meta``
        # attribute the trainers expect, even if the engine already has it in memory.
        meta_path = self.engine.graph_dir / "featurizer_meta.json"
        if meta_path.exists() and not self.featurizer_meta:
            with open(meta_path, "r") as fh:
                self.featurizer_meta = json.load(fh)
        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] setup: END — took {elapsed:.3f}s"
        )

    def teardown(self, stage=None):
        print(f"[SpectralLightningDataModule] teardown: START (stage={stage})")
        self.engine.teardown(stage=stage)
        self._sync_engine_state()
        print("[SpectralLightningDataModule] teardown: END")

    # ------------------------------------------------------------------
    # Dataset properties (kept for backward compatibility).
    # ------------------------------------------------------------------

    @property
    def train_dataset(self):
        return self.engine.train_dataset

    @property
    def val_dataset(self):
        return self.engine.val_dataset

    @property
    def test_dataset(self):
        return self.engine.test_dataset

    def cv_fold_view(self, heldout_fold_id: int):
        """Return native training/heldout/excluded frames for one CV fold."""
        return self.engine.cv_fold_view(heldout_fold_id)

    def inference_view(self):
        """Return the canonical prepared population for CV inference."""
        return self.engine.inference_view()

    # ------------------------------------------------------------------
    # DataLoaders — delegate to the engine.
    # ------------------------------------------------------------------

    def embedding_dataloader(self, split, batch_size=None):
        return self.engine.embedding_dataloader(split, batch_size=batch_size)

    def train_dataloader(self, batch_size=None):
        return self.engine.train_dataloader(batch_size=batch_size)

    def val_dataloader(self, batch_size=None):
        return self.engine.val_dataloader(batch_size=batch_size)

    def test_dataloader(self, batch_size=None):
        return self.engine.test_dataloader(batch_size=batch_size)
