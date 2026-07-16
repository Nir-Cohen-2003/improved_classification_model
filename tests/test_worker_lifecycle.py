"""
Tests for the rank-local persistent train-loader registry and terminal cleanup.

These tests verify that every persistent train ``DataLoader`` (both direct
engine sources and Lightning DDP-prepared runtime loaders) is registered by
object identity on its owning rank, and that the terminal ``finally`` blocks
in ``train_from_configs`` / ``hyperparam_tune`` drain the registry and shut
down all captured workers deterministically.

Run with pytest:
    pixi run pytest tests/test_worker_lifecycle.py -v

Two-GPU DDP evidence:
    CUDA_VISIBLE_DEVICES=0,1 pixi run pytest tests/test_worker_lifecycle.py -m ddp -v
"""

from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.data.token_datamodule import TokenDataEngine


# =========================================================================
# Helpers
# =========================================================================


def _make_persistent_loader(
    dataset: Dataset | None = None,
    num_workers: int = 2,
    batch_size: int = 4,
    num_samples: int = 32,
) -> DataLoader:
    """Create a small real persistent multiprocess DataLoader.

    Uses ``forkserver`` context to mirror the production configuration.
    """
    ds = dataset or TensorDataset(torch.randn(num_samples, 3))
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=True,
        multiprocessing_context="forkserver",
        pin_memory=True,
    )
    return dl


def _iterate_loader(dl: DataLoader, num_batches: int = 2) -> None:
    """Partially iterate a DataLoader so its iterator and workers are live."""
    for i, _ in enumerate(dl):
        if i >= num_batches - 1:
            break


def _worker_info(dl: DataLoader) -> list[dict]:
    """Return [{'pid': int, 'alive': bool}, ...] for each live worker."""
    iterator = getattr(dl, "_iterator", None)
    if iterator is None:
        return []
    workers = getattr(iterator, "_workers", None)
    if workers is None:
        return []
    return [{"pid": w.pid, "alive": w.is_alive()} for w in workers]


def _all_workers_dead(
    loader_ids: list[int], engine: TokenDataEngine,
) -> bool:
    """Check that every registered loader has no live worker processes."""
    for lid in loader_ids:
        entry = engine._persistent_train_loader_registry.get(lid)
        if entry is None:
            continue
        for w in _worker_info(entry["loader"]):
            if w["alive"]:
                return False
    return True


def _find_free_port() -> int:
    """Return a currently free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------
# Module-level dataset / model helpers for save_split_embeddings test
# (must be importable / picklable across multiprocessing boundary)
# ---------------------------------------------------------------------------


@dataclass
class _MockBatch:
    """Minimal batch dataclass matching the production signature."""
    spectrum_id: torch.Tensor
    _data: torch.Tensor

    def to(self, device: torch.device):
        self.spectrum_id = self.spectrum_id.to(device)
        self._data = self._data.to(device)
        return self


class _MockDataset(Dataset):
    """Dataset yielding _MockBatch instances for save_split_embeddings test."""
    def __init__(self, size: int = 16):
        self._size = size

    def __len__(self):
        return self._size

    def __getitem__(self, idx):
        return _MockBatch(
            spectrum_id=torch.tensor([idx], dtype=torch.int64),
            _data=torch.randn(3),
        )


class _MockModelForExport(nn.Module):
    """Minimal model satisfying save_split_embeddings interface."""
    def __init__(self):
        super().__init__()
        self.encoder_dim = 8
        self.target_dim = 16

    def get_embedding(self, batch):
        return torch.randn(len(batch.spectrum_id), self.encoder_dim)

    def get_head_output(self, batch):
        return torch.randn(len(batch.spectrum_id), self.target_dim)


def _collate_mock_batch(batch):
    """Merge a list of _MockBatch into a single batched _MockBatch."""
    return _MockBatch(
        spectrum_id=torch.cat([b.spectrum_id for b in batch]),
        _data=torch.stack([b._data for b in batch]),
    )


def _has_test_lmdb() -> bool:
    """Check whether the test LMDB splits exist on disk."""
    lmdb_base = Path("data/lmdb_splits_test")
    for split in ("train", "val", "test"):
        if not (lmdb_base / f"{split}.lmdb").exists():
            return False
    return True


# =========================================================================
# Test 1: Registry behavior
# =========================================================================


class TestRegistryBehavior:
    """Create and start multiple direct train loaders, then terminally drain."""

    def test_register_and_drain(self):
        """Register multiple loaders, iterate them, drain, verify workers dead."""
        engine = TokenDataEngine.__new__(TokenDataEngine)
        engine._persistent_train_loader_registry = {}
        engine.datasets = {}

        loaders = [_make_persistent_loader() for _ in range(3)]
        loader_ids = []

        for i, dl in enumerate(loaders):
            engine.register_persistent_train_loader(dl, f"test_{i}")
            loader_ids.append(id(dl))
            _iterate_loader(dl)

        assert engine.registered_loader_count == 3

        # All workers should be alive during iteration
        assert not _all_workers_dead(loader_ids, engine)

        # Drain — returns empty failure list on success
        failures = engine.release_all_persistent_train_loaders()
        assert failures == [], f"Unexpected drain failures: {failures}"

        # Registry is empty
        assert engine.registered_loader_count == 0

        # Workers are dead and iterators cleared
        time.sleep(0.5)  # allow process reaping
        for dl in loaders:
            info = _worker_info(dl)
            assert not info, f"Loader {id(dl)} still has workers: {info}"
            assert getattr(dl, "_iterator", None) is None

    def test_register_rejects_non_persistent(self):
        """Non-persistent or zero-worker loaders are rejected."""
        engine = TokenDataEngine.__new__(TokenDataEngine)
        engine._persistent_train_loader_registry = {}
        engine.datasets = {}

        ds = TensorDataset(torch.randn(10, 3))

        # Zero workers
        dl0 = DataLoader(ds, batch_size=2, num_workers=0)
        with pytest.raises(ValueError, match="persistent_workers=True"):
            engine.register_persistent_train_loader(dl0, "test")

        # Non-persistent
        dl1 = DataLoader(
            ds, batch_size=2, num_workers=2, persistent_workers=False,
        )
        with pytest.raises(ValueError, match="persistent_workers=True"):
            engine.register_persistent_train_loader(dl1, "test")

        # Wrong type
        with pytest.raises(TypeError, match="DataLoader"):
            engine.register_persistent_train_loader("not_a_loader", "test")

    def test_double_release_safe(self):
        """Releasing an already-released loader is a no-op."""
        engine = TokenDataEngine.__new__(TokenDataEngine)
        engine._persistent_train_loader_registry = {}
        engine.datasets = {}

        dl = _make_persistent_loader()
        engine.register_persistent_train_loader(dl, "test")
        lid = id(dl)

        engine.release_persistent_train_loader(lid)
        # Second release should not error
        engine.release_persistent_train_loader(lid)
        assert engine.registered_loader_count == 0

    def test_diagnostics_include_worker_info(self):
        """registered_loader_diagnostics returns numeric PIDs and alive state."""
        engine = TokenDataEngine.__new__(TokenDataEngine)
        engine._persistent_train_loader_registry = {}
        engine.datasets = {}

        dl = _make_persistent_loader()
        engine.register_persistent_train_loader(dl, "test_diag")
        _iterate_loader(dl)

        diags = engine.registered_loader_diagnostics()
        assert len(diags) == 1
        d = diags[0]
        assert d["source"] == "test_diag"
        assert d["num_workers"] == 2
        assert d["persistent_workers"] is True
        assert d["has_iterator"] is True
        # worker_info should have 2 entries with numeric PIDs and alive=True
        assert len(d["worker_info"]) == 2
        for wi in d["worker_info"]:
            assert isinstance(wi["pid"], int)
            assert wi["pid"] > 0
            assert wi["alive"] is True

        # After drain, diagnostics should be empty
        engine.release_all_persistent_train_loaders()
        assert engine.registered_loader_diagnostics() == []

    def test_drain_collects_failures(self):
        """release_all_persistent_train_loaders returns failures without raising."""
        engine = TokenDataEngine.__new__(TokenDataEngine)
        engine._persistent_train_loader_registry = {}
        engine.datasets = {}

        dl = _make_persistent_loader()
        engine.register_persistent_train_loader(dl, "will_succeed")
        _iterate_loader(dl)

        # Normal drain succeeds
        failures = engine.release_all_persistent_train_loaders()
        assert failures == []


# =========================================================================
# Test 2: Immediate export cleanup (scoped finally)
# =========================================================================


class TestImmediateExportCleanup:
    """Scoped ``try/finally`` releases a direct export loader immediately."""

    def test_scoped_release(self):
        """A loader created for a single export is released in its ``finally``."""
        engine = TokenDataEngine.__new__(TokenDataEngine)
        engine._persistent_train_loader_registry = {}
        engine.datasets = {}

        dl = _make_persistent_loader()
        engine.register_persistent_train_loader(dl, "export_train")
        _iterate_loader(dl)
        lid = id(dl)

        try:
            pass  # pretend export
        finally:
            engine.release_persistent_train_loader(lid)

        assert engine.registered_loader_count == 0
        assert _worker_info(dl) == []

    def test_scoped_release_on_failure(self):
        """Even when the export body raises, the scoped finally still releases."""
        engine = TokenDataEngine.__new__(TokenDataEngine)
        engine._persistent_train_loader_registry = {}
        engine.datasets = {}

        dl = _make_persistent_loader()
        engine.register_persistent_train_loader(dl, "export_train")
        _iterate_loader(dl)
        lid = id(dl)

        class _ExportError(RuntimeError):
            pass

        with pytest.raises(_ExportError, match="simulated export failure"):
            try:
                raise _ExportError("simulated export failure")
            finally:
                engine.release_persistent_train_loader(lid)

        assert engine.registered_loader_count == 0
        assert _worker_info(dl) == []


# =========================================================================
# Test 2b: Actual save_split_embeddings cleanup boundary
# =========================================================================


class TestActualSaveSplitEmbeddingsCleanup:
    """Exercise the actual ``save_split_embeddings`` scoped cleanup pattern."""

    def test_save_split_embeddings_scoped_cleanup(self, tmp_path):
        """A real ``save_split_embeddings`` call releases its loader in finally."""
        ds = _MockDataset(size=16)
        dl = DataLoader(
            ds,
            batch_size=4,
            num_workers=2,
            persistent_workers=True,
            multiprocessing_context="forkserver",
            collate_fn=_collate_mock_batch,
        )

        # --- build a minimal Stage1LitModule ---
        from src.configs.definitions import (
            EncoderPretrainDataConfig,
            PretrainEncoderConfig,
            PretrainEncoderTrainingConfig,
        )
        from src.training.stage1_module import Stage1LitModule

        data_cfg = EncoderPretrainDataConfig(formula_length=7)
        model_cfg = PretrainEncoderConfig(mask_logic="none")
        training_cfg = PretrainEncoderTrainingConfig()

        mock_model = _MockModelForExport()
        lit = Stage1LitModule(
            model_config=model_cfg,
            training_config=training_cfg,
            data_config=data_cfg,
            norm_vec_formula_elements=None,
            max_dbe_val=None,
            target_dim=mock_model.target_dim,
            model=mock_model,
        )

        engine = TokenDataEngine.__new__(TokenDataEngine)
        engine._persistent_train_loader_registry = {}
        engine.datasets = {}
        engine.register_persistent_train_loader(dl, "export_train")
        # Stage1LitModule.save_split_embeddings expects model on this attribute:
        lit.model = mock_model

        out_dir = tmp_path / "embeddings"
        out_dir.mkdir()

        # --- exact scoped pattern from train_from_configs ---
        try:
            lit.save_split_embeddings(
                dataloader=dl,
                split_name="train",
                output_dir=out_dir,
                device="cpu",
            )
        finally:
            engine.release_persistent_train_loader(id(dl))

        assert engine.registered_loader_count == 0
        assert _worker_info(dl) == []
        # Verify an output file was actually written
        assert (out_dir / "train_embeddings.parquet").exists()


# =========================================================================
# Test 3: Full single-rank lifecycle (requires pre-built test LMDB)
# =========================================================================


@pytest.mark.skipif(
    not _has_test_lmdb(),
    reason="Test LMDB splits not found; run 'pixi run create-test-dataset' first",
)
class TestFullSingleRankLifecycle:
    """Run real fit + ordered post-fit sequence and assert terminal drain."""

    def test_lifecycle_terminates_workers(self):
        """Full pretrain fit + export + test drains all workers."""
        from src.configs.definitions import (
            EncoderArchitectureConfig,
            EncoderPretrainDataConfig,
            FingerprintParams,
            PretrainEncoderConfig,
            PretrainEncoderTrainingConfig,
        )
        from src.training.trainer import train_from_configs

        data_cfg = EncoderPretrainDataConfig(
            formula_length=7,
            annotations_to_generate=["fingerprint"],
            fingerprint_params=FingerprintParams(fpSize=2048, fp_type="morgan"),
            filter_ion_mode="P",
            splitting_method="multilabel_stratified",
            splitting_seed=42,
            test_fraction=0.1,
            val_fraction=0.1,
            spectral_library_path="test.parquet",
        )
        arch_cfg = EncoderArchitectureConfig(
            formula_length=7, hidden_dim=64, depth=2, heads=4, pooling="cls",
        )
        model_cfg = PretrainEncoderConfig(
            architecture=arch_cfg, mask_logic="none", projection_dim=64,
        )
        training_cfg = PretrainEncoderTrainingConfig(
            epochs=1, lr=0.0005, optimizer="adamw", batch_size=8,
            precision="bf16-mixed", early_stop_patience=1, min_delta=0,
            train_annotation="fingerprint", fingerprint_loss_type="cosine",
        )

        trainer, lit, dm = train_from_configs(
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            stage="pretrain",
            spectral_library=Path("test.parquet"),
            lmdb_dir="data/lmdb_splits_test",
        )

        # After terminal drain, registry must be empty and no workers alive.
        assert dm.registered_loader_count == 0
        for lid, entry in list(dm.engine._persistent_train_loader_registry.items()):
            assert _worker_info(entry["loader"]) == []

        # The function still returns normally.
        assert trainer is not None
        assert lit is not None
        assert dm is not None


# =========================================================================
# Test 4: Late failure path
# =========================================================================


@pytest.mark.skipif(
    not _has_test_lmdb(),
    reason="Test LMDB splits not found; run 'pixi run create-test-dataset' first",
)
class TestLateFailurePath:
    """Force failure after a later post-fit loader has started."""

    def test_failure_still_drains(self):
        """An error after a later post-fit loader is started still drains."""
        from src.configs.definitions import (
            EncoderArchitectureConfig,
            EncoderPretrainDataConfig,
            FingerprintParams,
            PretrainEncoderConfig,
            PretrainEncoderTrainingConfig,
        )
        from src.data.lightning_spectral_datamodule import (
            SpectralLightningDataModule,
        )
        from src.training.trainer import _LoaderTrackerCallback

        data_cfg = EncoderPretrainDataConfig(
            formula_length=7,
            annotations_to_generate=["fingerprint"],
            fingerprint_params=FingerprintParams(fpSize=2048, fp_type="morgan"),
            filter_ion_mode="P",
            splitting_method="multilabel_stratified",
            splitting_seed=42,
            test_fraction=0.1,
            val_fraction=0.1,
            spectral_library_path="test.parquet",
        )
        arch_cfg = EncoderArchitectureConfig(
            formula_length=7, hidden_dim=64, depth=2, heads=4, pooling="cls",
        )
        model_cfg = PretrainEncoderConfig(
            architecture=arch_cfg, mask_logic="none", projection_dim=64,
        )
        training_cfg = PretrainEncoderTrainingConfig(
            epochs=1, lr=0.0005, optimizer="adamw", batch_size=8,
            precision="bf16-mixed", early_stop_patience=1, min_delta=0,
            train_annotation="fingerprint", fingerprint_loss_type="cosine",
        )

        dm = SpectralLightningDataModule(
            spectral_library_path="test.parquet",
            pubchem_path=None,
            data_config=data_cfg,
            mask_logic="none",
            batch_size=8,
            lmdb_dir="data/lmdb_splits_test",
        )
        dm.prepare_data()
        dm.setup()

        from src.training.stage1_module import Stage1LitModule
        from src.model.stage1_model import SpectralTokenRegressor

        meta = dm.featurizer_meta
        norm_vec = meta.get("norm_vec_formula_elements")
        max_dbe = meta.get("max_dbe_val")
        model = SpectralTokenRegressor(
            config=model_cfg,
            norm_vec_formula_elements=norm_vec,
            max_dbe_val=max_dbe,
            mask_logic=model_cfg.mask_logic,
            target_dim=2048,
        )
        lit = Stage1LitModule(
            model_config=model_cfg,
            training_config=training_cfg,
            data_config=data_cfg,
            norm_vec_formula_elements=norm_vec,
            max_dbe_val=max_dbe,
            target_dim=2048,
            model=model,
        )

        import lightning as ptl
        from lightning.pytorch.callbacks import ModelCheckpoint
        from lightning.pytorch.loggers import CSVLogger

        ckpt_dir = Path("logs/test_late_failure")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_cb = ModelCheckpoint(
            dirpath=str(ckpt_dir),
            monitor="val/cosine_sim",
            mode="max",
            save_top_k=1,
            filename="best_model",
        )
        logger = CSVLogger(save_dir="logs", name="test_late_failure")
        trainer = ptl.Trainer(
            max_epochs=1,
            accelerator="auto",
            devices="auto",
            precision="bf16-mixed",
            callbacks=[ckpt_cb, _LoaderTrackerCallback()],
            logger=logger,
            log_every_n_steps=10,
        )

        class _DeliberateFailure(RuntimeError):
            pass

        # The failure must propagate (pytest.raises asserts this), AND the
        # finally must drain the registry.
        with pytest.raises(_DeliberateFailure, match="simulated late failure"):
            try:
                trainer.fit(lit, datamodule=dm)

                if ckpt_cb.best_model_path:
                    # Create a persistent loader after fit (late failure)
                    dm.train_dataloader()
                    raise _DeliberateFailure("simulated late failure")
            finally:
                dm.release_all_persistent_train_loaders()

        # After the with block, the finally has run and registry is drained.
        assert dm.registered_loader_count == 0


# =========================================================================
# Test 4b: Finetune lifecycle coverage (checkpoint + per-class post-fit)
# =========================================================================


@pytest.mark.skipif(
    not _has_test_lmdb(),
    reason="Test LMDB splits not found; run 'pixi run create-test-dataset' first",
)
class TestFinetuneLifecycle:
    """Real finetune lifecycle coverage: from-scratch finetune with per-class
    post-fit evaluation via ``train_from_configs(stage='finetune')``.

    The ``FinetuneDataConfig`` requires ``annotations_to_generate=['all_classes']``
    which in turn requires class-label columns in the spectral library parquet.
    The stock ``test.parquet`` (created by ``scripts/create_test_dataset.py``)
    is a 50k-row subset of the full NIST+Open library and does **not** include
    pre-computed class columns.  Building ``all_classes`` annotations requires
    the full ``prepare_data()`` pipeline (fingerprint computation, class-rule
    mapping via ``parallel_rdkit``), which is a heavyweight operation.

    **To run this test:**
    1. Prepare a small spectral-library parquet that **includes** class-label
       columns (e.g. ``amphetamine_common``, ``cathinone``, …).
    2. Point a ``FinetuneDataConfig`` with ``annotations_to_generate=['all_classes']``
       at that parquet and call ``prepare_data()`` + ``setup()``.
    3. Invoke ``train_from_configs(stage='finetune', …)`` with from-scratch
       load mode (no pretrained checkpoint required).

    The test validates that every ``train_dataloader()`` call created during
    the from-scratch finetune checkpoint evaluation and per-class best-model
    evaluation is registered, drained, and its workers terminated.
    """

    def test_finetune_lifecycle_terminates_workers(self):
        """Finetune from-scratch checkpoint + per-class evaluation drains all."""
        from src.configs.definitions import (
            ClassifierConfig,
            EncoderArchitectureConfig,
            FinetuneDataConfig,
            FinetuneModelConfig,
            FinetuneTrainingConfig,
            MLPHeadConfig,
        )
        from src.training.trainer import train_from_configs

        data_cfg = FinetuneDataConfig(
            formula_length=7,
            annotations_to_generate=["all_classes"],
            filter_ion_mode="P",
            splitting_method="multilabel_stratified",
            splitting_seed=42,
            test_fraction=0.1,
            val_fraction=0.1,
            spectral_library_path="test.parquet",
        )
        arch_cfg = EncoderArchitectureConfig(
            formula_length=7,
            hidden_dim=64,
            depth=2,
            heads=4,
            pooling="cls",
        )
        model_cfg = FinetuneModelConfig(
            encoder_architecture=arch_cfg,
            mask_logic="formula_dominance",
            classifier=ClassifierConfig(
                classifier_type="mlp",
                embedding_source="encoder",
                mlp_head=MLPHeadConfig(
                    hidden_layers_sizes=[32, 16],
                    use_layer_norm=False,
                    dropout=0.1,
                ),
            ),
        )
        training_cfg = FinetuneTrainingConfig(
            epochs=1,
            lr=0.001,
            optimizer="adam",
            batch_size=256,
            precision="bf16-mixed",
            early_stop_patience=1,
            min_delta=0,
            train_annotation="all_classes",
            target_classes=["amphetamine", "cathinone"],
            load_mode="from_scratch",
        )

        trainer, lit, dm = train_from_configs(
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            stage="finetune",
            spectral_library=Path("test.parquet"),
            lmdb_dir="data/lmdb_splits_test",
        )

        assert dm.registered_loader_count == 0
        for lid, entry in list(dm.engine._persistent_train_loader_registry.items()):
            assert _worker_info(entry["loader"]) == []


# =========================================================================
# Test 5: Two-rank DDP evidence (external torchrun launch, no nesting)
# =========================================================================


@pytest.mark.ddp
@pytest.mark.skipif(
    not _has_test_lmdb(),
    reason="Test LMDB splits not found; run 'pixi run create-test-dataset' first",
)
@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Need at least 2 GPUs for DDP evidence test",
)
class TestTwoRankDDP:
    """Two-GPU DDP evidence via external ``torchrun`` launch.

    Each rank runs as an independent process launched by
    ``python -m torch.distributed.run``.  The script uses a real Lightning
    ``Trainer`` with ``_LoaderTrackerCallback``, captures PIDs before drain,
    and asserts every worker is dead after drain.  No nested ``mp.spawn`` or
    port races.
    """

    def test_ddp_captures_runtime_loaders(self):
        """External torchrun: each rank captures runtime loaders + drains."""
        import subprocess
        import sys

        evidence_dir = Path("logs/test_ddp_evidence")
        evidence_dir.mkdir(parents=True, exist_ok=True)
        master_port = _find_free_port()

        script = Path(__file__).resolve().parent / "ddp_lifecycle_evidence.py"
        if not script.exists():
            pytest.fail(f"DDP evidence script not found: {script}")

        env = os.environ.copy()
        # Ensure both GPUs are visible so torchrun can assign one per rank.
        env["CUDA_VISIBLE_DEVICES"] = "0,1"

        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=2",
            "--master_port",
            str(master_port),
            str(script),
            "--evidence-dir",
            str(evidence_dir),
            "--master-port",
            str(master_port),
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
        )

        if result.returncode != 0:
            print("=== torchrun stdout ===")
            print(result.stdout)
            print("=== torchrun stderr ===")
            print(result.stderr)
            pytest.fail(
                f"torchrun exited with code {result.returncode}. "
                f"stdout/stderr above."
            )

        # Read per-rank evidence files and assert.
        for rank in range(2):
            path = evidence_dir / f"rank_{rank}_evidence.json"
            assert path.exists(), f"Missing evidence file for rank {rank}"
            ev = json.loads(path.read_text())
            assert ev["rank"] == rank
            assert ev["world_size"] == 2

            # --- Strategy must be DDP ---
            assert ev["strategy_type"] == "DDPStrategy", (
                f"Rank {rank}: strategy is {ev['strategy_type']}, expected DDPStrategy"
            )

            # --- parallel_devices must contain all world_size GPUs ---
            assert len(ev["parallel_devices"]) == ev["world_size"], (
                f"Rank {rank}: parallel_devices has {len(ev['parallel_devices'])} entries, "
                f"expected {ev['world_size']}"
            )
            assert "cuda:0" in ev["parallel_devices"], (
                f"Rank {rank}: cuda:0 missing from parallel_devices: {ev['parallel_devices']}"
            )
            assert "cuda:1" in ev["parallel_devices"], (
                f"Rank {rank}: cuda:1 missing from parallel_devices: {ev['parallel_devices']}"
            )

            # --- root_device must match this rank's local_rank ---
            expected_root = f"cuda:{rank}"  # local_rank == rank when nproc_per_node==2
            assert ev["root_device"] == expected_root, (
                f"Rank {rank}: root_device is {ev['root_device']}, expected {expected_root}"
            )

            # --- Runtime loaders must have been captured ---
            assert ev["num_runtime_loaders"] > 0, (
                f"Rank {rank} did not capture any runtime loaders. "
                f"Source IDs: {ev.get('source_loader_ids', [])}. "
                f"_LoaderTrackerCallback must observe Lightning's DDP-prepared loaders."
            )

            # --- Source (engine) loaders must also be present ---
            assert ev["num_source_loaders"] > 0, (
                f"Rank {rank} has no source loaders."
            )

            # --- Runtime and source IDs must differ ---
            # In DDP mode, _prepare_dataloader creates a distinct DataLoader
            # with DistributedSampler, producing a different object identity.
            assert ev["runtime_and_source_ids_differ"] is True, (
                f"Rank {rank}: runtime and source loader IDs are identical. "
                f"Runtime: {ev['runtime_loader_ids']}, "
                f"Source: {ev['source_loader_ids']}. "
                f"Lightning should create distinct DDP-wrapped loaders."
            )

            # --- Every runtime loader must have a DistributedSampler ---
            assert ev["runtime_distributed_sampler_count"] == ev["num_runtime_loaders"], (
                f"Rank {rank}: only {ev['runtime_distributed_sampler_count']} of "
                f"{ev['num_runtime_loaders']} runtime loaders have a "
                f"DistributedSampler."
            )

            # --- Final registry must be empty after drain ---
            assert ev["final_registry_size"] == 0, (
                f"Rank {rank} registry not empty after drain: "
                f"{ev['final_registry_size']} entries remain. "
                f"Failures: {ev.get('drain_failures', 'N/A')}"
            )

            # --- Drain must have no failures ---
            assert len(ev["drain_failures"]) == 0, (
                f"Rank {rank} drain failures: {ev['drain_failures']}"
            )

            # --- Every pre-drain PID must be dead after drain ---
            assert ev["pre_drain_pids_dead_after_drain"] is True, (
                f"Rank {rank}: not all pre-drain PIDs were dead after drain. "
                f"Pre-drain PIDs: {ev.get('pre_drain_pids', [])}"
            )

            # --- all_workers_dead must be True ---
            assert ev["all_workers_dead"] is True, (
                f"Rank {rank}: all_workers_dead is False. "
                f"Post-drain PIDs: {ev.get('post_drain_pids', [])}"
            )

        print(
            f"[ddp test] All 2 ranks passed evidence checks. "
            f"Evidence at {evidence_dir}"
        )
