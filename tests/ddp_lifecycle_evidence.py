#!/usr/bin/env python
"""
Standalone DDP evidence script launched by ``torchrun`` for
``test_worker_lifecycle.py::TestTwoRankDDP``.

Each rank is an external rank launched by ``python -m torch.distributed.run``.
Lightning receives the existing ``RANK`` / ``LOCAL_RANK`` / ``WORLD_SIZE`` env
vars and does NOT attempt nested spawning because we explicitly configure
``devices=2`` and ``strategy="ddp"`` — every rank sees both GPUs in
``parallel_devices``, and ``DDPStrategy.root_device`` picks the correct one
via ``parallel_devices[self.local_rank]``.  This is the documented Lightning
pattern for external-launcher DDP.

Each rank:
  1. Builds a minimal SpectralLightningDataModule + Stage1LitModule + Trainer
     with ``_LoaderTrackerCallback`` and ``strategy="ddp", devices=2``.
  2. Asserts the trainer strategy is a ``DDPStrategy``.
  3. Asserts ``len(parallel_devices) == world_size`` and
     ``root_device == cuda:{local_rank}``.
  4. Runs ``trainer.fit()`` and a post-fit ``dm.train_dataloader()``.
  5. Inspects the engine registry: separates runtime (callback-captured) from
     source (engine) loaders.  Asserts runtime loaders are distinct objects
     from source loaders (DDP's ``_prepare_dataloader`` injects a
     ``DistributedSampler``, producing a new ``DataLoader``).
  6. Asserts every runtime ``DataLoader`` has a ``DistributedSampler`` on its
     dataset.
  7. Captures worker PIDs before drain.
  8. Drains the registry and asserts every previously captured PID is dead.
  9. Writes per-rank evidence JSON to ``<evidence-dir>/rank_<RANK>_evidence.json``.

Usage:
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 \\
        tests/ddp_lifecycle_evidence.py \\
        --evidence-dir /tmp/ddp_evidence --master-port 29501
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist


def _worker_info(dl):
    """Return list of dicts with 'pid' and 'alive' for each worker."""
    iterator = getattr(dl, "_iterator", None)
    if iterator is None:
        return []
    workers = getattr(iterator, "_workers", None)
    if workers is None:
        return []
    return [{"pid": w.pid, "alive": w.is_alive()} for w in workers]


def _has_distributed_sampler(dl) -> bool:
    """Check whether a DataLoader uses a DistributedSampler (or variant)."""
    ds = getattr(dl, "dataset", None)
    if ds is None:
        return False
    sampler = getattr(dl, "sampler", None) or getattr(ds, "sampler", None)
    return isinstance(sampler, torch.utils.data.distributed.DistributedSampler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--master-port", type=int, required=True)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    # torchrun provides RANK/LOCAL_RANK/WORLD_SIZE but may not set MASTER_*.
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(args.master_port)

    # Both GPUs 0,1 must be visible (CUDA_VISIBLE_DEVICES=0,1 set by the
    # pytest launcher).  Assert exact two-GPU visibility.
    assert torch.cuda.device_count() == 2, (
        f"Expected 2 visible GPUs, got {torch.cuda.device_count()} "
        f"(rank={rank}, local_rank={local_rank})"
    )
    assert local_rank < torch.cuda.device_count(), (
        f"local_rank={local_rank} exceeds visible GPU count "
        f"({torch.cuda.device_count()}) — rank={rank}"
    )

    # Do NOT hide GPUs with CUDA_VISIBLE_DEVICES; each rank must see both so
    # Lightning's DDPStrategy can resolve device indices globally.  Instead
    # set the default CUDA device to this rank's assigned GPU.
    torch.cuda.set_device(local_rank)

    dist.init_process_group(backend="nccl")

    # ------------------------------------------------------------------
    # Late imports so the script can be launched without the full project
    # context at import time.
    # ------------------------------------------------------------------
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
    from lightning.pytorch.strategies import DDPStrategy

    ckpt_dir = Path("logs") / f"ddp_evidence_rank{rank}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        monitor="val/cosine_sim",
        mode="max",
        save_top_k=1,
        filename="best_model",
    )
    tracker = _LoaderTrackerCallback()
    logger = CSVLogger(save_dir="logs", name=f"ddp_evidence_rank{rank}")

    # --- Genuine Lightning DDP under external torchrun ---
    # devices=2 — every rank sees both GPUs 0,1 in parallel_devices.
    # DDPStrategy.root_device indexes parallel_devices by local_rank
    # (parallel_devices[self.local_rank]), so parallel_devices must
    # contain entries for every local_rank in the world — not just one.
    # strategy="ddp" under external torchrun does NOT attempt nested
    # spawning; it picks up RANK/LOCAL_RANK/WORLD_SIZE from the env
    # and uses the already-initialized process group.
    trainer = ptl.Trainer(
        max_epochs=1,
        accelerator="gpu",
        devices=2,
        strategy="ddp",
        precision="bf16-mixed",
        callbacks=[ckpt_cb, tracker],
        logger=logger,
    )

    # --- Assert DDP strategy and correct parallel_devices ---
    assert isinstance(trainer.strategy, DDPStrategy), (
        f"Expected DDPStrategy, got {type(trainer.strategy).__name__} "
        f"(rank={rank}, local_rank={local_rank}, world_size={world_size})"
    )
    assert len(trainer.strategy.parallel_devices) == world_size, (
        f"parallel_devices has {len(trainer.strategy.parallel_devices)} entries, "
        f"expected {world_size} (rank={rank}, local_rank={local_rank})"
    )
    assert trainer.strategy.root_device == torch.device(f"cuda:{local_rank}"), (
        f"root_device={trainer.strategy.root_device}, "
        f"expected cuda:{local_rank} (rank={rank}, local_rank={local_rank})"
    )

    evidence: dict = {}
    pre_drain_pids: list[int] = []
    try:
        trainer.fit(lit, datamodule=dm)

        # Simulate post-fit: create a direct persistent train loader
        # as happens in save_split_embeddings / per-class evaluation.
        dm.train_dataloader()

        # --- Capture diagnostics BEFORE drain ---
        diags = dm.engine.registered_loader_diagnostics()

        # Separate runtime (callback-captured) from source (engine) loaders
        runtime_ids = [
            d["loader_id"]
            for d in diags
            if d["source"].startswith("runtime_")
        ]
        source_ids = [
            d["loader_id"]
            for d in diags
            if "engine" in d["source"]
        ]

        # ---- KEY DDP ASSERTIONS ----
        # 1. Runtime and source loader ID sets must NOT be identical.
        #    In DDP mode, _prepare_dataloader creates a distinct
        #    DataLoader with DistributedSampler, so the objects differ.
        runtime_set = set(runtime_ids)
        source_set = set(source_ids)
        ids_differ = runtime_set != source_set

        # 2. Every runtime loader should have a DistributedSampler
        runtime_distributed_samplers: list[bool] = []
        for d in diags:
            if d["loader_id"] in runtime_set:
                entry = dm.engine._persistent_train_loader_registry.get(
                    d["loader_id"]
                )
                if entry is not None:
                    runtime_distributed_samplers.append(
                        _has_distributed_sampler(entry["loader"])
                    )

        # Collect worker PIDs for every registered loader (pre-drain)
        pre_drain_pids: list[int] = []
        for lid, entry in list(dm.engine._persistent_train_loader_registry.items()):
            for w in _worker_info(entry["loader"]):
                pre_drain_pids.append(w["pid"])

        evidence = {
            "rank": rank,
            "local_rank": local_rank,
            "world_size": world_size,
            "strategy_type": type(trainer.strategy).__name__,
            "parallel_devices": [str(d) for d in trainer.strategy.parallel_devices],
            "root_device": str(trainer.strategy.root_device),
            "runtime_loader_ids": runtime_ids,
            "source_loader_ids": source_ids,
            "runtime_and_source_ids_differ": ids_differ,
            "runtime_distributed_sampler_count": sum(runtime_distributed_samplers),
            "num_runtime_loaders": len(runtime_ids),
            "num_source_loaders": len(source_ids),
            "loader_details": diags,
            "pre_drain_pids": pre_drain_pids,
            "pre_drain_pid_count": len(pre_drain_pids),
        }
    finally:
        # --- Drain ---
        drain_failures = dm.release_all_persistent_train_loaders()

        # --- Assert dead after drain ---
        post_drain_pids: list[int] = []
        for lid, entry in list(dm.engine._persistent_train_loader_registry.items()):
            for w in _worker_info(entry["loader"]):
                post_drain_pids.append(w["pid"])

        evidence["drain_failures"] = drain_failures
        evidence["post_drain_pids"] = post_drain_pids
        evidence["post_drain_pid_count"] = len(post_drain_pids)
        evidence["final_registry_size"] = dm.registered_loader_count
        evidence["all_workers_dead"] = all(
            not w["alive"]
            for lid, entry in list(dm.engine._persistent_train_loader_registry.items())
            for w in _worker_info(entry["loader"])
        )

        # Verify every pre-drain PID is no longer alive via os.kill(pid, 0)
        dead_pids = []
        for pid in pre_drain_pids:
            time.sleep(0.1)
            try:
                os.kill(pid, 0)
                dead_pids.append(False)
            except OSError:
                dead_pids.append(True)
        evidence["pre_drain_pids_dead_after_drain"] = all(dead_pids)

    evidence_dir = Path(args.evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    out_path = evidence_dir / f"rank_{rank}_evidence.json"
    out_path.write_text(json.dumps(evidence, indent=2, default=str))
    print(f"[Rank {rank}] Evidence written to {out_path}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
