import argparse
import torch
# Enable Tensor Core mixed-precision matmul for better throughput.
# Choose "medium" (safer) or "high" (faster, less precise).
try:
    torch.set_float32_matmul_precision("medium")  # or "high"
except Exception:
    # older PyTorch / unsupported backends will raise — ignore safely
    pass
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping, Callback
from lightning.pytorch.loggers import CSVLogger
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..model.simple_gnn import SimpleGNNClassifier
from ..config import DataConfig, ModelConfig, TrainingConfig
import json
from dataclasses import asdict
import torchmetrics as tm
import polars as polars

class GNNLitModule(pl.LightningModule):
    def __init__(self, model: torch.nn.Module, training_config: TrainingConfig, class_weight: torch.Tensor | None = None, batch_size: int = 32):
        super().__init__()
        self.model = model
        self.training_config = training_config
        if class_weight is not None:
            class_weight = class_weight.float()
            # register_buffer keeps the tensor on the module's device automatically
            self.register_buffer("class_weight", class_weight)
            print(f"[GNNLitModule] Using provided class weights: {self.class_weight}")
        else:
            self.class_weight = None
            print("[GNNLitModule] No class weights provided; using unweighted loss.")
        self.loss_fn = None  # lazy init in forward/step to ensure device-correct weights
        # use provided/defined batch size for logging to avoid ambiguous inference warnings
        self.batch_size = int(batch_size)

        # Binary metrics over the derived task: positive = any class except the last (negative index).
        # We accumulate states across steps and compute once per epoch to ensure correct epoch metrics.
        def metric_set(threshold: float):
            return nn.ModuleDict(
                dict(
                    precision=tm.Precision(task="binary", threshold=threshold),
                    recall=tm.Recall(task="binary", threshold=threshold),
                    auroc=tm.AUROC(task="binary"),
                    specificity=tm.Specificity(task="binary", threshold=threshold),
                    f1=tm.F1Score(task="binary", threshold=threshold),
                    f3=tm.FBetaScore(beta=3.0, task="binary", threshold=threshold),
                )
            )

        thr = float(self.training_config.positive_threshold)
        # Avoid clashing with nn.Module.train attribute by using non-reserved keys.
        self.metrics = nn.ModuleDict({
            "train_split": metric_set(thr),
            "val_split": metric_set(thr),
            "test_split": metric_set(thr),
        })
        # Centralized mapping keeps call sites clean and prevents typos drifting.
        self._split_key = {"train": "train_split", "val": "val_split", "test": "test_split"}

        # Track label presence to fail fast when a split lacks positives/negatives in an epoch.
        self._label_counts: Dict[str, Dict[str, int]] = {
            "train": {"pos": 0, "neg": 0},
            "val": {"pos": 0, "neg": 0},
            "test": {"pos": 0, "neg": 0},
        }

        # Hold last computed epoch metrics for JSON writer callback.
        self.last_epoch_metrics: Dict[str, Dict[str, float]] = {"train": {}, "val": {}, "test": {}}

        # Buffer for test predictions
        self.test_step_outputs = []

    def _get_loss(self):
        if self.loss_fn is None:
            if self.class_weight is not None:
                self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weight)
            else:
                self.loss_fn = nn.CrossEntropyLoss()
        return self.loss_fn

    def forward(self, batch):
        return self.model(batch)

    def _update_metrics(self, split: str, logits: torch.Tensor, y: torch.Tensor):
        """
        Convert multiclass (last index = negative) into binary targets, and update TorchMetrics.
        Using 1 - P(negative) as the positive probability avoids assuming a single positive class.
        """
        probs = torch.softmax(logits, dim=1)
        neg_idx = probs.size(1) - 1
        probs_pos = 1.0 - probs[:, neg_idx]

        # y may be class indices or one-hot; normalize to index then to binary {0,1}.
        if y.dim() > 1 and y.size(1) > 1:
            y_idx = y.argmax(dim=1)
        else:
            y_idx = y.view(-1).long()
            
        y_bin = (y_idx != neg_idx).to(torch.int)

        # Count labels to detect degenerate epochs that would yield undefined metrics.
        self._label_counts[split]["pos"] += int(y_bin.sum().item())
        self._label_counts[split]["neg"] += int((y_bin == 0).sum().item())

        m = self.metrics[self._split_key[split]]
        
        # Use .update() to accumulate state without computing the batch-level metric.
        # This avoids "No positive samples" warnings on unlucky batches and improves speed.
        m["precision"].update(probs_pos, y_bin)
        m["recall"].update(probs_pos, y_bin)
        m["auroc"].update(probs_pos, y_bin)
        m["specificity"].update(probs_pos, y_bin)
        m["f1"].update(probs_pos, y_bin)
        m["f3"].update(probs_pos, y_bin)

    def training_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.to(logits.device)
        loss = self._get_loss()(logits, y)
        self._update_metrics("train", logits, y)
        bs = self.batch_size
        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs, sync_dist=True)
        return loss

    def on_train_epoch_end(self):
        self._finalize_epoch_split("train")

    def validation_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.to(logits.device)
        loss = self._get_loss()(logits, y)
        self._update_metrics("val", logits, y)
        bs = self.batch_size
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs, sync_dist=True)

    def on_validation_epoch_end(self):
        self._finalize_epoch_split("val")

    def test_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.to(logits.device)
        loss = self._get_loss()(logits, y)
        self._update_metrics("test", logits, y)
        bs = self.batch_size
        self.log("test/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs, sync_dist=True)

        # Collect predictions
        if not hasattr(batch, "spectrum_id"):
            raise RuntimeError("Batch missing 'spectrum_id'. Ensure DataModule provides it for test output.")
        
        ids = batch.spectrum_id
        if isinstance(ids, torch.Tensor):
            ids = ids.cpu()
            
        self.test_step_outputs.append({
            "logits": logits.detach().cpu(),
            "y": y.detach().cpu(),
            "ids": ids
        })

    def on_test_epoch_end(self):
        self._finalize_epoch_split("test")
        
        if not self.test_step_outputs:
            return

        # Aggregate results
        all_logits = torch.cat([x["logits"] for x in self.test_step_outputs])
        all_y = torch.cat([x["y"] for x in self.test_step_outputs])
        
        first_ids = self.test_step_outputs[0]["ids"]
        if isinstance(first_ids, torch.Tensor):
            all_ids = torch.cat([x["ids"] for x in self.test_step_outputs]).numpy()
        else:
            all_ids = [item for x in self.test_step_outputs for item in x["ids"]]

        probs = torch.softmax(all_logits, dim=1).numpy()
        preds = all_logits.argmax(dim=1).numpy()
        
        # Normalize targets
        if all_y.dim() > 1 and all_y.size(1) > 1:
            targets = all_y.argmax(dim=1).numpy()
        else:
            targets = all_y.view(-1).long().numpy()

        data = {
            "spectrum_id": all_ids,
            "target": targets,
            "prediction": preds
        }
        for i in range(probs.shape[1]):
            data[f"prob_class_{i}"] = probs[:, i]
            
        df = polars.DataFrame(data)
        
        if self.logger and self.logger.log_dir:
            out_path = Path(self.logger.log_dir) / "test_predictions.parquet"
            df.write_parquet(out_path)
            print(f"[GNNLitModule] Saved test predictions to {out_path}")
        
        self.test_step_outputs.clear()

    def _finalize_epoch_split(self, split: str):
        """
        Compute and log epoch metrics, fail fast if split lacked both classes, and reset state.
        Crashing early prevents silently writing misleading metrics downstream.
        """
        counts = self._label_counts[split]
        if counts["pos"] == 0 or counts["neg"] == 0:
            raise RuntimeError(f"{split} epoch {self.current_epoch}: needs both positive and negative samples; got {counts}.")

        m = self.metrics[self._split_key[split]]
        precision = m["precision"].compute().item()
        recall = m["recall"].compute().item()
        auroc = m["auroc"].compute().item()
        specificity = m["specificity"].compute().item()
        f1 = m["f1"].compute().item()
        f3 = m["f3"].compute().item()

        out = {
            "precision": precision,
            "recall": recall,
            "auroc": auroc,
            "fpr": float(1.0 - specificity),
            "f1": f1,
            "f3": f3,
        }

        for k, v in out.items():
            self.log(f"{split}/{k}", v, on_step=False, on_epoch=True, prog_bar=(split != "train"), sync_dist=True)

        self.last_epoch_metrics[split] = out

        # Reset states to avoid leakage into next epoch.
        for metric in m.values():
            metric.reset()
        self._label_counts[split] = {"pos": 0, "neg": 0}

    def configure_optimizers(self):
        cfg = self.training_config
        if cfg.optimizer.lower() == "adam":
            opt = torch.optim.Adam(self.parameters(), lr=cfg.lr)
        elif cfg.optimizer.lower() == "sgd":
            opt = torch.optim.SGD(self.parameters(), lr=cfg.lr, momentum=0.9)
        else:
            opt = torch.optim.Adam(self.parameters(), lr=cfg.lr)
        return opt

# Persist final metrics next to metrics.csv for robust, script-friendly reading.
class FinalMetricsWriter(Callback):
    def on_fit_end(self, trainer: pl.Trainer, pl_module: GNNLitModule):
        log_dir = Path(trainer.logger.log_dir) if trainer.logger is not None else None
        if log_dir is None:
            # Without a logger, downstream tools cannot locate results; fail fast.
            raise RuntimeError("No logger configured; cannot determine output directory for final metrics.")
        payload = {
            "train": pl_module.last_epoch_metrics.get("train"),
            "val": pl_module.last_epoch_metrics.get("val"),
            "hparams": dict(pl_module.training_config.__dict__),
            "epoch": pl_module.current_epoch,
        }
        if not payload["train"] or not payload["val"]:
            raise RuntimeError("Missing final train/val metrics; ensure validation runs and metrics compute.")
        (log_dir / "final_metrics.json").write_text(json.dumps(payload, indent=2))

    def on_test_end(self, trainer: pl.Trainer, pl_module: GNNLitModule):
        log_dir = Path(trainer.logger.log_dir) if trainer.logger is not None else None
        if log_dir is None:
            raise RuntimeError("No logger configured; cannot determine output directory for final test metrics.")
        payload = {
            "test": pl_module.last_epoch_metrics.get("test"),
            "epoch": pl_module.current_epoch,
        }
        if not payload["test"]:
            raise RuntimeError("Missing final test metrics; ensure test loop ran.")
        (log_dir / "final_test_metrics.json").write_text(json.dumps(payload, indent=2))

def compute_class_weight_from_meta(meta: dict, false_negative_penalty: float = 1.0):
    """
    Compute class weights from metadata written by the datamodule (meta contains 'counts' or explicit fields).
    """
    if not meta:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)

    counts = meta.get("counts", {})
    # counts keys might be strings; normalize to ints
    norm_counts = {}
    max_idx = -1
    total = meta.get("total", None)
    if isinstance(counts, dict) and counts:
        for k, v in counts.items():
            try:
                ik = int(k)
            except Exception:
                continue
            norm_counts[ik] = int(v)
            max_idx = max(max_idx, ik)
    # If meta provides num_classes or neg_count directly, use those
    if max_idx == -1:
        num_classes = meta.get("num_classes")
        if num_classes is None:
            # fallback: assume binary with last index = 1
            num_classes = 2
        max_idx = num_classes - 1

    num_classes = meta.get("num_classes", max_idx + 1)
    neg_idx = num_classes - 1

    # build count array
    count_arr = np.zeros(num_classes, dtype=np.float64)
    for idx, c in norm_counts.items():
        if 0 <= idx < num_classes:
            count_arr[idx] = c

    # if total not provided, sum counts
    if total is None:
        total = int(count_arr.sum())

    # safe defaults
    if total == 0:
        return torch.tensor([1.0] * max(2, num_classes), dtype=torch.float32)

    neg_count = meta.get("neg_count", None)
    if neg_count is None:
        neg_count = int(count_arr[neg_idx]) if 0 <= neg_idx < len(count_arr) else 0

    weights = np.ones(num_classes, dtype=np.float32)
    eps = 1e-6

    if neg_count <= 0:
        for c in range(num_classes - 1):
            weights[c] = float(10.0 * false_negative_penalty)
        weights[neg_idx] = 1.0
        return torch.tensor(weights, dtype=torch.float32)

    for c in range(num_classes - 1):
        if count_arr[c] <= 0:
            weights[c] = float(10.0 * false_negative_penalty)
        else:
            weights[c] = float((neg_count / (count_arr[c] + eps)) * false_negative_penalty)

    weights[neg_idx] = 1.0
    return torch.tensor(weights, dtype=torch.float32)

def train_from_configs(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    training_cfg: TrainingConfig,
    spectral_library: Path,
    pubchem: Path,
    lmdb_dir: str = "data/lmdb_splits",
) -> Tuple[pl.Trainer, GNNLitModule, SpectralLightningDataModule]:
    """
    Programmatic training entrypoint. Preferred API: provide dataclass instances.

    Modified: Save bounds_meta.json and configs_used.json BEFORE training starts,
    so they exist even if training fails early.
    """
    # ensure model has fields expected by model builder: copy necessary data fields
    model_cfg.formula_length = data_cfg.formula_length
    model_cfg.graph_type = data_cfg.graph_type

    dm = SpectralLightningDataModule(
        spectral_library_path=spectral_library,
        pubchem_path=pubchem,
        data_config=data_cfg,
        batch_size=data_cfg.batch_size,
        lmdb_dir=lmdb_dir,
    )

    dm.prepare_data()
    dm.setup()

    train_meta = dm.split_meta["train"]
    class_weight = compute_class_weight_from_meta(
        train_meta,
        false_negative_penalty=training_cfg.false_negative_penalty_factor
    )
    print("[train_from_configs] Using class weights computed from datamodule metadata (train split).")

    # featurizer meta -> model
    meta = dm.featurizer_meta
    norm_vec = meta.get("norm_vec_formula_elements")
    max_dbe = meta.get("max_dbe_val")

    model = SimpleGNNClassifier(
        model_cfg,
        norm_vec_formula_elements=norm_vec,
        max_dbe_val=max_dbe
    )
    lit = GNNLitModule(model, training_cfg, class_weight=class_weight, batch_size=data_cfg.batch_size)

    # --- Create logger first to lock in version so we can derive checkpoint dir early ---
    logger = CSVLogger(save_dir="logs", name="gnn_run")
    # CHANGED: place checkpoints directly in logger.log_dir (next to metrics.csv)
    ckpt_dir = Path(logger.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- Save bounds + configs BEFORE training ---
    target_bounds_path = ckpt_dir / "bounds_meta.json"
    if not target_bounds_path.exists():
        with open(target_bounds_path, "w") as fh:
            json.dump(dm.bounds, fh, indent=2)
        print(f"[train_from_configs] (pre-fit) Wrote bounds to {target_bounds_path}")
    else:
        print(f"[train_from_configs] (pre-fit) Bounds already present at {target_bounds_path}, not overwriting.")

    configs_path = ckpt_dir / "configs_used.json"
    cfg_payload = {
        "data_config": asdict(data_cfg),
        "model_config": asdict(model_cfg),
        "training_config": asdict(training_cfg),
    }
    if not configs_path.exists():
        with open(configs_path, "w") as fh:
            json.dump(cfg_payload, fh, indent=2)
        print(f"[train_from_configs] (pre-fit) Wrote configs to {configs_path}")
    else:
        print(f"[train_from_configs] (pre-fit) Configs already present at {configs_path}, not overwriting.")

    # Callbacks: save best model as best_model.ckpt next to metrics.csv
    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        filename="best_model",  # results in best_model.ckpt
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")
    early_stop_cb = EarlyStopping(
        monitor="val/f3",
        patience=training_cfg.early_stop_patience,
        mode="max",
        min_delta=0.001,
        verbose=True
    )
    final_metrics_cb = FinalMetricsWriter()

    trainer = pl.Trainer(
        max_epochs=training_cfg.epochs,
        accelerator="auto",
        devices="auto",
        callbacks=[ckpt_cb, lr_cb, early_stop_cb, final_metrics_cb],
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )

    trainer.fit(lit, datamodule=dm)

    # CHANGED: run test using the best saved checkpoint
    if ckpt_cb.best_model_path:
        print(f"[train_from_configs] Testing with best model at {ckpt_cb.best_model_path}")
        trainer.test(lit, datamodule=dm, ckpt_path=ckpt_cb.best_model_path)
    else:
        print("[train_from_configs] No best checkpoint recorded; testing with current weights.")
        trainer.test(lit, datamodule=dm)

    return trainer, lit, dm