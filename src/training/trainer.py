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
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..model.simple_gnn import build_gnn_from_config
from ..config import DataConfig, ModelConfig, TrainingConfig

class GNNLitModule(pl.LightningModule):
    def __init__(self, model: torch.nn.Module, training_config: TrainingConfig, class_weight: torch.Tensor | None = None, batch_size: int = 32):
        super().__init__()
        self.model = model
        self.training_config = training_config
        if class_weight is not None:
            # register_buffer keeps the tensor on the module's device automatically
            self.register_buffer("class_weight", class_weight)
        else:
            self.class_weight = None
        self.loss_fn = None  # lazy init in forward/step to ensure device-correct weights
        # use provided/defined batch size for logging to avoid ambiguous inference warnings
        self.batch_size = int(batch_size)

    def _get_loss(self):
        if self.loss_fn is None:
            if self.class_weight is not None:
                self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weight)
            else:
                self.loss_fn = nn.CrossEntropyLoss()
        return self.loss_fn

    def forward(self, batch):
        return self.model(batch)

    def _get_batch_size(self, batch) -> int:
        """Infer batch size for common batch types (PyG Batch, tensors, lists)."""
        try:
            # PyG Batch exposes num_graphs
            if hasattr(batch, "num_graphs"):
                return int(batch.num_graphs)
            # PyG sometimes has a `batch` tensor mapping nodes->graph
            if hasattr(batch, "batch"):
                b = getattr(batch, "batch")
                if hasattr(b, "max"):
                    return int(b.max().item()) + 1
                return int(len(b))
            # Typical labelled batch with `y` tensor
            if hasattr(batch, "y"):
                y = batch.y
                if isinstance(y, torch.Tensor):
                    return int(y.size(0))
                return int(len(y))
            # Fallback to len()
            return int(len(batch))
        except Exception:
            return 1

    def _prepare_target_indices(self, y):
        """
        Accept y that may be:
         - scalar class indices (shape (N,) or (,))
         - one-hot / probability vectors (shape (N, C) or (C,))
        Return a 1D LongTensor of class indices.
        Assumes the last index corresponds to the "negative" class when vectors are used.
        """
        if isinstance(y, torch.Tensor):
            if y.dim() == 0:
                return y.view(-1).long()
            if y.dim() == 1:
                return y.view(-1).long()
            # multi-dim: treat last dimension as class probabilities / one-hot
            return torch.argmax(y, dim=-1).view(-1).long()
        else:
            # numpy array / list / other
            arr = np.array(y)
            if arr.ndim == 0:
                return torch.tensor([int(arr)], dtype=torch.long)
            if arr.ndim == 1:
                return torch.tensor(arr, dtype=torch.long).view(-1)
            # multi-dim: argmax along last axis
            idxs = np.argmax(arr, axis=-1)
            return torch.tensor(idxs, dtype=torch.long).view(-1)

    def training_step(self, batch, batch_idx):
        logits = self(batch)
        y = self._prepare_target_indices(batch.y).to(logits.device)
        loss = self._get_loss()(logits, y)

        # compute binary-style precision/recall/F1/F3 treating last class as "negative"
        precision, recall, f1, f3 = self._binary_metrics(logits, y)

        bs = self.batch_size
        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
        self.log("train/precision", precision, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)
        self.log("train/recall", recall, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)
        self.log("train/f1", f1, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)
        self.log("train/f3", f3, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)
        return loss

    def validation_step(self, batch, batch_idx):
        logits = self(batch)
        y = self._prepare_target_indices(batch.y).to(logits.device)
        loss = self._get_loss()(logits, y)
        precision, recall, f1, f3 = self._binary_metrics(logits, y)
        bs = self.batch_size
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
        self.log("val/precision", precision, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)
        self.log("val/recall", recall, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)
        self.log("val/f1", f1, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)
        self.log("val/f3", f3, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)

    def test_step(self, batch, batch_idx):
        logits = self(batch)
        y = self._prepare_target_indices(batch.y).to(logits.device)
        loss = self._get_loss()(logits, y)
        precision, recall, f1, f3 = self._binary_metrics(logits, y)
        bs = self.batch_size
        self.log("test/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
        self.log("test/precision", precision, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)
        self.log("test/recall", recall, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)
        self.log("test/f1", f1, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)
        self.log("test/f3", f3, prog_bar=False, on_step=False, on_epoch=True, batch_size=bs)


    def configure_optimizers(self):
        cfg = self.training_config
        if getattr(cfg, "optimizer", "adam").lower() == "adam":
            opt = torch.optim.Adam(self.parameters(), lr=getattr(cfg, "lr", 1e-3))
        elif cfg.optimizer.lower() == "sgd":
            opt = torch.optim.SGD(self.parameters(), lr=getattr(cfg, "lr", 1e-3), momentum=0.9)
        else:
            opt = torch.optim.Adam(self.parameters(), lr=getattr(cfg, "lr", 1e-3))

        if getattr(cfg, "scheduler", None):
            # simple ReduceLROnPlateau as a default example
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
            return {"optimizer": opt, "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss"}}
        return opt
    def _binary_metrics(self, logits: torch.Tensor, y: torch.Tensor):
        """
        Treat last class (num_classes-1) as the negative class.
        Compute precision, recall, F1 and F3 for the binary task 'positive' vs 'negative'
        where positive = (pred != neg_idx) and true positive = (y != neg_idx).
        Returns plain Python floats (suitable for logging).
        """
        eps = 1e-8
        num_classes = int(logits.size(1))
        neg_idx = num_classes - 1
        preds = torch.argmax(logits, dim=1)

        # Option A: threshold-based positive decision using probability of class 0 (amphetamine)
        # If a positive_threshold is defined on the training config, use it; otherwise fall back
        # to the original argmax-based rule (predicted class != negative index).
        threshold = self.training_config.positive_threshold

        
        # compute probabilities (softmax) and use index 0 as the positive class probability
        probs = torch.softmax(logits, dim=1)
        preds_pos = (probs[:, 0] >= threshold)

        true_pos = (y[:, 0] == 1)

        TP = int(((preds_pos) & (true_pos)).sum().item())
        FP = int(((preds_pos) & (~true_pos)).sum().item())
        FN = int(((~preds_pos) & (true_pos)).sum().item())

        precision = float(TP / (TP + FP + eps))
        recall = float(TP / (TP + FN + eps))
        f1 = float((2 * precision * recall) / (precision + recall + eps))
        beta = 3.0
        f3 = float(((1 + beta ** 2) * precision * recall) / ((beta ** 2) * precision + recall + eps))

        return precision, recall, f1, f3
def compute_class_weight_from_dataset(dataset, false_negative_penalty: float = 1.0):
    """
    Compute class weights suitable for nn.CrossEntropyLoss.
    Handles scalar labels (class indices) and vector labels (one-hot/probabilities).
    Assumes that when labels are vectors the last index corresponds to the "negative" class.
    Returns a tensor of shape (num_classes,) with dtype float32.
    """
    counts = {}
    max_idx = -1
    total = 0

    for i in range(len(dataset)):
        data = dataset[i]
        y = None
        for attr in ("y", "label", "labels", "target"):
            if hasattr(data, attr):
                y = getattr(data, attr)
                break
        if y is None:
            raise RuntimeError("Could not find label attribute in dataset items.")

        # determine class index for this item
        try:
            if hasattr(y, "dim") and getattr(y, "dim")() > 0:
                # tensor with dimension > 0
                if y.dim() == 1:
                    # 1D: could be scalar-per-sample list, treat as index per element
                    # but here treat as a vector -> argmax over classes
                    class_idx = int(torch.argmax(y).item()) if y.numel() > 1 else int(y.view(-1).long().item())
                else:
                    class_idx = int(torch.argmax(y, dim=-1).item())
            else:
                # numpy array / scalar-like or 0-dim tensor
                arr = np.array(y)
                if arr.ndim == 0:
                    class_idx = int(arr)
                elif arr.ndim == 1:
                    if arr.size == 1:
                        class_idx = int(arr.item())
                    else:
                        class_idx = int(np.argmax(arr))
                else:
                    class_idx = int(np.argmax(arr, axis=-1))
        except Exception:
            # fallback: try to coerce to int
            try:
                class_idx = int(y.item()) if hasattr(y, "item") else int(y)
            except Exception:
                # can't interpret label -> skip
                continue

        counts[class_idx] = counts.get(class_idx, 0) + 1
        max_idx = max(max_idx, class_idx)
        total += 1

    if total == 0:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)

    num_classes = max_idx + 1

    # build counts array
    count_arr = np.zeros(num_classes, dtype=np.float64)
    for idx, c in counts.items():
        if 0 <= idx < num_classes:
            count_arr[idx] = c

    # if only one class seen, provide a safe default
    if num_classes == 1:
        return torch.tensor([1.0], dtype=torch.float32)

    # assume last index is the negative class
    neg_idx = num_classes - 1
    neg_count = count_arr[neg_idx]

    weights = np.ones(num_classes, dtype=np.float32)

    eps = 1e-6
    if neg_count <= 0:
        # no negatives observed: penalize positives heavily
        for c in range(num_classes - 1):
            weights[c] = float(10.0 * false_negative_penalty)
        weights[neg_idx] = 1.0
        return torch.tensor(weights, dtype=torch.float32)

    # for positive classes (all except last) use inverse-frequency scaled by false_negative_penalty
    for c in range(num_classes - 1):
        if count_arr[c] <= 0:
            weights[c] = float(10.0 * false_negative_penalty)
        else:
            weights[c] = float((neg_count / (count_arr[c] + eps)) * false_negative_penalty)

    # keep negative class weight as 1.0 (baseline)
    weights[neg_idx] = 1.0
    return torch.tensor(weights, dtype=torch.float32)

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
):
    """
    Programmatic training entrypoint. Preferred API: provide dataclass instances.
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

    # Read false-negative penalty from the training config (moved from model config).
    penalty = training_cfg.false_negative_penalty_factor

    # Prefer using datamodule-provided metadata to avoid rescanning the LMDB dataset.
    class_weight = None
    try:
        train_meta = getattr(dm, "split_meta", {}).get("train")
        if train_meta:
            class_weight = compute_class_weight_from_meta(train_meta, false_negative_penalty=penalty)
            print("[train_from_configs] Using class weights computed from datamodule metadata (train split).")
        else:
            # fallback to scanning dataset (slow)
            class_weight = compute_class_weight_from_dataset(dm.datasets["train"], false_negative_penalty=penalty)
            print("[train_from_configs] Datamodule metadata not available for train split; computed class weights by scanning dataset.")
    except Exception as exc:
        print(f"[train_from_configs] Warning computing class weights from metadata: {exc}; falling back to scanning dataset.")
        class_weight = compute_class_weight_from_dataset(dm.datasets["train"], false_negative_penalty=penalty)
    except Exception:
        class_weight = None

    # attempt to get featurizer metadata from datamodule and pass to model builder
    norm_vec = None
    max_dbe = None
    meta = dm.featurizer_meta
    norm_vec = meta.get("norm_vec_formula_elements")
    max_dbe = meta.get("max_dbe_val")


    model = build_gnn_from_config(model_cfg, norm_vec_formula_elements=norm_vec, max_dbe_val=max_dbe)
    lit = GNNLitModule(model, training_cfg, class_weight=class_weight, batch_size=data_cfg.batch_size)

    ckpt_cb = ModelCheckpoint(monitor="val/loss", mode="min", save_top_k=1, filename="best-{epoch:02d}-{val/loss:.4f}")
    lr_cb = LearningRateMonitor(logging_interval="epoch")
    logger = CSVLogger(save_dir="logs", name="gnn_run")

    trainer = pl.Trainer(
        max_epochs=training_cfg.epochs,
        accelerator="auto",
        devices="auto",
        callbacks=[ckpt_cb, lr_cb],
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )

    trainer.fit(lit, datamodule=dm)
    trainer.test(lit, datamodule=dm)
    return trainer, lit, dm