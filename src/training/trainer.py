import argparse
import torch
import torch.nn as nn
from pathlib import Path
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..model.simple_gnn import build_gnn_from_config
from ..config import DataConfig, ModelConfig, TrainingConfig

class GNNLitModule(pl.LightningModule):
    def __init__(self, model: torch.nn.Module, training_config: TrainingConfig, class_weight: torch.Tensor | None = None):
        super().__init__()
        self.model = model
        self.training_config = training_config
        if class_weight is not None:
            # register_buffer keeps the tensor on the module's device automatically
            self.register_buffer("class_weight", class_weight)
        else:
            self.class_weight = None
        self.loss_fn = None  # lazy init in forward/step to ensure device-correct weights

    def _get_loss(self):
        if self.loss_fn is None:
            if self.class_weight is not None:
                self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weight)
            else:
                self.loss_fn = nn.CrossEntropyLoss()
        return self.loss_fn

    def forward(self, batch):
        return self.model(batch)

    def training_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.view(-1).long()
        loss = self._get_loss()(logits, y)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train/acc", acc, prog_bar=False, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.view(-1).long()
        loss = self._get_loss()(logits, y)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val/acc", acc, prog_bar=False, on_step=False, on_epoch=True)

    def test_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.view(-1).long()
        loss = self._get_loss()(logits, y)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        self.log("test/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("test/acc", acc, prog_bar=False, on_step=False, on_epoch=True)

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

def compute_class_weight_from_dataset(dataset, false_negative_penalty: float = 1.0):
    """
    Compute class weights suitable for nn.CrossEntropyLoss.
    Assumes label values are integers 0 (negative / non-amphetamine) and 1 (positive / amphetamine).
    Returns tensor [weight_for_class_0, weight_for_class_1].
    """
    pos = 0
    neg = 0
    for i in range(len(dataset)):
        data = dataset[i]
        y = None
        for attr in ("y", "label", "labels", "target"):
            if hasattr(data, attr):
                y = getattr(data, attr)
                break
        if y is None:
            raise RuntimeError("Could not find label attribute in dataset items.")
        try:
            yi = int(y.item()) if hasattr(y, "item") else int(y)
        except Exception:
            yi = int(y)
        if yi == 1:
            pos += 1
        else:
            neg += 1

    pos = max(pos, 0)
    neg = max(neg, 0)

    # safe fallbacks
    if pos == 0 and neg == 0:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)
    if pos == 0:
        # no positives: avoid zero division — penalize positives heavily
        return torch.tensor([1.0, float(10.0 * false_negative_penalty)], dtype=torch.float32)
    if neg == 0:
        return torch.tensor([float(10.0), 1.0], dtype=torch.float32)

    # inverse frequency for positive class, scaled by false_negative_penalty
    w_pos = (neg / pos) * float(false_negative_penalty)
    w_neg = 1.0
    return torch.tensor([w_neg, float(w_pos)], dtype=torch.float32)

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
    model_cfg.formula_length = getattr(data_cfg, "formula_length", getattr(model_cfg, "formula_length", None))
    model_cfg.graph_type = getattr(data_cfg, "graph_type", getattr(model_cfg, "graph_type", None))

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
    penalty = getattr(training_cfg, "false_negative_penalty_factor", 1.0)
    class_weight = compute_class_weight_from_dataset(dm.datasets["train"], false_negative_penalty=penalty)

    model = build_gnn_from_config(model_cfg)
    lit = GNNLitModule(model, training_cfg, class_weight=class_weight)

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