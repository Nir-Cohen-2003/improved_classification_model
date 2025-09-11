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
from typing import Tuple
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.loggers import CSVLogger
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..model.simple_gnn import SimpleGNNClassifier
from ..config import DataConfig, ModelConfig, TrainingConfig
from ..config import load_dataclass_yaml
import yaml
from dataclasses import asdict

class GNNLitModule(pl.LightningModule):
    def __init__(self, model: torch.nn.Module, training_config: TrainingConfig, class_weight: torch.Tensor | None = None, batch_size: int = 32, prediction_head: str = "classification"):
        super().__init__()
        self.model = model
        self.training_config = training_config
        self.prediction_head = prediction_head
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

        # epoch-level counters for aggregated metrics (kept as buffers to follow device)
        self.register_buffer("train_TP", torch.tensor(0, dtype=torch.long))
        self.register_buffer("train_FP", torch.tensor(0, dtype=torch.long))
        self.register_buffer("train_FN", torch.tensor(0, dtype=torch.long))

        self.register_buffer("val_TP", torch.tensor(0, dtype=torch.long))
        self.register_buffer("val_FP", torch.tensor(0, dtype=torch.long))
        self.register_buffer("val_FN", torch.tensor(0, dtype=torch.long))

        self.register_buffer("test_TP", torch.tensor(0, dtype=torch.long))
        self.register_buffer("test_FP", torch.tensor(0, dtype=torch.long))
        self.register_buffer("test_FN", torch.tensor(0, dtype=torch.long))

    def _get_loss(self):
        if self.loss_fn is None:
            if self.prediction_head == "classification":
                if self.class_weight is not None:
                    self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weight)
                else:
                    self.loss_fn = nn.CrossEntropyLoss()
            elif self.prediction_head == "fingerprint":
                # Fingerprint targets are multi-label/binary per bit -> use BCEWithLogits
                self.loss_fn = nn.BCEWithLogitsLoss()
            else:
                raise ValueError(f"Unknown prediction_head: {self.prediction_head}")
        return self.loss_fn

    def forward(self, batch):
        return self.model(batch)

    def _binary_counts(self, logits: torch.Tensor, y: torch.Tensor):
        """
        Return TP, FP, FN (as plain python ints) aggregated for this batch.
        Positive decision uses probability of class 0 vs threshold from config.
        """
        # compute probabilities (softmax) and use index 0 as the positive class probability
        probs = torch.softmax(logits, dim=1)
        preds_pos = (probs[:, 0] >= self.training_config.positive_threshold)

        # Expect y to be class indices; positive if class != neg_idx
        # The original code assumed one-hot like y[:,0]==1; handle class index form:
        if y.dim() > 1 and y.size(1) > 1:
            # if y is one-hot, convert to indices
            y_idx = y.argmax(dim=1)
        else:
            y_idx = y.view(-1).long()

        neg_idx = logits.size(1) - 1
        true_pos = (y_idx != neg_idx)

        TP = int(((preds_pos) & (true_pos)).sum().item())
        FP = int(((preds_pos) & (~true_pos)).sum().item())
        FN = int(((~preds_pos) & (true_pos)).sum().item())
        return TP, FP, FN

    def training_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.to(logits.device)
        if self.prediction_head == "classification":
            loss = self._get_loss()(logits, y)
            TP, FP, FN = self._binary_counts(logits, y)
            device = self.train_TP.device
            self.train_TP += torch.tensor(TP, dtype=torch.long, device=device)
            self.train_FP += torch.tensor(FP, dtype=torch.long, device=device)
            self.train_FN += torch.tensor(FN, dtype=torch.long, device=device)
        else:  # fingerprint
            # Expect y to be shape (batch, n_bits) or (1, n_bits) per graph -> collate should stack
            yf = y.float()
            loss = self._get_loss()(logits, yf)
        bs = self.batch_size
        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)
        return loss

    def on_training_epoch_end(self):
        # compute aggregated metrics for the whole epoch
        if self.prediction_head == "classification":
            eps = 1e-8
            TP = float(self.train_TP.item())
            FP = float(self.train_FP.item())
            FN = float(self.train_FN.item())
            precision = TP / (TP + FP + eps)
            recall = TP / (TP + FN + eps)
            f1 = (2 * precision * recall) / (precision + recall + eps)
            beta = 3.0
            f3 = ((1 + beta ** 2) * precision * recall) / ((beta ** 2) * precision + recall + eps)
            self.log("train/precision", precision, prog_bar=False)
            self.log("train/recall", recall, prog_bar=False)
            self.log("train/f1", f1, prog_bar=False)
            self.log("train/f3", f3, prog_bar=False)
        else:
            # As a simple proxy metric for fingerprint regression, log mean sigmoid value and MSE
            self.log("train/avg_bit_prob", float('nan'))

    def validation_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.to(logits.device)
        if self.prediction_head == "classification":
            loss = self._get_loss()(logits, y)
            TP, FP, FN = self._binary_counts(logits, y)
            device = self.val_TP.device
            self.val_TP += torch.tensor(TP, dtype=torch.long, device=device)
            self.val_FP += torch.tensor(FP, dtype=torch.long, device=device)
            self.val_FN += torch.tensor(FN, dtype=torch.long, device=device)
        else:
            loss = self._get_loss()(logits, y.float())
        bs = self.batch_size
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)

    def on_validation_epoch_end(self):
        if self.prediction_head == "classification":
            eps = 1e-8
            TP = float(self.val_TP.item())
            FP = float(self.val_FP.item())
            FN = float(self.val_FN.item())
            precision = TP / (TP + FP + eps)
            recall = TP / (TP + FN + eps)
            f1 = (2 * precision * recall) / (precision + recall + eps)
            beta = 3.0
            f3 = ((1 + beta ** 2) * precision * recall) / ((beta ** 2) * precision + recall + eps)
            self.log("val/precision", precision, prog_bar=False)
            self.log("val/recall", recall, prog_bar=False)
            self.log("val/f1", f1, prog_bar=False)
            self.log("val/f3", f3, prog_bar=False)

    def test_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.to(logits.device)
        if self.prediction_head == "classification":
            loss = self._get_loss()(logits, y)
            TP, FP, FN = self._binary_counts(logits, y)
            device = self.test_TP.device
            self.test_TP += torch.tensor(TP, dtype=torch.long, device=device)
            self.test_FP += torch.tensor(FP, dtype=torch.long, device=device)
            self.test_FN += torch.tensor(FN, dtype=torch.long, device=device)
        else:
            loss = self._get_loss()(logits, y.float())
        bs = self.batch_size
        self.log("test/loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=bs)

    def on_test_epoch_end(self):
        if self.prediction_head == "classification":
            eps = 1e-8
            TP = float(self.test_TP.item())
            FP = float(self.test_FP.item())
            FN = float(self.test_FN.item())
            precision = TP / (TP + FP + eps)
            recall = TP / (TP + FN + eps)
            f1 = (2 * precision * recall) / (precision + recall + eps)
            beta = 3.0
            f3 = ((1 + beta ** 2) * precision * recall) / ((beta ** 2) * precision + recall + eps)
            self.log("test/precision", precision, prog_bar=False)
            self.log("test/recall", recall, prog_bar=False)
            self.log("test/f1", f1, prog_bar=False)
            self.log("test/f3", f3, prog_bar=False)

    # reset counters at epoch start
    def on_train_epoch_start(self):
        self.train_TP.zero_()
        self.train_FP.zero_()
        self.train_FN.zero_()

    def on_validation_epoch_start(self):
        self.val_TP.zero_()
        self.val_FP.zero_()
        self.val_FN.zero_()

    def on_test_epoch_start(self):
        self.test_TP.zero_()
        self.test_FP.zero_()
        self.test_FN.zero_()

    def configure_optimizers(self):
        cfg = self.training_config
        if cfg.optimizer.lower() == "adam":
            opt = torch.optim.Adam(self.parameters(), lr=cfg.lr)
        elif cfg.optimizer.lower() == "sgd":
            opt = torch.optim.SGD(self.parameters(), lr=cfg.lr, momentum=0.9)
        else:
            opt = torch.optim.Adam(self.parameters(), lr=cfg.lr)
        return opt

    def _binary_metrics(self, logits: torch.Tensor, y: torch.Tensor):
        """
        Treat last class (num_classes-1) as the negative class.
        Compute precision, recall, F1 and F3 for the binary task 'positive' vs 'negative'
        where positive = (pred != neg_idx) and true positive = (y != neg_idx).
        Returns plain Python floats (suitable for logging).
        """
        eps = 1e-8
        threshold = self.training_config.positive_threshold

        # compute probabilities (softmax) and use index 0 as the positive class probability
        probs = torch.softmax(logits, dim=1)
        preds_pos = (probs[:, 0] >= threshold)

        # Normalize expected label form: support class-index or one-hot by converting to indices.
        if y.dim() > 1 and y.size(1) > 1:
            y_idx = y.argmax(dim=1)
        else:
            y_idx = y.view(-1).long()

        neg_idx = logits.size(1) - 1
        true_pos = (y_idx != neg_idx)

        TP = int(((preds_pos) & (true_pos)).sum().item())
        FP = int(((preds_pos) & (~true_pos)).sum().item())
        FN = int(((~preds_pos) & (true_pos)).sum().item())

        precision = float(TP / (TP + FP + eps))
        recall = float(TP / (TP + FN + eps))
        f1 = float((2 * precision * recall) / (precision + recall + eps))
        beta = 3.0
        f3 = float(((1 + beta ** 2) * precision * recall) / ((beta ** 2) * precision + recall + eps))

        return precision, recall, f1, f3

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
    lit = GNNLitModule(model, training_cfg, class_weight=class_weight, batch_size=data_cfg.batch_size, prediction_head="classification")

    # --- Create logger first to lock in version so we can derive checkpoint dir early ---
    logger = CSVLogger(save_dir="logs", name="gnn_run")
    # CHANGED: place checkpoints directly in logger.log_dir (next to metrics.csv)
    ckpt_dir = Path(logger.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- Save bounds + configs BEFORE training ---
    # Use YAML for human-editable outputs (aligns with repository config helpers).
    target_bounds_path = ckpt_dir / "bounds_meta.yaml"
    if not target_bounds_path.exists():
        with open(target_bounds_path, "w", encoding="utf-8") as fh:
            # Why: bounds is a plain mapping from the datamodule; YAML is easier to inspect/edit.
            yaml.safe_dump(dm.bounds, fh, sort_keys=False)
        print(f"[train_from_configs] (pre-fit) Wrote bounds to {target_bounds_path}")
    else:
        print(f"[train_from_configs] (pre-fit) Bounds already present at {target_bounds_path}, not overwriting.")

    configs_path = ckpt_dir / "configs_used.yaml"
    if not configs_path.exists():
        # Why: keep a single YAML file with nested mappings for all dataclass configs.
        cfg_payload = {
            "data_config": data_cfg.to_dict(),
            "model_config": model_cfg.to_dict(),
            "training_config": training_cfg.to_dict(),
        }
        with open(configs_path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg_payload, fh, sort_keys=False)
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

    trainer = pl.Trainer(
        max_epochs=training_cfg.epochs,
        accelerator="auto",
        devices="auto",
        callbacks=[ckpt_cb, lr_cb, early_stop_cb],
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

# --- CLI helpers merged here (YAML-based, simplified validation) ---
def load_yaml_to_dataclass(path: Path | None, cls):
    """
    Load YAML file into dataclass via load_dataclass_yaml helper.
    If path is None, return a default-constructed dataclass instance.
    Fail fast if the file is missing or invalid (load_dataclass_yaml already validates).
    """
    if path is None:
        return cls()
    assert isinstance(path, (str, Path)), "path must be a Path or string"
    return load_dataclass_yaml(cls, str(path))


def simple_validate_configs(data_cfg: DataConfig, model_cfg: ModelConfig, training_cfg: TrainingConfig) -> bool:
    """
    Simplified validation:
    - Ensure objects are dataclass instances (basic contract).
    - Basic positive-value checks for critical numeric fields to catch obvious misconfigs.
    This keeps validation lightweight while still failing fast on blatant errors.
    """
    from dataclasses import is_dataclass

    assert is_dataclass(data_cfg), "data_cfg must be a dataclass instance"
    assert is_dataclass(model_cfg), "model_cfg must be a dataclass instance"
    assert is_dataclass(training_cfg), "training_cfg must be a dataclass instance"

    if getattr(data_cfg, "formula_length", None) is None or int(data_cfg.formula_length) <= 0:
        raise AssertionError("data_cfg.formula_length must be a positive integer")
    if getattr(training_cfg, "epochs", None) is None or int(training_cfg.epochs) <= 0:
        raise AssertionError("training_cfg.epochs must be a positive integer")
    if getattr(data_cfg, "batch_size", None) is None or int(data_cfg.batch_size) <= 0:
        raise AssertionError("data_cfg.batch_size must be a positive integer")

    # Minimal sanity: copy formula_length into model_cfg if missing (keeps downstream expectation)
    if getattr(model_cfg, "formula_length", None) in (None, -1):
        model_cfg.formula_length = data_cfg.formula_length

    return True


def main(argv=None):
    p = argparse.ArgumentParser(description="Run end-to-end training using YAML dataclass configs (merged into trainer.py)")
    p.add_argument("--spectral-library", dest="spectral_library", type=Path, required=True, help="Path to spectral library parquet file")
    p.add_argument("--pubchem", dest="pubchem", type=Path, required=False, help="Path to pubchem parquet file (optional)")
    p.add_argument("--lmdb-dir", dest="lmdb_dir", type=Path, required=True, help="LMDB base directory")
    p.add_argument("--data-config", dest="data_config", type=Path, default=None, help="Optional YAML file to override DataConfig fields")
    p.add_argument("--model-config", dest="model_config", type=Path, default=None, help="Optional YAML file to override ModelConfig fields")
    p.add_argument("--training-config", dest="training_config", type=Path, default=None, help="Optional YAML file to override TrainingConfig fields")

    args = p.parse_args(argv)

    # Load dataclasses from YAML (or defaults when not provided)
    data_cfg = load_yaml_to_dataclass(args.data_config, DataConfig)
    model_cfg = load_yaml_to_dataclass(args.model_config, ModelConfig)
    training_cfg = load_yaml_to_dataclass(args.training_config, TrainingConfig)

    # Lightweight validation
    try:
        simple_validate_configs(data_cfg, model_cfg, training_cfg)
    except AssertionError as e:
        print(f"[config validation error] {e}")
        raise SystemExit(2)

    print("[run] Starting training run with the following effective configs:")
    print("  data_config:", asdict(data_cfg))
    print("  model_config:", asdict(model_cfg))
    print("  training_config:", asdict(training_cfg))
    print("  spectral_library:", str(args.spectral_library))
    print("  pubchem:", str(args.pubchem) if args.pubchem is not None else "None")
    print("  lmdb_dir:", str(args.lmdb_dir))

    train_from_configs(
        data_cfg,
        model_cfg,
        training_cfg,
        spectral_library=args.spectral_library,
        pubchem=args.pubchem,
        lmdb_dir=str(args.lmdb_dir),
    )


if __name__ == "__main__":
    main()