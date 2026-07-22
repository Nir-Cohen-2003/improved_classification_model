"""
PyTorch Lightning module for Stage 2: Head Pretraining.

This module trains an MLP head on molecular embeddings (fingerprint, ChemBERTa, CDDD)
to predict class annotations. Supports multi-label classification, focal loss,
and per-class metrics.
"""
import copy
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import lightning as ptl
import polars as pl
import torch
import torch.nn as nn
import torchmetrics as tm

from ..configs.definitions import PretrainHeadTrainingConfig
from .muon import build_muon_optimizer

logger = logging.getLogger(__name__)


def _reduce_epoch_loss_totals(
    total: float,
    weight: int,
    *,
    device: torch.device,
) -> tuple[float, int]:
    """Return globally summed weighted loss totals and sample weights.

    The source-owned accumulators are Python scalars, so Lightning's
    ``sync_dist`` logging cannot be reused when constructing finalized history.
    Reduce both values together before taking their weighted average.  The
    single-process path deliberately returns the original values unchanged.
    """
    distributed = torch.distributed
    if not (distributed.is_available() and distributed.is_initialized()):
        return total, weight

    values = torch.tensor((total, weight), dtype=torch.float64, device=device)
    distributed.all_reduce(values, op=distributed.ReduceOp.SUM)
    return float(values[0].item()), int(values[1].item())


class FocalLoss(nn.Module):
    """
    Focal Loss for hard example mining.
    
    Applies (1 - p_t)^gamma weighting to focus on hard examples
    and down-weight easy examples.
    """
    
    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            logits: [batch_size, num_classes] raw model outputs
            targets: [batch_size, num_classes] binary targets
            
        Returns:
            Scalar loss value
        """
        # Compute probabilities
        probs = torch.sigmoid(logits)
        
        # Compute focal weight: (1 - p_t)^gamma where p_t = p for positive, 1-p for negative
        # For BCE: pt = p if y=1 else 1-p
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = torch.pow(1.0 - pt, self.gamma)
        
        # Binary cross entropy with logits
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )
        
        # Apply focal weighting
        focal_loss = focal_weight * bce_loss
        
        # Apply class weights if provided
        if self.alpha is not None:
            # alpha is per-class weight
            alpha_t = torch.where(targets == 1, self.alpha, 1.0)
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class HeadPretrainLitModule(ptl.LightningModule):
    """
    PyTorch Lightning module for head pretraining on embeddings.
    
    Similar to GNNLitModule but operates on pre-computed embeddings instead of graphs.
    Supports multi-label classification with per-class metrics, focal loss,
    and target class slicing.
    
    Attributes:
        model: The MLP model being trained
        training_config: Training configuration
        is_multilabel: Whether this is multi-label classification
        target_names: List of target class names
        fbeta_beta: Beta parameter for F-beta score
        fbeta_metric_name: Name of the F-beta metric for logging
    """

    # Pyrefly does not infer the inherited nn.Module.__call__ as a callable on
    # `Self@HeadPretrainLitModule`, so `self(x)` reports "not-callable".
    # This declaration makes the type explicit; runtime behaviour is identical
    # to nn.Module.__call__ (which invokes forward with hooks).
    __call__: Any

    def __init__(
        self,
        model: nn.Module,
        training_config: PretrainHeadTrainingConfig,
        class_weight: torch.Tensor | None = None,
        batch_size: int = 256,
        target_indices: list[int] | None = None,
        flat_classes: list[str] | None = None,
    ):
        """
        Initialize the HeadPretrainLitModule.
        
        Args:
            model: The MLP model to train
            training_config: Training configuration
            class_weight: Optional per-class weights for loss function
            batch_size: Batch size for training
            target_indices: Optional indices to slice from flat_classes for multi-label
            flat_classes: Optional list of all class names for multi-label classification
        """
        super().__init__()
        self.save_hyperparameters(ignore=["model", "class_weight"])
        self.model = model
        self.training_config = training_config
        self.flat_classes = flat_classes
        
        # Handle target class slicing
        if target_indices is not None:
            self.register_buffer(
                "target_indices", torch.tensor(target_indices, dtype=torch.long)
            )
            self.num_targets = len(target_indices)
            self.is_multilabel = True
            if flat_classes is not None:
                self.target_names = [flat_classes[i] for i in target_indices]
            else:
                self.target_names = [f"class_{i}" for i in range(self.num_targets)]
        else:
            self.target_indices = None
            self.num_targets = 0
            self.is_multilabel = flat_classes is not None
            # Explicit branch so `target_names` is always `list[str]` (never None),
            # matching the type inferred from the `target_indices is not None` branch.
            if flat_classes is not None:
                self.target_names = flat_classes
            else:
                self.target_names = []
        
        # Register class weights
        if class_weight is not None:
            class_weight = class_weight.float()
            self.register_buffer("class_weight", class_weight)
            print(f"[HeadPretrainLitModule] Using class weights: {self.class_weight}")
        else:
            self.class_weight = None
            print("[HeadPretrainLitModule] No class weights provided; using unweighted loss.")
        
        self.loss_fn = None
        self.batch_size = int(batch_size)
        
        # Focal loss state
        self.current_gamma = 0.0
        self._using_focal_loss = False
        
        # F-beta metric configuration
        self.fbeta_beta = float(self.training_config.fbeta_beta)
        self.fbeta_metric_name = f"fbeta_{self.fbeta_beta:.1f}"
        print(
            f"[HeadPretrainLitModule] Using F-beta score with beta={self.fbeta_beta} "
            f"(metric name: {self.fbeta_metric_name})"
        )
        
        # Initialize metrics
        self._setup_metrics()
        
        # Tracking
        self._label_counts: Dict[str, Dict[str, int]] = {
            "train": {"pos": 0, "neg": 0},
            "val": {"pos": 0, "neg": 0},
            "test": {"pos": 0, "neg": 0},
        }
        self.last_epoch_metrics: Dict[str, Dict[str, float]] = {
            "train": {},
            "val": {},
            "test": {},
        }
        # EpochMetricsLogger consumes this module-owned history after the
        # validation split has been finalized. Keep FinalMetricsWriter's
        # existing scalar-report behavior for head pretraining.
        self.finalized_epoch_metrics: list[dict[str, Any]] = []
        self.final_metrics_history_enabled = False
        self._epoch_loss_totals: Dict[str, float] = {
            "train": 0.0,
            "val": 0.0,
        }
        self._epoch_loss_weights: Dict[str, int] = {
            "train": 0,
            "val": 0,
        }
        self.test_step_outputs = []
        self.prediction_prefix = "test"
        self._skip_prediction_metrics = False
    
    def _setup_metrics(self):
        """Initialize torchmetrics for training, validation, and testing."""
        
        def metric_set(threshold: float, beta: float):
            """Create metric set for binary classification."""
            return nn.ModuleDict(
                {
                    "precision": tm.Precision(
                        task="binary", threshold=threshold, ignore_index=-1,
                        sync_on_compute=True,
                    ),
                    "recall": tm.Recall(
                        task="binary", threshold=threshold, ignore_index=-1,
                        sync_on_compute=True,
                    ),
                    "auroc": tm.AUROC(
                        task="binary", ignore_index=-1, sync_on_compute=True,
                    ),
                    "specificity": tm.Specificity(
                        task="binary", threshold=threshold, ignore_index=-1,
                        sync_on_compute=True,
                    ),
                    "f1": tm.F1Score(
                        task="binary", threshold=threshold, ignore_index=-1,
                        sync_on_compute=True,
                    ),
                    "fbeta": tm.FBetaScore(
                        beta=beta, task="binary", threshold=threshold, ignore_index=-1,
                        sync_on_compute=True,
                    ),
                }
            )
        
        def multi_metric_set(threshold: float, beta: float, num_labels: int):
            """Create metric set for multi-label classification."""
            return nn.ModuleDict(
                {
                    "precision": tm.Precision(
                        task="multilabel",
                        num_labels=num_labels,
                        threshold=threshold,
                        average="none",
                        ignore_index=-1,
                        sync_on_compute=True,
                    ),
                    "recall": tm.Recall(
                        task="multilabel",
                        num_labels=num_labels,
                        threshold=threshold,
                        average="none",
                        ignore_index=-1,
                        sync_on_compute=True,
                    ),
                    "auroc": tm.AUROC(
                        task="multilabel",
                        num_labels=num_labels,
                        average="none",
                        ignore_index=-1,
                        sync_on_compute=True,
                    ),
                    "specificity": tm.Specificity(
                        task="multilabel",
                        num_labels=num_labels,
                        threshold=threshold,
                        average="none",
                        ignore_index=-1,
                        sync_on_compute=True,
                    ),
                    "f1": tm.F1Score(
                        task="multilabel",
                        num_labels=num_labels,
                        threshold=threshold,
                        average="none",
                        ignore_index=-1,
                        sync_on_compute=True,
                    ),
                    "fbeta": tm.FBetaScore(
                        beta=beta,
                        task="multilabel",
                        num_labels=num_labels,
                        threshold=threshold,
                        average="none",
                        ignore_index=-1,
                        sync_on_compute=True,
                    ),
                }
            )
        
        thr = float(self.training_config.positive_threshold)
        
        if self.is_multilabel:
            n_labels = (
                self.num_targets
                if self.num_targets > 0
                else (len(self.flat_classes) if self.flat_classes is not None else 0)
            )
            self.metrics = nn.ModuleDict(
                {
                    "train_split": multi_metric_set(thr, self.fbeta_beta, n_labels),
                    "val_split": multi_metric_set(thr, self.fbeta_beta, n_labels),
                    "test_split": multi_metric_set(thr, self.fbeta_beta, n_labels),
                }
            )
        else:
            self.metrics = nn.ModuleDict(
                {
                    "train_split": metric_set(thr, self.fbeta_beta),
                    "val_split": metric_set(thr, self.fbeta_beta),
                    "test_split": metric_set(thr, self.fbeta_beta),
                }
            )
        
        self._split_key = {
            "train": "train_split",
            "val": "val_split",
            "test": "test_split",
        }
    
    def _get_loss(self) -> Callable[..., torch.Tensor]:
        """Get or create the loss function."""
        if self.loss_fn is None:
            if self.is_multilabel:
                # Multi-label classification uses BCEWithLogitsLoss
                if self.training_config.use_focal_loss:
                    self.loss_fn = FocalLoss(
                        alpha=self.class_weight,
                        gamma=self.current_gamma,
                        reduction="mean",
                    )
                    self._using_focal_loss = True
                    print(
                        f"[HeadPretrainLitModule] Using FocalLoss with gamma={self.current_gamma:.4f}"
                    )
                else:
                    # Use BCEWithLogitsLoss with pos_weight for class imbalance
                    weight = self.class_weight if self.class_weight is not None else None
                    self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight, reduction="mean")
                    self._using_focal_loss = False
            else:
                # Binary classification
                if self.training_config.use_focal_loss:
                    self.loss_fn = FocalLoss(
                        alpha=self.class_weight,
                        gamma=self.current_gamma,
                        reduction="mean",
                    )
                    self._using_focal_loss = True
                    print(
                        f"[HeadPretrainLitModule] Using FocalLoss with gamma={self.current_gamma:.4f}"
                    )
                else:
                    if self.class_weight is not None:
                        self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weight)
                    else:
                        self.loss_fn = nn.CrossEntropyLoss()
                    self._using_focal_loss = False
        
        # Update focal loss gamma if it changed
        elif self._using_focal_loss:
            self.loss_fn.gamma = self.current_gamma

        if self.loss_fn is None:
            # Defensive guard: all branches above assign self.loss_fn, so this
            # should be unreachable. Raise explicitly rather than letting a None
            # callable crash inside forward() with a confusing TypeError.
            raise RuntimeError(
                f"[HeadPretrainLitModule] _get_loss() returned None: loss_fn was not "
                f"initialised. is_multilabel={self.is_multilabel}, "
                f"use_focal_loss={self.training_config.use_focal_loss}, "
                f"class_weight_is_None={self.class_weight is None}, "
                f"_using_focal_loss={self._using_focal_loss}."
            )
        return self.loss_fn
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input embeddings of shape (batch_size, input_dim)
            
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        return self.model(x)
    
    def on_save_checkpoint(self, checkpoint):
        """Clean up loss function from checkpoint."""
        state_dict = checkpoint.get("state_dict", {})
        loss_fn_keys = [k for k in state_dict.keys() if k.startswith("loss_fn.")]
        for key in loss_fn_keys:
            del state_dict[key]
    
    def on_load_checkpoint(self, checkpoint):
        """Handle checkpoint loading."""
        state_dict = checkpoint.get("state_dict", {})
        loss_fn_keys = [k for k in state_dict.keys() if k.startswith("loss_fn.")]
        if loss_fn_keys:
            for key in loss_fn_keys:
                del state_dict[key]
        self.loss_fn = None
    
    def on_train_epoch_start(self):
        """Handle focal loss gamma scheduling at the start of each epoch."""
        cfg = self.training_config
        if cfg.use_focal_loss:
            start_epoch = cfg.start_focal_loss
            target_gamma = cfg.focal_gamma
            total_epochs = cfg.epochs
            current_epoch = self.current_epoch
            
            if current_epoch < start_epoch:
                self.current_gamma = 0.0
            elif current_epoch >= total_epochs - 1:
                self.current_gamma = target_gamma
            else:
                epochs_in_ramp = (total_epochs - 1) - start_epoch
                if epochs_in_ramp <= 0:
                    self.current_gamma = target_gamma
                else:
                    progress = (current_epoch - start_epoch) / epochs_in_ramp
                    self.current_gamma = target_gamma * min(1.0, progress)
            
            self.log(
                "train/focal_gamma",
                self.current_gamma,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )
    
    def _compute_loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute the loss.
        
        Args:
            logits: Model predictions
            y: Ground truth labels
            
        Returns:
            Loss value
        """
        if self.is_multilabel:
            # Multi-label uses BCEWithLogitsLoss
            return self._get_loss()(logits, y.float())
        else:
            # Binary uses CrossEntropyLoss
            return self._get_loss()(logits, y)
    
    def _update_metrics(self, split: str, logits: torch.Tensor, y: torch.Tensor):
        """
        Update metrics for a given split.
        
        Args:
            split: One of "train", "val", "test"
            logits: Model predictions
            y: Ground truth labels
        """
        m = self.metrics[self._split_key[split]]
        
        if self.is_multilabel:
            probs = torch.sigmoid(logits)
            y_bin = y.int()
            
            # Update label counts
            self._label_counts[split]["pos"] += int((y_bin == 1).sum().item())
            self._label_counts[split]["neg"] += int((y_bin == 0).sum().item())
            
            m["precision"].update(probs, y_bin)
            m["recall"].update(probs, y_bin)
            try:
                m["auroc"].update(probs, y_bin)
            except Exception as e:
                logger.warning(f"Failed to update AUROC metric: {e}")
            m["specificity"].update(probs, y_bin)
            m["f1"].update(probs, y_bin)
            m["fbeta"].update(probs, y_bin)
        else:
            probs = torch.softmax(logits, dim=1)
            neg_idx = probs.size(1) - 1
            probs_pos = 1.0 - probs[:, neg_idx]
            
            if y.dim() > 1 and y.size(1) > 1:
                y_idx = y.argmax(dim=1)
            else:
                y_idx = y.view(-1).long()
            
            y_bin = (y_idx != neg_idx).to(torch.int)
            
            self._label_counts[split]["pos"] += int(y_bin.sum().item())
            self._label_counts[split]["neg"] += int((y_bin == 0).sum().item())
            
            m["precision"].update(probs_pos, y_bin)
            m["recall"].update(probs_pos, y_bin)
            m["auroc"].update(probs_pos, y_bin)
            m["specificity"].update(probs_pos, y_bin)
            m["f1"].update(probs_pos, y_bin)
            m["fbeta"].update(probs_pos, y_bin)
    
    def training_step(self, batch: tuple, batch_idx: int):
        """
        Training step.
        
        Args:
            batch: Tuple of (embeddings, labels)
            batch_idx: Index of the batch
            
        Returns:
            Loss value
        """
        x, y = batch
        x = x.to(self.device)
        y = y.to(self.device)
        
        # Forward pass
        logits = self(x)
        
        # Apply target slicing if configured
        if self.target_indices is not None:
            y = y[:, self.target_indices]
        
        # Compute loss
        loss = self._compute_loss(logits, y)
        batch_size = int(x.size(0))
        self._record_epoch_loss("train", loss, batch_size)
        
        # Update metrics
        self._update_metrics("train", logits, y)
        
        # Log
        self.log(
            "train/loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
            sync_dist=True,
        )
        
        return loss
    
    def on_train_epoch_end(self):
        """Finalize training epoch metrics."""
        self._finalize_epoch_split("train")
    
    def validation_step(self, batch: tuple, batch_idx: int):
        """Validation step."""
        x, y = batch
        x = x.to(self.device)
        y = y.to(self.device)
        
        logits = self(x)
        
        if self.target_indices is not None:
            y = y[:, self.target_indices]
        
        loss = self._compute_loss(logits, y)
        batch_size = int(x.size(0))
        self._record_epoch_loss("val", loss, batch_size)
        self._update_metrics("val", logits, y)
        
        self.log(
            "val/loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
            sync_dist=True,
        )
    
    def on_validation_epoch_end(self):
        """Finalize validation metrics and publish one epoch snapshot."""
        self._finalize_epoch_split("val")
        trainer = getattr(self, "_trainer", None)
        if trainer is None or not getattr(trainer, "sanity_checking", False):
            epoch = int(self.current_epoch)
            if not self.finalized_epoch_metrics or self.finalized_epoch_metrics[-1]["epoch"] != epoch:
                self.finalized_epoch_metrics.append(
                    {
                        "epoch": epoch,
                        "train": copy.deepcopy(self.last_epoch_metrics["train"]),
                        "val": copy.deepcopy(self.last_epoch_metrics["val"]),
                    }
                )
    
    def test_step(self, batch: tuple, batch_idx: int):
        """Test step."""
        x, y = batch
        x = x.to(self.device)
        y = y.to(self.device)
        
        logits = self(x)
        
        if self.target_indices is not None:
            y = y[:, self.target_indices]
        
        loss = self._compute_loss(logits, y)
        if not self._skip_prediction_metrics:
            self._update_metrics("test", logits, y)
            
            self.log(
                "test/loss",
                loss,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=self.batch_size,
                sync_dist=True,
            )
        
        # Store outputs for test epoch end
        self.test_step_outputs.append({
            "logits": logits.detach().cpu(),
            "y": y.detach().cpu(),
        })
    
    def on_test_epoch_end(self):
        """Finalize test epoch metrics and save predictions."""
        if not self._skip_prediction_metrics:
            self._finalize_epoch_split("test")
        
        if not self.test_step_outputs:
            return
        
        # Concatenate all test outputs
        all_logits = torch.cat([x["logits"] for x in self.test_step_outputs]).float()
        all_y = torch.cat([x["y"] for x in self.test_step_outputs]).float()
        
        # Compute predictions
        if self.is_multilabel:
            probs = torch.sigmoid(all_logits).numpy()
            preds = (probs > self.training_config.positive_threshold).astype(int)
            targets = all_y.numpy()
        else:
            probs = torch.softmax(all_logits, dim=1).numpy()
            preds = all_logits.argmax(dim=1).numpy()
            if all_y.dim() > 1 and all_y.size(1) > 1:
                targets = all_y.argmax(dim=1).numpy()
            else:
                targets = all_y.view(-1).long().numpy()
        
        # Create dataframe
        data = {}
        
        if self.is_multilabel:
            current_classes = (
                self.target_names
                if self.target_names is not None
                else [f"class_{i}" for i in range(targets.shape[1])]
            )
            
            for i, c in enumerate(current_classes):
                data[f"target_{c}"] = targets[:, i]
                data[f"pred_{c}"] = preds[:, i]
                data[f"prob_{c}"] = probs[:, i]
        else:
            data["target"] = targets
            data["prediction"] = preds
            for i in range(probs.shape[1]):
                data[f"prob_class_{i}"] = probs[:, i]
        
        df = pl.DataFrame(data)
        
        # Save predictions
        if self.logger and self.logger.log_dir:
            out_path = Path(self.logger.log_dir) / f"{self.prediction_prefix}_predictions.parquet"
            df.write_parquet(out_path)
            print(f"[HeadPretrainLitModule] Saved {self.prediction_prefix} predictions to {out_path}")
        
        self.test_step_outputs.clear()
    
    def _record_epoch_loss(self, split: str, loss: torch.Tensor, batch_size: int) -> None:
        """Retain the source-owned weighted loss used by epoch reports."""
        if split not in self._epoch_loss_totals:
            raise ValueError(
                f"Cannot record epoch loss for split={split!r}; "
                f"supported splits={sorted(self._epoch_loss_totals)}."
            )
        if batch_size <= 0:
            raise ValueError(
                f"Head pretrain epoch loss for split={split!r} received invalid "
                f"batch_size={batch_size}; expected a positive integer."
            )
        scalar = float(loss.detach().float().item())
        self._epoch_loss_totals[split] += scalar * batch_size
        self._epoch_loss_weights[split] += batch_size

    def _finalize_epoch_split(self, split: str):
        """
        Finalize metrics for a given split at the end of an epoch.
        
        Args:
            split: One of "train", "val", "test"
        """
        counts = self._label_counts[split]
        m = self.metrics[self._split_key[split]]
        
        out = {}
        try:
            if self.is_multilabel:
                precisions = m["precision"].compute()
                recalls = m["recall"].compute()
                try:
                    aurocs = m["auroc"].compute()
                except Exception:
                    aurocs = torch.zeros_like(precisions)
                specificities = m["specificity"].compute()
                f1s = m["f1"].compute()
                fbetas = m["fbeta"].compute()
                
                n_classes = precisions.size(0)
                
                if n_classes > 0:
                    def safe_mean(tensor):
                        valid = tensor[~torch.isnan(tensor)]
                        if len(valid) == 0:
                            return 0.0
                        return valid.mean().item()
                    
                    out["precision"] = safe_mean(precisions)
                    out["recall"] = safe_mean(recalls)
                    out["auroc"] = safe_mean(aurocs)
                    out["fpr"] = 1.0 - safe_mean(specificities)
                    out["f1"] = safe_mean(f1s)
                    out[self.fbeta_metric_name] = safe_mean(fbetas)
                    
                    # Preserve the per-class values in the finalized snapshot as
                    # well as in Lightning's callback metrics.  Reporting callbacks
                    # run before this module hook, so callback metrics are not an
                    # authoritative source for the completed epoch.
                    per_class_records = {}
                    if self.target_names is not None:
                        for idx, cname in enumerate(self.target_names):
                            if idx < n_classes:
                                def get_val(tensor_list, i):
                                    val = tensor_list[i].item()
                                    return val if not torch.isnan(tensor_list[i]) else 0.0
                                
                                f1_v = get_val(f1s, idx)
                                prec_v = get_val(precisions, idx)
                                rec_v = get_val(recalls, idx)
                                auroc_v = get_val(aurocs, idx)
                                fb_v = get_val(fbetas, idx)
                                fpr_v = 1.0 - get_val(specificities, idx)
                                per_class_records[cname] = {
                                    "precision": prec_v,
                                    "recall": rec_v,
                                    "auroc": auroc_v,
                                    "fpr": fpr_v,
                                    "f1": f1_v,
                                    self.fbeta_metric_name: fb_v,
                                }
                                
                                self.log(
                                    f"{split}/f1_{cname}",
                                    f1_v,
                                    on_step=False,
                                    on_epoch=True,
                                    prog_bar=False,
                                    sync_dist=True,
                                )
                                self.log(
                                    f"{split}/precision_{cname}",
                                    prec_v,
                                    on_step=False,
                                    on_epoch=True,
                                    prog_bar=False,
                                    sync_dist=True,
                                )
                                self.log(
                                    f"{split}/recall_{cname}",
                                    rec_v,
                                    on_step=False,
                                    on_epoch=True,
                                    prog_bar=False,
                                    sync_dist=True,
                                )
                                self.log(
                                    f"{split}/fpr_{cname}",
                                    fpr_v,
                                    on_step=False,
                                    on_epoch=True,
                                    prog_bar=False,
                                    sync_dist=True,
                                )
                                self.log(
                                    f"{split}/{self.fbeta_metric_name}_{cname}",
                                    fb_v,
                                    on_step=False,
                                    on_epoch=True,
                                    prog_bar=False,
                                    sync_dist=True,
                                )
                    out["per_class"] = per_class_records
                else:
                    out = {
                        "precision": 0.0,
                        "recall": 0.0,
                        "auroc": 0.0,
                        "fpr": 0.0,
                        "f1": 0.0,
                        self.fbeta_metric_name: 0.0,
                        "per_class": {},
                    }
            else:
                out = {
                    "precision": m["precision"].compute().item(),
                    "recall": m["recall"].compute().item(),
                    "auroc": m["auroc"].compute().item(),
                    "fpr": float(1.0 - m["specificity"].compute().item()),
                    "f1": m["f1"].compute().item(),
                    self.fbeta_metric_name: m["fbeta"].compute().item(),
                }
        except Exception as e:
            print(f"[Warning] Metric computation failed for {split}: {e}")
            out = {
                "precision": 0.0,
                "recall": 0.0,
                "auroc": 0.0,
                "fpr": 0.0,
                "f1": 0.0,
                self.fbeta_metric_name: 0.0,
            }
            if self.is_multilabel:
                out["per_class"] = {}

        if split in self._epoch_loss_totals:
            loss_total, loss_weight = _reduce_epoch_loss_totals(
                self._epoch_loss_totals[split],
                self._epoch_loss_weights[split],
                device=self.device,
            )
            if loss_weight <= 0:
                raise RuntimeError(
                    f"Head pretrain split={split!r} has no source-owned epoch loss after "
                    f"distributed reduction; reduced_loss_total={loss_total}, "
                    f"reduced_loss_weight={loss_weight}, local_loss_totals={self._epoch_loss_totals}, "
                    f"local_loss_weights={self._epoch_loss_weights}."
                )
            out["loss"] = loss_total / loss_weight

        # Metric losses are logged at each step with on_epoch=True; do not
        # emit them again here when publishing the source-owned snapshot.
        for k, v in out.items():
            if k == "loss":
                continue
            self.log(
                f"{split}/{k}",
                v,
                on_step=False,
                on_epoch=True,
                prog_bar=(split != "train"),
                sync_dist=True,
            )
        
        self.last_epoch_metrics[split] = out
        
        # Reset metrics for next epoch
        for metric in m.values():
            metric.reset()
        self._label_counts[split] = {"pos": 0, "neg": 0}
        if split in self._epoch_loss_totals:
            self._epoch_loss_totals[split] = 0.0
            self._epoch_loss_weights[split] = 0
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        cfg = self.training_config
        
        # Get learning rate and optimizer from config
        lr = cfg.lr
        optimizer_name = cfg.optimizer
        
        if optimizer_name.lower() == "adam":
            opt = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=cfg.weight_decay)
        elif optimizer_name.lower() == "sgd":
            opt = torch.optim.SGD(self.parameters(), lr=lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
        elif optimizer_name.lower() == "adamw":
            opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=cfg.weight_decay)
        elif optimizer_name.lower() == "muon":
            opt = build_muon_optimizer(
                self.parameters(),
                lr=lr,
                weight_decay=cfg.weight_decay,
                momentum=cfg.momentum,
            )
        else:
            raise ValueError(
                f"Unsupported optimizer '{cfg.optimizer}' in head pretraining config. "
                f"Supported optimizers: adam, adamw, sgd, muon."
            )

        return opt
