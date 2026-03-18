"""
Lightning module for Stage 3: Finetune
"""

from typing import Optional, List, Dict
from pathlib import Path

import torch
import torch.nn as nn
import torchmetrics as tm
import lightning as pl

from ...configs.definitions import FinetuneTrainingConfig
from ...model.simple_gnn import SimpleGNNClassifier
from ..base import FocalLoss


class GNNLitModule(pl.LightningModule):
    """
    Lightning module for Stage 3: Fine-tune full model on classification task.
    
    This module handles:
    - Loading encoder from Stage 1 (optional)
    - Loading head from Stage 2 (optional)
    - Training full GNN model on spectral → classes
    - Support for multi-label classification
    - Focal loss for hard example mining
    - Comprehensive metrics (precision, recall, AUROC, F-beta)
    
    Args:
        model: SimpleGNNClassifier instance
        training_config: Training configuration
        class_weight: Optional class weights for imbalanced datasets
        batch_size: Batch size for training
        target_classes: List of target classes (for multi-label)
        flat_classes: List of all class names (for multi-label)
    """
    
    def __init__(
        self,
        model: SimpleGNNClassifier,
        training_config: FinetuneTrainingConfig,
        class_weight: torch.Tensor | None = None,
        batch_size: int = 32,
        target_classes: Optional[List[str]] = None,
        flat_classes: Optional[List[str]] = None,
    ):
        super().__init__()
        self.model = model
        self.training_config = training_config
        self.target_classes = target_classes
        self.flat_classes = flat_classes
        
        self.is_multilabel = self.flat_classes is not None
        
        # Setup class weights
        if class_weight is not None:
            class_weight = class_weight.float()
            self.register_buffer("class_weight", class_weight)
            print(f"[GNNLitModule] Using provided class weights: {self.class_weight}")
        else:
            self.class_weight = None
            print("[GNNLitModule] No class weights provided; using unweighted loss.")
        
        self.loss_fn = None
        self.batch_size = int(batch_size)
        
        self.current_gamma = 0.0
        self._using_focal_loss = False
        
        # Setup metrics
        self.fbeta_beta = float(self.training_config.fbeta_beta)
        self.fbeta_metric_name = f"fbeta_{self.fbeta_beta:.1f}"
        print(
            f"[GNNLitModule] Using F-beta score with beta={self.fbeta_beta} (metric name: {self.fbeta_metric_name})"
        )
        
        self._setup_metrics()
        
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
        self.test_step_outputs = []
    
    def _setup_metrics(self):
        """Setup torchmetrics for classification."""
        thr = float(self.training_config.positive_threshold)
        
        def metric_set(threshold: float, beta: float):
            return nn.ModuleDict({
                "precision": tm.Precision(task="binary", threshold=threshold),
                "recall": tm.Recall(task="binary", threshold=threshold),
                "auroc": tm.AUROC(task="binary"),
                "specificity": tm.Specificity(task="binary", threshold=threshold),
                "f1": tm.F1Score(task="binary", threshold=threshold),
                "fbeta": tm.FBetaScore(beta=beta, task="binary", threshold=threshold),
            })
        
        def multi_metric_set(threshold: float, beta: float):
            num_labels = len(self.flat_classes) if self.flat_classes else 1
            return nn.ModuleDict({
                "precision": tm.Precision(
                    task="multilabel", num_labels=num_labels, threshold=threshold, average="none"
                ),
                "recall": tm.Recall(
                    task="multilabel", num_labels=num_labels, threshold=threshold, average="none"
                ),
                "auroc": tm.AUROC(
                    task="multilabel", num_labels=num_labels, average="none"
                ),
                "specificity": tm.Specificity(
                    task="multilabel", num_labels=num_labels, threshold=threshold, average="none"
                ),
                "f1": tm.F1Score(
                    task="multilabel", num_labels=num_labels, threshold=threshold, average="none"
                ),
                "fbeta": tm.FBetaScore(
                    beta=beta, task="multilabel", num_labels=num_labels, threshold=threshold, average="none"
                ),
            })
        
        if self.is_multilabel:
            self.metrics = nn.ModuleDict({
                "train_split": multi_metric_set(thr, self.fbeta_beta),
                "val_split": multi_metric_set(thr, self.fbeta_beta),
                "test_split": multi_metric_set(thr, self.fbeta_beta),
            })
        else:
            self.metrics = nn.ModuleDict({
                "train_split": metric_set(thr, self.fbeta_beta),
                "val_split": metric_set(thr, self.fbeta_beta),
                "test_split": metric_set(thr, self.fbeta_beta),
            })
        
        self._split_key = {
            "train": "train_split",
            "val": "val_split",
            "test": "test_split",
        }
    
    def _get_loss(self):
        """Get or create the loss function."""
        if self.loss_fn is None:
            if self.is_multilabel:
                weight = self.class_weight if self.class_weight is not None else None
                self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight, reduction="none")
                self._using_focal_loss = False
            else:
                cfg = self.training_config
                if cfg.use_focal_loss and cfg.stage == "finetune":
                    self.loss_fn = FocalLoss(
                        alpha=self.class_weight,
                        gamma=self.current_gamma,
                        reduction="mean",
                    )
                    self._using_focal_loss = True
                    print(
                        f"[GNNLitModule] Using FocalLoss with gamma={self.current_gamma:.4f}"
                    )
                else:
                    if self.class_weight is not None:
                        self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weight)
                    else:
                        self.loss_fn = nn.CrossEntropyLoss()
                    self._using_focal_loss = False
        elif self._using_focal_loss and not self.is_multilabel:
            self.loss_fn.gamma = self.current_gamma
        return self.loss_fn
    
    def forward(self, batch):
        return self.model(batch)
    
    def on_save_checkpoint(self, checkpoint):
        """Remove loss_fn from checkpoint to avoid issues."""
        state_dict = checkpoint.get("state_dict", {})
        loss_fn_keys = [k for k in state_dict.keys() if k.startswith("loss_fn.")]
        for key in loss_fn_keys:
            del state_dict[key]
    
    def on_load_checkpoint(self, checkpoint):
        """Handle loading checkpoint without loss_fn."""
        state_dict = checkpoint.get("state_dict", {})
        loss_fn_keys = [k for k in state_dict.keys() if k.startswith("loss_fn.")]
        if loss_fn_keys:
            for key in loss_fn_keys:
                del state_dict[key]
        self.loss_fn = None
    
    def _update_metrics(
        self,
        split: str,
        logits: torch.Tensor,
        y: torch.Tensor,
        possible_targets: torch.Tensor = None,
    ):
        """Update metrics for the given split."""
        m = self.metrics[self._split_key[split]]
        
        if self.is_multilabel:
            probs = torch.sigmoid(logits)
            y_bin = y.int()
            
            self._label_counts[split]["pos"] += int(y_bin.sum().item())
            self._label_counts[split]["neg"] += int((y_bin == 0).sum().item())
            
            m["precision"].update(probs, y_bin)
            m["recall"].update(probs, y_bin)
            try:
                m["auroc"].update(probs, y_bin)
            except Exception:
                pass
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
    
    def on_train_epoch_start(self):
        """Update focal loss gamma at the start of each epoch."""
        cfg = self.training_config
        if cfg.use_focal_loss and cfg.stage == "finetune" and not self.is_multilabel:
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
    
    def _compute_loss(self, logits, y, possible_targets=None):
        """Compute loss based on task type."""
        if self.is_multilabel:
            loss = self._get_loss()(logits, y.float())
            
            if possible_targets is not None:
                loss = loss * possible_targets.float()
            
            if self.target_classes is not None and self.flat_classes is not None:
                target_mask = torch.zeros_like(logits[0])
                for t in self.target_classes:
                    if t in self.flat_classes:
                        target_mask[self.flat_classes.index(t)] = 1.0
                loss = loss * target_mask.unsqueeze(0)
                
                valid_elements = (
                    (possible_targets.float() * target_mask.unsqueeze(0)).sum()
                    if possible_targets is not None
                    else target_mask.sum() * logits.size(0)
                )
                if valid_elements > 0:
                    loss = loss.sum() / valid_elements
                else:
                    loss = loss.sum() * 0.0
            else:
                if possible_targets is not None:
                    valid_elements = possible_targets.sum()
                    if valid_elements > 0:
                        loss = loss.sum() / valid_elements
                    else:
                        loss = loss.sum() * 0.0
                else:
                    loss = loss.mean()
            return loss
        else:
            return self._get_loss()(logits, y)
    
    def training_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.to(logits.device)
        pt = getattr(batch, "possible_targets", None)
        if pt is not None:
            pt = pt.to(logits.device)
        loss = self._compute_loss(logits, y, pt)
        self._update_metrics("train", logits, y, pt)
        
        self.log(
            "train/loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=self.batch_size,
            sync_dist=True,
        )
        return loss
    
    def on_train_epoch_end(self):
        self._finalize_epoch_split("train")
    
    def validation_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.to(logits.device)
        pt = getattr(batch, "possible_targets", None)
        if pt is not None:
            pt = pt.to(logits.device)
        loss = self._compute_loss(logits, y, pt)
        self._update_metrics("val", logits, y, pt)
        
        self.log(
            "val/loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=self.batch_size,
            sync_dist=True,
        )
    
    def on_validation_epoch_end(self):
        self._finalize_epoch_split("val")
    
    def test_step(self, batch, batch_idx):
        logits = self(batch)
        y = batch.y.to(logits.device)
        pt = getattr(batch, "possible_targets", None)
        if pt is not None:
            pt = pt.to(logits.device)
        loss = self._compute_loss(logits, y, pt)
        self._update_metrics("test", logits, y, pt)
        
        self.log(
            "test/loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=self.batch_size,
            sync_dist=True,
        )
        
        if not hasattr(batch, "spectrum_id"):
            raise RuntimeError(
                "Batch missing 'spectrum_id'. Ensure DataModule provides it for test output."
            )
        
        ids = batch.spectrum_id
        if isinstance(ids, torch.Tensor):
            ids = ids.cpu()
        
        self.test_step_outputs.append({
            "logits": logits.detach().cpu(),
            "y": y.detach().cpu(),
            "ids": ids,
        })
    
    def on_test_epoch_end(self):
        self._finalize_epoch_split("test")
        
        if not self.test_step_outputs:
            return
        
        all_logits = torch.cat([x["logits"] for x in self.test_step_outputs])
        all_y = torch.cat([x["y"] for x in self.test_step_outputs])
        
        first_ids = self.test_step_outputs[0]["ids"]
        if isinstance(first_ids, torch.Tensor):
            all_ids = torch.cat([x["ids"] for x in self.test_step_outputs]).numpy()
        else:
            all_ids = [item for x in self.test_step_outputs for item in x["ids"]]
        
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
        
        data = {"spectrum_id": all_ids}
        
        if self.is_multilabel:
            for i, c in enumerate(self.flat_classes):
                data[f"target_{c}"] = targets[:, i]
                data[f"pred_{c}"] = preds[:, i]
                data[f"prob_{c}"] = probs[:, i]
        else:
            data["target"] = targets
            data["prediction"] = preds
            for i in range(probs.shape[1]):
                data[f"prob_class_{i}"] = probs[:, i]
        
        try:
            import polars as pl
            df = pl.DataFrame(data)
            
            if self.logger and self.logger.log_dir:
                out_path = Path(self.logger.log_dir) / "test_predictions.parquet"
                df.write_parquet(out_path)
                print(f"[GNNLitModule] Saved test predictions to {out_path}")
        except Exception as e:
            print(f"[GNNLitModule] Warning: Could not save test predictions: {e}")
        
        self.test_step_outputs.clear()
    
    def _finalize_epoch_split(self, split: str):
        """Finalize metrics for the epoch split."""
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
                
                valid_indices = []
                if self.target_classes is not None:
                    for t in self.target_classes:
                        if t in self.flat_classes:
                            valid_indices.append(self.flat_classes.index(t))
                else:
                    valid_indices = list(range(len(self.flat_classes)))
                
                if valid_indices:
                    vi = torch.tensor(valid_indices)
                    
                    def safe_mean(tensor):
                        valid_vals = tensor[~torch.isnan(tensor)]
                        if len(valid_vals) == 0:
                            return 0.0
                        return valid_vals.mean().item()
                    
                    out["precision"] = safe_mean(precisions[vi])
                    out["recall"] = safe_mean(recalls[vi])
                    out["auroc"] = safe_mean(aurocs[vi])
                    out["fpr"] = 1.0 - safe_mean(specificities[vi])
                    out["f1"] = safe_mean(f1s[vi])
                    out[self.fbeta_metric_name] = safe_mean(fbetas[vi])
                    
                    # Save per-class metrics
                    if self.logger and self.logger.log_dir:
                        import os
                        import csv
                        per_class_dir = os.path.join(self.logger.log_dir, "per_class")
                        os.makedirs(per_class_dir, exist_ok=True)
                        
                        epoch = self.current_epoch
                        
                        for idx in valid_indices:
                            cname = self.flat_classes[idx]
                            
                            class_metrics = {
                                "epoch": epoch,
                                "split": split,
                                "precision": precisions[idx].item() if not torch.isnan(precisions[idx]) else 0.0,
                                "recall": recalls[idx].item() if not torch.isnan(recalls[idx]) else 0.0,
                                "auroc": aurocs[idx].item() if not torch.isnan(aurocs[idx]) else 0.0,
                                "fpr": 1.0 - (specificities[idx].item() if not torch.isnan(specificities[idx]) else 0.0),
                                "f1": f1s[idx].item() if not torch.isnan(f1s[idx]) else 0.0,
                                self.fbeta_metric_name: fbetas[idx].item() if not torch.isnan(fbetas[idx]) else 0.0
                            }
                            
                            csv_path = os.path.join(per_class_dir, f"{cname}.csv")
                            file_exists = os.path.exists(csv_path)
                            with open(csv_path, "a", newline="") as f:
                                writer = csv.DictWriter(f, fieldnames=list(class_metrics.keys()))
                                if not file_exists:
                                    writer.writeheader()
                                writer.writerow(class_metrics)
                else:
                    out = {
                        "precision": 0.0, "recall": 0.0, "auroc": 0.0,
                        "fpr": 0.0, "f1": 0.0, self.fbeta_metric_name: 0.0,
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
                "precision": 0.0, "recall": 0.0, "auroc": 0.0,
                "fpr": 0.0, "f1": 0.0, self.fbeta_metric_name: 0.0,
            }
        
        for k, v in out.items():
            self.log(
                f"{split}/{k}",
                v,
                on_step=False,
                on_epoch=True,
                prog_bar=(split != "train"),
                sync_dist=True,
            )
        
        self.last_epoch_metrics[split] = out
        
        # Reset metrics
        for metric in m.values():
            metric.reset()
        self._label_counts[split] = {"pos": 0, "neg": 0}
    
    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        cfg = self.training_config
        if cfg.optimizer.lower() == "adam":
            opt = torch.optim.Adam(self.parameters(), lr=cfg.lr)
        elif cfg.optimizer.lower() == "sgd":
            opt = torch.optim.SGD(self.parameters(), lr=cfg.lr, momentum=0.9)
        else:
            opt = torch.optim.Adam(self.parameters(), lr=cfg.lr)
        return opt
