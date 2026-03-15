"""
PyTorch Lightning callbacks for training.
"""

from pathlib import Path
import lightning as pl
from lightning.pytorch.callbacks import Callback


class EpochMetricsLogger(Callback):
    """
    Callback to log per-epoch metrics to a separate CSV file (one row per epoch).
    This provides an easier way to track training progress compared to metrics.csv
    which logs per-batch values.
    """

    def __init__(self):
        self.epoch_metrics = []
        self.csv_path = None

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        # Get the log directory from the logger
        if trainer.logger is None:
            return

        log_dir = Path(trainer.logger.log_dir)
        if self.csv_path is None:
            self.csv_path = log_dir / "epoch_metrics.csv"

        # Collect metrics for this epoch
        epoch_data = {"epoch": trainer.current_epoch + 1}  # Use 1-based epoch numbering

        # Extract train and val metrics from callback_metrics
        for key, value in trainer.callback_metrics.items():
            # Only include train and val metrics (not test)
            if key.startswith("train/") or key.startswith("val/"):
                metric_name = key.replace("/", "_")
                # Handle both tensor and float values
                if hasattr(value, "item"):
                    epoch_data[metric_name] = value.item()
                else:
                    epoch_data[metric_name] = float(value)

        self.epoch_metrics.append(epoch_data)

        # Write to CSV immediately (append mode for resilience)
        if self.csv_path is not None:
            import csv

            # Determine fieldnames from accumulated data
            if self.epoch_metrics:
                fieldnames = ["epoch"]
                # Collect all unique metric names across all epochs
                all_metrics = set()
                for row in self.epoch_metrics:
                    all_metrics.update(row.keys())
                # Sort metrics: train first, then val, alphabetically within each
                train_metrics = sorted(
                    [m for m in all_metrics if m.startswith("train_")]
                )
                val_metrics = sorted([m for m in all_metrics if m.startswith("val_")])
                fieldnames.extend(train_metrics + val_metrics)

                # Write CSV
                with open(self.csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(self.epoch_metrics)


class FinalMetricsWriter(Callback):
    """
    Callback to write final metrics to YAML files at the end of training and testing.
    """
    
    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        log_dir = Path(trainer.logger.log_dir) if trainer.logger is not None else None
        if log_dir is None:
            # Without a logger, downstream tools cannot locate results; fail fast.
            raise RuntimeError(
                "No logger configured; cannot determine output directory for final metrics."
            )

        # Handle different modules
        if hasattr(pl_module, "last_epoch_metrics"):
            metrics = pl_module.last_epoch_metrics
        else:
            # Fallback for Stage 1 or others
            metrics = {"train": {}, "val": {}}
            # Try to grab from trainer.callback_metrics
            for k, v in trainer.callback_metrics.items():
                if k.startswith("train/"):
                    metrics["train"][k.replace("train/", "")] = v.item()
                elif k.startswith("val/"):
                    metrics["val"][k.replace("val/", "")] = v.item()

        payload = {
            "train": metrics.get("train"),
            "val": metrics.get("val"),
            "hparams": dict(pl_module.training_config.__dict__),
            "epoch": pl_module.current_epoch,
        }
        import yaml
        (log_dir / "final_metrics.yaml").write_text(yaml.dump(payload, sort_keys=False))

    def on_test_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        log_dir = Path(trainer.logger.log_dir) if trainer.logger is not None else None
        if log_dir is None:
            raise RuntimeError(
                "No logger configured; cannot determine output directory for final test metrics."
            )

        if hasattr(pl_module, "last_epoch_metrics"):
            metrics = pl_module.last_epoch_metrics.get("test")
        else:
            metrics = {}
            for k, v in trainer.callback_metrics.items():
                if k.startswith("test/"):
                    metrics[k.replace("test/", "")] = v.item()

        payload = {
            "test": metrics,
            "epoch": pl_module.current_epoch,
        }
        import yaml
        (log_dir / "final_test_metrics.yaml").write_text(yaml.dump(payload, sort_keys=False))
