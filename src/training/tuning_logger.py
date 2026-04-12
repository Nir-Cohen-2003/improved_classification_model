"""Thread-safe logger for hyperparameter tuning studies.

Only logs final validation metrics (not per-epoch), thread-safe for parallel trials.
"""
from pathlib import Path
from dataclasses import asdict
import json
import fcntl
import os
import tempfile
from typing import Dict, Any, Optional
from ..configs import FinetuneDataConfig, FinetuneModelConfig, FinetuneTrainingConfig, TuningConfig


class TuningStudyLogger:
    """Manages logging for an Optuna hyperparameter tuning study.
    
    Creates directory structure: logs/tuning/{study_name}/version_{N}/
    Thread-safe for parallel trials using file locking.
    """
    
    def __init__(self, study_name: str, base_dir: str = "logs/tuning"):
        self.study_name = study_name
        self.base_dir = Path(base_dir)
        self.study_base_dir = self.base_dir / study_name
        self.version = self._get_next_version()
        self.log_dir = self.study_base_dir / f"version_{self.version}"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
    def _get_next_version(self) -> int:
        """Find next available version number."""
        if not self.study_base_dir.exists():
            return 0
        existing_versions = []
        for d in self.study_base_dir.iterdir():
            if d.is_dir() and d.name.startswith("version_"):
                try:
                    ver = int(d.name.split("_")[1])
                    existing_versions.append(ver)
                except (ValueError, IndexError):
                    continue
        return max(existing_versions, default=-1) + 1
    
    def get_log_dir(self) -> Path:
        """Return base study directory."""
        return self.log_dir
    
    def save_study_metadata(self, tuning_cfg: TuningConfig, 
                           data_cfg: FinetuneDataConfig,
                           model_cfg: FinetuneModelConfig,
                           training_cfg: FinetuneTrainingConfig) -> None:
        """Save study-level metadata."""
        metadata = {
            "study_name": self.study_name,
            "version": self.version,
            "log_dir": str(self.log_dir),
            "tuning_config": asdict(tuning_cfg),
            "base_data_config": asdict(data_cfg),
            "base_model_config": asdict(model_cfg),
            "base_training_config": asdict(training_cfg),
        }
        path = self.log_dir / "study_metadata.json"
        with open(path, "w") as f:
            json.dump(metadata, f, indent=2)
    
    def append_trial_result(self, trial_number: int, 
                           params: Dict[str, Any],
                           val_metrics: Dict[str, float],
                           checkpoint_path: Optional[str] = None) -> None:
        """Thread-safely append a trial result to trial_results.json.
        
        Uses file locking to handle concurrent writes from parallel trials.
        """
        results_path = self.log_dir / "trial_results.json"
        
        # Create result entry
        result_entry = {
            "trial_number": trial_number,
            "params": params,
            "val_metrics": val_metrics,
            "checkpoint_path": checkpoint_path,
        }
        
        # Use file locking for thread safety
        with open(results_path, "a+") as f:
            # Acquire exclusive lock
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                # Read existing results
                f.seek(0)
                content = f.read().strip()
                if content:
                    try:
                        results = json.loads(content)
                        if not isinstance(results, list):
                            results = [results]
                    except json.JSONDecodeError:
                        results = []
                else:
                    results = []
                
                # Append new result
                results.append(result_entry)
                
                # Write back
                f.seek(0)
                f.truncate()
                json.dump(results, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            finally:
                # Release lock
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    
    def save_study_summary(self, best_trial_number: int,
                          best_value: float,
                          best_params: Dict[str, Any],
                          direction: str,
                          n_trials: int) -> None:
        """Save overall study summary."""
        summary = {
            "study_name": self.study_name,
            "direction": direction,
            "n_trials": n_trials,
            "best_trial": {
                "number": best_trial_number,
                "value": best_value,
                "params": best_params,
            },
        }
        path = self.log_dir / "study_summary.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
    
    def save_test_results(self, best_trial_number: int,
                         test_metrics: Dict[str, float]) -> None:
        """Save test set evaluation results for best model."""
        results = {
            "best_trial_number": best_trial_number,
            "test_metrics": test_metrics,
        }
        path = self.log_dir / "test_results.json"
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
    
    def save_trial_config(self, trial_number: int,
                          data_cfg: FinetuneDataConfig,
                          model_cfg: FinetuneModelConfig,
                          training_cfg: FinetuneTrainingConfig) -> None:
        """Save configuration used for a specific trial."""
        trial_dir = self.get_log_dir() / f"trial_{trial_number}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "trial_number": trial_number,
            "data_config": asdict(data_cfg),
            "model_config": asdict(model_cfg),
            "training_config": asdict(training_cfg),
        }
        path = trial_dir / "trial_config.json"
        with open(path, "w") as f:
            json.dump(config, f, indent=2)

    def save_best_trial_config(self, trial_number: int,
                              data_cfg: FinetuneDataConfig,
                              model_cfg: FinetuneModelConfig,
                              training_cfg: FinetuneTrainingConfig) -> None:
        """Save configuration used for the best trial to study root."""
        config = {
            "trial_number": trial_number,
            "data_config": asdict(data_cfg),
            "model_config": asdict(model_cfg),
            "training_config": asdict(training_cfg),
        }
        path = self.log_dir / "best_trial_config.json"
        with open(path, "w") as f:
            json.dump(config, f, indent=2)
    
    def copy_checkpoint_to_study(self, trial_number: int, 
                                trial_checkpoint_path: str) -> Optional[Path]:
        """Copy trial checkpoint to study root as best_model.ckpt."""
        src = Path(trial_checkpoint_path)
        dst = self.log_dir / "best_model.ckpt"
        
        if src.exists():
            import shutil
            shutil.copy2(src, dst)
            return dst
        return None
