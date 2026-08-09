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
from ..configs import TuningConfig
from ..data.split_manifest import read_and_validate as validate_split_manifest
from ..model.checkpoint_metadata import CheckpointSource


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
                           data_cfg: Any,
                           model_cfg: Any,
                           training_cfg: Any) -> None:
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
    
    @staticmethod
    def _artifact_metadata(
        model_cfg: Any,
        training_cfg: Any,
        source: CheckpointSource,
    ) -> Dict[str, Any]:
        """Build self-contained Stage-3 metadata for a tuning artifact."""
        return {
            "schema_version": 1,
            "stage": "finetune",
            "load_mode": training_cfg.load_mode,
            "checkpoint": {
                "path": str(source.checkpoint_path),
                "checkpoint": str(source.checkpoint_path),
                "metadata_path": str(source.metadata_path),
                "metadata": str(source.metadata_path),
                "stage": source.stage,
                "checkpoint_sha256": source.checkpoint_sha256,
                "metadata_sha256": source.metadata_sha256,
            },
            "resolved_model": source.resolved_model,
            "embedding_fidelity": None,
        }

    @staticmethod
    def _configs_used_payload(
        data_cfg: Any,
        model_cfg: Any,
        training_cfg: Any,
        resolved_split_dir: Path | str,
    ) -> Dict[str, Any]:
        """Build the canonical checkpoint provenance payload used by training."""
        split_path = Path(resolved_split_dir).expanduser().resolve()
        payload = {
            "resolved_split_dir": str(split_path),
            "data_config": asdict(data_cfg),
            "model_config": asdict(model_cfg),
            "training_config": asdict(training_cfg),
        }
        if data_cfg.splitting_method == "bitbirch_stratified":
            manifest = validate_split_manifest(split_path, expected_config={
                "seed": int(data_cfg.splitting_seed),
                "test_fraction": float(data_cfg.test_fraction),
                "validate_fraction": float(data_cfg.val_fraction),
                "bitbirch_threshold": float(data_cfg.bitbirch_threshold),
                "bitbirch_fp_kind": data_cfg.bitbirch_fp_kind,
                "bitbirch_fp_size": int(data_cfg.bitbirch_fp_size),
                "bitbirch_branching_factor": int(data_cfg.bitbirch_branching_factor),
                "bitbirch_tolerance": float(data_cfg.bitbirch_tolerance),
            })
            payload.update({
                "split_manifest_schema": manifest["schema"],
                "split_publication_id": manifest["publication_id"],
                "split_manifest_id": manifest["manifest_id"],
                "split_assignment_digest": manifest["assignment_digest"],
            })
        return payload

    def save_trial_artifact_metadata(
        self,
        trial_number: int,
        model_cfg: Any,
        training_cfg: Any,
        source: CheckpointSource,
    ) -> None:
        """Finalize trial provenance after its self-contained checkpoint exists."""
        trial_dir = self.get_log_dir() / f"trial_{trial_number}"
        path = trial_dir / "configs_used.json"
        if not path.is_file():
            raise FileNotFoundError(f"Trial provenance file is missing: {path}.")
        payload = json.loads(path.read_text())
        payload["model_config"] = asdict(model_cfg)
        payload["training_config"] = asdict(training_cfg)
        payload["artifact_metadata"] = self._artifact_metadata(model_cfg, training_cfg, source)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(path)

    @staticmethod
    def _save_configs_used(checkpoint_dir: Path, payload: Dict[str, Any]) -> None:
        """Write provenance next to a checkpoint, without adding tuning metadata."""
        path = checkpoint_dir / "configs_used.json"
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    def save_trial_config(self, trial_number: int,
                          data_cfg: Any,
                          model_cfg: Any,
                          training_cfg: Any,
                          resolved_split_dir: Path | str | None = None) -> None:
        """Save trial settings and, for split-backed stages, checkpoint provenance."""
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
        if resolved_split_dir is not None:
            self._save_configs_used(
                trial_dir,
                self._configs_used_payload(
                    data_cfg, model_cfg, training_cfg, resolved_split_dir
                ),
            )

    def save_best_trial_config(self, trial_number: int,
                              data_cfg: Any,
                              model_cfg: Any,
                              training_cfg: Any,
                              resolved_split_dir: Path | str | None = None,
                              captured_provenance: Dict[str, Any] | None = None) -> None:
        """Save best-trial settings and provenance next to the copied checkpoint."""
        config = {
            "trial_number": trial_number,
            "data_config": asdict(data_cfg),
            "model_config": asdict(model_cfg),
            "training_config": asdict(training_cfg),
        }
        path = self.log_dir / "best_trial_config.json"
        with open(path, "w") as f:
            json.dump(config, f, indent=2)
        if captured_provenance is not None:
            self._save_configs_used(self.log_dir, captured_provenance)
        elif resolved_split_dir is not None:
            self._save_configs_used(
                self.log_dir,
                self._configs_used_payload(
                    data_cfg, model_cfg, training_cfg, resolved_split_dir
                ),
            )
    
    @staticmethod
    def validate_captured_split_provenance(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Revalidate the exact manifest captured by a winning trial.

        This intentionally reads the trial's recorded identity rather than
        deriving a new split from current configuration. A same-path cache
        replacement therefore fails on publication-id or assignment digest.
        """
        split_raw = payload.get("resolved_split_dir")
        if not isinstance(split_raw, str) or not split_raw:
            raise ValueError(
                "Winning tuning trial has no valid resolved_split_dir provenance: "
                f"payload_keys={sorted(payload)}."
            )
        split_path = Path(split_raw).expanduser().resolve()
        data = payload.get("data_config")
        if not isinstance(data, dict):
            raise ValueError(f"Winning tuning trial has invalid data_config={data!r}.")
        if data.get("splitting_method") == "bitbirch_stratified":
            config = {
                "seed": int(data["splitting_seed"]),
                "test_fraction": float(data["test_fraction"]),
                "validate_fraction": float(data["val_fraction"]),
                "bitbirch_threshold": float(data["bitbirch_threshold"]),
                "bitbirch_fp_kind": data["bitbirch_fp_kind"],
                "bitbirch_fp_size": int(data["bitbirch_fp_size"]),
                "bitbirch_branching_factor": int(data["bitbirch_branching_factor"]),
                "bitbirch_tolerance": float(data["bitbirch_tolerance"]),
            }
            live = validate_split_manifest(split_path, expected_config=config)
            for field in ("split_manifest_schema", "split_publication_id", "split_manifest_id", "split_assignment_digest"):
                recorded = payload.get(field)
                expected = live["schema"] if field == "split_manifest_schema" else live[field.removeprefix("split_")]
                if recorded != expected:
                    raise ValueError(
                        "Winning tuning trial split provenance changed before publishing "
                        f"best checkpoint: field={field}, captured={recorded!r}, live={expected!r}, "
                        f"split_dir={split_path}."
                    )
            return live
        if not split_path.is_dir():
            raise FileNotFoundError(f"Winning tuning trial split directory no longer exists: {split_path}")
        return {}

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
