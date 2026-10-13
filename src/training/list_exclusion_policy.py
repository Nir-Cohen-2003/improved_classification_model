from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path
from typing import Any


LIST_EXCLUSION_ROLES = ("train", "test")


def validate_fixed_threshold(training_config: Any) -> None:
    """Reject validation-calibrated finetune before training side effects."""
    if training_config.threshold_strategy != "fixed":
        raise ValueError(
            "list_exclusion finetuning requires threshold_strategy='fixed'; "
            f"actual={training_config.threshold_strategy!r}."
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def durable_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        import json
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    parent_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)


def _distributed_error(trainer: Any, local_error: str | None) -> str | None:
    """Collect rank-local errors with strategy collectives every rank can join."""
    for rank in range(int(trainer.world_size)):
        error = trainer.strategy.broadcast(
            local_error if int(trainer.global_rank) == rank else None,
            src=rank,
        )
        if error is not None:
            return f"rank {rank}: {error}"
    return None


def finalize_checkpoint(trainer: Any, checkpoint_path: Path, metadata_path: Path, *, epochs: int) -> str:
    """Publish the complete final Trainer state under the stable checkpoint alias."""
    temporary_name = (
        f".{checkpoint_path.name}.{uuid.uuid4().hex}.final.tmp"
        if trainer.is_global_zero else None
    )
    temporary_name = trainer.strategy.broadcast(temporary_name, src=0)
    temporary = checkpoint_path.with_name(temporary_name)
    module = trainer.lightning_module
    original_hook = module.on_save_checkpoint

    def save_policy_metadata(checkpoint: dict[str, Any]) -> None:
        original_hook(checkpoint)
        checkpoint["checkpoint_selection_policy"] = "final_epoch"
        checkpoint["configured_epochs"] = int(epochs)

    module.on_save_checkpoint = save_policy_metadata
    save_error = None
    try:
        trainer.save_checkpoint(str(temporary), weights_only=False)
    except BaseException as exc:
        save_error = f"{type(exc).__name__}: {exc}"
    finally:
        module.on_save_checkpoint = original_hook
    save_error = _distributed_error(trainer, save_error)
    if save_error is not None:
        if trainer.is_global_zero:
            temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Final checkpoint save failed: {save_error}")
    publication_error = None
    if trainer.is_global_zero:
        try:
            if not temporary.is_file():
                raise FileNotFoundError(
                    f"Final checkpoint was not created at {temporary}; configured epochs={epochs}."
                )
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, checkpoint_path)
            parent_fd = os.open(checkpoint_path.parent, os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
            digest = sha256_file(checkpoint_path)
            import json
            metadata = json.loads(metadata_path.read_text())
            metadata["checkpoint_selection_policy"] = "final_epoch"
            metadata["configured_epochs"] = int(epochs)
            metadata["completed_epochs"] = int(trainer.current_epoch)
            metadata["last_trained_epoch_index"] = int(trainer.current_epoch) - 1
            metadata["final_checkpoint_sha256"] = digest
            durable_json(metadata_path, metadata)
        except BaseException as exc:
            publication_error = f"{type(exc).__name__}: {exc}"
    publication_error = trainer.strategy.broadcast(publication_error, src=0)
    trainer.strategy.barrier("list_exclusion_final_checkpoint_published")
    if publication_error is not None:
        raise RuntimeError(f"Final checkpoint publication failed: {publication_error}")
    return sha256_file(checkpoint_path)
