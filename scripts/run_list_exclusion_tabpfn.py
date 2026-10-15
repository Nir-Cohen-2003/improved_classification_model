#!/usr/bin/env python3
"""Run list-exclusion encoder pretraining followed by TabPFN finetuning."""

import argparse
import gc
from pathlib import Path

import torch

from src.configs import (
    EncoderPretrainDataConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
)
from src.training.main import load_config_with_fallback
from src.training.trainer import train_from_configs


def _load_configs(config_root: Path):
    pretrain = config_root / "pretrain_encoder"
    finetune = config_root / "finetune"
    return (
        load_config_with_fallback(pretrain / "data.yaml", EncoderPretrainDataConfig),
        load_config_with_fallback(pretrain / "model.yaml", PretrainEncoderConfig),
        load_config_with_fallback(pretrain / "training.yaml", PretrainEncoderTrainingConfig),
        load_config_with_fallback(finetune / "data.yaml", FinetuneDataConfig),
        load_config_with_fallback(finetune / "model_tabpfn.yaml", FinetuneModelConfig),
        load_config_with_fallback(finetune / "training_from_encoder.yaml", FinetuneTrainingConfig),
    )


def _validate_finetune_contract(model_cfg, training_cfg) -> None:
    classifier_type = model_cfg.classifier.classifier_type
    if classifier_type != "tabpfn":
        raise ValueError(
            "This runner requires finetune classifier_type='tabpfn'; "
            f"got {classifier_type!r} from finetune model config."
        )
    embedding_source = model_cfg.classifier.embedding_source
    if embedding_source != "head":
        raise ValueError(
            "This runner requires finetune embedding_source='head' to transfer the "
            f"representation head; got {embedding_source!r}."
        )
    load_mode = training_cfg.load_mode
    if load_mode != "encoder_and_representation_head":
        raise ValueError(
            "This runner requires load_mode='encoder_and_representation_head'; "
            f"got {load_mode!r} from finetune training config."
        )


def run_pipeline(config_root: Path) -> None:
    (
        pretrain_data,
        pretrain_model,
        pretrain_training,
        finetune_data,
        finetune_model,
        finetune_training,
    ) = _load_configs(config_root)
    _validate_finetune_contract(finetune_model, finetune_training)

    trainer, model, data_module = train_from_configs(
        pretrain_data, pretrain_model, pretrain_training, stage="pretrain"
    )
    if trainer is None:
        raise RuntimeError("Pretraining returned trainer=None; cannot identify its checkpoint.")
    checkpoint = Path(trainer.logger.log_dir) / "best_model.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Pretraining run at {trainer.logger.log_dir!r} did not produce expected "
            f"checkpoint {str(checkpoint)!r}."
        )
    finetune_training.checkpoint_path = str(checkpoint.resolve())

    del trainer, model, data_module
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_from_configs(finetune_data, finetune_model, finetune_training, stage="finetune")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path("configs/list_exclusion"),
        help="Root containing pretrain_encoder/ and finetune/ configs (default: configs/list_exclusion).",
    )
    args = parser.parse_args()
    run_pipeline(args.config_root)


if __name__ == "__main__":
    main()
