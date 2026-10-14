import argparse
import glob
import json
import math
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import ChainMap, List, Literal, Optional

import numpy as np
import polars as pl
import token_loader
import torch
from hrms_utils.formats import annotate_chromatogram_with_formulas, get_chromatogram

from ..configs import FinetuneDataConfig, FinetuneModelConfig, FinetuneTrainingConfig
from ..configs.definitions import (
    ClassifierConfig,
    EncoderArchitectureConfig,
    MLPHeadConfig,
    _build_fingerprint_params,
)
from ..configs.validation import validate_config_compatibility
from ..data.data_preprocessing import apply_bounds_filter, prepare_chromatogram
from ..data.mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES
from ..data.token_dataloader import TokenBatch, pack_samples
from ..model.simple_token_classifier import SimpleTokenClassifier
from ..model.checkpoint_metadata import (
    build_effective_finetune_model_config,
    materialize_checkpoint,
    resolve_checkpoint_source,
    thaw_checkpoint_value,
)
from ..model.representation_checkpoint import build_representation_head
from .fragmentation_rules import FRAGMENTATION_RULES, apply_fragmentation_rules


@dataclass
class InferenceEnergyConfig:
    mode: Literal["nce", "ce"]
    value: float


def _find_checkpoint_file(ckpt_dir: Path) -> Path:
    """Resolve the only supported inference checkpoint."""
    best = ckpt_dir / "best_model.ckpt"
    if not best.exists():
        raise FileNotFoundError(
            f"best_model.ckpt not found in {ckpt_dir}. Training must produce this file."
        )
    return best


def _filter_kwargs(cls, kwargs):
    valid_keys = {f.name for f in fields(cls)}
    return {k: v for k, v in kwargs.items() if k in valid_keys}


def _load_configs(ckpt_dir: Path, ckpt_path: Optional[Path] = None):
    cfg_path = ckpt_dir / "configs_used.json"
    selected_checkpoint = _find_checkpoint_file(ckpt_dir) if ckpt_path is None else Path(ckpt_path)
    if selected_checkpoint.parent.resolve() != ckpt_dir.resolve():
        raise ValueError(
            "Inference checkpoint must belong to its artifact directory: "
            f"checkpoint={selected_checkpoint!r}, artifact_dir={ckpt_dir!r}."
        )
    resolved = resolve_checkpoint_source(selected_checkpoint)
    # The canonical source payload is authoritative; do not reopen a sibling
    # configs_used.json and risk selecting a different metadata record.
    payload = thaw_checkpoint_value(resolved.metadata_payload)

    data_kwargs = payload.get("data_config", {})
    if isinstance(data_kwargs.get("fingerprint_params"), dict):
        data_kwargs["fingerprint_params"] = _build_fingerprint_params(
            data_kwargs["fingerprint_params"]
        )
    data_cfg = FinetuneDataConfig(**_filter_kwargs(FinetuneDataConfig, data_kwargs))

    # Handle backwards compatibility for num_classes and the pre-rename
    # architecture field used by early finetune configs.
    model_kwargs = payload.get("model_config", {})
    if "encoder_architecture" not in model_kwargs and "architecture" in model_kwargs:
        model_kwargs["encoder_architecture"] = model_kwargs.pop("architecture")
    if "num_classes" in model_kwargs:
        model_kwargs.pop("num_classes")

    if "encoder_architecture" in model_kwargs and isinstance(
        model_kwargs["encoder_architecture"], dict
    ):
        model_kwargs["encoder_architecture"] = EncoderArchitectureConfig(
            **_filter_kwargs(
                EncoderArchitectureConfig, model_kwargs["encoder_architecture"]
            )
        )
    if "head" in model_kwargs and isinstance(model_kwargs["head"], dict):
        model_kwargs["head"] = MLPHeadConfig(
            **_filter_kwargs(MLPHeadConfig, model_kwargs["head"])
        )
    if "classifier" in model_kwargs and isinstance(model_kwargs["classifier"], dict):
        classifier_kwargs = model_kwargs["classifier"]
        if isinstance(classifier_kwargs.get("mlp_head"), dict):
            classifier_kwargs["mlp_head"] = MLPHeadConfig(
                **_filter_kwargs(MLPHeadConfig, classifier_kwargs["mlp_head"])
            )
        model_kwargs["classifier"] = ClassifierConfig(
            **_filter_kwargs(ClassifierConfig, classifier_kwargs)
        )
    if "embedding_head" in model_kwargs and isinstance(model_kwargs["embedding_head"], dict):
        model_kwargs["embedding_head"] = MLPHeadConfig(
            **_filter_kwargs(MLPHeadConfig, model_kwargs["embedding_head"])
        )

    model_cfg = FinetuneModelConfig(**_filter_kwargs(FinetuneModelConfig, model_kwargs))

    model_cfg = build_effective_finetune_model_config(model_cfg, resolved)

    # Cross-config validation for collision energy flags
    validate_config_compatibility(data_cfg, model_cfg)

    training_kwargs = payload.get("training_config", {})
    training_cfg = FinetuneTrainingConfig(
        **_filter_kwargs(FinetuneTrainingConfig, training_kwargs)
    )
    # ensure consistency (training pipeline mutated these)
    # FinetuneModelConfig is the only supported model config shape; legacy configs
    # with flat `formula_length` fields on the model config are no
    # longer produced, so the old branch was dead code.
    if not isinstance(model_cfg, FinetuneModelConfig):
        raise TypeError(
            f"Expected model_cfg to be FinetuneModelConfig, got {type(model_cfg).__name__}. "
            f"checkpoint_dir_loaded_from={ckpt_dir}"
        )
    if model_cfg.encoder_architecture.formula_length != data_cfg.formula_length:
        raise ValueError(
            "Formula length mismatch while loading Stage 3 artifact: "
            f"checkpoint value={model_cfg.encoder_architecture.formula_length!r} "
            f"from {str(resolved.metadata_path)!r}, data value={data_cfg.formula_length!r}, "
            f"data_config path={str(cfg_path)!r}."
        )

    # Resolve target_names (logic mirror from trainer.py)
    if training_cfg.target_classes is not None:
        target_names = training_cfg.target_classes
        num_classes = len(target_names)
    elif "all_classes" in data_cfg.annotations_to_generate:
        target_names = FLAT_CLASSES
        num_classes = len(FLAT_CLASSES)
    else:
        # Legacy fallback
        target_names = ["amphetamine"]
        num_classes = 2

    return data_cfg, model_cfg, training_cfg, target_names, num_classes, resolved


def _load_bounds(ckpt_dir: Path) -> dict:
    bounds_path = ckpt_dir / "bounds_meta.json"
    with open(bounds_path, "r") as fh:
        return json.load(fh)


def _validate_ensemble_configs(checkpoint_dirs: List[Path]):
    """
    Ensure all checkpoint directories have matching configs where it matters.
    """
    if not checkpoint_dirs:
        return

    first_dir = checkpoint_dirs[0]
    data_cfg0, model_cfg0, _, target_names0, num_classes0, _ = _load_configs(first_dir)
    bounds0 = _load_bounds(first_dir)
    
    with open(first_dir / "featurizer_meta.json", "r") as fh:
        meta0 = json.load(fh)

    for ckpt_dir in checkpoint_dirs[1:]:
        data_cfg, model_cfg, _, target_names, num_classes, _ = _load_configs(ckpt_dir)
        bounds = _load_bounds(ckpt_dir)
        with open(ckpt_dir / "featurizer_meta.json", "r") as fh:
            meta = json.load(fh)

        # Validate everything that must match for token building & dimensions
        if data_cfg.formula_length != data_cfg0.formula_length:
            raise ValueError(f"Mismatch in formula_length: {first_dir} vs {ckpt_dir}")
        if model_cfg.mask_logic != model_cfg0.mask_logic:
            raise ValueError(f"Mismatch in mask_logic: {first_dir} vs {ckpt_dir}")
        if set(target_names) != set(target_names0):
            raise ValueError(f"Mismatch in target_names: {first_dir} vs {ckpt_dir}")
        if num_classes != num_classes0:
            raise ValueError(f"Mismatch in num_classes: {first_dir} vs {ckpt_dir}")
        if bounds != bounds0:
            raise ValueError(f"Mismatch in bounds_meta.json: {first_dir} vs {ckpt_dir}")
        
        # Lists inside featurizer_meta.json must match
        if meta.get("norm_vec_formula_elements") != meta0.get("norm_vec_formula_elements"):
            raise ValueError(f"Mismatch in norm_vec_formula_elements: {first_dir} vs {ckpt_dir}")
        if meta.get("max_dbe_val") != meta0.get("max_dbe_val"):
            raise ValueError(f"Mismatch in max_dbe_val: {first_dir} vs {ckpt_dir}")


def _load_model_state_from_checkpoint(ckpt_path: Path) -> dict:
    """
    Load the Lightning checkpoint and extract only the underlying model.* parameters.

    We strip the 'model.' prefix so they match SimpleTokenClassifier's state_dict.
    We fail fast if no model.* keys are present because that implies an incompatible checkpoint.
    """
    raw = torch.load(ckpt_path, map_location="cpu")
    if "state_dict" not in raw:
        raise RuntimeError(f"Checkpoint {ckpt_path} missing 'state_dict'.")
    state_dict = raw["state_dict"]
    model_state = {
        k.removeprefix("model."): v
        for k, v in state_dict.items()
        if k.startswith("model.")
    }
    if not model_state:
        raise RuntimeError(
            "No model.* keys found in checkpoint; cannot load model weights."
        )
    return model_state


def _prepare_chromatogram(
    chromatogram_path: str | Path,
    bounds: dict,
    energy_cfg: InferenceEnergyConfig,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Load chromatogram, annotate formulas, rename columns, filter and preprocess.

    Args:
        energy_cfg: Collision energy configuration — either a fixed NCE value
                    (``--nce``) or a per-spectrum NCE derived from eV (``--ce``).

    Returns:
        chromatogram_all: all spectra (before filtering), written to _all_peaks output
        chromatogram_filtered: spectra that passed bounds filtering, written to _filtered_peaks output
        chromatogram: spectra ready for token building (>=3 clean peaks, bounds-filtered)
    """
    chromatogram = get_chromatogram(chromatogram_path).filter(
        pl.col("msms_m/z").is_not_null()
    )
    chromatogram = annotate_chromatogram_with_formulas(chromatogram=chromatogram)
    chromatogram = chromatogram.with_row_index(offset=1, name="spectrum_id")
    chromatogram_all = chromatogram.clone()

    # Build the collision energy expression from the CLI energy config.
    if energy_cfg.mode == "nce":
        energy_expr = pl.lit(energy_cfg.value)
    else:  # "ce"
        # NCE = ce_eV / precursor_mz * 500, per spectrum.
        bad = chromatogram.filter(
            (pl.col("precursor_mz").is_null()) | (pl.col("precursor_mz") == 0.0)
        )
        if bad.height > 0:
            bad_ids = bad["spectrum_id"].to_list()
            raise ValueError(
                f"Cannot compute NCE with --ce {energy_cfg.value}: "
                f"precursor_mz is 0 or null for {bad.height} spectra. "
                f"Offending spectrum_ids (first 50): {bad_ids[:50]}."
            )
        energy_expr = pl.lit(energy_cfg.value) / pl.col("precursor_mz") * 500.0

    chromatogram = (
        chromatogram.rename(
            {
                "Precursor_mz_MSDIAL": "precursor_mz",
                "precursor_formula": "precursor_formula_array",
                "cleaned_spectrum_formulas": "cleaned_fragment_formulas",
                "cleaned_msms_intensity": "cleaned_normalized_intensity",
            }
        )
        .with_columns(
            num_clean_peaks=pl.col("cleaned_fragment_formulas").list.len(),
            collision_energy_NCE=energy_expr,
            ion_mode=pl.lit("P"),
        )
        .filter(pl.col("num_clean_peaks") >= 3)
    )

    chromatogram = prepare_chromatogram(chromatogram)
    chromatogram = apply_bounds_filter(chromatogram, bounds)
    chromatogram_filtered = chromatogram.clone()
    chromatogram = chromatogram.with_columns(
        num_clean_peaks=pl.col("cleaned_fragment_formulas").list.len()
    )

    return chromatogram_all, chromatogram_filtered, chromatogram


def _resolve_embedding_target_dim(
    data_cfg: FinetuneDataConfig,
    training_cfg: FinetuneTrainingConfig,
) -> Optional[int]:
    """Resolve the joint head width using the same rules as finetune training."""
    if training_cfg.embedding_loss_fraction <= 0:
        return None

    target = training_cfg.embedding_target
    if target in EMBEDDING_DIMS:
        dimension = EMBEDDING_DIMS[target]
    elif target == "fingerprint":
        fingerprint_params = data_cfg.fingerprint_params
        if fingerprint_params is None:
            raise ValueError(
                "Joint checkpoint requires embedding_target='fingerprint', but "
                "data_config.fingerprint_params is missing."
            )
        dimension = int(fingerprint_params.fpSize)
    elif target == "all_classes":
        dimension = len(FLAT_CLASSES)
    elif target == "class":
        dimension = 2
    else:
        raise ValueError(
            f"Unsupported embedding_target={target!r} in joint checkpoint config. "
            "Expected a Stage 1 annotation target."
        )
    if dimension <= 0:
        raise ValueError(
            f"Resolved embedding target dimension must be positive, got {dimension} "
            f"for target={target!r}."
        )
    return dimension


def _restore_embedding_transfer(model, materialized, source, embedding_source: str) -> None:
    """Strictly restore the checkpoint subtrees needed by the selected representation."""
    if source.stage == "pretrain" and embedding_source != "encoder":
        from ..model.representation_checkpoint import load_encoder_and_representation_head
        load_encoder_and_representation_head(model, materialized)
        return
    prefixes = ("encoder.",) if embedding_source == "encoder" else ("encoder.", "pretraining_head.")
    transfer_state = {key: value for key, value in materialized.state_dict.items() if key.startswith(prefixes)}
    if not any(key.startswith("encoder.") for key in transfer_state):
        raise ValueError(f"Embedding classifier source has no encoder weights: checkpoint={materialized.checkpoint_path!r}, source_stage={source.stage!r}.")
    missing, unexpected = model.load_state_dict(transfer_state, strict=False)
    missing = [key for key in missing if key.startswith(prefixes)]
    unexpected = [key for key in unexpected if key.startswith(prefixes)]
    if missing or unexpected:
        raise ValueError(f"Embedding classifier encoder/representation transfer did not strictly match: checkpoint={materialized.checkpoint_path!r}, missing={missing!r}, unexpected={unexpected!r}.")


def _build_model(
    checkpoint_dir: Path,
    ckpt_path: Path,
    model_cfg: FinetuneModelConfig,
    resolved_source,
    num_classes: int,
    data_cfg: Optional[FinetuneDataConfig] = None,
    training_cfg: Optional[FinetuneTrainingConfig] = None,
) -> tuple[SimpleTokenClassifier, torch.device]:
    """
    Load featurizer metadata, instantiate SimpleTokenClassifier, and load weights.
    """
    featurizer_meta_path = checkpoint_dir / "featurizer_meta.json"
    if not featurizer_meta_path.exists():
        raise FileNotFoundError(
            f"Mandatory file missing: {featurizer_meta_path}. "
            "The featurizer_meta.json file contains the exact normalization vector used during training. "
            "Please copy it from your LMDB data directory to the checkpoint directory."
        )

    with open(featurizer_meta_path, "r") as fh:
        meta = json.load(fh)

    if not isinstance(meta, dict):
        raise ValueError(
            "featurizer_meta.json is malformed: "
            f"path={featurizer_meta_path!r}, observed_type={type(meta).__name__!r}, "
            "expected a JSON object containing checkpoint featurizer metadata."
        )

    required_meta_keys = ("norm_vec_formula_elements", "max_dbe_val")
    missing_meta_keys = [key for key in required_meta_keys if key not in meta]
    if missing_meta_keys:
        raise ValueError(
            "featurizer_meta.json is malformed: "
            f"path={featurizer_meta_path!r}, keys={sorted(meta)!r}, "
            f"missing_keys={missing_meta_keys!r}; expected metadata keys={required_meta_keys!r}."
        )
    norm_vec = meta["norm_vec_formula_elements"]
    max_dbe = meta["max_dbe_val"]
    architecture = model_cfg.encoder_architecture
    expected_formula_width = (
        architecture.formula_length if architecture is not None else None
    )
    observed_norm_length = len(norm_vec) if isinstance(norm_vec, list) else None
    invalid_norm_values = []
    if isinstance(norm_vec, list):
        invalid_norm_values = [
            value for value in norm_vec
            if isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ]
    max_dbe_is_valid = (
        isinstance(max_dbe, (int, float))
        and not isinstance(max_dbe, bool)
        and math.isfinite(float(max_dbe))
    )
    if (
        not isinstance(norm_vec, list)
        or expected_formula_width is None
        or observed_norm_length != expected_formula_width
        or invalid_norm_values
        or not max_dbe_is_valid
    ):
        raise ValueError(
            "featurizer_meta.json is malformed: "
            f"path={featurizer_meta_path!r}, "
            f"observed_norm_type={type(norm_vec).__name__!r}, "
            f"observed_norm_length={observed_norm_length!r}, "
            f"expected_formula_width={expected_formula_width!r}, "
            f"invalid_norm_values={invalid_norm_values[:10]!r}, "
            f"observed_max_dbe_val={max_dbe!r}; expected a list of exactly "
            "formula_width finite numeric normalization values and a finite numeric max_dbe_val."
        )

    max_formula_vec = torch.tensor(norm_vec, dtype=torch.float32)
    max_dbe_val = float(max_dbe)

    print(
        f"[inference] Instantiating SimpleTokenClassifier (formula_length={max_formula_vec.shape[0]}, max_dbe={max_dbe_val}, mask_logic={model_cfg.mask_logic})"
    )
    embedding_target_dim = None
    if training_cfg is not None:
        if data_cfg is None:
            raise ValueError(
                "training_cfg was supplied to _build_model without data_cfg; "
                "joint checkpoint dimensions cannot be resolved."
            )
        embedding_target_dim = _resolve_embedding_target_dim(data_cfg, training_cfg)
    elif model_cfg.embedding_head is not None:
        raise ValueError(
            "Joint model config requires training and data configs to resolve "
            "embedding target dimension before inference model construction."
        )

    source = resolved_source
    selected_checkpoint = Path(ckpt_path).expanduser().resolve()
    if source.checkpoint_path != selected_checkpoint:
        raise ValueError(
            "Inference configuration and model loading selected different checkpoints: "
            f"declared={selected_checkpoint!r}, resolved_source={source.checkpoint_path!r}."
        )
    materialized = materialize_checkpoint(source)
    pretraining_head = None
    if model_cfg.classifier.embedding_source in ("head", "last_hidden_layer"):
        pretraining_head = build_representation_head(
            materialized, max_formula_vec, max_dbe_val, device="cpu"
        )
    model = SimpleTokenClassifier(
        model_cfg,
        norm_vec_formula_elements=max_formula_vec,
        max_dbe_val=max_dbe_val,
        num_classes=num_classes,
        mask_logic=model_cfg.mask_logic,
        pretraining_head=pretraining_head,
        embedding_target_dim=embedding_target_dim,
    )

    print(f"[inference] Loading trained weights from {ckpt_path.name}")
    if model_cfg.classifier.classifier_type == "mlp":
        model.load_state_dict(materialized.state_dict, strict=True)
    else:
        _restore_embedding_transfer(model, materialized, source, model_cfg.classifier.embedding_source)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return model, device


def _predict_scores(
    chromatogram: pl.DataFrame,
    model: SimpleTokenClassifier,
    device: torch.device,
    data_cfg: FinetuneDataConfig,
    training_cfg: FinetuneTrainingConfig,
    target_names: list[str],
    num_classes: int,
    batch_size: int,
    *,
    singleton_candidates: bool = False,
) -> pl.DataFrame:
    """Build tokens and return raw, full-width checkpoint probabilities.

    This deliberately has no bounds or metadata behavior.  Plasma inference
    needs to distinguish an ineligible candidate from a class whose bounds did
    not pass, so those concerns belong to its publisher rather than this
    shared model-scoring primitive.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size!r}.")
    singleton_embedding = False
    if singleton_candidates and hasattr(model, "config"):
        classifier_cfg = model.config.classifier
        fidelity_fraction = classifier_cfg.ablation_ground_truth_embedding_fraction
        if fidelity_fraction is not None and fidelity_fraction > 0:
            target = classifier_cfg.cv_embedding_target or "configured ground-truth embedding"
            raise ValueError(
                f"Plasma annotation rows do not contain the required ground-truth embedding target={target!r}; "
                f"ablation_ground_truth_embedding_fraction={fidelity_fraction!r} cannot be evaluated."
            )
        singleton_embedding = classifier_cfg.pooling_strategy is not None or fidelity_fraction is not None
    legacy_two_logit = len(target_names) == 1 and num_classes == 2
    if len(target_names) != num_classes and not legacy_two_logit:
        raise ValueError(
            "Checkpoint target metadata is inconsistent before inference: "
            f"target_names={target_names!r} (count={len(target_names)}), "
            f"num_classes={num_classes}."
        )

    score_schema: dict[str, pl.Series] = {
        "spectrum_id": pl.Series("spectrum_id", [], dtype=pl.UInt32)
    }
    for name in target_names:
        score_schema[f"score_{name}"] = pl.Series(
            f"score_{name}", [], dtype=pl.Float32
        )
    if chromatogram.height == 0:
        return pl.DataFrame(score_schema)

    num_batches = (chromatogram.height + batch_size - 1) // batch_size
    all_ids: list[int] = []
    all_probs: list[np.ndarray] = []
    print(
        f"[inference] Starting prediction loop ({chromatogram.height} spectra over {num_batches} batches)"
    )
    with torch.no_grad():
        for batch_number in range(num_batches):
            start = batch_number * batch_size
            end = min(start + batch_size, chromatogram.height)
            batch_df = chromatogram[start:end]
            samples = token_loader.build_samples_from_dataframe(
                batch_df,
                data_cfg.formula_length,
                model.encoder.mask_logic,
                store_mask=False,
                inference=True,
            )
            batch = pack_samples(samples, with_labels=False).to(device)
            batch_ids = batch.spectrum_id.detach().cpu().numpy().astype(np.uint32)
            if singleton_embedding and model.classifier is not None:
                model_output = model.classifier(model.get_embedding(batch))
            else:
                model_output = model(batch)
            if isinstance(model_output, dict):
                if "class_logits" not in model_output:
                    raise RuntimeError(
                        "Joint inference model output is missing 'class_logits'; "
                        f"available keys={list(model_output.keys())}, "
                        f"spectrum_ids={batch_ids.tolist()[:20]!r}."
                    )
                logits = model_output["class_logits"]
            else:
                logits = model_output
            if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
                raise RuntimeError(
                    "Fine-tuned classifier returned invalid logits: "
                    f"type={type(logits).__name__}, shape={getattr(logits, 'shape', None)!r}, "
                    f"expected=({len(batch_ids)}, {num_classes}), "
                    f"target_names={target_names!r}, spectrum_ids={batch_ids.tolist()[:20]!r}."
                )
            actual_shape = tuple(logits.shape)
            valid_width = actual_shape[1] == num_classes or (
                legacy_two_logit and actual_shape[1] == 2
            )
            if actual_shape[0] != len(batch_ids) or not valid_width:
                raise RuntimeError(
                    "Fine-tuned classifier logits shape does not match checkpoint metadata: "
                    f"expected=({len(batch_ids)}, {num_classes}), actual={actual_shape}, "
                    f"target_names={target_names!r}, spectrum_ids={batch_ids.tolist()[:20]!r}."
                )

            if actual_shape[1] == 1:
                probs_tensor = torch.sigmoid(logits)
            elif (
                training_cfg.target_classes is not None
                or "all_classes" in data_cfg.annotations_to_generate
            ):
                probs_tensor = torch.sigmoid(logits)
            else:
                probs_tensor = torch.softmax(logits, dim=1)
            probs = probs_tensor.detach().cpu().numpy()
            if not np.isfinite(probs).all():
                bad = np.argwhere(~np.isfinite(probs))[:20].tolist()
                raise RuntimeError(
                    "Fine-tuned classifier produced non-finite probabilities: "
                    f"target_names={target_names!r}, bad_indices={bad!r}, "
                    f"spectrum_ids={batch_ids.tolist()[:20]!r}."
                )
            all_ids.extend(int(value) for value in batch_ids.tolist())
            all_probs.append(probs)

    probs_np = np.concatenate(all_probs, axis=0)
    result = pl.DataFrame(
        {"spectrum_id": pl.Series(all_ids, dtype=pl.UInt32)}
    )
    for index, name in enumerate(target_names):
        # A historical one-target classifier has two logits; inference has
        # always exposed its index-zero probability under the sole target.
        source_index = 0 if legacy_two_logit and probs_np.shape[1] == 2 else index
        result = result.with_columns(
            pl.Series(
                f"score_{name}", probs_np[:, source_index].astype(np.float32), dtype=pl.Float32
            )
        )
    return result


def _run_prediction(
    chromatogram: pl.DataFrame,
    chromatogram_all: pl.DataFrame,
    chromatogram_filtered: pl.DataFrame,
    model: SimpleTokenClassifier,
    device: torch.device,
    data_cfg: FinetuneDataConfig,
    training_cfg: FinetuneTrainingConfig,
    target_names: list[str],
    active_targets: list[str],
    num_classes: int,
    batch_size: int,
) -> pl.DataFrame:
    """Run legacy chromatogram inference using the shared score primitive."""
    scores = _predict_scores(
        chromatogram=chromatogram,
        model=model,
        device=device,
        data_cfg=data_cfg,
        training_cfg=training_cfg,
        target_names=target_names,
        num_classes=num_classes,
        batch_size=batch_size,
    )
    if chromatogram.height == 0:
        print("[warning] Empty chromatogram. Returning empty results.")
        return scores.select(
            ["spectrum_id"] + [f"score_{name}" for name in active_targets]
        )

    results = scores.join(other=chromatogram, on="spectrum_id", how="left")
    for cname in target_names:
        bound_col = f"pass_bounds_{cname}"
        score_col = f"score_{cname}"
        if bound_col in chromatogram.columns and score_col in results.columns:
            results = results.with_columns(
                pl.when(pl.col(bound_col) == False)
                .then(pl.lit(-1.0))
                .otherwise(pl.col(score_col))
                .alias(score_col)
            )
    return results


def _order_columns(df: pl.DataFrame) -> pl.DataFrame:
    """
    Reorder columns: Peak ID, spectrum_id, RT (min), precursor_mz, Height,
    then score_* columns alphabetically, then remaining columns.
    Also drops all pass_bounds_* columns.
    """
    cols = df.columns
    score_cols = sorted([c for c in cols if c.startswith("score_")])
    bounds_cols = [c for c in cols if c.startswith("pass_bounds_")]

    priority = ["Peak ID", "spectrum_id", "RT (min)", "precursor_mz", "Height"]
    ordered = [c for c in priority if c in cols]
    ordered.extend(score_cols)
    remaining = [c for c in cols if c not in ordered and c not in bounds_cols]
    ordered.extend(remaining)

    return df.select(ordered)


def _ensemble_results(results_list: list[pl.DataFrame], chromatogram: pl.DataFrame) -> pl.DataFrame:
    if not results_list:
        return pl.DataFrame()
    if len(results_list) == 1:
        return _order_columns(results_list[0])

    # Stack, average scores
    stacked = pl.concat(results_list)
    score_cols = [c for c in results_list[0].columns if c.startswith("score_")]
    avg_scores = stacked.group_by("spectrum_id").agg([pl.col(c).mean() for c in score_cols])
    
    # We take the first df, remove its score columns, and join back our averages
    first_df_no_scores = results_list[0].drop(score_cols)
    ensembled = first_df_no_scores.join(avg_scores, on="spectrum_id", how="left")
    
    return _order_columns(ensembled)


def run_inference(
    chromatogram_path: str | Path,
    checkpoint_dirs: list[Path],
    energy_cfg: InferenceEnergyConfig,
    batch_size: int = 256,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Run an ensemble global inference ("all") across multiple checkpoints.
    """
    print(f"[inference] Running global optimal model ensemble across {len(checkpoint_dirs)} models.")
    
    first_dir = checkpoint_dirs[0]
    first_ckpt_path = _find_checkpoint_file(first_dir)
    data_cfg, model_cfg, first_training_cfg, target_names, num_classes, first_source = _load_configs(first_dir, first_ckpt_path)
    bounds = _load_bounds(first_dir)

    active_targets = target_names
    print(f"[inference] Predicting targets: {active_targets}")

    chromatogram_all, chromatogram_filtered, chromatogram = _prepare_chromatogram(
        chromatogram_path, bounds, energy_cfg=energy_cfg
    )

    all_results = []

    for ckpt_dir in checkpoint_dirs:
        print(f"\n--- Inferring global model from: {ckpt_dir} ---")
        ckpt_path = first_ckpt_path if ckpt_dir == first_dir else _find_checkpoint_file(ckpt_dir)
        if ckpt_dir == first_dir:
            checkpoint_data_cfg, training_cfg, resolved_source = data_cfg, first_training_cfg, first_source
        else:
            checkpoint_data_cfg, model_cfg, training_cfg, _, num_classes, resolved_source = _load_configs(ckpt_dir, ckpt_path)
        model, device = _build_model(
            ckpt_dir,
            ckpt_path,
            model_cfg,
            resolved_source,
            num_classes,
            data_cfg=checkpoint_data_cfg,
            training_cfg=training_cfg,
        )
        
        res = _run_prediction(
            chromatogram=chromatogram,
            chromatogram_all=chromatogram_all,
            chromatogram_filtered=chromatogram_filtered,
            model=model,
            device=device,
            data_cfg=data_cfg,
            training_cfg=training_cfg,
            target_names=target_names,
            active_targets=active_targets,
            num_classes=num_classes,
            batch_size=batch_size,
        )
        all_results.append(res)
        
    ensembled_results = _ensemble_results(all_results, chromatogram)

    # Heuristics
    heuristic_results = apply_fragmentation_rules(chromatogram, active_targets)
    if not heuristic_results.is_empty():
        score_cols = [c for c in ensembled_results.columns if c.startswith("score_")]
        heuristic_results = heuristic_results.join(
            ensembled_results.select(["spectrum_id"] + score_cols), on="spectrum_id", how="left"
        )
        for cname in active_targets:
            col_name = f"score_{cname}"
            if cname not in FRAGMENTATION_RULES and col_name in heuristic_results.columns:
                heuristic_results = heuristic_results.drop(col_name)

    return ensembled_results, heuristic_results, chromatogram_all, chromatogram_filtered


def _parse_args():
    p = argparse.ArgumentParser(
        description="Run GNN inference for amphetamine scoring."
    )
    p.add_argument(
        "--checkpoint-dirs",
        nargs="+",
        required=True,
        help="One or more directories or glob patterns (e.g. 'runs/*') containing best_model.ckpt and configs_used.json",
    )
    p.add_argument(
        "--input", required=True, help="Input chromatogram file (MSDIAL format)."
    )
    p.add_argument(
        "--output",
        required=False,
        default="inference_results",
        help="Output base filename for predictions (suffixes will be added).",
    )
    p.add_argument("--batch-size", type=int, default=256, help="Inference batch size.")
    energy_group = p.add_mutually_exclusive_group(required=True)
    energy_group.add_argument(
        "--nce", type=float, metavar="VALUE",
        help="Normalized collision energy applied to ALL spectra (e.g. --nce 35).",
    )
    energy_group.add_argument(
        "--ce", type=float, metavar="VALUE",
        help="Collision energy in eV; per-spectrum NCE = VALUE / precursor_mz * 500.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    checkpoint_dirs = []
    for pattern in args.checkpoint_dirs:
        matches = glob.glob(pattern)
        if not matches:
            print(f"[warning] Pattern or path '{pattern}' matched nothing.")
        for match in matches:
            p = Path(match)
            if p.is_dir() and p not in checkpoint_dirs:
                checkpoint_dirs.append(p)

    if not checkpoint_dirs:
        raise FileNotFoundError("No valid checkpoint directories found from the provided input.")

    # Build energy config from the mutually exclusive CLI flags.
    if args.nce is not None:
        energy_cfg = InferenceEnergyConfig(mode="nce", value=args.nce)
    else:
        energy_cfg = InferenceEnergyConfig(mode="ce", value=args.ce)

    # Ensure configs are matching
    _validate_ensemble_configs(checkpoint_dirs)

    results, heuristic_results, chromatogram_all, chromatogram_filtered = run_inference(
        chromatogram_path=args.input,
        checkpoint_dirs=checkpoint_dirs,
        energy_cfg=energy_cfg,
        batch_size=args.batch_size,
    )
    print(f"\n[inference] Successfully completed inference. Writing results to disk...")
    print(f"  -> Writing main predictions: {args.output}.parquet/xlsx")
    results.write_parquet(args.output + ".parquet")
    results.write_excel(args.output + ".xlsx")

    if heuristic_results is not None and not heuristic_results.is_empty():
        print(
            f"  -> Writing heuristic predictions: {args.output}_heuristic.parquet/xlsx"
        )
        heuristic_results.write_parquet(args.output + "_heuristic.parquet")
        heuristic_results.write_excel(args.output + "_heuristic.xlsx")
    else:
        print(
            "  -> No spectra passed fragmentation rules for the active classes (heuristic files skipped)."
        )

    if chromatogram_all is not None:
        print(
            f"  -> Writing full chromatogram trace: {args.output}_all_peaks.parquet/xlsx"
        )
        chromatogram_all.write_parquet(args.output + "_all_peaks.parquet")
        chromatogram_all.write_excel(args.output + "_all_peaks.xlsx")
    if chromatogram_filtered is not None:
        print(
            f"  -> Writing bounds-filtered chromatogram trace: {args.output}_filtered_peaks.parquet/xlsx"
        )
        chromatogram_filtered.write_parquet(args.output + "_filtered_peaks.parquet")
        chromatogram_filtered.write_excel(args.output + "_filtered_peaks.xlsx")

    print("[inference] Task completely finished.")
