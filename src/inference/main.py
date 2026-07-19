import argparse
import glob
import json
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
from .fragmentation_rules import FRAGMENTATION_RULES, apply_fragmentation_rules


@dataclass
class InferenceEnergyConfig:
    mode: Literal["nce", "ce"]
    value: float


def _find_checkpoint_file(ckpt_dir: Path, preferred: Optional[str] = None) -> Path:
    """
    Resolve checkpoint to load.

    Rules:
      - If 'preferred' is given, that exact file must exist.
      - Otherwise require best_model.ckpt (new convention).
    No fallback to other *.ckpt files.
    """
    if preferred:
        p = ckpt_dir / preferred
        if not p.exists():
            raise FileNotFoundError(
                f"Specified checkpoint '{preferred}' not found in {ckpt_dir}"
            )
        return p
    best = ckpt_dir / "best_model.ckpt"
    if not best.exists():
        raise FileNotFoundError(
            f"best_model.ckpt not found in {ckpt_dir}. Training must produce this file."
        )
    return best


def _filter_kwargs(cls, kwargs):
    valid_keys = {f.name for f in fields(cls)}
    return {k: v for k, v in kwargs.items() if k in valid_keys}


def _load_configs(ckpt_dir: Path):
    cfg_path = ckpt_dir / "configs_used.json"
    with open(cfg_path, "r") as fh:
        payload = json.load(fh)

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
    model_cfg.encoder_architecture.formula_length = data_cfg.formula_length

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

    return data_cfg, model_cfg, training_cfg, target_names, num_classes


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
    data_cfg0, model_cfg0, _, target_names0, num_classes0 = _load_configs(first_dir)
    bounds0 = _load_bounds(first_dir)
    
    with open(first_dir / "featurizer_meta.json", "r") as fh:
        meta0 = json.load(fh)

    for ckpt_dir in checkpoint_dirs[1:]:
        data_cfg, model_cfg, _, target_names, num_classes = _load_configs(ckpt_dir)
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


def _build_model(
    checkpoint_dir: Path,
    ckpt_path: Path,
    model_cfg: FinetuneModelConfig,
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

    norm_vec = meta.get("norm_vec_formula_elements")
    max_dbe = meta.get("max_dbe_val")

    if not norm_vec or max_dbe is None:
        raise ValueError(
            f"featurizer_meta.json in {checkpoint_dir} is malformed or missing keys."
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

    model = SimpleTokenClassifier(
        model_cfg,
        norm_vec_formula_elements=max_formula_vec,
        max_dbe_val=max_dbe_val,
        num_classes=num_classes,
        mask_logic=model_cfg.mask_logic,
        embedding_target_dim=embedding_target_dim,
    )

    print(f"[inference] Loading trained weights from {ckpt_path.name}")
    model_state = _load_model_state_from_checkpoint(ckpt_path)
    model.load_state_dict(model_state, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return model, device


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
    focus_class: Optional[str],
    num_classes: int,
    batch_size: int,
) -> pl.DataFrame:
    """
    Run model prediction on chromatogram rows and construct results DataFrames.
    """
    num_spectra = chromatogram.height
    if num_spectra == 0:
        print("[warning] Empty chromatogram. Returning empty results.")
        res_cols = {"spectrum_id": []}
        for cname in active_targets:
            res_cols[f"score_{cname}"] = []
        return pl.DataFrame(res_cols)

    num_batches = (num_spectra + batch_size - 1) // batch_size
    spectrum_ids = []
    all_probs = []
    print(
        f"[inference] Starting prediction loop ({num_spectra} spectra over {num_batches} batches)"
    )
    with torch.no_grad():
        for i in range(num_batches):
            if (i + 1) % max(1, num_batches // 10) == 0 or (i + 1) == num_batches:
                print(f"[inference]   Processed batch {i + 1}/{num_batches}...")
            start = i * batch_size
            end = min(start + batch_size, num_spectra)
            batch_df = chromatogram[start:end]
            samples = token_loader.build_samples_from_dataframe(
                batch_df, data_cfg.formula_length, model.encoder.mask_logic, store_mask=False, inference=True
            )
            batch = pack_samples(samples, with_labels=False).to(device)
            model_output = model(batch)
            if isinstance(model_output, dict):
                if "class_logits" not in model_output:
                    raise RuntimeError(
                        "Joint inference model output is missing 'class_logits'; "
                        f"available keys={list(model_output.keys())}."
                    )
                logits = model_output["class_logits"]
            else:
                logits = model_output
            if logits.shape[1] == 1:
                probs = torch.sigmoid(logits).cpu().numpy()
            elif (
                training_cfg.target_classes is not None
                or "all_classes" in data_cfg.annotations_to_generate
            ):
                probs = torch.sigmoid(logits).cpu().numpy()
            else:
                probs = torch.softmax(logits, dim=1).cpu().numpy()

            spectrum_ids.extend(batch.spectrum_id.cpu().numpy().tolist())
            all_probs.append(probs)

    probs_np = np.concatenate(all_probs, axis=0)

    res_cols = {"spectrum_id": spectrum_ids}
    for i, cname in enumerate(target_names):
        if focus_class and cname != focus_class:
            continue
        if probs_np.shape[1] == 2 and len(target_names) == 1:
            res_cols[f"score_{cname}"] = probs_np[:, 0].tolist()
        else:
            res_cols[f"score_{cname}"] = probs_np[:, i].tolist()

    results = pl.DataFrame(res_cols)
    results = results.join(other=chromatogram, on="spectrum_id", how="left")

    for cname in target_names:
        if focus_class and cname != focus_class:
            continue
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
    checkpoint_name: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Run an ensemble global inference ("all") across multiple checkpoints.
    """
    print(f"[inference] Running global optimal model ensemble across {len(checkpoint_dirs)} models.")
    
    first_dir = checkpoint_dirs[0]
    data_cfg, model_cfg, _, target_names, num_classes = _load_configs(first_dir)
    bounds = _load_bounds(first_dir)

    active_targets = target_names
    print(f"[inference] Predicting targets: {active_targets}")

    chromatogram_all, chromatogram_filtered, chromatogram = _prepare_chromatogram(
        chromatogram_path, bounds, energy_cfg=energy_cfg
    )

    all_results = []

    for ckpt_dir in checkpoint_dirs:
        print(f"\n--- Inferring global model from: {ckpt_dir} ---")
        checkpoint_data_cfg, model_cfg, training_cfg, _, _ = _load_configs(ckpt_dir)
        ckpt_path = _find_checkpoint_file(ckpt_dir, checkpoint_name)
        model, device = _build_model(
            ckpt_dir,
            ckpt_path,
            model_cfg,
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
            focus_class=None,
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
    p.add_argument(
        "--checkpoint-name",
        default=None,
        help="Explicit checkpoint filename (overrides best_model.ckpt).",
    )
    p.add_argument(
        "--classes",
        nargs="+",
        default=["all"],
        help="Classes to infer: 'all' (global model), 'all_optimized' (per-class models), or specific class names.",
    )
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


def _get_safe_cname(cname: str) -> str:
    return cname.replace("/", "_").replace(" ", "_").replace(":", "_")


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

    if "all" in args.classes and len(args.classes) == 1:
        results, heuristic_results, chromatogram_all, chromatogram_filtered = (
            run_inference(
                chromatogram_path=args.input,
                checkpoint_dirs=checkpoint_dirs,
                energy_cfg=energy_cfg,
                batch_size=args.batch_size,
                checkpoint_name=args.checkpoint_name,
            )
        )
    else:
        first_dir = checkpoint_dirs[0]
        data_cfg, model_cfg, _, target_names, num_classes = _load_configs(first_dir)
        bounds = _load_bounds(first_dir)

        # For per-class models, we check all checkpoint dirs for available models
        # A class is available if AT LEAST ONE checkpoint dir has it.
        available_models_map = {cname: [] for cname in target_names}
        
        for ckpt_dir in checkpoint_dirs:
            per_class_dir = ckpt_dir / "per_class_metrics"
            if per_class_dir.exists():
                for p in per_class_dir.glob("best_model_*.ckpt"):
                    safe_cname = p.stem.replace("best_model_", "")
                    for cname in target_names:
                        if _get_safe_cname(cname) == safe_cname:
                            available_models_map[cname].append((ckpt_dir, p.name))
        
        available_classes = [c for c, lst in available_models_map.items() if lst]

        if "all_optimized" in args.classes:
            classes_to_run = available_classes
            if not classes_to_run:
                print(
                    "[inference] Error: 'all_optimized' requested but no per-class models found across checkpoint directories."
                )
                exit(1)
            print(f"[inference] Running {len(classes_to_run)} optimized per-class models.")
        else:
            classes_to_run = args.classes

        chromatogram_all, chromatogram_filtered, chromatogram = _prepare_chromatogram(
            args.input, bounds, energy_cfg=energy_cfg
        )

        class_results_list = []
        heuristic_list = []

        for cname in classes_to_run:
            if cname not in available_classes:
                print(
                    f"[inference] Error: No per-class models found for '{cname}'. Available: {available_classes}"
                )
                continue

            active_targets = [cname]
            models_for_class = available_models_map[cname]
            print(f"\n--- Inferring class: {cname} (Ensemble of {len(models_for_class)} models) ---")
            
            cname_res_list = []
            for ckpt_dir, model_filename in models_for_class:
                checkpoint_data_cfg, model_cfg, training_cfg, _, _ = _load_configs(ckpt_dir)
                ckpt_name = f"per_class_metrics/{model_filename}"
                ckpt_path = _find_checkpoint_file(ckpt_dir, ckpt_name)
                
                model, device = _build_model(
                    ckpt_dir,
                    ckpt_path,
                    model_cfg,
                    num_classes,
                    data_cfg=checkpoint_data_cfg,
                    training_cfg=training_cfg,
                )

                print(f"[inference] Inferring using checkpoint from {ckpt_dir.name}...")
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
                    focus_class=cname,
                    num_classes=num_classes,
                    batch_size=args.batch_size,
                )
                cname_res_list.append(res)
            
            cname_ensembled = _ensemble_results(cname_res_list, chromatogram)
            class_results_list.append(cname_ensembled)

        if not class_results_list:
            print("[inference] No inference results generated.")
            exit(1)

        # Merge columns across different classes
        results = class_results_list[0]
        for r in class_results_list[1:]:
            score_cols = [c for c in r.columns if c.startswith("score_")]
            if score_cols:
                results = results.join(
                    r.select(["spectrum_id"] + score_cols), on="spectrum_id", how="left"
                )

        results = _order_columns(results)
        
        # Apply heuristics globally across the final combined classes
        # The user's code joined them manually before, let's just do apply_fragmentation_rules once
        # over the active targets that actually successfully ran.
        successful_classes = [c for c in classes_to_run if c in available_classes]
        heuristic_results = apply_fragmentation_rules(chromatogram, successful_classes)
        if not heuristic_results.is_empty():
            score_cols = [c for c in results.columns if c.startswith("score_")]
            heuristic_results = heuristic_results.join(
                results.select(["spectrum_id"] + score_cols),
                on="spectrum_id",
                how="left",
            )
            for cname in successful_classes:
                col_name = f"score_{cname}"
                if cname not in FRAGMENTATION_RULES and col_name in heuristic_results.columns:
                    heuristic_results = heuristic_results.drop(col_name)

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
