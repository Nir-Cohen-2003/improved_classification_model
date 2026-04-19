import argparse
import json
import re
from dataclasses import fields
from pathlib import Path
from typing import ChainMap, Optional

import numpy as np
import polars as pl
import torch
from hrms_utils.formats import annotate_chromatogram_with_formulas, get_chromatogram
from torch_geometric.loader import DataLoader as PyGDataLoader

from ..configs import FinetuneDataConfig, FinetuneModelConfig, FinetuneTrainingConfig
from ..configs.definitions import GNNArchitectureConfig, MLPHeadConfig
from ..data.data_preprocessing import apply_bounds_filter, prepare_chromatogram
from ..data.graph_building.graph_builder import get_graphs
from ..data.mol_annotation import FLAT_CLASSES
from ..model.simple_gnn import SimpleGNNClassifier
from .fragmentation_rules import FRAGMENTATION_RULES, apply_fragmentation_rules


def _find_checkpoint_file(ckpt_dir: Path, preferred: Optional[str] = None) -> Path:
    """
    Resolve checkpoint to load.

    Rules:
      - If 'preferred' is given, that exact file must exist.
      - Otherwise require best_model.ckpt (new convention).
    No fallback to other *.ckpt files.
    """
    # unchanged logic; still reuse the Lightning checkpoint as the container for model.* params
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
    data_cfg = FinetuneDataConfig(**_filter_kwargs(FinetuneDataConfig, data_kwargs))

    # Handle backwards compatibility for num_classes
    model_kwargs = payload.get("model_config", {})
    if "num_classes" in model_kwargs:
        model_kwargs.pop("num_classes")

    if "encoder_architecture" in model_kwargs and isinstance(
        model_kwargs["encoder_architecture"], dict
    ):
        model_kwargs["encoder_architecture"] = GNNArchitectureConfig(
            **_filter_kwargs(
                GNNArchitectureConfig, model_kwargs["encoder_architecture"]
            )
        )
    if "head" in model_kwargs and isinstance(model_kwargs["head"], dict):
        model_kwargs["head"] = MLPHeadConfig(
            **_filter_kwargs(MLPHeadConfig, model_kwargs["head"])
        )

    model_cfg = FinetuneModelConfig(**_filter_kwargs(FinetuneModelConfig, model_kwargs))

    training_kwargs = payload.get("training_config", {})
    training_cfg = FinetuneTrainingConfig(
        **_filter_kwargs(FinetuneTrainingConfig, training_kwargs)
    )
    # ensure consistency (training pipeline mutated these)
    # Handle both old and new config structures
    if hasattr(model_cfg, "encoder_architecture"):
        model_cfg.encoder_architecture.formula_length = data_cfg.formula_length
        model_cfg.encoder_architecture.graph_type = data_cfg.graph_type
    else:
        # Legacy support
        model_cfg.formula_length = data_cfg.formula_length
        model_cfg.graph_type = data_cfg.graph_type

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


def _load_model_state_from_checkpoint(ckpt_path: Path) -> dict:
    """
    Load the Lightning checkpoint and extract only the underlying model.* parameters.

    We strip the 'model.' prefix so they match SimpleGNNClassifier's state_dict.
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


def run_inference(
    chromatogram_path: str | Path,
    checkpoint_dir: str | Path,
    batch_size: int = 256,
    checkpoint_name: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Load model, configs, and bounds from checkpoint_dir and run inference.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    data_cfg, model_cfg, training_cfg, target_names, num_classes = _load_configs(
        checkpoint_dir
    )
    bounds = _load_bounds(checkpoint_dir)

    ckpt_path = _find_checkpoint_file(checkpoint_dir, checkpoint_name)

    # Detect if we are using a per-class optimal checkpoint
    # Format usually: best_model_{safe_cname}.ckpt in per_class_metrics/
    focus_class = None
    if "per_class_metrics" in str(ckpt_path.parent):
        match = re.search(r"best_model_(.*)\.ckpt", ckpt_path.name)
        if match:
            safe_cname = match.group(1)
            # Find the original class name from target_names
            for cname in target_names:
                if (
                    cname.replace("/", "_").replace(" ", "_").replace(":", "_")
                    == safe_cname
                ):
                    focus_class = cname
                    break

    if focus_class:
        print(f"[inference] Detected per-class optimal checkpoint for: {focus_class}")
        # When using a per-class checkpoint, we only predict that one class
        # But we must be careful: the model head dimension might still be the full one
        # unless we only load the specific index.
        # Actually, we'll run the full model but only report the focus_class.
        active_targets = [focus_class]
    else:
        active_targets = target_names
        print(f"[inference] Predicting targets: {active_targets}")

    chromatogram = get_chromatogram(chromatogram_path).filter(
        pl.col("msms_m/z").is_not_null()
    )
    # now, the GNN expect charged formulas (ions).
    chromatogram = annotate_chromatogram_with_formulas(chromatogram=chromatogram)
    chromatogram = chromatogram.with_row_index(offset=1, name="spectrum_id")
    chromatogram_all = chromatogram.clone()

    chromatogram = (
        chromatogram.rename(
            {
                "Precursor_mz_MSDIAL": "precursor_mass",
                "precursor_formula": "Formula_array",
                "cleaned_spectrum_formulas": "clean_spectrum_formula_array",
                "cleaned_msms_intensity": "clean_spectrum_intensity",
            }
        )
        .with_columns(
            num_clean_peaks=pl.col("clean_spectrum_formula_array").list.len(),
            Collision_energy_NCE=pl.lit(35.0),
            Ion_mode=pl.lit("P"),
        )
        .filter(pl.col("num_clean_peaks") > 0)
    )

    chromatogram = prepare_chromatogram(chromatogram)
    chromatogram = apply_bounds_filter(chromatogram, bounds)
    chromatogram_filtered = chromatogram.clone()
    # Recalculate num_clean_peaks AFTER all filtering to ensure consistency
    chromatogram = chromatogram.with_columns(
        num_clean_peaks=pl.col("clean_spectrum_formula_array").list.len()
    )

    # Heuristic route: apply rules only for active targets that have them
    heuristic_results = apply_fragmentation_rules(chromatogram, active_targets)

    # AI route
    graphs = get_graphs(chromatogram, data_cfg, inference=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------------------------
    # 1. ALWAYS read featurizer_meta.json to guarantee exact match
    # -------------------------------------------------------------------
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
        f"[inference] Instantiating SimpleGNNClassifier (formula_length={max_formula_vec.shape[0]}, max_dbe={max_dbe_val})"
    )
    model = SimpleGNNClassifier(
        model_cfg,
        norm_vec_formula_elements=max_formula_vec,
        max_dbe_val=max_dbe_val,
        num_classes=num_classes,
    )

    print(f"[inference] Loading trained weights from {ckpt_path.name}")
    model_state = _load_model_state_from_checkpoint(ckpt_path)
    model.load_state_dict(model_state, strict=True)
    model.to(device)
    model.eval()

    if not graphs:
        # If no graphs but we had chromatogram rows, it might be that none passed graph building
        # Return empty results
        print("[warning] No graphs constructed. Returning empty results.")
        res_cols = {"spectrum_id": []}
        for cname in active_targets:
            res_cols[f"score_{cname}"] = []
        return (
            pl.DataFrame(res_cols),
            heuristic_results,
            chromatogram_all,
            chromatogram_filtered,
        )

    loader = PyGDataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)

    spectrum_ids = []
    all_probs = []
    num_batches = len(loader)
    print(
        f"[inference] Starting prediction loop ({len(graphs)} graphs over {num_batches} batches)"
    )
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if (i + 1) % max(1, num_batches // 10) == 0 or (i + 1) == num_batches:
                print(f"[inference]   Processed batch {i + 1}/{num_batches}...")
            batch = batch.to(device)
            logits = model(batch)
            if logits.shape[1] == 1:
                # Binary classification logic (sigmoid)
                probs = torch.sigmoid(logits).cpu().numpy()
            elif (
                training_cfg.target_classes is not None
                or "all_classes" in data_cfg.annotations_to_generate
            ):
                # Multi-label logic (sigmoid)
                probs = torch.sigmoid(logits).cpu().numpy()
            else:
                # Legacy multi-class logic (softmax)
                probs = torch.softmax(logits, dim=1).cpu().numpy()

            spectrum_ids.extend(batch.spectrum_id.cpu().numpy())
            all_probs.append(probs)

    probs_np = np.concatenate(all_probs, axis=0)

    # Results DF construction
    res_cols = {"spectrum_id": spectrum_ids}
    for i, cname in enumerate(target_names):
        if focus_class and cname != focus_class:
            continue
        # In multi-target models, probs_np has shape (N, len(target_names))
        # In legacy binary models, it has shape (N, 2) and we want [:, 0]
        if probs_np.shape[1] == 2 and len(target_names) == 1:
            res_cols[f"score_{cname}"] = probs_np[:, 0]
        else:
            res_cols[f"score_{cname}"] = probs_np[:, i]

    results = pl.DataFrame(res_cols)
    results = results.join(other=chromatogram, on="spectrum_id", how="left")

    # Overwrite scores with -1 for classes that failed bounds
    for cname in target_names:
        if focus_class and cname != focus_class:
            continue
        bound_col = f"pass_bounds_{cname}"
        score_col = f"score_{cname}"
        if bound_col in chromatogram.columns and score_col in results.columns:
            # When the class failed bounds (False), set score to -1
            results = results.with_columns(
                pl.when(pl.col(bound_col) == False)
                .then(pl.lit(-1.0))
                .otherwise(pl.col(score_col))
                .alias(score_col)
            )

    # In heuristic_results, we only want columns for classes that have fragmentation rules
    # and were predicted.
    if not heuristic_results.is_empty():
        # Heuristic results currently contains all original columns from chromatogram
        # We want to join it with the scores
        score_cols = [c for c in results.columns if c.startswith("score_")]
        heuristic_results = heuristic_results.join(
            results.select(["spectrum_id"] + score_cols), on="spectrum_id", how="left"
        )
        # Final cleanup: if a class lacks fragmentation rules, it shouldn't be here?
        # The prompt said: "for those with, apply and put it into the new file.
        # if a class lacks fragmentation rules, don't have a column for it in the file with fragmentation rules."
        # This implies we might want to drop score columns for classes without rules in heuristic file.
        for cname in active_targets:
            col_name = f"score_{cname}"
            if (
                cname not in FRAGMENTATION_RULES
                and col_name in heuristic_results.columns
            ):
                heuristic_results = heuristic_results.drop(col_name)

    return results, heuristic_results, chromatogram_all, chromatogram_filtered


def _parse_args():
    p = argparse.ArgumentParser(
        description="Run GNN inference for amphetamine scoring."
    )
    p.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Directory containing best_model.ckpt and configs_used.json",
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
    return p.parse_args()


def _get_safe_cname(cname: str) -> str:
    return cname.replace("/", "_").replace(" ", "_").replace(":", "_")


if __name__ == "__main__":
    args = _parse_args()
    from pathlib import Path

    import polars as pl

    ckpt_dir = Path(args.checkpoint_dir)

    if "all" in args.classes and len(args.classes) == 1:
        print("[inference] Running global optimal model.")
        results, heuristic_results, chromatogram_all, chromatogram_filtered = (
            run_inference(
                chromatogram_path=args.input,
                checkpoint_dir=args.checkpoint_dir,
                batch_size=args.batch_size,
                checkpoint_name=args.checkpoint_name,
            )
        )
    else:
        # Load configs to get all target names
        data_cfg, model_cfg, training_cfg, target_names, num_classes = _load_configs(
            ckpt_dir
        )

        per_class_dir = ckpt_dir / "per_class_metrics"
        available_models = {}
        if per_class_dir.exists():
            for p in per_class_dir.glob("best_model_*.ckpt"):
                # extract safe cname
                safe_cname = p.stem.replace("best_model_", "")
                # map back to original cname
                for cname in target_names:
                    if _get_safe_cname(cname) == safe_cname:
                        available_models[cname] = p.name

        if "all_optimized" in args.classes:
            classes_to_run = list(available_models.keys())
            if not classes_to_run:
                print(
                    "[inference] Error: 'all_optimized' requested but no per-class models found in per_class_metrics/."
                )
                exit(1)
            print(
                f"[inference] Running all {len(classes_to_run)} optimized per-class models."
            )
        else:
            classes_to_run = args.classes

        results_list = []
        heuristic_list = []
        chromatogram_all, chromatogram_filtered = None, None

        for cname in classes_to_run:
            if cname not in available_models:
                print(
                    f"[inference] Error: No per-class model found for '{cname}'. Available: {list(available_models.keys())}"
                )
                continue

            ckpt_name = f"per_class_metrics/{available_models[cname]}"
            print(f"\n--- Inferring class: {cname} ---")
            res, heur, chrom_all, chrom_filt = run_inference(
                chromatogram_path=args.input,
                checkpoint_dir=args.checkpoint_dir,
                batch_size=args.batch_size,
                checkpoint_name=ckpt_name,
            )

            # keep chroms from the first run
            if chromatogram_all is None:
                chromatogram_all = chrom_all
                chromatogram_filtered = chrom_filt

            results_list.append(res)
            if not heur.is_empty():
                heuristic_list.append(heur)

        if not results_list:
            print("[inference] No inference results generated.")
            exit(1)

        # Merge results
        results = results_list[0]
        for r in results_list[1:]:
            # Left join on spectrum_id
            # Note: r might have score_X columns, only keep spectrum_id and score_X
            score_cols = [c for c in r.columns if c.startswith("score_")]
            if score_cols:
                results = results.join(
                    r.select(["spectrum_id"] + score_cols), on="spectrum_id", how="left"
                )

        if heuristic_list:
            # Similar for heuristics, though they might have original columns too
            heuristic_results = heuristic_list[0]
            for h in heuristic_list[1:]:
                # Only join the newly added score columns from h
                score_cols = [c for c in h.columns if c.startswith("score_")]
                # Also drop overlapping score columns if any? Should not happen since models are per-class
                if score_cols:
                    heuristic_results = heuristic_results.join(
                        h.select(["spectrum_id"] + score_cols),
                        on="spectrum_id",
                        how="left",
                    )
        else:
            heuristic_results = pl.DataFrame()

    print(f"\n[inference] Successfully completed inference. Writing results to disk...")
    # args.output is without file suffix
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
