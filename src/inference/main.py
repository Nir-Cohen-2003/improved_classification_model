import argparse
import json
import re
from dataclasses import fields
from pathlib import Path
from typing import ChainMap, List, Optional

import numpy as np
import polars as pl
import torch
from hrms_utils.formats import annotate_chromatogram_with_formulas, get_chromatogram
from torch_geometric.data import Data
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


def _prepare_chromatogram(
    chromatogram_path: str | Path,
    bounds: dict,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Load chromatogram, annotate formulas, rename columns, filter and preprocess.

    Returns:
        chromatogram_all: all spectra (before filtering), written to _all_peaks output
        chromatogram_filtered: spectra that passed bounds filtering, written to _filtered_peaks output
        chromatogram: spectra ready for graph building (>=3 clean peaks, bounds-filtered)
    """
    chromatogram = get_chromatogram(chromatogram_path).filter(
        pl.col("msms_m/z").is_not_null()
    )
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
        .filter(pl.col("num_clean_peaks") >= 3)
    )

    chromatogram = prepare_chromatogram(chromatogram)
    chromatogram = apply_bounds_filter(chromatogram, bounds)
    chromatogram_filtered = chromatogram.clone()
    chromatogram = chromatogram.with_columns(
        num_clean_peaks=pl.col("clean_spectrum_formula_array").list.len()
    )

    return chromatogram_all, chromatogram_filtered, chromatogram


def _build_model(
    checkpoint_dir: Path,
    ckpt_path: Path,
    model_cfg: FinetuneModelConfig,
    num_classes: int,
) -> tuple[SimpleGNNClassifier, torch.device]:
    """
    Load featurizer metadata, instantiate SimpleGNNClassifier, and load weights.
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return model, device


def _run_prediction(
    graphs: List[Data],
    chromatogram: pl.DataFrame,
    chromatogram_all: pl.DataFrame,
    chromatogram_filtered: pl.DataFrame,
    model: SimpleGNNClassifier,
    device: torch.device,
    data_cfg: FinetuneDataConfig,
    training_cfg: FinetuneTrainingConfig,
    target_names: list[str],
    active_targets: list[str],
    focus_class: Optional[str],
    num_classes: int,
    batch_size: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Run model prediction on pre-built graphs and construct results DataFrames.
    """
    if not graphs:
        print("[warning] No graphs constructed. Returning empty results.")
        res_cols = {"spectrum_id": []}
        for cname in active_targets:
            res_cols[f"score_{cname}"] = []
        return (
            pl.DataFrame(res_cols),
            pl.DataFrame(),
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
                probs = torch.sigmoid(logits).cpu().numpy()
            elif (
                training_cfg.target_classes is not None
                or "all_classes" in data_cfg.annotations_to_generate
            ):
                probs = torch.sigmoid(logits).cpu().numpy()
            else:
                probs = torch.softmax(logits, dim=1).cpu().numpy()

            spectrum_ids.extend(batch.spectrum_id.cpu().numpy())
            all_probs.append(probs)

    probs_np = np.concatenate(all_probs, axis=0)

    res_cols = {"spectrum_id": spectrum_ids}
    for i, cname in enumerate(target_names):
        if focus_class and cname != focus_class:
            continue
        if probs_np.shape[1] == 2 and len(target_names) == 1:
            res_cols[f"score_{cname}"] = probs_np[:, 0]
        else:
            res_cols[f"score_{cname}"] = probs_np[:, i]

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

    heuristic_results = apply_fragmentation_rules(chromatogram, active_targets)
    if not heuristic_results.is_empty():
        score_cols = [c for c in results.columns if c.startswith("score_")]
        heuristic_results = heuristic_results.join(
            results.select(["spectrum_id"] + score_cols), on="spectrum_id", how="left"
        )
        for cname in active_targets:
            col_name = f"score_{cname}"
            if (
                cname not in FRAGMENTATION_RULES
                and col_name in heuristic_results.columns
            ):
                heuristic_results = heuristic_results.drop(col_name)

    return _order_columns(results), heuristic_results


def _order_columns(df: pl.DataFrame) -> pl.DataFrame:
    """
    Reorder columns: Peak ID, spectrum_id, RT (min), precursor_mass, Height,
    then score_* columns alphabetically, then remaining columns.
    Also drops all pass_bounds_* columns.
    """
    cols = df.columns
    score_cols = sorted([c for c in cols if c.startswith("score_")])
    bounds_cols = [c for c in cols if c.startswith("pass_bounds_")]

    priority = ["Peak ID", "spectrum_id", "RT (min)", "precursor_mass", "Height"]
    ordered = [c for c in priority if c in cols]
    ordered.extend(score_cols)
    remaining = [c for c in cols if c not in ordered and c not in bounds_cols]
    ordered.extend(remaining)

    return df.select(ordered)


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

    focus_class = None
    if "per_class_metrics" in str(ckpt_path.parent):
        match = re.search(r"best_model_(.*)\.ckpt", ckpt_path.name)
        if match:
            safe_cname = match.group(1)
            for cname in target_names:
                if (
                    cname.replace("/", "_").replace(" ", "_").replace(":", "_")
                    == safe_cname
                ):
                    focus_class = cname
                    break

    if focus_class:
        print(f"[inference] Detected per-class optimal checkpoint for: {focus_class}")
        active_targets = [focus_class]
    else:
        active_targets = target_names
        print(f"[inference] Predicting targets: {active_targets}")

    chromatogram_all, chromatogram_filtered, chromatogram = _prepare_chromatogram(
        chromatogram_path, bounds
    )

    graphs = get_graphs(chromatogram, data_cfg, inference=True)
    model, device = _build_model(checkpoint_dir, ckpt_path, model_cfg, num_classes)

    return _run_prediction(
        graphs=graphs,
        chromatogram=chromatogram,
        chromatogram_all=chromatogram_all,
        chromatogram_filtered=chromatogram_filtered,
        model=model,
        device=device,
        data_cfg=data_cfg,
        training_cfg=training_cfg,
        target_names=target_names,
        active_targets=active_targets,
        focus_class=focus_class,
        num_classes=num_classes,
        batch_size=batch_size,
    )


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
        data_cfg, model_cfg, training_cfg, target_names, num_classes = _load_configs(
            ckpt_dir
        )

        per_class_dir = ckpt_dir / "per_class_metrics"
        available_models = {}
        if per_class_dir.exists():
            for p in per_class_dir.glob("best_model_*.ckpt"):
                safe_cname = p.stem.replace("best_model_", "")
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

        bounds = _load_bounds(ckpt_dir)
        chromatogram_all, chromatogram_filtered, chromatogram = _prepare_chromatogram(
            args.input, bounds
        )
        graphs = get_graphs(chromatogram, data_cfg, inference=True)

        results_list = []
        heuristic_list = []

        for cname in classes_to_run:
            if cname not in available_models:
                print(
                    f"[inference] Error: No per-class model found for '{cname}'. Available: {list(available_models.keys())}"
                )
                continue

            ckpt_name = f"per_class_metrics/{available_models[cname]}"
            ckpt_path = _find_checkpoint_file(ckpt_dir, ckpt_name)
            model, device = _build_model(
                ckpt_dir, ckpt_path, model_cfg, num_classes
            )

            focus_class = cname
            active_targets = [focus_class]
            print(f"[inference] Detected per-class optimal checkpoint for: {focus_class}")

            print(f"\n--- Inferring class: {cname} ---")
            res, heur = _run_prediction(
                graphs=graphs,
                chromatogram=chromatogram,
                chromatogram_all=chromatogram_all,
                chromatogram_filtered=chromatogram_filtered,
                model=model,
                device=device,
                data_cfg=data_cfg,
                training_cfg=training_cfg,
                target_names=target_names,
                active_targets=active_targets,
                focus_class=focus_class,
                num_classes=num_classes,
                batch_size=args.batch_size,
            )

            results_list.append(res)
            if not heur.is_empty():
                heuristic_list.append(heur)

        if not results_list:
            print("[inference] No inference results generated.")
            exit(1)

        results = results_list[0]
        for r in results_list[1:]:
            score_cols = [c for c in r.columns if c.startswith("score_")]
            if score_cols:
                results = results.join(
                    r.select(["spectrum_id"] + score_cols), on="spectrum_id", how="left"
                )

        results = _order_columns(results)

        if heuristic_list:
            heuristic_results = heuristic_list[0]
            for h in heuristic_list[1:]:
                score_cols = [c for c in h.columns if c.startswith("score_")]
                if score_cols:
                    heuristic_results = heuristic_results.join(
                        h.select(["spectrum_id"] + score_cols),
                        on="spectrum_id",
                        how="left",
                    )
        else:
            heuristic_results = pl.DataFrame()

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
