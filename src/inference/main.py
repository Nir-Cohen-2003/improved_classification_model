import argparse
import yaml
from pathlib import Path
from typing import ChainMap, Optional

import numpy as np
import polars as pl
import torch
from hrms_utils.formats import annotate_chromatogram_with_formulas, get_chromatogram
from torch_geometric.loader import DataLoader as PyGDataLoader

from ..config import DataConfig, ModelConfig, TrainingConfig
from ..data.data_preprocessing import apply_bounds_filter, prepare_chromatogram
from ..data.graph_building.graph_builder import get_graphs
from ..model.simple_gnn import SimpleGNNClassifier
from .fragmentation_rules import fragments_like_amphetamine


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


import yaml
def _load_configs(ckpt_dir: Path):
    cfg_path = ckpt_dir / "configs_used.yaml"
    with open(cfg_path, "r") as fh:
        payload = yaml.safe_load(fh)
    data_cfg = DataConfig(**payload["data_config"])
    model_cfg = ModelConfig(**payload["model_config"])
    training_cfg = TrainingConfig(**payload["training_config"])
    # ensure consistency (training pipeline mutated these)
    model_cfg.formula_length = data_cfg.formula_length
    model_cfg.graph_type = data_cfg.graph_type
    return data_cfg, model_cfg, training_cfg


def _load_bounds(ckpt_dir: Path) -> dict:
    bounds_path = ckpt_dir / "bounds_meta.yaml"
    with open(bounds_path, "r") as fh:
        return yaml.safe_load(fh)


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

    Required:
      - configs_used.yaml
      - bounds_meta.yaml
      - best_model.ckpt (unless checkpoint_name explicitly provided)

    We intentionally load only the bare model weights to avoid restoring Lightning
    training artifacts (class weights, optimizer state) that are irrelevant for inference.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    data_cfg, model_cfg, training_cfg = _load_configs(checkpoint_dir)
    bounds = _load_bounds(checkpoint_dir)

    chromatogram = get_chromatogram(chromatogram_path).filter(
        pl.col("msms_m/z").is_not_null()
    )
    # now, the GNN expect charged formulas (ions).
    print(chromatogram)
    chromatogram = annotate_chromatogram_with_formulas(chromatogram=chromatogram)
    chromatogram = chromatogram.with_row_index(offset=1, name="spectrum_id")
    chromatogram_all = chromatogram.clone()
    print(chromatogram.schema)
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

    # this is the heuristic route - yes it needs the cleaning.
    heuristic_results = fragments_like_amphetamine(chromatogram)
    # this is the AI route
    graphs = get_graphs(chromatogram, data_cfg, inference=True)

    ckpt_path = _find_checkpoint_file(checkpoint_dir, checkpoint_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    max_formula_vec = torch.tensor(bounds["max_formula"], dtype=torch.float32)
    max_dbe_val = bounds.get("max_dbe", None)

    model = SimpleGNNClassifier(
        model_cfg,
        norm_vec_formula_elements=max_formula_vec,
        max_dbe_val=max_dbe_val,
    )
    # Load only model.* weights
    model_state = _load_model_state_from_checkpoint(ckpt_path)
    missing, unexpected = model.load_state_dict(model_state, strict=True)
    if missing or unexpected:
        # strict=True should already raise, but guard to be explicit if API changes.
        raise RuntimeError(
            f"State dict mismatch. Missing: {missing}, Unexpected: {unexpected}"
        )
    model.to(device)
    model.eval()

    if not graphs:
        raise RuntimeError("Graph construction returned zero graphs.")

    loader = PyGDataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)

    spectrum_ids = []
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            spectrum_ids.extend(batch.spectrum_id.cpu().numpy())
            all_probs.append(probs)

    probs_np = np.concatenate(all_probs, axis=0)
    results = pl.DataFrame(
        {
            "spectrum_id": spectrum_ids,
            "score_amphetamine": probs_np[:, 0],
            "score_other": probs_np[:, 1],
        }
    )

    results = results.join(other=chromatogram, on="spectrum_id", how="left")
    return results, heuristic_results, chromatogram_all, chromatogram_filtered


def _parse_args():
    p = argparse.ArgumentParser(
        description="Run GNN inference for amphetamine scoring."
    )
    p.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Directory containing best_model.ckpt and configs_used.yaml",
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
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    results, heuristic_results, chromatogram_all, chromatogram_filtered = run_inference(
        chromatogram_path=args.input,
        checkpoint_dir=args.checkpoint_dir,
        batch_size=args.batch_size,
        checkpoint_name=args.checkpoint_name,
    )
    # args.output is without file suffix
    results.write_parquet(args.output + ".parquet")
    results.write_excel(args.output + ".xlsx")
    heuristic_results.write_parquet(args.output + "_heuristic.parquet")
    heuristic_results.write_excel(args.output + "_heuristic.xlsx")

    chromatogram_all.write_parquet(args.output + "_all_peaks.parquet")
    chromatogram_all.write_excel(args.output + "_all_peaks.xlsx")
    chromatogram_filtered.write_parquet(args.output + "_filtered_peaks.parquet")
    chromatogram_filtered.write_excel(args.output + "_filtered_peaks.xlsx")
