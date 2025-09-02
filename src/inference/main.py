from hrms_utils.formula_annotation import annotate_chromatogram_with_formulas
import polars as pl
import torch
import numpy as np
from torch_geometric.loader import DataLoader as PyGDataLoader
from pathlib import Path
import json
from typing import Optional

from ..training.trainer import GNNLitModule
from ..model.simple_gnn import SimpleGNNClassifier
from ..config import DataConfig, ModelConfig, TrainingConfig
from ..data.data_preprocessing import compute_DBE, prepare_chromatogram, apply_bounds_filter
from ..data.graph_building.graph_builder import get_graphs


def _find_checkpoint_file(ckpt_dir: Path, preferred: Optional[str] = None) -> Path:
    if preferred:
        p = ckpt_dir / preferred
        if not p.exists():
            raise FileNotFoundError(f"Specified checkpoint '{preferred}' not found in {ckpt_dir}")
        return p
    candidates = sorted(ckpt_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No checkpoint files found in {ckpt_dir}")
    return candidates[0]


def _load_configs(ckpt_dir: Path):
    cfg_path = ckpt_dir / "configs_used.json"
    with open(cfg_path, "r") as fh:
        payload = json.load(fh)
    data_cfg = DataConfig(**payload["data_config"])
    model_cfg = ModelConfig(**payload["model_config"])
    training_cfg = TrainingConfig(**payload["training_config"])
    # ensure consistency (training pipeline mutated these)
    model_cfg.formula_length = data_cfg.formula_length
    model_cfg.graph_type = data_cfg.graph_type
    return data_cfg, model_cfg, training_cfg


def _load_bounds(ckpt_dir: Path) -> dict:
    bounds_path = ckpt_dir / "bounds_meta.json"
    with open(bounds_path, "r") as fh:
        return json.load(fh)


def run_inference(
    spectra_df: pl.DataFrame,
    checkpoint_dir: str | Path,
    batch_size: int = 256,
    checkpoint_name: str | None = None,
) -> pl.DataFrame:
    """
    Load model, configs, and bounds from checkpoint_dir and run inference.
    Expects (must exist):
      - configs_used.json
      - bounds_meta.json
      - one or more *.ckpt (or checkpoint_name)
    Always applies bounds; missing files raise.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    data_cfg, model_cfg, training_cfg = _load_configs(checkpoint_dir)
    bounds = _load_bounds(checkpoint_dir)
    ckpt_path = _find_checkpoint_file(checkpoint_dir, checkpoint_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SimpleGNNClassifier(
        model_cfg,
        norm_vec_formula_elements=None,
        max_dbe_val=None,
    )
    lit_module = GNNLitModule(
        model=model,
        training_config=training_cfg,
        class_weight=None,
        batch_size=data_cfg.batch_size,
    )
    state = torch.load(ckpt_path, map_location=device)
    lit_module.load_state_dict(state["state_dict"])
    lit_module.to(device)
    lit_module.eval()

    if "peak_id" not in spectra_df.columns:
        raise ValueError("Input DataFrame must contain 'peak_id' column.")

    df = compute_DBE(spectra_df)
    # mandatory bounds filtering
    df = apply_bounds_filter(df, bounds)
    if df.is_empty():
        raise RuntimeError("All rows were filtered out by bounds; cannot run inference.")

    df = prepare_chromatogram(df)

    graphs = get_graphs(df, data_cfg, inference=True)
    if not graphs:
        raise RuntimeError("Graph construction returned zero graphs.")

    loader = PyGDataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)

    all_peak_ids = []
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = lit_module(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_peak_ids.extend(batch.id.cpu().numpy())
            all_probs.append(probs)

    probs_np = np.concatenate(all_probs, axis=0)
    return pl.DataFrame(
        {
            "peak_id": all_peak_ids,
            "score_amphetamine": probs_np[:, 0],
            "score_other": probs_np[:, 1],
        }
    )


if __name__ == "__main__":
    CHECKPOINT_DIR = "path/to/checkpoint_dir"  # update
    INPUT_PARQUET = "path/to/input_spectra.parquet"  # update
    df_input = pl.read_parquet(INPUT_PARQUET)
    results = run_inference(df_input, CHECKPOINT_DIR, batch_size=256)
    print(results.head())
    results.write_parquet("inference_results.parquet")
    print("Saved predictions to inference_results.parquet")