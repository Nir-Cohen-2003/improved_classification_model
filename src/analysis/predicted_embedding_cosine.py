"""Cosine accuracy analysis for explicit multiple-seed pretraining caches."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml

from src.analysis.predicted_embedding_data import digest as _shared_digest


def _vector(value: Any, *, identifier: Any, field: str) -> np.ndarray:
    """Parse a finite, non-empty embedding vector with actionable context."""
    try:
        result = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Embedding field={field!r} for identifier={identifier!r} is not a numeric vector: value={value!r}."
        ) from exc
    if result.size == 0 or not np.isfinite(result).all():
        raise ValueError(
            f"Embedding field={field!r} for identifier={identifier!r} has empty/non-finite values: value={value!r}."
        )
    return result


def cosine_similarity(predicted: Any, true: Any, *, identifier: Any = "<unknown>") -> float:
    """Calculate a strict finite, equal-dimensional, non-zero-norm cosine."""
    left = _vector(predicted, identifier=identifier, field="predicted")
    right = _vector(true, identifier=identifier, field="true")
    if left.shape != right.shape:
        raise ValueError(
            f"Cosine dimension mismatch for identifier={identifier!r}: "
            f"predicted_shape={left.shape}, true_shape={right.shape}."
        )
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if not left_norm or not right_norm or not math.isfinite(left_norm) or not math.isfinite(right_norm):
        raise ValueError(
            f"Cosine requires non-zero finite norms for identifier={identifier!r}: "
            f"predicted_norm={left_norm}, true_norm={right_norm}."
        )
    score = float(np.dot(left, right) / (left_norm * right_norm))
    if not math.isfinite(score):
        raise ValueError(
            f"Cosine produced a non-finite score for identifier={identifier!r}: "
            f"predicted={left.tolist()}, true={right.tolist()}."
        )
    return score


def _digest(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Cannot fingerprint missing artifact {path}.")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON at {path}: {exc}.") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected JSON mapping at {path}, got {value!r}.")
    return value


def _resolve(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


# Keep provenance hashing identical across cached-embedding analyses.
_digest = _shared_digest


def _atomic(path: Path, writer: Any, *, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing analysis artifact {path}; pass --force.")
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_frame(path: Path, frame: pl.DataFrame, *, force: bool, csv: bool = False) -> None:
    _atomic(path, frame.write_csv if csv else frame.write_parquet, force=force)


def _atomic_json(path: Path, value: Any, *, force: bool) -> None:
    _atomic(path, lambda p: p.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n"), force=force)


def _atomic_plot(path: Path, figure: Any, *, force: bool) -> None:
    _atomic(path, lambda p: figure.savefig(p, format="png", dpi=150, bbox_inches="tight"), force=force)


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} bins must be a positive integer; supplied value={value!r}.")
    return value


def _cli_positive_integer(raw: str) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"bins must be a positive integer; supplied value={raw!r}.") from exc
    if str(value) != raw.strip() or value < 1:
        raise argparse.ArgumentTypeError(f"bins must be a positive integer; supplied value={raw!r}.")
    return value


def _check_bounds(lower: float, upper: float, bins: int, name: str) -> None:
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError(f"{name} bounds must be finite with lower < upper; got lower={lower}, upper={upper}.")
    _positive_integer(bins, name)


def _range_counts(values: list[float], lower: float, upper: float) -> dict[str, int]:
    array = np.asarray(values, dtype=float)
    return {"below_range": int((array < lower).sum()), "in_range": int(((array >= lower) & (array <= upper)).sum()), "above_range": int((array > upper).sum())}


def _summary(frame: pl.DataFrame, column: str, *, model: str, split: str, distribution: str, lower: float, upper: float) -> dict[str, Any]:
    values = [float(v) for v in frame[column].to_list()]
    if not values:
        raise ValueError(f"Cannot summarize empty {distribution} for model={model!r}, split={split!r}.")
    return {"model": model, "split": split, "distribution": distribution, "n": len(values), "mean": float(np.mean(values)),
            "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else None, "min": float(np.min(values)), "max": float(np.max(values)),
            **_range_counts(values, lower, upper)}


def _mapping(path: Path) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    required = {"spectrum_id", "base_inchikey"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Split mapping {path} missing columns={missing!r}; columns={frame.columns!r}.")
    if tuple(frame.select(["spectrum_id", "base_inchikey"]).null_count().row(0)) != (0, 0):
        raise ValueError(f"Split mapping {path} has null spectrum_id/base_inchikey values.")
    duplicate = frame.group_by("spectrum_id").len().filter(pl.col("len") != 1)
    if not duplicate.is_empty():
        raise ValueError(f"Split mapping {path} has duplicate spectrum IDs: {duplicate.head(5).to_dicts()!r}.")
    return frame.select(["spectrum_id", "base_inchikey"])


def _load_vector_frame(path: Path, id_column: str, vector_column: str, *, label: str, expected_dimension: int | None = None) -> pl.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} parquet {path}.")
    frame = pl.read_parquet(path)
    missing = sorted({id_column, vector_column} - set(frame.columns))
    if missing:
        raise ValueError(f"{label} {path} missing columns={missing!r}; columns={frame.columns!r}.")
    if frame[id_column].null_count() or frame[id_column].n_unique() != frame.height:
        raise ValueError(f"{label} {path} has null or duplicate {id_column}; rows={frame.height}, unique={frame[id_column].n_unique()}.")
    dimensions: set[int] = set()
    for identifier, value in zip(frame[id_column].to_list(), frame[vector_column].to_list()):
        dimensions.add(_vector(value, identifier=identifier, field=vector_column).size)
    if len(dimensions) != 1:
        raise ValueError(f"{label} {path} has inconsistent vector dimensions={sorted(dimensions)!r}.")
    if expected_dimension is not None and dimensions != {expected_dimension}:
        raise ValueError(
            f"{label} {path} vector dimension mismatch: expected {expected_dimension}, got {sorted(dimensions)!r}."
        )
    return frame


def _plot_hist(values: dict[str, list[float]], path: Path, *, lower: float, upper: float, bins: int, title: str, force: bool) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    edges = np.linspace(lower, upper, bins + 1)
    for label, data in values.items():
        ax.hist(data, bins=edges, alpha=0.42, label=label)
    ax.set(xlim=(lower, upper), xlabel="Cosine similarity", ylabel="Count", title=title)
    ax.legend(); fig.tight_layout(); _atomic_plot(path, fig, force=force); plt.close(fig)


def _plot_ecdf(values: list[float], path: Path, *, lower: float, upper: float, title: str, force: bool) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = np.sort(np.asarray(values, dtype=float))
    ax.plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered))
    ax.set(xlim=(lower, upper), ylim=(0, 1), xlabel="Cosine similarity", ylabel="ECDF", title=title)
    fig.tight_layout(); _atomic_plot(path, fig, force=force); plt.close(fig)


def _report_text(*, summary: pl.DataFrame, model: str, phase: str, version: str,
                 source: str, column: str, target_annotation: str, target_column: str,
                 seeds: list[int], splits: list[str], accuracy_lower: float,
                 accuracy_upper: float, accuracy_bins: int, difference_lower: float,
                 difference_upper: float, difference_bins: int, inputs: list[dict[str, Any]]) -> str:
    """Render the persisted summary rows without changing their statistical semantics."""
    lines = [
        "# Predicted embedding cosine analysis",
        "",
        f"- **Model:** `{model}`",
        f"- **Pretraining phase/version:** `{phase}` / `{version}`",
        f"- **Seeds:** {', '.join(str(seed) for seed in seeds)}",
        f"- **Predicted embedding:** `{source}` / `{column}` (fixed pretraining head output, 384 dimensions)",
        "- **Cache manifests:** the manifest primary representation is retained as provenance; when it differs, this analysis uses the persisted `head_output` auxiliary column.",
        f"- **Target embedding:** `{target_annotation}` / `{target_column}`",
        "",
        "### Cache representation provenance",
        "",
        "| Seed | Manifest primary source | Manifest primary dimension | Analysis source/column |",
        "|---:|---|---:|---|",
    ]
    for item in inputs:
        primary = item["cache_manifest_primary"]
        analysis = item["analysis_representation"]
        lines.append(
            f"| {item['seed']} | `{primary['embedding_source']}` | {primary['output_dim']} | "
            f"`{analysis['embedding_source']}` / `{analysis['embedding_column']}` ({analysis['dimension']} dimensions) |"
        )
    lines.extend([
        "",
        f"- If the manifest primary representation differs from `{source}` / `{column}`, the persisted auxiliary `{column}` column is used for this report.",
        "- **Accuracy:** cosine similarity between each predicted embedding and its target embedding (embedding-only; no classifier, reverse-ablation, or fidelity input).",
        "- **Seed pooling:** rows from all configured seeds are pooled within each split for the reported statistics and plots; seed-level observations remain available in the detailed parquet/CSV files.",
        "",
        "## Display ranges",
        "",
        f"- Cosine accuracy: `{accuracy_lower:g}` to `{accuracy_upper:g}`, {accuracy_bins} bins.",
        f"- Cosine differences: `{difference_lower:g}` to `{difference_upper:g}`, {difference_bins} bins.",
        "- Range bounds affect display only; persisted rows and statistics include all values.",
        "",
    ])
    names = {
        "per_spectrum_cosine": "Per-spectrum cosine",
        "per_molecule_mean_cosine": "Mean individual-spectrum cosine",
        "per_molecule_best_cosine": "Best-spectrum cosine",
        "per_molecule_averaged_embedding_cosine": "Cosine of averaged predicted embedding",
        "difference_mean_minus_best": "Mean individual-spectrum minus best-spectrum",
        "difference_mean_minus_averaged": "Mean individual-spectrum minus averaged embedding",
        "difference_averaged_minus_best": "Averaged embedding minus best-spectrum",
    }
    for split in splits:
        lines.extend([f"## {split.title()}", ""])
        rows = {row["distribution"]: row for row in summary.filter(pl.col("split") == split).to_dicts()}
        lines.extend([
            "| Measure | n | Mean | Sample SD | Min | Max | Below | In range | Above |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for distribution, label in names.items():
            row = rows[distribution]
            sd = "NA" if row["sample_std"] is None else f"{row['sample_std']:.6g}"
            lines.append(
                f"| {label} | {row['n']} | {row['mean']:.6g} | {sd} | {row['min']:.6g} | {row['max']:.6g} | "
                f"{row['below_range']} | {row['in_range']} | {row['above_range']} |"
            )
        lines.extend([
            "",
            "Range-count columns use the applicable display range above (accuracy range for cosine measures, difference range for differences).",
            "",
        ])
    lines.extend([
        "## Output files",
        "",
        "- Detailed observations: `per_spectrum.parquet`, `per_spectrum.csv`, `per_molecule.parquet`, and `per_molecule.csv`.",
        "- Statistics: `summaries.parquet` and `summaries.csv`.",
        "- Plots per split: `spectrum_hist_*`, `spectrum_ecdf_*`, `measure_hist_*`, and `difference_hist_*` PNG files.",
        "- Provenance and configuration: `metadata.json`.",
        "",
    ])
    return "\n".join(lines)


def run(config_path: str | Path, *, accuracy_lower: float | None = None, accuracy_upper: float | None = None,
        accuracy_bins: int | None = None, difference_lower: float | None = None, difference_upper: float | None = None,
        difference_bins: int | None = None, force: bool = False) -> Path:
    config_file = Path(config_path).resolve()
    config = yaml.safe_load(config_file.read_text())
    if not isinstance(config, Mapping):
        raise ValueError(f"Analysis config must be a mapping, got {config!r}.")
    root = _resolve(config["normal_root"], Path.cwd())
    phase = config["pretraining_phase"]
    version = config["pretraining_version"]
    seeds = config["seeds"]
    model = config["model"]
    source = config["embedding_source"]
    column = config["embedding_column"]
    target_annotation = config["target_annotation"]
    target_column = config["target_embedding_column"]
    for name, value in (("pretraining_phase", phase), ("pretraining_version", version), ("model", model), ("embedding_source", source), ("embedding_column", column), ("target_annotation", target_annotation), ("target_embedding_column", target_column)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string; supplied value={value!r}.")
    if source != "head" or column != "head_output":
        raise ValueError(
            "This analysis only supports the pretraining head output: "
            f"expected embedding_source='head' and embedding_column='head_output', got source={source!r}, column={column!r}."
        )
    analysis_dimension = 384
    if not isinstance(seeds, list) or not seeds or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be unique non-negative integers; supplied value={seeds!r}.")
    splits = config["splits"]
    if not isinstance(splits, list) or set(splits) != {"validation", "test"}:
        raise ValueError(f"splits must contain exactly validation and test; supplied value={splits!r}.")
    accuracy_lower = float(config.get("accuracy_lower", 0.9) if accuracy_lower is None else accuracy_lower)
    accuracy_upper = float(config.get("accuracy_upper", 1.0) if accuracy_upper is None else accuracy_upper)
    accuracy_bins = _positive_integer(config.get("accuracy_bins", 50) if accuracy_bins is None else accuracy_bins, "accuracy")
    difference_lower = float(config.get("difference_lower", -0.1) if difference_lower is None else difference_lower)
    difference_upper = float(config.get("difference_upper", 0.1) if difference_upper is None else difference_upper)
    difference_bins = _positive_integer(config.get("difference_bins", 50) if difference_bins is None else difference_bins, "difference")
    _check_bounds(accuracy_lower, accuracy_upper, accuracy_bins, "accuracy"); _check_bounds(difference_lower, difference_upper, difference_bins, "difference")
    output = _resolve(config.get("output", "analysis/predicted_embedding_cosine"), Path.cwd())
    force = force or bool(config.get("force", False))
    names = ["per_spectrum.parquet", "per_spectrum.csv", "per_molecule.parquet", "per_molecule.csv", "summaries.parquet", "summaries.csv", "metadata.json", "report.md"]
    names += [f"{kind}_{model}_{split}.png" for split in splits for kind in ("spectrum_hist", "spectrum_ecdf", "measure_hist", "difference_hist")]
    existing = [str(output / name) for name in names if (output / name).exists()]
    if existing and not force:
        raise FileExistsError(f"Refusing to overwrite existing analysis artifacts={existing!r}; pass --force.")

    spectrum_frames: list[pl.DataFrame] = []; molecule_frames: list[pl.DataFrame] = []; inputs: list[dict[str, Any]] = []
    for seed in seeds:
        run_dir = root / f"seed_{seed}_{phase}" / version
        config_used_path = run_dir / "configs_used.json"
        config_used = _json(config_used_path)
        resolved_split = config_used.get("resolved_split_dir")
        if not isinstance(resolved_split, str) or not resolved_split:
            raise ValueError(f"{config_used_path} lacks non-empty resolved_split_dir.")
        split_dir = _resolve(resolved_split, Path.cwd())
        cache_manifest_path = run_dir / "precomputed_embeddings" / "manifest.json"
        cache_manifest = _json(cache_manifest_path)
        if not isinstance(cache_manifest.get("output_dim"), int) or cache_manifest["output_dim"] < 1:
            raise ValueError(f"Cache manifest {cache_manifest_path} has invalid output_dim={cache_manifest.get('output_dim')!r}.")
        if cache_manifest.get("split_dir") != str(split_dir):
            raise ValueError(f"Cache manifest {cache_manifest_path} split_dir={cache_manifest.get('split_dir')!r} disagrees with configs_used resolved_split_dir={str(split_dir)!r}.")
        manifest_source = cache_manifest["embedding_source"]
        manifest_dimension = cache_manifest["output_dim"]
        seed_input: dict[str, Any] = {"seed": seed, "version_path": str(run_dir), "config_path": str(config_used_path), "config_sha256": _digest(config_used_path), "cache_manifest_path": str(cache_manifest_path), "cache_manifest_sha256": _digest(cache_manifest_path), "cache_manifest_primary": {"embedding_source": manifest_source, "output_dim": manifest_dimension}, "analysis_representation": {"embedding_source": source, "embedding_column": column, "dimension": analysis_dimension}, "representation_note": ("Uses persisted head_output auxiliary column because cache manifest primary representation differs." if (manifest_source, manifest_dimension) != (source, analysis_dimension) else "Uses cache representation matching the requested head output."), "splits": {}}
        for requested_split in splits:
            split_name = "val" if requested_split == "validation" else requested_split
            mapping_path = split_dir / f"{split_name}_base.parquet"
            target_path = split_dir / target_annotation / f"{split_name}.parquet"
            cache_path = run_dir / "precomputed_embeddings" / f"{split_name}_embeddings.parquet"
            mapping = _mapping(mapping_path)
            predicted = _load_vector_frame(cache_path, "spectrum_id", column, label="Predicted embedding cache", expected_dimension=analysis_dimension)
            target = _load_vector_frame(target_path, "spectrum_id", target_column, label="Target embedding annotation", expected_dimension=analysis_dimension)
            predicted_ids = set(predicted["spectrum_id"].to_list()); target_ids = set(target["spectrum_id"].to_list()); mapping_ids = set(mapping["spectrum_id"].to_list())
            if predicted_ids != target_ids or predicted_ids != mapping_ids:
                raise ValueError(f"Input spectrum IDs differ for seed={seed}, split={requested_split}: predicted_only={sorted(predicted_ids-target_ids)[:5]!r}, target_only={sorted(target_ids-predicted_ids)[:5]!r}, mapping_only={sorted(mapping_ids-predicted_ids)[:5]!r}.")
            mapped = predicted.join(mapping, on="spectrum_id", how="inner", validate="1:1")
            targets = target.join(mapping, on="spectrum_id", how="inner", validate="1:1")
            target_by_id = {r["spectrum_id"]: r[target_column] for r in targets.to_dicts()}
            target_by_molecule: dict[Any, np.ndarray] = {}
            for row in targets.to_dicts():
                molecule = row["base_inchikey"]; vector = _vector(row[target_column], identifier=molecule, field=target_column)
                if molecule in target_by_molecule and not np.array_equal(target_by_molecule[molecule], vector):
                    raise ValueError(f"Target vectors disagree within molecule={molecule!r}, seed={seed}, split={requested_split}.")
                target_by_molecule[molecule] = vector
            scores = [cosine_similarity(value, target_by_id[sid], identifier=f"{seed}/{requested_split}/{sid}") for sid, value in zip(mapped["spectrum_id"].to_list(), mapped[column].to_list())]
            spectrum_out = mapped.select(["spectrum_id", "base_inchikey"]).with_columns([pl.Series("cosine_similarity", scores), pl.lit(model).alias("model"), pl.lit(seed).alias("seed"), pl.lit(requested_split).alias("split")]).select(["model", "seed", "split", "spectrum_id", "base_inchikey", "cosine_similarity"])
            spectrum_frames.append(spectrum_out)
            mol_rows: list[dict[str, Any]] = []
            for molecule, group in spectrum_out.group_by("base_inchikey", maintain_order=True):
                molecule = molecule[0]; values = [float(v) for v in group["cosine_similarity"].to_list()]
                vectors = [_vector(v, identifier=molecule, field=column) for v in mapped.filter(pl.col("base_inchikey") == molecule)[column].to_list()]
                mean_score = float(np.mean(values)); best_score = float(np.max(values)); average_score = cosine_similarity(np.mean(np.vstack(vectors), axis=0), target_by_molecule[molecule], identifier=f"{seed}/{requested_split}/{molecule}")
                mol_rows.append({"model": model, "seed": seed, "split": requested_split, "base_inchikey": molecule, "spectrum_count": len(values), "target_count": 1, "mean_spectrum_cosine": mean_score, "best_spectrum_cosine": best_score, "averaged_embedding_cosine": average_score, "mean_minus_best": mean_score-best_score, "mean_minus_averaged": mean_score-average_score, "averaged_minus_best": average_score-best_score})
            molecule_frames.append(pl.DataFrame(mol_rows))
            seed_input["splits"][requested_split] = {"cache_path": str(cache_path), "cache_sha256": _digest(cache_path), "target_path": str(target_path), "target_sha256": _digest(target_path), "mapping_path": str(mapping_path), "mapping_sha256": _digest(mapping_path), "predicted_rows": predicted.height, "target_rows": target.height, "molecules": len(target_by_molecule)}
        inputs.append(seed_input)
    spectrum = pl.concat(spectrum_frames).sort(["model", "seed", "split", "base_inchikey", "spectrum_id"]); molecule = pl.concat(molecule_frames).sort(["model", "seed", "split", "base_inchikey"])
    distributions = {"per_spectrum_cosine": (spectrum, "cosine_similarity", accuracy_lower, accuracy_upper), "per_molecule_mean_cosine": (molecule, "mean_spectrum_cosine", accuracy_lower, accuracy_upper), "per_molecule_best_cosine": (molecule, "best_spectrum_cosine", accuracy_lower, accuracy_upper), "per_molecule_averaged_embedding_cosine": (molecule, "averaged_embedding_cosine", accuracy_lower, accuracy_upper), "difference_mean_minus_best": (molecule, "mean_minus_best", difference_lower, difference_upper), "difference_mean_minus_averaged": (molecule, "mean_minus_averaged", difference_lower, difference_upper), "difference_averaged_minus_best": (molecule, "averaged_minus_best", difference_lower, difference_upper)}
    summaries: list[dict[str, Any]] = []
    for split in splits:
        for distribution, (frame, field, lower, upper) in distributions.items():
            summaries.append(_summary(frame.filter(pl.col("split") == split), field, model=model, split=split, distribution=distribution, lower=lower, upper=upper))
        s = spectrum.filter(pl.col("split") == split); m = molecule.filter(pl.col("split") == split)
        _plot_hist({"all spectra": s["cosine_similarity"].to_list()}, output / f"spectrum_hist_{model}_{split}.png", lower=accuracy_lower, upper=accuracy_upper, bins=accuracy_bins, title=f"{model} {split}: per-spectrum cosine", force=force)
        _plot_ecdf(s["cosine_similarity"].to_list(), output / f"spectrum_ecdf_{model}_{split}.png", lower=accuracy_lower, upper=accuracy_upper, title=f"{model} {split}: per-spectrum cosine ECDF", force=force)
        _plot_hist({"mean spectrum": m["mean_spectrum_cosine"].to_list(), "best spectrum": m["best_spectrum_cosine"].to_list(), "averaged embedding": m["averaged_embedding_cosine"].to_list()}, output / f"measure_hist_{model}_{split}.png", lower=accuracy_lower, upper=accuracy_upper, bins=accuracy_bins, title=f"{model} {split}: molecule cosine measures", force=force)
        _plot_hist({"mean-best": m["mean_minus_best"].to_list(), "mean-averaged": m["mean_minus_averaged"].to_list(), "averaged-best": m["averaged_minus_best"].to_list()}, output / f"difference_hist_{model}_{split}.png", lower=difference_lower, upper=difference_upper, bins=difference_bins, title=f"{model} {split}: cosine differences", force=force)
    summary = pl.DataFrame(summaries).sort(["model", "split", "distribution"])
    _atomic_frame(output / "per_spectrum.parquet", spectrum, force=force); _atomic_frame(output / "per_spectrum.csv", spectrum, force=force, csv=True)
    _atomic_frame(output / "per_molecule.parquet", molecule, force=force); _atomic_frame(output / "per_molecule.csv", molecule, force=force, csv=True)
    _atomic_frame(output / "summaries.parquet", summary, force=force); _atomic_frame(output / "summaries.csv", summary, force=force, csv=True)
    report = _report_text(summary=summary, model=model, phase=phase, version=version, source=source,
                          column=column, target_annotation=target_annotation, target_column=target_column,
                          seeds=seeds, splits=splits, accuracy_lower=accuracy_lower,
                          accuracy_upper=accuracy_upper, accuracy_bins=accuracy_bins,
                          difference_lower=difference_lower, difference_upper=difference_upper,
                          difference_bins=difference_bins, inputs=inputs)
    _atomic(output / "report.md", lambda path: path.write_text(report), force=force)
    _atomic_json(output / "metadata.json", {"analysis_config": {"path": str(config_file), "sha256": _digest(config_file)}, "model": model, "pretraining_phase": phase, "pretraining_version": version, "analysis_representation": {"embedding_source": source, "embedding_column": column, "dimension": analysis_dimension}, "embedding_source": source, "embedding_column": column, "target_annotation": target_annotation, "target_embedding_column": target_column, "definitions": {"cosine_similarity": "dot(raw predicted vector, target vector)/(non-zero L2 norms)", "mean_spectrum_cosine": "mean per-spectrum cosine per molecule", "best_spectrum_cosine": "maximum per-spectrum cosine per molecule", "averaged_embedding_cosine": "cosine(mean predicted vectors per molecule, target vector)"}, "pooling": "All configured seeds are pooled for summaries and plots; seed remains in detailed rows.", "bounds": {"accuracy": {"lower": accuracy_lower, "upper": accuracy_upper, "bins": accuracy_bins}, "difference": {"lower": difference_lower, "upper": difference_upper, "bins": difference_bins}, "values_are_persisted_unfiltered": True}, "report": "report.md", "seeds": seeds, "splits": splits, "inputs": inputs}, force=force)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--accuracy-lower", type=float); parser.add_argument("--accuracy-upper", type=float); parser.add_argument("--accuracy-bins", type=_cli_positive_integer)
    parser.add_argument("--difference-lower", type=float); parser.add_argument("--difference-upper", type=float); parser.add_argument("--difference-bins", type=_cli_positive_integer)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run(args.config, accuracy_lower=args.accuracy_lower, accuracy_upper=args.accuracy_upper, accuracy_bins=args.accuracy_bins, difference_lower=args.difference_lower, difference_upper=args.difference_upper, difference_bins=args.difference_bins, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
