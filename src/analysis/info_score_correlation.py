"""Information-score versus cached predicted-embedding cosine analysis."""
from __future__ import annotations

import argparse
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
from hrms_utils import hrms_core  # noqa: F401 - registers spectral_info expressions
from scipy.stats import pearsonr, spearmanr

from src.analysis.predicted_embedding_cosine import cosine_similarity
from src.analysis.predicted_embedding_data import digest, load_cached_embeddings, read_json, resolve, vector


def _atomic(path: Path, writer: Any, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing analysis artifact {path}; pass --force.")
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent); os.close(fd)
    temp = Path(name)
    try:
        writer(temp); os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _frame(path: Path, frame: pl.DataFrame, force: bool, csv: bool = False) -> None:
    _atomic(path, frame.write_csv if csv else frame.write_parquet, force)


def _json(path: Path, value: Any, force: bool) -> None:
    _atomic(path, lambda p: p.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n"), force)


def _numeric(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite; supplied value={value!r}.")
    return result


def _corr(x: np.ndarray, y: np.ndarray, method: str) -> dict[str, Any]:
    if len(x) < 2:
        return {"coefficient": None, "p_value": None, "status": "insufficient_rows", "n": int(len(x))}
    if np.ptp(x) == 0:
        return {"coefficient": None, "p_value": None, "status": "constant_information", "n": int(len(x))}
    if np.ptp(y) == 0:
        return {"coefficient": None, "p_value": None, "status": "constant_cosine", "n": int(len(x))}
    result = pearsonr(x, y) if method == "pearson" else spearmanr(x, y)
    return {"coefficient": float(result.statistic), "p_value": float(result.pvalue), "status": "ok", "n": int(len(x))}


def _seed_summary(values: list[float]) -> dict[str, Any]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if len(finite) != 3:
        return {"mean": None, "sample_sd": None, "n_seeds": len(finite), "status": "unavailable_requires_exactly_three_seeds"}
    return {"mean": float(np.mean(finite)), "sample_sd": float(np.std(finite, ddof=1)), "n_seeds": 3, "status": "ok"}


def _source_scores(source_path: Path, canonical_path: Path, *, rtol: float, atol: float, formula_width: int, distance_metric: str, ignore_hydrogens: bool) -> tuple[pl.DataFrame, dict[str, Any]]:
    source = pl.read_parquet(source_path)
    required = {"precursor_formula_array", "cleaned_fragment_formulas", "base_inchikey", "precursor_mz"}
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"Source library {source_path} missing columns={missing!r}; columns={source.columns!r}.")
    if "spectrum_id" not in source.columns:
        source = source.with_row_index("spectrum_id")
    if source["spectrum_id"].null_count() or source["spectrum_id"].n_unique() != source.height:
        raise ValueError(f"Source library {source_path} has non-unique/null spectrum_id after original-row assignment; rows={source.height}.")
    for sid, precursor, fragments in zip(source["spectrum_id"], source["precursor_formula_array"], source["cleaned_fragment_formulas"]):
        p = np.asarray(precursor).reshape(-1)
        fs = [np.asarray(v).reshape(-1) for v in fragments]
        if p.size != formula_width or any(v.size != formula_width for v in fs):
            raise ValueError(f"Source formula width mismatch at spectrum_id={sid}: precursor_width={p.size}, fragment_widths={[v.size for v in fs]!r}, expected={formula_width}.")
    canonical = pl.read_parquet(canonical_path, columns=["spectrum_id", "base_inchikey", "precursor_mz"])
    if canonical["spectrum_id"].null_count() or canonical["spectrum_id"].n_unique() != canonical.height:
        raise ValueError(f"Canonical base {canonical_path} has null/duplicate spectrum IDs; rows={canonical.height}.")
    joined = canonical.join(source.select(["spectrum_id", "base_inchikey", "precursor_mz"]), on="spectrum_id", how="left", suffix="_source")
    if joined.height != canonical.height or joined["base_inchikey_source"].null_count():
        raise ValueError(f"Source/canonical identity mismatch: source={source_path}, canonical={canonical_path}, canonical_rows={canonical.height}, source_rows={source.height}.")
    bad_key = joined.filter(pl.col("base_inchikey") != pl.col("base_inchikey_source"))
    bad_mz = joined.filter(~np.isclose(joined["precursor_mz"].to_numpy(), joined["precursor_mz_source"].to_numpy(), rtol=rtol, atol=atol))
    if not bad_key.is_empty() or not bad_mz.is_empty():
        raise ValueError(f"Source/canonical identity mismatch: key_mismatches={bad_key.head(5).to_dicts()!r}, precursor_mz_mismatches={bad_mz.head(5).to_dicts()!r}, rtol={rtol}, atol={atol}.")
    scored = source.select(["spectrum_id", "base_inchikey", "precursor_mz", "precursor_formula_array", "cleaned_fragment_formulas", pl.struct([pl.col("precursor_formula_array").alias("precursor_formula"), pl.col("cleaned_fragment_formulas").alias("fragment_formulas")]).spectral_info.spectral_info_score(distance_metric=distance_metric, ignore_hydrogens=ignore_hydrogens).alias("information_score")])
    if scored["information_score"].null_count() or not np.isfinite(scored["information_score"].to_numpy()).all():
        raise ValueError(f"Information score computation produced null/non-finite values for source={source_path}.")
    return scored.select(["spectrum_id", "base_inchikey", "precursor_mz", "information_score"]), {"source_path": str(source_path), "source_sha256": digest(source_path), "canonical_base_path": str(canonical_path), "canonical_base_sha256": digest(canonical_path), "source_rows": source.height, "formula_width": formula_width, "information_score_distance_metric": distance_metric, "information_score_ignore_hydrogens": ignore_hydrogens}


def _plot(frame: pl.DataFrame, x: str, y: str, path: Path, title: str, force: bool) -> None:
    fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(frame[x].to_numpy(), frame[y].to_numpy(), s=4, alpha=.25)
    ax.set(xlabel=x, ylabel=y, title=title); fig.tight_layout(); _atomic(path, lambda p: fig.savefig(p, format="png", dpi=150), force); plt.close(fig)


def _plot_molecule_distributions(frame: pl.DataFrame, scope: str, output: Path, force: bool, seed: int) -> None:
    valid = frame.filter((pl.col("seed") == seed) & (pl.col("scope") == scope) & (pl.col("status") == "ok"))
    if valid.is_empty():
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(valid["pearson_r"].to_list(), bins=30, alpha=.55, label="Pearson r")
    ax.hist(valid["pearson_r_squared"].to_list(), bins=30, alpha=.55, label="Pearson R²")
    ax.set(xlabel="Per-molecule value", ylabel="Molecules", title=f"{scope}: per-molecule correlation/R² distributions"); ax.legend(); fig.tight_layout()
    _atomic(output / f"per_molecule_correlation_r2_{scope}_seed_{seed}.png", lambda p: fig.savefig(p, format="png", dpi=150), force); plt.close(fig)


def _plot_selection_and_average(frame: pl.DataFrame, scope: str, output: Path, force: bool, seed: int) -> None:
    valid = frame.filter((pl.col("seed") == seed) & (pl.col("scope") == scope) & pl.col("informative_selection_success").is_not_null())
    if valid.is_empty():
        return
    fig, ax = plt.subplots(figsize=(7, 5)); ax.bar(["informative", "random"], [valid["informative_selection_success"].mean(), valid["random_selection_baseline"].mean()]); ax.set_ylim(0, 1); ax.set_ylabel("Fraction"); ax.set_title(f"{scope}: informative versus random selection"); fig.tight_layout()
    _atomic(output / f"informative_vs_random_{scope}_seed_{seed}.png", lambda p: fig.savefig(p, format="png", dpi=150), force); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5)); values = [valid["averaged_embedding_wins"].mean(), valid["averaged_embedding_ties"].mean(), valid["averaged_embedding_losses"].mean()]; ax.bar(["wins", "ties", "losses"], values); ax.set_ylim(0, 1); ax.set_ylabel("Fraction of informative maxima"); ax.set_title(f"{scope}, seed {seed}: informative versus averaged embedding (fractions)"); fig.tight_layout()
    _atomic(output / f"averaged_embedding_wtl_{scope}_seed_{seed}.png", lambda p: fig.savefig(p, format="png", dpi=150), force); plt.close(fig)


def _scope_rows(frame: pl.DataFrame, scope: str) -> pl.DataFrame:
    return frame if scope != "all_configured_splits" else frame


def run(config_path: str | Path, *, force: bool = False) -> Path:
    config_file = Path(config_path).resolve(); config = yaml.safe_load(config_file.read_text())
    if not isinstance(config, Mapping): raise ValueError(f"Analysis config must be a mapping, got {config!r}.")
    required = ["normal_root", "pretraining_phase", "pretraining_version", "seeds", "splits", "model", "embedding_source", "embedding_column", "target_annotation", "target_embedding_column", "embedding_dimension", "source_formula_width", "information_score_distance_metric", "information_score_ignore_hydrogens", "minimum_spectra_for_molecule_correlation", "tie_tolerance", "precursor_mz_rtol", "precursor_mz_atol", "output"]
    missing = [key for key in required if key not in config]
    if missing: raise ValueError(f"Configuration missing required keys={missing!r}; expected={required!r}.")
    seeds = config["seeds"]
    if seeds != [0, 1, 2]: raise ValueError(f"seeds must contain exactly [0, 1, 2] for the three-seed report; supplied={seeds!r}.")
    splits = config["splits"]
    if set(splits) != {"validation", "test"}: raise ValueError(f"splits must contain validation and test; supplied={splits!r}.")
    if config["embedding_source"] != "head" or config["embedding_column"] != "head_output": raise ValueError("Only embedding_source='head' and embedding_column='head_output' are supported.")
    distance_metric = config["information_score_distance_metric"]
    if distance_metric not in {"l1", "l2"}: raise ValueError(f"information_score_distance_metric must be one of ['l1', 'l2']; supplied value={distance_metric!r}.")
    ignore_hydrogens = config["information_score_ignore_hydrogens"]
    if not isinstance(ignore_hydrogens, bool): raise ValueError(f"information_score_ignore_hydrogens must be boolean; supplied value={ignore_hydrogens!r}.")
    output = resolve(config["output"], Path.cwd()); force = force or bool(config.get("force", False))
    expected = ["per_spectrum.parquet", "per_spectrum.csv", "per_molecule.parquet", "per_molecule.csv", "summaries.parquet", "summaries.csv", "per_seed_statistics.json", "metadata.json", "report.md"]
    if any((output / name).exists() for name in expected) and not force: raise FileExistsError(f"Refusing to overwrite existing analysis artifacts under {output}; pass --force.")
    cached, cache_meta = load_cached_embeddings(config, config_file)
    score_cache: dict[tuple[str, str], tuple[pl.DataFrame, dict[str, Any]]] = {}
    spectrum_frames: list[pl.DataFrame] = []; provenance = []
    for item in cached:
        used = item["configs_used"]; source_path = resolve(used["data_config"]["spectral_library_path"], Path.cwd()); canonical = item["split_dir"].parent / "base_dataset.parquet"; key = (str(source_path), digest(source_path))
        if key not in score_cache: score_cache[key] = _source_scores(source_path, canonical, rtol=float(config["precursor_mz_rtol"]), atol=float(config["precursor_mz_atol"]), formula_width=int(config["source_formula_width"]), distance_metric=distance_metric, ignore_hydrogens=ignore_hydrogens)
        scores, source_meta = score_cache[key]; frame = item["frame"].join(scores, on=["spectrum_id", "base_inchikey"], how="inner", validate="1:1")
        if frame.height != item["frame"].height: raise ValueError(f"Selected cache IDs lost information-score rows for seed={item['seed']}, split={item['split']}; selected={item['frame'].height}, joined={frame.height}.")
        target_col = config["target_embedding_column"]
        cosines = [cosine_similarity(p, t, identifier=f"{item['seed']}/{item['split']}/{sid}") for sid, p, t in zip(frame["spectrum_id"], frame[config["embedding_column"]], frame[target_col])]
        frame = frame.with_columns(pl.Series("cosine_accuracy", cosines), pl.lit(item["seed"]).alias("seed"), pl.lit(item["split"]).alias("split"))
        frame = frame.with_columns(pl.col("cosine_accuracy").mean().over("base_inchikey").alias("avg_cosine_per_mol")).with_columns((pl.col("cosine_accuracy") - pl.col("avg_cosine_per_mol")).alias("centered_cosine"))
        spectrum_frames.append(frame.select(["seed", "split", "spectrum_id", "base_inchikey", "information_score", "cosine_accuracy", "avg_cosine_per_mol", "centered_cosine", config["embedding_column"], target_col]))
        provenance.append({"seed": item["seed"], "split": item["split"], **source_meta})
    spectrum = pl.concat(spectrum_frames).sort(["seed", "split", "base_inchikey", "spectrum_id"])
    scope_names = ["validation", "test", "all_configured_splits"]
    seed_stats: dict[str, Any] = {}; summary_rows: list[dict[str, Any]] = []; molecule_rows: list[dict[str, Any]] = []
    min_n = int(config["minimum_spectra_for_molecule_correlation"]); tie = float(config["tie_tolerance"])
    for seed in seeds:
        seed_stats[str(seed)] = {}
        for scope in scope_names:
            sf = spectrum.filter(pl.col("seed") == seed) if scope == "all_configured_splits" else spectrum.filter((pl.col("seed") == seed) & (pl.col("split") == scope))
            stats: dict[str, Any] = {"seed": seed, "scope": scope, "rows": sf.height}
            for y, label in [("cosine_accuracy", "info_vs_cosine"), ("centered_cosine", "info_vs_centered_cosine")]:
                x = sf["information_score"].to_numpy(); yy = sf[y].to_numpy()
                for method in ("pearson", "spearman"):
                    result = _corr(x, yy, method); stats[f"{label}_{method}"] = result; summary_rows.append({"seed": seed, "scope": scope, "metric": f"{label}_{method}", "value": result["coefficient"], "status": result["status"], "n": result["n"]})
            groups = []
            for molecule, group in sf.group_by("base_inchikey", maintain_order=True):
                molecule = molecule[0]; n = group.height; x = group["information_score"].to_numpy(); y = group["cosine_accuracy"].to_numpy(); status = "ok" if n >= min_n and np.ptp(x) > 0 and np.ptp(y) > 0 else ("too_small" if n < min_n else ("constant_information" if np.ptp(x) == 0 else "constant_cosine"))
                row = {"seed": seed, "scope": scope, "base_inchikey": molecule, "spectrum_count": n, "status": status, "informative_selection_success": None, "random_selection_baseline": None, "averaged_embedding_cosine": None, "averaged_embedding_wins": None, "averaged_embedding_ties": None, "averaged_embedding_losses": None, "averaged_embedding_denominator": None}
                if status == "ok":
                    pr = pearsonr(x, y).statistic; sp = spearmanr(x, y).statistic; row.update({"pearson_r": float(pr), "pearson_r_squared": float(pr * pr), "spearman_r": float(sp), "spearman_r_squared": float(sp * sp)})
                else: row.update({"pearson_r": None, "pearson_r_squared": None, "spearman_r": None, "spearman_r_squared": None})
                molecule_rows.append(row); groups.append(row)
            valid = [r for r in groups if r["status"] == "ok"]
            stats["molecule_correlations"] = {"total_molecules": len(groups), "eligible_molecules": len(valid), "eligibility_fraction": len(valid) / len(groups) if groups else None, "pearson_r_squared_mean": float(np.mean([r["pearson_r_squared"] for r in valid])) if valid else None, "spearman_r_squared_mean": float(np.mean([r["spearman_r_squared"] for r in valid])) if valid else None}
            # Shared-slope fixed-effect regression, excluding only singleton groups.
            centered_x: list[float] = []; centered_y: list[float] = []
            for _, group in sf.group_by("base_inchikey"):
                if group.height > 1:
                    centered_x.extend((group["information_score"] - group["information_score"].mean()).to_list()); centered_y.extend((group["cosine_accuracy"] - group["cosine_accuracy"].mean()).to_list())
            xx, yy = np.asarray(centered_x), np.asarray(centered_y); sst = float(np.dot(yy, yy)); denom = float(np.dot(xx, xx)); cross = float(np.dot(xx, yy)); beta = cross / denom if denom else None; sse = float(np.dot(yy - beta * xx, yy - beta * xx)) if beta is not None else None
            stats["within_molecule_shared_slope"] = {"beta": beta, "sst": sst, "sse": sse, "within_r_squared": (1 - sse / sst) if sse is not None and sst else None, "status": "ok" if beta is not None and sst > 0 else "undefined_zero_variability", "non_singleton_rows": len(xx)}
            # Selection comparisons are molecule macro averages; singleton groups are counted but excluded.
            selection, random_values, avgcomp = [], [], []
            for molecule, group in sf.group_by("base_inchikey", maintain_order=True):
                molecule = molecule[0]
                n = group.height
                if n == 1:
                    continue
                infos = np.asarray(group["information_score"].to_list()); acc = np.asarray(group["cosine_accuracy"].to_list())
                I = np.flatnonzero(infos >= infos.max() - tie); A = np.flatnonzero(acc >= acc.max() - tie)
                informative_fraction = float(len(set(I) & set(A)) / len(I))
                random_fraction = float(len(A) / n)
                selection.append(informative_fraction)
                random_values.append(random_fraction)
                pred = np.vstack([vector(v, identifier=molecule, field="head_output") for v in group[config["embedding_column"]]])
                target = vector(group[config["target_embedding_column"]][0], identifier=molecule, field="target")
                averaged = cosine_similarity(pred.mean(axis=0), target, identifier=f"{seed}/{scope}/{molecule}")
                comparisons = np.asarray([cosine_similarity(pred[i], target, identifier=molecule) - averaged for i in I])
                wins = int(np.sum(comparisons > tie)); ties = int(np.sum(np.abs(comparisons) <= tie)); losses = int(np.sum(comparisons < -tie))
                avgcomp.append((wins / len(I), ties / len(I), losses / len(I)))
                for row in molecule_rows:
                    if row["seed"] == seed and row["scope"] == scope and row["base_inchikey"] == molecule:
                        row.update({"informative_selection_success": informative_fraction, "random_selection_baseline": random_fraction, "averaged_embedding_cosine": averaged, "averaged_embedding_wins": wins / len(I), "averaged_embedding_ties": ties / len(I), "averaged_embedding_losses": losses / len(I), "averaged_embedding_denominator": len(I), "averaged_embedding_wins_count": wins, "averaged_embedding_ties_count": ties, "averaged_embedding_losses_count": losses})
                        break
            stats["informative_selection"] = {"informative_fraction": float(np.mean(selection)) if selection else None, "random_fraction": float(np.mean(random_values)) if random_values else None, "difference": (float(np.mean(selection)) - float(np.mean(random_values))) if selection else None, "molecules_included": len(selection), "molecules_singleton_excluded": int(sum(1 for _, g in sf.group_by("base_inchikey") if g.height == 1)), "status": "ok" if selection else "undefined"}
            stats["informative_selection"]["ratio"] = stats["informative_selection"]["informative_fraction"] / stats["informative_selection"]["random_fraction"] if random_values and stats["informative_selection"]["random_fraction"] else None
            stats["averaged_embedding_comparison"] = {"wins": float(np.mean([v[0] for v in avgcomp])) if avgcomp else None, "ties": float(np.mean([v[1] for v in avgcomp])) if avgcomp else None, "losses": float(np.mean([v[2] for v in avgcomp])) if avgcomp else None, "molecules_included": len(avgcomp), "status": "ok" if avgcomp else "undefined"}
            for key, value in [("selection_informative_fraction", stats["informative_selection"]["informative_fraction"]), ("selection_random_fraction", stats["informative_selection"]["random_fraction"]), ("averaged_embedding_wins", stats["averaged_embedding_comparison"]["wins"]), ("averaged_embedding_ties", stats["averaged_embedding_comparison"]["ties"]), ("averaged_embedding_losses", stats["averaged_embedding_comparison"]["losses"]), ("within_molecule_r_squared", stats["within_molecule_shared_slope"]["within_r_squared"]), ("molecule_pearson_r_squared_mean", stats["molecule_correlations"]["pearson_r_squared_mean"])]: summary_rows.append({"seed": seed, "scope": scope, "metric": key, "value": value, "status": "ok" if value is not None else "undefined", "n": sf.height})
            seed_stats[str(seed)][scope] = stats
    summary = pl.DataFrame(summary_rows)
    per_molecule = pl.DataFrame(molecule_rows)
    report_lines = ["# Information-score / cosine accuracy analysis", "", f"Independent seeds: `{seeds}`; every report mean ± sample SD uses exactly n_seeds = {len(seeds)} seed-level values. No seed observations are pooled and no bootstrap is used.", "", "## Statistics"]
    for scope in scope_names:
        report_lines += [f"### {scope}", "", "| Metric | Mean ± sample SD | Available seeds |", "|---|---:|---:|"]
        for metric in sorted({r["metric"] for r in summary_rows if r["scope"] == scope}):
            vals = [r["value"] for r in summary_rows if r["scope"] == scope and r["metric"] == metric and r["value"] is not None]; aggregate = _seed_summary(vals); display = "unavailable" if aggregate["mean"] is None else (f"{aggregate['mean']:.6g} ± {aggregate['sample_sd']:.6g}" if aggregate["sample_sd"] is not None else f"{aggregate['mean']:.6g} ± NA"); report_lines.append(f"| {metric} | {display} | {aggregate['n_seeds']}/{len(seeds)} |")
        report_lines.append("")
    report_lines += ["## Definitions", "", "Cosine accuracy is cosine(predicted embedding, target embedding). Centered cosine subtracts the molecule's mean cosine. Molecule Pearson R² is the square of each eligible molecule-specific Pearson correlation; within-molecule R² is a single shared-slope fixed-effect regression after molecule-centering both variables. Informative maxima and accuracy maxima use the configured absolute tie tolerance. Singleton molecules are excluded from selection and averaged-embedding comparisons but counted.", "", "Output files include per-spectrum and per-molecule rows, long-form summaries, per_seed_statistics.json, metadata.json, this report, and generated correlation plots."]
    # Keep both embeddings in the binary per-spectrum artifact; CSV is a portable
    # summary format and must not attempt to serialize vector columns.
    csv_spectrum = spectrum.drop([config["embedding_column"], config["target_embedding_column"]])
    _frame(output / "per_spectrum.parquet", spectrum, force)
    _frame(output / "per_spectrum.csv", csv_spectrum, force, True)
    _frame(output / "per_molecule.parquet", per_molecule, force)
    _frame(output / "per_molecule.csv", per_molecule, force, True)
    _frame(output / "summaries.parquet", summary, force)
    _frame(output / "summaries.csv", summary, force, True)
    # Plot each seed independently; no raw observations from different seeds are pooled.
    for seed in seeds:
        for scope in scope_names:
            sf = spectrum.filter(pl.col("seed") == seed) if scope == "all_configured_splits" else spectrum.filter((pl.col("seed") == seed) & (pl.col("split") == scope))
            for y, name in [("cosine_accuracy", "raw"), ("centered_cosine", "centered")]: _plot(sf, "information_score", y, output / f"correlation_{name}_{scope}_seed_{seed}.png", f"{scope}, seed {seed}: information score vs {name} cosine", force)
            _plot_molecule_distributions(per_molecule, scope, output, force, seed)
            _plot_selection_and_average(per_molecule, scope, output, force, seed)
    _json(output / "per_seed_statistics.json", {"seeds": seed_stats, "seed_values_are_independent": True, "report_aggregation": "mean and sample SD (ddof=1) across exactly seeds [0, 1, 2]"}, force)
    metadata = {"analysis_config": {"path": str(config_file), "sha256": digest(config_file)}, "model": config["model"], "seeds": seeds, "splits": splits, "output": str(output), "cache_provenance": cache_meta, "source_provenance": provenance, "information_score": {"distance_metric": distance_metric, "ignore_hydrogens": ignore_hydrogens}, "definitions": {"accuracy": "cosine(predicted_embedding, target_embedding)", "centered_cosine": "cosine minus per-molecule mean cosine", "within_molecule_r_squared": "fixed-effect shared slope after per-molecule centering", "aggregation": "independent seed-level mean and sample SD"}}
    _json(output / "metadata.json", metadata, force); _atomic(output / "report.md", lambda p: p.write_text("\n".join(report_lines) + "\n"), force)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--config", required=True); parser.add_argument("--force", action="store_true"); args = parser.parse_args(argv); run(args.config, force=args.force); return 0


if __name__ == "__main__": raise SystemExit(main())
