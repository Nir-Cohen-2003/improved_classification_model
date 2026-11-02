from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import polars as pl
import yaml

from src.analysis.multiple_seeds import (
    _canonical_output_class,
    _ensemble_wide_rows,
    _wide_subset_rows,
)
from src.classification_reporting import report_identity
from src.analysis.classwise_fbeta import BETA_REPORT_FIELDS, FBETA_BETAS, FBETA_POLICY_ID, GLOBAL_METRIC_FIELDS, METRIC_FIELDS, apply_classwise_fbeta, classwise_rates, validate_beta

REPORT_CONFIG_FIELDS = ("root", "output_root", "comparison_methods")
SPLITS = ("validation", "test")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object at {path}, got {type(value).__name__}.")
    return value


def _load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text())
    required = set(REPORT_CONFIG_FIELDS)
    if not isinstance(config, Mapping) or required - set(config):
        keys = sorted(config) if isinstance(config, Mapping) else []
        raise ValueError(f"Report config {path} requires keys {sorted(required)!r}; actual keys={keys!r}.")
    methods = config["comparison_methods"]
    if not isinstance(methods, list) or len(methods) != 2 or len(set(methods)) != 2:
        raise ValueError(f"comparison_methods must be an ordered pair of distinct member IDs, got {methods!r}.")
    normalized = [str(method) for method in methods]
    if any(not item.startswith("./") or "//" in item or "/../" in item for item in normalized):
        raise ValueError(f"comparison_methods must be normalized qualified IDs beginning './', got {methods!r}.")
    return {key: config[key] for key in REPORT_CONFIG_FIELDS}


def _atomic_strict_json(path: Path, payload: Mapping[str, Any], consumed: set[Path]) -> None:
    resolved = path.resolve()
    if resolved in consumed:
        raise ValueError(f"Refusing to overwrite consumed source artifact {resolved}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _summary(rows: list[dict[str, Any]], keys: tuple[str, ...], *, metrics: tuple[str, ...], include_n: bool = False) -> dict[str, Any]:
    result = {key: rows[0][key] for key in keys}
    result["seeds"] = [row["seed"] for row in rows]
    if include_n:
        result["n"] = sum(int(row["n"]) for row in rows)
    for metric in metrics:
        values = [float(row[metric]) for row in rows if row[metric] is not None and math.isfinite(float(row[metric]))]
        result[f"{metric}_mean"] = float(np.mean(values)) if values else None
        result[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        result[f"{metric}_seed_count"] = len(values)
    return result


def _ensemble_comparisons(
    records: list[dict[str, Any]], *, seeds: list[int], member_labels: tuple[str, str],
    metrics: tuple[str, ...], per_class: bool = False,
) -> list[dict[str, Any]]:
    """Summarize ensemble-minus-member differences on matched, defined seeds."""
    index = {
        (row["seed"], row["method"], row["split"], row["class"] if per_class else None): row
        for row in records
    }
    classes = sorted({row["class"] for row in records}) if per_class else [None]
    comparisons = []
    for split in SPLITS:
        for name in classes:
            for member in member_labels:
                for metric in metrics:
                    pairs = []
                    for seed in seeds:
                        performances = []
                        reasons = []
                        for method in ("ensemble", member):
                            row = index.get((seed, method, split, name))
                            value = row[metric] if row is not None else None
                            defined = value is not None and math.isfinite(float(value))
                            performances.append(float(value) if defined else None)
                            if not defined:
                                reasons.append(f"{method}: missing or undefined {metric}")
                        ensemble_perf, member_perf = performances
                        pairs.append({
                            "seed": seed, "ensemble_perf": ensemble_perf, "member_perf": member_perf,
                            "difference": ensemble_perf - member_perf if not reasons else None,
                            "unavailable_reasons": reasons,
                        })
                    eligible = [row for row in pairs if row["difference"] is not None]
                    differences = [row["difference"] for row in eligible]
                    comparison = {
                        "split": split, "member": member, "metric": metric,
                        "paired_seed_count": len(eligible), "paired_seeds": [row["seed"] for row in eligible],
                        "ensemble_mean": float(np.mean([row["ensemble_perf"] for row in eligible])) if eligible else None,
                        "member_mean": float(np.mean([row["member_perf"] for row in eligible])) if eligible else None,
                        "difference_mean": float(np.mean(differences)) if differences else None,
                        "difference_std": float(np.std(differences, ddof=1)) if len(differences) > 1 else None,
                        "per_seed": pairs,
                    }
                    if per_class:
                        comparison["class"] = name
                    comparisons.append(comparison)
    return comparisons


def _beta_token(beta: float) -> str:
    return repr(float(beta)).replace(".", "p").replace("+", "plus").replace("-", "minus")


def _publish(config_path: Path, *, beta: float | None = None) -> tuple[Path, ...]:
    if beta is not None:
        beta = validate_beta(beta)
    config = _load_config(config_path)
    root = Path(config["root"]).expanduser().resolve()
    output_root = Path(config["output_root"]).expanduser().resolve()
    if output_root == root:
        raise ValueError(f"Report output_root must be separate from source root, got {output_root}.")

    paths = {
        name: root / name
        for name in ("ensemble_manifest.json", "experiment_manifest.json", "selection.json", "analysis/normalized/metadata.json")
    }
    source_files = {path.resolve() for path in paths.values()}
    manifests = {name: _read_json(path) for name, path in paths.items()}
    ensemble_manifest = manifests["ensemble_manifest.json"]
    experiment = manifests["experiment_manifest.json"]
    selection = manifests["selection.json"]
    normalized_metadata = manifests["analysis/normalized/metadata.json"]
    seeds = experiment["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"Configured experiment seeds must be a non-empty unique list, got {seeds!r}.")
    methods = tuple(config["comparison_methods"])
    method_labels = (*methods, "ensemble")
    inventory = set(experiment["attempts"])
    missing_inventory = [f"{seed}:{method}" for seed in seeds for method in methods if f"{seed}:{method}" not in inventory]
    if missing_inventory:
        raise ValueError(f"Comparison members absent from experiment member/phase inventory: {missing_inventory!r}.")
    if ensemble_manifest["combination"] != "unweighted_mean":
        raise ValueError(f"Expected unweighted_mean ensemble, got {ensemble_manifest['combination']!r}.")
    subset = selection["selected_subset"]
    if subset != "+".join(methods):
        raise ValueError(f"Saved selected_subset {subset!r} does not match configured ordered pair {methods!r}.")
    if set(normalized_metadata["policies"]) != set(methods):
        raise ValueError(f"Normalized member policies {sorted(normalized_metadata['policies'])!r} do not match {methods!r}.")

    per_seed_global: list[dict[str, Any]] = []
    threshold_records: list[dict[str, Any]] = []
    calibration_sources: list[str] = []
    per_seed_class: list[dict[str, Any]] = []
    raw_names: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    all_classes: set[str] = set()
    required_columns = {"seed", "method", "split", "base_inchikey", "class", "score", "label", "valid", "prediction"}
    for seed in seeds:
        source = root / "analysis" / "normalized" / f"seed_{seed}" / "predictions.parquet"
        if not source.is_file():
            raise ValueError(f"Configured seed {seed} is missing normalized predictions at {source}.")
        source_files.add(source.resolve())
        frame = pl.read_parquet(source)
        missing = sorted(required_columns - set(frame.columns))
        if missing:
            raise ValueError(f"Normalized predictions {source} missing columns {missing!r}; actual={frame.columns!r}.")
        if set(frame.get_column("seed").unique().to_list()) != {seed}:
            raise ValueError(f"Normalized predictions {source} contain unexpected seed values {frame.get_column('seed').unique().to_list()!r}; expected {seed}.")
        frame = frame.filter(pl.col("method").is_in(methods) & pl.col("split").is_in([*SPLITS, "val"]))
        frame = frame.with_columns(pl.when(pl.col("split") == "val").then(pl.lit("validation")).otherwise(pl.col("split")).alias("split"))
        expected = {(method, split) for method in methods for split in SPLITS}
        coverage = {(row["method"], row["split"]) for row in frame.select("method", "split").unique().to_dicts()}
        if coverage != expected:
            raise ValueError(f"Normalized predictions {source} member/split coverage mismatch; missing={sorted(expected-coverage)!r}, unexpected={sorted(coverage-expected)!r}.")
        frame = frame.with_columns(pl.col("class").map_elements(_canonical_output_class, return_dtype=pl.String).alias("_canonical_class"))
        for method in methods:
            member = frame.filter(pl.col("method") == method)
            collisions = member.select("base_inchikey", "split", "_canonical_class").group_by("base_inchikey", "split", "_canonical_class").len().filter(pl.col("len") > 1)
            if not collisions.is_empty():
                raise ValueError(f"Ambiguous duplicate canonical class keys for member={method}, seed={seed}: {collisions.head(3).to_dicts()!r}.")
            for row in member.select("_canonical_class", "class").unique().to_dicts():
                name = row["_canonical_class"]
                raw_names[method][name].add(row["class"])
                all_classes.add(name)
            member = member.with_columns(pl.col("_canonical_class").alias("class")).drop("_canonical_class")
            betas = {"fbeta": beta} if beta is not None else FBETA_BETAS
            evaluated, calibration = apply_classwise_fbeta(member, seed=seed, method=str(method), betas=betas)
            threshold_records.extend(calibration)
            calibration_sources.append(str(source.resolve()))
            for split in SPLITS:
                rows = evaluated.filter(pl.col("split") == split)
                if beta is None:
                    per_seed_global.append({"seed": seed, "method": method, "split": split, **classwise_rates(rows, betas=betas, precision_metric="f1")})
                for class_name in rows.get_column("class").unique().to_list():
                    class_rows = rows.filter(pl.col("class") == class_name)
                    per_seed_class.append({"seed": seed, "method": method, "split": split, "class": class_name, **classwise_rates(class_rows, betas=betas, precision_metric="fbeta" if beta is not None else "f1")})
        ensemble_frame = frame.with_columns(pl.col("_canonical_class").alias("class")).drop("_canonical_class")
        wide = _ensemble_wide_rows(ensemble_frame, methods)
        subset_rows = _wide_subset_rows(wide, methods, methods, seed)
        evaluated_ensemble, calibration = apply_classwise_fbeta(subset_rows, seed=seed, method="ensemble", betas=({"fbeta": beta} if beta is not None else FBETA_BETAS))
        threshold_records.extend(calibration)
        calibration_sources.append(str(source.resolve()))
        for split in SPLITS:
            split_rows = evaluated_ensemble.filter(pl.col("split") == split)
            if beta is None:
                per_seed_global.append({"seed": seed, "method": "ensemble", "split": split, **classwise_rates(split_rows, betas=FBETA_BETAS, precision_metric="f1")})
            for class_name in split_rows.get_column("class").unique().to_list():
                class_rows = split_rows.filter(pl.col("class") == class_name)
                per_seed_class.append({"seed": seed, "method": "ensemble", "split": split, "class": class_name, **classwise_rates(class_rows, betas=({"fbeta": beta} if beta is not None else FBETA_BETAS), precision_metric="fbeta" if beta is not None else "f1")})
                all_classes.add(class_name)

    class_metrics = BETA_REPORT_FIELDS if beta is not None else METRIC_FIELDS
    if beta is None:
        global_rows = [_summary([r for r in per_seed_global if r["method"] == method and r["split"] == split], ("method", "split"), metrics=GLOBAL_METRIC_FIELDS) for method in method_labels for split in SPLITS]
    for method in method_labels:
        for split in SPLITS:
            represented = {r["class"] for r in per_seed_class if r["method"] == method and r["split"] == split}
            for name in sorted(all_classes - represented):
                per_seed_class.extend({"seed": seed, "method": method, "split": split, "class": name, **{metric: None for metric in class_metrics}, "n": 0} for seed in seeds)
    class_rows = [_summary([r for r in per_seed_class if r["method"] == method and r["split"] == split and r["class"] == name], ("method", "split", "class"), metrics=class_metrics, include_n=beta is not None) for method in method_labels for split in SPLITS for name in sorted(all_classes)]
    config_projection = {key: config[key] for key in REPORT_CONFIG_FIELDS}
    if beta is None:
        identity_policy = {**config_projection, "method_labels": list(method_labels), "report_semantics": "seed_class_metrics_v7_shared_macro_thresholds_qualified_method_labels", "schema_version": 7, "fbeta_policy": FBETA_POLICY_ID, "betas": FBETA_BETAS, "global_metrics": list(GLOBAL_METRIC_FIELDS), "per_class_metrics": list(METRIC_FIELDS)}
    else:
        identity_policy = {**config_projection, "method_labels": list(method_labels), "report_semantics": "seed_class_fbeta_metrics_v3_shared_macro_thresholds_qualified_method_labels", "schema_version": 3, "mode": "single_beta_shared_macro", "beta": beta, "betas": {"fbeta": beta}, "precision_recall_metric": "fbeta", "metrics": list(BETA_REPORT_FIELDS), "fbeta_policy": FBETA_POLICY_ID}
    metadata = {
        "source_root": str(root), "source_config": str(config_path.resolve()), "config": config_projection,
        "report_identity": report_identity(identity_policy),
        "method_sources": {methods[0]: methods[0], methods[1]: methods[1], "ensemble": list(methods)},
        "ensemble_members": list(methods), "ensemble_subset": subset, "seeds": seeds, "splits": list(SPLITS),
        "aggregation": "mean and sample SD across defined per-seed values; molecule-level rows are evaluated before seed aggregation",
        "global_aggregation": "pooled valid molecule/class cells within each seed and split",
        "pr_auc": "average precision over continuous scores", "sd_ddof": 1,
        "fbeta_policy": FBETA_POLICY_ID, "betas": (FBETA_BETAS if beta is None else {"fbeta": beta}),
        "metrics": {"global": list(GLOBAL_METRIC_FIELDS), "per_class": list(METRIC_FIELDS)} if beta is None else list(BETA_REPORT_FIELDS),
        "threshold_policy": "one shared threshold per seed/method/beta maximizing unweighted validation macro F-beta; frozen on test",
        "threshold_calibrations": sorted(threshold_records, key=lambda row: (row["seed"], row["method"], row["beta"], row["metric"])),
        "calibration_source_validation_paths": sorted(set(calibration_sources)),
        "canonical_to_source_classes": {method: {name: sorted(names) for name, names in sorted(values.items())} for method, values in raw_names.items()},
    }
    if beta is not None:
        metadata.update({"beta": beta, "threshold_policy": "one shared threshold per seed/method/beta maximizing unweighted validation macro F-beta; frozen on test", "null_rules": {"zero_denominator_precision_or_recall": "null", "zero_denominator_fbeta": "0.0 with valid rows", "no_valid_rows": "null metrics"}})
        beta_rows = [{**{key: row[key] for key in ("seed", "method", "split", "class")}, **{metric: row[metric] for metric in BETA_REPORT_FIELDS}, "n": row["n"]} for row in per_seed_class]
        payload = {"schema_version": 3, "beta": beta, "metadata": metadata, "rows": class_rows, "per_seed_rows": beta_rows}
        output = output_root / f"per_class_summary_beta_{_beta_token(beta)}.json"
        _atomic_strict_json(output, payload, source_files)
        return (output,)
    global_payload = {"schema_version": 4, "metadata": metadata, "rows": global_rows, "per_seed_rows": [{**{key: row[key] for key in ("seed", "method", "split")}, **{metric: row[metric] for metric in GLOBAL_METRIC_FIELDS}, "n": row["n"]} for row in per_seed_global]}
    class_payload = {"schema_version": 3, "metadata": metadata, "rows": class_rows, "per_seed_rows": per_seed_class}
    results = []
    for split in SPLITS:
        classes = []
        paired = []
        excluded = []
        for name in sorted(all_classes):
            left = next((row for row in class_rows if row["class"] == name and row["split"] == split and row["method"] == methods[0]), None)
            right = next((row for row in class_rows if row["class"] == name and row["split"] == split and row["method"] == methods[1]), None)
            left_perf = left["pr_auc_mean"] if left is not None else None
            right_perf = right["pr_auc_mean"] if right is not None else None
            classes.append({"class": name, "left_perf": left_perf, "right_perf": right_perf})
            reasons = []
            for label, row in ((methods[0], left), (methods[1], right)):
                if row is None:
                    reasons.append(f"{label}: missing class row")
                elif row["pr_auc_mean"] is None or not math.isfinite(row["pr_auc_mean"]):
                    reasons.append(f"{label}: null/nonfinite pr_auc_mean")
            if reasons:
                excluded.append({"class": name, "reasons": reasons})
            else:
                paired.append((left_perf, right_perf))
        reason = None
        correlation = None
        if len(paired) < 2:
            reason = f"fewer than two eligible paired classes ({len(paired)})"
        else:
            left_values = np.array([row[0] for row in paired], dtype=float)
            right_values = np.array([row[1] for row in paired], dtype=float)
            if np.ptp(left_values) == 0 or np.ptp(right_values) == 0:
                reason = "one or both class-mean vectors are constant"
            else:
                correlation = float(np.corrcoef(left_values, right_values)[0, 1])
        results.append({
            "split": split, "classes": classes, "pearson_r": correlation,
            "r_squared": correlation * correlation if correlation is not None else None,
            "paired_class_count": len(paired), "excluded_classes": excluded,
            "unavailable_reason": reason,
        })
    correlation_payload = {
        "schema_version": 2, "metadata": metadata, "metric": "pr_auc_mean",
        "left_method": methods[0], "right_method": methods[1],
        "aggregation": "per-class mean across defined seeds",
        "r_squared_definition": "squared Pearson correlation; not regression OLS R2",
        "results": results,
    }
    comparison_metadata = {
        **metadata, "reference_method": "ensemble", "comparison_members": list(methods),
        "difference_definition": "ensemble minus member on the same seed",
        "comparison_aggregation": "paired defined seeds only; sample SD of seed differences (ddof=1)",
    }
    matched_payload = {
        "schema_version": 1, "metadata": comparison_metadata,
        "rows": _ensemble_comparisons(per_seed_global, seeds=seeds, member_labels=methods, metrics=("pr_auc", "f1")),
    }
    ensemble_class_payload = {
        "schema_version": 1, "metadata": comparison_metadata,
        "rows": _ensemble_comparisons(per_seed_class, seeds=seeds, member_labels=methods, metrics=("pr_auc",), per_class=True),
    }
    outputs = tuple(output_root / name for name in (
        "global_summary.json", "per_class_summary.json", "class_pr_auc_correlations.json",
        "matched_seed_comparisons.json", "ensemble_per_class_comparison.json",
    ))
    for output, payload in zip(outputs, (global_payload, class_payload, correlation_payload, matched_payload, ensemble_class_payload)):
        _atomic_strict_json(output, payload, source_files)
    return outputs


def main(argv: list[str] | None = None, *, require_beta: bool = False) -> int:
    parser = argparse.ArgumentParser(description="Publish multi-seed global, per-class, and class-correlation reports.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--beta", type=float, required=require_beta)
    args = parser.parse_args(argv)
    for path in _publish(Path(args.config).expanduser().resolve(), beta=args.beta):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
