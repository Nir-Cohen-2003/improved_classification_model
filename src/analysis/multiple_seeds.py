"""Independent normalization, metric, summary, and ensemble publications."""
from __future__ import annotations
import argparse, itertools, json, math, os, re, tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping
import numpy as np
import polars as pl
import yaml

from src.training.prediction_schema import join_base_inchikey
from src.experiments.multiple_seeds import validate_attempt

_SUPPORTED_PREDICTIVE_PROFILES = {"default", "mlp", "tabpfn", "xgboost", "reverse_mlp", "reverse_tabpfn", "reverse_xgboost"}

def _atomic_frame(path: Path, frame: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.write_parquet(tmp); os.replace(tmp, path)

def _analysis_event(root: Path, phase: str, output: Path) -> None:
    event = {"timestamp": __import__("time").time(), "event": "analysis_publication", "phase": phase, "status": "completed", "output": str(output)}
    line = json.dumps(event, sort_keys=True); print(line, flush=True)
    journal = root / "journal.jsonl"; journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("a") as fh: fh.write(line + "\n"); fh.flush(); os.fsync(fh.fileno())

def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent); os.close(fd)
    try:
        Path(name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n"); os.replace(name, path)
    finally:
        if Path(name).exists(): Path(name).unlink()

def _read_table(path: Path) -> pl.DataFrame:
    if path.suffix == ".parquet": return pl.read_parquet(path)
    if path.suffix in (".csv", ".tsv"): return pl.read_csv(path, separator="\t" if path.suffix == ".tsv" else ",")
    if path.suffix == ".json":
        value = json.loads(path.read_text()); return pl.DataFrame(value if isinstance(value, list) else value.get("predictions", value))
    raise ValueError(f"Unsupported prediction artifact {path}; expected parquet/csv/json.")

def _prediction_file(version: Path) -> Path:
    candidates = [version / x for x in ("predictions.parquet", "predictions.csv", "predictions.json", "test_predictions.parquet")]
    candidates += sorted(version.glob("*predictions*.parquet"))
    for path in candidates:
        if path.is_file(): return path
    raise FileNotFoundError(f"No prediction artifact found in {version}; checked {[str(x) for x in candidates]!r}.")


def _prediction_files(version: Path) -> dict[str, Path]:
    """Return real split files, or the combined artifact when one exists."""
    found: dict[str, Path] = {}
    for split, names in {
        "train": ("train_predictions.parquet", "train_predictions.csv"),
        "validation": ("val_predictions.parquet", "validation_predictions.parquet", "val_predictions.csv"),
        "test": ("test_predictions.parquet", "test_predictions.csv"),
    }.items():
        for name in names:
            path = version / name
            if path.is_file():
                found[split] = path
                break
    if found:
        return found
    return {"combined": _prediction_file(version)}


def _config_strings(path: Path) -> Iterable[str]:
    """Yield path-like values from a data YAML without assuming one schema."""
    try:
        value = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return
    def walk(item: Any) -> Iterable[str]:
        if isinstance(item, Mapping):
            for key, child in item.items():
                if key in {"annotation_dir", "split_dir", "spectral_library_path"} and isinstance(child, str):
                    yield child
                yield from walk(child)
        elif isinstance(item, list):
            for child in item:
                yield from walk(child)
    yield from walk(value)


def _reverse_provenance_paths(root: Path, record: Mapping[str, Any]) -> list[str]:
    """Read canonical split paths published by reverse-ablation training."""
    version_value = record.get("version_path")
    if not isinstance(version_value, str) or not version_value:
        return []
    provenance = Path(version_value) / "reverse_ablation_provenance.json"
    candidates = (provenance,) if provenance.is_absolute() else (provenance, root / provenance)
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        return []
    payload = json.loads(source.read_text())
    if not isinstance(payload, Mapping):
        raise ValueError(f"Reverse-ablation provenance must be a mapping, got {payload!r} from {source}.")
    paths = payload.get("annotation_paths", [])
    if paths is None:
        paths = []
    if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
        raise ValueError(f"Reverse-ablation provenance annotation_paths must be a list of strings, got {paths!r} from {source}.")
    # ``resolved_split_dir`` supports provenance emitted before annotation_paths
    # was added, while new attempts publish the explicit field above.
    resolved = payload.get("resolved_split_dir")
    if isinstance(resolved, str):
        paths = [*paths, resolved]
    return paths


def _annotation_path(root: Path, record: Mapping[str, Any], split: str) -> Path | None:
    """Find split annotations used by the existing split/comparison pipeline."""
    # Reverse provenance identifies the exact canonical split and must take
    # precedence over its source spectral_library_path, which may also exist
    # but cannot map molecule-level mol_label predictions.
    provenance_values = _reverse_provenance_paths(root, record)
    # Once reverse training publishes its canonical split directory, do not
    # fall through to a source spectral-library path: that path lacks the
    # split-local mol_label mapping needed by reverse predictions.
    if provenance_values:
        values = provenance_values
    else:
        values = [str(x) for x in record.get("annotation_paths", []) if isinstance(x, str)]
        for item in record.get("generated_configs", {}).values():
            if isinstance(item, Mapping) and item.get("path"):
                values.extend(_config_strings(Path(str(item["path"]))))
    split_names = ("val", "validation") if split == "validation" else (split,)
    for raw in values:
        candidate = Path(raw)
        candidates = [candidate] if candidate.suffix == ".parquet" else [candidate / f"{name}.parquet" for name in split_names] + [candidate / f"{name}_base.parquet" for name in split_names]
        if candidate.suffix != ".parquet":
            candidates += [candidate / "annotations" / f"{name}.parquet" for name in split_names]
        for path in candidates:
            if not path.is_absolute():
                path_options = (path, root / path)
            else:
                path_options = (path,)
            for resolved in path_options:
                if resolved.is_file():
                    return resolved
    return None

def _find_col(columns: list[str], choices: Iterable[str]) -> str | None:
    lower = {c.lower(): c for c in columns}
    return next((lower[x.lower()] for x in choices if x.lower() in lower), None)

def _canonicalize(
    frame: pl.DataFrame,
    seed: int,
    method: str,
    *,
    annotation_path: Path | None = None,
    split_hint: str | None = None,
) -> pl.DataFrame:
    """Normalize either canonical long or the actual trainer wide schemas.

    MLP artifacts use ``spectrum_id`` plus ``prob_*``/``target_*`` columns;
    tree artifacts generally use one combined long file.  Spectrum rows are
    mapped with the shared prediction-schema utility and then mean-pooled.
    Outputs already keyed by ``base_inchikey`` or ``mol_label`` are molecule
    level and are deliberately never pooled a second time.
    """
    cols = frame.columns
    split_col = _find_col(cols, ("split", "dataset", "subset"))
    class_col = _find_col(cols, ("class", "class_name"))
    score_col = _find_col(cols, ("score", "probability", "prob", "prediction", "predicted_probability"))
    label_col = _find_col(cols, ("label", "y_true", "target_value"))
    valid_col = _find_col(cols, ("valid", "mask", "possible_target"))
    identity = _find_col(cols, ("base_inchikey", "mol_label", "molecule_id", "spectrum_id", "id"))
    source_is_molecule = identity in {"base_inchikey", "mol_label", "molecule_id"}

    # Wide MLP files: target_ is the ground-truth prefix, not a class column.
    if not (split_col and class_col and score_col and label_col):
        if identity is None:
            raise ValueError(f"Prediction artifact lacks sample identity; columns={cols!r}.")
        score_by_class: dict[str, str] = {}
        for column in cols:
            match = re.match(r"(?:prob|score|prediction|pred)_(.+)$", column)
            if match and match.group(1):
                cls_name = match.group(1)
                if cls_name not in score_by_class or column.startswith("prob_"):
                    score_by_class[cls_name] = column
        if not score_by_class:
            raise ValueError(f"Prediction artifact is neither canonical long nor wide score columns; columns={cols!r}.")
        rows: list[dict[str, Any]] = []
        for row in frame.iter_rows(named=True):
            for cls_name, score_name in score_by_class.items():
                target_name = next((x for x in (f"target_{cls_name}", f"label_{cls_name}") if x in cols), label_col)
                if target_name is None or row.get(target_name) is None:
                    raise ValueError(f"Wide prediction lacks target_ label for class {cls_name!r}; columns={cols!r}.")
                valid_name = next(
                    (
                        f"{prefix}_{cls_name}"
                        for prefix in ("valid", "possible_target", "mask", "in_bounds")
                        if f"{prefix}_{cls_name}" in cols
                    ),
                    valid_col,
                )
                rows.append({
                    "split": row.get(split_col) if split_col else split_hint or "test",
                    identity: row[identity], "class": cls_name,
                    "score": row[score_name], "label": row[target_name],
                    "valid": row.get(valid_name, True) if valid_name else True,
                })
        frame = pl.DataFrame(rows)
        split_col, class_col, score_col, label_col, valid_col = "split", "class", "score", "label", "valid"
    else:
        rename = {split_col: "split", class_col: "class", score_col: "score", label_col: "label"}
        if valid_col and valid_col != "valid": rename[valid_col] = "valid"
        frame = frame.rename(rename)
        if "valid" not in frame.columns:
            frame = frame.with_columns(pl.lit(True).alias("valid"))
        frame = frame.select(["split", identity, "class", "score", "label", "valid"])

    if frame.is_empty():
        raise ValueError(f"Prediction artifact for seed={seed}, method={method} is empty.")
    # Keep molecule-level ``mol_label`` intact.  The shared mapping utility
    # joins molecule-pooled artifacts directly on mol_label; renaming it to
    # spectrum_id would either force a second pool or map it incorrectly.
    if identity not in {"base_inchikey", "mol_label"}:
        frame = frame.rename({identity: "spectrum_id"})

    # Resolve spectrum/mol_label identities through the existing comparison
    # mapping utility.  Never silently treat a spectrum id as a molecule id.
    if identity != "base_inchikey":
        if identity == "mol_label" and "mol_label" not in frame.columns:
            raise ValueError(f"Molecule-level prediction artifact lost mol_label before mapping; columns={frame.columns!r}.")
        if annotation_path is None:
            raise ValueError(f"Prediction artifact for seed={seed}, method={method} uses {identity!r}, but no annotation mapping was found.")
        frame = join_base_inchikey(frame, annotation_path)
    if "base_inchikey" not in frame.columns or frame.get_column("base_inchikey").null_count():
        missing = frame.filter(pl.col("base_inchikey").is_null()).height if "base_inchikey" in frame.columns else len(frame)
        raise ValueError(f"Could not map {missing} prediction rows to base_inchikey for seed={seed}, method={method}; annotation={annotation_path!s}.")

    # Pool only spectrum-level outputs. Validate labels/masks before pooling;
    # otherwise a malformed split could silently change the metric denominator.
    consistency = frame.group_by(["split", "base_inchikey", "class"]).agg(
        pl.col("label").n_unique().alias("label_count"), pl.col("valid").n_unique().alias("valid_count"), pl.len().alias("row_count")
    )
    inconsistent = consistency.filter((pl.col("label_count") != 1) | (pl.col("valid_count") != 1))
    if not inconsistent.is_empty():
        raise ValueError(f"Prediction artifact has disagreeing labels or masks within molecules; sample={inconsistent.head(3).to_dicts()!r}.")
    if source_is_molecule:
        duplicates = consistency.filter(pl.col("row_count") != 1)
        if not duplicates.is_empty():
            raise ValueError(f"Molecule-level prediction artifact contains duplicate molecule/class rows and must not be re-pooled; sample={duplicates.head(3).to_dicts()!r}.")
    else:
        frame = frame.group_by(["split", "base_inchikey", "class"], maintain_order=True).agg(
            pl.col("score").mean().alias("score"), pl.col("label").first().alias("label"),
            pl.col("valid").first().alias("valid"),
        )
    return frame.select(["split", "base_inchikey", "class", "score", "label", "valid"]).with_columns(
        pl.lit(seed).alias("seed"), pl.lit(method).alias("method"),
        pl.col("score").cast(pl.Float64), pl.col("label").cast(pl.Int64), pl.col("valid").cast(pl.Boolean),
        (pl.col("score") >= 0.5).alias("prediction"),
    ).select(["seed", "method", "split", "base_inchikey", "class", "score", "label", "valid", "prediction"])

def _normalization_records(manifest: Mapping[str, Any], root: Path) -> list[Mapping[str, Any]]:
    """Resolve predictive attempts without lexical/model-name discovery.

    A persisted ensemble member is a contract: every configured member must
    have a completed, valid attempt for every seed represented by the
    manifest.  Missing members are an error, never a reason to shrink the
    requested ensemble.  Older manifests without ``ensemble`` are supported
    by selecting completed attempts that actually publish prediction files.
    """
    attempts = manifest.get("attempts", {})
    if not isinstance(attempts, Mapping):
        raise ValueError(f"Manifest attempts must be a mapping, got {attempts!r}.")
    configured = manifest.get("ensemble")
    if configured is None:
        # Compatibility for pre-ensemble manifests: discover artifacts by
        # shape, not by hard-coded phase names.  A phase with no prediction
        # artifact is not silently treated as predictive.
        records = []
        for record in attempts.values():
            if record.get("status") != "completed":
                continue
            version = Path(str(record.get("version_path", "")))
            if any(version.glob("*predictions*.parquet")) or any(version.glob("*predictions*.csv")) or (version / "predictions.json").is_file():
                records.append(record)
        return records
    if not isinstance(configured, Mapping):
        raise ValueError(f"Manifest ensemble configuration must be a mapping, got {configured!r}.")
    members = configured.get("members")
    if not isinstance(members, list) or not members or any(not isinstance(x, str) for x in members):
        raise ValueError(f"Manifest ensemble.members must be a non-empty list of strings, got {members!r}.")
    if len(set(members)) != len(members):
        raise ValueError(f"Manifest ensemble.members must be unique, got {members!r}.")
    completed = [r for r in attempts.values() if r.get("status") == "completed"]
    seeds = sorted({int(r["seed"]) for r in completed if "seed" in r})
    if not seeds:
        raise ValueError(f"Configured ensemble members {members!r} have no completed attempts in {root / 'experiment_manifest.json'}.")
    records: list[Mapping[str, Any]] = []
    for member in members:
        member_records = {int(r.get("seed")): r for r in completed if r.get("phase") == member}
        missing = [seed for seed in seeds if seed not in member_records]
        if missing:
            raise ValueError(f"Configured predictive ensemble member {member!r} is missing completed attempts for seeds={missing!r}; configured members are never silently dropped.")
        for seed in seeds:
            record = member_records[seed]
            profile = record.get("artifact_profile")
            if profile not in _SUPPORTED_PREDICTIVE_PROFILES:
                raise ValueError(
                    f"Configured predictive member {member!r}, seed={seed} has unsupported artifact_profile={profile!r}; "
                    f"supported profiles={sorted(_SUPPORTED_PREDICTIVE_PROFILES)!r}."
                )
            version = Path(str(record.get("version_path", "")))
            if not version.is_dir():
                raise ValueError(f"Configured predictive member {member!r}, seed={seed} declares missing version_path={version!s}.")
            # validate_attempt checks provenance and the profile-specific
            # minimum artifact.  _prediction_files below performs the final
            # supported-schema check with an actionable error.
            if not validate_attempt(record):
                raise ValueError(f"Configured predictive member {member!r}, seed={seed} failed manifest/artifact validation: {record!r}.")
            records.append(record)
    return records


def normalize(manifest_or_root: str | Path, output: str | Path | None = None) -> Path:
    root = Path(manifest_or_root); root = root.parent if root.name == "experiment_manifest.json" else root
    out = Path(output) if output else root / "analysis" / "normalized"
    manifest = json.loads((root / "experiment_manifest.json").read_text())
    frames=[]
    for record in _normalization_records(manifest, root):
        if manifest.get("ensemble") is None and not validate_attempt(record):
            raise ValueError(f"Legacy manifest attempt failed provenance/artifact validation before normalization: {record!r}.")
        version = Path(record["version_path"])
        for split_name, source in _prediction_files(version).items():
            raw = _read_table(source)
            # Reverse-ablation classifiers publish one molecule-level artifact
            # containing all splits.  Each split has its own mol_label space,
            # so mapping the combined table through test_base would either
            # mis-map colliding labels or leave train/validation rows null.
            if split_name == "combined" and str(record.get("artifact_profile", "")).startswith("reverse_"):
                split_col = _find_col(raw.columns, ("split", "dataset", "subset"))
                if split_col is not None:
                    split_values = raw.get_column(split_col).unique(maintain_order=True).to_list()
                    if any(not isinstance(value, str) or not value for value in split_values):
                        raise ValueError(
                            f"Reverse prediction artifact has invalid split values={split_values!r}; "
                            f"columns={raw.columns!r}."
                        )
                    for split_value in split_values:
                        annotation = _annotation_path(root, record, split_value)
                        frames.append(_canonicalize(
                            raw.filter(pl.col(split_col) == split_value),
                            int(record["seed"]), str(record["phase"]),
                            annotation_path=annotation, split_hint=split_value,
                        ))
                    continue
            split_hint = None if split_name == "combined" else split_name
            annotation = _annotation_path(root, record, split_hint or "test")
            frames.append(_canonicalize(
                raw, int(record["seed"]), str(record["phase"]),
                annotation_path=annotation, split_hint=split_hint,
            ))
    if not frames: raise ValueError(f"Manifest {root/'experiment_manifest.json'} has no completed predictive artifacts.")
    all_rows = pl.concat(frames, how="vertical_relaxed")
    for seed in all_rows.get_column("seed").unique().to_list(): _atomic_frame(out / f"seed_{seed}" / "predictions.parquet", all_rows.filter(pl.col("seed") == seed))
    _atomic_json(out / "metadata.json", {"columns": all_rows.columns, "threshold": 0.5, "molecule_pooling": "mean"})
    _analysis_event(root, "normalize", out); return out

def _rates(rows: pl.DataFrame) -> dict[str, float | None]:
    rows=rows.filter(pl.col("valid"))
    if rows.is_empty(): return {"precision": None, "recall": None, "f1": None, "n": 0}
    y=rows["label"].to_numpy().astype(bool); p=rows["prediction"].to_numpy().astype(bool); tp=int(np.sum(y&p)); fp=int(np.sum(~y&p)); fn=int(np.sum(y&~p)); precision=tp/(tp+fp) if tp+fp else None; recall=tp/(tp+fn) if tp+fn else None; f1=(2*precision*recall/(precision+recall)) if precision is not None and recall is not None and precision+recall else None
    return {"precision": precision, "recall": recall, "f1": f1, "n": int(len(y))}

def metrics(root: str | Path, output: str | Path | None = None) -> Path:
    root=Path(root); normalized=root / "analysis" / "normalized"; out=Path(output) if output else root / "analysis" / "metrics"; global_rows=[]; class_rows=[]
    manifest = json.loads((root / "experiment_manifest.json").read_text())
    sources = sorted(normalized.glob("seed_*/predictions.parquet"))
    all_frames = {int(source.parent.name.split("_")[1]): pl.read_parquet(source) for source in sources}
    configured_seeds = _configured_seeds(manifest, root, all_frames)
    missing = [seed for seed in configured_seeds if seed not in all_frames]
    if missing:
        raise ValueError(
            f"Configured seeds are missing normalized artifacts: {missing!r}; "
            f"available={sorted(all_frames)!r}."
        )
    # Normalized directories can contain stale artifacts from previous runs.
    # Metrics are a publication for the configured seed contract only.
    frames = {seed: all_frames[seed] for seed in configured_seeds}
    for seed, frame in sorted(frames.items()):
        for method in frame.get_column("method").unique().to_list():
            method_frame = frame.filter(pl.col("method") == method)
            for split in ("validation", "val", "test"):
                subset=method_frame.filter(pl.col("split")==split)
                if subset.is_empty(): continue
                split_name = "validation" if split=="val" else split
                r=_rates(subset); global_rows.append({"seed":seed,"method":method,"split":split_name,**r})
                for name in subset.get_column("class").unique().to_list(): class_rows.append({"seed":seed,"method":method,"split":split_name,"class":name,**_rates(subset.filter(pl.col("class")==name))})
    if not global_rows: raise ValueError(f"No normalized validation/test rows found under {normalized}.")
    _atomic_frame(out / "global_metrics.parquet", pl.DataFrame(global_rows)); _atomic_frame(out / "per_class_metrics.parquet", pl.DataFrame(class_rows)); _atomic_json(out / "metadata.json", {"threshold":0.5,"zero_denominator":None,"class_macro":"unweighted","global":"recomputed from rows"}); _analysis_event(root, "metrics", out); return out

def summary(root: str | Path, output: str | Path | None = None) -> Path:
    root=Path(root); source=root / "analysis" / "metrics"; out=Path(output) if output else root / "analysis" / "summary"; global_df=pl.read_parquet(source / "global_metrics.parquet"); class_df=pl.read_parquet(source / "per_class_metrics.parquet")
    def aggregate(frame: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
        return frame.group_by(keys).agg([pl.col(x).mean().alias(f"{x}_mean") for x in ("precision","recall","f1")]+[pl.col(x).std(ddof=1).alias(f"{x}_std") for x in ("precision","recall","f1")]+[pl.len().alias("seed_count")])
    _atomic_frame(out / "global_summary.parquet", aggregate(global_df,["method","split"])); _atomic_frame(out / "per_class_summary.parquet", aggregate(class_df,["method","split","class"])); _analysis_event(root, "summary", out); return out

def _f1(frame: pl.DataFrame) -> float:
    return float(_rates(frame)["f1"] or 0.0)


def _ensemble_settings(root: Path, manifest: Mapping[str, Any], available: set[str]) -> tuple[tuple[str, ...], bool, tuple[str, ...], str]:
    """Load predictive order and tie policy persisted by the experiment runner."""
    configured = manifest.get("ensemble")
    if configured is None and (root / "experiment.yaml").is_file():
        raw = yaml.safe_load((root / "experiment.yaml").read_text())
        configured = raw.get("ensemble") if isinstance(raw, Mapping) else None
    if configured is None:
        raise ValueError(
            f"No persisted ensemble configuration found in {root / 'experiment_manifest.json'} "
            "or experiment.yaml; analysis requires configured predictive-method order and tie policy."
        )
    if not isinstance(configured, Mapping):
        raise ValueError(f"Manifest ensemble configuration must be a mapping, got {configured!r}.")
    members = configured.get("members")
    if not isinstance(members, list) or not members or any(not isinstance(x, str) for x in members):
        raise ValueError(f"Manifest ensemble.members must be a non-empty list of strings, got {members!r}.")
    missing = [member for member in members if member not in available]
    if missing:
        raise ValueError(
            f"Configured ensemble members are missing normalized artifacts: {missing!r}; "
            f"configured order={members!r}, available={sorted(available)!r}. "
            "Members must be fixed in the manifest/configuration rather than silently excluded."
        )
    # Keep the exact configured order.  It determines combination labels and
    # configured_subset_order tie breaks.
    methods = tuple(members)
    tie_breakers = configured.get("tie_breakers", [])
    if not isinstance(tie_breakers, list) or any(x not in {"fewer_members", "configured_subset_order"} for x in tie_breakers):
        raise ValueError(f"Unsupported ensemble tie_breakers={tie_breakers!r}; expected fewer_members/configured_subset_order.")
    selection = configured.get("selection", {})
    if not isinstance(selection, Mapping):
        raise ValueError(f"Manifest ensemble.selection must be a mapping, got {selection!r}.")
    split = selection.get("split", "validation")
    if split != "validation":
        raise ValueError(f"Only validation ensemble selection is supported, got split={split!r}.")
    return methods, bool(configured.get("allow_singletons", True)), tuple(tie_breakers), split


def _ensemble_rows(chosen: pl.DataFrame, subset: tuple[str, ...], seed: int) -> pl.DataFrame:
    """Align members and reject missing/conflicting labels or masks."""
    keys = ["seed", "split", "base_inchikey", "class"]
    grouped = chosen.group_by(keys).agg(
        pl.col("score").mean().alias("score"), pl.col("label").n_unique().alias("label_count"),
        pl.col("valid").n_unique().alias("valid_count"), pl.len().alias("member_count"),
        pl.col("label").first().alias("label"), pl.col("valid").first().alias("valid"),
    )
    expected = len(subset)
    bad = grouped.filter((pl.col("member_count") != expected) | (pl.col("label_count") != 1) | (pl.col("valid_count") != 1))
    if not bad.is_empty():
        raise ValueError(
            f"Ensemble subset {subset!r} has missing/conflicting rows for seed={seed}; "
            f"expected member_count={expected} and identical labels/masks, sample={bad.head(3).to_dicts()!r}."
        )
    return grouped.with_columns((pl.col("score") >= 0.5).alias("prediction"))


def _configured_seeds(manifest: Mapping[str, Any], root: Path, frames: Mapping[int, pl.DataFrame]) -> tuple[int, ...]:
    """Resolve the seed contract without treating normalized files as its source of truth."""
    values = manifest.get("seeds")
    if values is None and (root / "experiment.yaml").is_file():
        raw = yaml.safe_load((root / "experiment.yaml").read_text())
        values = raw.get("seeds") if isinstance(raw, Mapping) else None
    if not values:
        audit = manifest.get("audit", [])
        values = [seed for event in audit if isinstance(event, Mapping) for seed in event.get("seeds", [])]
    if not values:
        values = [record.get("seed") for record in manifest.get("attempts", {}).values() if isinstance(record, Mapping)]
    if not values:
        values = list(frames)
    seeds = tuple(sorted({int(seed) for seed in values if seed is not None}))
    if not seeds:
        raise ValueError(f"No configured seeds found for ensemble analysis under {root!s}; normalized seeds={sorted(frames)!r}.")
    return seeds


def _validate_ensemble_validation_coverage(
    frames: Mapping[int, pl.DataFrame], subsets: Iterable[tuple[str, ...]], seeds: tuple[int, ...]
) -> None:
    """Require every configured subset/member to have aligned validation rows per seed."""
    diagnostics: list[dict[str, Any]] = []
    for subset in subsets:
        subset_name = "+".join(subset)
        for seed in seeds:
            frame = frames.get(seed)
            if frame is None:
                diagnostics.append({"seed": seed, "subset": subset_name, "members": list(subset), "reason": "normalized seed is missing"})
                continue
            validation = frame.filter(pl.col("split").is_in(["validation", "val"]))
            subset_validation = validation.filter(pl.col("method").is_in(list(subset)))
            if subset_validation.is_empty():
                diagnostics.append({"seed": seed, "subset": subset_name, "members": list(subset), "reason": "no validation rows for subset"})
                continue
            for member in subset:
                if validation.filter(pl.col("method") == member).is_empty():
                    diagnostics.append({"seed": seed, "subset": subset_name, "member": member, "reason": "no validation rows for member"})
            if any(item.get("seed") == seed and item.get("subset") == subset_name for item in diagnostics):
                continue
            try:
                _ensemble_rows(frame.filter(pl.col("method").is_in(list(subset))), subset, seed)
            except ValueError as exc:
                diagnostics.append({"seed": seed, "subset": subset_name, "members": list(subset), "reason": str(exc)})
    if diagnostics:
        labels = "; ".join(
            f"seed={item['seed']}, subset={item['subset']}, "
            f"member={item.get('member', '<all>')}: {item['reason']}"
            for item in diagnostics
        )
        raise ValueError(
            "Ensemble requires every configured member and subset to have aligned validation rows for every configured seed; "
            f"diagnostics={labels}; details={json.dumps(diagnostics, sort_keys=True)}"
        )


def ensemble(root: str | Path, output: str | Path | None = None) -> Path:
    root=Path(root); norm=root / "analysis" / "normalized"; out=Path(output) if output else root / "analysis" / "ensemble"
    files=sorted(norm.glob("seed_*/predictions.parquet"))
    frames={int(x.parent.name.split("_")[1]):pl.read_parquet(x) for x in files}
    available=set().union(*(set(x.get_column("method").unique().to_list()) for x in frames.values())) if frames else set()
    if not available: raise ValueError(f"No normalized methods under {norm}.")
    manifest = json.loads((root / "experiment_manifest.json").read_text())
    methods, allow_singletons, tie_breakers, selection_split = _ensemble_settings(root, manifest, available)
    minimum_size = 1 if allow_singletons else 2
    subsets=[s for n in range(minimum_size,len(methods)+1) for s in itertools.combinations(methods,n)]
    if not subsets:
        raise ValueError(f"Ensemble configuration produced no subsets: members={methods!r}, allow_singletons={allow_singletons!r}.")
    configured_seeds = _configured_seeds(manifest, root, frames)
    _validate_ensemble_validation_coverage(frames, subsets, configured_seeds)
    validation=[]; validation_class=[]
    for subset in subsets:
        for seed in configured_seeds:
            frame = frames[seed]
            chosen=frame.filter(pl.col("method").is_in(list(subset)))
            grouped = _ensemble_rows(chosen, subset, seed)
            for split in ("validation", "val"):
                part=grouped.filter(pl.col("split")==split)
                if not part.is_empty():
                    validation.append({"subset":"+".join(subset),"seed":seed,"split":"validation",**_rates(part)})
                    for class_name in part.get_column("class").unique().to_list():
                        validation_class.append({"subset":"+".join(subset),"seed":seed,"split":"validation","class":class_name,**_rates(part.filter(pl.col("class")==class_name))})
    val=pl.DataFrame(validation)
    if val.is_empty(): raise ValueError("No validation rows available for ensemble selection.")
    # ``itertools.combinations`` preserves the configured member order.  The
    # configured tie policy, rather than lexical discovery, decides ties.
    scores=val.group_by("subset", maintain_order=True).agg(pl.col("f1").mean().alias("f1_mean"),pl.col("precision").mean().alias("precision_mean"),pl.col("recall").mean().alias("recall_mean"),pl.len().alias("seed_count"))
    order={"+".join(s):i for i,s in enumerate(subsets)}
    def selection_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        key: list[Any] = [row["f1_mean"] if row["f1_mean"] is not None else -math.inf]
        subset = tuple(row["subset"].split("+"))
        for tie_breaker in tie_breakers:
            if tie_breaker == "fewer_members":
                key.append(-len(subset))
            elif tie_breaker == "configured_subset_order":
                key.append(-order[row["subset"]])
        return tuple(key)
    best=max(scores.to_dicts(), key=selection_key)
    selected=best["subset"]
    _atomic_frame(out / "validation_per_seed.parquet", val); _atomic_frame(out / "validation_per_class_per_seed.parquet", pl.DataFrame(validation_class)); _atomic_frame(out / "validation_summary.parquet", scores)
    _atomic_json(out / "selection.json", {"subset":selected,"criterion":"mean validation global f1","methods":list(methods),"tie_breakers":list(tie_breakers),"allow_singletons":allow_singletons,"test_evaluated":False})
    # Test is intentionally read only after selection.json is frozen.
    test=[]
    subset=tuple(selected.split("+"))
    for seed in configured_seeds:
        frame = frames[seed]
        chosen=frame.filter(pl.col("method").is_in(list(subset)))
        grouped = _ensemble_rows(chosen, subset, seed)
        part=grouped.filter(pl.col("split")=="test")
        if not part.is_empty(): test.append({"subset":selected,"seed":seed,"split":"test",**_rates(part)})
    if test: _atomic_frame(out / "test_selected_per_seed.parquet", pl.DataFrame(test))
    _atomic_json(out / "selection.json", {"subset":selected,"criterion":"mean validation global f1","methods":list(methods),"tie_breakers":list(tie_breakers),"allow_singletons":allow_singletons,"test_evaluated":bool(test)})
    _analysis_event(root, "ensemble", out); return out

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--root",required=True); p.add_argument("--phase",choices=("normalize","metrics","summary","ensemble"),required=True); p.add_argument("--output"); a=p.parse_args(argv); {"normalize":normalize,"metrics":metrics,"summary":summary,"ensemble":ensemble}[a.phase](a.root,a.output); return 0
if __name__ == "__main__": raise SystemExit(main())
