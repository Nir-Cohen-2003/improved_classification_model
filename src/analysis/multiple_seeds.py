"""Independent normalization, metric, summary, and ensemble publications."""
from __future__ import annotations
import argparse, itertools, json, math, os, re, tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score
import yaml

from src.training.prediction_schema import (
    join_base_inchikey,
    reduce_molecule_prediction_rows,
)
from src.experiments.multiple_seeds import validate_attempt
from src.threshold_calibration import calibrate_threshold
from src.data.mol_annotation import FLAT_CLASSES
from src.data.split_manifest import read_and_validate

_SUPPORTED_PREDICTIVE_PROFILES = {"default", "mlp", "tabpfn", "xgboost", "reverse_mlp", "reverse_tabpfn", "reverse_xgboost"}

def _atomic_frame(path: Path, frame: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.write_parquet(tmp); os.replace(tmp, path)

def _analysis_event(root: Path, phase: str, output: Path) -> None:
    event = {"timestamp": __import__("time").time(), "event": "analysis_publication", "phase": phase, "status": "completed", "output": str(output)}
    line = json.dumps(event, sort_keys=True)
    journal = root / "journal.jsonl"; journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("a") as fh: fh.write(line + "\n"); fh.flush(); os.fsync(fh.fileno())

def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent); os.close(fd)
    try:
        Path(name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n"); os.replace(name, path)
    finally:
        if Path(name).exists(): Path(name).unlink()


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent); os.close(fd)
    try:
        Path(name).write_text(value); os.replace(name, path)
    finally:
        if Path(name).exists(): Path(name).unlink()


def _atomic_plot(path: Path, figure: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".png", dir=path.parent); os.close(fd)
    try:
        figure.savefig(name, format="png", dpi=150, bbox_inches="tight")
        os.replace(name, path)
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


def _reverse_provenance_source(root: Path, record: Mapping[str, Any]) -> Path | None:
    version_value = record.get("version_path")
    if not isinstance(version_value, str) or not version_value:
        return None
    provenance = Path(version_value) / "reverse_ablation_provenance.json"
    candidates = (provenance,) if provenance.is_absolute() else (provenance, root / provenance)
    return next((path for path in candidates if path.is_file()), None)


def _reverse_provenance_payload(root: Path, record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    source = _reverse_provenance_source(root, record)
    if source is None:
        return None
    try:
        payload = json.loads(source.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Reverse-ablation provenance at {source} is unreadable or invalid JSON: {exc}.") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"Reverse-ablation provenance must be a mapping, got {payload!r} from {source}.")
    return payload


def _reverse_provenance_paths(root: Path, record: Mapping[str, Any]) -> list[str]:
    """Read canonical split paths published by reverse-ablation training."""
    source = _reverse_provenance_source(root, record)
    payload = _reverse_provenance_payload(root, record)
    if source is None or payload is None:
        return []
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


def _configs_used_path(record: Mapping[str, Any]) -> Path | None:
    """Return the captured checkpoint provenance file, when one exists."""
    version_value = record.get("version_path")
    if not isinstance(version_value, str) or not version_value:
        return None
    path = Path(version_value) / "configs_used.json"
    return path if path.is_file() else None


def _missing_configs_used_error(record: Mapping[str, Any], split: str) -> ValueError:
    version_value = record.get("version_path")
    version = Path(version_value) if isinstance(version_value, str) and version_value else Path("<missing version_path>")
    expected = version / "configs_used.json"
    return ValueError(
        "Cannot normalize a spectrum-ID prediction artifact without captured split provenance: "
        f"version_path={version!s}, expected config={expected!s}, split={split!r}. "
        "The training run must publish configs_used.json with a non-empty resolved_split_dir; "
        "refusing to fall back to spectral_library_path because it may map IDs to the wrong molecule."
    )


def _captured_split_dir(root: Path, record: Mapping[str, Any]) -> Path | None:
    """Resolve the split directory captured by one completed training artifact."""
    provenance_path = _configs_used_path(record)
    if provenance_path is None:
        return None
    try:
        payload = json.loads(provenance_path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Captured prediction provenance at {provenance_path} is unreadable or invalid JSON: {exc}."
        ) from exc
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Captured prediction provenance at {provenance_path} must be a JSON mapping, got {payload!r}."
        )
    raw_split_dir = payload.get("resolved_split_dir")
    if not isinstance(raw_split_dir, str) or not raw_split_dir.strip():
        raise ValueError(
            f"Captured prediction provenance at {provenance_path} has invalid resolved_split_dir="
            f"{raw_split_dir!r}; expected a non-empty directory path."
        )
    split_dir = Path(raw_split_dir).expanduser()
    if not split_dir.is_absolute():
        split_dir = (root / split_dir).resolve()
    if not split_dir.is_dir():
        raise ValueError(
            f"Captured prediction provenance at {provenance_path} resolves resolved_split_dir="
            f"{split_dir!s}, but that directory does not exist."
        )
    return split_dir


def _provenance_annotation_path(root: Path, record: Mapping[str, Any], split: str) -> Path | None:
    """Resolve a split mapping from the checkpoint's captured split directory.

    ``configs_used.json`` is written alongside each trained artifact.  Once it
    exists, its resolved split directory is authoritative: falling back to a
    current/raw spectral library could map an ID to the wrong molecule
    (especially when each seed has a distinct split assignment).
    """
    split_dir = _captured_split_dir(root, record)
    if split_dir is None:
        return None
    provenance_path = _configs_used_path(record)
    if split in {"val", "validation"}:
        split_name = "val"
    elif split in {"train", "test"}:
        split_name = split
    else:
        raise ValueError(
            f"Prediction artifact declares unsupported split={split!r}; expected train, val/validation, or test "
            f"for provenance {provenance_path}."
        )
    annotation_path = split_dir / f"{split_name}_base.parquet"
    if not annotation_path.is_file():
        raise ValueError(
            f"Captured prediction provenance at {provenance_path} points to {split_dir}, but the required "
            f"split mapping for split={split!r} is missing: {annotation_path}."
        )
    return annotation_path


def _annotation_path(root: Path, record: Mapping[str, Any], split: str) -> Path | None:
    """Resolve the mapping captured by the training run for one prediction split.

    Ordinary spectrum-ID artifacts must use ``configs_used.json``.  The raw
    spectral library and generated config files are not valid substitutes: a
    current library can have different molecule assignments from the split
    used by the checkpoint.  Reverse-ablation artifacts are the one separate
    path because they publish their canonical ``mol_label`` mapping in
    ``reverse_ablation_provenance.json``.
    """
    captured = _provenance_annotation_path(root, record, split)
    if captured is not None:
        return captured

    provenance_values = _reverse_provenance_paths(root, record)
    if provenance_values:
        split_names = ("val", "validation") if split == "validation" else (split,)
        for raw in provenance_values:
            candidate = Path(raw)
            candidates = (
                [candidate]
                if candidate.suffix == ".parquet"
                else [candidate / f"{name}.parquet" for name in split_names]
                + [candidate / f"{name}_base.parquet" for name in split_names]
            )
            for path in candidates:
                path_options = (path,) if path.is_absolute() else (path, root / path)
                for resolved in path_options:
                    if resolved.is_file():
                        return resolved
        raise ValueError(
            "Reverse-ablation prediction provenance did not provide a usable split mapping: "
            f"version_path={record.get('version_path')!r}, split={split!r}, paths={provenance_values!r}."
        )

    raise _missing_configs_used_error(record, split)

def _find_col(columns: list[str], choices: Iterable[str]) -> str | None:
    lower = {c.lower(): c for c in columns}
    return next((lower[x.lower()] for x in choices if x.lower() in lower), None)


def _requires_annotation_mapping(frame: pl.DataFrame) -> bool:
    """Return whether predictions need an external ID-to-molecule mapping."""
    identity = _find_col(frame.columns, ("base_inchikey", "mol_label", "molecule_id", "spectrum_id", "id"))
    return identity is None or identity.lower() != "base_inchikey"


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

    reduced = reduce_molecule_prediction_rows(
        frame,
        molecule_column="base_inchikey",
        source_is_molecule_level=source_is_molecule,
        threshold=0.5,
    )
    return reduced.with_columns(
        pl.lit(seed).alias("seed"), pl.lit(method).alias("method")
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
    if members is None:
        return _normalization_records({**manifest, "ensemble": None}, root)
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


_SELECTED_ANALYSIS_KEYS = {"source_root", "output_root", "seeds", "phases", "normalization", "pair"}


def _selected_analysis_config(path: str | Path) -> dict[str, Any]:
    """Load and validate the standalone, analysis-only workflow contract."""
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text())
    if not isinstance(raw, Mapping):
        raise ValueError(f"Selected analysis config {config_path} must be a mapping, got {raw!r}.")
    unknown = sorted(set(raw) - _SELECTED_ANALYSIS_KEYS)
    if unknown:
        raise ValueError(f"Selected analysis config {config_path} has unknown keys={unknown!r}; allowed={sorted(_SELECTED_ANALYSIS_KEYS)!r}.")
    missing = sorted(_SELECTED_ANALYSIS_KEYS - set(raw))
    if missing:
        raise ValueError(f"Selected analysis config {config_path} is missing required keys={missing!r}.")
    source = Path(str(raw["source_root"])).expanduser().resolve()
    output = Path(str(raw["output_root"])).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Selected analysis source_root={source!s} does not exist or is not a directory.")
    manifest_path = source / "experiment_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Selected analysis source_root={source!s} has no experiment_manifest.json.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Selected analysis output_root={output!s} already exists; delete or move it before retrying.")
    if output == source:
        raise ValueError(f"Selected analysis output_root={output!s} resolves to source_root; refusing to overwrite source artifacts.")
    seeds = raw["seeds"]
    if not isinstance(seeds, list) or not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError(f"Selected analysis seeds must be a non-empty list of unique integers, got {seeds!r}.")
    phases = raw["phases"]
    if not isinstance(phases, list) or not phases or any(not isinstance(phase, str) or not phase for phase in phases) or len(set(phases)) != len(phases):
        raise ValueError(f"Selected analysis phases must be a non-empty list of unique strings, got {phases!r}.")
    normalization = dict(raw["normalization"])
    normalization.setdefault("threshold_scope", "global")
    expected_normalization = {"threshold_strategy": "validation_fbeta", "fbeta_beta": 1.0, "molecule_pooling": "mean", "threshold_scope": "global"}
    if normalization != expected_normalization:
        raise ValueError(f"Selected analysis normalization must be exactly {expected_normalization!r}, got {normalization!r}.")
    pair = raw["pair"]
    if not isinstance(pair, Mapping) or set(pair) != {"method_a", "method_b"} or any(not isinstance(pair[key], str) or not pair[key] for key in ("method_a", "method_b")) or pair["method_a"] == pair["method_b"]:
        raise ValueError(f"Selected analysis pair must contain distinct non-empty method_a/method_b strings, got {pair!r}.")
    if pair["method_a"] not in phases or pair["method_b"] not in phases:
        raise ValueError(f"Selected analysis pair methods must be selected phases; pair={dict(pair)!r}, phases={phases!r}.")
    return {"source": source, "output": output, "seeds": tuple(seeds), "phases": tuple(phases), "normalization": dict(normalization), "pair": dict(pair), "config_path": config_path}


def _build_selected_analysis_manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    """Select and attest completed source attempts before creating output."""
    source = Path(config["source"])
    source_manifest_path = source / "experiment_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    attempts = source_manifest.get("attempts")
    if not isinstance(attempts, Mapping):
        raise ValueError(f"Source manifest {source_manifest_path} must contain an attempts mapping, got {attempts!r}.")
    selected: dict[str, Mapping[str, Any]] = {}
    for seed in config["seeds"]:
        for phase in config["phases"]:
            matches = [record for record in attempts.values() if isinstance(record, Mapping) and record.get("seed") == seed and record.get("phase") == phase and record.get("status") == "completed"]
            if len(matches) != 1:
                raise ValueError(f"Selected analysis requires exactly one completed attempt for seed={seed}, phase={phase}; found={len(matches)}, records={matches!r}.")
            record = dict(matches[0])
            if not validate_attempt(record):
                raise ValueError(f"Selected analysis source attempt failed validate_attempt for seed={seed}, phase={phase}: {record!r}.")
            record["version_path"] = str(Path(str(record["version_path"])).expanduser().resolve())
            selected[f"{seed}:{phase}"] = record
    phases = list(config["phases"])
    return {
        "schema_version": 1,
        "analysis_only": True,
        "seeds": list(config["seeds"]),
        "phase_order": phases,
        "normalization": dict(config["normalization"]),
        "ensemble": {
            "members": phases,
            "combination": "unweighted_mean",
            "allow_singletons": True,
            "tie_breakers": ["fewer_members", "configured_subset_order"],
            "selection": {"scope": "global", "split": "validation", "metric": "f1", "direction": "maximize"},
        },
        "attempts": selected,
        "analysis": {
            "mode": "selected_completed_attempts",
            "provenance": {"source_root": str(source.resolve()), "source_manifest": str(source_manifest_path.resolve()), "config": str(config["config_path"])},
            "selected_seeds": list(config["seeds"]),
            "selected_phases": phases,
            "pair_policy": dict(config["pair"]),
            "executed_phases": ["normalize", "metrics", "summary"],
            "ensemble_executed": False,
        },
        "metadata": {"analysis_only": True, "source_manifest": str(source_manifest_path.resolve())},
        "audit": [],
        "surplus": [],
    }


def run_selected_analysis(config_path: str | Path) -> Path:
    """Run normalize, metrics, and summary against an isolated derived root."""
    config = _selected_analysis_config(config_path)
    manifest = _build_selected_analysis_manifest(config)
    output = Path(config["output"])
    output.mkdir(parents=True)
    _atomic_json(output / "experiment_manifest.json", manifest)
    normalize(output)
    metrics(output)
    summary(output)
    return output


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
            # Combined artifacts can contain rows from multiple splits. Each
            # split has its own mapping (and potentially colliding spectrum or
            # molecule IDs), so partition before canonicalization for every
            # artifact profile, not only reverse-ablation classifiers.
            if split_name == "combined":
                split_col = _find_col(raw.columns, ("split", "dataset", "subset"))
                if split_col is not None:
                    split_values = raw.get_column(split_col).unique(maintain_order=True).to_list()
                    if any(not isinstance(value, str) or not value for value in split_values):
                        raise ValueError(
                            f"Prediction artifact has invalid split values={split_values!r}; "
                            f"columns={raw.columns!r}."
                        )
                    for split_value in split_values:
                        annotation = (
                            _annotation_path(root, record, split_value)
                            if _requires_annotation_mapping(raw)
                            else None
                        )
                        frames.append(_canonicalize(
                            raw.filter(pl.col(split_col) == split_value),
                            int(record["seed"]), str(record["phase"]),
                            annotation_path=annotation, split_hint=split_value,
                        ))
                    continue
            split_hint = None if split_name == "combined" else split_name
            annotation = (
                _annotation_path(root, record, split_hint or "test")
                if _requires_annotation_mapping(raw)
                else None
            )
            frames.append(_canonicalize(
                raw, int(record["seed"]), str(record["phase"]),
                annotation_path=annotation, split_hint=split_hint,
            ))
    if not frames: raise ValueError(f"Manifest {root/'experiment_manifest.json'} has no completed predictive artifacts.")
    all_rows = pl.concat(frames, how="vertical_relaxed")
    normalization = manifest.get("normalization", {})
    if not isinstance(normalization, Mapping):
        raise ValueError(f"Manifest normalization policy must be a mapping, got {normalization!r}.")
    strategy = normalization.get("threshold_strategy", "validation_fbeta")
    if strategy != "validation_fbeta":
        raise ValueError(f"Unsupported normalization threshold strategy={strategy!r}; expected 'validation_fbeta'.")
    if "fbeta_beta" not in normalization:
        raise ValueError("Normalization policy is missing required normalization.fbeta_beta; expected exactly 1.0 (validation_macro_f1_v1).")
    beta = float(normalization["fbeta_beta"])
    if beta != 1.0:
        raise ValueError(f"Unsupported normalization.fbeta_beta={beta!r}; expected exactly 1.0 (validation_macro_f1_v1).")
    threshold_scope = normalization.get("threshold_scope", "global")
    if threshold_scope not in {"global", "per_class"}:
        raise ValueError(f"Unsupported normalization.threshold_scope={threshold_scope!r}; expected 'global' or 'per_class'.")
    threshold_records: list[dict[str, Any]] = []
    calibrated_parts: list[pl.DataFrame] = []
    for (seed, method), group in all_rows.group_by(["seed", "method"], maintain_order=True):
        validation = group.filter((pl.col("split").is_in(["validation", "val"])) & pl.col("valid"))
        if validation.is_empty():
            raise ValueError(f"Cannot calibrate seed={seed}, method={method}: validation has zero valid validation cell rows.")
        if threshold_scope == "global":
            calibrations = {"__global__": calibrate_threshold(
                validation.get_column("label").to_numpy(), validation.get_column("score").to_numpy(),
                validation.get_column("valid").to_numpy(), beta=beta,
            )}
        else:
            calibrations = {}
            for class_name, class_validation in validation.group_by("class", maintain_order=True):
                calibrations[str(class_name)] = calibrate_threshold(
                    class_validation.get_column("label").to_numpy(), class_validation.get_column("score").to_numpy(),
                    class_validation.get_column("valid").to_numpy(), beta=beta,
                )
        threshold_records.append({"seed": int(seed), "method": str(method), "scope": threshold_scope, "thresholds": {key: value for key, value in calibrations.items()}})
        if threshold_scope == "global":
            calibrated_parts.append(group.with_columns((pl.col("score") >= calibrations["__global__"]["threshold"]).alias("prediction")))
        else:
            thresholds = pl.DataFrame({"class": list(calibrations), "_threshold": [item["threshold"] for item in calibrations.values()]})
            calibrated_parts.append(group.join(thresholds, on="class", how="left").with_columns((pl.col("score") >= pl.col("_threshold")).alias("prediction")).drop("_threshold"))
    all_rows = pl.concat(calibrated_parts, how="vertical_relaxed")
    for seed in all_rows.get_column("seed").unique().to_list(): _atomic_frame(out / f"seed_{seed}" / "predictions.parquet", all_rows.filter(pl.col("seed") == seed))
    _atomic_json(out / "thresholds.json", {"strategy": strategy, "beta": beta, "policy_id": "validation_macro_f1_v1", "scope": threshold_scope, "records": threshold_records})
    _atomic_json(out / "metadata.json", {"columns": all_rows.columns, "threshold_strategy": strategy, "threshold_scope": threshold_scope, "fbeta_beta": beta, "policy_id": "validation_macro_f1_v1", "molecule_pooling": "mean", "thresholds": "thresholds.json"})
    _analysis_event(root, "normalize", out); return out

def _rates(rows: pl.DataFrame) -> dict[str, float | None]:
    rows = rows.filter(pl.col("valid"))
    if rows.is_empty():
        return {"precision": None, "recall": None, "f1": None, "pr_auc": None, "n": 0}
    y = rows["label"].to_numpy().astype(bool)
    p = rows["prediction"].to_numpy().astype(bool)
    tp = int(np.sum(y & p)); fp = int(np.sum(~y & p)); fn = int(np.sum(y & ~p))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    # A zero F1 is defined when both rates are defined as zero.  Retain null
    # only when no valid rows exist or either rate has an undefined denominator.
    f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else (0.0 if precision == 0.0 and recall == 0.0 else None)
    if "score" not in rows.columns or int(y.sum()) == 0:
        pr_auc = None
    else:
        scores = rows["score"].to_numpy().astype(float)
        if not np.isfinite(scores).all():
            pr_auc = None
        else:
            pr_auc_value = float(average_precision_score(y.astype(np.int8), scores))
            pr_auc = pr_auc_value if np.isfinite(pr_auc_value) else None
    return {"precision": precision, "recall": recall, "f1": f1, "pr_auc": pr_auc, "n": int(len(y))}


def _validated_split_provenance(root: Path, record: Mapping[str, Any]) -> tuple[Path, dict[str, Any]] | None:
    """Validate the split contract captured by a prediction artifact."""
    split_dir = _captured_split_dir(root, record)
    if split_dir is not None:
        config_path = _configs_used_path(record)
        if config_path is None:
            raise ValueError(f"Captured split directory {split_dir} has no configs_used.json for {record!r}.")
        try:
            captured = json.loads(config_path.read_text())
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Captured prediction provenance at {config_path} is unreadable or invalid JSON: {exc}.") from exc
        if not isinstance(captured, Mapping):
            raise ValueError(f"Captured prediction provenance at {config_path} must be a JSON mapping, got {captured!r}.")
        payload = read_and_validate(split_dir)
        expected_fields = {
            "split_manifest_schema": payload["schema"],
            "split_publication_id": payload["publication_id"],
            "split_manifest_id": payload["manifest_id"],
            "split_assignment_digest": payload["assignment_digest"],
        }
        missing = sorted(field for field in expected_fields if field not in captured)
        if missing:
            raise ValueError(
                f"Captured prediction provenance at {config_path} is incomplete; missing={missing!r}, "
                f"required split identity fields={sorted(expected_fields)!r}."
            )
        mismatches = {
            field: {"captured": captured[field], "validated": expected}
            for field, expected in expected_fields.items()
            if captured[field] != expected
        }
        if mismatches:
            raise ValueError(
                f"Captured prediction provenance at {config_path} disagrees with validated split manifest "
                f"{split_dir / 'split_manifest.json'}: {mismatches!r}."
            )
        return split_dir, payload

    reverse_source = _reverse_provenance_source(root, record)
    reverse_payload = _reverse_provenance_payload(root, record)
    reverse_paths = _reverse_provenance_paths(root, record)
    if reverse_source is not None and reverse_payload is not None:
        captured = reverse_payload.get("split_manifest")
        if not isinstance(captured, Mapping):
            raise ValueError(
                f"Reverse-ablation provenance at {reverse_source} is missing its training-time split_manifest; "
                "the currently valid split manifest cannot establish the training split identity."
            )
        identity_fields = (
            "schema", "publication_id", "manifest_id", "molecule_key",
            "class_order_digest", "annotation_width", "assignment_digest",
        )
        missing = [field for field in identity_fields if field not in captured]
        if missing:
            raise ValueError(
                f"Reverse-ablation provenance at {reverse_source} has incomplete training-time split_manifest; "
                f"missing={missing!r}, captured={captured!r}."
            )
        for raw in reverse_paths:
            candidate = Path(raw)
            candidate = candidate if candidate.is_absolute() else root / candidate
            if candidate.is_dir() and (candidate / "split_manifest.json").is_file():
                current = read_and_validate(candidate)
                mismatches = {
                    field: {"captured": captured[field], "current": current[field]}
                    for field in identity_fields
                    if captured[field] != current[field]
                }
                if mismatches:
                    raise ValueError(
                        f"Reverse-ablation training-time split identity at {reverse_source} disagrees with "
                        f"the current validated split manifest {candidate / 'split_manifest.json'}: "
                        f"mismatches={mismatches!r}."
                    )
                return candidate, current
        raise ValueError(
            f"Reverse-ablation provenance at {reverse_source} does not identify a current split manifest; "
            f"resolved_paths={reverse_paths!r}, captured_split_manifest={captured!r}."
        )
    return None


def _class_sizes_from_authoritative_splits(
    root: Path, manifest: Mapping[str, Any]
) -> pl.DataFrame:
    """Count every unique positive molecule from validated split annotations.

    Primary-class strata in ``subset_counts`` are intentionally not used: a
    multi-label molecule belongs to every positive flat class, not only its
    lowest-index primary class.
    """
    attempts = manifest.get("attempts")
    if not isinstance(attempts, Mapping) or not attempts:
        raise ValueError("Cannot publish class sizes without completed attempts carrying captured split provenance.")
    records = _normalization_records(manifest, root)
    if not records:
        completed = manifest.get("attempts")
        records = [record for record in completed.values() if isinstance(record, Mapping) and record.get("status") == "completed"] if isinstance(completed, Mapping) else []
    sources: dict[Path, dict[str, Any]] = {}
    for record in records:
        provenance = _validated_split_provenance(root, record)
        if provenance is None:
            raise ValueError(
                "Cannot publish class sizes: prediction attempt lacks validated captured split provenance; "
                f"record={record!r}. Normalized prediction rows are split subsets and cannot define total class populations."
            )
        split_dir, payload = provenance
        sources[split_dir] = payload
    if not sources:
        raise ValueError("Cannot publish class sizes: no validated captured split provenance was found.")

    per_source: list[tuple[Path, pl.DataFrame]] = []
    for split_dir, payload in sources.items():
        molecule_key = payload["molecule_key"]
        classes = payload["flat_classes"]
        if classes != list(FLAT_CLASSES):
            raise ValueError(
                f"Validated split manifest at {split_dir / 'split_manifest.json'} has flat_classes={classes!r}, "
                f"expected active FLAT_CLASSES={list(FLAT_CLASSES)!r}."
            )
        paths = [split_dir / f"{name}_base.parquet" for name in ("train", "val", "test")]
        frames = []
        for path in paths:
            schema = pl.scan_parquet(path).collect_schema()
            required = {molecule_key, "universal_all_classes"}
            missing = sorted(required - set(schema.names()))
            if missing:
                raise ValueError(
                    f"Authoritative split annotation {path} is missing required columns={missing!r}; "
                    f"available={schema.names()!r}, molecule_key={molecule_key!r}."
                )
            annotation_dtype = schema["universal_all_classes"]
            if not isinstance(annotation_dtype, pl.Array) or annotation_dtype.shape != (len(classes),):
                raise ValueError(
                    f"Authoritative split annotation {path} has universal_all_classes dtype={annotation_dtype!r}; "
                    f"expected fixed Array with shape={(len(classes),)}."
                )
            grouped = pl.scan_parquet(path).select([molecule_key, "universal_all_classes"]).group_by(molecule_key).agg(
                [pl.col("universal_all_classes").arr.get(index).max().alias(f"_class_{index}") for index in range(len(classes))]
            ).collect(engine="streaming")
            frames.append(grouped)
        molecules = pl.concat(frames, how="vertical_relaxed")
        if molecules[molecule_key].n_unique() != molecules.height:
            raise ValueError(
                f"Validated split files under {split_dir} contain duplicate molecule groups after aggregation; "
                f"rows={molecules.height}, unique_{molecule_key}={molecules[molecule_key].n_unique()}."
            )
        values = molecules.select([f"_class_{index}" for index in range(len(classes))]).to_numpy()
        numeric = np.asarray(values, dtype=float)
        if not np.isfinite(numeric).all() or (numeric < 0).any() or (numeric > 1).any():
            sample = molecules.head(3).to_dicts()
            raise ValueError(
                f"Authoritative split annotations under {split_dir} contain invalid class values; "
                f"expected finite values in [0, 1], sample={sample!r}."
            )
        counts = (numeric > 0.5).sum(axis=0).astype(np.int64)
        per_source.append((split_dir, pl.DataFrame({"class": classes, "class_size": counts})))

    reference_path, reference = per_source[0]
    for source, current in per_source[1:]:
        if current.to_dicts() != reference.to_dicts():
            raise ValueError(
                "Captured split provenance produced inconsistent total class populations; "
                f"reference={reference_path}: {reference.to_dicts()!r}, source={source}: {current.to_dicts()!r}."
            )
    return reference.sort("class")


def _publish_class_sizes(
    root: Path, manifest: Mapping[str, Any], frames: Mapping[int, pl.DataFrame], output: Path
) -> pl.DataFrame:
    """Publish class totals from captured split provenance, not prediction subsets."""
    result = _class_sizes_from_authoritative_splits(root, manifest)
    _atomic_frame(output / "class_sizes.parquet", result)
    _atomic_json(output / "class_sizes.json", result.to_dicts())
    return result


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
    _publish_class_sizes(root, manifest, frames, out)
    global_frame = pl.DataFrame(global_rows).sort(["method", "split", "seed"])
    class_frame = pl.DataFrame(class_rows).sort(["method", "split", "class", "seed"])
    _atomic_frame(out / "global_metrics.parquet", global_frame)
    _atomic_frame(out / "per_class_metrics.parquet", class_frame)
    _atomic_json(out / "metadata.json", {"threshold_strategy":"validation_fbeta","threshold_source":"../normalized/thresholds.json","metrics":["precision","recall","f1","pr_auc"],"pr_auc":"average_precision_score from valid continuous score values; null with no valid rows, no positive labels, or non-finite scores","zero_denominator":{"precision_or_recall":"null when its denominator is zero","f1_when_both_rates_defined_zero":0.0,"f1_when_either_rate_undefined":None},"class_macro":"unweighted","global":"recomputed from rows"})
    _analysis_event(root, "metrics", out); return out

def _rank_values(values: np.ndarray) -> np.ndarray:
    """Average ranks, including ties, without requiring scipy."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def _correlations(size: list[float], score: list[float]) -> tuple[float | None, float | None]:
    if len(size) < 2:
        return None, None
    x = np.asarray(size, dtype=float)
    y = np.asarray(score, dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return None, None
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None, None
    pearson = float(np.corrcoef(x, y)[0, 1])
    xr, yr = _rank_values(x), _rank_values(y)
    spearman = float(np.corrcoef(xr, yr)[0, 1])
    return pearson, spearman


def _class_size_analysis(
    out: Path, class_sizes: pl.DataFrame, per_class_summary: pl.DataFrame
) -> None:
    """Publish class-size performance tables, correlations, report, and plot."""
    known_sizes = {row["class"]: int(row["class_size"]) for row in class_sizes.to_dicts()}
    aliases = []
    aliases_by_canonical: dict[str, list[str]] = {}
    for class_name in per_class_summary.get_column("class").unique().to_list():
        if class_name not in known_sizes:
            canonical = re.sub(r"_(\d+)_(\d+)$", r"_\1,\2", str(class_name))
            if canonical in known_sizes:
                aliases.append({"class": class_name, "class_size": known_sizes[canonical]})
                aliases_by_canonical.setdefault(canonical, []).append(str(class_name))
    join_sizes = class_sizes if not aliases else pl.concat([class_sizes, pl.DataFrame(aliases)], how="vertical")
    performance = (
        per_class_summary.join(join_sizes, on="class", how="left")
        .select(["method", "split", "class", "class_size", "precision_mean", "precision_std", "recall_mean", "recall_std", "f1_mean", "f1_std", "seed_count"])
        .sort(["split", "method", "class_size", "class"])
    )
    missing_sizes = performance.filter(pl.col("class_size").is_null())
    if not missing_sizes.is_empty():
        raise ValueError(
            "Per-class F1 summary contains classes absent from class_sizes.parquet; "
            f"sample={missing_sizes.select(["method", "split", "class"]).head(3).to_dicts()!r}."
        )
    _atomic_frame(out / "class_size_f1_summary.parquet", performance)
    _atomic_json(out / "class_size_f1_summary.json", performance.to_dicts())

    correlations: list[dict[str, Any]] = []
    for (method, split), rows in performance.group_by(["method", "split"], maintain_order=True):
        usable = rows.filter(pl.col("f1_mean").is_not_null())
        sizes = [int(value) for value in usable.get_column("class_size").to_list()]
        scores = [float(value) for value in usable.get_column("f1_mean").to_list()]
        pearson, spearman = _correlations(sizes, scores)

        # Log-size correlations intentionally exclude zero-sized classes: log(0)
        # is undefined, and adding an offset would change the requested measure.
        log_usable = usable.filter(pl.col("class_size") > 0)
        log_sizes = [float(np.log(int(value))) for value in log_usable.get_column("class_size").to_list()]
        log_scores = [float(value) for value in log_usable.get_column("f1_mean").to_list()]
        log_pearson, log_spearman = _correlations(log_sizes, log_scores)
        correlations.append({
            "method": method,
            "split": split,
            "class_count": len(scores),
            "pearson": pearson,
            "spearman": spearman,
            "log_class_size_class_count": len(log_scores),
            "log_class_size_pearson": log_pearson,
            "log_class_size_spearman": log_spearman,
        })
    correlation_frame = pl.DataFrame(
        correlations,
        schema={
            "method": pl.String,
            "split": pl.String,
            "class_count": pl.Int64,
            "pearson": pl.Float64,
            "spearman": pl.Float64,
            "log_class_size_class_count": pl.Int64,
            "log_class_size_pearson": pl.Float64,
            "log_class_size_spearman": pl.Float64,
        },
    ).sort(["split", "method"])
    _atomic_frame(out / "class_size_f1_correlations.parquet", correlation_frame)
    _atomic_json(out / "class_size_f1_correlations.json", correlation_frame.to_dicts())

    plot_source = (
        performance.filter(pl.col("f1_mean").is_not_null())
        .group_by(["method", "split", "class_size"])
        .agg(pl.col("f1_mean").mean().alias("mean_f1"), pl.len().alias("class_count"))
        .sort(["split", "method", "class_size"])
    )
    _atomic_frame(out / "class_size_f1_plot_source.parquet", plot_source)
    _atomic_json(out / "class_size_f1_plot_source.json", plot_source.to_dicts())

    methods = sorted(str(value) for value in performance.get_column("method").unique().to_list())
    splits = sorted(str(value) for value in performance.get_column("split").unique().to_list())
    lines = ["# Class size versus F1", "", "Class size is the number of distinct molecules positive for each flat class in the validated, captured split annotation vectors across train, validation, and test.", ""]
    if not splits:
        lines.append("No per-class F1 rows were published.")
    for split in splits:
        lines.extend([f"## Split: {split}", "", "| Class | Size | " + " | ".join(f"{method} mean_f1 ± std_f1" for method in methods) + " |", "|---|---:|" + "---:|" * len(methods)])
        split_rows = performance.filter(pl.col("split") == split).to_dicts()
        by_method_class = {(row["method"], row["class"]): row for row in split_rows}
        for canonical_name, class_size in class_sizes.iter_rows():
            # Prediction artifacts may spell a class with underscores where the
            # authoritative flat-class list uses a comma (for example
            # benzodiazepine_1_4 versus benzodiazepine_1,4).  Use the alias in
            # the report when it is the spelling carrying the metric, rather
            # than publishing a misleading row of dashes for the canonical name.
            candidate_names = [*aliases_by_canonical.get(canonical_name, []), canonical_name]
            display_name = next(
                (name for name in candidate_names if any((method, name) in by_method_class for method in methods)),
                canonical_name,
            )
            cells = []
            for method in methods:
                row = next((by_method_class.get((method, name)) for name in candidate_names if (method, name) in by_method_class), None)
                if row is None or row["f1_mean"] is None:
                    cells.append("—")
                else:
                    std = "—" if row["f1_std"] is None else f"{float(row['f1_std']):.6g}"
                    cells.append(f"{float(row['f1_mean']):.6g} ± {std}")
            escaped = str(display_name).replace("|", "\\|")
            lines.append(f"| {escaped} | {int(class_size)} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend([
        "## Correlations",
        "",
        "Raw size includes zero-sized classes. Log-size correlations use natural log(class size) and exclude zero-sized classes and null F1 values.",
        "",
        "| Split | Model | Raw classes used | Raw Pearson | Raw Spearman | Log-size classes used | Log-size Pearson | Log-size Spearman |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in correlation_frame.to_dicts():
        pearson = "undefined" if row["pearson"] is None else f"{float(row['pearson']):.6g}"
        spearman = "undefined" if row["spearman"] is None else f"{float(row['spearman']):.6g}"
        log_pearson = "undefined" if row["log_class_size_pearson"] is None else f"{float(row['log_class_size_pearson']):.6g}"
        log_spearman = "undefined" if row["log_class_size_spearman"] is None else f"{float(row['log_class_size_spearman']):.6g}"
        lines.append(
            f"| {row['split']} | {row['method']} | {row['class_count']} | {pearson} | {spearman} | "
            f"{row['log_class_size_class_count']} | {log_pearson} | {log_spearman} |"
        )
    _atomic_text(out / "class_size_f1_report.md", "\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(max(1, len(splits)), 1, figsize=(9, 4 * max(1, len(splits))), squeeze=False)
    axes_flat = axes[:, 0]
    for index, split in enumerate(splits):
        axis = axes_flat[index]
        split_source = plot_source.filter(pl.col("split") == split)
        for method in methods:
            rows = split_source.filter(pl.col("method") == method)
            if not rows.is_empty():
                axis.plot(rows.get_column("class_size").to_list(), rows.get_column("mean_f1").to_list(), marker="o", label=method)
        axis.set_title(split); axis.set_xlabel("Class size (positive molecules)"); axis.set_ylabel("Mean F1"); axis.grid(True, alpha=0.3)
        if axis.lines: axis.legend()
    if not splits:
        axes_flat[0].set_title("No per-class F1 rows")
        axes_flat[0].set_xlabel("Class size (positive molecules)"); axes_flat[0].set_ylabel("Mean F1")
    figure.tight_layout()
    _atomic_plot(out / "class_size_f1.png", figure)
    plt.close(figure)
    _class_size_pr_auc_analysis(out, class_sizes, per_class_summary)


def _class_size_pr_auc_analysis(
    out: Path, class_sizes: pl.DataFrame, per_class_summary: pl.DataFrame
) -> None:
    """Publish the PR-AUC counterpart to the backward-compatible F1 report."""
    known_sizes = {row["class"]: int(row["class_size"]) for row in class_sizes.to_dicts()}
    aliases: list[dict[str, Any]] = []
    aliases_by_canonical: dict[str, list[str]] = {}
    for class_name in per_class_summary.get_column("class").unique().to_list():
        if class_name not in known_sizes:
            canonical = re.sub(r"_(\d+)_(\d+)$", r"_\1,\2", str(class_name))
            if canonical in known_sizes:
                aliases.append({"class": class_name, "class_size": known_sizes[canonical]})
                aliases_by_canonical.setdefault(canonical, []).append(str(class_name))
    join_sizes = class_sizes if not aliases else pl.concat([class_sizes, pl.DataFrame(aliases)], how="vertical")
    source = per_class_summary
    if "pr_auc_mean" not in source.columns:
        source = source.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("pr_auc_mean"),
            pl.lit(None, dtype=pl.Float64).alias("pr_auc_std"),
        )
    performance = (
        source.join(join_sizes, on="class", how="left")
        .select(["method", "split", "class", "class_size", "pr_auc_mean", "pr_auc_std", "seed_count"])
        .sort(["split", "method", "class_size", "class"])
    )
    missing_sizes = performance.filter(pl.col("class_size").is_null())
    if not missing_sizes.is_empty():
        raise ValueError(
            "Per-class PR-AUC summary contains classes absent from class_sizes.parquet; "
            f"sample={missing_sizes.select(["method", "split", "class"]).head(3).to_dicts()!r}."
        )
    _atomic_frame(out / "class_size_pr_auc_summary.parquet", performance)
    _atomic_json(out / "class_size_pr_auc_summary.json", performance.to_dicts())

    correlations: list[dict[str, Any]] = []
    for (method, split), rows in performance.group_by(["method", "split"], maintain_order=True):
        usable = rows.filter(pl.col("pr_auc_mean").is_not_null())
        sizes = [int(value) for value in usable.get_column("class_size").to_list()]
        scores = [float(value) for value in usable.get_column("pr_auc_mean").to_list()]
        pearson, spearman = _correlations(sizes, scores)
        log_usable = usable.filter(pl.col("class_size") > 0)
        log_sizes = [float(np.log(int(value))) for value in log_usable.get_column("class_size").to_list()]
        log_scores = [float(value) for value in log_usable.get_column("pr_auc_mean").to_list()]
        log_pearson, log_spearman = _correlations(log_sizes, log_scores)
        correlations.append({
            "method": method, "split": split, "class_count": len(scores),
            "pearson": pearson, "spearman": spearman,
            "log_class_size_class_count": len(log_scores),
            "log_class_size_pearson": log_pearson,
            "log_class_size_spearman": log_spearman,
        })
    correlation_frame = pl.DataFrame(
        correlations,
        schema={
            "method": pl.String, "split": pl.String, "class_count": pl.Int64,
            "pearson": pl.Float64, "spearman": pl.Float64,
            "log_class_size_class_count": pl.Int64,
            "log_class_size_pearson": pl.Float64,
            "log_class_size_spearman": pl.Float64,
        },
    ).sort(["split", "method"])
    _atomic_frame(out / "class_size_pr_auc_correlations.parquet", correlation_frame)
    _atomic_json(out / "class_size_pr_auc_correlations.json", correlation_frame.to_dicts())

    plot_source = (
        performance.filter(pl.col("pr_auc_mean").is_not_null())
        .group_by(["method", "split", "class_size"])
        .agg(pl.col("pr_auc_mean").mean().alias("mean_pr_auc"), pl.len().alias("class_count"))
        .sort(["split", "method", "class_size"])
    )
    _atomic_frame(out / "class_size_pr_auc_plot_source.parquet", plot_source)
    _atomic_json(out / "class_size_pr_auc_plot_source.json", plot_source.to_dicts())

    methods = sorted(str(value) for value in performance.get_column("method").unique().to_list())
    splits = sorted(str(value) for value in performance.get_column("split").unique().to_list())
    lines = ["# Class size versus PR-AUC", "", "Class size is the number of distinct molecules positive for each flat class in the validated, captured split annotation vectors across train, validation, and test.", ""]
    if not splits:
        lines.append("No per-class PR-AUC rows were published.")
    for split in splits:
        lines.extend([f"## Split: {split}", "", "| Class | Size | " + " | ".join(f"{method} mean_pr_auc ± std_pr_auc" for method in methods) + " |", "|---|---:|" + "---:|" * len(methods)])
        by_method_class = {(row["method"], row["class"]): row for row in performance.filter(pl.col("split") == split).to_dicts()}
        for canonical_name, class_size in class_sizes.iter_rows():
            candidate_names = [*aliases_by_canonical.get(canonical_name, []), canonical_name]
            display_name = next((name for name in candidate_names if any((method, name) in by_method_class for method in methods)), canonical_name)
            cells = []
            for method in methods:
                row = next((by_method_class.get((method, name)) for name in candidate_names if (method, name) in by_method_class), None)
                if row is None or row["pr_auc_mean"] is None:
                    cells.append("—")
                else:
                    std = "—" if row["pr_auc_std"] is None else f"{float(row['pr_auc_std']):.6g}"
                    cells.append(f"{float(row['pr_auc_mean']):.6g} ± {std}")
            lines.append(f"| {str(display_name).replace('|', '\\\\|')} | {int(class_size)} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend([
        "## Correlations", "", "Raw size includes zero-sized classes. Log-size correlations use natural log(class size) and exclude zero-sized classes and null PR-AUC values.", "",
        "| Split | Model | Raw classes used | Raw Pearson | Raw Spearman | Log-size classes used | Log-size Pearson | Log-size Spearman |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in correlation_frame.to_dicts():
        fmt = lambda value: "undefined" if value is None else f"{float(value):.6g}"
        lines.append(f"| {row['split']} | {row['method']} | {row['class_count']} | {fmt(row['pearson'])} | {fmt(row['spearman'])} | {row['log_class_size_class_count']} | {fmt(row['log_class_size_pearson'])} | {fmt(row['log_class_size_spearman'])} |")
    _atomic_text(out / "class_size_pr_auc_report.md", "\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(max(1, len(splits)), 1, figsize=(9, 4 * max(1, len(splits))), squeeze=False)
    axes_flat = axes[:, 0]
    for index, split in enumerate(splits):
        axis = axes_flat[index]
        split_source = plot_source.filter(pl.col("split") == split)
        for method in methods:
            rows = split_source.filter(pl.col("method") == method)
            if not rows.is_empty():
                axis.plot(rows.get_column("class_size").to_list(), rows.get_column("mean_pr_auc").to_list(), marker="o", label=method)
        axis.set_title(split); axis.set_xlabel("Class size (positive molecules)"); axis.set_ylabel("Mean PR-AUC"); axis.grid(True, alpha=0.3)
        if axis.lines: axis.legend()
    if not splits:
        axes_flat[0].set_title("No per-class PR-AUC rows")
        axes_flat[0].set_xlabel("Class size (positive molecules)"); axes_flat[0].set_ylabel("Mean PR-AUC")
    figure.tight_layout()
    _atomic_plot(out / "class_size_pr_auc.png", figure)
    plt.close(figure)


def _pairwise_f1_report(global_metrics: pl.DataFrame) -> str:
    """Summarize paired global-F1 differences and wins for each method pair."""
    key_counts = (
        global_metrics.group_by(["seed", "method", "split"])
        .len()
        .filter(pl.col("len") > 1)
    )
    if not key_counts.is_empty():
        raise ValueError(
            "Pairwise F1 analysis requires one global metric row per seed/method/split; "
            f"duplicate keys={key_counts.to_dicts()!r}."
        )

    methods = sorted(global_metrics.get_column("method").unique().to_list())
    pairs: list[pl.DataFrame] = []
    for method_a, method_b in itertools.combinations(methods, 2):
        left = global_metrics.filter(pl.col("method") == method_a).select(
            ["seed", "split", pl.col("f1").alias("f1_a")]
        )
        right = global_metrics.filter(pl.col("method") == method_b).select(
            ["seed", "split", pl.col("f1").alias("f1_b")]
        )
        matched = (
            left.join(right, on=["seed", "split"], how="inner")
            .filter(pl.col("f1_a").is_not_null() & pl.col("f1_b").is_not_null())
            .with_columns((pl.col("f1_a") - pl.col("f1_b")).alias("delta_f1"))
            .select(["split", pl.lit(method_a).alias("method_a"), pl.lit(method_b).alias("method_b"), "delta_f1"])
        )
        if not matched.is_empty():
            pairs.append(matched)

    columns = [
        "split", "method_a", "method_b", "mean_delta_f1", "sd_delta_f1",
        "method_a_wins", "method_b_wins", "ties", "seed_count",
    ]
    if pairs:
        differences = pl.concat(pairs).group_by(["split", "method_a", "method_b"]).agg(
            pl.col("delta_f1").mean().alias("mean_delta_f1"),
            pl.col("delta_f1").std(ddof=1).alias("sd_delta_f1"),
            (pl.col("delta_f1") > 0).sum().alias("method_a_wins"),
            (pl.col("delta_f1") < 0).sum().alias("method_b_wins"),
            (pl.col("delta_f1") == 0).sum().alias("ties"),
            pl.len().alias("seed_count"),
        ).select(columns).sort(["split", "method_a", "method_b"])
    else:
        differences = pl.DataFrame({
            "split": pl.Series([], dtype=global_metrics.schema["split"]),
            "method_a": pl.Series([], dtype=global_metrics.schema["method"]),
            "method_b": pl.Series([], dtype=global_metrics.schema["method"]),
            "mean_delta_f1": pl.Series([], dtype=pl.Float64),
            "sd_delta_f1": pl.Series([], dtype=pl.Float64),
            "method_a_wins": pl.Series([], dtype=pl.UInt32),
            "method_b_wins": pl.Series([], dtype=pl.UInt32),
            "ties": pl.Series([], dtype=pl.UInt32),
            "seed_count": pl.Series([], dtype=pl.UInt32),
        })

    def ascii_value(value: object) -> str:
        return str(value).encode("ascii", "backslashreplace").decode("ascii")

    rows = []
    for row in differences.to_dicts():
        sd = "NA" if row["sd_delta_f1"] is None else f"{float(row['sd_delta_f1']):.6g}"
        rows.append([
            ascii_value(row["split"]),
            ascii_value(row["method_a"]),
            ascii_value(row["method_b"]),
            f"{float(row['mean_delta_f1']):.6g}",
            sd,
            str(row["method_a_wins"]),
            str(row["method_b_wins"]),
            str(row["ties"]),
            str(row["seed_count"]),
        ])
    headers = columns
    widths = [max([len(header), *(len(row[index]) for row in rows)]) for index, header in enumerate(headers)]
    lines = [
        "Pairwise global F1 differences (delta = F1(method_a) - F1(method_b), matched within the same seed)",
        "",
        " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)),
        "-+-".join("-" * width for width in widths),
    ]
    lines.extend(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) for row in rows)
    return "\n".join(lines) + "\n"


def _pairwise_metric_report(global_metrics: pl.DataFrame, metric: str, label: str) -> str:
    """Render paired global differences for a score-based metric."""
    required = {"seed", "method", "split", metric}
    missing = sorted(required - set(global_metrics.columns))
    if missing:
        raise ValueError(f"Pairwise {label} analysis is missing required columns {missing!r}; got={global_metrics.columns!r}.")
    key_counts = global_metrics.group_by(["seed", "method", "split"]).len().filter(pl.col("len") > 1)
    if not key_counts.is_empty():
        raise ValueError(f"Pairwise {label} analysis requires one global metric row per seed/method/split; duplicate keys={key_counts.to_dicts()!r}.")
    methods = sorted(global_metrics.get_column("method").unique().to_list())
    pairs = []
    for method_a, method_b in itertools.combinations(methods, 2):
        left = global_metrics.filter(pl.col("method") == method_a).select(["seed", "split", pl.col(metric).alias("metric_a")])
        right = global_metrics.filter(pl.col("method") == method_b).select(["seed", "split", pl.col(metric).alias("metric_b")])
        matched = left.join(right, on=["seed", "split"], how="inner").filter(pl.col("metric_a").is_not_null() & pl.col("metric_b").is_not_null()).with_columns((pl.col("metric_a") - pl.col("metric_b")).alias("delta"))
        if not matched.is_empty():
            pairs.append(matched.select(["split", pl.lit(method_a).alias("method_a"), pl.lit(method_b).alias("method_b"), "delta"]))
    columns = ["split", "method_a", "method_b", f"mean_delta_{metric}", f"sd_delta_{metric}", "method_a_wins", "method_b_wins", "ties", "seed_count"]
    if pairs:
        differences = pl.concat(pairs).group_by(["split", "method_a", "method_b"]).agg(pl.col("delta").mean().alias(f"mean_delta_{metric}"), pl.col("delta").std(ddof=1).alias(f"sd_delta_{metric}"), (pl.col("delta") > 0).sum().alias("method_a_wins"), (pl.col("delta") < 0).sum().alias("method_b_wins"), (pl.col("delta") == 0).sum().alias("ties"), pl.len().alias("seed_count")).select(columns).sort(["split", "method_a", "method_b"])
    else:
        differences = pl.DataFrame({"split": pl.Series([], dtype=global_metrics.schema["split"]), "method_a": pl.Series([], dtype=global_metrics.schema["method"]), "method_b": pl.Series([], dtype=global_metrics.schema["method"]), f"mean_delta_{metric}": pl.Series([], dtype=pl.Float64), f"sd_delta_{metric}": pl.Series([], dtype=pl.Float64), "method_a_wins": pl.Series([], dtype=pl.UInt32), "method_b_wins": pl.Series([], dtype=pl.UInt32), "ties": pl.Series([], dtype=pl.UInt32), "seed_count": pl.Series([], dtype=pl.UInt32)})
    rows = []
    for row in differences.to_dicts():
        rows.append([str(row["split"]), str(row["method_a"]), str(row["method_b"]), f"{float(row[f'mean_delta_{metric}']):.6g}", "NA" if row[f"sd_delta_{metric}"] is None else f"{float(row[f'sd_delta_{metric}']):.6g}", str(row["method_a_wins"]), str(row["method_b_wins"]), str(row["ties"]), str(row["seed_count"])])
    widths = [max([len(header), *(len(row[index]) for row in rows)]) for index, header in enumerate(columns)]
    lines = [f"Pairwise global {label} differences (delta = {label}(method_a) - {label}(method_b), matched within the same seed)", "", " | ".join(header.ljust(widths[index]) for index, header in enumerate(columns)), "-+-".join("-" * width for width in widths)]
    lines.extend(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) for row in rows)
    return "\n".join(lines) + "\n"


def _paired_mlp_class_report(
    out: Path, class_sizes: pl.DataFrame, per_class_metrics: pl.DataFrame,
    policy: Mapping[str, Any] | None = None,
) -> None:
    """Publish exact seed/split/class paired F1 and PR-AUC differences.

    ``policy`` is required for config-driven analysis and deliberately avoids
    the legacy finetuned/from-scratch names.  The legacy output remains for
    direct analysis of historical roots without a pair policy.
    """
    configured = policy is not None
    if configured:
        if set(policy) != {"method_a", "method_b"}:
            raise ValueError(f"Configured pair policy must contain method_a and method_b, got {policy!r}.")
        method_a, method_b = policy["method_a"], policy["method_b"]
        if not isinstance(method_a, str) or not isinstance(method_b, str) or not method_a or not method_b or method_a == method_b:
            raise ValueError(f"Configured pair policy methods must be distinct non-empty strings, got {policy!r}.")
        stem = "paired_per_class_difference"
        title = f"Paired {method_a} versus {method_b}"
    else:
        method_a, method_b = "mlp_finetune_encoder", "mlp_from_scratch"
        stem = "paired_mlp_finetune_encoder_vs_from_scratch_per_class"
        title = "Paired MLP finetuned encoder versus from scratch"
    metric_fields = ("f1", "pr_auc")
    win_a = "method_a_wins" if configured else "finetuned_wins"
    win_b = "method_b_wins" if configured else "from_scratch_wins"
    output_columns = ["split", "class", "class_size"] + [
        field for metric in metric_fields for field in (
            f"mean_delta_{metric}", f"sd_delta_{metric}", f"{win_a}_{metric}",
            f"{win_b}_{metric}", f"ties_{metric}", f"seed_count_{metric}",
        )
    ]
    output_schema = {"split": pl.String, "class": pl.String, "class_size": pl.Int64,
                     **{field: (pl.Float64 if field.startswith(("mean_", "sd_")) else pl.UInt32) for field in output_columns[3:]}}
    empty = pl.DataFrame({column: pl.Series([], dtype=output_schema[column]) for column in output_columns})
    available = set(per_class_metrics.get_column("method").unique().to_list())
    if not {method_a, method_b}.issubset(available):
        if configured:
            raise ValueError(f"Configured paired analysis methods are missing per-class metrics: pair={(method_a, method_b)!r}, available={sorted(available)!r}.")
        for suffix in ("parquet", "json", "md"):
            path = out / f"{stem}.{suffix}"
            if suffix == "parquet": _atomic_frame(path, empty)
            elif suffix == "json": _atomic_json(path, [])
            else: _atomic_text(path, f"# {title}\n\nNo complete named-method pairs were available.\n")
        return
    key_columns = ["seed", "split", "class"]
    duplicate = per_class_metrics.group_by(key_columns + ["method"]).len().filter(pl.col("len") > 1)
    if not duplicate.is_empty():
        raise ValueError(f"Targeted paired analysis requires one row per seed/split/class/method; duplicate keys={duplicate.to_dicts()!r}.")
    indexed = {(int(row["seed"]), str(row["split"]), str(row["class"]), str(row["method"])): row for row in per_class_metrics.to_dicts()}
    pair_keys = sorted({key[:3] for key in indexed if key[3] == method_a} & {key[:3] for key in indexed if key[3] == method_b}, key=lambda key: (key[1], key[2], key[0]))
    known_sizes = {str(row["class"]): int(row["class_size"]) for row in class_sizes.to_dicts()}
    for class_name in {key[2] for key in pair_keys}:
        if class_name not in known_sizes:
            canonical = re.sub(r"_(\d+)_(\d+)$", r"_\1,\2", class_name)
            if canonical in known_sizes: known_sizes[class_name] = known_sizes[canonical]
            else: raise ValueError(f"Targeted paired class is absent from class_sizes.parquet; class={class_name!r}, available_sample={sorted(known_sizes)[:3]!r}.")
    records = []
    for seed, split, class_name in pair_keys:
        left, right = indexed[(seed, split, class_name, method_a)], indexed[(seed, split, class_name, method_b)]
        record = {"split": split, "class": class_name, "class_size": known_sizes[class_name]}
        for metric in metric_fields:
            left_value, right_value = left.get(metric), right.get(metric)
            record[f"__delta_{metric}"] = [] if left_value is None or right_value is None else [float(left_value) - float(right_value)]
        records.append(record)
    rows = []
    for (split, class_name), group in itertools.groupby(records, key=lambda row: (row["split"], row["class"])):
        grouped = list(group); row = {"split": split, "class": class_name, "class_size": grouped[0]["class_size"]}
        for metric in metric_fields:
            deltas = [value for item in grouped for value in item[f"__delta_{metric}"]]
            row[f"mean_delta_{metric}"] = float(np.mean(deltas)) if deltas else None
            row[f"sd_delta_{metric}"] = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None
            row[f"{win_a}_{metric}"] = sum(value > 0 for value in deltas)
            row[f"{win_b}_{metric}"] = sum(value < 0 for value in deltas)
            row[f"ties_{metric}"] = sum(value == 0 for value in deltas)
            row[f"seed_count_{metric}"] = len(deltas)
        rows.append(row)
    result = pl.DataFrame(rows, schema=output_schema).select(output_columns).sort(["split", "class"])
    _atomic_frame(out / f"{stem}.parquet", result)
    _atomic_json(out / f"{stem}.json", result.to_dicts())
    lines = [f"# {title}", "", f"Delta is {method_a} minus {method_b}, paired by exact seed, split, and class. F1 and PR-AUC independently exclude null metric values.", ""]
    headers = ["Split", "Class", "Size"] + [f"Mean Δ {metric.upper()} | SD | {method_a} wins | {method_b} wins | Ties | N" for metric in metric_fields]
    lines.extend(["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"])
    for row in result.to_dicts():
        fmt = lambda value: "NA" if value is None else f"{float(value):.6g}"
        values = [row["split"], row["class"], str(row["class_size"])]
        for metric in metric_fields:
            values.extend([fmt(row[f"mean_delta_{metric}"]), fmt(row[f"sd_delta_{metric}"]), str(row[f"{win_a}_{metric}"]), str(row[f"{win_b}_{metric}"]), str(row[f"ties_{metric}"]), str(row[f"seed_count_{metric}"])])
        lines.append("| " + " | ".join(values) + " |")
    _atomic_text(out / f"{stem}.md", "\n".join(lines) + "\n")


def summary(root: str | Path, output: str | Path | None = None) -> Path:
    root=Path(root); source=root / "analysis" / "metrics"; out=Path(output) if output else root / "analysis" / "summary"; global_df=pl.read_parquet(source / "global_metrics.parquet"); class_df=pl.read_parquet(source / "per_class_metrics.parquet")
    manifest_path = root / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    if "pr_auc" not in global_df.columns:
        global_df = global_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("pr_auc"))
    if "pr_auc" not in class_df.columns:
        class_df = class_df.with_columns(pl.lit(None, dtype=pl.Float64).alias("pr_auc"))
    def aggregate(frame: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
        if "pr_auc" not in frame.columns:
            frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("pr_auc"))
        metrics = ("precision", "recall", "f1", "pr_auc")
        return frame.group_by(keys).agg([pl.col(x).mean().alias(f"{x}_mean") for x in metrics]+[pl.col(x).std(ddof=1).alias(f"{x}_std") for x in metrics]+[pl.len().alias("seed_count")])
    global_summary = aggregate(global_df,["method","split"]).sort(["split", "method"])
    per_class_summary = aggregate(class_df,["method","split","class"]).sort(["split", "method", "class"])
    _atomic_frame(out / "global_summary.parquet", global_summary)
    _atomic_frame(out / "per_class_summary.parquet", per_class_summary)
    _atomic_json(out / "global_summary.json", global_summary.to_dicts())
    _atomic_json(out / "per_class_summary.json", per_class_summary.to_dicts())
    _atomic_text(out / "pairwise_f1_differences.txt", _pairwise_f1_report(global_df))
    _atomic_text(out / "pairwise_pr_auc_differences.txt", _pairwise_metric_report(global_df, "pr_auc", "PR-AUC"))
    class_size_path = source / "class_sizes.parquet"
    if not class_size_path.is_file():
        raise FileNotFoundError(
            f"Summary requires the metrics class-size artifact at {class_size_path}; run the metrics phase first."
        )
    class_sizes = pl.read_parquet(class_size_path).sort("class")
    _class_size_analysis(out, class_sizes, per_class_summary)
    analysis_policy = manifest.get("analysis", {}).get("pair_policy") if isinstance(manifest.get("analysis"), Mapping) else None
    _paired_mlp_class_report(out, class_sizes, class_df, analysis_policy)
    _analysis_event(root, "summary", out); return out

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
            f"Ensemble analysis is disabled for {root / 'experiment_manifest.json'}: "
            "configure ensemble.members with a non-empty phase list to run ensemble()."
        )
    if not isinstance(configured, Mapping):
        raise ValueError(f"Manifest ensemble configuration must be a mapping, got {configured!r}.")
    members = configured.get("members")
    if members is None:
        raise ValueError(f"Ensemble analysis is disabled for {root / 'experiment_manifest.json'}: ensemble.members is null; configure a non-empty phase list to run ensemble().")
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
        raise ValueError(f"No configured seeds found for multi-seed analysis under {root!s}; normalized seeds={sorted(frames)!r}.")
    return seeds


def _canonicalize_ensemble_keys(frame: pl.DataFrame) -> pl.DataFrame:
    """Canonicalize known cross-member key aliases before ensemble alignment."""
    return frame.with_columns(
        pl.when(pl.col("split") == "val")
        .then(pl.lit("validation"))
        .otherwise(pl.col("split"))
        .alias("split"),
        pl.when(pl.col("class") == "benzodiazepine_1_4")
        .then(pl.lit("benzodiazepine_1,4"))
        .otherwise(pl.col("class"))
        .alias("class"),
    )


def _available_ensemble_splits(frames: Mapping[int, pl.DataFrame], seeds: tuple[int, ...]) -> tuple[str, ...]:
    """Derive the split contract from the canonicalized normalized inputs."""
    names = {
        str(split)
        for seed in seeds
        for split in frames[seed].get_column("split").unique().to_list()
    }
    if not names:
        raise ValueError(f"Configured normalized seeds have no split rows: seeds={list(seeds)!r}.")
    priority = {"validation": 0, "train": 1, "test": 2}
    return tuple(sorted(names, key=lambda name: (priority.get(name, 3), name)))


def _wide_column(prefix: str, index: int) -> str:
    return f"{prefix}_{index}"


def _ensemble_wide_rows(frame: pl.DataFrame, methods: tuple[str, ...]) -> pl.DataFrame:
    """Group normalized rows once, retaining one score/contract set per member."""
    keys = ["seed", "split", "base_inchikey", "class"]
    aggregations: list[pl.Expr] = []
    for index, method in enumerate(methods):
        member = pl.col("method") == method
        aggregations.extend(
            [
                pl.col("score").filter(member).mean().alias(_wide_column("score", index)),
                pl.col("score").filter(member).len().alias(_wide_column("count", index)),
                pl.col("label").filter(member).n_unique().alias(_wide_column("label_count", index)),
                pl.col("label").filter(member).first().alias(_wide_column("label", index)),
                pl.col("valid").filter(member).n_unique().alias(_wide_column("valid_count", index)),
                pl.col("valid").filter(member).first().alias(_wide_column("valid", index)),
            ]
        )
    return frame.group_by(keys).agg(aggregations)


def _wide_subset_rows(wide: pl.DataFrame, subset: tuple[str, ...], methods: tuple[str, ...], seed: int) -> pl.DataFrame:
    """Derive one subset from the single grouped representation and validate it."""
    indexes = [methods.index(method) for method in subset]
    count_columns = [_wide_column("count", index) for index in indexes]
    label_count_columns = [_wide_column("label_count", index) for index in indexes]
    valid_count_columns = [_wide_column("valid_count", index) for index in indexes]
    present = pl.sum_horizontal([pl.col(column) for column in count_columns]) > 0
    invalid = present & pl.any_horizontal(
        [
            pl.col(column) != 1
            for column in count_columns + label_count_columns + valid_count_columns
        ]
    )
    bad = wide.filter(invalid)
    if not bad.is_empty():
        raise ValueError(
            f"Ensemble subset {subset!r} has missing/duplicate rows or invalid labels/masks for seed={seed}; "
            f"expected one row per member and valid label/mask, sample={bad.head(3).to_dicts()!r}."
        )
    aligned = wide.filter(pl.all_horizontal([pl.col(column) == 1 for column in count_columns + label_count_columns + valid_count_columns]))
    label_columns = [_wide_column("label", index) for index in indexes]
    valid_columns = [_wide_column("valid", index) for index in indexes]
    aligned = aligned.with_columns(
        pl.concat_list([pl.col(column) for column in label_columns]).list.n_unique().alias("_label_count"),
        pl.concat_list([pl.col(column) for column in valid_columns]).list.n_unique().alias("_valid_count"),
    )
    conflicts = aligned.filter((pl.col("_label_count") != 1) | (pl.col("_valid_count") != 1))
    if not conflicts.is_empty():
        raise ValueError(
            f"Ensemble subset {subset!r} has conflicting labels or masks for seed={seed}; "
            f"sample={conflicts.head(3).to_dicts()!r}."
        )
    score_columns = [_wide_column("score", index) for index in indexes]
    return aligned.select(
        ["seed", "split", "base_inchikey", "class"]
        + [
            (pl.sum_horizontal([pl.col(column) for column in score_columns]) / len(score_columns)).alias("score"),
            pl.col(label_columns[0]).alias("label"),
            pl.col(valid_columns[0]).alias("valid"),
        ]
    ).with_columns((pl.col("score") >= 0.5).alias("prediction"))


def _validate_ensemble_validation_coverage(
    wide_frames: Mapping[int, pl.DataFrame], subsets: Iterable[tuple[str, ...]],
    seeds: tuple[int, ...], selection_split: str, methods: tuple[str, ...]
) -> None:
    """Require every configured subset/member to have aligned selection rows per seed."""
    diagnostics: list[dict[str, Any]] = []
    for subset in subsets:
        subset_name = "+".join(subset)
        for seed in seeds:
            wide = wide_frames.get(seed)
            if wide is None:
                diagnostics.append({"seed": seed, "subset": subset_name, "members": list(subset), "reason": "normalized seed is missing"})
                continue
            selection = wide.filter(pl.col("split") == selection_split)
            member_columns = {
                member: _wide_column("count", methods.index(member))
                for member in subset
            }
            if selection.is_empty():
                diagnostics.append(
                    {
                        "seed": seed,
                        "subset": subset_name,
                        "members": list(subset),
                        "reason": f"no {selection_split} rows for subset",
                    }
                )
                continue
            missing_members = [
                member
                for member, count_column in member_columns.items()
                if selection.filter(pl.col(count_column) > 0).is_empty()
            ]
            if missing_members:
                diagnostics.extend(
                    {
                        "seed": seed,
                        "subset": subset_name,
                        "member": member,
                        "reason": f"no {selection_split} rows for member",
                    }
                    for member in missing_members
                )
                continue
            try:
                subset_selection = _wide_subset_rows(selection, subset, methods, seed)
            except ValueError as exc:
                diagnostics.append({"seed": seed, "subset": subset_name, "members": list(subset), "reason": str(exc)})
                continue
            if subset_selection.is_empty():
                diagnostics.append({"seed": seed, "subset": subset_name, "members": list(subset), "reason": f"no {selection_split} rows for subset"})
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
    frames={int(x.parent.name.split("_")[1]):_canonicalize_ensemble_keys(pl.read_parquet(x)) for x in files}
    available=set().union(*(set(x.get_column("method").unique().to_list()) for x in frames.values())) if frames else set()
    if not available: raise ValueError(f"No normalized methods under {norm}.")
    manifest = json.loads((root / "experiment_manifest.json").read_text())
    methods, allow_singletons, tie_breakers, selection_split = _ensemble_settings(root, manifest, available)
    minimum_size = 1 if allow_singletons else 2
    subsets=[s for n in range(minimum_size,len(methods)+1) for s in itertools.combinations(methods,n)]
    if not subsets:
        raise ValueError(f"Ensemble configuration produced no subsets: members={methods!r}, allow_singletons={allow_singletons!r}.")
    configured_seeds = _configured_seeds(manifest, root, frames)
    wide_frames = {
        seed: _ensemble_wide_rows(frames[seed], methods)
        for seed in configured_seeds
    }
    _validate_ensemble_validation_coverage(
        wide_frames, subsets, configured_seeds, selection_split, methods
    )
    available_splits = _available_ensemble_splits(frames, configured_seeds)
    normalization = manifest.get("normalization")
    if not isinstance(normalization, Mapping) or "fbeta_beta" not in normalization:
        raise ValueError("Ensemble manifest is missing required normalization.fbeta_beta; expected exactly 1.0 (validation_macro_f1_v1).")
    threshold_beta = float(normalization["fbeta_beta"])
    if threshold_beta != 1.0:
        raise ValueError(f"Ensemble cannot consume fbeta_beta={threshold_beta!r}; expected exactly 1.0 (validation_macro_f1_v1).")
    per_seed=[]
    threshold_records: list[dict[str, Any]] = []
    for subset in subsets:
        subset_name = "+".join(subset)
        for seed in configured_seeds:
            grouped = _wide_subset_rows(wide_frames[seed], subset, methods, seed)
            validation_rows = grouped.filter((pl.col("split") == selection_split) & pl.col("valid"))
            calibration = calibrate_threshold(
                validation_rows.get_column("label").to_numpy(),
                validation_rows.get_column("score").to_numpy(),
                validation_rows.get_column("valid").to_numpy(),
                beta=threshold_beta,
                class_ids=validation_rows.get_column("class").to_numpy(),
            )
            calibration.update({"seed": int(seed), "subset": subset_name, "source": "averaged member scores on validation molecule/class rows"})
            threshold_records.append(calibration)
            threshold = calibration["threshold"]
            for split in available_splits:
                rows = grouped.filter(pl.col("split") == split)
                if not rows.is_empty():
                    rows = rows.with_columns((pl.col("score") >= threshold).alias("prediction"))
                    per_seed.append({"subset":subset_name,"seed":seed,"split":split,**_rates(rows)})
    per_seed_frame = pl.DataFrame(per_seed)
    validation = per_seed_frame.filter(pl.col("split") == selection_split)
    if validation.is_empty(): raise ValueError("No validation rows available for ensemble selection.")
    # ``itertools.combinations`` preserves the configured member order.  The
    # configured tie policy, rather than lexical discovery, decides ties.
    scores=validation.group_by("subset", maintain_order=True).agg(pl.col("f1").mean().alias("f1_mean"),pl.col("precision").mean().alias("precision_mean"),pl.col("recall").mean().alias("recall_mean"),pl.len().alias("seed_count"))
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
    selection_metric = "f1"
    selected = max(scores.to_dicts(), key=selection_key)
    selected_name = str(selected["subset"])
    selected_thresholds = [record for record in threshold_records if record["subset"] == selected_name]
    # Remove publications from the former per-seed/per-class ensemble format
    # before writing this run's reports.  In particular, cleanup must precede
    # selection.json: that file is now a required publication containing the
    # selected subset's per-seed threshold references.
    for artifact in (
        "validation_per_seed.parquet", "validation_per_seed.json",
        "validation_per_class_per_seed.parquet", "validation_per_class_per_seed.json",
        "validation_summary.parquet", "validation_summary.json",
        "selection.json", "thresholds.json",
        "test_selected_per_seed.parquet", "test_selected_per_seed.json",
    ):
        (out / artifact).unlink(missing_ok=True)
    _atomic_json(out / "thresholds.json", {
        "strategy": "validation_macro_f1", "beta": threshold_beta,
        "scope": "per_seed_subset", "records": threshold_records,
    })

    # Aggregate every configured subset and every split independently.  Keep
    # the ordering stable even though Polars group-by order is not guaranteed.
    global_summary=[]
    for subset in subsets:
        subset_name = "+".join(subset)
        for split in available_splits:
            rows = per_seed_frame.filter(
                (pl.col("subset") == subset_name) & (pl.col("split") == split)
            )
            if rows.is_empty():
                continue
            aggregate = rows.select(
                [pl.col(metric).mean().alias(f"{metric}_mean") for metric in ("precision", "recall", "f1")]
                + [pl.col(metric).std(ddof=1).alias(f"{metric}_std") for metric in ("precision", "recall", "f1")]
                + [pl.len().alias("seed_count")]
            ).to_dicts()[0]
            global_summary.append({"subset":subset_name,"split":split,**aggregate})
    _atomic_json(out / "global_summary.json", global_summary)

    summary_by_subset_split = {
        (row["subset"], row["split"]): row for row in global_summary
    }
    options = []
    for subset in subsets:
        subset_name = "+".join(subset)
        selection_row = summary_by_subset_split[(subset_name, selection_split)]
        test_row = summary_by_subset_split.get((subset_name, "test"))
        options.append({
            "subset": subset_name,
            "selected": subset_name == selected_name,
            "selection": {
                "split": selection_split,
                "metric": selection_metric,
                **{
                    key: value for key, value in selection_row.items()
                    if key not in {"subset", "split"}
                },
            },
            # Validation-only collections are valid ensemble inputs.  Keep the
            # option published and make the unavailable test report explicit;
            # when test rows exist this retains the existing object unchanged.
            "test": None if test_row is None else {
                "split": "test",
                "metric": selection_metric,
                **{
                    key: value for key, value in test_row.items()
                    if key not in {"subset", "split"}
                },
            },
        })
    _atomic_json(out / "selection.json", {
        "split": selection_split, "metric": selection_metric, "selected_subset": selected_name,
        "selection_summary": selected, "thresholds": selected_thresholds,
        "threshold_calibration": {
            "strategy": "validation_macro_f1",
            "beta": threshold_beta,
            "split": selection_split,
            "selection_metric": selection_metric,
            "semantics": "thresholds maximize unweighted fixed-class validation macro-F1; subset selection uses validation mean F1",
        },
        "options": options,
    })
    _analysis_event(root, "ensemble", out); return out

def main(argv=None):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config")
    mode.add_argument("--root")
    parser.add_argument("--phase", choices=("normalize", "metrics", "summary", "ensemble"))
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if args.config:
        if args.phase is not None or args.output is not None:
            parser.error("--config cannot be combined with --phase or --output; the analysis config owns the isolated output and phases.")
        run_selected_analysis(args.config)
    else:
        if args.phase is None:
            parser.error("--root requires --phase")
        {"normalize": normalize, "metrics": metrics, "summary": summary, "ensemble": ensemble}[args.phase](args.root, args.output)
    return 0
if __name__ == "__main__": raise SystemExit(main())
