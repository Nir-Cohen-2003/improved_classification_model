"""Independent normalization, metric, summary, and ensemble publications."""
from __future__ import annotations
import argparse, itertools, json, math, os, re, tempfile, warnings
from pathlib import Path
from typing import Any, Collection, Iterable, Mapping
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
        # Keep the expansion in Polars.  The row/class ordering columns retain
        # the old row-major order, which is useful to reducers with stable ties,
        # but are removed before the normalized artifact is published.
        row_order = "__multiple_seeds_row_order"
        while row_order in cols:
            row_order = f"_{row_order}"
        class_order = "__multiple_seeds_class_order"
        while class_order in cols or class_order == row_order:
            class_order = f"_{class_order}"
        source = frame.lazy().with_row_index(row_order)
        projections: list[pl.LazyFrame] = []
        for class_index, (cls_name, score_name) in enumerate(score_by_class.items()):
            target_name = next(
                (x for x in (f"target_{cls_name}", f"label_{cls_name}") if x in cols),
                label_col,
            )
            valid_name = next(
                (
                    f"{prefix}_{cls_name}"
                    for prefix in ("valid", "possible_target", "mask", "in_bounds")
                    if f"{prefix}_{cls_name}" in cols
                ),
                valid_col,
            )
            projections.append(
                source.select(
                    [
                        (pl.col(split_col) if split_col else pl.lit(split_hint or "test")).alias("split"),
                        pl.col(identity).alias(identity),
                        pl.lit(cls_name).alias("class"),
                        pl.col(score_name).alias("score"),
                        (pl.col(target_name) if target_name else pl.lit(None)).alias("label"),
                        (pl.col(valid_name) if valid_name else pl.lit(True)).alias("valid"),
                        pl.col(row_order),
                        pl.lit(class_index).alias(class_order),
                    ]
                )
            )
        frame = (
            pl.concat(projections, how="vertical_relaxed")
            .sort([row_order, class_order])
            .collect()
        )
        missing_labels = frame.filter(pl.col("label").is_null())
        if not missing_labels.is_empty():
            missing_class = missing_labels.get_column("class").item(0)
            raise ValueError(f"Wide prediction lacks target_ label for class {missing_class!r}; columns={cols!r}.")
        frame = frame.drop([row_order, class_order])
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
    """Return the already validated predictive attempts for a publication."""
    attempts = manifest.get("attempts", {})
    if not isinstance(attempts, Mapping):
        raise ValueError(f"Manifest attempts must be a mapping, got {attempts!r}.")
    records: list[Mapping[str, Any]] = []
    for record in attempts.values():
        if not isinstance(record, Mapping) or record.get("status") != "completed":
            continue
        version = Path(str(record.get("version_path", "")))
        if not version.is_dir():
            continue
        profile = record.get("artifact_profile", "default")
        if profile not in _SUPPORTED_PREDICTIVE_PROFILES:
            continue
        if not validate_attempt(record):
            raise ValueError(f"Completed predictive attempt failed validation: {record!r}.")
        records.append(record)
    return records


def _path_overlap(left: Path, right: Path) -> bool:
    left, right = left.expanduser().resolve(), right.expanduser().resolve()
    return left == right or left in right.parents or right in left.parents


def _source_name(value: str) -> bool:
    return bool(value) and value not in {".", ".."} and not Path(value).is_absolute() and "/" not in value and "\\" not in value


def _ensemble_source_name(value: str) -> bool:
    """Accept an explicit aggregate-root sentinel without weakening child lookup."""
    return value == "." or _source_name(value)


def _is_generated_aggregate_output(source: Path, root: Path) -> bool:
    """Recognize an analyzer-created aggregate, without relying on its name."""
    analysis_manifest_path = source / "analysis_manifest.json"
    if not analysis_manifest_path.is_file():
        return False
    try:
        analysis_manifest = json.loads(analysis_manifest_path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(analysis_manifest, Mapping):
        return False
    aggregate_root = analysis_manifest.get("root")
    if not isinstance(aggregate_root, str) or not aggregate_root:
        return False
    return Path(aggregate_root).expanduser().resolve() == root


def _root_analysis_only_reason(source: Path) -> str | None:
    """Return a reason when an explicitly marked root is an analysis output.

    Aggregate-root selection is different from child discovery: an
    ``analysis_only`` marker is authoritative regardless of which aggregate
    appears in ``source_manifest``.
    """
    for manifest_name in ("experiment_manifest.json", "analysis_manifest.json"):
        manifest_path = source / manifest_name
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, Mapping):
            continue
        metadata = manifest.get("metadata")
        if manifest.get("analysis_only") is True or (
            isinstance(metadata, Mapping) and metadata.get("analysis_only") is True
        ):
            return f"analysis-only metadata declares analysis_only=true in {manifest_path}"
    return None


def _analysis_only_exclusion_reason(source: Path, root: Path) -> str | None:
    """Return a reason only for an analysis-only manifest tied to this root.

    The flag alone is insufficient: an analysis manifest from another
    aggregate must remain eligible for normal discovery.
    """
    manifest_path = source / "experiment_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, Mapping):
        return None
    metadata = manifest.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    analysis_only = manifest.get("analysis_only") is True or metadata.get("analysis_only") is True
    source_manifest = metadata.get("source_manifest", manifest.get("source_manifest"))
    if not analysis_only or not isinstance(source_manifest, str) or not source_manifest:
        return None
    source_path = Path(source_manifest).expanduser()
    if not source_path.is_absolute():
        source_path = (Path.cwd() / source_path).resolve()
    else:
        source_path = source_path.resolve()
    expected = (root / "experiment_manifest.json").resolve()
    if source_path != expected:
        return None
    return f"analysis-only manifest tied to aggregate root via source_manifest={source_path}"


def _skip_reason_category(reason: str) -> str:
    """Reduce detailed diagnostics to a stable warning category."""
    text = str(reason)
    if "unreadable attempt marker" in text:
        return "unreadable attempt marker"
    if "invalid attempt marker" in text:
        return "invalid attempt marker"
    if "phase/seed does not match" in text:
        return "attempt marker identity mismatch"
    if "invalid version_path" in text:
        return "invalid version path"
    if "outside manifest inventory" in text:
        return "outside manifest inventory"
    if "multiple completed attempts" in text or "conflicting artifacts" in text:
        return "conflicting duplicate identity"
    if "not a mapping" in text:
        return "malformed attempt entry"
    if "invalid manifest seed" in text or "manifest seeds entry" in text:
        return "invalid seed"
    if "validate_attempt" in text or "attempt validation" in text:
        return "invalid attempt artifact"
    return text.split(":", 1)[0].strip() or "invalid source"


def _warn_grouped_skips(diagnostics: Iterable[Mapping[str, Any]]) -> None:
    grouped: dict[str, dict[str, int]] = {}
    for diagnostic in diagnostics:
        source = str(diagnostic.get("source", "<unknown>"))
        category = _skip_reason_category(str(diagnostic.get("reason", "invalid source")))
        source_counts = grouped.setdefault(source, {})
        source_counts[category] = source_counts.get(category, 0) + 1
    for source in sorted(grouped):
        counts = ", ".join(
            f"{category}={count}" for category, count in sorted(grouped[source].items())
        )
        warnings.warn(
            f"Skipping invalid analysis records/source: source={source}, {counts}. "
            "Detailed diagnostics are persisted in the output manifests.",
            UserWarning,
        )


def _validate_manifest_marker_identity(
    manifest_path: Path,
    version: Path,
    phase: Any,
    seed: int,
) -> None:
    marker_path = version / "experiment_attempt.json"
    try:
        marker = json.loads(marker_path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "Manifest-selected artifact has an unreadable attempt marker: "
            f"manifest_path={manifest_path}, version_path={version}, marker_path={marker_path}, "
            f"manifest phase={phase!r}, seed={seed!r}, error={exc}."
        ) from exc
    if not isinstance(marker, Mapping):
        raise ValueError(
            "Manifest-selected artifact has an invalid attempt marker: "
            f"manifest_path={manifest_path}, version_path={version}, marker_path={marker_path}, "
            f"manifest phase={phase!r}, seed={seed!r}, marker={marker!r}."
        )
    marker_phase = marker.get("phase")
    has_seed = "seed" in marker
    has_random_seed = "random_seed" in marker
    for field in ("seed", "random_seed"):
        if field in marker and (type(marker[field]) is not int):
            raise ValueError(
                "Manifest-selected artifact has an invalid attempt marker seed field: "
                f"manifest_path={manifest_path}, version_path={version}, marker_path={marker_path}, "
                f"field={field!r}, value={marker[field]!r}; expected a non-boolean int."
            )
    if has_seed and has_random_seed and marker["seed"] != marker["random_seed"]:
        raise ValueError(
            "Manifest-selected artifact has conflicting attempt marker seed fields: "
            f"manifest_path={manifest_path}, version_path={version}, marker_path={marker_path}, "
            f"manifest phase={phase!r}, seed={seed!r}, marker phase={marker_phase!r}, "
            f"marker seed={marker['seed']!r}, marker random_seed={marker['random_seed']!r}."
        )
    marker_seed = marker["seed"] if has_seed else marker.get("random_seed")
    if marker_phase != phase or type(marker_seed) is not type(seed) or marker_seed != seed:
        raise ValueError(
            "Manifest-selected artifact phase/seed does not match its attempt marker: "
            f"manifest_path={manifest_path}, version_path={version}, marker_path={marker_path}, "
            f"manifest phase={phase!r}, seed={seed!r}, "
            f"marker phase={marker_phase!r}, seed={marker_seed!r}."
        )


def _read_manifest_source(
    source: Path,
    name: str,
    manifest_path: Path,
    *,
    qualify_phase: bool,
    skip_invalid_records: bool = False,
    selected_phases: Collection[str] | None = None,
) -> dict[str, Any]:
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Source {source} has unreadable experiment_manifest.json: {exc}.") from exc
    if not isinstance(manifest, Mapping):
        raise ValueError(f"Source manifest {manifest_path} must be a mapping, got {manifest!r}.")
    seeds = manifest.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError(f"Source manifest {manifest_path} must declare a non-empty seeds list, got {seeds!r}.")
    attempts = manifest.get("attempts")
    if not isinstance(attempts, Mapping):
        raise ValueError(f"Source manifest {manifest_path} must contain attempts mapping, got {attempts!r}.")
    selected = []
    skipped = []
    selected_phase_set = None if selected_phases is None else set(selected_phases)

    def skip_record(
        phase: Any,
        seed: Any,
        record: Mapping[str, Any],
        reason: str,
        *,
        attempt_key: Any = None,
    ) -> None:
        diagnostic = {
            "source": str(source.resolve()),
            "manifest_path": str(manifest_path.resolve()),
            "attempt_key": attempt_key,
            "phase": phase,
            "seed": seed,
            "version_path": str(record.get("version_path", "")),
            "reason": reason,
        }
        skipped.append(diagnostic)

    # A malformed attempt entry must not disappear silently during automatic
    # discovery.  Explicit source selection remains fail-fast so a requested
    # source cannot be mistaken for a complete inventory.
    for attempt_key, candidate in attempts.items():
        if isinstance(candidate, Mapping):
            continue
        # A non-mapping entry has no phase identity, so it cannot be proven to
        # be outside an explicitly selected root model. Keep the existing
        # strict failure instead of silently hiding arbitrary corruption.
        reason = (
            "attempts entry is not a mapping: "
            f"attempt_key={attempt_key!r}, type={type(candidate).__name__}, "
            f"value_summary={repr(candidate)[:200]!r}, manifest_path={manifest_path}"
        )
        if not skip_invalid_records:
            raise ValueError(f"Source {source}: {reason}.")
        skip_record(None, None, {}, reason, attempt_key=attempt_key)

    valid_seeds: list[int] = []
    for index, seed in enumerate(seeds):
        if type(seed) is not int:
            reason = (
                "manifest seeds entry is invalid: "
                f"index={index}, expected a non-boolean int, got {seed!r}"
            )
            if not skip_invalid_records:
                raise ValueError(f"Source {source}, manifest_path={manifest_path}: {reason}.")
            skip_record(None, seed, {}, reason)
            continue
        if seed not in valid_seeds:
            valid_seeds.append(seed)

    if "phase_order" not in manifest:
        # Older manifests did not persist phase_order; in that format the
        # completed predictive records are the phase inventory.
        phases = [
            record.get("phase")
            for record in attempts.values()
            if isinstance(record, Mapping)
            and (selected_phase_set is None or record.get("phase") in selected_phase_set)
            and record.get("status") == "completed"
            and record.get("artifact_profile", "default") in _SUPPORTED_PREDICTIVE_PROFILES
        ]
    else:
        phases = manifest["phase_order"]
        if not isinstance(phases, list):
            raise ValueError(f"Source manifest {manifest_path} phase_order must be a list, got {phases!r}.")
        if selected_phase_set is not None:
            phases = [phase for phase in phases if phase in selected_phase_set]
            # A root manifest can lag behind its attempts inventory while a
            # run is still publishing.  Explicit root selection identifies
            # the requested phase, so retain that exact identity; unrelated
            # phase entries remain filtered out before artifact validation.
            phases = list(dict.fromkeys([*phases, *selected_phase_set]))

    # Inventory every completed predictive record first.  Iterating only over
    # phase_order/seeds would silently discard records added to a manifest
    # without declaring them in its publication inventory.  For an explicitly
    # selected aggregate root, filter by phase *before* validating paths or
    # attempt markers: unrelated unfinished records are not selected models.
    groups: list[tuple[Any, int, list[Mapping[str, Any]]]] = []
    for candidate in attempts.values():
        if not isinstance(candidate, Mapping):
            continue
        if selected_phase_set is not None and candidate.get("phase") not in selected_phase_set:
            continue
        if candidate.get("status") != "completed" or candidate.get("artifact_profile", "default") not in _SUPPORTED_PREDICTIVE_PROFILES:
            continue
        phase = candidate.get("phase")
        seed = candidate.get("seed")
        if type(seed) is not int:
            reason = (
                "completed predictive attempt has an invalid manifest seed: "
                f"expected a non-boolean int, got {seed!r}"
            )
            if not skip_invalid_records:
                raise ValueError(f"Source {source}, phase={phase!r}, seed={seed!r}: {reason}.")
            skip_record(phase, seed, candidate, reason)
            continue
        group = next((item for item in groups if item[0] == phase and item[1] == seed), None)
        if group is None:
            groups.append((phase, seed, [candidate]))
        else:
            group[2].append(candidate)

    inventory_seeds = set(valid_seeds)
    inventory_groups: list[tuple[Any, int, list[Mapping[str, Any]]]] = []
    for phase in phases:
        for seed in valid_seeds:
            group = next((item for item in groups if item[0] == phase and item[1] == seed), None)
            if group is not None and group not in inventory_groups:
                inventory_groups.append(group)
    ordered_groups = inventory_groups + [group for group in groups if group not in inventory_groups]

    for phase, seed, candidates in ordered_groups:
        phase_declared = phase in phases
        seed_declared = seed in inventory_seeds
        if not phase_declared or not seed_declared:
            missing = []
            if not phase_declared:
                missing.append(f"phase={phase!r} is not in phase_order")
            if not seed_declared:
                missing.append(f"seed={seed!r} is not in seeds")
            reason = "completed predictive attempt is outside manifest inventory: " + "; ".join(missing)
            if len(candidates) > 1:
                reason += f"; multiple completed attempts claim the same phase/seed: count={len(candidates)}"
            if not skip_invalid_records:
                raise ValueError(f"Source {source}, phase={phase!r}, seed={seed!r}: {reason}.")
            for candidate in candidates:
                skip_record(phase, seed, candidate, reason)
            continue
        if len(candidates) > 1:
            reason = f"multiple completed attempts claim the same phase/seed: count={len(candidates)}"
            if not skip_invalid_records:
                raise ValueError(f"Source {source}, phase={phase!r}, seed={seed} has {len(candidates)} completed attempts.")
            for candidate in candidates:
                skip_record(phase, seed, candidate, reason)
            continue

        record = dict(candidates[0])
        raw_version = record.get("version_path")
        if not isinstance(raw_version, str) or not raw_version:
            reason = (
                "completed predictive attempt has an invalid version_path: "
                f"expected a non-empty string, got {raw_version!r}"
            )
            if not skip_invalid_records:
                raise ValueError(f"Source {source}, phase={phase!r}, seed={seed!r}: {reason}.")
            skip_record(phase, seed, record, reason)
            continue
        version = Path(raw_version).expanduser()
        # The runner persists paths exactly as resolved from its process
        # CWD; relative paths therefore resolve against that same CWD,
        # not against this source directory. No version directory is
        # inferred here: only manifest-declared completed attempts count.
        record["version_path"] = str(version.resolve())
        try:
            _validate_manifest_marker_identity(manifest_path, version, phase, seed)
            if not validate_attempt(record):
                raise ValueError("validate_attempt returned False")
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            if not skip_invalid_records:
                raise
            skip_record(phase, seed, record, str(exc))
            continue
        record["phase"] = f"{name}/{phase}" if qualify_phase else str(phase)
        record["source_root"] = str(source.resolve())
        record["normalization"] = dict(manifest.get("normalization", {}))
        selected.append(record)
    if selected_phase_set is not None and not skip_invalid_records:
        selected_by_phase = {
            phase: {int(record["seed"]) for record in selected if record.get("phase") == phase}
            for phase in selected_phase_set
        }
        missing = {
            phase: sorted(set(valid_seeds) - selected_by_phase[phase])
            for phase in selected_phase_set
            if set(valid_seeds) - selected_by_phase[phase]
        }
        if missing:
            raise ValueError(
                f"Source {source} has missing completed attempts for explicitly selected phases: "
                f"phase_seed_gaps={missing!r}, declared_seeds={valid_seeds!r}."
            )
    if not selected and not skip_invalid_records:
        raise ValueError(f"Source {source} has no usable completed predictive attempts.")
    observed_seeds = tuple(sorted({int(record["seed"]) for record in selected}))
    return {"name": name, "root": source, "manifest": manifest, "manifest_path": manifest_path, "records": selected, "seeds": observed_seeds, "normalization": dict(manifest.get("normalization", {})), "skipped": skipped}


def _read_source(
    root: Path,
    name: str,
    *,
    selected_phases: Collection[str] | None = None,
) -> dict[str, Any]:
    if name == ".":
        source = root
        manifest_path = source / "experiment_manifest.json"
        analysis_reason = _root_analysis_only_reason(source)
        if analysis_reason is not None:
            raise ValueError(
                f"Aggregate root source={source} is analysis-only: {analysis_reason}; "
                "select the predictive aggregate root, not its analysis output."
            )
        if not manifest_path.is_file():
            raise ValueError(f"Aggregate root source is missing its manifest: {manifest_path}.")
        kwargs = {"qualify_phase": False}
        if selected_phases is not None:
            kwargs["selected_phases"] = selected_phases
        return _read_manifest_source(source, name, manifest_path, **kwargs)
    if not _source_name(name):
        raise ValueError(f"Invalid source subdirectory name={name!r}; expected an immediate child name or '.' for the aggregate root.")
    source = root / name
    if not source.is_dir():
        raise ValueError(f"Source subdirectory {name!r} is missing or is not a directory: {source}.")
    return _read_manifest_source(source, name, source / "experiment_manifest.json", qualify_phase=True)


def _attested_path(value: Any, root: Path) -> Path | None:
    """Resolve a persisted relative path from the attested aggregate root.

    The runner may persist paths such as ``logs/multiple_seeds/seed_0/...``
    while the analyzer is invoked with an absolute root from a different CWD.
    Prefer existing paths anchored at that root (including the shared path
    prefix) and never reinterpret them using the analyzer's process CWD.
    """
    if not isinstance(value, str) or not value:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    root = root.expanduser().resolve()
    candidates = [root / path, root.parent / path]
    parts = path.parts
    root_parts = root.parts
    for prefix_length in range(min(len(parts), len(root_parts)), 0, -1):
        if tuple(root_parts[-prefix_length:]) == parts[:prefix_length]:
            candidates.append(root / Path(*parts[prefix_length:]))
            break
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    # Keep a deterministic, root-anchored path for diagnostics and failed
    # identity matches; no untrusted path is inferred from CWD.
    return (root / path).resolve()


def _canonical_journal_path(value: Any, root: Path) -> Path | None:
    return _attested_path(value, root)


def _direct_seed_shape(name: str) -> tuple[int, str] | None:
    match = re.fullmatch(r"seed_(-?\d+)_(.+)", name)
    if match is None:
        return None
    return int(match.group(1)), match.group(2)


def _tabpfn_split_set(raw_splits: Any, *, path: Path) -> set[str]:
    if not isinstance(raw_splits, list) or not raw_splits or any(not isinstance(split, str) for split in raw_splits):
        raise ValueError(
            f"TabPFN split metadata must explicitly declare a non-empty evaluated_splits list: "
            f"path={path}, evaluated_splits={raw_splits!r}"
        )
    normalized = {"validation" if split == "val" else split for split in raw_splits}
    if len(normalized) != len(raw_splits) or normalized not in ({"validation", "test"}, {"train", "validation", "test"}):
        raise ValueError(
            f"TabPFN split metadata declares unsupported or duplicate evaluated_splits: "
            f"path={path}, evaluated_splits={raw_splits!r}, normalized={sorted(normalized)!r}"
        )
    return normalized


def _tabpfn_legacy_evaluated_splits(version: Path) -> set[str]:
    """Infer split coverage for manifests written before ``evaluated_splits``.

    The captured classifier config is the only legacy policy signal.  Older
    runs without ``predict_train_split`` were not configured to skip train
    predictions, whereas an explicit false value means validation and test
    only.
    """
    config_path = version / "configs_used.json"
    if not config_path.is_file():
        return {"train", "validation", "test"}
    config = json.loads(config_path.read_text())
    if not isinstance(config, Mapping):
        raise ValueError(f"Captured config must be a JSON mapping: path={config_path}, value={config!r}")
    model = config.get("model_config")
    classifier = model.get("classifier") if isinstance(model, Mapping) else None
    if classifier is None:
        return {"train", "validation", "test"}
    if not isinstance(classifier, Mapping):
        raise ValueError(f"Captured classifier config must be a JSON mapping: path={config_path}, value={classifier!r}")
    if "predict_train_split" not in classifier:
        return {"train", "validation", "test"}
    predict_train_split = classifier["predict_train_split"]
    if type(predict_train_split) is not bool:
        raise ValueError(
            f"Captured TabPFN train-prediction policy must be boolean: "
            f"path={config_path}, predict_train_split={predict_train_split!r}"
        )
    return {"train", "validation", "test"} if predict_train_split else {"validation", "test"}


def _tabpfn_evaluated_splits(version: Path) -> set[str] | None:
    """Read the completed producer manifest's split policy.

    ``classifier_meta.json`` is model metadata, not a publication marker.  It
    may corroborate a manifest, but it must never make a partial artifact
    consumable by itself.  Manifests predating ``evaluated_splits`` use the
    captured train-prediction policy for backward compatibility.
    """
    manifest_path = version / "tabpfn_manifest.json"
    if not manifest_path.is_file():
        return None
    payload = json.loads(manifest_path.read_text())
    if not isinstance(payload, Mapping):
        raise ValueError(f"TabPFN manifest must be a JSON mapping: path={manifest_path}, value={payload!r}")
    producer_contracts = {
        ("tabpfn_independent_binary", "independent_binary"): 2,
        ("tabpfn_categorical", "categorical"): 1,
    }
    contract_key = (payload.get("schema"), payload.get("mode"))
    expected_version = producer_contracts.get(contract_key)
    required = {
        "schema": contract_key[0],
        "mode": contract_key[1],
        "version": expected_version,
        "complete": True,
        "completion": "complete",
    }
    mismatches = {
        key: {"actual": payload.get(key), "expected": expected}
        for key, expected in required.items()
        if expected is None
        or payload.get(key) != expected
        or (key == "version" and type(payload.get(key)) is not int)
        or (key == "complete" and type(payload.get(key)) is not bool)
    }
    if mismatches:
        raise ValueError(
            f"TabPFN manifest is incomplete or has invalid schema/completion metadata: "
            f"path={manifest_path}, mismatches={mismatches!r}"
        )
    evaluated_splits = (
        _tabpfn_split_set(payload["evaluated_splits"], path=manifest_path)
        if "evaluated_splits" in payload
        else _tabpfn_legacy_evaluated_splits(version)
    )

    metadata_path = version / "classifier_meta.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if not isinstance(metadata, Mapping):
            raise ValueError(f"TabPFN classifier metadata must be a JSON mapping: path={metadata_path}, value={metadata!r}")
        if metadata.get("backend") == "tabpfn" and "evaluated_splits" in metadata:
            metadata_splits = _tabpfn_split_set(metadata["evaluated_splits"], path=metadata_path)
            if "evaluated_splits" in payload and metadata_splits != evaluated_splits:
                raise ValueError(
                    f"TabPFN manifest conflicts with classifier metadata evaluated_splits: "
                    f"manifest_path={manifest_path}, manifest={sorted(evaluated_splits)!r}, "
                    f"metadata_path={metadata_path}, metadata={sorted(metadata_splits)!r}"
                )
    return evaluated_splits


def _validate_prediction_files(
    version: Path, profile: str, evaluated_splits: set[str] | None = None
) -> None:
        files = _prediction_files(version)
        tabpfn_splits = _tabpfn_evaluated_splits(version) if profile == "tabpfn" else None
        required_splits = evaluated_splits or tabpfn_splits or {"train", "validation", "test"}
        file_splits = set(files)
        if evaluated_splits is None and profile == "mlp":
            required = {"train", "validation", "test"}
            if file_splits != required:
                raise ValueError(
                    f"MLP direct artifact requires all split files: version_path={version}, "
                    f"found={sorted(files)!r}, required={sorted(required)!r}"
                )
        elif file_splits != {"combined"} and not required_splits.issubset(file_splits):
            policy = "configured evaluated_splits" if evaluated_splits is not None else (
                "explicit TabPFN evaluated_splits metadata" if profile == "tabpfn" else "all train/val/test splits"
            )
            raise ValueError(
                f"direct artifact requires one combined file or {policy}: "
                f"version_path={version}, found={sorted(files)!r}, required={sorted(required_splits)!r}"
            )
        seen_splits: set[str] = set()
        for split_name, artifact in files.items():
            expected_file_split = "validation" if split_name == "validation" else split_name
            if evaluated_splits is not None and split_name != "combined" and expected_file_split not in evaluated_splits:
                continue
            frame = _read_table(artifact)
            if frame.is_empty():
                raise ValueError(f"direct prediction artifact is empty: path={artifact}")
            split_col = _find_col(frame.columns, ("split", "dataset", "subset"))
            if split_name == "combined" and evaluated_splits is not None and split_col is not None:
                # A configured ensemble evaluates only validation/test.  Drop
                # all other combined-artifact rows before validating scores,
                # labels, masks, or identities.
                frame = frame.filter(pl.col(split_col).is_in(tuple((*required_splits, "val"))))
            identity = _find_col(frame.columns, ("base_inchikey", "mol_label", "molecule_id", "spectrum_id", "id"))
            if identity is None:
                raise ValueError(f"direct prediction artifact lacks sample identity: path={artifact}, columns={frame.columns!r}")
            score_columns = [column for column in frame.columns if re.match(r"(?:prob|score|prediction|pred)_[^ ]+", column)]
            if not score_columns:
                score_columns = [column for column in (_find_col(frame.columns, ("score", "probability", "prob", "prediction", "predicted_probability")),) if column]
            if not score_columns:
                raise ValueError(f"direct prediction artifact lacks score columns: path={artifact}, columns={frame.columns!r}")
            wide_scores = [column for column in score_columns if re.match(r"(?:prob|score|prediction|pred)_[^ ]+", column)]

            # Separate wide trainer files historically omit a split column, so
            # their filenames remain the only available declaration.  Whenever
            # a split column exists (and for every canonical-long artifact),
            # validate its values rather than trusting the filename.
            if split_col is None:
                if split_name == "combined" or not wide_scores:
                    raise ValueError(
                        f"direct canonical-long prediction artifact lacks required split column: "
                        f"path={artifact}, columns={frame.columns!r}"
                    )
                declared_splits = None
            else:
                values = frame.get_column(split_col).unique().to_list()
                normalized_values: set[str] = set()
                for value in values:
                    if not isinstance(value, str) or value not in {"train", "val", "validation", "test"}:
                        raise ValueError(
                            f"direct prediction artifact has invalid declared split values: "
                            f"path={artifact}, column={split_col!r}, splits={values!r}"
                        )
                    normalized_values.add("validation" if value == "val" else value)
                if frame.get_column(split_col).null_count():
                    raise ValueError(
                        f"direct prediction artifact has null declared split values: "
                        f"path={artifact}, column={split_col!r}, splits={values!r}"
                    )
                declared_splits = normalized_values

            expected_split = "validation" if split_name == "validation" else split_name
            if split_name == "combined":
                if declared_splits != required_splits:
                    raise ValueError(
                        f"combined direct prediction artifact lacks the explicitly required split coverage: "
                        f"path={artifact}, splits={sorted(declared_splits or set())!r}, "
                        f"required={sorted(required_splits)!r}"
                    )
                seen_splits.update(declared_splits)
            elif declared_splits is None:
                seen_splits.add(expected_split)
            elif declared_splits != {expected_split}:
                raise ValueError(
                    f"direct prediction artifact split values disagree with its split file: "
                    f"path={artifact}, expected={expected_split!r}, splits={sorted(declared_splits)!r}"
                )
            else:
                seen_splits.update(declared_splits)

            for score_column in score_columns:
                if frame.schema[score_column] not in (pl.Float32, pl.Float64, pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64):
                    raise ValueError(f"direct prediction score column is non-numeric: path={artifact}, column={score_column!r}, dtype={frame.schema[score_column]!r}")
                invalid_scores = frame.select(
                    pl.col(score_column).is_null().or_(~pl.col(score_column).is_finite()).any()
                ).item()
                if bool(invalid_scores):
                    raise ValueError(
                        f"direct prediction score column contains null or non-finite values: "
                        f"path={artifact}, column={score_column!r}"
                    )
            if wide_scores:
                # A wide artifact must carry a matching target/label and a
                # matching valid mask for every score class.  A global label or
                # valid column is an explicit fallback for all classes.
                global_label = _find_col(frame.columns, ("label", "y_true", "target_value"))
                global_valid = _find_col(frame.columns, ("valid", "mask", "possible_target"))
                for score_column in wide_scores:
                    class_name = re.match(r"(?:prob|score|prediction|pred)_(.+)$", score_column).group(1)
                    label_columns = {f"target_{class_name}", f"label_{class_name}"}
                    valid_columns = {f"valid_{class_name}", f"possible_target_{class_name}", f"mask_{class_name}", f"in_bounds_{class_name}"}
                    label_name = next((column for column in label_columns if column in frame.columns), global_label)
                    if label_name is None:
                        raise ValueError(f"wide direct prediction lacks label for class={class_name!r}: path={artifact}, columns={frame.columns!r}")
                    if frame.get_column(label_name).null_count():
                        raise ValueError(
                            f"wide direct prediction has null labels for class={class_name!r}: "
                            f"path={artifact}, column={label_name!r}, null_count={frame.get_column(label_name).null_count()}"
                        )
                    if not valid_columns.intersection(frame.columns) and global_valid is None:
                        raise ValueError(f"wide direct prediction lacks valid mask for class={class_name!r}: path={artifact}, columns={frame.columns!r}")
            else:
                class_column = _find_col(frame.columns, ("class", "class_name"))
                canonical_score_column = _find_col(frame.columns, ("score", "probability", "prob", "prediction", "predicted_probability"))
                canonical_label_column = _find_col(frame.columns, ("label", "y_true", "target_value"))
                if not split_col or class_column is None or canonical_score_column is None or canonical_label_column is None:
                    raise ValueError(
                        f"canonical-long prediction artifact requires split/class/score/label columns: "
                        f"path={artifact}, columns={frame.columns!r}"
                    )
                label_null_count = frame.get_column(canonical_label_column).null_count()
                if label_null_count:
                    raise ValueError(
                        f"canonical-long prediction artifact has null labels: "
                        f"path={artifact}, column={canonical_label_column!r}, null_count={label_null_count}"
                    )
                canonical_valid_column = _find_col(frame.columns, ("valid", "mask", "possible_target"))
                if canonical_valid_column is not None:
                    valid_null_count = frame.get_column(canonical_valid_column).null_count()
                    if valid_null_count:
                        raise ValueError(
                            f"canonical-long prediction artifact has null valid/mask values: "
                            f"path={artifact}, column={canonical_valid_column!r}, null_count={valid_null_count}"
                        )

        if seen_splits != required_splits:
            raise ValueError(
                f"direct prediction artifacts lack required split coverage: version_path={version}, "
                f"splits={sorted(seen_splits)!r}, required={sorted(required_splits)!r}"
            )


def _direct_seed_source(root: Path, source: Path) -> dict[str, Any]:
    """Select complete prediction artifacts from one immediate seed directory.

    Direct runner output is intentionally artifact-driven.  A root journal or
    aggregate manifest describes publication, not whether a version contains a
    usable run, so neither is consulted for candidate selection here.
    """
    shape = _direct_seed_shape(source.name)
    if shape is None:
        raise ValueError(f"Direct source has invalid seed-attempt name={source.name!r}.")
    seed, phase = shape
    diagnostics: list[dict[str, Any]] = []
    root_policy: Mapping[str, Any] | None = None
    root_policy_error: str | None = None
    root_manifest_path = root / "experiment_manifest.json"
    if root_manifest_path.is_file():
        try:
            payload = json.loads(root_manifest_path.read_text())
            if not isinstance(payload, Mapping):
                root_policy_error = f"root experiment manifest is not a mapping: value={payload!r}"
            elif "normalization" in payload:
                policy = payload["normalization"]
                if not isinstance(policy, Mapping) or not policy:
                    root_policy_error = f"root normalization policy is invalid: value={policy!r}"
                else:
                    root_policy = dict(policy)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            root_policy_error = f"root normalization policy is unreadable: error={exc}"

    def skip(version: Path | None, reason: str) -> None:
        diagnostics.append({
            "source": str(source.resolve()),
            "manifest_path": str(root_manifest_path.resolve()),
            "attempt_key": None,
            "phase": phase,
            "seed": seed,
            "version_path": str(version.resolve()) if version is not None else None,
            "reason": reason,
        })

    def read_json(path: Path, label: str) -> Mapping[str, Any]:
        try:
            value = json.loads(path.read_text())
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"direct artifact has unreadable {label}: path={path}, error={exc}") from exc
        if not isinstance(value, Mapping):
            raise ValueError(f"direct artifact {label} must be a JSON mapping: path={path}, value={value!r}")
        return value

    def profile_and_policy(config: Mapping[str, Any], version: Path) -> tuple[str, Mapping[str, Any]]:
        model = config.get("model_config")
        classifier = model.get("classifier") if isinstance(model, Mapping) else None
        profile = classifier.get("classifier_type") if isinstance(classifier, Mapping) else None
        # Reverse artifacts carry their profile in artifact metadata.  Do not
        # infer a classifier from the human-readable phase name.
        if not isinstance(profile, str):
            metadata = config.get("artifact_metadata")
            profile = metadata.get("artifact_profile") if isinstance(metadata, Mapping) else None
        if profile == "pretraining" or not isinstance(profile, str):
            raise ValueError(
                f"direct artifact is not a supported predictive classifier from captured config: "
                f"version_path={version}, classifier={profile!r}"
            )
        if profile not in _SUPPORTED_PREDICTIVE_PROFILES:
            raise ValueError(f"direct artifact has unsupported captured classifier profile={profile!r}: version_path={version}")
        config_seed = config.get("training_config", {}).get("random_seed") if isinstance(config.get("training_config"), Mapping) else None
        if type(config_seed) is not int or config_seed != seed:
            raise ValueError(
                f"direct artifact seed disagrees with directory: version_path={version}, "
                f"config_seed={config_seed!r}, directory_seed={seed!r}"
            )
        training = config.get("training_config")
        training = training if isinstance(training, Mapping) else {}
        configured = {
            "threshold_strategy": training.get("threshold_strategy"),
            "threshold_scope": "global",
            "molecule_pooling": "mean",
            "fbeta_beta": training.get("fbeta_beta"),
        }
        positive_threshold = training.get("positive_threshold")
        if positive_threshold is not None:
            configured["threshold"] = positive_threshold
        if any(value is None for key, value in configured.items() if key != "threshold"):
            if root_policy is None:
                reason = root_policy_error or "no root normalization policy was provided"
                raise ValueError(
                    f"direct artifact has no complete explicit normalization policy: version_path={version}, {reason}"
                )
            policy = root_policy
        else:
            policy = root_policy if root_policy is not None else configured
        return profile, dict(policy)

    validate_prediction_files = _validate_prediction_files

    versions = sorted(
        (path for path in source.iterdir() if path.is_dir() and re.fullmatch(r"version_\d+", path.name)),
        key=lambda path: int(path.name.split("_", 1)[1]), reverse=True,
    )
    records: list[dict[str, Any]] = []
    for version in versions:
        try:
            marker_path = version / "experiment_attempt.json"
            config_path = version / "configs_used.json"
            if not marker_path.is_file():
                raise ValueError(f"direct version has no readable experiment_attempt.json: path={marker_path}")
            if not config_path.is_file():
                raise ValueError(f"direct version has no readable configs_used.json: path={config_path}")
            marker = read_json(marker_path, "attempt marker")
            config = read_json(config_path, "captured config")
            attempt_id = marker.get("attempt_id")
            if not isinstance(attempt_id, str) or not attempt_id:
                raise ValueError(f"direct attempt marker has invalid attempt_id: value={attempt_id!r}")
            if marker.get("phase") != phase:
                raise ValueError(f"direct marker phase disagrees with directory: marker_phase={marker.get('phase')!r}, directory_phase={phase!r}")
            marker_seeds = [marker[field] for field in ("seed", "random_seed") if field in marker and marker[field] is not None]
            if not marker_seeds:
                raise ValueError(
                    f"direct attempt marker lacks strict seed identity: expected seed or random_seed="
                    f"{seed!r}, marker_path={marker_path}"
                )
            if any(type(value) is not int for value in marker_seeds) or any(value != seed for value in marker_seeds):
                raise ValueError(f"direct marker seed disagrees with directory: marker_seed={marker_seeds!r}, directory_seed={seed!r}")
            profile, policy = profile_and_policy(config, version)
            validate_prediction_files(version, profile)
            record = dict(marker)
            # The runner's marker stores semantic_identity as its digest
            # string; validate_attempt expects the richer manifest identity
            # mapping, so do not copy that marker-only field into the output
            # manifest record.
            if not isinstance(record.get("semantic_identity"), Mapping):
                record.pop("semantic_identity", None)
            record.update({"status": "completed", "version_path": str(version.resolve()), "phase": phase, "seed": seed,
                           "attempt_id": attempt_id, "artifact_profile": profile, "source_root": str(source.resolve()),
                           "normalization": dict(policy), "configs_used_path": str(config_path.resolve())})
            if _validated_split_provenance(root, record) is None:
                raise ValueError(f"direct artifact has no usable captured split provenance: config={config_path}")
            records.append(record)
            break
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            skip(version, str(exc))
    source_policy = dict(records[0]["normalization"]) if records else (dict(root_policy) if root_policy is not None else {})
    manifest = {"seeds": [seed], "phase_order": [phase], "normalization": source_policy,
                "attempts": {f"{seed}:{phase}": record for record in records}}
    return {"name": source.name, "root": source, "manifest": manifest, "manifest_path": root_manifest_path,
            "records": records, "seeds": (seed,) if records else (), "normalization": source_policy,
            "skipped": diagnostics}


def collect_sources(
    root: str | Path,
    subdirs: Iterable[str] | None = None,
    output: Path | None = None,
    *,
    selected_pairs: Iterable[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    root = Path(root).expanduser().resolve()
    if not root.is_dir(): raise ValueError(f"Aggregate root={root} does not exist or is not a directory.")
    requested = list(subdirs) if subdirs is not None else None
    selected_pairs = list(selected_pairs) if selected_pairs is not None else None
    if requested is not None and (not requested or len(set(requested)) != len(requested)):
        raise ValueError(f"Explicit --subdirs must be a non-empty list of unique source names (or '.' for the aggregate root), got {requested!r}.")
    if output is not None and _path_overlap(root, output):
        raise ValueError(f"Analysis output={output.resolve()} overlaps aggregate root={root}; refusing to clear protected data.")

    manifest_path = root / "experiment_manifest.json"
    automatic = requested is None
    if automatic:
        # Discovery reads the root/child manifests and the narrowly attested
        # direct seed-attempt shape; arbitrary internal directories are never
        # guessed as analysis sources.
        candidates: list[tuple[Path, str, Path, bool]] = []
        direct_candidates: list[Path] = []
        sources = []
        skipped = []
        skipped_sources = []
        inventory = {
            "mode": "automatic",
            "root_manifest": {
                "path": str(manifest_path),
                "status": "not_read" if not manifest_path.is_file() else "pending",
                "reason": "no experiment_manifest.json" if not manifest_path.is_file() else None,
            },
            "children": [],
        }

        child_dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda path: path.name)
        excluded: list[tuple[Path, Path, str]] = []
        for source in child_dirs:
            candidate_manifest = source / "experiment_manifest.json"
            entry = {
                "name": source.name,
                "path": str(source.resolve()),
                "manifest_path": str(candidate_manifest.resolve()),
                "status": "not_read",
                "reason": "no experiment_manifest.json" if not candidate_manifest.is_file() else None,
            }
            inventory["children"].append(entry)
            if _direct_seed_shape(source.name) is not None:
                # Immediate seed-shaped directories are artifact sources. A
                # root/child manifest or journal must not suppress or select
                # them, and their own manifest is not part of this contract.
                direct_candidates.append(source)
                continue
            if not candidate_manifest.is_file():
                continue
            resolved = source.resolve()
            if output is not None and resolved == output.expanduser().resolve():
                excluded.append((source, candidate_manifest, "requested analysis output"))
                continue
            analysis_reason = _analysis_only_exclusion_reason(source, root)
            if analysis_reason is not None:
                excluded.append((source, candidate_manifest, analysis_reason))
                continue
            if _is_generated_aggregate_output(source, root):
                excluded.append((source, candidate_manifest, "positively identified generated aggregate output"))
                continue
            candidates.append((source, source.name, candidate_manifest, True))
        if manifest_path.is_file() and not direct_candidates:
            # Preserve manifest-backed aggregate discovery when no direct seed
            # artifacts exist. Once direct candidates exist, the root manifest
            # is policy metadata only and cannot select or conflict with them.
            candidates.insert(0, (root, root.name, manifest_path, False))

        def skip_source(source_path: Path, candidate_manifest: Path, reason: str, *, excluded_source: bool = False) -> None:
            diagnostic = {
                "source": str(source_path.resolve()),
                "manifest_path": str(candidate_manifest.resolve()),
                "phase": None,
                "seed": None,
                "version_path": None,
                "reason": reason,
            }
            skipped.append(diagnostic)
            skipped_sources.append(diagnostic)
            for entry in inventory["children"]:
                if entry["path"] == str(source_path.resolve()):
                    entry["status"] = "excluded" if excluded_source else "not_read"
                    entry["reason"] = reason
                    break
            if source_path == root:
                inventory["root_manifest"]["status"] = "excluded" if excluded_source else "not_read"
                inventory["root_manifest"]["reason"] = reason

        for source_path, candidate_manifest, reason in excluded:
            skip_source(source_path, candidate_manifest, reason, excluded_source=True)
        for source_path, name, candidate_manifest, qualify_phase in candidates:
            try:
                source = _read_manifest_source(
                    source_path, name, candidate_manifest,
                    qualify_phase=qualify_phase, skip_invalid_records=True,
                )
                skipped.extend(source.get("skipped", []))
                if source["records"]:
                    sources.append(source)
                    if source_path == root:
                        inventory["root_manifest"]["status"] = "read"
                    else:
                        next(entry for entry in inventory["children"] if entry["path"] == str(source_path.resolve()))["status"] = "read"
                else:
                    skip_source(source_path, candidate_manifest, "manifest has no usable completed predictive records")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                skip_source(source_path, candidate_manifest, str(exc))
        for source_path in direct_candidates:
            try:
                source = _direct_seed_source(root, source_path)
                skipped.extend(source.get("skipped", []))
                if source["records"]:
                    sources.append(source)
                    entry = next(entry for entry in inventory["children"] if entry["path"] == str(source_path.resolve()))
                    entry["status"] = "read"
                    entry["reason"] = None
                else:
                    skip_source(source_path, root / "experiment_manifest.json", "direct seed directory has no usable complete prediction artifact")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                skip_source(source_path, root / "experiment_manifest.json", str(exc))
        if inventory["root_manifest"]["status"] == "pending":
            # The aggregate manifest is policy metadata only for direct
            # discovery; reading it must not make it a source selector.
            inventory["root_manifest"]["status"] = "read"
            inventory["root_manifest"]["reason"] = None
    else:
        skipped_sources = []
        inventory = {
            "mode": "explicit",
            "root_manifest": {"path": str(manifest_path), "status": "not_read", "reason": "automatic discovery disabled"},
            "children": [],
        }
        names = requested
        sources = []
        skipped = []
        errors = []
        requested_phase_by_source = {}
        if selected_pairs is not None:
            for source_name, model_name in selected_pairs:
                requested_phase_by_source.setdefault(source_name, set()).add(model_name)
        for name in names:
            if output is not None and (root / name).resolve() == output.expanduser().resolve():
                continue
            try:
                selected_phases = requested_phase_by_source.get(name) if name == "." else None
                sources.append(_read_source(root, name, selected_phases=selected_phases))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"{name!r}: {exc}")
        if errors:
            raise ValueError("Invalid explicitly selected analysis sources: " + "; ".join(errors))
    if not sources:
        raise ValueError(f"No usable source directories found under aggregate root={root}.")

    # Keep only validated records. Identical paths are harmless duplicates;
    # conflicting artifacts for one identity are ambiguous, so both are
    # removed and the conflict is permanently recorded in diagnostics.
    # A single version directory must not be published under two phase
    # identities, even when one claim came from a journal-recovered source.
    # Retain the first attested claim deterministically (root manifest
    # sources are visited before child sources) and reject later claims for
    # the same version when their phase identity differs.
    version_owners: dict[Path, tuple[dict[str, Any], Mapping[str, Any], tuple[int, str]]] = {}
    for source in sources:
        retained = []
        for record in source["records"]:
            raw_version = record.get("version_path")
            version = Path(str(raw_version)).expanduser().resolve()
            identity = (int(record["seed"]), str(record["phase"]))
            previous = version_owners.get(version)
            if previous is None:
                version_owners[version] = (source, record, identity)
                retained.append(record)
                continue
            _, _, previous_identity = previous
            if previous_identity == identity:
                retained.append(record)
                continue
            reason = (
                "the same version directory is selected under different phase identities: "
                f"version_path={str(version)!r}, existing_identity={previous_identity!r}, "
                f"candidate_identity={identity!r}"
            )
            skipped.append({
                "source": str(source["root"]),
                "manifest_path": str(source["manifest_path"]),
                "phase": identity[1],
                "seed": identity[0],
                "version_path": str(version),
                "reason": reason,
            })
        source["records"] = retained

    attempts: dict[str, Mapping[str, Any]] = {}
    owners: dict[tuple[int, str], tuple[dict[str, Any], Mapping[str, Any]]] = {}
    blocked: set[tuple[int, str]] = set()
    duplicate_reasons: dict[tuple[int, str], str] = {}

    def skip_duplicate(source: Mapping[str, Any], record: Mapping[str, Any], key: tuple[int, str], reason: str) -> None:
        skipped.append({
            "source": str(source["root"]),
            "manifest_path": str(source["manifest_path"]),
            "phase": key[1],
            "seed": key[0],
            "version_path": str(record.get("version_path", "")),
            "reason": reason,
        })

    for source in sources:
        accepted = []
        for record in source["records"]:
            key = (int(record["seed"]), str(record["phase"]))
            if key in blocked:
                skip_duplicate(
                    source,
                    record,
                    key,
                    duplicate_reasons[key] + "; candidate arrived after the identity was blocked",
                )
                continue
            previous = owners.get(key)
            if previous is None:
                owners[key] = (source, record)
                accepted.append(record)
                attempts[f"{key[0]}:{key[1]}"] = record
                continue
            previous_source, previous_record = previous
            if Path(str(previous_record["version_path"])).resolve() == Path(str(record["version_path"])).resolve():
                continue
            reason = (
                "conflicting artifacts claim the same seed/phase: "
                f"existing_version_path={previous_record['version_path']!r}, "
                f"candidate_version_path={record['version_path']!r}"
            )
            skipped.extend([
                {"source": str(previous_source["root"]), "manifest_path": str(previous_source["manifest_path"]), "phase": key[1], "seed": key[0], "version_path": str(previous_record["version_path"]), "reason": reason},
                {"source": str(source["root"]), "manifest_path": str(source["manifest_path"]), "phase": key[1], "seed": key[0], "version_path": str(record["version_path"]), "reason": reason},
            ])
            previous_source["records"].remove(previous_record)
            attempts.pop(f"{key[0]}:{key[1]}", None)
            owners.pop(key)
            blocked.add(key)
            duplicate_reasons[key] = reason
        source["records"] = accepted
        source["seeds"] = tuple(sorted({int(record["seed"]) for record in accepted}))
    sources = [source for source in sources if source["records"]]
    if not sources or not attempts:
        if automatic:
            _warn_grouped_skips(skipped)
        raise ValueError(f"No usable source directories found under aggregate root={root}.")
    seeds = tuple(sorted({int(record["seed"]) for record in attempts.values()}))
    if automatic:
        _warn_grouped_skips(skipped)
    source_policies = [dict(source.get("normalization", {})) for source in sources]
    common_normalization = (
        source_policies[0]
        if source_policies and all(policy == source_policies[0] for policy in source_policies[1:])
        else {}
    )
    return {
        "root": root,
        "sources": sources,
        "seeds": seeds,
        "attempts": attempts,
        "normalization": common_normalization,
        "skipped": skipped,
        "skipped_sources": skipped_sources,
        "discovery_inventory": inventory,
    }




def _manifest_evaluated_splits(manifest: Mapping[str, Any]) -> set[str] | None:
    ensemble = manifest.get("ensemble")
    if not isinstance(ensemble, Mapping) or "evaluated_splits" not in ensemble:
        return None
    evaluated_splits = ensemble["evaluated_splits"]
    if evaluated_splits != ["validation", "test"]:
        raise ValueError(
            "Ensemble evaluated_splits must explicitly be ['validation', 'test']; "
            f"got {evaluated_splits!r}."
        )
    return set(evaluated_splits)


def normalize(manifest_or_root: str | Path, output: str | Path | None = None) -> Path:
    root = Path(manifest_or_root); root = root.parent if root.name == "experiment_manifest.json" else root
    out = Path(output) if output else root / "analysis" / "normalized"
    manifest = json.loads((root / "experiment_manifest.json").read_text())
    evaluated_splits = _manifest_evaluated_splits(manifest)
    frames=[]
    for record in _normalization_records(manifest, root):
        version = Path(record["version_path"])
        record_root = Path(str(record.get("source_root", root)))
        method = str(record.get("phase", ""))
        if not method:
            raise ValueError(f"Predictive attempt is missing phase/method identity: {record!r}.")
        profile = str(record.get("artifact_profile", "default"))
        if evaluated_splits is not None:
            _validate_prediction_files(version, profile, evaluated_splits)
        for split_name, source in _prediction_files(version).items():
            expected_split = "validation" if split_name == "validation" else split_name
            if evaluated_splits is not None and split_name != "combined" and expected_split not in evaluated_splits:
                continue
            raw = _read_table(source)
            # Combined artifacts can contain rows from multiple splits. Each
            # split has its own mapping (and potentially colliding spectrum or
            # molecule IDs), so partition before canonicalization for every
            # artifact profile, not only reverse-ablation classifiers.
            if split_name == "combined":
                split_col = _find_col(raw.columns, ("split", "dataset", "subset"))
                if split_col is not None:
                    if evaluated_splits is not None:
                        raw = raw.filter(pl.col(split_col).is_in(tuple((*evaluated_splits, "val"))))
                    split_values = raw.get_column(split_col).unique(maintain_order=True).to_list()
                    if any(not isinstance(value, str) or not value for value in split_values):
                        raise ValueError(
                            f"Prediction artifact has invalid split values={split_values!r}; "
                            f"columns={raw.columns!r}."
                        )
                    for split_value in split_values:
                        if evaluated_splits is not None and ("validation" if split_value == "val" else split_value) not in evaluated_splits:
                            continue
                        annotation = (
                            _annotation_path(record_root, record, split_value)
                            if _requires_annotation_mapping(raw)
                            else None
                        )
                        frames.append(_canonicalize(
                            raw.filter(pl.col(split_col) == split_value),
                            int(record["seed"]), method,
                            annotation_path=annotation, split_hint=split_value,
                        ))
                    continue
            split_hint = None if split_name == "combined" else split_name
            annotation = (
                _annotation_path(record_root, record, split_hint or "test")
                if _requires_annotation_mapping(raw)
                else None
            )
            frames.append(_canonicalize(
                raw, int(record["seed"]), method,
                annotation_path=annotation, split_hint=split_hint,
            ))
    if not frames: raise ValueError(f"Manifest {root/'experiment_manifest.json'} has no completed predictive artifacts.")
    all_rows = pl.concat(frames, how="vertical_relaxed")
    normalization = manifest.get("normalization", {})
    if normalization and not isinstance(normalization, Mapping):
        raise ValueError(f"Manifest normalization policy must be a mapping, got {normalization!r}.")
    policies = {str(record.get("phase")): record.get("normalization", normalization) for record in _normalization_records(manifest, root)}
    for method_name, policy in policies.items():
        if not isinstance(policy, Mapping): raise ValueError(f"Normalization policy for method={method_name!r} must be a mapping, got {policy!r}.")
        if policy.get("threshold_strategy") != "validation_fbeta": raise ValueError(f"Unsupported normalization threshold strategy for method={method_name!r}: {policy!r}.")
        if "fbeta_beta" not in policy or float(policy["fbeta_beta"]) != 1.0: raise ValueError(f"Normalization policy for method={method_name!r} requires fbeta_beta=1.0, got {policy!r}.")
        if policy.get("molecule_pooling") != "mean": raise ValueError(f"Normalization policy for method={method_name!r} requires molecule_pooling='mean', got {policy!r}.")
    strategy = "validation_fbeta"
    beta = 1.0
    threshold_scope = "global"
    if len({str(policy.get("threshold_scope")) for policy in policies.values()}) == 1:
        threshold_scope = str(next(iter(policies.values())).get("threshold_scope"))
    if threshold_scope not in {"global", "per_class"}:
        raise ValueError(f"Unsupported normalization threshold_scope={threshold_scope!r}.")
    threshold_records: list[dict[str, Any]] = []
    calibrated_parts: list[pl.DataFrame] = []
    for (seed, method), group in all_rows.group_by(["seed", "method"], maintain_order=True):
        validation = group.filter((pl.col("split").is_in(["validation", "val"])) & pl.col("valid"))
        if validation.is_empty():
            raise ValueError(f"Cannot calibrate seed={seed}, method={method}: validation has zero valid validation cell rows.")
        policy = policies.get(str(method), {})
        method_scope = str(policy.get("threshold_scope", threshold_scope))
        if method_scope == "global":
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
        threshold_records.append({"seed": int(seed), "method": str(method), "scope": method_scope, "thresholds": {key: value for key, value in calibrations.items()}})
        if method_scope == "global":
            calibrated_parts.append(group.with_columns((pl.col("score") >= calibrations["__global__"]["threshold"]).alias("prediction")))
        else:
            thresholds = pl.DataFrame({"class": list(calibrations), "_threshold": [item["threshold"] for item in calibrations.values()]})
            calibrated_parts.append(group.join(thresholds, on="class", how="left").with_columns((pl.col("score") >= pl.col("_threshold")).alias("prediction")).drop("_threshold"))
    all_rows = pl.concat(calibrated_parts, how="vertical_relaxed")
    for seed in all_rows.get_column("seed").unique().to_list(): _atomic_frame(out / f"seed_{seed}" / "predictions.parquet", all_rows.filter(pl.col("seed") == seed))
    _atomic_json(out / "thresholds.json", {"strategy": strategy, "beta": beta, "policy_id": "validation_macro_f1_v1", "scope": threshold_scope, "records": threshold_records})
    _atomic_json(out / "metadata.json", {"columns": all_rows.columns, "threshold_strategy": strategy, "threshold_scope": threshold_scope, "fbeta_beta": beta, "policy_id": "validation_macro_f1_v1", "molecule_pooling": "mean", "policies": {k: dict(v) for k, v in policies.items()}, "thresholds": "thresholds.json"})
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


def _authoritative_population_counts(root: Path, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Count class labels in every validated spectrum and molecule split.

    Spectrum counts use every annotation row. Molecule counts use the OR of
    that molecule's spectrum annotations, matching the split's class contract.
    The attempt records identify the seed; duplicate records for one seed must
    resolve to identical populations so this publication stays model
    independent.
    """
    records = _normalization_records(manifest, root)
    if not records:
        attempts = manifest.get("attempts")
        records = [record for record in attempts.values() if isinstance(record, Mapping) and record.get("status") == "completed"] if isinstance(attempts, Mapping) else []
    if not records:
        raise ValueError("Cannot publish population counts without completed attempts carrying captured split provenance.")

    by_seed: dict[int, list[tuple[Path, dict[str, Any]]]] = {}
    for record in records:
        seed = record.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"Cannot publish population counts: attempt has invalid seed={seed!r}; record={record!r}.")
        provenance = _validated_split_provenance(root, record)
        if provenance is None:
            raise ValueError(
                "Cannot publish population counts: prediction attempt lacks validated captured split provenance; "
                f"record={record!r}."
            )
        split_dir, payload = provenance
        candidates = by_seed.setdefault(seed, [])
        if all(existing[0] != split_dir for existing in candidates):
            candidates.append((split_dir, payload))

    def count_source(seed: int, split_dir: Path, payload: dict[str, Any]) -> list[dict[str, Any]]:
        classes = payload["flat_classes"]
        if classes != list(FLAT_CLASSES):
            raise ValueError(
                f"Validated split manifest at {split_dir / 'split_manifest.json'} has flat_classes={classes!r}, "
                f"expected active FLAT_CLASSES={list(FLAT_CLASSES)!r}."
            )
        molecule_key = payload["molecule_key"]
        rows: list[dict[str, Any]] = []
        for raw_split in ("train", "val", "test"):
            path = split_dir / f"{raw_split}_base.parquet"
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
            frame = pl.read_parquet(path).select([molecule_key, "universal_all_classes"])
            if frame.get_column(molecule_key).null_count():
                raise ValueError(
                    f"Authoritative split annotation {path} has null molecule keys; "
                    f"null_count={frame.get_column(molecule_key).null_count()}, molecule_key={molecule_key!r}."
                )
            values = np.asarray(frame.get_column("universal_all_classes").to_list(), dtype=float).reshape((frame.height, len(classes)))
            if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                raise ValueError(
                    f"Authoritative split annotations at {path} contain values outside finite [0, 1]; "
                    f"shape={values.shape!r}, sample={frame.head(3).to_dicts()!r}."
                )
            molecule_frame = frame.group_by(molecule_key).agg(
                [pl.col("universal_all_classes").arr.get(index).max().alias(f"_class_{index}") for index in range(len(classes))]
            )
            molecule_values = np.asarray(
                molecule_frame.select([f"_class_{index}" for index in range(len(classes))]).to_numpy(), dtype=float
            )
            if molecule_values.shape != (molecule_frame.height, len(classes)):
                raise ValueError(
                    f"Authoritative molecule population aggregation at {path} produced shape={molecule_values.shape!r}; "
                    f"expected={(molecule_frame.height, len(classes))!r}."
                )
            positive_spectra = (values > 0.5).sum(axis=0)
            positive_molecules = (molecule_values > 0.5).sum(axis=0)
            split_name = "validation" if raw_split == "val" else raw_split
            for class_name, spectrum_positive, molecule_positive in zip(classes, positive_spectra, positive_molecules):
                rows.append({
                    "seed": seed, "split": split_name, "fold": split_name, "class": class_name,
                    "positive_spectra": int(spectrum_positive),
                    "negative_spectra": int(frame.height - spectrum_positive),
                    "positive_molecules": int(molecule_positive),
                    "negative_molecules": int(molecule_frame.height - molecule_positive),
                })
        return rows

    output: list[dict[str, Any]] = []
    for seed, provenances in sorted(by_seed.items()):
        candidates = [count_source(seed, split_dir, payload) for split_dir, payload in provenances]
        reference = candidates[0]
        if any(candidate != reference for candidate in candidates[1:]):
            raise ValueError(
                "Cannot publish population counts: one seed has inconsistent captured split populations; "
                f"seed={seed!r}, candidate_counts={[len(candidate) for candidate in candidates]!r}."
            )
        output.extend(reference)
    return output


def _canonical_output_class(class_name: str) -> str:
    """Use the authoritative class spelling for newly published JSON rows."""
    canonical = re.sub(r"_(\d+)_(\d+)$", r"_\1,\2", class_name)
    return canonical if canonical in FLAT_CLASSES else class_name


def _confusion_counts(rows: pl.DataFrame) -> dict[str, int]:
    """Return molecule-level confusion counts from the metric population."""
    valid = rows.filter(pl.col("valid"))
    labels = valid.get_column("label").to_numpy().astype(bool)
    predictions = valid.get_column("prediction").to_numpy().astype(bool)
    return {
        "true_positive": int(np.sum(labels & predictions)),
        "false_positive": int(np.sum(~labels & predictions)),
        "true_negative": int(np.sum(~labels & ~predictions)),
        "false_negative": int(np.sum(labels & ~predictions)),
    }


def metrics(root: str | Path, output: str | Path | None = None) -> Path:
    root=Path(root); normalized=root / "analysis" / "normalized"; out=Path(output) if output else root / "analysis" / "metrics"; global_rows=[]; class_rows=[]; confusion_rows=[]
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
                for name in subset.get_column("class").unique().to_list():
                    class_subset = subset.filter(pl.col("class")==name)
                    class_rows.append({"seed":seed,"method":method,"split":split_name,"class":name,**_rates(class_subset)})
                    confusion_rows.append({"seed":seed,"method":method,"split":split_name,"fold":split_name,"class":_canonical_output_class(str(name)),**_confusion_counts(class_subset)})
    if not global_rows: raise ValueError(f"No normalized validation/test rows found under {normalized}.")
    class_order = {name: index for index, name in enumerate(FLAT_CLASSES)}
    def confusion_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        class_name = str(row["class"])
        return (str(row["method"]), str(row["split"]), int(row["seed"]), class_order.get(class_name, len(class_order)), class_name)
    confusion_rows.sort(key=confusion_sort_key)
    _publish_class_sizes(root, manifest, frames, out)
    _atomic_json(out / "per_class_population_counts.json", _authoritative_population_counts(root, manifest))
    global_frame = pl.DataFrame(global_rows).sort(["method", "split", "seed"])
    class_frame = pl.DataFrame(class_rows).sort(["method", "split", "class", "seed"])
    _atomic_json(out / "per_class_confusion_counts.json", confusion_rows)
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
        sizes = [float(value) for value in usable.get_column("class_size").to_list()]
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
        sizes = [float(value) for value in usable.get_column("class_size").to_list()]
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


def summary(root: str | Path, output: str | Path | None = None) -> Path:
    root=Path(root); source=root / "analysis" / "metrics"; out=Path(output) if output else root / "analysis" / "summary"; global_df=pl.read_parquet(source / "global_metrics.parquet"); class_df=pl.read_parquet(source / "per_class_metrics.parquet")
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
    _analysis_event(root, "summary", out); return out

def _f1(frame: pl.DataFrame) -> float:
    return float(_rates(frame)["f1"] or 0.0)


def _ensemble_settings(root: Path, manifest: Mapping[str, Any], available: set[str]) -> tuple[tuple[str, ...], bool, tuple[str, ...], str, str, str, tuple[tuple[str, tuple[str, ...]], ...], tuple[str, ...]]:
    """Load predictive order, selection policy, model-set mode, and split contract."""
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
    if set(selection) != {"scope", "split", "metric", "direction"} or selection.get("scope") != "global":
        raise ValueError(f"Ensemble selection must explicitly declare scope=global, split=validation, metric=f1/pr_auc, direction=maximize; got {selection!r}.")
    split = selection["split"]
    if split != "validation":
        raise ValueError(f"Only validation ensemble selection is supported, got split={split!r}.")
    selection_metric = selection["metric"]
    if selection_metric not in {"f1", "pr_auc"}:
        raise ValueError(f"Unsupported ensemble selection.metric={selection_metric!r}; expected one of ['f1', 'pr_auc'].")
    if selection["direction"] != "maximize":
        raise ValueError(f"Only maximize ensemble selection is supported, got direction={selection['direction']!r}.")

    model_sets_mode = configured.get("model_sets_mode", "fixed")
    if model_sets_mode not in {"fixed", "allowed_members"}:
        raise ValueError(f"Unsupported ensemble.model_sets_mode={model_sets_mode!r}; expected 'fixed' or 'allowed_members'.")
    evaluated_splits = configured.get("evaluated_splits", ["validation", "test"])
    if evaluated_splits != ["validation", "test"]:
        raise ValueError(
            "Ensemble evaluated_splits must explicitly be ['validation', 'test']; "
            f"got {evaluated_splits!r}."
        )
    raw_sets = configured.get("model_sets", [])
    if raw_sets is None:
        raw_sets = []
    if not isinstance(raw_sets, list) or len(raw_sets) not in (0,) and len(raw_sets) < 2:
        raise ValueError(f"ensemble.model_sets must be omitted or a list of at least two mappings, got {raw_sets!r}.")
    model_sets: list[tuple[str, tuple[str, ...]]] = []
    names: set[str] = set()
    for model_set in raw_sets:
        if not isinstance(model_set, Mapping) or set(model_set) != {"name", "members"}:
            raise ValueError(f"Each ensemble.model_sets entry must contain exactly name/members, got {model_set!r}.")
        name = model_set["name"]
        members = model_set["members"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"ensemble.model_sets names must be unique non-empty strings, got {name!r}.")
        if not isinstance(members, list) or not members:
            raise ValueError(f"Model set {name!r} must have a non-empty members list, got {members!r}.")
        pairs: list[str] = []
        for member in members:
            if not isinstance(member, Mapping) or set(member) != {"subdir", "model"}:
                raise ValueError(f"Model set {name!r} members must contain exactly subdir/model, got {member!r}.")
            subdir, model = member["subdir"], member["model"]
            if not (isinstance(subdir, str) and _ensemble_source_name(subdir) and isinstance(model, str) and _source_name(model)):
                raise ValueError(f"Invalid model set {name!r} member={member!r}; subdir must be a safe name or '.', and model must be a non-empty safe name.")
            pair = f"{subdir}/{model}"
            if pair in pairs:
                raise ValueError(f"Model set {name!r} contains duplicate member={pair!r}.")
            pairs.append(pair)
        missing = [pair for pair in pairs if pair not in available]
        if missing:
            raise ValueError(f"Model set {name!r} references unresolved members={missing!r}; available={sorted(available)!r}.")
        names.add(name)
        model_sets.append((name, tuple(pairs)))
    return methods, bool(configured.get("allow_singletons", True)), tuple(tie_breakers), split, selection_metric, model_sets_mode, tuple(model_sets), tuple(evaluated_splits)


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


def _available_ensemble_splits(
    frames: Mapping[int, pl.DataFrame], seeds: tuple[int, ...], evaluated_splits: tuple[str, ...]
) -> tuple[str, ...]:
    """Return the explicitly configured publication splits after availability checks."""
    available = {
        str(split)
        for seed in seeds
        for split in frames[seed].get_column("split").unique().to_list()
    }
    missing = [split for split in evaluated_splits if split not in available]
    if missing:
        raise ValueError(
            "Ensemble configured evaluated splits are unavailable in normalized inputs: "
            f"missing={missing!r}, configured={list(evaluated_splits)!r}, "
            f"available={sorted(available)!r}, seeds={list(seeds)!r}."
        )
    return evaluated_splits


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


def _validate_ensemble_split_coverage(
    wide_frames: Mapping[int, pl.DataFrame], subsets: Iterable[tuple[str, ...]],
    seeds: tuple[int, ...], evaluated_splits: tuple[str, ...], methods: tuple[str, ...]
) -> None:
    """Require every configured subset/member to have aligned rows per evaluated split and seed."""
    diagnostics: list[dict[str, Any]] = []
    for subset in subsets:
        subset_name = "+".join(subset)
        for seed in seeds:
            wide = wide_frames.get(seed)
            if wide is None:
                diagnostics.append({"seed": seed, "subset": subset_name, "members": list(subset), "reason": "normalized seed is missing"})
                continue
            member_columns = {
                member: _wide_column("count", methods.index(member))
                for member in subset
            }
            for evaluated_split in evaluated_splits:
                selection = wide.filter(pl.col("split") == evaluated_split)
                if selection.is_empty():
                    diagnostics.append(
                        {
                            "seed": seed,
                            "split": evaluated_split,
                            "subset": subset_name,
                            "members": list(subset),
                            "reason": f"no {evaluated_split} rows for subset",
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
                            "split": evaluated_split,
                            "subset": subset_name,
                            "member": member,
                            "reason": f"no {evaluated_split} rows for member",
                        }
                        for member in missing_members
                    )
                    continue
                try:
                    subset_selection = _wide_subset_rows(selection, subset, methods, seed)
                except ValueError as exc:
                    diagnostics.append({"seed": seed, "split": evaluated_split, "subset": subset_name, "members": list(subset), "reason": str(exc)})
                    continue
                if subset_selection.is_empty():
                    diagnostics.append({"seed": seed, "split": evaluated_split, "subset": subset_name, "members": list(subset), "reason": f"no {evaluated_split} rows for subset"})
    if diagnostics:
        labels = "; ".join(
            f"seed={item['seed']}, split={item.get('split', '<all>')}, subset={item['subset']}, "
            f"member={item.get('member', '<all>')}: {item['reason']}"
            for item in diagnostics
        )
        raise ValueError(
            "Ensemble requires every configured member and subset to have aligned rows for every evaluated split and seed; "
            f"diagnostics={labels}; details={json.dumps(diagnostics, sort_keys=True)}"
        )


def _ensemble_from_root(root: str | Path, output: str | Path | None = None) -> Path:
    root=Path(root); norm=root / "analysis" / "normalized"; out=Path(output) if output else root / "analysis" / "ensemble"
    files=sorted(norm.glob("seed_*/predictions.parquet"))
    frames={int(x.parent.name.split("_")[1]):_canonicalize_ensemble_keys(pl.read_parquet(x)) for x in files}
    available=set().union(*(set(x.get_column("method").unique().to_list()) for x in frames.values())) if frames else set()
    if not available: raise ValueError(f"No normalized methods under {norm}.")
    manifest = json.loads((root / "experiment_manifest.json").read_text())
    methods, allow_singletons, tie_breakers, selection_split, selection_metric, model_sets_mode, model_sets, evaluated_splits = _ensemble_settings(root, manifest, available)
    all_methods = tuple(dict.fromkeys(methods + tuple(member for _name, members in model_sets for member in members)))
    minimum_size = 1 if allow_singletons else 2
    subsets=[s for n in range(minimum_size,len(methods)+1) for s in itertools.combinations(methods,n)]
    if not subsets:
        raise ValueError(f"Ensemble configuration produced no subsets: members={methods!r}, allow_singletons={allow_singletons!r}.")
    configured_seeds = _configured_seeds(manifest, root, frames)
    evaluated_frames = {
        seed: frames[seed].filter(pl.col("split").is_in(evaluated_splits))
        for seed in configured_seeds
    }
    wide_frames = {
        seed: _ensemble_wide_rows(evaluated_frames[seed], all_methods)
        for seed in configured_seeds
    }
    # In ``allowed_members`` mode each named set is a universe, not a fixed
    # group.  Enumerate every non-empty subset independently of the global
    # singleton setting; fixed mode retains the historical behavior.
    model_set_candidates: dict[str, tuple[tuple[str, ...], ...]] = {}
    for name, members in model_sets:
        minimum = 1 if model_sets_mode == "allowed_members" else len(members)
        model_set_candidates[name] = tuple(
            subset for size in range(minimum, len(members) + 1)
            for subset in itertools.combinations(members, size)
        )
    candidate_subsets = [subset for candidates in model_set_candidates.values() for subset in candidates]
    available_splits = _available_ensemble_splits(evaluated_frames, configured_seeds, evaluated_splits)
    _validate_ensemble_split_coverage(
        wide_frames, subsets + candidate_subsets, configured_seeds, evaluated_splits, all_methods
    )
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
            grouped = _wide_subset_rows(wide_frames[seed], subset, all_methods, seed)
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
    model_set_per_seed: list[dict[str, Any]] = []
    model_set_thresholds: list[dict[str, Any]] = []
    for name, candidates in model_set_candidates.items():
        for candidate_order, members in enumerate(candidates):
            candidate_name = "+".join(members)
            for seed in configured_seeds:
                grouped = _wide_subset_rows(wide_frames[seed], members, all_methods, seed)
                validation_rows = grouped.filter((pl.col("split") == selection_split) & pl.col("valid"))
                calibration = calibrate_threshold(
                    validation_rows.get_column("label").to_numpy(), validation_rows.get_column("score").to_numpy(),
                    validation_rows.get_column("valid").to_numpy(), beta=threshold_beta,
                    class_ids=validation_rows.get_column("class").to_numpy(),
                )
                model_set_thresholds.append({"name": name, "candidate": candidate_name, "candidate_order": candidate_order, "seed": int(seed), **calibration})
                for split in available_splits:
                    rows = grouped.filter(pl.col("split") == split)
                    if not rows.is_empty():
                        rows = rows.with_columns((pl.col("score") >= calibration["threshold"]).alias("prediction"))
                        model_set_per_seed.append({"set_name": name, "candidate": candidate_name, "candidate_order": candidate_order, "seed": seed, "split": split, **_rates(rows)})
    model_set_frame = pl.DataFrame(model_set_per_seed)
    validation = per_seed_frame.filter(pl.col("split") == selection_split)
    if validation.is_empty(): raise ValueError("No validation rows available for ensemble selection.")
    # ``itertools.combinations`` preserves the configured member order.  The
    # configured tie policy, rather than lexical discovery, decides ties.
    scores=validation.group_by("subset", maintain_order=True).agg([pl.col(metric).mean().alias(f"{metric}_mean") for metric in ("precision", "recall", "f1", "pr_auc")] + [pl.col(metric).count().alias(f"{metric}_seed_count") for metric in ("precision", "recall", "f1", "pr_auc")] + [pl.col(selection_metric).count().alias("seed_count")])
    order={"+".join(s):i for i,s in enumerate(subsets)}
    def selection_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        key: list[Any] = [row[f"{selection_metric}_mean"] if row[f"{selection_metric}_mean"] is not None else -math.inf]
        subset = tuple(row["subset"].split("+"))
        for tie_breaker in tie_breakers:
            if tie_breaker == "fewer_members":
                key.append(-len(subset))
            elif tie_breaker == "configured_subset_order":
                key.append(-order[row["subset"]])
        return tuple(key)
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
        "selection.json", "thresholds.json", "global_summary.json",
        "per_seed_summary.parquet", "per_seed_summary.json", "model_sets_summary.json", "model_set_selection.md",
        "pairwise_f1_differences.txt", "pairwise_pr_auc_differences.txt",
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
                [pl.col(metric).mean().alias(f"{metric}_mean") for metric in ("precision", "recall", "f1", "pr_auc")]
                + [pl.col(metric).std(ddof=1).alias(f"{metric}_std") for metric in ("precision", "recall", "f1", "pr_auc")]
                + [pl.col(metric).count().alias(f"{metric}_seed_count") for metric in ("precision", "recall", "f1", "pr_auc")]
                + [pl.col(selection_metric).count().alias("seed_count")]
            ).to_dicts()[0]
            global_summary.append({"subset":subset_name,"split":split,**aggregate})
    _atomic_json(out / "global_summary.json", global_summary)

    summary_by_subset_split = {(row["subset"], row["split"]): row for row in global_summary}
    order={"+".join(s):i for i,s in enumerate(subsets)}
    def ranked_options(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        def test_key(row: Mapping[str, Any]) -> tuple[float, int]:
            value = row.get("test_metric_mean")
            return (float(value) if value is not None else -math.inf, -int(row["configured_order"]))
        ranked = sorted(rows, key=test_key, reverse=True)
        return [{**row, "rank": index} for index, row in enumerate(ranked, 1)]

    options = []
    for subset in subsets:
        subset_name = "+".join(subset)
        selection_row = summary_by_subset_split[(subset_name, selection_split)]
        test_row = summary_by_subset_split.get((subset_name, "test"))
        test_metric_mean = None if test_row is None else test_row.get(f"{selection_metric}_mean")
        test_metric_sd = None if test_row is None else test_row.get(f"{selection_metric}_std")
        options.append({
            "subset": subset_name, "selected": subset_name == selected_name,
            "configured_order": order[subset_name],
            "selection": {"split": selection_split, "metric": selection_metric, **{key: value for key, value in selection_row.items() if key not in {"subset", "split"}}},
            "test": None if test_row is None else {"split": "test", "metric": selection_metric, **{key: value for key, value in test_row.items() if key not in {"subset", "split"}}},
            "test_metric_mean": test_metric_mean, "test_metric_sd": test_metric_sd,
            "test_seed_count": None if test_row is None else test_row.get("seed_count"),
        })
    options = ranked_options(options)
    for option in options:
        option.pop("configured_order", None)

    # Select exactly one candidate per named model set using validation only.
    if model_sets:
        # The selected frame is the sole input to pairwise reports.
        candidate_validation = model_set_frame.filter(pl.col("split") == selection_split)
        candidate_scores = candidate_validation.group_by(["set_name", "candidate", "candidate_order"], maintain_order=True).agg(
            [pl.col(metric).mean().alias(f"{metric}_mean") for metric in ("precision", "recall", "f1", "pr_auc")]
            + [pl.col(metric).count().alias(f"{metric}_seed_count") for metric in ("precision", "recall", "f1", "pr_auc")]
            + [pl.col(selection_metric).count().alias("seed_count")]
        )
        selected_model_set_candidates: dict[str, tuple[str, ...]] = {}
        for name, candidates in model_set_candidates.items():
            rows = candidate_scores.filter(pl.col("set_name") == name)
            candidate_order_map = {"+".join(candidate): index for index, candidate in enumerate(candidates)}
            def candidate_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
                key: list[Any] = [row[f"{selection_metric}_mean"] if row[f"{selection_metric}_mean"] is not None else -math.inf]
                members = tuple(str(row["candidate"]).split("+"))
                for tie_breaker in tie_breakers:
                    if tie_breaker == "fewer_members":
                        key.append(-len(members))
                    elif tie_breaker == "configured_subset_order":
                        key.append(-candidate_order_map[str(row["candidate"])])
                return tuple(key)
            selected_candidate = max(rows.to_dicts(), key=candidate_key)
            selected_candidate_name = str(selected_candidate["candidate"])
            selected_model_set_candidates[name] = tuple(selected_candidate_name.split("+"))
        selected_set_frame = pl.concat(
            [
                model_set_frame.filter((pl.col("set_name") == name) & (pl.col("candidate") == "+".join(members)))
                .with_columns(pl.lit(name).alias("method"))
                for name, members in selected_model_set_candidates.items()
            ], how="vertical"
        ).drop(["set_name", "candidate", "candidate_order"])
        model_set_frame = selected_set_frame

        def aggregate_set_rows(rows: pl.DataFrame, split: str) -> dict[str, Any] | None:
            split_rows = rows.filter(pl.col("split") == split)
            if split_rows.is_empty():
                return None
            return split_rows.select(
                [pl.col(metric).mean().alias(f"{metric}_mean") for metric in ("precision", "recall", "f1", "pr_auc")]
                + [pl.col(metric).std(ddof=1).alias(f"{metric}_std") for metric in ("precision", "recall", "f1", "pr_auc")]
                + [pl.col(metric).count().alias(f"{metric}_seed_count") for metric in ("precision", "recall", "f1", "pr_auc")]
                + [pl.col(selection_metric).count().alias("seed_count")]
            ).to_dicts()[0]

        model_set_rows: list[dict[str, Any]] = []
        for configured_order, (name, allowed_members) in enumerate(model_sets):
            selected_members = selected_model_set_candidates[name]
            rows = model_set_frame.filter(pl.col("method") == name)
            selection_summary = aggregate_set_rows(rows, selection_split)
            test_summary = aggregate_set_rows(rows, "test")
            model_set_rows.append({
                "name": name, "configured_order": configured_order,
                "allowed_members": list(allowed_members), "selected_subset": list(selected_members),
                "selection": {"split": selection_split, "metric": selection_metric, **selection_summary},
                "test": None if test_summary is None else {"split": "test", "metric": selection_metric, **test_summary},
                "test_metric_mean": None if test_summary is None else test_summary.get(f"{selection_metric}_mean"),
                "test_metric_sd": None if test_summary is None else test_summary.get(f"{selection_metric}_std"),
                "test_seed_count": None if test_summary is None else test_summary.get("seed_count"),
                "thresholds": [record for record in model_set_thresholds if record["name"] == name and record["candidate"] == "+".join(selected_members)],
            })
        ranked_model_sets = ranked_options(model_set_rows)
        for row in ranked_model_sets:
            row.pop("configured_order", None)

    else:
        model_set_frame = pl.DataFrame({"method": pl.Series([], dtype=pl.String), "seed": pl.Series([], dtype=pl.Int64), "split": pl.Series([], dtype=pl.String)})
        ranked_model_sets = []

    _atomic_frame(out / "per_seed_summary.parquet", model_set_frame)
    _atomic_json(out / "per_seed_summary.json", model_set_frame.to_dicts())
    if model_sets:
        _atomic_text(out / "pairwise_f1_differences.txt", _pairwise_metric_report(model_set_frame, "f1", "F1"))
        _atomic_text(out / "pairwise_pr_auc_differences.txt", _pairwise_metric_report(model_set_frame, "pr_auc", "PR-AUC"))
    _atomic_json(out / "model_sets_summary.json", ranked_model_sets)
    report_lines = [
        "# Model-set subset selection", "",
        f"Selection: {selection_split} {selection_metric} ({manifest.get('ensemble', {}).get('model_sets_mode', 'fixed')} mode).",
        "Test metrics are reported post hoc and were never used to select subsets.", "",
    ]
    for row in ranked_model_sets:
        report_lines.extend([
            f"## {row['name']}", "",
            f"- Allowed members: {', '.join(row['allowed_members'])}",
            f"- Selected members: {', '.join(row['selected_subset'])}",
            f"- Validation: {json.dumps(row['selection'], sort_keys=True)}",
            f"- Test: {json.dumps(row['test'], sort_keys=True)}", "",
        ])
    _atomic_text(out / "model_set_selection.md", "\n".join(report_lines))
    selected_option = next(option for option in options if option["selected"])
    _atomic_json(out / "selection.json", {
        "split": selection_split, "metric": selection_metric, "selected_subset": selected_name,
        "model_sets_mode": model_sets_mode,
        "selection_summary": selected, "selected_test": selected_option["test"],
        "selected_test_metric_mean": selected_option["test_metric_mean"],
        "selected_test_metric_sd": selected_option["test_metric_sd"],
        "selected_test_seed_count": selected_option["test_seed_count"], "thresholds": selected_thresholds,
        "threshold_calibration": {
            "strategy": "validation_macro_f1", "beta": threshold_beta,
            "split": selection_split, "selection_metric": selection_metric,
            "semantics": "thresholds maximize unweighted fixed-class validation macro-F1; subset selection uses validation metric mean",
        },
        "ranking": {"split": "test", "metric": selection_metric, "semantics": "post-hoc presentation only; no test values affect subset selection", "sample_sd": "ddof=1"},
        "options": options, "model_sets": ranked_model_sets,
    })
    _analysis_event(root, "ensemble", out); return out

def _print_discovery_summary(collection: Mapping[str, Any]) -> None:
    inventory = collection["discovery_inventory"]
    print("Discovery summary:")
    root_manifest = inventory["root_manifest"]
    root_status = root_manifest["status"]
    root_reason = root_manifest.get("reason")
    suffix = f" ({root_reason})" if root_reason else ""
    print(f"  Root manifest: {root_status}{suffix}")
    children = inventory["children"]
    for status in ("read", "not_read", "excluded"):
        rows = [entry for entry in children if entry["status"] == status]
        if not rows:
            continue
        print(f"  {status.replace('_', ' ').title()} directories:")
        for entry in rows:
            reason = f" ({entry['reason']})" if entry.get("reason") else ""
            print(f"    {entry['name']}{reason}")


def analyze(root: str | Path, subdirs: Iterable[str] | None = None, output: str | Path | None = None) -> Path:
    root = Path(root).expanduser().resolve()
    out = Path(output).expanduser().resolve() if output else root.parent / f"{root.name}_analysis"
    collection = collect_sources(root, subdirs, out)
    if _path_overlap(out, root) or any(_path_overlap(out, source["root"]) for source in collection["sources"]):
        raise ValueError(f"Analysis output={out} overlaps a protected aggregate/source path.")
    if out.exists():
        import shutil; shutil.rmtree(out)
    out.mkdir(parents=True)
    attempts = collection["attempts"]
    manifest = {"schema_version": 1, "seeds": list(collection["seeds"]), "phase_order": [r["phase"] for r in attempts.values()], "normalization": dict(collection["normalization"]), "attempts": attempts, "metadata": {"aggregate_root": str(root), "sources": [str(s["manifest_path"]) for s in collection["sources"]], "skipped_records": collection["skipped"], "skipped_sources": collection["skipped_sources"], "discovery_inventory": collection["discovery_inventory"]}}
    _atomic_json(out / "experiment_manifest.json", manifest)
    normalize(out)
    metrics(out)
    summary(out)
    _atomic_json(out / "analysis_manifest.json", {"root": str(root), "sources": [s["name"] for s in collection["sources"]], "seeds": list(collection["seeds"]), "methods": [r["phase"] for r in attempts.values()], "stages": ["normalize", "metrics", "summary"], "skipped_records": collection["skipped"], "skipped_sources": collection["skipped_sources"], "discovery_inventory": collection["discovery_inventory"]})
    _print_discovery_summary(collection)
    return out


def _ensemble_record_matches(record: Mapping[str, Any], pair: tuple[str, str]) -> bool:
    """Match a requested model, keeping root and child phase identities distinct."""
    phase = record.get("phase", "")
    if pair[0] == ".":
        return phase == pair[1]
    return str(phase).split("/", 1)[-1] == pair[1]


_ENSEMBLE_KEYS = {"schema_version", "root", "output_root", "members", "combination", "selection", "evaluated_splits", "allow_singletons", "tie_breakers", "model_sets_mode", "model_sets"}

def _load_ensemble_manifest(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve(); raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, Mapping): raise ValueError(f"Ensemble manifest must be a mapping, got {raw!r}.")
    unknown = sorted(set(raw) - _ENSEMBLE_KEYS)
    if unknown: raise ValueError(f"Ensemble manifest has unknown keys={unknown!r}; allowed={sorted(_ENSEMBLE_KEYS)!r}.")
    missing = sorted((_ENSEMBLE_KEYS - {"evaluated_splits", "model_sets", "model_sets_mode"}) - set(raw))
    if missing: raise ValueError(f"Ensemble manifest is missing required keys={missing!r}.")
    if raw["schema_version"] != 1 or raw["combination"] != "unweighted_mean": raise ValueError(f"Unsupported ensemble schema/combination: schema_version={raw['schema_version']!r}, combination={raw['combination']!r}.")
    members = raw["members"]
    if not isinstance(members, list) or not members: raise ValueError(f"Ensemble members must be a non-empty list, got {members!r}.")
    pairs=[]
    for member in members:
        if not isinstance(member, Mapping) or set(member) != {"subdir", "model"}: raise ValueError(f"Each ensemble member must contain exactly subdir/model, got {member!r}.")
        pair=(member["subdir"], member["model"])
        if not (isinstance(pair[0], str) and _ensemble_source_name(pair[0]) and isinstance(pair[1], str) and _source_name(pair[1])):
            raise ValueError(f"Invalid ensemble member names: {member!r}; subdir must be a safe name or '.', and model must be a non-empty safe name.")
        pairs.append(pair)
    if len(set(pairs)) != len(pairs): raise ValueError(f"Duplicate ensemble members={pairs!r}.")
    selection=raw["selection"]
    if not isinstance(selection, Mapping) or set(selection) != {"scope", "split", "metric", "direction"} or selection.get("scope") != "global" or selection.get("split") != "validation" or selection.get("direction") != "maximize" or selection.get("metric") not in {"f1", "pr_auc"}:
        raise ValueError(f"Ensemble selection must be global validation f1/pr_auc maximize, got {selection!r}.")
    if not isinstance(raw["allow_singletons"], bool): raise ValueError(f"allow_singletons must be boolean, got {raw['allow_singletons']!r}.")
    model_sets_mode = raw.get("model_sets_mode", "fixed")
    if model_sets_mode not in {"fixed", "allowed_members"}: raise ValueError(f"model_sets_mode must be 'fixed' or 'allowed_members', got {model_sets_mode!r}.")
    evaluated_splits = raw.get("evaluated_splits", ["validation", "test"])
    if evaluated_splits != ["validation", "test"]:
        raise ValueError(
            "Ensemble evaluated_splits must explicitly be ['validation', 'test']; "
            f"got {evaluated_splits!r}."
        )
    model_sets = raw.get("model_sets", [])
    if model_sets is None:
        model_sets = []
    if not isinstance(model_sets, list) or (len(model_sets) != 0 and len(model_sets) < 2):
        raise ValueError(f"model_sets must be omitted or a list of at least two mappings, got {model_sets!r}.")
    names: set[str] = set()
    for model_set in model_sets:
        if not isinstance(model_set, Mapping) or set(model_set) != {"name", "members"}:
            raise ValueError(f"Each model_sets entry must contain exactly name/members, got {model_set!r}.")
        name, set_members = model_set["name"], model_set["members"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"model_sets names must be unique non-empty strings, got {name!r}.")
        if not isinstance(set_members, list) or not set_members:
            raise ValueError(f"Model set {name!r} must have a non-empty members list, got {set_members!r}.")
        pairs_in_set: list[tuple[str, str]] = []
        for member in set_members:
            if not isinstance(member, Mapping) or set(member) != {"subdir", "model"}:
                raise ValueError(f"Model set {name!r} members must contain exactly subdir/model, got {member!r}.")
            pair = (member["subdir"], member["model"])
            if not (isinstance(pair[0], str) and _ensemble_source_name(pair[0]) and isinstance(pair[1], str) and _source_name(pair[1])):
                raise ValueError(f"Invalid model set {name!r} member={member!r}; subdir must be a safe name or '.', and model must be a non-empty safe name.")
            if pair in pairs_in_set:
                raise ValueError(f"Model set {name!r} contains duplicate member={pair!r}.")
            pairs_in_set.append(pair)
        names.add(name)
    ties=raw["tie_breakers"]
    if not isinstance(ties, list) or not ties or len(set(ties)) != len(ties) or ties[-1] != "configured_subset_order" or any(x not in {"fewer_members", "configured_subset_order"} for x in ties): raise ValueError(f"Invalid deterministic tie_breakers={ties!r}.")
    return dict(raw) | {
        "_path": path,
        "_pairs": pairs,
        "evaluated_splits": evaluated_splits,
        "model_sets_mode": model_sets_mode,
        "model_sets": model_sets,
    }


def ensemble(manifest: str | Path) -> Path:
    spec = _load_ensemble_manifest(manifest)
    root = Path(spec["root"]).expanduser().resolve(); output = Path(spec["output_root"]).expanduser().resolve()
    if _path_overlap(output, root): raise ValueError(f"Ensemble output={output} overlaps aggregate root={root}; refusing to clear protected data.")
    set_pairs = [
        (member["subdir"], member["model"])
        for model_set in spec["model_sets"]
        for member in model_set["members"]
    ]
    all_pairs = list(dict.fromkeys(spec["_pairs"] + set_pairs))
    collection = collect_sources(
        root,
        sorted({pair[0] for pair in all_pairs}),
        output,
        selected_pairs=all_pairs,
    )
    by_pair={}
    for source in collection["sources"]:
        for pair in all_pairs:
            if pair[0] != source["name"]: continue
            matches=[r for r in source["records"] if _ensemble_record_matches(r, pair)]
            if len(matches) != len(source["seeds"]): raise ValueError(f"Ensemble member {pair!r} does not have exactly one completed attempt per seed.")
            policy=source["normalization"]
            required={"threshold_strategy":"validation_fbeta", "molecule_pooling":"mean", "threshold_scope":"global", "fbeta_beta":1.0}
            if any(policy.get(k) != v for k,v in required.items()): raise ValueError(f"Ensemble member {pair!r} has incompatible normalization policy={policy!r}; required={required!r}.")
            for record in matches:
                record = dict(record)
                version = Path(str(record["version_path"])).expanduser()
                try:
                    _validate_prediction_files(
                        version,
                        str(record.get("artifact_profile", "default")),
                        set(spec["evaluated_splits"]),
                    )
                except (OSError, UnicodeError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
                    raise ValueError(
                        "Manifest-backed ensemble rejected an incomplete prediction artifact: "
                        f"source={source['root']!s}, record={record.get('attempt_id')!r}, "
                        f"phase={record.get('phase')!r}, seed={record.get('seed')!r}, "
                        f"version_path={version!s}, error={exc}"
                    ) from exc
                record["phase"] = f"{pair[0]}/{pair[1]}"
                record["normalization"] = dict(policy)
                by_pair[(pair, int(record["seed"]))] = record
    if len(by_pair) != len(all_pairs)*len(collection["seeds"]): raise ValueError(f"Ensemble selected member records are incomplete: expected pairs={all_pairs!r}, seeds={collection['seeds']!r}.")
    if output.exists():
        import shutil; shutil.rmtree(output)
    output.mkdir(parents=True)
    attempts={f"{r['seed']}:{r['phase']}":r for r in by_pair.values()}
    ensemble_config = {
        "members": [f"{a}/{b}" for a, b in spec["_pairs"]],
        "combination": spec["combination"],
        "selection": spec["selection"],
        "evaluated_splits": spec["evaluated_splits"],
        "allow_singletons": spec["allow_singletons"],
        "tie_breakers": spec["tie_breakers"],
        "model_sets_mode": spec["model_sets_mode"],
        "model_sets": spec["model_sets"],
    }
    shared_normalization = {
        "threshold": 0.5,
        "threshold_strategy": "validation_fbeta",
        "threshold_scope": "global",
        "fbeta_beta": 1.0,
        "molecule_pooling": "mean",
    }
    _atomic_json(output / "experiment_manifest.json", {"schema_version":1, "seeds":list(collection["seeds"]), "phase_order":[f"{a}/{b}" for a,b in spec["_pairs"]], "normalization":shared_normalization, "ensemble": ensemble_config, "attempts":attempts})
    normalize(output)
    result = _ensemble_from_root(output, output)
    _atomic_json(output / "ensemble_manifest.json", {k:v for k,v in spec.items() if not k.startswith("_")})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze all valid immediate child runs in an aggregate root.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--subdirs", nargs="+")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    analyze(args.root, args.subdirs, args.output)
    return 0


def ensemble_main(argv=None):
    parser = argparse.ArgumentParser(description="Run a standalone manifest-driven multi-seed ensemble.")
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args(argv)
    ensemble(args.manifest)
    return 0

if __name__ == "__main__": raise SystemExit(main())
