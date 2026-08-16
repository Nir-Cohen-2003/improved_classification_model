"""Strict loader for cached predicted/target embeddings used by analyses."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import polars as pl


def digest(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Cannot fingerprint missing artifact {path}.")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON at {path}: {exc}.") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected JSON mapping at {path}, got {value!r}.")
    return value


def resolve(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def vector(value: Any, *, identifier: Any, field: str) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} for identifier={identifier!r} is not numeric: {value!r}.") from exc
    if result.size == 0 or not np.isfinite(result).all():
        raise ValueError(f"{field} for identifier={identifier!r} is empty/non-finite: {value!r}.")
    return result


def _vectors(path: Path, column: str, label: str, dimension: int) -> pl.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} parquet {path}.")
    frame = pl.read_parquet(path)
    missing = sorted({"spectrum_id", column} - set(frame.columns))
    if missing:
        raise ValueError(f"{label} {path} missing columns={missing!r}; columns={frame.columns!r}.")
    if frame["spectrum_id"].null_count() or frame["spectrum_id"].n_unique() != frame.height:
        raise ValueError(f"{label} {path} has null or duplicate spectrum_id; rows={frame.height}.")
    dims = {vector(v, identifier=i, field=column).size for i, v in zip(frame["spectrum_id"], frame[column])}
    if dims != {dimension}:
        raise ValueError(f"{label} {path} dimensions={sorted(dims)!r}, expected [{dimension}].")
    return frame


def _mapping(path: Path) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    missing = sorted({"spectrum_id", "base_inchikey", "precursor_mz"} - set(frame.columns))
    if missing:
        raise ValueError(f"Split mapping {path} missing columns={missing!r}; columns={frame.columns!r}.")
    selected = frame.select(["spectrum_id", "base_inchikey", "precursor_mz"])
    if selected.null_count().row(0) != (0, 0, 0) or selected["spectrum_id"].n_unique() != selected.height:
        raise ValueError(f"Split mapping {path} has null/duplicate identity fields; rows={selected.height}.")
    return selected


def load_cached_embeddings(config: Mapping[str, Any], config_file: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = resolve(config["normal_root"], Path.cwd())
    phase, version = config["pretraining_phase"], config["pretraining_version"]
    seeds, splits = config["seeds"], config["splits"]
    target_annotation, target_column = config["target_annotation"], config["target_embedding_column"]
    if "embedding_dimension" not in config:
        raise ValueError(
            f"Embedding configuration at {config_file} is missing required key 'embedding_dimension'; "
            "the loader will not assume a default dimension."
        )
    dimension = config["embedding_dimension"]
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError(
            f"Embedding configuration at {config_file} has invalid embedding_dimension={dimension!r}; "
            "expected a positive integer."
        )
    output: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    for seed in seeds:
        run_dir = root / f"seed_{seed}_{phase}" / version
        used_path = run_dir / "configs_used.json"
        used = read_json(used_path)
        resolved = used["resolved_split_dir"]
        split_dir = resolve(resolved, Path.cwd())
        manifest_path = run_dir / "precomputed_embeddings" / "manifest.json"
        manifest = read_json(manifest_path)
        if manifest["split_dir"] != str(split_dir):
            raise ValueError(f"Cache manifest {manifest_path} split_dir={manifest.get('split_dir')!r} disagrees with {split_dir!s}.")
        if not isinstance(manifest.get("output_dim"), int) or manifest["output_dim"] < 1:
            raise ValueError(f"Cache manifest {manifest_path} has invalid output_dim={manifest.get('output_dim')!r}.")
        seed_prov = {"seed": seed, "run_dir": str(run_dir), "configs_used": str(used_path), "configs_used_sha256": digest(used_path), "manifest": str(manifest_path), "manifest_sha256": digest(manifest_path), "resolved_split_dir": str(split_dir), "source_library": used["data_config"]["spectral_library_path"]}
        for requested in splits:
            split_name = "val" if requested == "validation" else requested
            mapping_path = split_dir / f"{split_name}_base.parquet"
            target_path = split_dir / target_annotation / f"{split_name}.parquet"
            cache_path = run_dir / "precomputed_embeddings" / f"{split_name}_embeddings.parquet"
            mapping = _mapping(mapping_path)
            predicted = _vectors(cache_path, config["embedding_column"], "Predicted embedding cache", dimension)
            target = _vectors(target_path, target_column, "Target embedding annotation", dimension)
            ids = set(predicted["spectrum_id"].to_list())
            if ids != set(target["spectrum_id"].to_list()) or ids != set(mapping["spectrum_id"].to_list()):
                raise ValueError(f"Input IDs disagree for seed={seed}, split={requested}; rows predicted={len(ids)}, target={target.height}, mapping={mapping.height}.")
            joined = predicted.join(mapping, on="spectrum_id", how="inner", validate="1:1").join(target.select(["spectrum_id", target_column]), on="spectrum_id", how="inner", validate="1:1")
            # A molecule annotation is the target for every spectrum of that molecule; reject
            # inconsistent rows before any cosine or averaging can silently mix targets.
            target_by_molecule: dict[Any, np.ndarray] = {}
            for row in joined.select(["spectrum_id", "base_inchikey", target_column]).to_dicts():
                molecule = row["base_inchikey"]
                current = vector(row[target_column], identifier=f"{seed}/{requested}/{row['spectrum_id']}", field=target_column)
                previous = target_by_molecule.get(molecule)
                if previous is not None and not np.array_equal(previous, current):
                    raise ValueError(
                        f"Target embedding mismatch within molecule={molecule!r}, seed={seed}, split={requested}: "
                        f"spectrum_id={row['spectrum_id']!r} differs from the first target vector; "
                        f"target_column={target_column!r}."
                    )
                target_by_molecule[molecule] = current
            joined = joined.with_columns([pl.lit(seed).alias("seed"), pl.lit(requested).alias("split")])
            output.append({"seed": seed, "split": requested, "frame": joined, "split_dir": split_dir, "run_dir": run_dir, "configs_used": used, "mapping_path": mapping_path, "target_path": target_path, "cache_path": cache_path})
        seed_prov["splits"] = {s["split"]: {"mapping": str(s["mapping_path"]), "mapping_sha256": digest(s["mapping_path"]), "target": str(s["target_path"]), "target_sha256": digest(s["target_path"]), "cache": str(s["cache_path"]), "cache_sha256": digest(s["cache_path"]), "rows": s["frame"].height} for s in output if s["seed"] == seed}
        provenance.append(seed_prov)
    if len(set(str(item["configs_used"]["data_config"]["spectral_library_path"]) for item in output)) != 1:
        raise ValueError("Configured seeds do not use one compatible spectral_library_path.")
    return output, {"config": str(config_file), "config_sha256": digest(config_file), "seeds": provenance}
