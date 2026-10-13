from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from src.threshold_calibration import calibrate_threshold
from src.training.prediction_schema import reduce_molecule_prediction_rows


def pool_mlp_prediction_frame(
    frame: pl.DataFrame,
    *,
    annotation_path: str | Path,
    split: str,
    threshold: float = 0.5,
) -> pl.DataFrame:
    """Pool a spectrum-keyed wide MLP artifact into molecule-keyed rows.

    MLP execution remains spectrum-level; this reducer is only for the
    persisted publication artifact and averages probabilities before applying
    ``threshold``.  The split annotation is the authoritative spectrum to
    ``mol_label`` mapping.
    """
    if "spectrum_id" not in frame.columns:
        raise ValueError(
            f"Cannot pool MLP split={split!r}: expected spectrum-keyed artifact with "
            f"'spectrum_id', columns={frame.columns!r}."
        )
    if frame["spectrum_id"].null_count():
        raise ValueError(
            f"Cannot pool MLP split={split!r}: null spectrum_id values, "
            f"count={frame['spectrum_id'].null_count()}."
        )
    probability_columns = sorted(c for c in frame.columns if c.startswith("prob_"))
    if not probability_columns:
        raise ValueError(
            f"Cannot pool MLP split={split!r}: no prob_* columns, columns={frame.columns!r}."
        )

    annotation_path = Path(annotation_path)
    if not annotation_path.is_file():
        raise FileNotFoundError(
            f"Cannot pool MLP split={split!r}: annotation mapping does not exist at {annotation_path}."
        )
    annotation = pl.read_parquet(annotation_path)
    required_mapping = {"spectrum_id", "mol_label"}
    missing_mapping = sorted(required_mapping.difference(annotation.columns))
    if missing_mapping:
        raise ValueError(
            f"Cannot pool MLP split={split!r}: annotation {annotation_path} is missing "
            f"columns={missing_mapping!r}, available={annotation.columns!r}."
        )
    if annotation.select(pl.col("spectrum_id").is_null().sum()).item() or annotation.select(pl.col("mol_label").is_null().sum()).item():
        raise ValueError(
            f"Cannot pool MLP split={split!r}: annotation contains null spectrum/mol IDs; "
            f"sample={annotation.filter(pl.col('spectrum_id').is_null() | pl.col('mol_label').is_null()).head(5).to_dicts()!r}."
        )
    ambiguous = annotation.group_by("spectrum_id").agg(
        pl.col("mol_label").n_unique().alias("mol_count")
    ).filter(pl.col("mol_count") != 1)
    if not ambiguous.is_empty():
        raise ValueError(
            f"Cannot pool MLP split={split!r}: spectrum_id has ambiguous molecule mapping; "
            f"sample={ambiguous.head(5).to_dicts()!r}."
        )
    mapping = annotation.select("spectrum_id", "mol_label").unique(subset=["spectrum_id"])
    joined = frame.join(mapping, on="spectrum_id", how="left")
    if joined["mol_label"].null_count():
        missing_rows = joined.filter(pl.col("mol_label").is_null()).select("spectrum_id").head(10).to_dicts()
        raise ValueError(
            f"Cannot pool MLP split={split!r}: {joined['mol_label'].null_count()} prediction rows "
            f"lack a spectrum-to-molecule mapping; sample={missing_rows!r}."
        )

    if joined.is_empty():
        if split == "test":
            metadata_path = annotation_path.with_name("test_meta.json")
            if not metadata_path.is_file():
                raise FileNotFoundError(
                    f"Cannot pool empty MLP test split: zero-population attestation is missing at {metadata_path}."
                )
            metadata = json.loads(metadata_path.read_text())
            if metadata["total"] != 0 or metadata["attested_empty"] is not True:
                raise ValueError(
                    f"Cannot pool empty MLP test split: {metadata_path} does not attest total=0; "
                    f"metadata={metadata!r}."
                )
        schema = {"mol_label": annotation.schema["mol_label"]}
        for probability_column in probability_columns:
            suffix = probability_column.removeprefix("prob_")
            target_column = f"target_{suffix}"
            valid_column = f"valid_{suffix}"
            missing = [c for c in (target_column, valid_column) if c not in frame.columns]
            if missing:
                raise ValueError(
                    f"Cannot pool MLP split={split!r}, class={suffix!r}: missing columns={missing!r}, "
                    f"columns={frame.columns!r}."
                )
            schema[f"target_{suffix}"] = frame.schema[target_column]
            schema[f"pred_{suffix}"] = pl.Int8
            schema[probability_column] = pl.Float32
            schema[f"valid_{suffix}"] = pl.Boolean
        return pl.DataFrame(schema={name: dtype for name, dtype in schema.items()})

    long_parts = []
    for probability_column in probability_columns:
        suffix = probability_column.removeprefix("prob_")
        target_column = f"target_{suffix}"
        valid_column = f"valid_{suffix}"
        missing = [c for c in (target_column, valid_column) if c not in frame.columns]
        if missing:
            raise ValueError(
                f"Cannot pool MLP split={split!r}, class={suffix!r}: missing columns={missing!r}, "
                f"columns={frame.columns!r}."
            )
        long_parts.append(joined.select(
            pl.lit(split).alias("split"),
            pl.col("mol_label"),
            pl.lit(suffix).alias("class"),
            pl.col(probability_column).alias("score"),
            pl.col(target_column).alias("label"),
            pl.col(valid_column).alias("valid"),
        ))
    reduced = reduce_molecule_prediction_rows(
        pl.concat(long_parts, how="vertical"),
        molecule_column="mol_label",
        source_is_molecule_level=False,
        threshold=threshold,
    )

    # Build the legacy wide schema in deterministic class order.
    output = reduced.select("mol_label").unique(maintain_order=True)
    for probability_column in probability_columns:
        suffix = probability_column.removeprefix("prob_")
        class_rows = reduced.filter(pl.col("class") == suffix).select(
            "mol_label",
            pl.col("label").alias(f"target_{suffix}"),
            pl.col("prediction").alias(f"pred_{suffix}"),
            pl.col("score").alias(probability_column),
            pl.col("valid").alias(f"valid_{suffix}"),
        )
        output = output.join(class_rows, on="mol_label", how="left")
    return output


def pool_mlp_prediction_artifacts(
    log_dir: str | Path,
    annotation_dir: str | Path,
    *,
    threshold: float = 0.5,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> None:
    """Rewrite requested MLP artifacts as molecule-level wide frames."""
    root = Path(log_dir)
    annotation_root = Path(annotation_dir)
    pooled_by_split: dict[str, tuple[Path, pl.DataFrame]] = {}
    for split in splits:
        path = root / f"{split}_predictions.parquet"
        if not path.is_file():
            raise ValueError(f"Cannot pool MLP artifacts: missing split artifact at {path}.")
        pooled_by_split[split] = (
            path,
            pool_mlp_prediction_frame(
                pl.read_parquet(path),
                annotation_path=annotation_root / f"{split}.parquet",
                split=split,
                threshold=threshold,
            ),
        )
    # Validate every split before mutating any persisted artifact.
    for path, pooled in pooled_by_split.values():
        pooled.write_parquet(path)



def canonical_mlp_metrics_from_artifacts(
    log_dir: str | Path,
    threshold: float,
    *,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, dict[str, dict]]:
    """Recompute canonical metrics from the final persisted predictions.

    The prediction parquets are the publication source of truth after threshold
    calibration; metrics captured by Lightning before calibration necessarily
    use the configured training threshold and must not be republished.
    """
    from src.common_tabpfn import independent_binary_metrics

    root = Path(log_dir)
    if not splits:
        raise ValueError("Canonical MLP metrics require at least one requested split.")
    paths = {split: root / f"{split}_predictions.parquet" for split in splits}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError(f"Cannot recompute canonical MLP metrics: required final artifacts are missing={missing!r}.")
    schema_source = pl.read_parquet(paths["train"])
    probability_columns = sorted(c for c in schema_source.columns if c.startswith("prob_"))
    if not probability_columns:
        raise ValueError(f"Cannot recompute canonical MLP metrics: train artifact has no prob_* columns, columns={schema_source.columns!r}.")
    result: dict[str, dict[str, dict]] = {}
    for split, path in paths.items():
        frame = pl.read_parquet(path)
        split_metrics: dict[str, dict] = {}
        for probability_column in probability_columns:
            suffix = probability_column.removeprefix("prob_")
            label_column = f"target_{suffix}"
            valid_column = f"valid_{suffix}"
            missing_columns = [column for column in (label_column, valid_column, probability_column) if column not in frame.columns]
            if missing_columns:
                raise ValueError(
                    f"Cannot recompute canonical MLP metrics for split={split!r}, class={suffix!r}: "
                    f"missing columns={missing_columns!r}, columns={frame.columns!r}."
                )
            split_metrics[suffix] = independent_binary_metrics(
                frame[label_column].to_numpy(),
                frame[probability_column].to_numpy(),
                frame[valid_column].to_numpy().astype(bool),
                float(threshold),
            )
        result[split] = split_metrics
    return result


def calibrate_mlp_prediction_artifacts(log_dir: str | Path, beta: float) -> dict:
    """Calibrate wide MLP prediction parquet files from validation only."""
    root = Path(log_dir)
    validation_path = root / "val_predictions.parquet"
    if not validation_path.is_file():
        raise ValueError(f"Cannot calibrate MLP threshold: validation artifact is missing at {validation_path}.")
    val = pl.read_parquet(validation_path)
    probability_columns = sorted(c for c in val.columns if c.startswith("prob_"))
    if not probability_columns:
        raise ValueError(f"Cannot calibrate MLP threshold: validation artifact has no prob_* columns, columns={val.columns!r}.")
    labels = []
    probabilities = []
    masks = []
    class_ids = []
    for probability_column in probability_columns:
        suffix = probability_column.removeprefix("prob_")
        label_column = f"target_{suffix}"
        valid_column = f"valid_{suffix}"
        missing = [column for column in (label_column, valid_column) if column not in val.columns]
        if missing:
            raise ValueError(f"Cannot calibrate MLP threshold for {probability_column}: missing columns={missing!r}, columns={val.columns!r}.")
        labels.append(val[label_column].to_numpy())
        probabilities.append(val[probability_column].to_numpy())
        masks.append(val[valid_column].to_numpy().astype(bool))
        class_ids.append(np.full(val.height, suffix, dtype=object))
    calibration = calibrate_threshold(
        np.concatenate(labels), np.concatenate(probabilities), np.concatenate(masks),
        beta=beta, class_ids=np.concatenate(class_ids),
    )
    calibration.update({"source": "val_predictions.parquet", "scope": "global"})
    missing_splits = [split for split in ("train", "val", "test") if not (root / f"{split}_predictions.parquet").is_file()]
    if missing_splits:
        raise ValueError(f"Cannot calibrate MLP threshold: required final prediction artifacts are missing for splits={missing_splits!r}.")
    for split in ("train", "val", "test"):
        path = root / f"{split}_predictions.parquet"
        frame = pl.read_parquet(path)
        expressions = []
        for probability_column in probability_columns:
            suffix = probability_column.removeprefix("prob_")
            prediction_column = f"pred_{suffix}"
            if probability_column not in frame.columns:
                raise ValueError(
                    f"Cannot calibrate MLP threshold for split={split!r}, class={suffix!r}: "
                    f"missing probability column={probability_column!r}, columns={frame.columns!r}."
                )
            expressions.append((pl.col(probability_column) >= calibration["threshold"]).cast(pl.Int8).alias(prediction_column))
        frame = frame.with_columns(expressions)
        frame.write_parquet(path)
    (root / "threshold_calibration.json").write_text(json.dumps(calibration, indent=2))
    return calibration
