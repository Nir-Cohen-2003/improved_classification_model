"""Cross-config validation for collision energy and other coupled flags."""

from pathlib import Path
from typing import Any, Mapping
import math

from ..model.checkpoint_metadata import CheckpointSource

from .definitions import (
    EncoderPretrainDataConfig,
    FinetuneDataConfig,
    PretrainEncoderTrainingConfig,
)
from ..data.mol_annotation import FLAT_CLASSES
from ..data.run_dir_manager import is_complete_base_split
from ..data.split_manifest import SCHEMA as BITBIRCH_SPLIT_SCHEMA, read_and_validate as validate_split_manifest
from ..data.list_exclusion_manifest import SCHEMA as LIST_EXCLUSION_SCHEMA, validate_list_exclusion_publication


FINETUNE_ENCODER_LOADING_MODES = frozenset(
    {
        "resume",
        "encoder_only",
        "encoder_and_representation_head",
        "strict",
        "finetuned_encoder",
        "finetuned_full",
    }
)


def validate_finetune_data_config_against_checkpoint(
    data_config: FinetuneDataConfig,
    checkpoint_path: CheckpointSource,
    requested_split_dir: Path | str | None = None,
    *,
    mask_logic: str | None = None,
) -> None:
    """Require configured Stage 3 data provenance to match a checkpoint exactly.

    The checkpoint's ``configs_used.json`` is the provenance record written by
    training. The exact canonical split path is mandatory and is compared
    before any checkpoint/model or datamodule side effects. The active
    ``FinetuneDataConfig`` is the sole source of requested data settings.
    """
    if not isinstance(checkpoint_path, CheckpointSource):
        raise TypeError(
            "validate_finetune_data_config_against_checkpoint requires the canonical "
            f"CheckpointSource object; received {type(checkpoint_path).__name__}={checkpoint_path!r}."
        )
    source = checkpoint_path
    checkpoint = source.checkpoint_path
    config_path = source.metadata_path
    payload: Any = source.metadata_payload

    if not isinstance(payload, Mapping) or "data_config" not in payload:
        raise ValueError(
            "Cannot validate Stage 3 checkpoint data compatibility: "
            f"configs_used.json at {str(config_path)!r} has no 'data_config' "
            f"mapping. checkpoint_path={str(checkpoint)!r}, payload_keys="
            f"{list(payload) if isinstance(payload, Mapping) else type(payload).__name__!r}. "
            "The encoder checkpoint's saved data config is required; no fallback "
            "is permitted."
        )

    checkpoint_data_config = payload["data_config"]
    if not isinstance(checkpoint_data_config, Mapping):
        raise ValueError(
            "Cannot validate Stage 3 checkpoint data compatibility: "
            f"'data_config' in {str(config_path)!r} is not a mapping; got "
            f"{type(checkpoint_data_config).__name__}. checkpoint_path={str(checkpoint)!r}."
        )

    requested = (
        Path(requested_split_dir).expanduser().resolve()
        if requested_split_dir is not None
        else None
    )
    if requested is None:
        raise ValueError(
            "Cannot validate Stage 3 checkpoint data compatibility: requested split "
            f"directory was not pre-resolved. checkpoint={str(checkpoint)!r}; "
            "pretrained encoder weights cannot be used without an exact requested split."
        )

    if "resolved_split_dir" not in payload:
        raise ValueError(
            "Cannot validate Stage 3 checkpoint data compatibility: checkpoint "
            f"{str(checkpoint)!r} has no resolved_split_dir provenance; encoder split "
            "is '<missing>', requested split "
            f"is {str(requested)!r}. Historical checkpoints cannot be used because "
            "pretrained encoder weights cannot be used with a different split."
        )
    recorded_raw = payload["resolved_split_dir"]
    if not isinstance(recorded_raw, str) or not recorded_raw:
        raise ValueError(
            "Cannot validate Stage 3 checkpoint data compatibility: checkpoint "
            f"{str(checkpoint)!r} has invalid resolved_split_dir={recorded_raw!r}; "
            "encoder split is invalid, requested split "
            f"is {str(requested)!r}. Pretrained encoder weights cannot be used "
            "with a different split."
        )
    recorded = Path(recorded_raw).expanduser().resolve()
    if not is_complete_base_split(recorded):
        raise ValueError(
            "Cannot validate Stage 3 checkpoint data compatibility: checkpoint "
            f"{str(checkpoint)!r} records encoder split {str(recorded)!r}, but it "
            "does not exist or is not a complete base split; requested split is "
            f"{str(requested)!r}. Pretrained encoder weights cannot be used with "
            "a missing or incomplete split."
        )
    if recorded != requested:
        raise ValueError(
            "Stage 3 encoder checkpoint data compatibility validation failed before "
            f"loading checkpoint {str(checkpoint)!r}: encoder split {str(recorded)!r} "
            f"does not match requested split {str(requested)!r}. Pretrained encoder "
            "weights cannot be used with a different split."
        )

    if data_config.splitting_method == "list_exclusion":
        required = ("split_manifest_schema", "split_manifest_id", "split_publication_id", "split_assignment_digest", "split_source_bytes_sha256", "split_prepared_source_digest", "split_exclusion_keys_digest", "split_preparation_digest")
        missing = [field for field in required if field not in payload]
        if missing:
            raise ValueError(f"Encoder checkpoint {checkpoint!r} has incomplete list_exclusion split provenance: missing={missing}.")
        if payload["split_manifest_schema"] != LIST_EXCLUSION_SCHEMA:
            raise ValueError(f"Encoder checkpoint {checkpoint!r} records list_exclusion schema {payload['split_manifest_schema']!r}, expected {LIST_EXCLUSION_SCHEMA!r}.")
        prepared_path = requested.parent / "base_dataset.parquet"
        if not prepared_path.is_file():
            raise FileNotFoundError(f"list_exclusion canonical prepared source is missing: path={prepared_path}.")
        import polars as pl
        if mask_logic is None:
            raise ValueError("list_exclusion checkpoint preflight requires the current model mask_logic before checkpoint materialization.")
        from ..data.token_datamodule import _cv_base_cache_identity
        current_preparation = _cv_base_cache_identity(Path(data_config.spectral_library_path), data_config, mask_logic)
        live_manifest = validate_list_exclusion_publication(
            requested,
            source_path=data_config.spectral_library_path,
            source_bytes_sha256=current_preparation["source_bytes_sha256"],
            exclusion_csv=data_config.exclusion_list_csv,
            prepared_source=pl.read_parquet(prepared_path),
            preparation_identity=current_preparation["preparation_contract"],
        )
        compare = {
            "split_manifest_id": "manifest_id",
            "split_assignment_digest": "assignment_digest",
            "split_source_bytes_sha256": "source_bytes_sha256",
            "split_prepared_source_digest": "prepared_source_digest",
            "split_exclusion_keys_digest": "exclusion_keys_digest",
            "split_preparation_digest": "preparation_digest",
        }
        for checkpoint_field, manifest_field in compare.items():
            if payload[checkpoint_field] != live_manifest.get(manifest_field):
                raise ValueError(f"Stage 3 list_exclusion split provenance mismatch for {checkpoint_field}: checkpoint={payload[checkpoint_field]!r}, live_split={live_manifest.get(manifest_field)!r}.")
        if live_manifest.get("validation") != "absent":
            raise ValueError(f"list_exclusion split at {requested} does not attest validation absence.")

    if data_config.splitting_method == "bitbirch_stratified":
        required_manifest_fields = {
            "split_manifest_schema": BITBIRCH_SPLIT_SCHEMA,
            "split_publication_id": None,
            "split_manifest_id": None,
            "split_assignment_digest": None,
        }
        missing_manifest = [name for name in required_manifest_fields if name not in payload]
        if missing_manifest:
            raise ValueError(
                f"Encoder checkpoint {checkpoint!r} has incomplete BitBirch split provenance: "
                f"missing={missing_manifest}. Historical checkpoints cannot be used."
            )
        if payload["split_manifest_schema"] != BITBIRCH_SPLIT_SCHEMA:
            raise ValueError(f"Encoder checkpoint {checkpoint!r} records split schema {payload['split_manifest_schema']!r}, expected {BITBIRCH_SPLIT_SCHEMA!r}; pretrained encoder weights cannot be used with a different split.")
        live_manifest = validate_split_manifest(requested, expected_config={
            "seed": int(data_config.splitting_seed),
            "test_fraction": float(data_config.test_fraction),
            "validate_fraction": float(data_config.val_fraction),
            "bitbirch_threshold": float(data_config.bitbirch_threshold),
            "bitbirch_fp_kind": data_config.bitbirch_fp_kind,
            "bitbirch_fp_size": int(data_config.bitbirch_fp_size),
            "bitbirch_branching_factor": int(data_config.bitbirch_branching_factor),
            "bitbirch_tolerance": float(data_config.bitbirch_tolerance),
        })
        manifest_fields = {
            "split_publication_id": "publication_id",
            "split_manifest_id": "manifest_id",
            "split_assignment_digest": "assignment_digest",
        }
        for checkpoint_field, manifest_field in manifest_fields.items():
            if payload[checkpoint_field] != live_manifest[manifest_field]:
                raise ValueError(
                    f"Stage 3 encoder checkpoint split provenance mismatch for {checkpoint_field}: "
                    f"checkpoint={payload[checkpoint_field]!r}, live_split={live_manifest[manifest_field]!r}. "
                    "Pretrained encoder weights cannot be used with a different split."
                )

    fields = [
        ("spectral_library_path", "spectral library source file"),
        ("splitting_method", "split method"),
    ]
    if data_config.splitting_method != "list_exclusion":
        fields.append(("splitting_seed", "split seed"))
    missing_fields = [
        field_name for field_name, _ in fields if field_name not in checkpoint_data_config
    ]
    if missing_fields:
        raise ValueError(
            "Cannot validate Stage 3 checkpoint data compatibility: saved "
            f"data_config at {str(config_path)!r} is missing required fields "
            f"{missing_fields!r}. checkpoint_path={str(checkpoint)!r}; required "
            "fields are spectral_library_path (spectral library source file), "
            "splitting_method, and splitting_seed."
        )

    active_values = {
        "spectral_library_path": data_config.spectral_library_path,
        "splitting_method": data_config.splitting_method,
        "splitting_seed": data_config.splitting_seed,
    }

    mismatches = []
    for field_name, description in fields:
        active_value = active_values[field_name]
        checkpoint_value = checkpoint_data_config[field_name]
        if active_value != checkpoint_value:
            mismatches.append(
                f"{field_name} ({description}): active_config={active_value!r}, "
                f"checkpoint={checkpoint_value!r}"
            )
    if mismatches:
        raise ValueError(
            "Stage 3 encoder checkpoint data compatibility validation failed before "
            "loading encoder weights: the configured FinetuneDataConfig must describe "
            "the same data as the "
            f"encoder checkpoint at {str(checkpoint)!r}. Mismatching fields: "
            + "; ".join(mismatches)
            + ". An encoder checkpoint trained with a different spectral library "
            "source file or split assignment cannot be used."
        )


def validate_list_exclusion_training_contract(data_config: FinetuneDataConfig, training_config: Any) -> None:
    """Require the one-shot no-validation route to use its configured threshold."""
    if data_config.splitting_method != "list_exclusion":
        return
    if training_config.threshold_strategy != "fixed":
        raise ValueError(
            "list_exclusion has no validation/calibration population; expected "
            f"threshold_strategy='fixed', actual={training_config.threshold_strategy!r}."
        )


def validate_list_exclude_cv_training_contract(
    data_config: FinetuneDataConfig,
    model_config: Any,
    training_config: Any,
    *,
    checkpoint_manifest_path: Path | str | None = None,
) -> None:
    """Validate the CV-only classifier boundary before model/datamodule setup.

    CV has no classifier validation population, so accepting an ordinary
    backend or validation-calibrated threshold here would silently leak the
    excluded population into fitting/report policy.
    """
    if data_config.splitting_method != "list_exclude_cv":
        return
    classifier = model_config.classifier
    actual_type = classifier.classifier_type
    if actual_type != "tabpfn":
        raise ValueError(
            "list_exclude_cv finetuning supports only classifier_type='tabpfn'; "
            f"actual={actual_type!r}. MLP/end-to-end and other frozen backends are unsupported."
        )
    if model_config.model_kind != "spectral_token":
        raise ValueError(
            "list_exclude_cv requires model_kind='spectral_token' with a frozen encoder feature path; "
            f"actual={model_config.model_kind!r}."
        )
    if training_config.threshold_strategy != "fixed":
        raise ValueError(
            "list_exclude_cv has no classifier validation/calibration population; "
            "expected threshold_strategy='fixed', "
            f"actual={training_config.threshold_strategy!r}."
        )
    manifest = checkpoint_manifest_path or training_config.cv_checkpoint_manifest
    if not manifest:
        raise ValueError(
            "list_exclude_cv finetuning requires cv_checkpoint_manifest identifying the complete fold set; "
            "a single checkpoint_path is not a valid fallback."
        )
    manifest_path = Path(manifest)
    if not manifest_path.is_file():
        raise ValueError(f"list_exclude_cv cv_checkpoint_manifest is not a readable file: path={str(manifest_path)!r}.")
    from ..training.cv_artifacts import validate_cv_checkpoint_set
    checkpoint_set = validate_cv_checkpoint_set(
        manifest_path,
        expected_folds=data_config.cv_folds,
        expected_manifest_sha256=training_config.cv_checkpoint_manifest_sha256,
    )
    from ..training.cv_embedding_cache import validate_cv_embedding_cache
    from ..training.stage1_export import resolve_cv_feature_selection
    profiles = []
    for member in checkpoint_set.members:
        cache_path = member.cache_manifest_path
        if cache_path is None:
            raise ValueError(f"CV checkpoint fold={member.fold_id} has no v2 cache manifest during config validation.")
        cache_payload = validate_cv_embedding_cache(cache_path, expected_checkpoint_sha256=member.checkpoint_sha256, expected_metadata_sha256=member.metadata_sha256)
        profiles.append(cache_payload["profile"])
    resolve_cv_feature_selection(profiles, classifier.embedding_source, classifier.cv_embedding_target)
    if training_config.checkpoint_path is not None:
        raise ValueError(
            "list_exclude_cv cannot combine cv_checkpoint_manifest with checkpoint_path; "
            f"checkpoint_path={training_config.checkpoint_path!r}."
        )
    if classifier.output_mode not in {"categorical", "independent_binary"}:
        raise ValueError(
            "list_exclude_cv supports TabPFN output_mode='categorical' or 'independent_binary'; "
            f"actual={classifier.output_mode!r}."
        )
    if classifier.cv_embedding_target is not None and (
        not isinstance(classifier.cv_embedding_target, str)
        or not classifier.cv_embedding_target.strip()
    ):
        raise ValueError(
            "list_exclude_cv cv_embedding_target must be None or a non-empty target name; "
            f"actual={classifier.cv_embedding_target!r}."
        )
    if model_config.classifier.embedding_source in {"head", "last_hidden_layer"} and training_config.load_mode not in {"encoder_and_representation_head", "strict", "finetuned_full", "resume"}:
        raise ValueError(
            "list_exclude_cv head-derived embeddings require a source-appropriate coupled/restored load mode; "
            f"embedding_source={model_config.classifier.embedding_source!r}, load_mode={training_config.load_mode!r}."
        )
    if isinstance(classifier.cv_encoder_mix_weight, bool) or not math.isfinite(float(classifier.cv_encoder_mix_weight)) or not 0 <= float(classifier.cv_encoder_mix_weight) <= 1:
        raise ValueError(
            "list_exclude_cv cv_encoder_mix_weight must be finite and in [0,1]; "
            f"actual={classifier.cv_encoder_mix_weight!r}."
        )


def validate_stage1_target_contract(
    data_config: EncoderPretrainDataConfig,
    training_config: PretrainEncoderTrainingConfig,
) -> None:
    """Validate the Stage-1 data target and optional all-class slice together.

    ``target_class`` belongs to the data configuration because it controls the
    generated class annotation and its target policy.  ``target_classes`` is a
    training-time, ordered projection of an ``all_classes`` vector.
    """
    annotation = training_config.train_annotation
    expected = tuple(FLAT_CLASSES)
    if annotation == "class":
        target_class = data_config.target_class
        if (
            not isinstance(target_class, str)
            or not target_class.strip()
            or target_class not in expected
        ):
            raise ValueError(
                "Stage-1 scalar class target is invalid: "
                f"target_class={target_class!r}, train_annotation={annotation!r}; "
                f"expected a non-empty known class name from FLAT_CLASSES={list(expected)!r}."
            )
        return

    if annotation != "all_classes":
        return

    target_classes = training_config.target_classes
    if target_classes is None:
        return
    if not isinstance(target_classes, list):
        raise ValueError(
            "Stage-1 all_classes target slice must be a list or None: "
            f"target_classes={target_classes!r}, train_annotation={annotation!r}; "
            f"expected an ordered list of names from FLAT_CLASSES={list(expected)!r}."
        )
    if not target_classes:
        raise ValueError(
            "Stage-1 all_classes target slice must be non-empty: "
            f"target_classes={target_classes!r}, train_annotation={annotation!r}; "
            f"expected one or more names from FLAT_CLASSES={list(expected)!r}."
        )

    empty_values = [
        value
        for value in target_classes
        if not isinstance(value, str) or not value.strip()
    ]
    duplicates = []
    for index, value in enumerate(target_classes):
        if any(value == prior for prior in target_classes[:index]) and value not in duplicates:
            duplicates.append(value)
    unknown_values = [
        value
        for value in target_classes
        if isinstance(value, str) and value.strip() and value not in expected
    ]
    if empty_values or duplicates or unknown_values:
        raise ValueError(
            "Stage-1 all_classes target slice is invalid: "
            f"target_classes={target_classes!r}, train_annotation={annotation!r}; "
            f"empty_or_non_string={empty_values!r}, duplicates={duplicates!r}, "
            f"unknown={unknown_values!r}, expected ordered names from "
            f"FLAT_CLASSES={list(expected)!r}."
        )


def validate_config_compatibility(data_config, model_config) -> None:
    """
    Cross-config validation for collision energy flags.
    Called from every training/inference entry point after both configs are loaded.

    Raises ValueError if the configs contain contradictory energy settings.
    Uses direct attribute access — a stale config object without the new fields
    will raise AttributeError (fail-fast), which is the intended behavior.
    """
    if hasattr(model_config, "classifier"):
        weight = model_config.classifier.cv_encoder_mix_weight
        if data_config.splitting_method != "list_exclude_cv" and float(weight) != 0.0:
            raise ValueError(
                "cv_encoder_mix_weight is only meaningful for splitting_method='list_exclude_cv'; "
                f"actual splitting_method={data_config.splitting_method!r}, weight={weight!r}."
            )
        if not math.isfinite(float(weight)):
            raise ValueError(f"cv_encoder_mix_weight must be finite; actual={weight!r}.")

    mode = model_config.use_collision_energy
    if mode == "always" and not data_config.filter_collision_energy:
        raise ValueError(
            "Contradictory collision energy configuration: "
            f"use_collision_energy={mode!r} requires "
            f"filter_collision_energy=True, but got "
            f"filter_collision_energy={data_config.filter_collision_energy}. "
            "Mode 'always' consumes the energy slot for every spectrum, so "
            "spectra without collision energy must be filtered out. "
            "Use 'when_available' to retain spectra lacking energy, or set "
            "filter_collision_energy=True."
        )
    # "never" and "when_available": no filter constraint.
