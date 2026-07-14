"""Cross-config validation for collision energy and other coupled flags."""

from pathlib import Path

from .definitions import EnsembleStageConfig


def validate_ensemble_config(config: EnsembleStageConfig) -> None:
    """
    Validate Stage C ensemble configuration before training starts.

    Checks all constraints that cannot be expressed as dataclass field types
    or defaults: backend validity, filter-mode compatibility, weight
    consistency, threshold ranges, and checkpoint-dir existence.

    Raises ValueError with detailed diagnostics on the first violation.
    """
    # ------------------------------------------------------------------
    # 1. tabular_backend must be valid
    # ------------------------------------------------------------------
    valid_backends = {"tabpfn", "tabicl", "tabfm"}
    if config.tabular_backend not in valid_backends:
        raise ValueError(
            f"EnsembleStageConfig.tabular_backend must be one of "
            f"{sorted(valid_backends)}, got {config.tabular_backend!r}."
        )

    # ------------------------------------------------------------------
    # 2. filter_mode must be valid
    # ------------------------------------------------------------------
    valid_modes = {"gated", "full_coverage", "embedding_extraction"}
    if config.filter_config.filter_mode not in valid_modes:
        raise ValueError(
            f"EnsembleFilterConfig.filter_mode must be one of "
            f"{sorted(valid_modes)}, got {config.filter_config.filter_mode!r}."
        )

    # ------------------------------------------------------------------
    # 3. embedding_extraction requires tabpfn
    # ------------------------------------------------------------------
    if (
        config.filter_config.filter_mode == "embedding_extraction"
        and config.tabular_backend != "tabpfn"
    ):
        raise ValueError(
            f"Embedding extraction filter mode requires TabPFN as the tabular "
            f"backend, but got tabular_backend={config.tabular_backend!r}. "
            f"Set tabular_backend='tabpfn' or change filter_mode to 'gated' "
            f"or 'full_coverage'."
        )

    # ------------------------------------------------------------------
    # 4. weights sum to ~1 (when auto_tune_weights is False)
    # ------------------------------------------------------------------
    if not config.combination_config.auto_tune_weights:
        w_mlp = config.combination_config.w_mlp
        w_tab = config.combination_config.w_tab
        w_sum = w_mlp + w_tab
        if abs(w_sum - 1.0) > 0.001:
            raise ValueError(
                f"EnsembleCombinationConfig weights must sum to ~1.0 when "
                f"auto_tune_weights is False. Got w_mlp={w_mlp}, w_tab={w_tab}, "
                f"sum={w_sum:.6f}. Adjust weights so that w_mlp + w_tab ≈ 1.0, "
                f"or set auto_tune_weights=True to enable automatic tuning."
            )

    # ------------------------------------------------------------------
    # 5. beta must be positive
    # ------------------------------------------------------------------
    beta = config.threshold_config.beta
    if beta <= 0:
        raise ValueError(
            f"EnsembleThresholdConfig.beta must be positive, got {beta}."
        )

    # ------------------------------------------------------------------
    # 6. grid_points must be >= 2
    # ------------------------------------------------------------------
    grid_pts = config.threshold_config.grid_points
    if grid_pts < 2:
        raise ValueError(
            f"EnsembleThresholdConfig.grid_points must be >= 2, "
            f"got {grid_pts}. A grid of at least 2 points is required "
            f"for meaningful threshold optimization."
        )

    # ------------------------------------------------------------------
    # 7. target_recall in valid range (0, 1]
    # ------------------------------------------------------------------
    target_recall = config.filter_config.target_recall
    if not (0.0 < target_recall <= 1.0):
        raise ValueError(
            f"EnsembleFilterConfig.target_recall must be in the range (0.0, 1.0], "
            f"got {target_recall}."
        )

    # ------------------------------------------------------------------
    # 8. min_precision_to_skip in valid range [0, 1] (if not None)
    # ------------------------------------------------------------------
    mpts = config.filter_config.min_precision_to_skip
    if mpts is not None and not (0.0 <= mpts <= 1.0):
        raise ValueError(
            f"EnsembleFilterConfig.min_precision_to_skip must be in [0.0, 1.0] "
            f"or None (to disable skipping), got {mpts}."
        )

    # ------------------------------------------------------------------
    # 9. CV k_folds >= 2 if CV enabled
    # ------------------------------------------------------------------
    if config.cv_config.enabled and config.cv_config.k_folds < 2:
        raise ValueError(
            f"EnsembleCVConfig.k_folds must be >= 2 when CV is enabled, "
            f"got {config.cv_config.k_folds}."
        )

    # ------------------------------------------------------------------
    # 10. mlp_checkpoint_dir must be set and the directory must exist
    # ------------------------------------------------------------------
    if config.mlp_checkpoint_dir is None:
        raise ValueError(
            "EnsembleStageConfig.mlp_checkpoint_dir is required but was not set. "
            "This is the only required field — it must point to the Stage B "
            "MLP output directory."
        )
    ckpt_path = Path(config.mlp_checkpoint_dir)
    if not ckpt_path.is_dir():
        raise ValueError(
            f"EnsembleStageConfig.mlp_checkpoint_dir must point to an existing "
            f"directory, got {str(ckpt_path)!r} which does not exist or is not "
            f"a directory."
        )

    # ------------------------------------------------------------------
    # 11. encoder_checkpoint_dir must exist if explicitly set (non-None)
    # ------------------------------------------------------------------
    if config.encoder_checkpoint_dir is not None:
        enc_path = Path(config.encoder_checkpoint_dir)
        if not enc_path.is_dir():
            raise ValueError(
                f"EnsembleStageConfig.encoder_checkpoint_dir must point to an existing "
                f"directory when set, got {str(enc_path)!r} which does not exist or is not "
                f"a directory. Set to null to inherit from mlp_checkpoint_dir."
            )


def validate_config_compatibility(data_config, model_config) -> None:
    """
    Cross-config validation for collision energy flags.
    Called from every training/inference entry point after both configs are loaded.

    Raises ValueError if the configs contain contradictory energy settings.
    Uses direct attribute access — a stale config object without the new fields
    will raise AttributeError (fail-fast), which is the intended behavior.
    """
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
