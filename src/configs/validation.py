"""Cross-config validation for collision energy and other coupled flags."""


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
