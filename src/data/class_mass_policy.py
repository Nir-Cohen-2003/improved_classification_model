"""Pure, dependency-leaf policy for masking SMARTS class labels by mass."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

UNIVERSAL_MASK_POLICY_VERSION = "canonical-neutral-exact-mass-v1"
TARGET_MASK_POLICY_VERSION = "class-annotation-mass-mask-v1"


def _value(config: object | Mapping[str, Any], name: str) -> Any:
    if isinstance(config, Mapping):
        return config[name] if name in config else None
    return getattr(config, name, None)


def _mass_value(value: Any, source: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Configured mass bound {source}={value!r} is not numeric; expected finite positive mass.")
    try:
        mass = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Configured mass bound {source}={value!r} is not numeric; expected finite positive mass.") from exc
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError(f"Configured mass bound {source}={value!r} is invalid; expected finite positive mass.")
    return mass


def _supported_bound_keys() -> set[str]:
    """Return class aliases accepted by both universal and target policies."""
    # Import lazily because mol_annotation imports this policy module.
    from .mol_annotation import CLASS_TO_TOPLEVEL, FLAT_CLASSES

    return set(FLAT_CLASSES) | set(CLASS_TO_TOPLEVEL.values()) | {"global"}


def _validate_bound_key(section: str, name: object, value: object, supported: set[str]) -> None:
    if name not in supported:
        raise ValueError(
            f"Unsupported {section} key={name!r} value={value!r}; "
            f"supported classes/aliases={sorted(supported)!r}."
        )


def validate_configured_mass_values(config: object | Mapping[str, Any]) -> None:
    """Validate all configured masses and reject unknown class keys.

    Validation includes entries shadowed by precedence, so a typo cannot be
    hidden by a more specific or global bound.
    """
    supported = _supported_bound_keys()
    maxes = _value(config, "per_class_max_mass")
    elemental = _value(config, "per_class_elemental_bounds")
    if maxes is not None:
        if not isinstance(maxes, Mapping):
            raise ValueError(f"per_class_max_mass must be a mapping, got {type(maxes).__name__}: {maxes!r}")
        for name, mass in maxes.items():
            _validate_bound_key("per_class_max_mass", name, mass, supported)
            _mass_value(mass, f"per_class_max_mass[{name!r}]")
    if elemental is not None:
        if not isinstance(elemental, Mapping):
            raise ValueError(f"per_class_elemental_bounds must be a mapping, got {type(elemental).__name__}: {elemental!r}")
        for name, bounds in elemental.items():
            _validate_bound_key("per_class_elemental_bounds", name, bounds, supported)
            if not isinstance(bounds, Mapping):
                raise ValueError(f"per_class_elemental_bounds[{name!r}] must be a mapping, got {type(bounds).__name__}: {bounds!r}")
            if "max_mass" in bounds and bounds["max_mass"] is not None:
                _mass_value(bounds["max_mass"], f"per_class_elemental_bounds[{name!r}]['max_mass']")


def _maps(config: object | Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    validate_configured_mass_values(config)
    maxes = _value(config, "per_class_max_mass")
    elemental = _value(config, "per_class_elemental_bounds")
    return (maxes if isinstance(maxes, Mapping) else {}), (elemental if isinstance(elemental, Mapping) else {})


def _elemental_max(elemental: Mapping[str, Any], key: str) -> float | None:
    if key not in elemental:
        return None
    bounds = elemental[key]
    if "max_mass" not in bounds or bounds["max_mass"] is None:
        return None
    return _mass_value(bounds["max_mass"], f"per_class_elemental_bounds[{key!r}]['max_mass']")


def resolve_all_class_max_mass(config: object | Mapping[str, Any], class_name: str, class_to_toplevel: Mapping[str, str]) -> float | None:
    """Resolve all-class bound: exact class, exact elemental, top-level, top-level elemental."""
    maxes, elemental = _maps(config)
    top = class_to_toplevel[class_name]
    if class_name in maxes:
        return _mass_value(maxes[class_name], f"per_class_max_mass[{class_name!r}]")
    exact_elemental = _elemental_max(elemental, class_name)
    if exact_elemental is not None:
        return exact_elemental
    if top in maxes:
        return _mass_value(maxes[top], f"per_class_max_mass[{top!r}]")
    return _elemental_max(elemental, top)


def resolve_all_class_bounds(config: object | Mapping[str, Any], class_names: Sequence[str], class_to_toplevel: Mapping[str, str]) -> list[float | None]:
    return [resolve_all_class_max_mass(config, name, class_to_toplevel) for name in class_names]


def resolve_single_class_max_mass(config: object | Mapping[str, Any], target_class: str) -> float | None:
    """Resolve single-class bound: global, target, elemental global, elemental target."""
    maxes, elemental = _maps(config)
    if "global" in maxes:
        return _mass_value(maxes["global"], "per_class_max_mass['global']")
    if target_class in maxes:
        return _mass_value(maxes[target_class], f"per_class_max_mass[{target_class!r}]")
    global_elemental = _elemental_max(elemental, "global")
    if global_elemental is not None:
        return global_elemental
    return _elemental_max(elemental, target_class)


def mask_all_classes_vector(vector: Sequence[float], canonical_mass: float, class_names: Sequence[str], bounds: Sequence[float | None]) -> list[float]:
    """Mask configured positive bits; bound comparisons are inclusive at equality."""
    if len(vector) != len(class_names) or len(bounds) != len(class_names):
        raise ValueError(f"Universal label ABI mismatch: vector={len(vector)}, class_names={len(class_names)}, bounds={len(bounds)}.")
    mass = _mass_value(canonical_mass, "canonical_mass")
    result = [float(value) for value in vector]
    for idx, bound in enumerate(bounds):
        if bound is not None and mass > bound and result[idx] > 0:
            result[idx] = 0.0
    return result


def mask_single_class_vector(vector: Sequence[float], canonical_mass: float, max_mass: float | None) -> list[float]:
    """Apply the fixed [positive, negative] ABI; out-of-bound positives are unknown [0,0]."""
    if len(vector) != 2:
        raise ValueError(f"Single-class label ABI mismatch: expected vector length 2, got {len(vector)} and vector={list(vector)!r}.")
    mass = _mass_value(canonical_mass, "canonical_mass")
    result = [float(vector[0]), float(vector[1])]
    if max_mass is not None and mass > max_mass and result[0] > 0:
        return [0.0, 0.0]
    return result


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)


def policy_fingerprint(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def universal_policy_payload(config: object | Mapping[str, Any], class_names: Sequence[str], class_to_toplevel: Mapping[str, str]) -> dict[str, Any]:
    bounds = resolve_all_class_bounds(config, class_names, class_to_toplevel)
    return {"schema": UNIVERSAL_MASK_POLICY_VERSION, "class_names": list(class_names), "effective_max_mass": bounds}


def universal_policy_fingerprint(config: object | Mapping[str, Any], class_names: Sequence[str], class_to_toplevel: Mapping[str, str]) -> str:
    return policy_fingerprint(universal_policy_payload(config, class_names, class_to_toplevel))


def target_policy_payload(config: object | Mapping[str, Any], annotation_type: str, class_names: Sequence[str], class_to_toplevel: Mapping[str, str], target_class: str | None = None) -> dict[str, Any]:
    if annotation_type == "class":
        if target_class is None:
            raise ValueError("Class annotation policy requires target_class.")
        return {"schema": TARGET_MASK_POLICY_VERSION, "annotation_type": "class", "target_class": target_class, "effective_max_mass": resolve_single_class_max_mass(config, target_class), "vector_shape": [2]}
    if annotation_type == "all_classes":
        return {"schema": TARGET_MASK_POLICY_VERSION, "annotation_type": "all_classes", "universal_policy": universal_policy_payload(config, class_names, class_to_toplevel), "vector_shape": [len(class_names)]}
    return {"schema": TARGET_MASK_POLICY_VERSION, "annotation_type": annotation_type}


def target_policy_fingerprint(config: object | Mapping[str, Any], annotation_type: str, class_names: Sequence[str], class_to_toplevel: Mapping[str, str], target_class: str | None = None) -> str:
    return policy_fingerprint(target_policy_payload(config, annotation_type, class_names, class_to_toplevel, target_class))


# Explicit aliases for callers that prefer an operation-oriented name.
mask_universal_vector = mask_all_classes_vector
mask_class_vector = mask_single_class_vector
resolve_class_max_mass = resolve_single_class_max_mass
resolve_effective_all_class_max_mass = resolve_all_class_max_mass
resolve_effective_single_class_max_mass = resolve_single_class_max_mass
