"""
Token-based spectrum builder (Phase 2 of the graph → tokens migration).

This module mirrors the public surface of ``src/data/graph_building/graph_builder.py``
but emits per-spectrum token samples instead of PyG-style graphs.

Each sample contains:
- a variable-length sequence of fragment tokens (``formula`` + continuous features)
- a single CLS / global token carrying per-spectrum info
- an optional precomputed pairwise attention mask

The output of ``iter_tokens`` / ``get_tokens`` is a list of plain dicts with
numpy arrays (no PyG ``Data`` objects, no torch tensors), so the data can be
serialised via ``ndarray.tobytes()`` in the LMDB stage without any pickling.
The output of ``get_tokens_batch`` is a single dict of padded numpy arrays
suitable for direct conversion to ``torch.Tensor`` in a DataLoader worker.

The "fragment formula" column ``cleaned_fragment_formulas`` is expected to
have been reduced by ``prepare_spectral_library()`` to ``F = formula_length``
elements (default 7: ``[H, C, N, O, P, S, Halogen_sum]``). See PLAN §2.1.
"""

from __future__ import annotations

from typing import Iterator, List, Sequence, Union, cast

import numpy as np
import polars as pl

from ...configs import EncoderPretrainDataConfig, FinetuneDataConfig
from ...configs.definitions import DEFAULT_TOKEN_FEATURE_SPEC

# ---------------------------------------------------------------------------
# Public token-feature spec (versioned descriptor — see PLAN §6.3)
# ---------------------------------------------------------------------------

TOKEN_FEATURE_SPEC: dict = DEFAULT_TOKEN_FEATURE_SPEC

# ---------------------------------------------------------------------------
# Type union for data configs that may drive the token builder
# ---------------------------------------------------------------------------

# Note: ``HeadPretrainDataConfig`` is intentionally not included — Stage 2
# uses SMILES, not spectra, and that config does not carry the token-relevant
# fields (``formula_length`` ...). ``mask_logic`` is supplied externally from
# the model config and is no longer a field of the data config.
DataConfigType = Union[EncoderPretrainDataConfig, FinetuneDataConfig]

# ---------------------------------------------------------------------------
# Required input columns (after ``prepare_spectral_library`` has run)
# ---------------------------------------------------------------------------

_BASE_REQUIRED_COLUMNS = [
    "precursor_mz",
    "precursor_formula_array",
    "cleaned_fragment_formulas",
    "cleaned_normalized_intensity",
    "spectrum_DBE",
    "collision_energy_NCE",
    "ion_mode",
    "spectrum_id",
]


def _required_columns(inference: bool) -> List[str]:
    cols = list(_BASE_REQUIRED_COLUMNS)
    if not inference:
        cols.append("mol_label")
    return cols


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sort_fragments_by_intensity(
    formulas: np.ndarray,
    dbe: np.ndarray,
    intensity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sort fragments by descending intensity (stable on ties).

    The full list of fragments is preserved — there is no truncation. The
    ``intensity`` array is expected to be non-negative (normalized); a
    stable sort keeps the relative input order when intensities tie.

    Args:
        formulas: (L, F) int array of fragment formulas.
        dbe: (L,) float array of DBE values per fragment.
        intensity: (L,) float array of (normalized) intensity per fragment.

    Returns:
        (formulas_sorted, dbe_sorted, intensity_sorted) — re-ordered by
        descending intensity.
    """
    L = int(formulas.shape[0])
    if L <= 1:
        return formulas, dbe, intensity
    # ``stable`` sort preserves the relative order of equal-intensity
    # fragments, which is the natural fallback when intensities tie.
    idx = np.argsort(-intensity, kind="stable")
    return formulas[idx], dbe[idx], intensity[idx]


def _build_pairwise_mask(formula: np.ndarray, mask_logic: str) -> np.ndarray:
    """
    Build a per-sample (L, L) ``uint8`` pairwise mask using the same logic as
    ``mask_builders.py`` (numpy implementation, suitable for storage in LMDB).

    The diagonal is included in the output (formula_i >= formula_i is always
    True for formula_dominance / anti_directed_tree; all_to_all is full).
    """
    L = int(formula.shape[0])
    if mask_logic == "none":
        # No pairwise mask stored; LMDB record will carry ``has_mask = 0``.
        return np.zeros((L, L), dtype=np.uint8)

    if L == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    if mask_logic == "all_to_all":
        return np.ones((L, L), dtype=np.uint8)

    if mask_logic not in ("formula_dominance", "anti_directed_tree"):
        raise ValueError(
            f"Unsupported mask_logic for storage mask: '{mask_logic}'. "
            f"Expected one of: formula_dominance, anti_directed_tree, "
            f"all_to_all, none."
        )

    diff = formula[:, None, :] - formula[None, :, :]  # (L, L, F)
    all_pos = (diff >= 0).all(axis=-1)
    if mask_logic == "formula_dominance":
        all_neg = (diff <= 0).all(axis=-1)
        pairwise = all_pos | all_neg
    else:  # anti_directed_tree
        pairwise = all_pos
    return pairwise.astype(np.uint8)


def _build_single_sample(
    *,
    sid: int,
    frag_formulas_raw,
    dbe_raw,
    intensity_raw,
    precursor_mz: float,
    precursor_formula_raw,
    energy: float,
    ion_mode: str,
    mol_label: int | None,
    formula_length: int,
    store_mask: bool,
    mask_logic: str,
) -> dict:
    """
    Build a single per-spectrum token sample.

    All inputs are per-spectrum scalars / lists. Shared per-batch configuration
    (``formula_length``, ``store_mask``, ``mask_logic``) is passed in by the
    caller to keep this helper free of DataFrame access.

    Returns a dict with the same shape as one yield of :func:`iter_tokens`:

    - ``formula``     : ``np.int32[L, F]``
    - ``cont``        : ``np.float32[L, 3]``  (columns: dbe, intensity, mz)
    - ``cls_formula`` : ``np.int32[F]``
    - ``cls_cont``    : ``np.float32[4]``     (precursor_mz, energy, ion_mode_0, ion_mode_1)
    - ``mask``        : ``np.uint8[L, L]`` or ``None``
    - ``spectrum_id`` : ``int``
    - ``mol_label``   : ``int`` or ``None``

    Verbose ``ValueError``s are raised on:
    - ``cleaned_fragment_formulas`` not matching ``formula_length``
    - per-spectrum list-length mismatches (formulas vs. DBE vs. intensity)
    - ``precursor_formula_array`` length != ``formula_length``
    - ``ion_mode`` not in ``{"P", "N"}`` (the offending ``spectrum_id`` is reported)
    """
    # --- Fragment formulas (list of length L, each a length-F array) ---
    if len(frag_formulas_raw) == 0:
        formulas = np.empty((0, formula_length), dtype=np.int32)
    else:
        formulas = np.asarray(frag_formulas_raw, dtype=np.int32)
        if formulas.ndim != 2 or formulas.shape[1] != formula_length:
            raise ValueError(
                f"Fragment formula shape mismatch for spectrum_id={sid}: "
                f"expected shape (L, {formula_length}) but got "
                f"{formulas.shape} from cleaned_fragment_formulas. "
                f"This indicates the upstream reduced-formula column "
                f"does not match formula_length={formula_length}."
            )

    # --- DBE / intensity (length L each) ---
    dbe = np.asarray(dbe_raw, dtype=np.float32)
    intensity = np.asarray(intensity_raw, dtype=np.float32)

    L_actual = int(formulas.shape[0])
    if dbe.shape[0] != L_actual:
        raise ValueError(
            f"Fragment-list length mismatch for spectrum_id={sid}: "
            f"cleaned_fragment_formulas has L={L_actual} entries but "
            f"spectrum_DBE has {dbe.shape[0]} entries. "
            f"Expected these per-spectrum lists to have the same length."
        )
    if intensity.shape[0] != L_actual:
        raise ValueError(
            f"Fragment-list length mismatch for spectrum_id={sid}: "
            f"cleaned_fragment_formulas has L={L_actual} entries but "
            f"cleaned_normalized_intensity has {intensity.shape[0]} "
            f"entries. Expected these per-spectrum lists to have the "
            f"same length."
        )

    # --- Sort fragments by descending intensity (no truncation) ---
    formulas, dbe, intensity = _sort_fragments_by_intensity(
        formulas=formulas,
        dbe=dbe,
        intensity=intensity,
    )
    L = int(formulas.shape[0])

    # --- Continuous features: (L, 3) = [dbe, intensity, mz_placeholder] ---
    cont = np.zeros((L, 3), dtype=np.float32)
    cont[:, 0] = dbe
    cont[:, 1] = intensity
    # cont[:, 2] is m/z; placeholder zero. See PLAN §2.1 — the current
    # spectral library does not yet provide per-fragment m/z.

    # --- CLS formula (precursor formula, reduced to F elements) ---
    cls_formula = np.asarray(precursor_formula_raw, dtype=np.int32).reshape(-1)
    if cls_formula.shape[0] != formula_length:
        raise ValueError(
            f"Precursor formula length mismatch for spectrum_id={sid}: "
            f"expected {formula_length} elements but got "
            f"{cls_formula.shape[0]} from precursor_formula_array. "
            f"Make sure prepare_spectral_library() reduced the formula "
            f"to the same formula_length as data_config.formula_length."
        )

    # --- CLS continuous features: (4,) = [precursor_mz, energy, ion_mode_0, ion_mode_1] ---
    if ion_mode == "P":
        ion_mode_onehot = np.array([1.0, 0.0], dtype=np.float32)
    elif ion_mode == "N":
        ion_mode_onehot = np.array([0.0, 1.0], dtype=np.float32)
    else:
        raise ValueError(
            f"Invalid ion mode: '{ion_mode}' for spectrum_id={sid}. "
            f"Expected 'P' or 'N'."
        )

    cls_cont = np.empty((4,), dtype=np.float32)
    cls_cont[0] = float(precursor_mz)
    cls_cont[1] = float(energy)  # raw NCE, not scaled
    cls_cont[2] = ion_mode_onehot[0]
    cls_cont[3] = ion_mode_onehot[1]

    # --- Optional storage mask ---
    if store_mask and mask_logic != "none" and L > 0:
        mask = _build_pairwise_mask(formula=formulas, mask_logic=mask_logic)
    else:
        mask = None

    return {
        "formula": formulas,
        "cont": cont,
        "cls_formula": cls_formula,
        "cls_cont": cls_cont,
        "mask": mask,
        "spectrum_id": sid,
        "mol_label": mol_label,
    }


def _validate_required_columns(
    data: pl.DataFrame | pl.LazyFrame, required: Sequence[str]
) -> None:
    """Fail fast with a verbose ``ValueError`` listing any missing columns."""
    if isinstance(data, pl.LazyFrame):
        present_columns = data.collect_schema().names()
    else:
        present_columns = data.columns
    missing = [c for c in required if c not in present_columns]
    if missing:
        raise ValueError(
            f"Missing required columns in dataframe: {missing}. "
            f"Present columns: {present_columns}. "
            f"(Did you call prepare_spectral_library() on the input?)"
        )


def _extract_per_spectrum(
    data: pl.DataFrame, inference: bool
) -> dict:
    """
    Bulk-extract per-spectrum values from a (collected) DataFrame.

    Returns a dict with the following keys, each aligned to ``data.height``:
    - ``precursor_mz_list``     : list[float]
    - ``precursor_formula_list``: list[np.ndarray]
    - ``fragment_formula_list``: list[list[np.ndarray]]
    - ``intensity_list``        : list[list[float]]
    - ``dbe_list``              : list[list[float]]
    - ``energies``              : np.ndarray[float32]   (N,)
    - ``ion_modes``             : list[str]
    - ``spectrum_ids``          : np.ndarray[int64]     (N,)
    - ``mol_labels``            : list[int | None]
    """
    precursor_mz_list = data["precursor_mz"].to_list()
    precursor_formula_list = data["precursor_formula_array"].to_list()
    fragment_formula_list = data["cleaned_fragment_formulas"].to_list()
    intensity_list = data["cleaned_normalized_intensity"].to_list()
    dbe_list = data["spectrum_DBE"].to_list()
    energies = data["collision_energy_NCE"].to_numpy().astype(np.float32)
    ion_modes = data["ion_mode"].to_list()
    spectrum_ids = data["spectrum_id"].to_numpy().astype(np.int64)

    if inference:
        mol_labels: list[int | None] = [None] * data.height
    else:
        mol_labels = [int(m) for m in data["mol_label"].to_list()]

    return {
        "precursor_mz_list": precursor_mz_list,
        "precursor_formula_list": precursor_formula_list,
        "fragment_formula_list": fragment_formula_list,
        "intensity_list": intensity_list,
        "dbe_list": dbe_list,
        "energies": energies,
        "ion_modes": ion_modes,
        "spectrum_ids": spectrum_ids,
        "mol_labels": mol_labels,
    }


def _build_samples_from_extracted(
    extracted: dict,
    *,
    formula_length: int,
    store_mask: bool,
    mask_logic: str,
) -> List[dict]:
    """Iterate over the extracted per-spectrum data and build sample dicts."""
    num_spectra = len(extracted["spectrum_ids"])
    samples: List[dict] = []
    for i in range(num_spectra):
        samples.append(
            _build_single_sample(
                sid=int(extracted["spectrum_ids"][i]),
                frag_formulas_raw=extracted["fragment_formula_list"][i],
                dbe_raw=extracted["dbe_list"][i],
                intensity_raw=extracted["intensity_list"][i],
                precursor_mz=extracted["precursor_mz_list"][i],
                precursor_formula_raw=extracted["precursor_formula_list"][i],
                energy=float(extracted["energies"][i]),
                ion_mode=extracted["ion_modes"][i],
                mol_label=extracted["mol_labels"][i],
                formula_length=formula_length,
                store_mask=store_mask,
                mask_logic=mask_logic,
            )
        )
    return samples


def _resolve_token_config(data_config: DataConfigType, mask_logic: str) -> dict:
    """Pull the token-relevant fields off the data config (with non-None guards).

    ``mask_logic`` is supplied externally (from the model config) and is
    threaded through here so token build / mask construction does not have
    to reach into ``data_config.mask_logic``.
    """
    # ``formula_length`` is validated as non-None by the data config
    # ``__post_init__``; we use ``cast`` here only to satisfy the static
    # type checker (these fields are ``Optional[...]`` in the dataclass
    # declaration).
    return {
        "formula_length": int(cast(int, data_config.formula_length)),
        "store_mask": bool(cast(bool, data_config.store_mask)),
        "mask_logic": str(mask_logic),
    }


# ---------------------------------------------------------------------------
# Main iterator
# ---------------------------------------------------------------------------


def iter_tokens(
    data: pl.DataFrame | pl.LazyFrame,
    data_config: DataConfigType,
    mask_logic: str,
    inference: bool = False,
) -> Iterator[dict]:
    """
    Stream per-spectrum token dicts for training or inference.

    Required columns (after ``prepare_spectral_library``):
        ``precursor_mz``, ``precursor_formula_array``, ``cleaned_fragment_formulas``,
        ``cleaned_normalized_intensity``, ``spectrum_DBE``, ``collision_energy_NCE``,
        ``ion_mode``, ``spectrum_id``, and ``mol_label`` (unless ``inference=True``).

    Each yielded dict has the keys:
        - ``formula``       : ``np.int32[L, F]``
        - ``cont``          : ``np.float32[L, 3]``   (columns: dbe, intensity, mz)
        - ``cls_formula``   : ``np.int32[F]``
        - ``cls_cont``      : ``np.float32[4]``      (precursor_mz, energy, ion_mode_0, ion_mode_1)
        - ``mask``          : ``np.uint8[L, L]`` or ``None``
        - ``spectrum_id``   : ``int``
        - ``mol_label``     : ``int`` or ``None``

    Note on ``cont[:, 2]`` (m/z):
        The current spectral library used by this codebase does **not** provide
        per-fragment m/z. The column is therefore reserved as a placeholder
        (zeros) and will be populated by a future per-fragment m/z source.
        See PLAN §2.1.

    Args:
        data: Polars ``DataFrame`` or ``LazyFrame`` with the required columns.
        data_config: ``EncoderPretrainDataConfig`` or ``FinetuneDataConfig``.
        mask_logic: attention-mask construction mode (``"formula_dominance"``,
            ``"anti_directed_tree"``, ``"all_to_all"``, or ``"none"``). Supplied
            externally (from the model config) — not read off ``data_config``.
        inference: If ``True``, the ``mol_label`` column is not required and
            is set to ``None`` in each yielded sample.

    Yields:
        Per-spectrum token dicts (see above).
    """
    cfg = _resolve_token_config(data_config, mask_logic)
    required = _required_columns(inference)

    # ------------------------------------------------------------------
    # Validate column presence
    # ------------------------------------------------------------------
    _validate_required_columns(data, required)

    # Select only the columns we need (and drop anything else to keep memory low)
    data = data.select(required)
    if isinstance(data, pl.LazyFrame):
        data = data.collect()

    num_spectra = data.height
    if num_spectra == 0:
        return

    # ------------------------------------------------------------------
    # Bulk extraction from Polars → Python lists / numpy arrays
    # ------------------------------------------------------------------
    extracted = _extract_per_spectrum(data, inference)

    # ------------------------------------------------------------------
    # Per-spectrum token construction (shared with get_tokens_batch)
    # ------------------------------------------------------------------
    for sample in _build_samples_from_extracted(extracted, **cfg):
        yield sample


def get_tokens(
    data: pl.DataFrame | pl.LazyFrame,
    data_config: DataConfigType,
    mask_logic: str,
    inference: bool = False,
) -> List[dict]:
    """
    Materialize the streaming token iterator into a ``List[dict]``.

    Thin wrapper around :func:`iter_tokens` for callers that need the full
    list in memory (e.g. tests, inference, ad-hoc analyses). For production
    paths that write tokens to LMDB in batches, prefer the streaming
    :func:`iter_tokens` to bound peak memory.
    """
    return list(iter_tokens(data, data_config, mask_logic, inference=inference))


# ---------------------------------------------------------------------------
# Batched variant — DataLoader-style API
# ---------------------------------------------------------------------------


def get_tokens_batch(
    indices: Sequence[int],
    data: pl.DataFrame | pl.LazyFrame,
    data_config: DataConfigType,
    mask_logic: str,
    inference: bool = False,
) -> dict:
    """
    Build a single padded batch of token samples from a list of row indices.

    This is a DataLoader-style convenience wrapper around :func:`iter_tokens`:
    it selects the requested rows from ``data`` and returns one batched dict
    instead of a stream of per-sample dicts. Padding value is zero for both
    ``formula`` and ``cont``; ``padding_mask`` marks the valid (unpadded)
    positions with ``True``, matching the convention used in
    :mod:`src.data.token_building.mask_builders`.

    Required columns (after ``prepare_spectral_library``) are the same as
    :func:`iter_tokens`; ``mol_label`` is required unless ``inference=True``.

    Args:
        indices: Row positions in ``data`` to include in the batch. The
            returned batch preserves the order of ``indices``. Must be
            non-empty (a clear ``ValueError`` is raised otherwise).
        data: Polars ``DataFrame`` or ``LazyFrame`` with the required columns.
        data_config: ``EncoderPretrainDataConfig`` or ``FinetuneDataConfig``.
        inference: If ``True``, the ``mol_label`` column is not required and
            the returned batch omits the ``mol_label`` key.

    Returns:
        A dict with the following keys:

        - ``formula``      : ``np.int32[B, L_max, F]``
        - ``cont``         : ``np.float32[B, L_max, 3]``
        - ``cls_formula``  : ``np.int32[B, F]``
        - ``cls_cont``     : ``np.float32[B, 4]``
        - ``padding_mask`` : ``np.bool_[B, L_max]``  (True = valid token)
        - ``lengths``      : ``np.int64[B]``
        - ``spectrum_id``  : ``np.int64[B]``
        - ``mol_label``    : ``np.int64[B]``  (only when ``inference=False``)
        - ``mask``         : ``np.bool_[B, L_max, L_max]``
          (only when ``data_config.store_mask is True`` and
          ``mask_logic != "none"``)

        ``L_max`` is the maximum of the per-sample ``lengths`` (no
        per-spectrum truncation is applied — every fragment is kept).
    """
    if len(indices) == 0:
        raise ValueError(
            "get_tokens_batch requires a non-empty list of indices. "
            f"Got indices={list(indices)} (length=0)."
        )

    cfg = _resolve_token_config(data_config, mask_logic)
    formula_length: int = cfg["formula_length"]
    store_mask: bool = cfg["store_mask"]

    required = _required_columns(inference)
    _validate_required_columns(data, required)

    # Subset / collect
    if isinstance(data, pl.LazyFrame):
        data = data.collect()

    # ``df[list_of_ints]`` selects rows in the given order (Polars ≥ 1.0).
    # This is the supported alternative to the (not-yet-available) ``.gather``.
    data = data[[int(i) for i in indices]]
    if data.height == 0:
        raise ValueError(
            "get_tokens_batch: no rows found at the requested indices. "
            f"indices={list(indices)}; data height after subsetting is 0."
        )

    extracted = _extract_per_spectrum(data, inference)
    samples = _build_samples_from_extracted(
        extracted,
        formula_length=formula_length,
        store_mask=store_mask,
        mask_logic=mask_logic,
    )

    # ------------------------------------------------------------------
    # Pad and stack into batched arrays
    # ------------------------------------------------------------------
    B = len(samples)
    F = formula_length
    lengths = np.array(
        [int(s["formula"].shape[0]) for s in samples], dtype=np.int64
    )
    L_max = int(lengths.max())

    formula_batch = np.zeros((B, L_max, F), dtype=np.int32)
    cont_batch = np.zeros((B, L_max, 3), dtype=np.float32)
    cls_formula_batch = np.zeros((B, F), dtype=np.int32)
    cls_cont_batch = np.zeros((B, 4), dtype=np.float32)
    padding_mask = np.zeros((B, L_max), dtype=bool)
    spectrum_id_batch = np.empty((B,), dtype=np.int64)

    for i, s in enumerate(samples):
        L = int(lengths[i])
        if L > 0:
            formula_batch[i, :L, :] = s["formula"]
            cont_batch[i, :L, :] = s["cont"]
        cls_formula_batch[i, :] = s["cls_formula"]
        cls_cont_batch[i, :] = s["cls_cont"]
        padding_mask[i, :L] = True
        spectrum_id_batch[i] = int(s["spectrum_id"])

    result: dict = {
        "formula": formula_batch,
        "cont": cont_batch,
        "cls_formula": cls_formula_batch,
        "cls_cont": cls_cont_batch,
        "padding_mask": padding_mask,
        "lengths": lengths,
        "spectrum_id": spectrum_id_batch,
    }

    if not inference:
        result["mol_label"] = np.array(
            [int(s["mol_label"]) for s in samples], dtype=np.int64
        )

    if store_mask and mask_logic != "none":
        # Per-sample pairwise mask is stored as uint8; convert to bool and
        # pad to (L_max, L_max) with False (padded rows/cols must be False).
        mask_batch = np.zeros((B, L_max, L_max), dtype=bool)
        for i, s in enumerate(samples):
            L = int(lengths[i])
            if L > 0 and s["mask"] is not None:
                mask_batch[i, :L, :L] = s["mask"].astype(bool)
        result["mask"] = mask_batch

    return result
