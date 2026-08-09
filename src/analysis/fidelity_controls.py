"""Optional matched random-direction embedding-error control."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def _stream_seed(master_seed: int, seed: int, draw: int, classifier: int = 0) -> int:
    payload = f"v1:{master_seed}:{seed}:{draw}:{classifier}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little", signed=False)


def matched_random_embeddings(
    reference: np.ndarray,
    predicted: np.ndarray,
    *,
    master_seed: int,
    split_seed: int,
    draw_index: int,
    resampling_limit: int,
    norm_tolerance: float,
    cosine_tolerance: float,
    orthogonality_tolerance: float,
    dtype: str = "float32",
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Create vectors with predicted norm and predicted/reference cosine.

    The random component is reproducible per seed/draw and resamples a random
    orthogonal direction on degeneracy; it never clips or silently changes the
    requested cosine.
    """
    ref = np.asarray(reference, dtype=np.float64); pred = np.asarray(predicted, dtype=np.float64)
    if ref.shape != pred.shape or ref.ndim != 2:
        raise ValueError(f"Matched random control requires equal 2-D arrays, reference={ref.shape}, predicted={pred.shape}.")
    rng = np.random.default_rng(_stream_seed(master_seed, split_seed, draw_index))
    result = np.empty_like(pred)
    max_attempts = int(resampling_limit)
    if max_attempts < 1:
        raise ValueError(f"resampling_limit must be positive, got {resampling_limit!r}.")
    for row, (r, p) in enumerate(zip(ref, pred)):
        rn = np.linalg.norm(r); pn = np.linalg.norm(p)
        if rn <= 0 or pn <= 0 or not np.isfinite(rn + pn):
            raise ValueError(f"Cannot match random direction for row={row}: reference_norm={rn}, predicted_norm={pn}.")
        target_cos = float(np.dot(r, p) / (rn * pn))
        if target_cos < -1.0 - cosine_tolerance or target_cos > 1.0 + cosine_tolerance:
            raise ValueError(f"Input cosine is outside the feasible range for row={row}: cosine={target_cos!r}, tolerance={cosine_tolerance!r}.")
        # Floating-point roundoff may move an exactly feasible endpoint a few
        # ulps outside [-1, 1], but requested cosine values are never clipped.
        target_cos = float(np.nextafter(1.0, 0.0) if target_cos >= 1.0 else np.nextafter(-1.0, 0.0) if target_cos <= -1.0 else target_cos)
        unit_ref = r / rn
        accepted = False
        for _attempt in range(max_attempts):
            direction = rng.normal(size=r.shape)
            direction -= np.dot(direction, unit_ref) * unit_ref
            direction_norm = np.linalg.norm(direction)
            if direction_norm <= np.finfo(float).eps:
                continue
            orth = direction / direction_norm
            candidate = pn * (target_cos * unit_ref + np.sqrt(max(0.0, 1.0 - target_cos * target_cos)) * orth)
            candidate_norm = np.linalg.norm(candidate)
            candidate_cos = float(np.dot(candidate, r) / (candidate_norm * rn))
            orth_error = abs(float(np.dot(orth, unit_ref)))
            if abs(candidate_norm - pn) <= norm_tolerance * max(1.0, pn) and abs(candidate_cos - target_cos) <= cosine_tolerance and orth_error <= orthogonality_tolerance:
                result[row] = candidate; accepted = True; break
        if not accepted:
            raise RuntimeError(f"Unable to generate matched random direction for row={row}, split_seed={split_seed}, draw_index={draw_index}, attempts={max_attempts}, target_cosine={target_cos}, target_norm={pn}.")
    cast = result.astype(dtype)
    actual_norm = np.linalg.norm(cast, axis=1); actual_cos = np.sum(cast * ref, axis=1) / (actual_norm * np.linalg.norm(ref, axis=1))
    target_cosines = np.sum(pred * ref, axis=1) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(ref, axis=1))
    target_norms = np.linalg.norm(pred, axis=1)
    qc = {"draw_index": int(draw_index), "mean_cosine": float(actual_cos.mean()), "max_cosine_error": float(np.max(np.abs(actual_cos - target_cosines))), "max_norm_error": float(np.max(np.abs(actual_norm - target_norms)))}
    if qc["max_cosine_error"] > cosine_tolerance or qc["max_norm_error"] > norm_tolerance * max(1.0, float(np.max(target_norms))):
        raise RuntimeError(f"Matched random direction failed post-cast QC: qc={qc!r}, cosine_tolerance={cosine_tolerance!r}, norm_tolerance={norm_tolerance!r}.")
    return cast, qc
