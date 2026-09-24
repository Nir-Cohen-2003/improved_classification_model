"""this file holds functions relevant to molecular labeling- taking a smiles and adding some label, be it fingerprint, amphetamine or not, or any other molecular label."""

import hashlib
import json
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import polars as pl
from nvmolkit.substructure import hasSubstructMatch
from parallel_rdkit.fingerprint import FingerprintParams, get_fp_list
from parallel_rdkit.mol import sanitize_smiles_parallel
from rdkit import Chem, RDLogger

from .class_mass_policy import (
    resolve_all_class_bounds,
    resolve_single_class_max_mass,
    resolve_all_class_heavy_atom_bounds,
    resolve_single_class_heavy_atom_bounds,
)
from .heavy_atom_counts import heavy_atom_counts_from_smiles
from .logging_utils import log_call, log_function

RDLogger.DisableLog("rdApp.*")

# Embedding dimensions from mol_embed_service
EMBEDDING_DIMS = {
    "chemberta-v1": 768,
    "chemberta-v2": 384,
    "chemberta-v3": 384,
    "cddd": 512,
    "chemformer": 384,
    "molformer": 768,
    "chemeleon": 2048,
    "mist-1.8B": 2304,
    "mist-28M": 512,
}

# All valid embedding model names
EMBEDDING_MODELS = list(EMBEDDING_DIMS.keys())


# Define nested SMARTS patterns for supported classes and subclasses
NESTED_PATTERNS = {
    "amphetamine": {
        "common": "[H,C;!H0;!$([C]=O)][NH,NH2][CH1;R0]([CH3;R0,CH2CH3])[CH2;R0]c1ccccc1",
        "extended": "[H,C;!H0;!$([C]=O)][NH,NH2][CH1;R0]([CH3;R0,CH2CH3])[CH2;R0]c1ccccc1",
        "MDA":"[H,C;!H0;!$([C]=O)][NH,NH2][CH1;R0]([CH3;R0,CH2CH3])[CH2;R0]c1ccc2c(c1)OCO2",
    },
    "aminoindane": {
        "general": "[CH2]1[CH]([$([NH;!$(N-C(=O));!$(N-S)]),$([NH2;!$(N-C(=O));!$(N-S)])])[CH2](c2ccccc21)",
    },
    "cathinone": {
        "general": "N[CH1;R0]([CH3;R0,CH2CH3,CH2CH2CH3])[C;R0](=O)c1ccccc1",
    },
    "cathines": {
        "general": "N[CH1;R0]([CH3;R0,CH2CH3,CH2CH2CH3])[C;R0]([OH])c1ccccc1",
    },
    "tryptamine": {
        "general": "c1ccc2c(c1)c(c[nH]2)[CH2;R0][CH2;R0][N;R0;!$(N-C(=O));!$(N-S)]",
    },
    "phenethylamine": {
        "general": "[$([NH;!$(N-C(=O));!$(N-S)]),$([NH2;!$(N-C(=O));!$(N-S)])][CH2;R0][CH2;R0]c1ccccc1",
    },
    "2CNB":{
        "general":"[$([c]1[c]([O;R0][CH3])[c]([O;R0][CH3])[c][c][c]1),$([c]1[c]([O;R0][CH3])[c][c]([O;R0][CH3])[c][c]1),$([c]1[c]([O;R0][CH3])[c][c][c]([O;R0][CH3])[c]1),$([c]1[c]([O;R0][CH3])[c][c][c][c]([O;R0][CH3])1),$([c]1[c][c]([O;R0][CH3])[c]([O;R0][CH3])[c][c]1),$([c]1[c][c]([O;R0][CH3])[c][c]([O;R0][CH3])[c]1)][CH2;R0][CH2;R0][NH;!$(N-C(=O));!$(N-S)][CH2;R0]c1ccccc1"
    },
    "lysergamide": {
        "general": "CN(C)C(=O)[CH]1[CH2]N([CH]2[CH2]c3c[n]c4c3c(ccc4)C2=C1)[CH2,CH3]",
    },
    "phenmetrazine": {
        "common": "C1COC([H])(C([H,CH3,CH2CH3])N1)c2ccccc2",
        "phenmetrazol_like": "C1COC([OH])(C([H,CH3,CH2CH3])N1)c2ccccc2",
    },
    "piprazine": {
        "benzyl": "[CH2](N2[CH2][CH2]N[CH2][CH2]2)c1ccccc1",
        "phenyl": "c1ccccc1N2[CH2][CH2]N[CH2][CH2]2",
        "benzoyl": "C(=O)(N2[CH2][CH2]N[CH2][CH2]2)c1ccccc1",
    },
    "phenidate": {
        "common": "COC(=O)[CH](c1ccccc1)[CH]1[CH2][CH2][CH2][CH2][NH]1",
        "piparadol_like": "[OH,H]C(c1ccccc1)(c2ccccc2)[CH1]3[NH][CH2][CH2,CH2CH2][CH2]3",
    },
    "phencyclidine": {  # scary, recursive SMARTS.
        "common": "c1ccccc1C2(CCCCC2)[N&!$(N@1ccccc1)&!$(N@2(CCCCC2))][H,C;!H0;!$([C]=O)]",
        "thio": "c1(C2(CCCCC2)[N&!$(N@1cccS1)&!$(N@2(CCCCC2))][H,C;!H0;!$([C]=O)])cccS1",
    },
    "orphine": {
        "common": "CC(c1ccccc1)N2CCC(CC2)N3c4ccccc4NC3=O",
        "spirorphine": "CC(c1ccccc1)N2CCC3(CC2)C(=O)NCN3c4ccccc4",
    },
    "nitazene": {"general": "CCN([H,C])[CH2][CH2]N1c2ccccc2N=C1[CH,CH2]c3ccccc3"},
    "fentanyl": {
        "common": "CC(N(c1ccccc1)[CH]2CCN([CH2,CH][CH2,CH](c3ccccc3))CC2)=O",
        "weird_tails": "CC(N(c1ccccc1)[CH;!$([CH]2CCN([CH2,CH][CH2,CH](c3ccccc3))CC2)]2CCN([CH2,CH][CH2,CH])CC2)=O",
        "car_oct_remi": "CC(N(c1ccccc1)C([C])2CCN([CH2,CH][CH2,CH])CC2)=O",
        "benzyl": "CC(N(c1ccccc1)C2CCN([CH2,CH](c3ccccc3))CC2)=O",
    },
    "cannabinoid": {
        "classical": "CCCCCc1cc(c2c(c1)OC([CH]3[CH]2C=C(CC3)C)(C)C)",
        "non_classical": "CCCCCc1ccc(c(c1)O)[CH]2CCC[CH](C2)O",
        "aminoalkylindole": "CCCn3cc(cc3)C(=O)c1cccc2ccccc12",
    },
    "benzodiazepine": {
        "1,4": "c1cc([c,C](c2ccccc2)=N[c,C]3)c(cc1)N[c,C]3",
        "traizo": "CC1=NN=C2CN=C(c3[c,n]cccc3)c3ccccc3N12",
        "1,5": "c3ccc1c(N(CCCN1)c2ccccc2)c3",
        "2,3": "C1c2ccccc2C(=NN=C1)c1ccccc1",
        "thein": "c4ccccc4C2=NCc1nncn1c3sccc23",
        # "oxa": ""
    },
    "utipioiod": {
        "phenyl": "CN(C)[CH]1CCCC[CH]1NC(=O)c2ccccc2",
        "benzyl": "CN(C)[CH]1CCCC[CH]1NC(=O)Cc2ccccc2",
    },
}


def get_all_classes_patterns():
    flat_classes = []
    class_to_toplevel = {}
    patterns_flat = {}
    for top_level, subclasses in NESTED_PATTERNS.items():
        for subclass, smarts in subclasses.items():
            flat_name = (
                top_level if subclass == "general" else f"{top_level}_{subclass}"
            )
            flat_classes.append(flat_name)
            class_to_toplevel[flat_name] = top_level
            patterns_flat[flat_name] = smarts
    return flat_classes, class_to_toplevel, patterns_flat


FLAT_CLASSES, CLASS_TO_TOPLEVEL, PATTERNS_FLAT = get_all_classes_patterns()


def annotation_column_name(annotation_type: str) -> str:
    """
    Returns the column name for a given annotation type in parquet files.

    Args:
        annotation_type: One of "fingerprint", "all_classes", "class_<name>",
            or a known embedding model name (e.g., "chemberta-v3", "chemeleon")

    Returns:
        The column name to use in annotation parquet files
    """
    if annotation_type == "fingerprint":
        return "mol_annotation_fingerprint"
    elif annotation_type == "all_classes":
        return "mol_annotation_all_classes"
    elif annotation_type == "class":
        return "mol_annotation_class"
    elif annotation_type.startswith("class_"):
        class_name = annotation_type[6:]  # Remove "class_" prefix
        return f"mol_annotation_class_{class_name}"
    elif annotation_type in EMBEDDING_DIMS:
        return f"mol_annotation_embedding_{annotation_type}"
    else:
        raise ValueError(f"Unknown annotation_type: {annotation_type}")


@log_function
def _screen_smarts_aligned(
    smiles_list: List[str], smarts_list: List[str]
) -> np.ndarray:
    """
    Run nvmolkit.substructure.hasSubstructMatch while preserving 1:1 row alignment.

    hasSubstructMatch raises ValueError on None target molecules, so we:
      1. sanitize to identify invalid entries (preserves length),
      2. parse sanitized SMILES into RDKit Mol objects,
      3. replace invalid entries with a dummy valid Mol,
      4. parse SMARTS into query Mol objects (fail fast on invalid SMARTS),
      5. call hasSubstructMatch,
      6. zero out rows that were originally invalid.

    Returns an N x M float32 array (N = len(smiles_list), M = len(smarts_list)).
    """
    n = len(smiles_list)
    m = len(smarts_list)
    if n == 0:
        return np.zeros((n, m), dtype=np.float32)

    # Normalize None -> ""
    cleaned = [s if s is not None else "" for s in smiles_list]

    # Sanitize preserves length but returns "" for invalid SMILES
    with log_call("parallel_rdkit.mol.sanitize_smiles_parallel", n_smiles=len(smiles_list)):
        sanitized = sanitize_smiles_parallel(cleaned)
    valid_mask = np.array([s != "" for s in sanitized], dtype=bool)

    # Dummy valid Mol for invalid entries (hasSubstructMatch raises on None)
    dummy_mol = Chem.MolFromSmiles("C")

    # Parse sanitized SMILES into Mol objects; replace invalid with dummy.
    # hasSubstructMatch raises ValueError on None targets, so invalid entries
    # must be replaced with a valid dummy Mol before the call.
    targets = []
    for i, (s, valid) in enumerate(zip(sanitized, valid_mask)):
        if not valid:
            targets.append(dummy_mol)
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            # Sanitized non-empty SMILES should always parse; if not, treat as invalid
            valid_mask[i] = False
            targets.append(dummy_mol)
        else:
            targets.append(mol)

    # Parse SMARTS into query Mol objects; fail fast on invalid patterns
    queries = []
    for smarts in smarts_list:
        q = Chem.MolFromSmarts(smarts)
        if q is None:
            raise ValueError(
                f"Invalid SMARTS pattern failed to parse: {smarts!r}. "
                f"All SMARTS patterns in NESTED_PATTERNS must be valid."
            )
        queries.append(q)

    with log_call(
        "nvmolkit.substructure.hasSubstructMatch",
        n_targets=len(targets),
        n_queries=len(queries),
    ):
        result = hasSubstructMatch(targets, queries)

    # result is uint8 array of shape (N, M)
    result = result.astype(np.float32)
    result[~valid_mask, :] = 0.0
    return result


@log_function
def is_class_polars(smiles_series: pl.Series, class_name: str) -> pl.Series:
    """
    Parallelized check for a specific chemical class (e.g. 'amphetamine', 'cathinone').
    Returns a Polars Series of Float32 arrays of shape (2,) — [positive, negative].
    """
    if class_name not in PATTERNS_FLAT:
        raise ValueError(
            f"Unknown class_name '{class_name}'. Known classes: {list(PATTERNS_FLAT.keys())}"
        )

    smarts = PATTERNS_FLAT[class_name]
    result = _screen_smarts_aligned(smiles_series.to_list(), [smarts])

    # result is (N, 1) bool-ish; expand to one-hot (N, 2)
    n = result.shape[0]
    out = np.zeros((n, 2), dtype=np.float32)
    out[:, 0] = result[:, 0]
    out[:, 1] = 1.0 - result[:, 0]

    return pl.Series(
        values=out,
        dtype=pl.Array(inner=pl.Float32, shape=(2,)),
    )


@log_function
def is_all_classes_polars(smiles_series: pl.Series) -> pl.Series:
    """
    Parallelized check for all chemical classes in FLAT_CLASSES.
    Returns a Polars Series of Float32 arrays of length len(FLAT_CLASSES).
    """
    smarts_list = [PATTERNS_FLAT[c] for c in FLAT_CLASSES]
    result = _screen_smarts_aligned(smiles_series.to_list(), smarts_list)

    return pl.Series(
        values=result.astype(np.float32),
        dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
    )


def _canonical_mass_series(
    canonical_mass: pl.Series | np.ndarray | List[float] | float,
    n_rows: int,
) -> pl.Series:
    """Normalize and validate canonical masses without materializing rows."""
    if isinstance(canonical_mass, pl.Series):
        mass = canonical_mass.rename("_canonical_mass")
    else:
        if isinstance(canonical_mass, (bool, np.bool_)):
            raise ValueError(
                "Canonical mass values must be numeric; "
                f"found boolean scalar {canonical_mass!r}, which is not accepted."
            )
        values = (
            canonical_mass
            if isinstance(canonical_mass, list)
            else np.asarray(canonical_mass).reshape(-1)
        )
        mass = pl.Series("_canonical_mass", values)

    if mass.dtype == pl.Boolean:
        raise ValueError(
            "Canonical mass values must be numeric; "
            f"found boolean values with dtype {mass.dtype}: {mass.head(5)}."
        )

    if len(mass) == 1 and n_rows != 1:
        mass = (
            mass.head(0)
            if n_rows == 0
            else pl.DataFrame({"_canonical_mass": mass})
            .select(pl.col("_canonical_mass").repeat_by(pl.lit(n_rows)).explode())
            .to_series()
        )
    if len(mass) != n_rows:
        raise ValueError(
            f"Canonical mass length mismatch: expected {n_rows} values, got {len(mass)}."
        )

    mass = mass.cast(pl.Float64, strict=False)
    invalid_mass = mass.is_null() | ~mass.is_finite() | (mass <= 0)
    invalid_count = mass.filter(invalid_mass).len()
    if invalid_count:
        raise ValueError(
            "Canonical mass values must be finite and positive; "
            f"found {invalid_count} invalid values: {mass.filter(invalid_mass).head(5)}."
        )
    return mass


@log_function
def is_all_classes_mass_aware_polars(
    smiles_series: pl.Series,
    canonical_mass: pl.Series | np.ndarray | List[float] | float,
    data_config,
    class_names: Optional[List[str]] = None,
    class_to_toplevel: Optional[dict[str, str]] = None,
    *,
    heavy_atom_counts: pl.Series | None = None,
) -> pl.Series:
    """Compute SMARTS labels and apply configured precursor-m/z bounds.

    Mass constraints and elementwise masking are deliberately expressed as a
    Polars query.  This avoids materializing a Python object for every class
    vector in a full spectrum-level annotation batch.
    """
    names = FLAT_CLASSES if class_names is None else class_names
    tops = CLASS_TO_TOPLEVEL if class_to_toplevel is None else class_to_toplevel
    raw = is_all_classes_polars(smiles_series)
    bounds = resolve_all_class_bounds(data_config, names, tops)
    array_shape = raw.dtype.shape[0]
    if array_shape != len(names) or len(bounds) != len(names):
        raise ValueError(
            "Universal label ABI mismatch: "
            f"vector={array_shape}, class_names={len(names)}, bounds={len(bounds)}."
        )

    mass = _canonical_mass_series(canonical_mass, len(raw))
    heavy_bounds = [resolve_all_class_heavy_atom_bounds(data_config, name, tops) for name in names]
    needs_heavy = any(lo is not None or hi is not None for lo, hi in heavy_bounds)
    counts = heavy_atom_counts
    if needs_heavy and counts is None:
        counts = heavy_atom_counts_from_smiles(smiles_series)
    if counts is not None:
        if len(counts) != len(raw) or counts.null_count() or counts.dtype not in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64):
            raise ValueError(f"Heavy-atom count alignment/type invalid: expected {len(raw)} non-null integer counts, got len={len(counts)}, dtype={counts.dtype}, nulls={counts.null_count()}.")
    frame = pl.DataFrame({"_raw": raw, "_canonical_mass": mass})
    if needs_heavy:
        frame = frame.with_columns(counts.rename("_heavy_atoms"))
    constraint = pl.concat_list(
        [
            pl.when(
                (pl.lit(bound is None) | (pl.col("_canonical_mass") <= pl.lit(bound)))
                & (
                    ((pl.col("_heavy_atoms") >= pl.lit(lo)) if lo is not None else pl.lit(True))
                    & ((pl.col("_heavy_atoms") <= pl.lit(hi)) if hi is not None else pl.lit(True))
                    if lo is not None or hi is not None else pl.lit(True)
                )
            )
            .then(pl.lit(1.0, dtype=pl.Float32))
            .otherwise(pl.lit(0.0, dtype=pl.Float32))
            for bound, (lo, hi) in zip(bounds, heavy_bounds)
        ]
    ).cast(pl.Array(pl.Float32, shape=(len(names),)))
    masked = pl.concat_list(
        [
            pl.min_horizontal(
                pl.col("_raw").arr.get(index),
                pl.col("_constraint").arr.get(index),
            )
            for index in range(len(names))
        ]
    ).cast(pl.Array(pl.Float32, shape=(len(names),)))
    return (
        frame.with_columns(constraint.alias("_constraint"))
        .select(masked)
        .to_series()
        .rename("")
    )


@log_function
def is_class_mass_aware_polars(
    smiles_series: pl.Series,
    class_name: str,
    canonical_mass: pl.Series | np.ndarray | List[float] | float,
    data_config,
    *,
    heavy_atom_counts: pl.Series | None = None,
) -> pl.Series:
    """Compute one SMARTS class and apply the configured single-class bound."""
    raw = is_class_polars(smiles_series, class_name)
    mass = _canonical_mass_series(canonical_mass, len(raw))
    bound = resolve_single_class_max_mass(data_config, class_name)
    min_heavy, max_heavy = resolve_single_class_heavy_atom_bounds(data_config, class_name)
    needs_heavy = min_heavy is not None or max_heavy is not None
    counts = heavy_atom_counts
    if needs_heavy and counts is None:
        counts = heavy_atom_counts_from_smiles(smiles_series)
    if needs_heavy and (counts is None or len(counts) != len(raw) or counts.null_count() or counts.dtype not in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)):
        raise ValueError(f"Heavy-atom count alignment/type invalid: expected {len(raw)} non-null integer counts.")
    if bound is None and not needs_heavy:
        return raw.rename("")

    frame = pl.DataFrame({"_raw": raw, "_canonical_mass": mass})
    if needs_heavy:
        frame = frame.with_columns(counts.rename("_heavy_atoms"))
    out_of_bound_positive = (pl.lit(bound is not None) & (pl.col("_canonical_mass") > pl.lit(bound if bound is not None else 0)))
    if needs_heavy:
        if min_heavy is not None:
            out_of_bound_positive = out_of_bound_positive | (pl.col("_heavy_atoms") < pl.lit(min_heavy))
        if max_heavy is not None:
            out_of_bound_positive = out_of_bound_positive | (pl.col("_heavy_atoms") > pl.lit(max_heavy))
    out_of_bound_positive = out_of_bound_positive & (pl.col("_raw").arr.get(0) > pl.lit(0.0))
    masked = pl.concat_list(
        [
            pl.when(out_of_bound_positive)
            .then(pl.lit(0.0, dtype=pl.Float32))
            .otherwise(pl.col("_raw").arr.get(index))
            for index in range(2)
        ]
    ).cast(pl.Array(pl.Float32, shape=(2,)))
    return frame.select(masked).to_series().rename("")


# Alternate descriptive names retained as a small public API for production callers.
mass_aware_all_classes_polars = is_all_classes_mass_aware_polars
mass_aware_class_polars = is_class_mass_aware_polars


@log_function
def compute_class_stats(
    df: pl.DataFrame,
    graph_dir: Path,
    class_names: Optional[List[str]] = None,
    policy_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Compute per-class spectra/molecule counts using universal_all_classes.

    If ``class_stats.json`` already exists in *graph_dir*, it is loaded and
    returned immediately (idempotent).  Otherwise the counts are derived from
    the ``universal_all_classes`` and ``base_inchikey`` columns of *df* (the
    annotation is computed on-the-fly for SMILES rows if that column is
    missing, but this path is a fallback; the normal pipeline always provides
    the precomputed column).

    Parameters
    ----------
    df : pl.DataFrame
        Must contain ``base_inchikey`` and ``smiles`` columns.
        ``universal_all_classes`` must be supplied by the mass-aware pre-split
        pipeline.  Raw SMARTS labels are never computed as a statistics fallback.
    graph_dir : Path
        Directory where ``class_stats.json`` will be written / read.
    class_names : list[str] | None
        Class names to report (default: ``FLAT_CLASSES``).
    policy_fingerprint : str
        Active universal mass-mask policy identity. Required to prevent stale
        statistics from being reused under a different mass policy.

    Returns
    -------
    dict
        ``{"class_names": [...], "total_spectra": int, "total_molecules": int,
        "per_class": {class_name: {"spectra": int, "molecules": int}, ...}}``
    """
    stats_path = graph_dir / "class_stats.json"

    if policy_fingerprint is None:
        raise ValueError("compute_class_stats requires the active universal mass-mask policy_fingerprint.")

    if stats_path.exists():
        print(f"[mol_annotation] compute_class_stats: Loading cached {stats_path}")
        with open(stats_path, "r") as fh:
            cached = json.load(fh)
        if cached.get("policy_fingerprint") != policy_fingerprint:
            raise ValueError(
                f"Cached class statistics at {stats_path} have policy_fingerprint="
                f"{cached.get('policy_fingerprint')!r}, expected {policy_fingerprint!r}."
            )
        return cached

    print(
        f"[mol_annotation] compute_class_stats: Computing per-class stats → {stats_path}"
    )

    if class_names is None:
        class_names = FLAT_CLASSES

    if "universal_all_classes" not in df.columns:
        raise ValueError(
            "compute_class_stats requires the precomputed mass-masked universal_all_classes column; "
            f"available columns={df.columns}."
        )
    class_arr = np.stack(df["universal_all_classes"].to_list())
    if class_arr.shape != (df.height, len(FLAT_CLASSES)):
        raise ValueError(
            f"universal_all_classes ABI mismatch: expected shape ({df.height}, {len(FLAT_CLASSES)}), "
            f"got {class_arr.shape}."
        )
    if "base_inchikey" not in df.columns:
        raise KeyError(
            f"Required column 'base_inchikey' not found in DataFrame. "
            f"Available columns: {df.columns}"
        )

    inchikeys = df["base_inchikey"].to_numpy()

    per_class: dict[str, dict[str, int]] = {}
    for idx, class_name in enumerate(class_names):
        pos_mask = class_arr[:, idx] > 0.0
        n_spectra = int(pos_mask.sum())
        n_molecules = int(len(set(inchikeys[pos_mask])))
        per_class[class_name] = {"spectra": n_spectra, "molecules": n_molecules}

    stats: dict[str, Any] = {
        "class_names": class_names,
        "total_spectra": df.height,
        "total_molecules": int(len(set(inchikeys))),
        "per_class": per_class,
        "policy_fingerprint": policy_fingerprint,
    }

    graph_dir.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w") as fh:
        json.dump(stats, fh, indent=2)

    print(
        f"[mol_annotation] compute_class_stats: Wrote {stats_path} "
        f"({stats['total_spectra']} spectra, {stats['total_molecules']} molecules, "
        f"{len(class_names)} classes)"
    )
    return stats


def _get_embedding_cache_path(
    smiles_list: List[str],
    model_name: str,
    cache_dir: Optional[str],
) -> Optional[Path]:
    """Generate a deterministic cache path for embeddings."""
    if cache_dir is None:
        return None
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    smiles_str = "|".join(sorted(smiles_list))
    smiles_hash = hashlib.md5(smiles_str.encode()).hexdigest()[:16]
    cache_key = hashlib.md5(f"{model_name}|{smiles_hash}".encode()).hexdigest()[:16]
    return cache_dir / f"embedding_{model_name}_{cache_key}.npy"


@log_function
def get_embedding_polars(
    smiles_series: pl.Series,
    model_name: str,
    cache_dir: Optional[str] = None,
    batch_size: int = 32,
    device: str = "cuda",
) -> pl.Series:
    """
    Generate molecular embeddings via mol_embed_service.

    Called OUTSIDE of map_batches (AGENTS.md compliant).
    Returns a Polars Series of Float32 arrays.
    """
    if model_name not in EMBEDDING_DIMS:
        raise ValueError(
            f"Unknown embedding model '{model_name}'. "
            f"Supported models: {list(EMBEDDING_DIMS.keys())}"
        )

    dim = EMBEDDING_DIMS[model_name]
    smiles_list = [s if s is not None else "" for s in smiles_series.to_list()]

    # Try cache
    cache_path = _get_embedding_cache_path(smiles_list, model_name, cache_dir)
    if cache_path is not None and cache_path.exists():
        with log_call("np.load(embedding_cache)", path=str(cache_path), dim=dim):
            embeddings = np.load(cache_path)
        if embeddings.shape != (len(smiles_list), dim):
            raise ValueError(
                f"Cached embedding shape mismatch for {cache_path}: "
                f"expected ({len(smiles_list)}, {dim}), got {embeddings.shape}"
            )
        return pl.Series(
            values=embeddings.astype(np.float32),
            dtype=pl.Array(inner=pl.Float32, shape=(dim,)),
        )

    # Generate embeddings
    try:
        from mol_embed_service import embed_smiles
    except ImportError as exc:
        raise ImportError(
            f"mol_embed_service is required for embedding target '{model_name}'. "
            f"Ensure it is installed in the pixi environment."
        ) from exc

    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tmp:
        temp_path = tmp.name

    try:
        with log_call(
            "mol_embed_service.embed_smiles",
            model_name=model_name,
            n_smiles=len(smiles_list),
            batch_size=batch_size,
            device=device,
        ):
            embed_smiles(
                smiles_list=smiles_list,
                model=model_name,
                output_path=temp_path,
                batch_size=batch_size,
                device=device,
            )
        with log_call("np.load(embedding_temp)", path=temp_path):
            embeddings = np.load(temp_path)
    finally:
        Path(temp_path).unlink(missing_ok=True)

    if embeddings.shape != (len(smiles_list), dim):
        raise ValueError(
            f"Embedding generation shape mismatch for model '{model_name}': "
            f"expected ({len(smiles_list)}, {dim}), got {embeddings.shape}. "
            f"SMILES count: {len(smiles_list)}"
        )

    # Save cache
    if cache_path is not None:
        with log_call(
            "np.save(embedding_cache)",
            path=str(cache_path),
            shape=getattr(embeddings, "shape", None),
        ):
            np.save(cache_path, embeddings)

    return pl.Series(
        values=embeddings.astype(np.float32),
        dtype=pl.Array(inner=pl.Float32, shape=(dim,)),
    )


@log_function
def get_fingerprint_polars(
    smiles_series: pl.Series, params: FingerprintParams
) -> pl.Series:
    """
    Parallelized fingerprint generation using parallel_rdkit.
    Returns a polars Series of int8 arrays (fingerprints).
    """
    smiles_list = [s if s is not None else "" for s in smiles_series.to_list()]
    with log_call(
        "parallel_rdkit.fingerprint.get_fp_list",
        n_smiles=len(smiles_list),
        fp_size=params.fpSize,
    ):
        fps, _valid = get_fp_list(smiles_list, params)
    # fps is (N, fpSize) float32; invalid SMILES are already zero-padded by get_fp_list
    return pl.Series(
        values=fps.astype(np.int8),
        dtype=pl.Array(inner=pl.Int8, shape=(params.fpSize,)),
    )
