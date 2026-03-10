"""this file holds functions relevant to molecular labeling- taking a smiles and adding some label, be it fingerprint, amphetamine or not, or any other molecular label."""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import batched, chain
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

# Try to import mol_embed_service
try:
    from mol_embed_service.models import (
        CDDDEmbedder,
        ChemBERTaEmbedder,
        ChemformerEmbedder,
    )

    HAS_EMBED_SERVICE = True
except ImportError:
    HAS_EMBED_SERVICE = False

RDLogger.DisableLog("rdApp.*")

# Define mapping for supported embedding models and their dimensions
EMBEDDING_MODELS = {
    "chemberta-v1": 768,
    "chemberta-v2": 384,
    "chemberta-v3": 384,
    "cddd": 512,
    "chemformer": 384,
}


def annotation_column_name(annotation_type: str) -> str:
    """Standardize column names for different annotation types."""
    # Special case: "class" used to mean "amphetamine" or current DataConfig.class_name
    # We now prefer explicit "class_{name}"
    if annotation_type == "class":
        return "mol_annotation_class"
    return "mol_annotation_" + annotation_type.replace("-", "_")


def get_embedding_polars(
    smiles_series: pl.Series,
    model_name: str,
    batch_size: int = 32,
    device: str = "cuda",
) -> pl.Series:
    """Generate molecular embeddings for a series of SMILES using mol_embed_service."""
    if not HAS_EMBED_SERVICE:
        raise ImportError(
            "mol_embed_service is not installed or available. "
            "Please ensure it is in your path or installed in the environment."
        )

    smiles_list = smiles_series.to_list()
    # Replace None/NaN with empty string or handle properly
    valid_smiles = [s if s is not None else "" for s in smiles_list]

    if model_name.startswith("chemberta"):
        embedder = ChemBERTaEmbedder(version=model_name, device=device)
    elif model_name == "cddd":
        embedder = CDDDEmbedder(device=device)
    elif model_name == "chemformer":
        embedder = ChemformerEmbedder(device=device)
    else:
        raise ValueError(f"Unknown embedding model: {model_name}")

    embeddings = embedder.embed(valid_smiles, batch_size=batch_size)
    dim = EMBEDDING_MODELS[model_name]

    # Check shape
    if embeddings.shape != (len(smiles_list), dim):
        raise ValueError(
            f"Expected embedding shape {(len(smiles_list), dim)}, got {embeddings.shape}"
        )

    # Convert to list of arrays for Polars
    flattened = [list(e) for e in embeddings]
    return pl.Series(values=flattened, dtype=pl.Array(inner=pl.Float32, shape=(dim,)))
    return pl.Series(values=flattened, dtype=pl.Array(inner=pl.Float32, shape=(dim,)))


# Define nested SMARTS patterns for supported classes and subclasses
NESTED_PATTERNS = {
    "amphetamine": {
        "general": "[NH,NH2][CH1;R0]([CH3;R0,CH2CH3])[CH2;R0]c1ccccc1",
    },
    "aminoindane": {
        "general": "[CH2]1[CH]([NH,NH2])[CH2](c2ccccc21)",
    },
    "cathinone": {
        "general": "N[CH1;R0]([CH3;R0,CH2CH3,CH2CH2CH3])[C;R0](=O)c1ccccc1",
    },
    "cathines": {
        "general": "N[CH1;R0]([CH3;R0,CH2CH3,CH2CH2CH3])[C;R0]([OH])c1ccccc1",
    },
    "tryptamine": {
        "general": "c1ccc2c(c1)c(c[nH]2)[CH2;R0][CH2;R0][N;R0]",
    },
    "phenethylamine": {
        "general": "[NH,NH2][CH2;R0][CH2;R0]c1ccccc1",
    },
    "lysergamide": {
        "general": "CN(C)C(=O)[CH]1[CH2]N([CH]2[CH2]c3c[n]c4c3c(ccc4)C2=C1)[C;H2+]",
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
    "phencyclidine": {"general": "c1ccccc1C2(CCCCC2)N"},
    "orphine": {
        "common": "CC(c1ccccc1)N2CCC(CC2)N3c4ccccc4NC3=O",
        "spirorphine": "CC(c1ccccc1)N2CCC3(CC2)C(=O)NCN3c4ccccc4",
    },
    "nitazene": {"general": "CCN([H,C])[CH2][CH2]N1c2ccccc2N=C1[CH,CH2]c3ccccc3"},
    "fentanyl": {
        "common": "CC(N(c1ccccc1)[CH]2CCN([CH2,CH][CH2,CH](c3ccccc3))CC2)=O",
        "all_tails": "CC(N(c1ccccc1)[CH]2CCN([CH2,CH][CH2,CH])CC2)=O",
        "car_oct_remi": "CC(N(c1ccccc1)C([C])2CCN([CH2,CH][CH2,CH])CC2)=O",
        "benzyl": "CC(N(c1ccccc1)C2CCN([CH2,CH](c3ccccc3))CC2)=O",
    },
    "cannabinoid": {
        "classical": "CCCCCc1cc(c2c(c1)OC([CH]3[CH]2C=C(CC3)C)(C)C)",
        "non_classical": "CCCCCc1ccc(c(c1)O)[CH]2CCC[CH](C2)O",
        "aminoalkylindole": "CCCn3cc(cc3)C(=O)c1cccc2ccccc12",
    },
    # "benzodiazepine": {"imidazo": "", "1,5": "", "2,3": "", "thein": "", "oxa": ""},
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

# def is_amphetamine(smiles: str) -> np.typing.NDArray[np.float32]:
#     '''checks if smiles contains amphetamine substructure, not including Cathinones, returns an np array of type float32 and shape (2,0)
#     '''
#     if smiles is None:
#         raise ValueError("smiles string is None, what do you want me to do?")
#     amphetamine = Chem.MolFromSmarts('[NH,NH2][CH1]([CH3,CH2CH3])[CH2]c1ccccc1') # restricts to methyl or ethyl group
#     mol = Chem.MolFromSmiles(smiles)
#     if mol is None:
#         raise ValueError(f"Invalid smiles: {smiles!r}")
#     has_amphetamine_substructure = mol.HasSubstructMatch(amphetamine)
#     if has_amphetamine_substructure:
#         return np.array([1.0, 0.0], dtype=np.float32)  # Amphetamine
#     else:
#         return np.array([0.0, 1.0], dtype=np.float32)  # Not Amphetamine


# def _is_amphetamine_batch(smiles_batch: List[str]) -> List[List[float]]:
#     RDLogger.DisableLog('rdApp.*')
#     amphetamine = Chem.MolFromSmarts('[NH,NH2][CH1]([CH3,CH2CH3])[CH2]c1ccccc1')
#     results: List[List[float]] = []
#     for s in smiles_batch:
#         try:
#             if s is None:
#                 # preserve previous behavior of raising on None when called per-item;
#                 # for batch processing treat None as not-amphetamine
#                 results.append([0.0, 1.0])
#                 continue
#             mol = Chem.MolFromSmiles(s)
#             if mol is None:
#                 # invalid smiles -> treat as not-amphetamine
#                 results.append([0.0, 1.0])
#                 continue
#             has_amphetamine = mol.HasSubstructMatch(amphetamine)
#             if has_amphetamine:
#                 results.append([1.0, 0.0])
#             else:
#                 results.append([0.0, 1.0])
#         except Exception as e:
#             # don't crash the whole pool for a single bad smiles; log and mark as not-amphetamine
#             print(f"Error checking smiles {s}: {e}")
#             results.append([0.0, 1.0])
#     return results


def is_class_polars(
    smiles_series: pl.Series, class_name: str, batch_size: int = 1000
) -> pl.Series:
    """
    Parallelized check for a specific chemical class (e.g., 'amphetamine', 'cathinone').
    Dispatcher function that calls the specific worker based on class_name.
    """
    smiles_iterable = (x for x in smiles_series)
    batches = list(batched(smiles_iterable, batch_size))

    # We need to pass the class_name to the worker.
    # Use functools.partial or just a tuple arg.
    batch_args = [(b, class_name) for b in batches]

    # Run sequentially since Polars handles its own threading/chunking in map_batches
    batch_results = [_is_class_batch(args) for args in batch_args]

    flattened = list(chain(*batch_results))
    return pl.Series(values=flattened, dtype=pl.Array(inner=pl.Float32, shape=(2,)))


def _is_class_batch(args) -> List[List[float]]:
    smiles_batch, class_name = args
    RDLogger.DisableLog("rdApp.*")

    # Define SMARTS patterns for supported classes
    patterns = PATTERNS_FLAT

    if class_name not in patterns:
        # Fallback or error? For now, treat as "not found" (all negatives) or raise.
        # Ideally should validate config earlier.
        print(
            f"Warning: Unknown class_name '{class_name}'. defaulting to all-negative."
        )
        return [[0.0, 1.0] for _ in smiles_batch]

    mol_pattern = Chem.MolFromSmarts(patterns[class_name])

    results = []
    for s in smiles_batch:
        try:
            if s is None:
                results.append([0.0, 1.0])
                continue
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                results.append([0.0, 1.0])
                continue

            if mol.HasSubstructMatch(mol_pattern):
                results.append([1.0, 0.0])  # Positive (Is Class)
            else:
                results.append([0.0, 1.0])  # Negative (Not Class)
        except Exception:
            results.append([0.0, 1.0])
    return results


def is_all_classes_polars(
    smiles_series: pl.Series, batch_size: int = 1000
) -> pl.Series:
    """
    Parallelized check for all chemical classes in FLAT_CLASSES.
    Returns a Polars Series of Float32 arrays of length len(FLAT_CLASSES).
    """
    smiles_iterable = (x for x in smiles_series)
    batches = list(batched(smiles_iterable, batch_size))

    batch_args = [(b,) for b in batches]

    # Run sequentially since Polars handles its own threading/chunking in map_batches
    batch_results = [_is_all_classes_batch(args) for args in batch_args]

    flattened = list(chain(*batch_results))
    n_classes = len(FLAT_CLASSES)
    return pl.Series(
        values=flattened, dtype=pl.Array(inner=pl.Float32, shape=(n_classes,))
    )


def _is_all_classes_batch(args) -> List[List[float]]:
    smiles_batch = args[0]
    RDLogger.DisableLog("rdApp.*")

    mol_patterns = [Chem.MolFromSmarts(PATTERNS_FLAT[c]) for c in FLAT_CLASSES]
    n_classes = len(FLAT_CLASSES)

    results = []
    for s in smiles_batch:
        try:
            if s is None:
                results.append([0.0] * n_classes)
                continue
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                results.append([0.0] * n_classes)
                continue

            res = [1.0 if mol.HasSubstructMatch(p) else 0.0 for p in mol_patterns]
            results.append(res)
        except Exception:
            results.append([0.0] * n_classes)
    return results


def _get_fingerprint_batch(args) -> List[List[int]]:
    """
    Worker function to compute fingerprints for a batch of smiles.
    args is a tuple (smiles_batch, params).
    """
    smiles_batch, params = args
    RDLogger.DisableLog("rdApp.*")
    results = []

    # Extract params safely (assuming params object has these attrs or we fallback)
    n_bits = getattr(params, "n_bits", 2048)
    radius = getattr(params, "radius", 2)
    # Support 'fingerprint_type' or 'fp_type'
    fp_type = getattr(params, "fingerprint_type", getattr(params, "fp_type", "morgan"))

    for s in smiles_batch:
        try:
            if s is None:
                results.append([0] * n_bits)
                continue

            mol = Chem.MolFromSmiles(s)
            if mol is None:
                results.append([0] * n_bits)
                continue

            if fp_type == "morgan":
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                results.append([int(x) for x in fp])
            elif fp_type == "maccs":
                from rdkit.Chem import MACCSkeys

                fp = MACCSkeys.GenMACCSKeys(mol)
                # MACCS is usually 167 bits
                results.append([int(x) for x in fp])
            else:
                # Default to Morgan if unknown
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                results.append([int(x) for x in fp])

        except Exception:
            results.append([0] * n_bits)
    return results


def get_fingerprint_polars(
    smiles_series: pl.Series, params: Any, batch_size: int = 1000
) -> pl.Series:
    """
    Parallelized fingerprint generation.
    Returns a polars Series of int8 arrays (fingerprints).
    """
    smiles_iterable = (x for x in smiles_series)
    batches = list(batched(smiles_iterable, batch_size))

    # Create args for each batch
    batch_args = [(b, params) for b in batches]

    # Run sequentially since Polars handles its own threading/chunking in map_batches
    import tqdm

    batch_results = [
        _get_fingerprint_batch(args)
        for args in tqdm.tqdm(batch_args, desc="Computing fingerprints")
    ]

    flattened = list(chain(*batch_results))

    # Determine shape for polars Array type
    # Use the length of the first result or fallback to params.n_bits
    n_bits = getattr(params, "n_bits", 2048)
    # Check if we got any results to verify size (e.g. if MACCS was used, size is 167)
    if flattened and len(flattened) > 0:
        actual_len = len(flattened[0])
        if actual_len != n_bits and getattr(params, "fingerprint_type", "") != "maccs":
            # Warn or adjust? For now just use actual_len
            n_bits = actual_len
        elif getattr(params, "fingerprint_type", "") == "maccs":
            n_bits = 167

    return pl.Series(values=flattened, dtype=pl.Array(inner=pl.Int8, shape=(n_bits,)))
