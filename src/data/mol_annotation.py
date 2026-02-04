'''this file holds functions relevant to molecular labeling- taking a smiles and adding some label, be it fingerprint, amphetamine or not, or any other molecular label.'''

from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
from typing import List, Iterable, Any
from itertools import batched, chain
from concurrent.futures import ProcessPoolExecutor
from rdkit import RDLogger
import polars as pl

RDLogger.DisableLog('rdApp.*')


def is_amphetamine(smiles: str) -> np.typing.NDArray[np.float32]:
    '''checks if smiles contains amphetamine substructure, not including Cathinones, returns an np array of type float32 and shape (2,0)
    '''
    if smiles is None:
        raise ValueError("smiles string is None, what do you want me to do?")
    amphetamine = Chem.MolFromSmarts('[NH,NH2][CH1]([CH3,CH2CH3])[CH2]c1ccccc1') # restricts to methyl or ethyl group
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid smiles: {smiles!r}")
    has_amphetamine_substructure = mol.HasSubstructMatch(amphetamine)
    if has_amphetamine_substructure:
        return np.array([1.0, 0.0], dtype=np.float32)  # Amphetamine
    else:
        return np.array([0.0, 1.0], dtype=np.float32)  # Not Amphetamine


def _is_amphetamine_batch(smiles_batch: List[str]) -> List[List[float]]:
    RDLogger.DisableLog('rdApp.*')
    amphetamine = Chem.MolFromSmarts('[NH,NH2][CH1]([CH3,CH2CH3])[CH2]c1ccccc1')
    results: List[List[float]] = []
    for s in smiles_batch:
        try:
            if s is None:
                # preserve previous behavior of raising on None when called per-item;
                # for batch processing treat None as not-amphetamine
                results.append([0.0, 1.0])
                continue
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                # invalid smiles -> treat as not-amphetamine
                results.append([0.0, 1.0])
                continue
            has_amphetamine = mol.HasSubstructMatch(amphetamine)
            if has_amphetamine:
                results.append([1.0, 0.0])
            else:
                results.append([0.0, 1.0])
        except Exception as e:
            # don't crash the whole pool for a single bad smiles; log and mark as not-amphetamine
            print(f"Error checking smiles {s}: {e}")
            results.append([0.0, 1.0])
    return results

def is_class_polars(smiles_series: pl.Series, class_name: str, batch_size: int = 1000) -> pl.Series:
    """
    Parallelized check for a specific chemical class (e.g., 'amphetamine', 'cathinone').
    Dispatcher function that calls the specific worker based on class_name.
    """
    smiles_iterable = (x for x in smiles_series)
    batches = list(batched(smiles_iterable, batch_size))
    
    # We need to pass the class_name to the worker. 
    # Use functools.partial or just a tuple arg.
    batch_args = [(b, class_name) for b in batches]

    with ProcessPoolExecutor() as executor:
        batch_results = list(executor.map(_is_class_batch, batch_args))
    
    flattened = list(chain(*batch_results))
    return pl.Series(values=flattened, dtype=pl.Array(inner=pl.Float32, shape=(2,)))


def _is_class_batch(args) -> List[List[float]]:
    smiles_batch, class_name = args
    RDLogger.DisableLog('rdApp.*')
    
    # Define SMARTS patterns for supported classes
    patterns = {
        "amphetamine": '[NH,NH2][CH1]([CH3,CH2CH3])[CH2]c1ccccc1',
        # Add more classes here as needed
        # "cathinone": '...'
    }
    
    if class_name not in patterns:
        # Fallback or error? For now, treat as "not found" (all negatives) or raise.
        # Ideally should validate config earlier.
        print(f"Warning: Unknown class_name '{class_name}'. defaulting to all-negative.")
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
                results.append([1.0, 0.0]) # Positive (Is Class)
            else:
                results.append([0.0, 1.0]) # Negative (Not Class)
        except Exception:
            results.append([0.0, 1.0])
    return results

# Keep legacy name for backward compatibility if needed, or redirect
is_amphetamine_polars = lambda s: is_class_polars(s, "amphetamine")


def _get_fingerprint_batch(args) -> List[List[float]]:
    """
    Worker function to compute fingerprints for a batch of smiles.
    args is a tuple (smiles_batch, params).
    """
    smiles_batch, params = args
    RDLogger.DisableLog('rdApp.*')
    results = []
    
    # Extract params safely (assuming params object has these attrs or we fallback)
    n_bits = getattr(params, 'n_bits', 2048)
    radius = getattr(params, 'radius', 2)
    # Support 'fingerprint_type' or 'fp_type'
    fp_type = getattr(params, 'fingerprint_type', getattr(params, 'fp_type', 'morgan'))

    for s in smiles_batch:
        try:
            if s is None:
                results.append([0.0] * n_bits)
                continue

            mol = Chem.MolFromSmiles(s)
            if mol is None:
                results.append([0.0] * n_bits)
                continue
            
            if fp_type == 'morgan':
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                results.append([float(x) for x in fp])
            elif fp_type == 'maccs':
                from rdkit.Chem import MACCSkeys
                fp = MACCSkeys.GenMACCSKeys(mol)
                # MACCS is usually 167 bits
                results.append([float(x) for x in fp])
            else:
                 # Default to Morgan if unknown
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                results.append([float(x) for x in fp])

        except Exception:
            results.append([0.0] * n_bits)
    return results


def get_fingerprint_polars(smiles_series: pl.Series, params: Any, batch_size: int = 1000) -> pl.Series:
    """
    Parallelized fingerprint generation.
    Returns a polars Series of float32 arrays (fingerprints).
    """
    smiles_iterable = (x for x in smiles_series)
    batches = list(batched(smiles_iterable, batch_size))
    
    # Create args for each batch
    batch_args = [(b, params) for b in batches]
    
    with ProcessPoolExecutor() as executor:
        batch_results = list(executor.map(_get_fingerprint_batch, batch_args))
    
    flattened = list(chain(*batch_results))
    
    # Determine shape for polars Array type
    # Use the length of the first result or fallback to params.n_bits
    n_bits = getattr(params, 'n_bits', 2048)
    # Check if we got any results to verify size (e.g. if MACCS was used, size is 167)
    if flattened and len(flattened) > 0:
        actual_len = len(flattened[0])
        if actual_len != n_bits and getattr(params, 'fingerprint_type', '') != 'maccs':
             # Warn or adjust? For now just use actual_len
             n_bits = actual_len
        elif getattr(params, 'fingerprint_type', '') == 'maccs':
             n_bits = 167

    return pl.Series(values=flattened, dtype=pl.Array(inner=pl.Float32, shape=(n_bits,)))
