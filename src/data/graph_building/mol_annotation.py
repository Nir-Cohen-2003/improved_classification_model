'''this file holds functions relevant to molecular labeling- taking a smiles and adding some label, be it fingerprint, amphetamine or not, or any other molecular label.'''

from rdkit import Chem
import numpy as np
from typing import List, Iterable
from itertools import batched, chain
from concurrent.futures import ProcessPoolExecutor
from rdkit import RDLogger
import polars as pl

RDLogger.DisableLog('rdApp.*')


def is_amphetamine(smiles: str) -> np.typing.NDArray[np.float32]:
    '''checks if SMILES contains amphetamine substructure, not including Cathinones, returns an np array of type float32 and shape (2,0)
    '''
    if smiles is None:
        raise ValueError("SMILES string is None, what do you want me to do?")
    amphetamine = Chem.MolFromSmarts('[NH,NH2][CH1]([CH3,CH2CH3])[CH2]c1ccccc1') # restricts to methyl or ethyl group
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    has_amphetamine_substructure = mol.HasSubstructMatch(amphetamine)
    if has_amphetamine_substructure:
        return np.array([1.0, 0.0], dtype=np.float32)  # Amphetamine
    else:
        return np.array([0.0, 1.0], dtype=np.float32)  # Not Amphetamine


def is_amphetamine_polars(smiles_series: pl.Series, batch_size: int = 10000) -> pl.Series:
    """
    Parallelized check for amphetamine substructure over a polars Series of SMILES.
    Returns a polars Series of lists [is_amphetamine, not_amphetamine] as float32.
    """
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
                    # invalid SMILES -> treat as not-amphetamine
                    results.append([0.0, 1.0])
                    continue
                has_amphetamine = mol.HasSubstructMatch(amphetamine)
                if has_amphetamine:
                    results.append([1.0, 0.0])
                else:
                    results.append([0.0, 1.0])
            except Exception as e:
                # don't crash the whole pool for a single bad SMILES; log and mark as not-amphetamine
                print(f"Error checking SMILES {s}: {e}")
                results.append([0.0, 1.0])
        return results

    # Ensure we iterate native Python values (polars Series is iterable)
    smiles_iterable = (x for x in smiles_series)
    batches = list(batched(smiles_iterable, batch_size))
    with ProcessPoolExecutor() as executor:
        batch_results = list(executor.map(_is_amphetamine_batch, batches))
    flattened = list(chain(*batch_results))
    # Return a polars Series of list elements with float32 inner type
    return pl.Series(values=flattened, dtype=pl.Array(inner=pl.Float32, shape=(2,)))
