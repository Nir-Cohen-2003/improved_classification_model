import polars as pl
import numpy as np
from numba import jit
from typing import List
from concurrent.futures import ThreadPoolExecutor
import os

from ..logging_utils import log_call, log_function


@log_function
def compute_edges_parallel(
    formula_arrays: List[np.ndarray],
    num_peaks: np.ndarray,
    graph_type: str,
    formula_length: int
) -> List[np.ndarray]:
    """
    Compute edges for multiple spectra in parallel using ThreadPoolExecutor.
    
    Uses ThreadPoolExecutor because Numba JIT functions release the GIL in nopython mode,
    allowing true parallelism with threads without pickle/IPC overhead.
    
    Args:
        formula_arrays: List of formula arrays, each of shape (num_frag, formula_length)
        num_peaks: Array of peak counts for all_to_all graph type
        graph_type: Type of graph ("all_to_all", "undirected_tree", "anti_directed_tree")
        formula_length: Length of formula vectors (typically 7)
    
    Returns:
        List of edge arrays, one per spectrum
    """
    # Warm up Numba JIT to avoid compilation overhead in workers (Fix 3)
    _dummy = np.zeros((2, formula_length), dtype=np.int64)
    if graph_type in ("undirected_tree", "anti_directed_tree"):
        _get_edges_undirected_tree_numba(_dummy, formula_length)
        _get_edges_antidirected_tree_numba(_dummy, formula_length)
    elif graph_type == "all_to_all":
        _get_edges_all_to_all_numba(2)

    # Determine which function to use and prepare args
    if graph_type == "all_to_all":
        fn = _get_edges_all_to_all_numba
        args_list = [(int(n),) for n in num_peaks]
    elif graph_type == "undirected_tree":
        fn = _get_edges_undirected_tree_numba
        args_list = [(arr, formula_length) for arr in formula_arrays]
    elif graph_type == "anti_directed_tree":
        fn = _get_edges_antidirected_tree_numba
        args_list = [(arr, formula_length) for arr in formula_arrays]
    else:
        raise ValueError(f"Unknown graph_type: {graph_type}")

    num_spectra = len(args_list)
    
    # For small batches, use single-threaded to avoid thread overhead
    if num_spectra < 100:
        return [fn(*args) for args in args_list]

    # Use ThreadPoolExecutor for parallel execution (Fix 3)
    # Cap max_workers to avoid memory pressure with large spectra
    max_workers = min(os.cpu_count() or 4, 16)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        with log_call("ThreadPoolExecutor.map(edges)", n_jobs=len(args_list)):
            results = list(executor.map(lambda a: fn(*a), args_list))
    
    return results


def get_edges_all_to_all(number_of_fragments) -> pl.Series:
    """
    Legacy wrapper for backwards compatibility.
    Converts input to list if needed and returns Polars Series.
    """
    if isinstance(number_of_fragments, pl.Series):
        number_of_fragments = number_of_fragments.to_list()
    
    spectra_edges = []
    for num in number_of_fragments:
        spectra_edges.append(_get_edges_all_to_all_numba(num))
    
    return pl.Series(values=spectra_edges, dtype=pl.List(pl.Int64))


@jit(nopython=True)
def _get_edges_all_to_all_numba(num_frag: int) -> np.ndarray:
    """
    Generates a complete graph (all-to-all) edge index for a given number of fragments.
    Each fragment is connected to every other fragment.
    Args:
        num_frag: Number of fragments (nodes) in the graph.
    Returns:
        A NumPy array representing the edge index in flattened COO format (shape: (2*num_edges,)),
        which is pairs of src dst.
    """
    max_edges = num_frag * num_frag
    
    idx = 0
    result = np.empty((2 * max_edges), dtype=np.int64)
    for i in range(num_frag):
        for j in range(num_frag):
            if i != j:
                result[idx] = i
                result[idx + 1] = j
                idx += 2
    # Remove unused space in the result array   
    result = result[:idx]
    
    return result


def get_edges_undirected_tree(spectra, formula_length: int = 7):
    """
    Legacy wrapper for backwards compatibility.
    """
    spectra_edges = []
    for spectrum in spectra:
        spectrum = np.array(spectrum)
        spectra_edges.append(_get_edges_undirected_tree_numba(spectrum, formula_length=formula_length))
    
    return pl.Series(values=spectra_edges, dtype=pl.List(pl.Int64))


@jit(nopython=True)
def _get_edges_undirected_tree_numba(spectrum: np.ndarray, formula_length: int = 7) -> np.ndarray:
    """
    Calculates edges for an undirected tree graph based on fragment formulas.

    An edge exists between fragments i and j if the formula of i is element-wise
    greater than or equal to the formula of j, OR if the formula of j is
    element-wise greater than or equal to the formula of i.

    Args:
        spectrum: A NumPy array where each row represents a fragment's formula
                    (e.g., counts of C, H, O, N, ...). Shape (num_frag, num_elements).

    Returns:
        A NumPy array representing the edge index in flattened COO format
        (shape: (2 + num_edge_features * num_edges,)), storing pairs [src1, dst1, src2, dst2, ...].
    """
    num_frag = spectrum.shape[0]
    if num_frag < 2:
        return np.empty(0, dtype=np.int64)

    # Maximum possible directed edges = num_frag * (num_frag - 1).
    # Each directed edge (src, dst) takes 2 slots in the flattened array.
    max_elements = (2 + formula_length) * num_frag * (num_frag - 1)
    # Ensure max_elements is not negative if num_frag is 0 or 1 (though caught by num_frag < 2)
    if max_elements < 0:
        max_elements = 0
        
    result_array = np.empty(max_elements, dtype=np.int64)
    current_idx = 0  # Index for the flattened result_array

    # Iterate through unique pairs of fragments (i, j) where i < j.
    for i in range(num_frag):
        for j in range(i + 1, num_frag):
            # Calculate the difference between fragment formulas.
            diff = spectrum[i] - spectrum[j]

            # Check if all elements in the difference are non-negative (i >= j element-wise).
            all_positive = np.all(diff >= 0)

            # Check if all elements in the difference are non-positive (i <= j element-wise).
            all_negative = np.all(diff <= 0)

            # If either condition is met, add edges in both directions (i, j) and (j, i).
            if all_positive or all_negative:
                # Add edge (i, j)
                result_array[current_idx] = i
                result_array[current_idx + 1] = j
                current_idx += 2
                result_array[current_idx:current_idx + formula_length] = diff  # formula of the neutral loss
                current_idx += formula_length
                # Add edge (j, i)
                result_array[current_idx] = j
                result_array[current_idx + 1] = i
                current_idx += 2
                result_array[current_idx:current_idx + formula_length] = -diff
                current_idx += formula_length

    return result_array[:current_idx]


def get_edges_antidirected_tree(spectra, formula_length: int = 7):
    """
    Legacy wrapper for backwards compatibility.
    """
    spectra_edges = []
    for spectrum in spectra:
        spectrum = np.array(spectrum)
        spectra_edges.append(_get_edges_antidirected_tree_numba(spectrum, formula_length=formula_length))
    
    return pl.Series(values=spectra_edges, dtype=pl.List(pl.Int64))


@jit(nopython=True)
def _get_edges_antidirected_tree_numba(spectrum: np.ndarray, formula_length: int = 7) -> np.ndarray:
    """
    Calculates edges for an anti-directed tree graph based on fragment formulas, where the edge 
    from parent to child is positive and the edge from child to parent is negative, 
    and both are added to the graph.

    An edge exists between fragments i and j if the formula of i is element-wise
    greater than or equal to the formula of j, OR if the formula of j is
    element-wise greater than or equal to the formula of i.

    Args:
        spectrum: A NumPy array where each row represents a fragment's formula
                    (e.g., counts of C, H, O, N, ...). Shape (num_frag, num_elements).

    Returns:
        A NumPy array representing the edge index in flattened COO format
        (shape: (3 * num_edges,)), storing pairs [src1, dst1, weight, ...].
    """
    num_frag = spectrum.shape[0]
    if num_frag < 2:
        return np.empty(0, dtype=np.int64)

    # Maximum possible directed edges = num_frag * (num_frag - 1).
    # Each directed edge (src, dst) takes 2 slots in the flattened array.
    max_elements = (3 + formula_length) * num_frag * (num_frag - 1)
    # Ensure max_elements is not negative if num_frag is 0 or 1 (though caught by num_frag < 2)
    if max_elements < 0:
        max_elements = 0
        
    result_array = np.empty(max_elements, dtype=np.int64)
    current_idx = 0  # Index for the flattened result_array

    # Iterate through unique pairs of fragments (i, j) where i < j.
    for i in range(num_frag):
        for j in range(i + 1, num_frag):
            # Calculate the difference between fragment formulas.
            diff = spectrum[i] - spectrum[j]

            # Check if all elements in the difference are non-negative (i >= j element-wise).
            all_positive = np.all(diff >= 0)

            # Check if all elements in the difference are non-positive (i <= j element-wise).
            all_negative = np.all(diff <= 0)

            # from parent to child is positive and from child to parent is negative.
            # the 2 conditions are there only since the spectra might not be sorted,
            # but since there can't be 2 identical fragments, they are mutually exclusive.
            if all_positive:
                result_array[current_idx] = i
                result_array[current_idx + 1] = j
                result_array[current_idx + 2] = 1  # Positive edge
                current_idx += 3
                result_array[current_idx:current_idx + formula_length] = diff
                current_idx += formula_length
                result_array[current_idx] = j
                result_array[current_idx + 1] = i
                result_array[current_idx + 2] = -1
                current_idx += 3
                result_array[current_idx:current_idx + formula_length] = -diff
                current_idx += formula_length
            elif all_negative:
                result_array[current_idx] = i
                result_array[current_idx + 1] = j
                result_array[current_idx + 2] = -1
                current_idx += 3
                result_array[current_idx:current_idx + formula_length] = diff
                current_idx += formula_length
                result_array[current_idx] = j
                result_array[current_idx + 1] = i
                result_array[current_idx + 2] = 1
                current_idx += 3
                result_array[current_idx:current_idx + formula_length] = -diff
                current_idx += formula_length

    return result_array[:current_idx]
