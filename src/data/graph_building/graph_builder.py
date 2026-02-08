import polars as pl
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric import EdgeIndex
from time import time
from typing import List
from concurrent.futures import ThreadPoolExecutor
import os
from .edge_generation import (
    _get_edges_undirected_tree_numba,
    _get_edges_antidirected_tree_numba,
    _get_edges_all_to_all_numba,
    compute_edges_parallel
)
from ...config import DataConfig


def get_graphs(
    data: pl.DataFrame | pl.LazyFrame,
    data_config: DataConfig,
    inference: bool = False,
) -> List[Data]:
    """
    Create graphs for training or inference.
    Args:
        data: Input dataframe with spectrum data
        data_config: Data configuration (from config.py)
        inference: Whether the data contains molecular information
    """

    graph_type = data_config.graph_type
    formula_length = data_config.formula_length

    # Required columns depend on whether we're doing inference or training
    required_columns = [
        'precursor_mass', 'clean_spectrum_formula_array',
        'clean_spectrum_intensity', 'spectrum_DBE', 'num_clean_peaks',
        'Collision_energy_NCE', 'spectrum_id', 'Ion_mode']
    if not inference:
        required_columns.extend(['mol_annotation', 'mol_label'])

    if isinstance(data, pl.LazyFrame):
        present_columns = data.collect_schema().names()
    else:
        present_columns = data.columns
    missing_columns = [col for col in required_columns if col not in present_columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in dataframe: {missing_columns}")

    data = data.select(required_columns)

    if isinstance(data, pl.LazyFrame):
        data = data.collect()

    start_data_prep = time()
    data = data.sort(pl.col('precursor_mass'))
    data = data.with_columns(pl.col('precursor_mass').round(4))
    num_spectra = data.height
    if num_spectra == 0:
        return []
    end_data_prep = time()

    start_extraction = time()
    # Extract formula arrays as list of numpy arrays (Fix 1)
    # .to_list() on pl.List(pl.Array(Int64, 7)) returns list of lists-of-lists
    formula_lists = data['clean_spectrum_formula_array'].to_list()
    formula_arrays = [np.array(f, dtype=np.int64) for f in formula_lists]

    # Extract other list columns (Fix 2 - Phase A)
    intensity_lists = data['clean_spectrum_intensity'].to_list()
    dbe_lists = data['spectrum_DBE'].to_list()
    ion_modes = data['Ion_mode'].to_list()

    # Extract scalar columns as numpy arrays
    num_peaks = data['num_clean_peaks'].to_numpy()
    energies = data['Collision_energy_NCE'].to_numpy()
    masses = data['precursor_mass'].to_numpy()
    spectrum_ids = data['spectrum_id'].to_numpy()

    # Extract training-specific columns if needed
    mol_annotations = None
    mol_labels = None
    if not inference:
        mol_annotations = data['mol_annotation'].to_list()
        mol_labels = data['mol_label'].to_numpy()
    end_extraction = time()

    start_edge_gen = time()
    # Generate edges in parallel (Fix 1 + Fix 3)
    edges_list = compute_edges_parallel(
        formula_arrays=formula_arrays,
        num_peaks=num_peaks,
        graph_type=graph_type,
        formula_length=formula_length
    )
    end_edge_gen = time()

    start_graph_gen = time()
    # Pre-compute ion mode arrays (Fix 2)
    ion_mode_positive = np.array([1.0, 0.0], dtype=np.float32)
    ion_mode_negative = np.array([0.0, 1.0], dtype=np.float32)

    # Determine node dimension
    node_dim = formula_length + 5  # formula(7) + dbe(1) + intensity(1) + energy(1) + ion_mode(2)

    # Determine target dtype for annotations
    target_dtype = np.float32
    if not inference and data_config.mol_annotation == "fingerprint":
        target_dtype = np.int8

    # Determine per-edge length for reshaping
    if graph_type == "undirected_tree":
        per_edge_len = 2 + formula_length
    elif graph_type == "anti_directed_tree":
        per_edge_len = 3 + formula_length
    elif graph_type == "all_to_all":
        per_edge_len = 2
    else:
        raise ValueError(f"Unknown graph_type: {graph_type}")

    graphs: List[Data] = []
    if __name__ == '__main__':
        mode_str = "inference" if inference else "training"
        print(f"converting {num_spectra} spectra to graphs for {mode_str}...")

    for i in range(num_spectra):
        nf = int(num_peaks[i])

        # Validate formula array shape (Fix 2 - safety check)
        if formula_arrays[i].shape[0] != nf:
            raise ValueError(
                f"Formula array has {formula_arrays[i].shape[0]} rows but "
                f"num_clean_peaks={nf} for spectrum_id={spectrum_ids[i]}"
            )

        # Pre-allocate node feature matrix (Fix 2 - Phase B)
        nodes = np.empty((nf, node_dim), dtype=np.float32)

        # Fill formula (implicit cast int64 -> float32)
        nodes[:, :formula_length] = formula_arrays[i]

        # Fill DBE and intensity
        nodes[:, formula_length] = dbe_lists[i]
        nodes[:, formula_length + 1] = intensity_lists[i]

        # Fill energy (scalar broadcast)
        nodes[:, formula_length + 2] = energies[i] / 100.0

        # Fill ion mode
        if ion_modes[i] == 'P':
            nodes[:, formula_length + 3:] = ion_mode_positive
        elif ion_modes[i] == 'N':
            nodes[:, formula_length + 3:] = ion_mode_negative
        else:
            raise ValueError(f"Invalid ion mode: {ion_modes[i]}")

        # Process edges
        edges_flat = edges_list[i]

        if edges_flat.size % per_edge_len != 0:
            raise ValueError(
                f"Edge array length {edges_flat.size} is not divisible by expected "
                f"per-edge length {per_edge_len}. This indicates a mismatch between "
                f"edge generation and config (formula_length={formula_length} / graph_type={graph_type})."
            )

        edges_reshaped = edges_flat.reshape(-1, per_edge_len)

        # Convert to tensors (Fix 4 - zero-copy where possible)
        x = torch.from_numpy(nodes)

        # edge_index needs to be contiguous after transpose
        edge_index_np = edges_reshaped[:, :2].T
        edge_index = torch.from_numpy(np.ascontiguousarray(edge_index_np))

        if per_edge_len > 2:
            edge_attr = torch.from_numpy(edges_reshaped[:, 2:].astype(np.float32))
        else:
            # all_to_all has no edge attributes
            edge_attr = torch.empty((edges_reshaped.shape[0], 0), dtype=torch.float32)

        # Create graph data
        if inference:
            g = Data(
                x=x,
                edge_index=EdgeIndex(edge_index),
                edge_attr=edge_attr,
                energy=torch.tensor(energies[i], dtype=x.dtype),
                mass=torch.tensor(masses[i], dtype=x.dtype),
                spectrum_id=torch.tensor(spectrum_ids[i], dtype=torch.int64)
            )
        else:
            # Training mode - include annotation and labels
            assert mol_annotations is not None, "mol_annotations should not be None in training mode"
            assert mol_labels is not None, "mol_labels should not be None in training mode"
            molecular_annotation = np.array(mol_annotations[i], dtype=target_dtype).reshape(1, -1)
            mol_annotation = torch.from_numpy(molecular_annotation)

            g = Data(
                x=x,
                y=mol_annotation,
                edge_index=EdgeIndex(edge_index),
                edge_attr=edge_attr,
                energy=torch.tensor(energies[i], dtype=x.dtype),
                spectrum_id=torch.tensor(spectrum_ids[i], dtype=torch.int64),
                mol_label=torch.tensor(mol_labels[i], dtype=torch.int64),
                mass=torch.tensor(masses[i], dtype=x.dtype),
            )

        graphs.append(g)

    end_graph_gen = time()

    if __name__ == '__main__':
        print(f"Data preparation time: {end_data_prep - start_data_prep:.2f}s")
        print(f"Column extraction time: {end_extraction - start_extraction:.2f}s")
        print(f"Edge generation time: {end_edge_gen - start_edge_gen:.2f}s")
        print(f"Graph generation time: {end_graph_gen - start_graph_gen:.2f}s")
        print(f"Total processing time for {num_spectra} spectra: {end_graph_gen - start_data_prep:.2f}s")

    return graphs
