import polars as pl
import numpy as np
import torch
from torch_geometric.data import Data
from time import time
from typing import List
from concurrent.futures import ProcessPoolExecutor
import os
import math
from .edge_generation import compute_edges_parallel
from ...config import DataConfig


# ---------------------------------------------------------------------------
# Top-level, pickle-safe worker function for ProcessPoolExecutor.
# All arguments are plain Python types, numpy arrays, or lists — no lambdas,
# closures, or non-picklable objects.
# ---------------------------------------------------------------------------

def _build_graphs_chunk(
    formula_arrays: List[np.ndarray],
    intensity_lists: List[list],
    dbe_lists: List[list],
    edges_list: List[np.ndarray],
    num_peaks: np.ndarray,
    energies: np.ndarray,
    masses: np.ndarray,
    spectrum_ids: np.ndarray,
    ion_modes: List[str],
    mol_annotations: list | None,
    mol_labels: np.ndarray | None,
    formula_length: int,
    node_dim: int,
    per_edge_len: int,
    target_dtype: type,
    inference: bool,
) -> List[Data]:
    """
    Build PyG Data objects for a contiguous chunk of spectra.

    This function is designed to be dispatched to a ProcessPoolExecutor worker.
    It receives only pickle-safe inputs (numpy arrays, Python lists, scalars)
    and returns a list of PyG Data objects (also pickle-safe).

    Edge indices are stored as plain torch.Tensor (NOT EdgeIndex) to avoid
    pickle roundtrip issues with torch 2.7 + PyG 2.6. EdgeIndex wrapping
    happens at load time in graph_dataloader.py.
    """
    ion_mode_positive = np.array([1.0, 0.0], dtype=np.float32)
    ion_mode_negative = np.array([0.0, 1.0], dtype=np.float32)

    chunk_size = len(formula_arrays)
    graphs: List[Data] = []

    for i in range(chunk_size):
        nf = int(num_peaks[i])

        # Validate formula array shape
        if formula_arrays[i].shape[0] != nf:
            raise ValueError(
                f"Formula array has {formula_arrays[i].shape[0]} rows but "
                f"num_clean_peaks={nf} for spectrum_id={spectrum_ids[i]}"
            )

        # Pre-allocate node feature matrix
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
            raise ValueError(
                f"Invalid ion mode: '{ion_modes[i]}' for spectrum_id={spectrum_ids[i]}. "
                f"Expected 'P' or 'N'."
            )

        # Process edges
        edges_flat = edges_list[i]

        if edges_flat.size % per_edge_len != 0:
            raise ValueError(
                f"Edge array length {edges_flat.size} is not divisible by expected "
                f"per-edge length {per_edge_len}. This indicates a mismatch between "
                f"edge generation and config (formula_length={formula_length} / "
                f"graph_type with per_edge_len={per_edge_len})."
            )

        edges_reshaped = edges_flat.reshape(-1, per_edge_len)

        # Convert to tensors (zero-copy where possible)
        x = torch.from_numpy(nodes)

        # edge_index: plain torch.Tensor (NOT EdgeIndex — see docstring)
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
                edge_index=edge_index,
                edge_attr=edge_attr,
                energy=torch.tensor(energies[i], dtype=x.dtype),
                mass=torch.tensor(masses[i], dtype=x.dtype),
                spectrum_id=torch.tensor(spectrum_ids[i], dtype=torch.int64)
            )
        else:
            # Training mode - include annotation and labels
            assert mol_annotations is not None, (
                "mol_annotations must not be None in training mode"
            )
            assert mol_labels is not None, (
                "mol_labels must not be None in training mode"
            )
            molecular_annotation = np.array(
                mol_annotations[i], dtype=target_dtype
            ).reshape(1, -1)
            mol_annotation = torch.from_numpy(molecular_annotation)

            g = Data(
                x=x,
                y=mol_annotation,
                edge_index=edge_index,
                edge_attr=edge_attr,
                energy=torch.tensor(energies[i], dtype=x.dtype),
                spectrum_id=torch.tensor(spectrum_ids[i], dtype=torch.int64),
                mol_label=torch.tensor(mol_labels[i], dtype=torch.int64),
                mass=torch.tensor(masses[i], dtype=x.dtype),
            )

        graphs.append(g)

    return graphs


def _build_graphs_chunk_wrapper(args: tuple) -> List[Data]:
    """
    Unpacks a single tuple argument into _build_graphs_chunk kwargs.
    Needed because ProcessPoolExecutor.map passes a single positional arg per call,
    and we need to pass many arguments. Using a wrapper function (not a lambda)
    ensures pickle-safety.
    """
    return _build_graphs_chunk(*args)


def get_graphs(
    data: pl.DataFrame | pl.LazyFrame,
    data_config: DataConfig,
    inference: bool = False,
) -> List[Data]:
    """
    Create graphs for training or inference.

    For batches > 20,000 spectra, graph construction is parallelized across
    multiple processes using chunk-based ProcessPoolExecutor dispatch.
    Edge generation is always parallelized via ThreadPoolExecutor (in edge_generation.py).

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

    # ------------------------------------------------------------------
    # Phase A: Bulk extraction from Polars
    # ------------------------------------------------------------------
    start_extraction = time()
    formula_lists = data['clean_spectrum_formula_array'].to_list()
    formula_arrays = [np.array(f, dtype=np.int64) for f in formula_lists]

    intensity_lists = data['clean_spectrum_intensity'].to_list()
    dbe_lists = data['spectrum_DBE'].to_list()
    ion_modes = data['Ion_mode'].to_list()

    num_peaks = data['num_clean_peaks'].to_numpy()
    energies = data['Collision_energy_NCE'].to_numpy()
    masses = data['precursor_mass'].to_numpy()
    spectrum_ids = data['spectrum_id'].to_numpy()

    mol_annotations = None
    mol_labels = None
    if not inference:
        mol_annotations = data['mol_annotation'].to_list()
        mol_labels = data['mol_label'].to_numpy()
    end_extraction = time()

    # ------------------------------------------------------------------
    # Phase B: Parallel edge generation (ThreadPoolExecutor in edge_generation.py)
    # ------------------------------------------------------------------
    start_edge_gen = time()
    edges_list = compute_edges_parallel(
        formula_arrays=formula_arrays,
        num_peaks=num_peaks,
        graph_type=graph_type,
        formula_length=formula_length
    )
    end_edge_gen = time()

    # ------------------------------------------------------------------
    # Phase C: Graph construction (parallel for large batches)
    # ------------------------------------------------------------------
    start_graph_gen = time()

    # Shared config values for the build function
    node_dim = formula_length + 5  # formula + dbe + intensity + energy + ion_mode(2)
    target_dtype = np.float32
    if not inference and data_config.mol_annotation == "fingerprint":
        target_dtype = np.int8

    if graph_type == "undirected_tree":
        per_edge_len = 2 + formula_length
    elif graph_type == "anti_directed_tree":
        per_edge_len = 3 + formula_length
    elif graph_type == "all_to_all":
        per_edge_len = 2
    else:
        raise ValueError(f"Unknown graph_type: {graph_type}")

    # Parallelism threshold: only worth spawning processes for large batches
    PARALLEL_THRESHOLD = 20_000

    if num_spectra <= PARALLEL_THRESHOLD:
        # Single-process: call the build function directly
        graphs = _build_graphs_chunk(
            formula_arrays=formula_arrays,
            intensity_lists=intensity_lists,
            dbe_lists=dbe_lists,
            edges_list=edges_list,
            num_peaks=num_peaks,
            energies=energies,
            masses=masses,
            spectrum_ids=spectrum_ids,
            ion_modes=ion_modes,
            mol_annotations=mol_annotations,
            mol_labels=mol_labels,
            formula_length=formula_length,
            node_dim=node_dim,
            per_edge_len=per_edge_len,
            target_dtype=target_dtype,
            inference=inference,
        )
    else:
        # Multi-process: chunk the data and dispatch
        max_workers = min(os.cpu_count() or 4, 16)
        chunk_size = math.ceil(num_spectra / max_workers)

        chunk_args = []
        for start in range(0, num_spectra, chunk_size):
            end = min(start + chunk_size, num_spectra)
            chunk_args.append((
                formula_arrays[start:end],
                intensity_lists[start:end],
                dbe_lists[start:end],
                edges_list[start:end],
                num_peaks[start:end],       # numpy slice — contiguous copy on pickle
                energies[start:end],
                masses[start:end],
                spectrum_ids[start:end],
                ion_modes[start:end],
                mol_annotations[start:end] if mol_annotations is not None else None,
                mol_labels[start:end] if mol_labels is not None else None,
                formula_length,
                node_dim,
                per_edge_len,
                target_dtype,
                inference,
            ))

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            chunk_results = list(executor.map(_build_graphs_chunk_wrapper, chunk_args))

        # Flatten chunk results into a single list
        graphs: List[Data] = []
        for chunk in chunk_results:
            graphs.extend(chunk)

    end_graph_gen = time()

    print(
        f"[get_graphs] {num_spectra} spectra | "
        f"prep={end_data_prep - start_data_prep:.2f}s "
        f"extract={end_extraction - start_extraction:.2f}s "
        f"edges={end_edge_gen - start_edge_gen:.2f}s "
        f"graphs={end_graph_gen - start_graph_gen:.2f}s "
        f"total={end_graph_gen - start_data_prep:.2f}s"
        f"{' (parallel)' if num_spectra > PARALLEL_THRESHOLD else ' (sequential)'}"
    )

    return graphs
