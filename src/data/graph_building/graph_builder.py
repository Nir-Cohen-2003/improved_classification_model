import math
import os
from concurrent.futures import ProcessPoolExecutor
from time import time
from typing import Iterator, List, Union

import numpy as np
import polars as pl

from ...configs import EncoderPretrainDataConfig, FinetuneDataConfig, HeadPretrainDataConfig
from .edge_generation import compute_edges_parallel

# ---------------------------------------------------------------------------
# Top-level, pickle-safe worker function for ProcessPoolExecutor.
# All arguments are plain Python types, numpy arrays, or lists — no lambdas,
# closures, or non-picklable objects.
# ---------------------------------------------------------------------------


def _build_graph_arrays_chunk(
    formula_arrays: List[np.ndarray],
    intensity_lists: List[list],
    dbe_lists: List[list],
    edges_list: List[np.ndarray],
    num_peaks: np.ndarray,
    energies: np.ndarray,
    masses: np.ndarray,
    spectrum_ids: np.ndarray,
    ion_modes: List[str],
    mol_labels: np.ndarray | None,
    formula_length: int,
    node_dim: int,
    per_edge_len: int,
    target_dtype: type,
    inference: bool,
) -> List[tuple]:
    """
    Build raw numpy arrays for a contiguous chunk of spectra.

    This function is designed to be dispatched to a ProcessPoolExecutor worker.
    It receives only pickle-safe inputs (numpy arrays, Python lists, scalars)
    and returns a list of tuples of numpy arrays and scalars (pickle-safe).

    Graph construction returns plain numpy arrays and scalars (pickle-safe)
    to avoid the expensive pickle overhead of returning PyG Data objects
    through ProcessPoolExecutor IPC.
    
    Note: Annotations (.y) are handled externally via AnnotatedLMDBGraphDataset.
    """
    ion_mode_positive = np.array([1.0, 0.0], dtype=np.float32)
    ion_mode_negative = np.array([0.0, 1.0], dtype=np.float32)

    chunk_size = len(formula_arrays)
    results: List[tuple] = []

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
        if ion_modes[i] == "P":
            nodes[:, formula_length + 3 :] = ion_mode_positive
        elif ion_modes[i] == "N":
            nodes[:, formula_length + 3 :] = ion_mode_negative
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

        # Build raw numpy arrays for edges
        edge_index_np = np.ascontiguousarray(edges_reshaped[:, :2].T)
        if per_edge_len > 2:
            edge_attr_np = edges_reshaped[:, 2:].astype(np.float32)
        else:
            edge_attr_np = None

        # Collect raw arrays and scalars
        # Note: Annotations are handled externally, only mol_label is stored
        if inference:
            mol_label_val = None
        else:
            assert mol_labels is not None, (
                "mol_labels must not be None in training mode"
            )
            mol_label_val = int(mol_labels[i])

        results.append(
            (
                nodes,
                edge_index_np,
                edge_attr_np,
                float(energies[i]),
                int(spectrum_ids[i]),
                mol_label_val,
                float(masses[i]),
            )
        )

    return results


def _build_graph_arrays_chunk_wrapper(args: tuple) -> List[tuple]:
    """
    Unpacks a single tuple argument into _build_graph_arrays_chunk kwargs.
    Needed because ProcessPoolExecutor.map passes a single positional arg per call,
    and we need to pass many arguments. Using a wrapper function (not a lambda)
    ensures pickle-safety.
    """
    return _build_graph_arrays_chunk(*args)


def _build_graph_arrays_chunk_vectorized(
    all_formulas: np.ndarray,
    all_intensities: np.ndarray,
    all_dbe: np.ndarray,
    all_edges: np.ndarray,
    node_offsets: np.ndarray,
    edge_offsets: np.ndarray,
    energies: np.ndarray,
    masses: np.ndarray,
    spectrum_ids: np.ndarray,
    ion_modes: np.ndarray,
    mol_labels: np.ndarray | None,
    formula_length: int,
    node_dim: int,
    per_edge_len: int,
    target_dtype: type,
    inference: bool,
) -> dict:
    """
    Build raw numpy arrays for a chunk of spectra using fully vectorized operations.

    This function eliminates per-spectrum Python loops by using concatenated arrays
    and offset-based indexing. It returns concatenated arrays with offset metadata
    that allows the parent process to reconstruct individual graphs.

    Args:
        all_formulas: Concatenated formula arrays (total_peaks, formula_length)
        all_intensities: Concatenated intensity values (total_peaks,)
        all_dbe: Concatenated DBE values (total_peaks,)
        all_edges: Concatenated edge arrays (total_edges, per_edge_len)
        node_offsets: Cumulative node counts (chunk_size + 1,)
        edge_offsets: Cumulative edge counts (chunk_size + 1,)
        energies: Per-spectrum collision energies (chunk_size,)
        masses: Per-spectrum precursor masses (chunk_size,)
        spectrum_ids: Per-spectrum IDs (chunk_size,)
        ion_modes: Per-spectrum ion modes encoded as uint8 0=P, 1=N (chunk_size,)
        mol_labels: Per-spectrum molecular labels (chunk_size,) or None
        formula_length: Length of formula vectors
        node_dim: Total dimension of node features
        per_edge_len: Length of each edge record (2 for all_to_all, etc.)
        target_dtype: dtype for molecular annotations (always np.float32)
        inference: Whether in inference mode

    Returns:
        Dict with concatenated arrays and offsets for reconstructing graphs
    """
    chunk_size = len(energies)
    total_peaks = node_offsets[-1]
    total_edges = edge_offsets[-1]

    # Validate offsets
    if node_offsets[-1] != all_formulas.shape[0]:
        raise ValueError(
            f"Node offset mismatch in chunk: expected {all_formulas.shape[0]} total peaks "
            f"from concatenated formulas, but node_offsets[-1]={node_offsets[-1]}. "
            f"Node offsets shape: {node_offsets.shape}, chunk_size: {chunk_size}"
        )
    if edge_offsets[-1] != all_edges.shape[0]:
        raise ValueError(
            f"Edge offset mismatch in chunk: expected {all_edges.shape[0]} total edges "
            f"from concatenated edges, but edge_offsets[-1]={edge_offsets[-1]}. "
            f"Edge offsets shape: {edge_offsets.shape}, chunk_size: {chunk_size}"
        )
    if len(node_offsets) != chunk_size + 1:
        raise ValueError(
            f"Node offsets length mismatch: expected {chunk_size + 1} for chunk_size={chunk_size}, "
            f"got {len(node_offsets)}"
        )
    if len(edge_offsets) != chunk_size + 1:
        raise ValueError(
            f"Edge offsets length mismatch: expected {chunk_size + 1} for chunk_size={chunk_size}, "
            f"got {len(edge_offsets)}"
        )

    # Pre-allocate node feature matrix
    nodes = np.empty((total_peaks, node_dim), dtype=np.float32)

    # 1. Fill formulas (implicit cast int64 -> float32)
    nodes[:, :formula_length] = all_formulas

    # 2. Fill DBE and intensity (direct copy)
    nodes[:, formula_length] = all_dbe
    nodes[:, formula_length + 1] = all_intensities

    # 3. Fill energy using np.repeat for broadcasting
    # Calculate peaks per spectrum
    peaks_per_spectrum = np.diff(node_offsets)
    energy_broadcast = np.repeat(energies / 100.0, peaks_per_spectrum)
    nodes[:, formula_length + 2] = energy_broadcast

    # 4. Fill ion mode using fancy indexing with repeat
    ion_mode_vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    ion_mode_repeated = np.repeat(ion_modes, peaks_per_spectrum)
    nodes[:, formula_length + 3:] = ion_mode_vectors[ion_mode_repeated]

    # 5. Process edges - convert local to global indices
    # Calculate edges per spectrum
    edges_per_spectrum = np.diff(edge_offsets)

    # Create offset for each edge (repeated for both src and dst columns)
    edge_node_offsets = np.repeat(node_offsets[:-1], edges_per_spectrum)

    # Split edges into index and attributes
    all_edge_index = all_edges[:, :2].T.copy()  # (2, total_edges)
    if per_edge_len > 2:
        all_edge_attr = all_edges[:, 2:].astype(np.float32)
    else:
        all_edge_attr = None

    # Add offsets to convert local node indices to global
    all_edge_index = all_edge_index + edge_node_offsets

    # Return concatenated arrays with offsets
    # Note: Annotations are handled externally via AnnotatedLMDBGraphDataset
    return {
        'nodes': nodes,
        'edge_index': all_edge_index,
        'edge_attr': all_edge_attr,
        'node_offsets': node_offsets,
        'edge_offsets': edge_offsets,
        'energies': energies,
        'masses': masses,
        'spectrum_ids': spectrum_ids,
        'mol_labels': mol_labels if not inference else None,
    }


def _build_graph_arrays_chunk_vectorized_wrapper(args: tuple) -> dict:
    """
    Unpacks a single tuple argument into _build_graph_arrays_chunk_vectorized kwargs.
    Wrapper for ProcessPoolExecutor compatibility.
    """
    return _build_graph_arrays_chunk_vectorized(*args)


DataConfigType = Union[EncoderPretrainDataConfig, HeadPretrainDataConfig, FinetuneDataConfig]


# Parallelism threshold: only worth spawning processes for large batches
PARALLEL_THRESHOLD = 1_000
VECTORIZED_CHUNK_SIZE = 20_000


def _iter_graph_dicts_from_chunk(chunk_result: dict) -> Iterator[dict]:
    """
    Yield per-spectrum numpy dicts from a single chunk result.

    The chunk result must have keys:
        'nodes', 'edge_index', 'edge_attr', 'node_offsets', 'edge_offsets',
        'energies', 'masses', 'spectrum_ids', 'mol_labels'

    Each yielded dict has keys: "x", "ei", "ea", "e", "sid", "m", "ml"
    matching the format produced by the previous `get_graphs` and expected by
    `LMDBGraphDataset.from_graphs` / `LMDBGraphDataset.from_graph_iterator`.

    Edge indices are localized by subtracting the spectrum's local node start
    and validated against num_nodes with a verbose error if the offset is wrong.
    """
    nodes = chunk_result["nodes"]
    edge_index = chunk_result["edge_index"]
    edge_attr = chunk_result["edge_attr"]
    node_offsets = chunk_result["node_offsets"]
    edge_offsets = chunk_result["edge_offsets"]
    energies = chunk_result["energies"]
    masses = chunk_result["masses"]
    spectrum_ids = chunk_result["spectrum_ids"]
    mol_labels = chunk_result["mol_labels"]

    chunk_size = len(energies)
    if mol_labels is None:
        has_mol_labels = False
    else:
        has_mol_labels = True

    for i in range(chunk_size):
        n_start, n_end = int(node_offsets[i]), int(node_offsets[i + 1])
        e_start, e_end = int(edge_offsets[i]), int(edge_offsets[i + 1])

        x = nodes[n_start:n_end]
        edge_index_local = (edge_index[:, e_start:e_end] - n_start).copy()
        num_nodes = x.shape[0]

        if edge_index_local.size > 0 and edge_index_local.max() >= num_nodes:
            raise ValueError(
                f"Graph at chunk-relative index {i} (spectrum_id={int(spectrum_ids[i])}): "
                f"edge_index max={int(edge_index_local.max())} but num_nodes={num_nodes}. "
                f"This indicates an offset mismatch in graph construction."
            )

        if edge_attr is not None:
            ea_slice = edge_attr[e_start:e_end]
        else:
            ea_slice = None

        g = {
            "x": x,
            "ei": edge_index_local,
            "ea": ea_slice,
            "e": float(energies[i]),
            "sid": int(spectrum_ids[i]),
            "m": float(masses[i]),
        }
        g["ml"] = int(mol_labels[i]) if has_mol_labels else None
        yield g


def iter_graphs(
    data: pl.DataFrame | pl.LazyFrame,
    data_config: DataConfigType,
    inference: bool = False,
) -> Iterator[dict]:
    """
    Stream per-spectrum numpy dicts for training or inference.

    This is the streaming counterpart to `get_graphs`. It performs the same
    validation, data prep, bulk extraction, edge generation, and parallel
    chunk construction as `get_graphs`, but yields each graph as soon as it
    is available rather than accumulating a giant in-memory list. It never
    concatenates the per-chunk arrays into a single global array.

    The function is a generator. Consumers can write graphs to disk (e.g.
    LMDB) one at a time, bounding peak memory to a single chunk.

    For callers that need a `List[dict]`, use `get_graphs` (a thin wrapper
    that materializes this iterator).

    Returns:
        Iterator of per-spectrum dicts with keys "x", "ei", "ea", "e", "sid",
        "m", "ml". Annotations (".y", "possible_targets") are NOT included
        here — they are injected at train time by AnnotatedLMDBGraphDataset.
    """
    graph_type = data_config.graph_type
    formula_length = data_config.formula_length

    # Required columns depend on whether we're doing inference or training
    required_columns = [
        "precursor_mass",
        "clean_spectrum_formula_array",
        "clean_spectrum_intensity",
        "spectrum_DBE",
        "num_clean_peaks",
        "Collision_energy_NCE",
        "spectrum_id",
        "Ion_mode",
    ]
    if not inference:
        required_columns.extend(["mol_label"])

    # Get column names for validation
    if isinstance(data, pl.LazyFrame):
        present_columns = data.collect_schema().names()
    else:
        present_columns = data.columns

    missing_columns = [col for col in required_columns if col not in present_columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns in dataframe: {missing_columns}. "
            f"Present columns: {present_columns}"
        )

    data = data.select(required_columns)

    if isinstance(data, pl.LazyFrame):
        data = data.collect()

    start_data_prep = time()
    # Data maintains order from split_df (no sort by precursor_mass)
    data = data.with_columns(pl.col("precursor_mass").round(4))
    num_spectra = data.height
    if num_spectra == 0:
        return
    end_data_prep = time()

    # ------------------------------------------------------------------
    # Phase A: Bulk extraction from Polars
    # ------------------------------------------------------------------
    start_extraction = time()
    formula_lists = data["clean_spectrum_formula_array"].to_list()
    formula_arrays = [np.array(f, dtype=np.int64) for f in formula_lists]

    intensity_lists = data["clean_spectrum_intensity"].to_list()
    dbe_lists = data["spectrum_DBE"].to_list()
    ion_modes = data["Ion_mode"].to_list()

    num_peaks = data["num_clean_peaks"].to_numpy().astype(np.int64)
    energies = data["Collision_energy_NCE"].to_numpy()
    masses = data["precursor_mass"].to_numpy()
    spectrum_ids = data["spectrum_id"].to_numpy()

    mol_labels = None
    if not inference:
        mol_labels = data["mol_label"].to_numpy()
    end_extraction = time()

    # ------------------------------------------------------------------
    # Phase B: Parallel edge generation (ThreadPoolExecutor in edge_generation.py)
    # ------------------------------------------------------------------
    start_edge_gen = time()
    edges_list = compute_edges_parallel(
        formula_arrays=formula_arrays,
        num_peaks=num_peaks,
        graph_type=graph_type,
        formula_length=formula_length,
    )
    end_edge_gen = time()

    # ------------------------------------------------------------------
    # Phase C: Graph construction (parallel for large batches) — streamed
    # ------------------------------------------------------------------
    start_graph_gen = time()

    # Shared config values for the build function
    node_dim = formula_length + 5  # formula + dbe + intensity + energy + ion_mode(2)
    target_dtype = np.float32  # Always float32 - annotations handled externally

    if graph_type == "undirected_tree":
        per_edge_len = 2 + formula_length
    elif graph_type == "anti_directed_tree":
        per_edge_len = 3 + formula_length
    elif graph_type == "all_to_all":
        per_edge_len = 2
    else:
        raise ValueError(f"Unknown graph_type: {graph_type}")

    # Compute edge counts and offsets for vectorized processing
    # Each edge array in edges_list is flat; validate divisibility before computing counts
    for idx, edges in enumerate(edges_list):
        if edges.shape[0] % per_edge_len != 0:
            raise ValueError(
                f"Spectrum index {idx} (spectrum_id={spectrum_ids[idx]}): "
                f"edge array length {edges.shape[0]} is not divisible by per_edge_len={per_edge_len} "
                f"(graph_type='{graph_type}', formula_length={formula_length}). "
                f"This indicates corrupted edge data for this spectrum."
            )
    edges_per_spectrum = np.array(
        [edges.shape[0] // per_edge_len for edges in edges_list], dtype=np.int64
    )
    edge_offsets = np.concatenate([[0], np.cumsum(edges_per_spectrum)])

    # Concatenate all edges into single array
    all_edges_concatenated = (
        np.concatenate(edges_list)
        if edges_list
        else np.empty(0, dtype=np.int64)
    )

    # Reshape to (total_edges, per_edge_len) if there are edges
    if all_edges_concatenated.size > 0:
        all_edges_concatenated = all_edges_concatenated.reshape(-1, per_edge_len)
    else:
        all_edges_concatenated = all_edges_concatenated.reshape(0, per_edge_len)

    # Concatenate formulas into single array
    all_formulas_concatenated = (
        np.vstack(formula_arrays)
        if formula_arrays
        else np.empty((0, formula_length), dtype=np.int64)
    )

    # Concatenate intensities and DBE
    all_intensities_concatenated = (
        np.concatenate([np.array(lst, dtype=np.float32) for lst in intensity_lists])
        if intensity_lists
        else np.empty(0, dtype=np.float32)
    )
    all_dbe_concatenated = (
        np.concatenate([np.array(lst, dtype=np.float32) for lst in dbe_lists])
        if dbe_lists
        else np.empty(0, dtype=np.float32)
    )

    # Compute node offsets
    node_offsets = np.concatenate([[0], np.cumsum(num_peaks)])

    # Encode ion modes as uint8 for efficient storage
    ion_modes_encoded = np.array(
        [0 if m == "P" else 1 if m == "N" else 2 for m in ion_modes], dtype=np.uint8
    )
    if np.any(ion_modes_encoded == 2):
        invalid_modes = [ion_modes[i] for i in np.where(ion_modes_encoded == 2)[0]]
        raise ValueError(
            f"Invalid ion mode values found: {set(invalid_modes)}. "
            f"Expected 'P' or 'N'. Offending spectrum_ids: "
            f"{[int(spectrum_ids[i]) for i in np.where(ion_modes_encoded == 2)[0][:10]]}"
        )

    try:
        if num_spectra <= PARALLEL_THRESHOLD:
            # Single-process: use vectorized function. The single chunk
            # result is fully materialized locally (no IPC), so we can
            # yield from it directly.
            chunk_result = _build_graph_arrays_chunk_vectorized(
                all_formulas=all_formulas_concatenated,
                all_intensities=all_intensities_concatenated,
                all_dbe=all_dbe_concatenated,
                all_edges=all_edges_concatenated,
                node_offsets=node_offsets,
                edge_offsets=edge_offsets,
                energies=energies,
                masses=masses,
                spectrum_ids=spectrum_ids,
                ion_modes=ion_modes_encoded,
                mol_labels=mol_labels,
                formula_length=formula_length,
                node_dim=node_dim,
                per_edge_len=per_edge_len,
                target_dtype=target_dtype,
                inference=inference,
            )
            yield from _iter_graph_dicts_from_chunk(chunk_result)
        else:
            # Multi-process: chunk the data using vectorized arrays.
            # Iterate over executor.map() and yield from each chunk as soon
            # as it arrives. This avoids holding all chunk arrays in memory
            # at once — only one chunk is resident at any time.
            max_workers = min(os.cpu_count() or 16, 16)
            num_chunks = math.ceil(num_spectra / VECTORIZED_CHUNK_SIZE)

            chunk_args = []
            for chunk_idx in range(num_chunks):
                start = chunk_idx * VECTORIZED_CHUNK_SIZE
                end = min(start + VECTORIZED_CHUNK_SIZE, num_spectra)

                # Slice offsets to get boundaries for this chunk
                chunk_node_offsets = node_offsets[start : end + 1] - node_offsets[start]
                chunk_edge_offsets = edge_offsets[start : end + 1] - edge_offsets[start]

                # Slice concatenated arrays
                n_start, n_end = node_offsets[start], node_offsets[end]
                e_start, e_end = edge_offsets[start], edge_offsets[end]

                chunk_args.append(
                    (
                        all_formulas_concatenated[n_start:n_end],
                        all_intensities_concatenated[n_start:n_end],
                        all_dbe_concatenated[n_start:n_end],
                        all_edges_concatenated[e_start:e_end],
                        chunk_node_offsets,
                        chunk_edge_offsets,
                        energies[start:end],
                        masses[start:end],
                        spectrum_ids[start:end],
                        ion_modes_encoded[start:end],
                        mol_labels[start:end] if mol_labels is not None else None,
                        formula_length,
                        node_dim,
                        per_edge_len,
                        target_dtype,
                        inference,
                    )
                )

            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                for chunk_result in executor.map(
                    _build_graph_arrays_chunk_vectorized_wrapper, chunk_args
                ):
                    yield from _iter_graph_dicts_from_chunk(chunk_result)
    finally:
        end_graph_gen = time()
        graph_gen_time = end_graph_gen - start_graph_gen
        # All graph construction/slicing is now done while streaming; assign the
        # whole elapsed time to the path actually taken for reporting parity
        # with the old separate parallel/sequential phase labels.
        if num_spectra > PARALLEL_THRESHOLD:
            parallel_time = graph_gen_time
            sequential_time = 0.0
            mode = "parallel"
        else:
            parallel_time = 0.0
            sequential_time = graph_gen_time
            mode = "sequential"
        print(
            f"[get_graphs] {num_spectra} spectra | "
            f"prep={end_data_prep - start_data_prep:.2f}s "
            f"extract={end_extraction - start_extraction:.2f}s "
            f"edges={end_edge_gen - start_edge_gen:.2f}s "
            f"graphs={graph_gen_time:.2f}s "
            f"parallel_graph={parallel_time:.2f}s "
            f"sequential_graph={sequential_time:.2f}s "
            f"total={end_graph_gen - start_data_prep:.2f}s"
            f" ({mode})"
        )


def get_graphs(
    data: pl.DataFrame | pl.LazyFrame,
    data_config: DataConfigType,
    inference: bool = False,
) -> List[dict]:
    """
    Materialize the streaming graph iterator into a `List[dict]`.

    Thin wrapper around `iter_graphs` for callers that need the full list
    materialized in memory (e.g. tests, inference, ad-hoc analyses). The
    streaming variant (`iter_graphs`) is the preferred entry point for
    production paths that write to LMDB in batches — it bounds peak memory
    to a single chunk.

    Returns a list of plain dicts with numpy arrays (not PyG Data objects).
    This avoids the overhead of creating torch tensors just to serialize them
    back to numpy for LMDB storage. Callers that need PyG Data objects
    (e.g. inference) should convert via graph_dataloader._numpy_dict_to_data().

    For large batches, graph array construction is parallelized across
    multiple processes using chunk-based ProcessPoolExecutor dispatch.
    Edge generation is always parallelized via ThreadPoolExecutor (in edge_generation.py).

    Args:
        data: Input dataframe with spectrum data
        data_config: Data configuration (from config.py)
        inference: Whether the data contains molecular information
    """
    return list(iter_graphs(data, data_config, inference=inference))
