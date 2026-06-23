import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor

import lmdb
import numpy as np
import torch
from torch_geometric import EdgeIndex
from torch_geometric.data import Batch, Data, Dataset

from .logging_utils import log_call


def _to_scalar(val):
    if torch.is_tensor(val):
        return val.item()
    return val


def _graph_to_numpy_dict(graph: Data | None) -> dict:
    # Validate graph is not None with verbose error per AGENTS.md
    if graph is None:
        raise ValueError(
            f"Cannot serialize None graph to numpy dict. "
            f"Expected torch_geometric.data.Data object but got None. "
            f"This indicates a bug in graph construction where a None value "
            f"was included in the graphs list passed to serialization."
        )

    if not isinstance(graph, Data):
        raise TypeError(
            f"Expected torch_geometric.data.Data object for serialization, "
            f"but got {type(graph).__name__}. "
            f"Value: {graph!r}"
        )

    # Validate required attributes exist. Use getattr rather than vars()/subscript
    # because PyG Data stores attributes in an internal _store, so vars(graph)[attr]
    # can raise KeyError even when the attribute is present.
    required_attrs = ["x", "edge_index", "energy", "spectrum_id", "mass"]
    missing = [attr for attr in required_attrs if getattr(graph, attr, None) is None]
    if missing:
        raise ValueError(
            f"Graph missing required attribute(s) {missing} for serialization. "
            f"Graph has attributes: {list(graph.keys())}. "
            f"Spectrum ID: {getattr(graph, 'spectrum_id', None)}"
        )

    edge_attr = graph.edge_attr
    edge_attr_np = None
    if edge_attr is not None:
        edge_attr_np = edge_attr.cpu().numpy()

    raw = {
        "x": graph.x.cpu().numpy(),
        "ei": graph.edge_index.as_tensor().cpu().numpy() if isinstance(graph.edge_index, EdgeIndex) else graph.edge_index.cpu().numpy(),
        "ea": edge_attr_np,
        "e": float(_to_scalar(graph.energy)),
        "sid": int(_to_scalar(graph.spectrum_id)),
        "m": float(_to_scalar(graph.mass)),
    }

    # NOTE: .y (annotations) and .possible_targets are intentionally NOT serialized here.
    # They are injected at train time by AnnotatedLMDBGraphDataset.__getitem__() to allow
    # the same LMDB graphs to be reused with different annotation types (fingerprint,
    # all_classes, single class) without rebuilding the graph structure.
    # PyG Data has y=None by default, so hasattr(graph, "y") would incorrectly return True.
    if graph.mol_label is not None:
        raw["ml"] = int(_to_scalar(graph.mol_label))

    return raw


def _numpy_dict_to_data(raw: dict) -> Data:
    """Convert a numpy dict (as stored in LMDB) back to a PyG Data object."""
    x = torch.from_numpy(raw["x"])
    edge_index = EdgeIndex(torch.from_numpy(raw["ei"]))
    edge_attr_np = raw.get("ea")
    if edge_attr_np is not None:
        edge_attr = torch.from_numpy(edge_attr_np)
    else:
        edge_attr = torch.empty((edge_index.shape[1], 0), dtype=torch.float32)

    g = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        energy=torch.tensor(raw["e"], dtype=x.dtype),
        mass=torch.tensor(raw["m"], dtype=x.dtype),
        spectrum_id=torch.tensor(raw["sid"], dtype=torch.int64),
    )

    if "y" in raw:
        g.y = torch.from_numpy(raw["y"])
    g.mol_label = torch.tensor(raw["ml"], dtype=torch.int64) if raw.get("ml") is not None else None
    if "pt" in raw:
        g.possible_targets = torch.from_numpy(raw["pt"])

    return g


def _numpy_dicts_to_data_list(dicts: list[dict]) -> list[Data]:
    """Convert a list of numpy dicts to a list of PyG Data objects."""
    return [_numpy_dict_to_data(d) for d in dicts]


class LMDBGraphDataset(Dataset):
    """
    Stores PyG graphs in LMDB. Opens LMDB environment lazily per process to avoid
    inheriting C-level handles across multiprocessing forks (common cause of segfaults).

    Graphs are stored in LMDB as dictionaries of numpy arrays and scalars, then
    reconstructed into torch_geometric.data.Data at load time. This avoids the
    large pickle overhead of serializing Data objects directly.
    """

    def __init__(
        self, lmdb_path, readonly=True, possible_targets_path: str | None = None
    ):
        super().__init__()
        # keep path/flags for lazy open; do NOT keep env handle across process boundaries
        self.lmdb_path = lmdb_path
        self.readonly = readonly
        self.env = None  # will be opened lazily in the current process
        self.possible_targets_path = possible_targets_path
        self.pt_array = None
        if self.possible_targets_path is not None:
            import numpy as np

            self.pt_array = np.load(self.possible_targets_path, mmap_mode="r")

        # read length once (open temporary env and close immediately)
        tmp_env = lmdb.open(
            lmdb_path,
            map_size=2**40,
            subdir=False,
            readonly=readonly,
            lock=not readonly,
        )
        with tmp_env.begin() as txn:
            length_bytes = txn.get(b"__len__")
            self.length = pickle.loads(length_bytes) if length_bytes else 0
        tmp_env.close()

    def _ensure_env(self):
        if self.env is None:
            # open env for the current process / worker
            self.env = lmdb.open(
                self.lmdb_path,
                map_size=2**40,
                subdir=False,
                readonly=self.readonly,
                lock=not self.readonly,
            )

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # ensure env is opened in this process (worker or main)
        self._ensure_env()
        with self.env.begin() as txn:
            graph_bytes = txn.get(str(idx).encode())
            if graph_bytes is None:
                raise IndexError(
                    f"Index {idx} out of range for LMDB dataset of length {self.length}"
                )
            raw = pickle.loads(graph_bytes)
            g = _numpy_dict_to_data(raw)
            # possible_targets may come from an external mmap'd array rather than LMDB
            if "pt" not in raw and self.pt_array is not None:
                g.possible_targets = torch.from_numpy(self.pt_array[idx])

            return g

    def __getstate__(self):
        """
        Remove non-picklable / process-local handles when the dataset is pickled
        (e.g. when DataLoader spawns worker processes). Workers will reopen env.
        """
        state = self.__dict__.copy()
        state["env"] = None
        state["pt_array"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.env = None
        self.pt_array = None
        if self.possible_targets_path is not None:
            import numpy as np

            self.pt_array = np.load(self.possible_targets_path, mmap_mode="r")

    @staticmethod
    def _serialize_numpy_dicts(numpy_dicts: list[dict]) -> list[bytes]:
        """
        Pickle a list of numpy dicts into bytes.

        For batches above ``SERIALIZE_PARALLEL_THRESHOLD`` (500) the work is
        dispatched across a process pool (up to 8 workers) to amortize the
        cost of pickling many large numpy arrays. Smaller batches use the
        cheaper serial path. The LMDB write is not part of this helper.
        """
        SERIALIZE_PARALLEL_THRESHOLD = 500
        if len(numpy_dicts) > SERIALIZE_PARALLEL_THRESHOLD:
            max_workers = min(os.cpu_count() or 4, 8)
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                with log_call(
                    "ProcessPoolExecutor.map(pickle.dumps)",
                    n_graphs=len(numpy_dicts),
                ):
                    return list(executor.map(pickle.dumps, numpy_dicts))
        return [pickle.dumps(d) for d in numpy_dicts]

    @staticmethod
    def from_graphs(graphs, lmdb_path, append=False, write_batch_size: int = 1000):
        """
        Save a list of PyG Data objects to LMDB.
        If append=True, adds to existing DB.

        Graphs are converted to dictionaries of numpy arrays and scalars before
        pickling, which is significantly faster and smaller than pickling Data
        objects directly.

        For batches > 500 graphs, pickle serialization is parallelized across
        multiple processes. The LMDB write itself is performed in chunks of
        ``write_batch_size`` graphs per write transaction. This avoids
        ``mdb_txn_commit: Input/output error`` that occurs when a single
        transaction is asked to commit tens of thousands of large graph
        blobs (the underlying filesystem/IO can refuse the oversized write).

        Args:
            graphs: Iterable of PyG ``Data`` objects or pre-converted numpy
                dicts. ``None`` entries raise ``ValueError`` (they are not
                silently skipped — callers must filter upstream).
            lmdb_path: Target LMDB file path. Created if it does not exist;
                overwritten (per-index) if ``append=False``.
            append: If True, read the current ``__len__`` from LMDB and start
                indexing from there. If False, start at index 0.
            write_batch_size: Number of graphs committed per LMDB write
                transaction. Defaults to 1000.
        """
        num_graphs = len(graphs)

        def _disk_info():
            parent = os.path.dirname(os.path.abspath(lmdb_path)) or "."
            try:
                usage = shutil.disk_usage(parent)
                return (
                    f"total={usage.total} bytes, free={usage.free} bytes, "
                    f"used={usage.used} bytes (at {parent!r})"
                )
            except Exception as disk_err:
                return (
                    f"unavailable ({type(disk_err).__name__}: {disk_err}) "
                    f"at {parent!r}"
                )

        # Open the LMDB env once; each chunk uses its own short-lived write txn.
        try:
            env = lmdb.open(lmdb_path, map_size=2**40, subdir=False, lock=True)
        except lmdb.Error as e:
            raise RuntimeError(
                f"Failed to open LMDB environment for writing. "
                f"Path: {lmdb_path!r}. "
                f"Number of graphs: {num_graphs}. "
                f"Append: {append}. "
                f"Write batch size: {write_batch_size}. "
                f"Disk space: {_disk_info()}. "
                f"Original lmdb.Error: {e!r}"
            ) from e

        try:
            # Determine starting index once, before any write txn updates __len__.
            with env.begin() as txn:
                length_bytes = txn.get(b"__len__")
            start_idx = pickle.loads(length_bytes) if (append and length_bytes) else 0

            for chunk_start in range(0, num_graphs, write_batch_size):
                chunk_end = min(chunk_start + write_batch_size, num_graphs)
                chunk = graphs[chunk_start:chunk_end]

                # Convert to numpy dicts. Raises on None (per existing
                # _graph_to_numpy_dict contract) — do NOT silently skip.
                numpy_dicts = [
                    g if isinstance(g, dict) else _graph_to_numpy_dict(g)
                    for g in chunk
                ]

                serialized = LMDBGraphDataset._serialize_numpy_dicts(numpy_dicts)

                try:
                    with env.begin(write=True) as txn:
                        for i, graph_bytes in enumerate(serialized):
                            txn.put(
                                str(start_idx + chunk_start + i).encode(),
                                graph_bytes,
                            )
                        txn.put(
                            b"__len__",
                            pickle.dumps(start_idx + chunk_end),
                        )
                except lmdb.Error as e:
                    raise RuntimeError(
                        f"LMDB write transaction failed at chunk "
                        f"[{chunk_start}, {chunk_end}) of {num_graphs} graphs. "
                        f"Path: {lmdb_path!r}. "
                        f"Number of graphs: {num_graphs}. "
                        f"Append: {append}. "
                        f"Write batch size: {write_batch_size}. "
                        f"Disk space: {_disk_info()}. "
                        f"Original lmdb.Error: {e!r}"
                    ) from e
        finally:
            env.close()

    @staticmethod
    def from_graph_iterator(graphs, lmdb_path, append=False, write_batch_size=1_000):
        """
        Stream graphs from an iterator/generator into LMDB, writing in batches.

        Graphs are converted to numpy dicts if needed, serialized in batches
        (parallel serialization for batches > 500), and written to LMDB in
        incremental write transactions. This keeps memory bounded: only the
        current batch is held in memory.

        Args:
            graphs: Iterator/generator of graph dicts (or PyG Data objects).
                ``None`` values are skipped silently.
            lmdb_path: Target LMDB file path. Created if it does not exist;
                overwritten if ``append=False``.
            append: If True, read the current ``__len__`` from LMDB and start
                indexing from there. If False, start at index 0 (overwriting
                any pre-existing entries with the new keys, but leaving stale
                entries past the new length in place — callers should remove
                the LMDB first if a clean overwrite is desired).
            write_batch_size: Number of graphs accumulated per LMDB write
                transaction. Defaults to 1_000. Batches larger than the
                serialization parallel threshold (500) are serialized in a
                process pool.

        Returns:
            Total number of graphs written, computed as ``start_idx -
            original_start``.
        """
        env = lmdb.open(lmdb_path, map_size=2**40, subdir=False, lock=True)

        start_idx: int | None = None
        original_start = 0
        batch: list[dict] = []
        total_written = 0

        try:
            for graph in graphs:
                if graph is None:
                    continue
                if not isinstance(graph, dict):
                    graph = _graph_to_numpy_dict(graph)
                batch.append(graph)

                if len(batch) >= write_batch_size:
                    serialized = LMDBGraphDataset._serialize_numpy_dicts(batch)
                    with env.begin(write=True) as txn:
                        if start_idx is None:
                            length_bytes = txn.get(b"__len__")
                            if append and length_bytes:
                                start_idx = pickle.loads(length_bytes)
                            else:
                                start_idx = 0
                            original_start = start_idx
                        for i, graph_bytes in enumerate(serialized):
                            txn.put(
                                str(start_idx + i).encode(),
                                graph_bytes,
                            )
                        txn.put(
                            b"__len__",
                            pickle.dumps(start_idx + len(batch)),
                        )
                    start_idx += len(batch)
                    total_written = start_idx - original_start
                    batch = []

            # Flush any remaining graphs that did not fill a full batch.
            if batch:
                serialized = LMDBGraphDataset._serialize_numpy_dicts(batch)
                with env.begin(write=True) as txn:
                    if start_idx is None:
                        length_bytes = txn.get(b"__len__")
                        if append and length_bytes:
                            start_idx = pickle.loads(length_bytes)
                        else:
                            start_idx = 0
                        original_start = start_idx
                    for i, graph_bytes in enumerate(serialized):
                        txn.put(
                            str(start_idx + i).encode(),
                            graph_bytes,
                        )
                    txn.put(
                        b"__len__",
                        pickle.dumps(start_idx + len(batch)),
                    )
                start_idx += len(batch)
                total_written = start_idx - original_start
        finally:
            env.close()

        return total_written


class AnnotatedLMDBGraphDataset(Dataset):
    """
    Wraps an LMDB graph dataset and injects target annotations at load time.

    This enables decoupling graph structure (stored in LMDB) from target annotations
    (stored in separate parquet files), allowing the same LMDB to be reused for
    different annotation types (fingerprint, all_classes, single class).

    The annotation lookup is O(1) via dictionary mapping spectrum_id -> annotation.
    """

    def __init__(
        self,
        lmdb_dataset: Dataset,
        annotation_df,  # pl.DataFrame with spectrum_id and annotation columns
        annotation_type: str,  # "fingerprint", "all_classes", "class_{name}"
        possible_targets_df=None,  # Optional: pl.DataFrame with possible_targets column
        target_classes=None,  # Optional: subset of classes for multi-label
        flat_classes=None,  # All class names for multi-label
    ):
        super().__init__()
        self.lmdb_dataset = lmdb_dataset
        self.annotation_type = annotation_type
        self.target_classes = target_classes
        self.flat_classes = flat_classes

        # Import here to avoid circular imports
        from .mol_annotation import annotation_column_name

        # Build lookup dict: {int(spectrum_id): np.array}
        ann_col = annotation_column_name(annotation_type)
        if ann_col not in annotation_df.columns:
            raise ValueError(
                f"Annotation column '{ann_col}' not found in annotation_df. "
                f"Available columns: {annotation_df.columns}"
            )

        self._lookup = {}
        for row in annotation_df.iter_rows(named=True):
            sid = int(row["spectrum_id"])
            ann_value = row[ann_col]
            # Handle both array types and scalar values
            if isinstance(ann_value, (list, tuple, np.ndarray)) and not isinstance(
                ann_value, (str, bytes)
            ):
                self._lookup[sid] = np.array(ann_value, dtype=np.float32)
            else:
                # Single value - wrap in array
                self._lookup[sid] = np.array([ann_value], dtype=np.float32)

        # Build possible_targets lookup if provided
        self._possible_targets_lookup = None
        if (
            possible_targets_df is not None
            and "possible_targets" in possible_targets_df.columns
        ):
            self._possible_targets_lookup = {}
            for row in possible_targets_df.iter_rows(named=True):
                sid = int(row["spectrum_id"])
                pt_value = row["possible_targets"]
                if isinstance(pt_value, (list, tuple, np.ndarray)) and not isinstance(
                    pt_value, (str, bytes)
                ):
                    self._possible_targets_lookup[sid] = np.array(
                        pt_value, dtype=np.float32
                    )
                else:
                    self._possible_targets_lookup[sid] = np.array(
                        [pt_value], dtype=np.float32
                    )

    def __len__(self):
        return len(self.lmdb_dataset)

    def __getitem__(self, idx):
        g = self.lmdb_dataset[idx]
        sid = int(g.spectrum_id.item())

        # Inject annotation
        if sid not in self._lookup:
            raise KeyError(
                f"Spectrum ID {sid} (idx={idx}) not found in annotation lookup. "
                f"Annotation type: {self.annotation_type}. "
                f"Available IDs: {list(self._lookup.keys())[:10]}... (showing first 10)"
            )

        annotation = self._lookup[sid]

        # Apply target_classes filtering if specified (for multi-label)
        if self.target_classes is not None and self.flat_classes is not None:
            # Get indices of target classes
            target_indices = [
                self.flat_classes.index(c)
                for c in self.target_classes
                if c in self.flat_classes
            ]
            if target_indices:
                annotation = annotation[target_indices]

        # Set y with shape (1, N) for consistency with batching
        g.y = torch.from_numpy(annotation).float().unsqueeze(0)

        # Inject possible_targets if available
        if self._possible_targets_lookup is not None:
            if sid in self._possible_targets_lookup:
                pt = self._possible_targets_lookup[sid]
                # Apply same filtering as annotation
                if self.target_classes is not None and self.flat_classes is not None:
                    target_indices = [
                        self.flat_classes.index(c)
                        for c in self.target_classes
                        if c in self.flat_classes
                    ]
                    if target_indices:
                        pt = pt[target_indices]
                g.possible_targets = torch.from_numpy(pt).float().unsqueeze(0)

        return g


if __name__ == "__main__":
    # Example usage: build numpy dicts directly (as get_graphs() now does)
    import numpy as np
    import torch
    from torch_geometric.loader import DataLoader

    graphs = []
    for i in range(10):
        graphs.append(
            {
                "x": np.random.randn(5, 3).astype(np.float32),
                "ei": np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64),
                "ea": np.random.randn(4, 2).astype(np.float32),
                "e": 25.0,
                "sid": i,
                "m": 100.0 + i,
            }
        )

    lmdb_path = "example_graphs.lmdb"

    # Save graphs to LMDB
    LMDBGraphDataset.from_graphs(graphs, lmdb_path, append=False)

    # Load dataset from LMDB
    dataset = LMDBGraphDataset(lmdb_path, readonly=True)

    # Create PyG DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)

    # Iterate over batches
    for batch in loader:
        print(batch)
        print("Batch node feature shape:", batch.x.shape)
        print("Batch edge index shape:", batch.edge_index.shape)
