# Graph Generation Performance Fixes — Implementation Plan

## Current State

- `graph_builder.py` iterates **row-by-row** via `data.iter_rows(named=True)` (line 102), performing per-row numpy construction, concatenation, and tensor creation for each of the ~100k spectra per batch.
- Edge generation functions in `edge_generation.py` are Numba-JIT'd but called **one spectrum at a time** inside a Python `for` loop (lines 42-46, 109-113).
- Unnecessary memory copies everywhere: `torch.tensor()` instead of `torch.from_numpy()`, `np.tile` instead of `np.broadcast_to`, 5-way `np.concatenate` per row.
- No parallelism at any level.

## Column dtype reference (important for implementation)

| Column | Polars dtype | Per-row shape |
|--------|-------------|---------------|
| `clean_spectrum_formula_array` | `pl.List(pl.Array(pl.Int64, width=7))` | list of `num_peaks` 7-element arrays |
| `clean_spectrum_intensity` | `pl.List(pl.Float64)` | flat list of `num_peaks` floats |
| `spectrum_DBE` | `pl.List(pl.Float64)` | flat list of `num_peaks` floats |
| `num_clean_peaks` | `pl.Int64` (scalar) | single int |
| `edges` | `pl.List(pl.Int64)` | flat list (from edge_generation) |

---

## Fix 1: Decouple edge generation from Polars `map_batches`

### Problem
The edge generation is invoked through `map_batches(lambda spec: get_edges_...(spec, ...), is_elementwise=True)`. Inside `get_edges_undirected_tree` (and antidirected), there's a Python loop converting each Polars list element to `np.array()` one at a time. Polars `map_batches` with `is_elementwise=True` on list columns is just sugar for a Python loop anyway — there's no vectorization benefit.

### Plan

1. **Extract the formula column before edge generation, outside Polars.**

   ```python
   # Extract once as a Python list of numpy arrays
   # .to_list() on a List(Array(Int64, 7)) column returns a list of lists-of-lists
   # Each element is a list of 7-element lists.
   formula_lists = data['clean_spectrum_formula_array'].to_list()
   # Convert each to a contiguous 2D numpy array
   formula_arrays = [np.array(f, dtype=np.int64) for f in formula_lists]
   ```

   **Polars gotcha:** `.to_list()` on `pl.List(pl.Array(pl.Int64, width=7))` returns nested Python lists, not numpy arrays. The `np.array()` call per spectrum is still needed, but we do it in a tight list comprehension instead of going through Polars' `map_batches` machinery.

2. **Call the Numba functions directly in a loop (or parallel, see Fix 3), without going through Polars `map_batches`.**

   ```python
   edges_list = []
   for arr in formula_arrays:
       edges_list.append(_get_edges_undirected_tree_numba(arr, formula_length=formula_length))
   ```

3. **Attach the results back as a column only if needed, or just keep as a Python list** and index into it during graph construction. Since we're also removing the row-by-row loop (Fix 2), we can just keep `edges_list` as a parallel Python list — no need to round-trip through Polars.

### Hard parts

- **Polars `List(Array(...))` to numpy conversion:** Calling `.to_list()` on a `pl.List(pl.Array(pl.Int64, width=7))` column gives back `list[list[list[int]]]` (outer list = rows, middle list = fragments per row, inner list = 7 element counts). The `np.array()` call on each middle list produces a `(num_frag, 7)` int64 array. This is the same conversion the current code does inside `map_batches`, just pulled out. We cannot call `.to_numpy()` on a list column — Polars does not support that.
- **For `all_to_all` edges:** The input is `num_clean_peaks` (a scalar column), not formulas. Extract with `data['num_clean_peaks'].to_list()` (returns `list[int]`) and call `_get_edges_all_to_all_numba(n)` directly.

### What NOT to do

- Do not try `.explode()` + vectorized ops + `.group_by().agg()` for edge generation. The edge-existence test (element-wise >= comparison on formula pairs) is inherently per-spectrum and the Numba kernel handles it well. The overhead is in the Python dispatch, not the kernel.

---

## Fix 2: Vectorize the row-by-row graph construction loop

### Problem
`graph_builder.py:102-201` iterates row-by-row, doing per-row:
- `np.array(row[col])` for 3 columns (formula, intensity, DBE)
- `np.full`, `np.tile`, `np.concatenate` for node features
- `np.array` + `torch.tensor` for edge conversion
- `Data(...)` object construction

### Plan

**Phase A: Bulk extraction from Polars**

Extract all variable-length list columns into Python lists of numpy arrays in one pass:

```python
# Already done in Fix 1 for formulas
formula_arrays: list[np.ndarray]  # each (num_frag_i, 7), int64

# Intensity and DBE are pl.List(pl.Float64) — simpler
intensity_lists = data['clean_spectrum_intensity'].to_list()  # list[list[float]]
dbe_lists = data['spectrum_DBE'].to_list()                    # list[list[float]]

# Scalar columns — extract as numpy arrays directly
num_peaks = data['num_clean_peaks'].to_numpy()          # (N,) int64
energies = data['Collision_energy_NCE'].to_numpy()      # (N,) float64
masses = data['precursor_mass'].to_numpy()               # (N,) float64
spectrum_ids = data['spectrum_id'].to_numpy()             # (N,) int64
ion_modes = data['Ion_mode'].to_list()                    # list[str]
```

**Polars gotcha:** `.to_numpy()` works on scalar columns but **not** on list columns. For list columns, `.to_list()` is the only option. For `Ion_mode` (string column), use `.to_list()` since `.to_numpy()` on string columns returns object arrays which is fine too but `.to_list()` is cleaner.

**Phase B: Build graphs in a tight loop using pre-extracted data**

```python
# Pre-compute ion mode arrays (only 2 possible values)
ion_mode_positive = np.array([1.0, 0.0], dtype=np.float32)
ion_mode_negative = np.array([0.0, 1.0], dtype=np.float32)

graphs: List[Data] = []
for i in range(num_spectra):
    nf = num_peaks[i]

    # Node features: pre-allocate single buffer
    # Columns: formula(7) + dbe(1) + intensity(1) + energy(1) + ion_mode(2) = 12
    node_dim = formula_length + 4  # 4 = dbe + intensity + energy + ion_mode(2)
    nodes = np.empty((nf, node_dim), dtype=np.float32)

    # Fill formula (cast int64 -> float32)
    nodes[:, :formula_length] = formula_arrays[i]  # implicit cast

    # Fill DBE and intensity from pre-extracted lists
    nodes[:, formula_length] = dbe_lists[i]        # broadcasts list -> column
    nodes[:, formula_length + 1] = intensity_lists[i]

    # Fill energy (scalar broadcast)
    nodes[:, formula_length + 2] = energies[i] / 100.0

    # Fill ion mode (2 columns, broadcast from pre-computed array)
    if ion_modes[i] == 'P':
        nodes[:, formula_length + 3:] = ion_mode_positive
    elif ion_modes[i] == 'N':
        nodes[:, formula_length + 3:] = ion_mode_negative
    else:
        raise ValueError(f"Invalid ion mode: {ion_modes[i]}")

    # Edges: use pre-computed from Fix 1
    edges_flat = edges_list[i]  # already np.ndarray from Numba
    # ... reshape and split into edge_index + edge_attr as before ...

    x = torch.from_numpy(nodes)  # zero-copy!
    edge_index = torch.from_numpy(edges_flat[:, :2].T.copy()).to(torch.long)
    # .copy() needed because slicing + .T gives non-contiguous array,
    # and torch.from_numpy requires contiguous memory OR we get a view
    # that breaks when the source is freed. .ascontiguousarray() also works.
    edge_attr = torch.from_numpy(edges_flat[:, 2:].astype(np.float32))

    g = Data(x=x, edge_index=EdgeIndex(edge_index), edge_attr=edge_attr, ...)
    graphs.append(g)
```

### Hard parts

1. **`torch.from_numpy` requires contiguous, non-negatively-strided arrays.** After `.T` (transpose), the array is non-contiguous. Must call `.copy()` or `np.ascontiguousarray()` on `edge_index` before `torch.from_numpy`. This is still faster than `torch.tensor()` because we do one targeted copy instead of a full copy of a Python-converted array.

2. **`torch.from_numpy` shares memory with the numpy source.** This is fine as long as the numpy array is not modified or freed while the tensor is alive. Since each `nodes` array is created fresh per iteration and immediately wrapped in a tensor stored in the `Data` object, this is safe. The `Data` object holds a reference to the tensor, which holds a reference to the numpy array's memory.

3. **Edge array reshaping depends on graph type.** The `per_edge_len` logic (lines 139-146 in current code) must be preserved. The reshape from flat `edges_flat` to `(-1, per_edge_len)` and then splitting `[:, :2]` for index and `[:, 2:]` for attrs remains the same.

4. **Formula arrays assignment `nodes[:, :formula_length] = formula_arrays[i]`:** This works because numpy broadcasts `(nf, 7)` int64 into `(nf, 7)` float32 slice — implicit cast. But if `formula_arrays[i]` has a different number of rows than `nf` (data corruption), this will raise a shape mismatch. Keep the existing error message but update it:
   ```python
   if formula_arrays[i].shape[0] != nf:
       raise ValueError(
           f"Formula array has {formula_arrays[i].shape[0]} rows but "
           f"num_clean_peaks={nf} for spectrum_id={spectrum_ids[i]}"
       )
   ```

5. **Intensity/DBE lists assigned directly:** `nodes[:, col] = dbe_lists[i]` works because numpy can assign a Python list to an array slice, casting to float32. This avoids creating an intermediate `np.array(...).reshape(n, 1)`.

### What NOT to do

- Do not try to build one giant concatenated node matrix for all spectra and then split. The variable number of fragments per spectrum makes this awkward and you'd still need to track offsets. The per-spectrum loop is fine as long as the inner operations are cheap (numpy slice assignments, no allocations beyond the pre-allocated buffer).
- Do not try to use `torch.from_numpy` on the formula arrays directly (they're int64, but `x` needs to be float32). The implicit cast during `nodes[:, :formula_length] = formula_arrays[i]` handles this in the pre-allocated buffer.

---

## Fix 3: Parallelize edge generation with `concurrent.futures`

### Problem
Edge generation is embarrassingly parallel (each spectrum is independent), but currently runs single-threaded in a Python `for` loop.

### Plan

Use `concurrent.futures.ProcessPoolExecutor` to compute edges for multiple spectra in parallel. Numba releases the GIL during JIT'd code, so `ThreadPoolExecutor` would also work and avoids pickle/IPC overhead.

```python
from concurrent.futures import ThreadPoolExecutor

def compute_edges_parallel(formula_arrays: list[np.ndarray], formula_length: int,
                           graph_type: str, num_peaks: np.ndarray) -> list[np.ndarray]:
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

    # ThreadPoolExecutor works because Numba releases the GIL in nopython mode
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        results = list(executor.map(lambda a: fn(*a), args_list))
    return results
```

### Hard parts

1. **Numba GIL release:** `@jit(nopython=True)` does release the GIL, so `ThreadPoolExecutor` is correct here. If `nogil=True` were needed explicitly, we'd add it, but `nopython=True` implies it. **Verify** this by checking Numba docs or testing — if threads don't actually parallelize, fall back to `ProcessPoolExecutor`.

2. **`ProcessPoolExecutor` and Numba:** If we need `ProcessPoolExecutor`, the Numba-JIT'd functions and numpy arrays must be picklable. Numba JIT functions are picklable by name (they're module-level). Numpy arrays are picklable. So this works, but the IPC overhead of serializing numpy arrays between processes may eat into gains for small spectra. **Threshold:** Only use multiprocessing for batches > 1000 spectra; for smaller batches, stay single-threaded.

3. **`ThreadPoolExecutor` with `lambda`:** The `lambda a: fn(*a)` pattern is fine for threads but would fail for `ProcessPoolExecutor` (lambdas aren't picklable). For process-based parallelism, define a top-level wrapper function:
   ```python
   def _edge_worker(args):
       fn, fn_args = args
       return fn(*fn_args)
   ```

4. **First-call JIT compilation:** The first call to a Numba function triggers compilation (~1-3s). In the parallel case, if many workers all trigger compilation simultaneously, this could cause issues. **Solution:** Call each Numba function once with a tiny dummy input before entering the parallel section to warm up the JIT cache:
   ```python
   # Warm up Numba JIT (only compiles on first call ever, cached after)
   _dummy = np.zeros((2, formula_length), dtype=np.int64)
   _get_edges_undirected_tree_numba(_dummy, formula_length)
   ```

5. **Memory pressure:** With `ThreadPoolExecutor`, all threads share the same process memory. Each edge computation allocates a result array that can be up to `(2+formula_length) * n * (n-1)` int64 elements. For spectra with many fragments (e.g., 100 peaks → ~60k elements → ~480KB), running many in parallel could spike memory. **Cap `max_workers`** at something reasonable like `min(os.cpu_count(), 8)`.

---

## Fix 4: Eliminate redundant memory copies

### Problem
Multiple unnecessary allocations in the inner loop:
- `torch.tensor(arr)` copies data; `torch.from_numpy(arr)` shares memory.
- `np.tile(one_hot, (n, 1))` allocates a full `(n, 2)` array for a constant.
- `np.full((n, 1), val)` allocates for a scalar broadcast.
- `np.concatenate([...], axis=1)` allocates a new combined array.

### Plan (mostly covered in Fix 2, but here are the remaining details)

1. **Replace `torch.tensor()` with `torch.from_numpy()`** for `nodes_arr` → `x`, and for `edge_attr`. For `edge_index`, we need `torch.long` (int64) and contiguity, so:
   ```python
   edge_index_np = edges_reshaped[:, :2].T
   # Must be contiguous for from_numpy, and T makes it non-contiguous
   edge_index = torch.from_numpy(np.ascontiguousarray(edge_index_np))
   ```

2. **Pre-allocate the node feature matrix** per spectrum (done in Fix 2). This replaces 5 allocations (`formulas_np_arr`, `dbe_arr`, `intensity_arr`, `energy_node_arr`, `ion_mode_node_arr`) + 1 concatenation with 1 allocation + slice assignments.

3. **Scalar tensors:** For `energy`, `mass`, `spectrum_id`, `mol_label` — these are single-element tensors. `torch.tensor(val)` is fine here (no meaningful savings from `from_numpy` on a scalar). Keep as-is.

4. **Training-mode `mol_annotation`:** Currently:
   ```python
   molecular_annotation = np.array(row['mol_annotation'], dtype=target_dtype).reshape(1, -1)
   mol_annotation = torch.from_numpy(molecular_annotation)
   ```
   This is already using `from_numpy`. The `np.array(row['mol_annotation'])` is needed because the row value is a Python list. Pre-extract with:
   ```python
   mol_annotations = data['mol_annotation'].to_list()  # list[list[int|float]]
   ```
   Then in the loop: `np.array(mol_annotations[i], dtype=target_dtype).reshape(1, -1)`. Same cost, but avoids Polars row-dict overhead.

### Hard parts

- **`torch.from_numpy` and array lifetime:** The numpy array must outlive the tensor. Since we create the array inside the loop body and immediately store it in a `Data` object (which keeps a reference chain: `Data.x` → `Tensor` → numpy array's memory), this is safe. But if we ever modified the numpy array after creating the tensor, we'd corrupt the tensor data. The current flow is create → wrap → append → never touch again, so this is fine.
- **`edge_index` must be `torch.long` (int64):** The Numba functions already return `int64` arrays, so `torch.from_numpy` produces a `torch.int64` tensor directly. No cast needed.

---

## Implementation order

1. **Fix 1 + Fix 2 together** — they are tightly coupled (decoupling from Polars + vectorized loop). This is the biggest win.
2. **Fix 4** — zero-copy tensors. Most of this falls out of Fix 2 naturally.
3. **Fix 3** — parallel edge generation. Independent of the others, can be done before or after.

## Files modified

- `src/data/graph_building/graph_builder.py` — Fixes 1, 2, 4 (major rewrite of `get_graphs`)
- `src/data/graph_building/edge_generation.py` — Fix 3 (add parallel dispatch, keep Numba kernels unchanged)

## Files NOT modified

- `src/data/graph_dataloader.py` (LMDB storage — explicitly out of scope)
- `src/data/lightning_spectral_datamodule.py` (caller — interface unchanged)
- `src/inference/main.py` (caller — interface unchanged)

## Testing strategy

- The function signature and return type of `get_graphs()` remain identical: `(pl.DataFrame, DataConfig, bool) -> List[Data]`.
- Each returned `Data` object must have the same attributes (`x`, `edge_index`, `edge_attr`, `energy`, `mass`, `spectrum_id`, and optionally `y`, `mol_label`) with the same shapes and dtypes as before.
- Validate by running `get_graphs` on a small DataFrame with the old and new code, comparing every field of every output graph with `torch.allclose` / `torch.equal`.
- Run the existing training pipeline end-to-end to verify no regressions.
