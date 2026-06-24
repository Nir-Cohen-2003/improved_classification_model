import gc
import json
import logging
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from .graph_building.graph_builder import iter_graphs
from .graph_dataloader import LMDBGraphDataset
from .logging_utils import log_call, log_function
from .mol_annotation import annotation_column_name

logger = logging.getLogger(__name__)


@log_function
def build_full_graphs(df: pl.DataFrame, data_config, full_graphs_path: Path):
    """Build all graphs from full_dataset and save to full_graphs.lmdb.

    Graphs are streamed: each batch is yielded by ``iter_graphs`` and written
    to LMDB incrementally, so peak memory is bounded by a single batch
    (default 20 000 spectra — aligned with the vectorized chunk size used
    inside ``iter_graphs``). Each batch also triggers an internal
    ``gc.collect()`` after the LMDB write completes to release any residual
    numpy buffers from the generator before moving on.
    """
    num_rows = len(df)
    if num_rows == 0:
        print(
            "[lmdb_graph_ops] build_full_graphs: DataFrame is empty, skipping."
        )
        return

    # 20k aligns with the vectorized chunk size in iter_graphs and bounds
    # peak memory to roughly one chunk worth of node + edge arrays.
    batch_size = min(20_000, num_rows)
    print(
        f"[lmdb_graph_ops] build_full_graphs: Building {num_rows} graphs "
        f"seq_batch_size={batch_size}"
    )

    path_str = str(full_graphs_path)
    first_write = True
    total = 0

    for start_idx in range(0, num_rows, batch_size):
        end = min(start_idx + batch_size, num_rows)
        batch = df[start_idx:end]

        # Stream graphs: iter_graphs yields dicts as soon as each chunk
        # finishes building. from_graph_iterator batches the dicts, pickles
        # them, and commits to LMDB in incremental write transactions.
        graph_iter = iter_graphs(batch, data_config, inference=False)

        with log_call(
            "LMDBGraphDataset.from_graph_iterator",
            batch_start=start_idx,
            batch_end=end,
        ):
            written =             LMDBGraphDataset.from_graph_iterator(
                graph_iter,
                path_str,
                append=not first_write,
                write_batch_size=1_000,
            )
        total += written
        if written > 0:
            first_write = False
            print(
                f"[lmdb_graph_ops] build_full_graphs: "
                f"wrote {written} graphs (batch_start={start_idx})"
            )

        # Release generator state and any residual numpy buffers before
        # the next batch.
        del graph_iter
        del batch
        gc.collect()

    print(
        f"[lmdb_graph_ops] build_full_graphs: Finished building {total} graphs "
        f"to {path_str}"
    )

    # Validate the LMDB was written correctly
    try:
        with log_call("LMDBGraphDataset.open(full_graphs)", path=path_str):
            temp_dataset = LMDBGraphDataset(path_str, readonly=True)
        lmdb_count = len(temp_dataset)
        if lmdb_count != total:
            raise ValueError(
                f"full_graphs.lmdb validation failed: expected {total} entries, "
                f"but LMDB has {lmdb_count}"
            )
        print(
            f"[lmdb_graph_ops] build_full_graphs: Validated {lmdb_count} entries in LMDB"
        )
    except Exception as e:
        raise ValueError(f"full_graphs.lmdb validation failed: {e}")


@log_function
def compute_split_metadata(
    split_df: pl.DataFrame, train_annotation: str, total: int
) -> dict:
    """
    Compute metadata dict for a split based on its annotation column.

    Args:
        split_df: DataFrame containing the annotation column.
        train_annotation: The annotation type (e.g. "all_classes", "class", "fingerprint").
        total: The total number of samples. May differ from len(split_df) when
            graphs have been filtered (e.g. invalid/None graphs dropped).

    Returns:
        Metadata dict with counts, total, is_multilabel, and pos/neg info.
    """
    is_multilabel = train_annotation == "all_classes"
    ann_col = annotation_column_name(train_annotation)

    if total > 0 and ann_col in split_df.columns:
        if is_multilabel:
            ann_list = split_df[ann_col].to_list()
            counts = np.sum([np.array(a) for a in ann_list], axis=0).astype(
                np.int64
            )
            meta = {
                "counts": counts.tolist(),
                "total": total,
                "is_multilabel": True,
                "num_classes": len(counts),
            }
        else:
            ann_list = split_df[ann_col].to_list()
            counts = {}
            for ann in ann_list:
                ann_arr = np.array(ann)
                if ann_arr.ndim == 1 and len(ann_arr) == 2:
                    class_idx = 0 if ann_arr[0] == 1.0 else 1
                else:
                    class_idx = (
                        int(ann_arr.item())
                        if ann_arr.ndim == 0
                        else int(np.argmax(ann_arr))
                    )
                counts[class_idx] = counts.get(class_idx, 0) + 1

            max_idx = max(counts.keys()) if counts else 0
            num_classes = max_idx + 1
            neg_idx = num_classes - 1
            neg_count = counts.get(neg_idx, 0)
            pos_count = total - neg_count
            meta = {
                "counts": counts,
                "total": total,
                "is_multilabel": False,
                "num_classes": num_classes,
                "neg_idx": neg_idx,
                "neg_count": neg_count,
                "pos_count": pos_count,
            }
    else:
        meta = {
            "counts": {},
            "total": total,
            "is_multilabel": is_multilabel,
        }

    return meta


@log_function
def split_graphs_to_lmdb(
    split_name: str,
    split_df: pl.DataFrame,
    full_graphs_path: Path,
    lmdb_path: Path,
    train_annotation: str,
    lmdb_dir: Path,
    save_meta: bool = True,
    sid_to_idx: dict | None = None,
):
    """
    Split graphs from full_graphs.lmdb to a split-specific LMDB in the exact order of split_df.

    Returns the updated sid_to_idx mapping.
    """
    num_rows = len(split_df)
    if num_rows == 0:
        print(
            f"[lmdb_graph_ops] split_graphs_to_lmdb: split='{split_name}' is empty, skipping."
        )
        return sid_to_idx

    print(
        f"[lmdb_graph_ops] split_graphs_to_lmdb: Splitting {num_rows} graphs "
        f"for split='{split_name}'"
    )

    # Open full_graphs.lmdb
    with log_call("LMDBGraphDataset.open(full_graphs)", path=str(full_graphs_path)):
        full_graphs_dataset = LMDBGraphDataset(
            str(full_graphs_path), readonly=True
        )

    if sid_to_idx is None:
        print(
            f"[lmdb_graph_ops] split_graphs_to_lmdb: Building spectrum_id mapping from full_graphs.lmdb..."
        )
        sid_to_idx = {}
        for i in range(len(full_graphs_dataset)):
            graph = full_graphs_dataset[i]
            sid_to_idx[int(graph.spectrum_id.item())] = i

    # Filter graphs by spectrum_id and write to split LMDB in split_df order
    path_str = str(lmdb_path)

    # Check if we can skip LMDB writing
    lmdb_exists = lmdb_path.exists()
    total = 0
    valid_sids = []
    if lmdb_exists:
        # Verify the existing LMDB has the expected number of entries.
        # It may have been built from a different split_df (e.g. base split
        # before annotation dropping, or a different target annotation).
        with log_call("LMDBGraphDataset.open(existing_split)", path=path_str):
            existing_dataset = LMDBGraphDataset(path_str, readonly=True)
        existing_count = len(existing_dataset)
        if existing_count == num_rows:
            print(
                f"[lmdb_graph_ops] split_graphs_to_lmdb: LMDB {path_str} already exists "
                f"with {existing_count} entries (matches expected {num_rows}). Skipping rebuild."
            )
            total = num_rows
            valid_sids = split_df["spectrum_id"].to_list()
        else:
            print(
                f"[lmdb_graph_ops] split_graphs_to_lmdb: LMDB {path_str} exists but has "
                f"{existing_count} entries, expected {num_rows}. Rebuilding."
            )
            lmdb_exists = False  # force rebuild path below

    if not lmdb_exists:
        if lmdb_path.exists():
            # LMDB is opened with subdir=False, so lmdb_path is a single file,
            # not a directory. shutil.rmtree only works on directories.
            with log_call("remove_existing_lmdb", path=path_str):
                if lmdb_path.is_dir():
                    shutil.rmtree(path_str)
                else:
                    lmdb_path.unlink()
        split_graphs = []
        total = 0

        valid_sids = []

        for sid in split_df["spectrum_id"].to_list():
            if sid in sid_to_idx:
                graph = full_graphs_dataset[sid_to_idx[sid]]
                split_graphs.append(graph)
                valid_sids.append(sid)

                # Write in batches to avoid memory issues
                if len(split_graphs) >= 10000:
                    with log_call(
                        "LMDBGraphDataset.from_graphs", n_graphs=len(split_graphs)
                    ):
                        LMDBGraphDataset.from_graphs(
                            split_graphs, path_str, append=total > 0
                        )
                    total += len(split_graphs)
                    print(
                        f"[lmdb_graph_ops] split_graphs_to_lmdb: split='{split_name}' "
                        f"wrote {len(split_graphs)} graphs (total={total})"
                    )
                    split_graphs = []

        # Write remaining graphs
        if split_graphs:
            with log_call(
                "LMDBGraphDataset.from_graphs", n_graphs=len(split_graphs)
            ):
                LMDBGraphDataset.from_graphs(
                    split_graphs, path_str, append=total > 0
                )
            total += len(split_graphs)

        print(
            f"[lmdb_graph_ops] split_graphs_to_lmdb: Finished split='{split_name}' "
            f"with {total} graphs written to {path_str}"
        )

    # If any graphs were dropped (because they were None in build_full_graphs),
    # rewrite the parquet file to exactly match the valid graphs
    if total < num_rows:
        print(
            f"[lmdb_graph_ops] split_graphs_to_lmdb: split='{split_name}' dropped "
            f"{num_rows - total} graphs (likely invalid/None). Rewriting {split_name}.parquet to match."
        )
        split_df = split_df.filter(pl.col("spectrum_id").is_in(valid_sids))
        if save_meta:
            split_path = lmdb_dir / f"{split_name}.parquet"
            with log_call(
                "df.write_parquet",
                path=str(split_path),
                shape=(split_df.height, split_df.width),
            ):
                split_df.write_parquet(split_path)

    # Compute and save metadata whenever the caller requested it. Even if the
    # LMDB itself was reused (it already existed with the right number of
    # entries), the target-specific metadata file must still be written so that
    # future prepare_data calls can validate and skip regeneration.
    if save_meta:
        meta = compute_split_metadata(split_df, train_annotation, total)

        meta_path = lmdb_dir / f"{split_name}_meta.json"
        with open(meta_path, "w") as fh:
            json.dump(meta, fh)
        print(
            f"[lmdb_graph_ops] split_graphs_to_lmdb: Wrote metadata for split='{split_name}' to {meta_path}"
        )
    return sid_to_idx
