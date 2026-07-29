import polars as pl
import numpy as np
import random
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Optional, Iterable, Set, Literal, List, Dict

from .logging_utils import log_call, log_function

from rdkit import Chem
import bblean

from .mol_annotation import FLAT_CLASSES
from .split_manifest import SCHEMA as BITBIRCH_SPLIT_SCHEMA, assignment_digest, class_order_digest, publish as publish_split_manifest


def split_by_given_column(
    frame: pl.DataFrame, 
    column: str='base_inchikey', 
    test_fraction: float=0.1, 
    validate_fraction: float=0.1,
    sort_by_column: bool = False,
    smallest_groups_in_test: bool = False) -> tuple[pl.DataFrame, Optional[pl.DataFrame], pl.DataFrame]:

    """
    Splits a DataFrame or LazyFrame into training, validation, and test sets based on a given column. random splitting. random seed is always 42
    
    Parameters:
        frame: The input DataFrame or LazyFrame to be split.
        column: The column name based on which the split will be performed.
        test_fraction: The fraction of the data to be used for the test set.
        validate_fraction: The fraction of the data to be used for the validation set.
        sorted: If True, the data will be sorted by the specified column before splitting.
        smallest_groups_in_test (optional): Does it put the biggest groups in training, then in validation, and the smallest groups in test, or not.
                           Note that this tends to result in a larger bias between the training set and test set, compared to random splitting based on the given property.
    
    Returns:
        tuple: A tuple containing three DataFrames or LazyFrames: (train_data, validate_data, test_data).
    """
    pl.set_random_seed(42)
    if sort_by_column:
        frame = frame.sort(column,descending=True)
    groups = list(frame.group_by(column).__iter__())
    test_data = []
    validate_data = []
    validation_spectra_count = 0
    train_data = []
    train_spectra_count = 0
    if smallest_groups_in_test:
        sorted_groups = sorted(groups, key=lambda x: x[1].height, reverse=True)
        groups = sorted_groups
        
    for key, group in groups:

        if train_spectra_count < frame.height*(1-test_fraction-validate_fraction):
            train_data.append(group)
            train_spectra_count += group.height
        else:
            if validation_spectra_count < frame.height*validate_fraction:
                validate_data.append(group)
                validation_spectra_count += group.height
            else:
                test_data.append(group)

    
    test_data = pl.concat(test_data)
    if validate_data == []:
        validate_data = None
    else:
        validate_data = pl.concat(validate_data)
    train_data = pl.concat(train_data)


    return train_data, validate_data, test_data


@log_function
def split_by_mces(
    frame: pl.DataFrame,
    column: str = "base_inchikey",
    test_fraction: float = 0.1,
    validate_fraction: float = 0.1,
    initial_distinction_threshold: int = 10,
    min_distinction_threshold: int = 2,
    min_ratio: float = 0.7,
) -> tuple[pl.DataFrame, Optional[pl.DataFrame], pl.DataFrame]:
    """
    Split a dataframe using MCES (Maximum Common Edge Subgraph) lower-bound
    distance-based structural distinctness.

    Each unique value in *column* is treated as a molecule.  A representative
    SMILES per molecule is passed to ``mces_splitting``, which clusters
    structurally similar molecules and distributes clusters across train/val/test.

    Parameters
    ----------
    frame :
        Input DataFrame.  Must contain both *column* and a ``smiles`` column.
    test_fraction, validate_fraction :
        Target fractions for test and validation.
    initial_distinction_threshold :
        Starting MCES threshold for distinctness.
    min_distinction_threshold :
        Lowest threshold to try.
    min_ratio :
        Minimum required size ratio for validation/test vs target.

    Returns
    -------
    (train_df, val_df, test_df)
    """
    try:
        from mces_splitting import split_dataset_lower_bound_only
    except ImportError as exc:
        raise ImportError(
            "mces_splitting is required for MCES splitting but is not installed. "
            "Add it to your pixi environment: pixi add mces_splitting"
        ) from exc

    if "smiles" not in frame.columns:
        raise ValueError(
            f"MCES splitting requires a 'smiles' column in the dataframe, "
            f"but found columns: {frame.columns}"
        )

    # SMILES are already MS-Ready standardized, validated, and filtered
    # (no null, "", or "<INORGANIC>") by filter_spectral_data() step 8.
    # The MCES algorithm only needs the standardized SMILES strings.
    n_before = frame.height

    if frame.height == 0:
        raise ValueError(
            f"MCES splitting: dataframe is empty before splitting. "
            f"Original height was {n_before}. Check that filter_spectral_data() "
            f"retained enough rows."
        )

    # One representative SMILES per group key
    unique_df = frame.group_by(column).agg(pl.col("smiles").first())
    smiles_list = unique_df["smiles"].to_list()
    key_list = unique_df[column].to_list()

    with log_call(
        "mces_splitting.split_dataset_lower_bound_only",
        n_molecules=len(smiles_list),
    ):
        train_smiles, val_smiles, test_smiles, threshold = (
            split_dataset_lower_bound_only(
                smiles_list,
                validation_fraction=validate_fraction,
                test_fraction=test_fraction,
                initial_distinction_threshold=initial_distinction_threshold,
                min_distinction_threshold=min_distinction_threshold,
                threshold_step=-1,
                min_ratio=min_ratio,
            )
        )

    # Map SMILES back to group keys (handles the unlikely case where two keys
    # share an identical SMILES).
    smiles_to_keys: dict[str, list] = {}
    for key, smiles in zip(key_list, smiles_list):
        smiles_to_keys.setdefault(smiles, []).append(key)

    train_keys = [k for sm in train_smiles for k in smiles_to_keys[sm]]
    val_keys = [k for sm in val_smiles for k in smiles_to_keys[sm]] if val_smiles else []
    test_keys = [k for sm in test_smiles for k in smiles_to_keys[sm]]

    train_df = frame.filter(pl.col(column).is_in(train_keys))
    val_df = (
        frame.filter(pl.col(column).is_in(val_keys))
        if validate_fraction > 0
        else None
    )
    test_df = frame.filter(pl.col(column).is_in(test_keys))

    print(
        f"[split_by_mces] MCES split complete: threshold={threshold}, "
        f"train_groups={len(train_smiles)}, "
        f"val_groups={len(val_smiles) if val_smiles else 0}, "
        f"test_groups={len(test_smiles)}"
    )

    return train_df, val_df, test_df


@log_function
def split_by_given_column_balanced_positives(
    frame: pl.DataFrame,
    column: str = 'base_inchikey',
    test_fraction: float = 0.1,
    validate_fraction: float = 0.1,
    positive_column: str = 'mol_annotation',
    positive_index: int = 0,
    random_seed: int = 42,
) -> tuple[pl.DataFrame, Optional[pl.DataFrame], pl.DataFrame]:
    """
    Split by `column` (property-disjoint groups) while ensuring the positive class (from `positive_column` at `positive_index`)
    is more evenly distributed among splits.

    Strategy:
    - Identify groups that contain any positive samples and groups with no positives.
    - Shuffle deterministically.
    - Assign positive-containing groups first to test until desired positive count for test is reached,
      then to validation, remaining to train.
    - Then assign negative-only groups to fill approximate overall sample counts.

    Returns (train, validate_or_None, test).
    """
    pl.set_random_seed(random_seed)
    rnd = random.Random(random_seed)

    groups = list(frame.group_by(column).__iter__())
    # Sort for determinism across identical datasets
    groups.sort(key=lambda x: str(x[0]))

    # helpers
    def group_positive_count(group: pl.DataFrame) -> int:
        cnt = 0
        for val in group[positive_column]:
            try:
                v = val[positive_index]
            except Exception:
                # fallback if value is scalar or malformed
                try:
                    v = float(val)
                except Exception:
                    v = 0.0
            if v > 0.5:
                cnt += 1
        return cnt

    # split groups into positive-containing and negative-only
    pos_groups = []
    neg_groups = []
    total_positives = 0
    for key, grp in groups:
        pc = group_positive_count(grp)
        total_positives += pc
        if pc > 0:
            pos_groups.append((key, grp, pc))
        else:
            neg_groups.append((key, grp, pc))

    # desired positive counts per split
    desired_pos_test = total_positives * test_fraction
    desired_pos_val = total_positives * validate_fraction

    # shuffle groups
    rnd.shuffle(pos_groups)
    rnd.shuffle(neg_groups)

    train_groups = []
    val_groups = []
    test_groups = []

    pos_test_acc = 0
    pos_val_acc = 0

    # assign positive-containing groups to reach positive quotas
    for key, grp, pc in pos_groups:
        if pos_test_acc < desired_pos_test:
            test_groups.append((key, grp))
            pos_test_acc += pc
        elif pos_val_acc < desired_pos_val:
            val_groups.append((key, grp))
            pos_val_acc += pc
        else:
            train_groups.append((key, grp))

    # Now distribute negative groups to meet overall sample size ratios
    total_rows = frame.height
    desired_test_rows = total_rows * test_fraction
    desired_val_rows = total_rows * validate_fraction
    desired_train_rows = total_rows * (1 - test_fraction - validate_fraction)

    def current_rows(groups_list: Iterable[tuple]) -> int:
        return sum(g.height for _, g in groups_list)

    # fill test, then val, then train with neg_groups
    for key, grp, _ in neg_groups:
        if current_rows(test_groups) < desired_test_rows:
            test_groups.append((key, grp))
        elif current_rows(val_groups) < desired_val_rows:
            val_groups.append((key, grp))
        else:
            train_groups.append((key, grp))

    # concat
    def concat_group_list(glist: Iterable[tuple]) -> pl.DataFrame:
        if not glist:
            return pl.DataFrame()
        return pl.concat([g for _, g in glist])

    train_df = concat_group_list(train_groups)
    val_df = concat_group_list(val_groups) if validate_fraction > 0 else None
    test_df = concat_group_list(test_groups)

    return train_df, val_df, test_df


def split_by_given_column_with_excel_test_positives(
    frame: pl.DataFrame,
    excel_path: str,
    column: str = 'base_inchikey',
    excel_key_column: str = 'base_inchikey',
    positive_column: str = 'mol_annotation',
    positive_index: int = 0,
    sheet: Optional[str] = None,
    random_seed: int = 42
) -> tuple[pl.DataFrame, Optional[pl.DataFrame], pl.DataFrame]:
    """
    Use an Excel file to pick which INCHIKEYs (or column values) containing positives should be placed into the test set.
    All remaining data is placed into train. No validation split is returned (validate == None).

    - excel_path: path to excel file containing the list of keys for test positives
    - excel_key_column: column name in the excel file that stores the keys
    """
    pl.set_random_seed(random_seed)

    # read excel - polars supports read_excel in recent versions. If sheet is None polars picks first sheet.
    if sheet is None:
        excel_df = pl.read_excel(excel_path)
    else:
        excel_df = pl.read_excel(excel_path, sheet_name=sheet)

    # get set of keys for test positives
    try:
        excel_keys = set(excel_df[excel_key_column].to_list())
    except Exception:
        # fallback: use first column
        excel_keys = set(excel_df.columns[0] and excel_df[excel_df.columns[0]].to_list())

    # iterate groups and assign:
    groups = list(frame.group_by(column).__iter__())

    test_groups = []
    train_groups = []

    def group_has_positive(grp: pl.DataFrame) -> bool:
        for val in grp[positive_column]:
            try:
                v = val[positive_index]
            except Exception:
                try:
                    v = float(val)
                except Exception:
                    v = 0.0
            if v > 0.5:
                return True
        return False

    for key, grp in groups:
        key_value = key[0] if isinstance(key, tuple) else key
        if key_value in excel_keys and group_has_positive(grp):
            test_groups.append((key, grp))
        else:
            train_groups.append((key, grp))

    def concat_group_list(glist: Iterable[tuple]) -> pl.DataFrame:
        if not glist:
            return pl.DataFrame()
        return pl.concat([g for _, g in glist])

    train_df = concat_group_list(train_groups)
    test_df = concat_group_list(test_groups)
    val_df = None

    return train_df, val_df, test_df


@log_function
def split_by_given_column_multilabel_stratified(
    frame: pl.DataFrame,
    column: str = 'base_inchikey',
    test_fraction: float = 0.1,
    validate_fraction: float = 0.1,
    positive_column: str = 'mol_annotation',
    random_seed: int = 42
) -> tuple[pl.DataFrame, Optional[pl.DataFrame], pl.DataFrame]:
    """
    Perform multi-label stratification while keeping groups (InChIKey) together.
    Ensures that the proportions of *all* classes (fingerprints) are balanced across splits.
    Includes an implicit 'no-class' label for compounds with no labels.

    Algorithm: Iterative Stratification for multi-label data.
    """
    pl.set_random_seed(random_seed)
    rnd = random.Random(random_seed)

    # 1. Group the data
    groups_raw = list(frame.group_by(column).__iter__())
    # Sort for determinism across identical datasets, as polars group_by is non-deterministic
    groups_raw.sort(key=lambda x: str(x[0]))
    num_groups = len(groups_raw)
    
    if num_groups == 0:
        return pl.DataFrame(), (pl.DataFrame() if validate_fraction > 0 else None), pl.DataFrame()

    # 2. Extract label vectors per group (aggregate all spectra in the group)
    # We assume 'mol_annotation' contains arrays/lists of the same length.
    # We'll convert them to binary (0/1) based on > 0.5.
    
    group_labels = []
    group_data = [] # stores (key, dataframe)
    
    # Peek at first non-empty annotation to get length
    example_annotation = None
    for _, grp in groups_raw:
        ann = grp[positive_column][0]
        if ann is not None:
            example_annotation = ann
            break
            
    if example_annotation is None:
        # No annotations at all, fall back to simple random group split
        return split_by_given_column(frame, column, test_fraction, validate_fraction)
        
    num_classes = len(example_annotation)
    
    for key, grp in groups_raw:
        # For each group, we compute a single label vector.
        # A group is positive for a class if *any* spectrum in it is positive.
        
        # Optimization: Use polars to aggregate labels in the group
        # This assumes mol_annotation is a list column. 
        # We'll flatten, then check if any value for each index is > 0.5.
        
        # However, it's safer to just iterate if the format is complex.
        group_bits = np.zeros(num_classes, dtype=np.int32)
        for ann in grp[positive_column]:
            if ann is not None:
                # Convert to numpy for vector comparison
                arr = np.array(ann)
                group_bits = np.logical_or(group_bits, arr > 0.5).astype(np.int32)
        
        # Add "no-class" synthetic label at the end
        no_class = 1 if np.sum(group_bits) == 0 else 0
        full_bits = np.append(group_bits, no_class)
        
        group_labels.append(full_bits)
        group_data.append((key, grp))

    labels_matrix = np.array(group_labels) # (num_groups, num_classes + 1)
    
    # 3. Iterative Stratification
    # Targets
    fractions = np.array([1.0 - test_fraction - validate_fraction, validate_fraction, test_fraction])
    if validate_fraction <= 0:
        num_splits = 2
        fractions = np.array([1.0 - test_fraction, test_fraction])
        split_names = ["train", "test"]
    else:
        num_splits = 3
        split_names = ["train", "val", "test"]
        
    # How many of each label we ideally want in each split
    total_labels_counts = np.sum(labels_matrix, axis=0)
    target_counts = np.outer(fractions, total_labels_counts) # (num_splits, num_classes + 1)
    
    # Current counts in each split
    current_counts = np.zeros_like(target_counts)
    
    # Results
    split_indices = [[] for _ in range(num_splits)]
    
    # Greedily assign
    remaining_indices = list(range(num_groups))
    # Shuffle to break ties randomly
    rnd.shuffle(remaining_indices)
    
    while remaining_indices:
        # Find the "rarest" remaining label
        # (the one with the fewest groups having it among the remaining groups)
        current_remaining_labels_counts = np.sum(labels_matrix[remaining_indices], axis=0)
        
        # We ignore labels that are already exhausted
        valid_label_mask = current_remaining_labels_counts > 0
        if not np.any(valid_label_mask):
            # All remaining groups have no labels (shouldn't happen with our "no-class" synthetic label)
            # Just distribute them randomly
            for i, idx in enumerate(remaining_indices):
                split_idx = i % num_splits
                split_indices[split_idx].append(idx)
            break
            
        rarest_label_idx = np.where(valid_label_mask, current_remaining_labels_counts, np.inf).argmin()
        
        # Find all groups that have this rarest label
        groups_with_rarest = [idx for idx in remaining_indices if labels_matrix[idx, rarest_label_idx] == 1]
        
        for group_idx in groups_with_rarest:
            # Assign this group to the split that needs it most
            # The split that has the largest (target - current) for this label
            # If ties, use overall sample size balancing
            
            diffs = target_counts[:, rarest_label_idx] - current_counts[:, rarest_label_idx]
            
            # Find splits with max diff
            max_diff = np.max(diffs)
            candidate_splits = np.where(diffs == max_diff)[0]
            
            if len(candidate_splits) > 1:
                # Tie-break by looking at overall group counts (proportional to fractions)
                # Or just pick the first one from shuffled candidates
                best_split = rnd.choice(candidate_splits)
            else:
                best_split = candidate_splits[0]
                
            # Assign
            split_indices[best_split].append(group_idx)
            current_counts[best_split] += labels_matrix[group_idx]
            remaining_indices.remove(group_idx)

    # 4. Construct final DataFrames
    def get_df_for_split(indices):
        if not indices:
            return pl.DataFrame()
        return pl.concat([group_data[i][1] for i in indices])

    train_df = get_df_for_split(split_indices[0])
    
    if num_splits == 3:
        val_df = get_df_for_split(split_indices[1])
        test_df = get_df_for_split(split_indices[2])
    else:
        val_df = None
        test_df = get_df_for_split(split_indices[1])

    return train_df, val_df, test_df


@log_function
def split_by_mces_stratified(
    frame: pl.DataFrame,
    column: str = "base_inchikey",
    test_fraction: float = 0.1,
    validate_fraction: float = 0.1,
    positive_column: str = "universal_all_classes",
    random_seed: int = 42,
    initial_distinction_threshold: int = 10,
    min_distinction_threshold: int = 2,
    min_ratio: float = 0.7,
) -> tuple[pl.DataFrame, Optional[pl.DataFrame], pl.DataFrame]:
    """
    Hybrid splitter: MCES-based splitting for negative-only groups and
    multi-label stratified splitting for positive groups.

    For each unique value in *column* (the molecule key) we OR the binary
    class vectors in *positive_column* across all of the group's rows (a
    value above 0.5 is treated as 1). A group is classified as
    **positive** if at least one bit is 1 and **negative** otherwise.

    - **Negative groups**: passed to :func:`split_by_mces` so structurally
      similar molecules are distributed across train/val/test by MCES
      lower-bound distance.
    - **Positive groups**: passed to
      :func:`split_by_given_column_multilabel_stratified` so that every
      class is proportionally represented in every split.

    The two subsets are then concatenated. Empty subsets contribute empty
    DataFrames (or ``None`` for validation when ``validate_fraction <= 0``).

    Parameters
    ----------
    frame :
        Input DataFrame. Must contain *column*, *positive_column*, and
        ``smiles``.
    column :
        Grouping key (defaults to ``base_inchikey``).
    test_fraction, validate_fraction :
        Target fractions for test and validation.
    positive_column :
        Column of binary class vectors (e.g. ``universal_all_classes``).
    random_seed :
        Random seed for the positive-subset stratified split (the MCES
        split uses its own internal seeding).
    initial_distinction_threshold, min_distinction_threshold, min_ratio :
        Forwarded to :func:`split_by_mces` for the negative subset.

    Returns
    -------
    (train_df, val_df_or_None, test_df)

    Notes
    -----
    Because the negative branch goes through
    :func:`split_by_mces` -- which standardises SMILES via
    ``parallel_rdkit.msready_smiles_parallel`` -- rows whose SMILES are
    invalid, missing, or inorganic are dropped from the negative subset
    only. **Positives keep every row**, so the positive row count is
    always preserved. Callers that require a strict per-row invariant
    should rely on the positive counts in their assertions.
    """
    # -------------------------------------------------------------------------
    # Input validation with verbose error messages (AGENTS.md §III).
    # -------------------------------------------------------------------------
    required_columns = {column, positive_column, "smiles"}
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(
            f"split_by_mces_stratified: required column(s) missing from "
            f"input dataframe: {missing}. "
            f"Available columns: {sorted(frame.columns)}"
        )

    if frame.height == 0:
        # No data at all: mirror the contract of the helper functions.
        if validate_fraction <= 0:
            return pl.DataFrame(), None, pl.DataFrame()
        return pl.DataFrame(), pl.DataFrame(), pl.DataFrame()

    # -------------------------------------------------------------------------
    # 1. Group by *column* and classify each group as positive/negative.
    # -------------------------------------------------------------------------
    groups_raw = list(frame.group_by(column).__iter__())
    # Sort for determinism across runs (polars group_by is non-deterministic).
    groups_raw.sort(key=lambda x: str(x[0]))

    positive_keys: list = []
    negative_keys: list = []

    for key, grp in groups_raw:
        is_positive = False
        for ann in grp[positive_column]:
            if ann is None:
                continue
            # `ann` is a polars Series view of the array; use the native
            # polars comparison for the > 0.5 mask.
            if (ann > 0.5).any():
                is_positive = True
                break
        scalar_key = key[0] if isinstance(key, tuple) else key
        if is_positive:
            positive_keys.append(scalar_key)
        else:
            negative_keys.append(scalar_key)

    print(
        f"[split_by_mces_stratified] Group classification: "
        f"positive_groups={len(positive_keys)}, "
        f"negative_groups={len(negative_keys)} "
        f"(total_groups={len(groups_raw)}, input_rows={frame.height})"
    )

    # -------------------------------------------------------------------------
    # 2. Split positive subset with multilabel stratification.
    # -------------------------------------------------------------------------
    train_pos_df: pl.DataFrame = pl.DataFrame()
    val_pos_df: Optional[pl.DataFrame] = pl.DataFrame()
    test_pos_df: pl.DataFrame = pl.DataFrame()

    if positive_keys:
        pos_df = frame.filter(pl.col(column).is_in(positive_keys))
        train_pos_df, val_pos_df, test_pos_df = (
            split_by_given_column_multilabel_stratified(
                pos_df,
                column=column,
                test_fraction=test_fraction,
                validate_fraction=validate_fraction,
                positive_column=positive_column,
                random_seed=random_seed,
            )
        )
    else:
        # No positive groups: validation must stay None when
        # validate_fraction <= 0 to keep the return contract.
        if validate_fraction <= 0:
            val_pos_df = None

    # -------------------------------------------------------------------------
    # 3. Split negative subset with MCES.
    # -------------------------------------------------------------------------
    train_neg_df: pl.DataFrame = pl.DataFrame()
    val_neg_df: Optional[pl.DataFrame] = pl.DataFrame()
    test_neg_df: pl.DataFrame = pl.DataFrame()

    if negative_keys:
        neg_df = frame.filter(pl.col(column).is_in(negative_keys))
        try:
            train_neg_df, val_neg_df, test_neg_df = split_by_mces(
                neg_df,
                column=column,
                test_fraction=test_fraction,
                validate_fraction=validate_fraction,
                initial_distinction_threshold=initial_distinction_threshold,
                min_distinction_threshold=min_distinction_threshold,
                min_ratio=min_ratio,
            )
        except ValueError as exc:
            # Re-raise with the full input state so the caller can debug
            # without re-running the pipeline.
            raise ValueError(
                f"split_by_mces_stratified: MCES splitting failed on the "
                f"negative-only subset "
                f"({len(negative_keys)} groups, {neg_df.height} rows). "
                f"Original error: {exc}"
            ) from exc
    else:
        if validate_fraction <= 0:
            val_neg_df = None

    # -------------------------------------------------------------------------
    # 4. Concatenate pieces from each subset.
    # -------------------------------------------------------------------------
    def _safe_concat(*pieces: Optional[pl.DataFrame]) -> pl.DataFrame:
        non_empty = [p for p in pieces if p is not None and p.height > 0]
        if not non_empty:
            return pl.DataFrame()
        return pl.concat(non_empty)

    train_df = _safe_concat(train_pos_df, train_neg_df)
    test_df = _safe_concat(test_pos_df, test_neg_df)

    val_pieces = [v for v in (val_pos_df, val_neg_df) if v is not None]
    if not val_pieces:
        val_df: Optional[pl.DataFrame] = None
    else:
        val_df = _safe_concat(*val_pieces)

    # -------------------------------------------------------------------------
    # 5. Final logging summary.
    # -------------------------------------------------------------------------
    val_rows = val_df.height if val_df is not None else 0
    n_output = train_df.height + val_rows + test_df.height
    print(
        f"[split_by_mces_stratified] Final split sizes: "
        f"train={train_df.height}, val={val_rows}, test={test_df.height} "
        f"(output_rows={n_output}, input_rows={frame.height}, "
        f"lost_to_mces_filtering={frame.height - n_output})"
    )

    return train_df, val_df, test_df


# =============================================================================
# BitBirch stratified splitting helpers
# =============================================================================


_VALID_BITBIRCH_FP_KINDS = {"rdkit", "ecfp4", "ecfp6", "topological", "ap"}


def _group_primary_class(annotations) -> Optional[int]:
    """
    Determine the primary class index for a group of spectra.

    ORs all class vectors in the group (a molecule belongs to a class if
    any spectrum is positive for it), then returns the first positive bit
    index in FLAT_CLASSES order, or None if no bit is positive.

    A molecule belonging to 2+ classes is assigned to the first one in
    bit order (deterministic, reproducible).
    """
    group_bits = None
    for ann in annotations:
        if ann is None:
            continue
        arr = np.array(ann, dtype=np.float32)
        if group_bits is None:
            group_bits = np.zeros_like(arr)
        group_bits = np.maximum(group_bits, arr)
    if group_bits is None:
        return None  # all annotations were None
    positive_indices = np.where(group_bits > 0.5)[0]
    if len(positive_indices) == 0:
        return None
    return int(positive_indices[0])


def _assign_clusters_to_splits(
    cluster_ids: np.ndarray,
    item_weights: np.ndarray,
    test_fraction: float,
    validate_fraction: float,
    *,
    random_seed: Optional[int] = None,
    ordering_contract: str = "legacy",
) -> np.ndarray:
    """Assign indivisible clusters using explicitly supplied item weights.

    The OOD path intentionally retains its historical ordering when no
    ``ordering_contract`` is supplied. The active primary-class BitBirch path
    uses ``primary-class-v2``: clusters strictly larger than three percent of
    the stratum are processed first by descending molecule count and stable
    cluster ID, while all remaining clusters are seed-permuted (including
    unequal sizes).
    """
    if ordering_contract not in {"legacy", "primary-class-v2"}:
        raise ValueError(
            f"Unsupported BitBirch cluster ordering contract {ordering_contract!r}; "
            "expected 'legacy' or 'primary-class-v2'."
        )
    if ordering_contract == "legacy" and random_seed is not None:
        raise ValueError(
            "Seeded BitBirch ordering is available only through the active "
            "primary-class-v2 contract; legacy ordering cannot be used for stratified splits."
        )
    M = len(cluster_ids)
    if len(item_weights) != M:
        raise ValueError(
            f"Cluster allocation requires one weight per item: got {len(item_weights)} "
            f"weights for {M} cluster IDs."
        )
    has_val = validate_fraction > 0
    _, cluster_inverse = np.unique(cluster_ids, return_inverse=True)
    cluster_weights = np.bincount(cluster_inverse, weights=item_weights)
    if ordering_contract == "primary-class-v2":
        if random_seed is None:
            raise ValueError(
                "primary-class-v2 cluster ordering requires a local random seed."
            )
        # Use integer arithmetic for the boundary: a cluster is large iff
        # 100 * size > 3 * stratum_size. Thus exactly 3% is small, as required.
        total_weight = int(item_weights.sum())
        large = [
            ci for ci, weight in enumerate(cluster_weights)
            if 100 * int(weight) > 3 * total_weight
        ]
        small = [
            ci for ci, weight in enumerate(cluster_weights)
            if 100 * int(weight) <= 3 * total_weight
        ]
        large.sort(key=lambda ci: (-int(cluster_weights[ci]), ci))
        rng = np.random.default_rng(random_seed % (2**64))
        small = rng.permutation(np.asarray(small, dtype=np.int64)).tolist() if small else []
        sorted_order = np.asarray(large + small, dtype=np.int64)
    else:
        # Preserve the OOD allocator's historical NumPy ordering.
        sorted_order = np.argsort(-cluster_weights)
    total_weight = item_weights.sum()
    targets = np.array([
        total_weight * (1.0 - test_fraction - validate_fraction),
        total_weight * validate_fraction,
        total_weight * test_fraction,
    ])
    counts = np.zeros(3)
    assignment = np.zeros(M, dtype=np.int32)
    for ci in sorted_order:
        item_mask = cluster_inverse == ci
        cluster_size = item_weights[item_mask].sum()
        deficits = targets - counts
        if not has_val:
            deficits[1] = -np.inf
        best = int(np.argmax(deficits))
        assignment[item_mask] = best
        counts[best] += cluster_size
    return assignment


def _random_assign(
    M: int,
    test_fraction: float,
    validate_fraction: float,
    rnd: random.Random,
) -> np.ndarray:
    """
    Randomly assign M molecules to splits proportional to fractions.
    Used when M <= 2 (Butina not meaningful).
    """
    has_val = validate_fraction > 0
    train_thresh = 1.0 - test_fraction - validate_fraction
    val_thresh = train_thresh + validate_fraction if has_val else 1.0

    assignment = np.zeros(M, dtype=np.int32)
    for i in range(M):
        r = rnd.random()
        if r < train_thresh:
            assignment[i] = 0  # train
        elif has_val and r < val_thresh:
            assignment[i] = 1  # val
        else:
            assignment[i] = 2  # test
    return assignment


def _validate_bitbirch_params(
    threshold: float,
    fp_kind: str,
    fp_size: int,
    branching_factor: int,
    tolerance: float,
) -> None:
    """Validate bitbirch splitting parameters, raising verbose errors on failure."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(
            f"bitbirch_threshold must be in [0, 1], got {threshold}. "
            f"(Jaccard-Tanimoto similarity threshold; 0.3 is recommended for ECFP4.)"
        )
    if fp_kind not in _VALID_BITBIRCH_FP_KINDS:
        raise ValueError(
            f"bitbirch_fp_kind must be one of {sorted(_VALID_BITBIRCH_FP_KINDS)}, "
            f"got {fp_kind!r}. (bblean fps_from_smiles constraint.)"
        )
    if fp_size <= 0:
        raise ValueError(
            f"bitbirch_fp_size must be a positive integer, got {fp_size}."
        )
    if branching_factor <= 0:
        raise ValueError(
            f"bitbirch_branching_factor must be a positive integer, "
            f"got {branching_factor}."
        )
    if not (0.0 <= tolerance <= 1.0):
        raise ValueError(
            f"bitbirch_tolerance must be in [0, 1], got {tolerance}. "
            f"(Slack for the tolerance-diameter merge criterion.)"
        )


def _safe_concat(pieces: list) -> pl.DataFrame:
    """Concatenate non-empty DataFrames, returning empty DataFrame if all empty."""
    non_empty = [p for p in pieces if p is not None and p.height > 0]
    return pl.concat(non_empty) if non_empty else pl.DataFrame()


def _validate_split_fractions(
    test_fraction: float,
    validate_fraction: float,
) -> float:
    """Validate split fractions and return the residual train fraction."""
    for name, fraction in (
        ("test_fraction", test_fraction),
        ("validate_fraction", validate_fraction),
    ):
        if not isinstance(fraction, Real) or not math.isfinite(fraction) or fraction < 0:
            raise ValueError(
                f"{name} must be a finite non-negative number, got {fraction!r}."
            )

    train_fraction = 1.0 - float(test_fraction) - float(validate_fraction)
    if not math.isfinite(train_fraction) or train_fraction < 0:
        raise ValueError(
            f"Train fraction must be non-negative after subtracting requested "
            f"fractions: 1 - test_fraction({test_fraction}) - "
            f"validate_fraction({validate_fraction}) = {train_fraction}."
        )
    return train_fraction


def _allocate_positive_groups(
    M: int,
    test_fraction: float,
    validate_fraction: float,
    rnd: random.Random,
) -> np.ndarray:
    """Allocate positive primary-class molecule groups to split quotas.

    Every active split receives one group before target-proportional seats are
    allocated. Scarce strata use the explicit priority test, train, validation.
    The resulting split labels are shuffled across groups with the supplied
    class-specific RNG, preserving both deterministic randomness and quotas.
    """
    train_fraction = _validate_split_fractions(test_fraction, validate_fraction)
    if M < 0:
        raise ValueError(f"Positive stratum group count must be non-negative, got {M}.")

    fractions = np.array(
        [train_fraction, float(validate_fraction), float(test_fraction)], dtype=float
    )
    active = [sid for sid, fraction in enumerate(fractions) if fraction > 0]
    quotas = np.zeros(3, dtype=np.int64)

    # Reserve scarce groups in the user-approved priority order. Disabled
    # splits are excluded, so zero-fraction partitions never receive groups.
    priority = (2, 0, 1)  # test, train, validation
    for sid in priority:
        if sid in active and int(quotas.sum()) < M:
            quotas[sid] += 1

    # Allocate remaining groups to the largest target deficit. The priority
    # order is also the explicit deterministic tie-break rule.
    target_counts = M * fractions
    priority_rank = {sid: rank for rank, sid in enumerate(priority)}
    while int(quotas.sum()) < M:
        best_sid = max(
            active,
            key=lambda sid: (
                target_counts[sid] - quotas[sid],
                -priority_rank[sid],
            ),
        )
        quotas[best_sid] += 1

    split_labels = [sid for sid, quota in enumerate(quotas) for _ in range(int(quota))]
    rnd.shuffle(split_labels)
    assignment = np.empty(M, dtype=np.int32)
    group_order = list(range(M))
    rnd.shuffle(group_order)
    for group_index, sid in zip(group_order, split_labels):
        assignment[group_index] = sid
    return assignment


def _validate_subset_smiles(
    subset_key,
    group_list: list,
    group_smiles: dict,
) -> None:
    """Validate one representative SMILES for every molecule group."""
    for k, _ in group_list:
        smi = group_smiles[k]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(
                f"_cluster_and_assign_subset: failed to parse SMILES "
                f"{smi!r} for group {k!r} (subset_key={subset_key}). "
                f"Fix the data or use a different splitting_method."
            )


def _cluster_and_assign_subset(
    subset_key,  # int | None
    group_list: list,
    group_smiles: dict,
    spectra_counts: np.ndarray,
    test_fraction: float,
    validate_fraction: float,
    bitbirch_threshold: float,
    bitbirch_fp_kind: str,
    bitbirch_fp_size: int,
    bitbirch_branching_factor: int,
    bitbirch_tolerance: float,
    rnd: random.Random,
) -> np.ndarray:
    """
    BitBirch cluster a subset of molecules and assign each to a split.

    Parameters
    ----------
    subset_key :
        Class index (int) for a positive subset (the stratified caller assigns
        these with deterministic quotas), or None for the negative subset,
        which is clustered with BitBirch.
    group_list :
        List of (scalar_key, group_df) tuples for this subset.
    group_smiles :
        Mapping from scalar_key to representative SMILES.
    spectra_counts :
        Array of spectra counts per group.
    test_fraction, validate_fraction :
        Target fractions for test and validation splits.
    bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size :
        BitBirch fingerprint parameters (forwarded to bblean).
    bitbirch_branching_factor, bitbirch_tolerance :
        BitBirch tree parameters.
    rnd :
        Seeded random instance for fallback random assignment.

    Returns
    -------
    split_ids : np.ndarray of int (0=train, 1=val, 2=test), shape (M,).
    """
    keys_in_subset = [k for k, _ in group_list]
    M = len(group_list)
    smiles_in_subset = [group_smiles[k] for k in keys_in_subset]

    # Validate every subset before assignment. Positive classes do not create
    # fingerprints, but retain the same input-quality guarantees as negatives.
    _validate_subset_smiles(subset_key, group_list, group_smiles)

    if subset_key is not None:
        # Positive classes are stratified by independently randomizing their
        # molecule groups; structural clustering is reserved for negatives.
        return _random_assign(
            M, test_fraction, validate_fraction, rnd
        )

    if M <= 2:
        # Edge case: too few negative molecules for BitBirch.
        return _random_assign(
            M, test_fraction, validate_fraction, rnd
        )

    # --- Negative-subset BitBirch path: fingerprint -> cluster -> assign ---
    # Compute packed fingerprints ONCE (reused across retries)
    fps = bblean.fps_from_smiles(
        smiles_in_subset,
        kind=bitbirch_fp_kind,
        n_features=bitbirch_fp_size,
        pack=True,
    )

    # Data-boundary check: must be a packed NDArray (not tuple)
    assert isinstance(fps, np.ndarray), (
        f"_cluster_and_assign_subset: expected ndarray from "
        f"fps_from_smiles, got {type(fps).__name__}: {fps!r}"
    )
    assert fps.shape[0] == M, (
        f"_cluster_and_assign_subset: fps_from_smiles returned "
        f"{fps.shape[0]} fingerprints for {M} SMILES "
        f"(subset_key={subset_key})."
    )

    # The negative subset is clustered once; a single cluster falls back to
    # random assignment because it cannot be split structurally.
    threshold = bitbirch_threshold

    while True:
        tree = bblean.BitBirch(
            threshold=threshold,
            branching_factor=bitbirch_branching_factor,
            merge_criterion="tolerance-diameter",
            tolerance=bitbirch_tolerance,
        )
        tree.fit(fps, input_is_packed=True, n_features=bitbirch_fp_size)
        clusters = tree.get_cluster_mol_ids(sort=True)

        # Integrity: clusters must partition all M indices exactly once.
        total_assigned = sum(len(c) for c in clusters)
        if total_assigned != M:
            raise RuntimeError(
                f"_cluster_and_assign_subset: bblean returned "
                f"{len(clusters)} clusters covering {total_assigned} "
                f"indices, expected {M} (subset_key={subset_key}). "
                f"This indicates a bblean behaviour change — investigate."
            )

        n_clusters = len(clusters)

        if n_clusters > 1:
            # Success: build (M,) cluster-id array and assign to splits.
            cluster_ids = np.empty(M, dtype=np.int32)
            for cid, mol_indices in enumerate(clusters):
                cluster_ids[mol_indices] = cid
            return _assign_clusters_to_splits(
                cluster_ids, spectra_counts,
                test_fraction, validate_fraction,
            )

        # A single negative cluster cannot be assigned across multiple splits
        # without breaking cluster integrity, so use the seeded random split.
        return _random_assign(
            M, test_fraction, validate_fraction, rnd
        )


@dataclass(frozen=True)
class BitBirchSplitSinkResult:
    """Paths and counts produced by the global BitBirch split sink."""

    train_base_path: Path
    validation_base_path: Path
    test_base_path: Path
    train_spectrum_rows: int
    validation_spectrum_rows: int
    test_spectrum_rows: int
    train_molecule_count: int
    validation_molecule_count: int
    test_molecule_count: int
    source_spectrum_rows: int
    source_molecule_count: int

    @property
    def val_base_path(self) -> Path:
        return self.validation_base_path

    @property
    def validation_path(self) -> Path:
        return self.validation_base_path

    @property
    def val_path(self) -> Path:
        return self.validation_base_path

    @property
    def validation_base_parquet(self) -> Path:
        return self.validation_base_path

    @property
    def train_base_parquet(self) -> Path:
        return self.train_base_path

    @property
    def val_base_parquet(self) -> Path:
        return self.validation_base_path

    @property
    def test_base_parquet(self) -> Path:
        return self.test_base_path

    @property
    def train_rows(self) -> int:
        return self.train_spectrum_rows

    @property
    def val_rows(self) -> int:
        return self.validation_spectrum_rows

    @property
    def test_rows(self) -> int:
        return self.test_spectrum_rows

    @property
    def val_spectrum_rows(self) -> int:
        return self.validation_spectrum_rows

    @property
    def val_molecule_count(self) -> int:
        return self.validation_molecule_count


def _validate_cluster_partition(clusters, molecule_count: int) -> list[list[int]]:
    """Validate BitBirch's returned clusters as an exact index partition."""
    seen: set[int] = set()
    validated: list[list[int]] = []
    for cluster_index, cluster in enumerate(clusters):
        values = list(cluster)
        clean: list[int] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(
                    f"BitBirch cluster {cluster_index} contains non-integer index "
                    f"{value!r}; expected integer indices in [0, {molecule_count})."
                )
            value = int(value)
            if value < 0 or value >= molecule_count:
                raise ValueError(
                    f"BitBirch cluster {cluster_index} contains out-of-range index "
                    f"{value}; expected [0, {molecule_count}) from {molecule_count} molecules."
                )
            if value in seen:
                raise ValueError(
                    f"BitBirch clusters contain duplicate molecule index {value}; "
                    f"cluster {cluster_index} is corrupt."
                )
            seen.add(value)
            clean.append(value)
        validated.append(clean)
    expected = set(range(molecule_count))
    if seen != expected:
        raise ValueError(
            f"BitBirch clusters do not form an exact partition: covered={sorted(seen)}, "
            f"expected={sorted(expected)}."
        )
    return validated


def _is_harmless_directory_structure(
    path: Path,
    *,
    allowed_files: set[str] | None = None,
) -> bool:
    """Return whether ``path`` has no files that publication could overwrite.

    The run-directory manager can leave an empty split directory and empty
    target subdirectories behind. Only those empty scaffolding directories are
    harmless: a nested cache file (even one with an allowed basename) is
    rejected because publication must never overwrite stale target artifacts.
    Symlinks and every other file are treated as cache artifacts.
    """
    if not path.is_dir() or path.is_symlink():
        return False
    allowed = set() if allowed_files is None else allowed_files
    for entry in path.iterdir():
        if entry.is_symlink():
            return False
        if entry.is_dir():
            # Allowed published files apply only at the target root. Nested
            # directories may be retained as empty engine scaffolding, but no
            # nested directory may contain a cache artifact.
            if not _is_harmless_directory_structure(entry, allowed_files=set()):
                return False
        elif entry.is_file():
            if entry.name not in allowed or entry.parent != path:
                return False
        else:
            return False
    return True


def _empty_or_invalid_annotation_error(controls: pl.DataFrame, positive_column: str) -> None:
    if controls.height == 0:
        raise ValueError(
            f"No molecules were projected from the source; positive column={positive_column!r}, "
            f"control schema={controls.schema}."
        )


def _stable_subset_seed(random_seed: int, subset_key: object) -> int:
    """Derive a process-independent seed for one molecule stratum."""
    import hashlib
    digest = hashlib.sha256(f"{int(random_seed)}\\0{str(subset_key)}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _bitbirch_subset_assignment(
    keys: list,
    smiles: list[str],
    random_seed: int,
    subset_key: object,
    test_fraction: float,
    validate_fraction: float,
    threshold: float,
    fp_kind: str,
    fp_size: int,
    branching_factor: int,
    tolerance: float,
    *,
    positive: bool,
) -> tuple[np.ndarray, dict[str, object]]:
    """Cluster one stratum by molecule and apply the positive-only quality gate."""
    molecule_count = len(keys)
    if molecule_count == 0:
        raise ValueError(f"Cannot split empty BitBirch stratum {subset_key!r}.")
    local_seed = _stable_subset_seed(random_seed, subset_key)
    # Every stratum is clustered, including tiny negative strata. This keeps
    # BitBirch failures visible and preserves the whole-cluster contract.
    fps = bblean.fps_from_smiles(smiles, kind=fp_kind, n_features=fp_size, pack=True)
    expected_shape = (molecule_count, (fp_size + 7) // 8)
    if not isinstance(fps, np.ndarray) or fps.shape != expected_shape or fps.dtype != np.uint8:
        raise ValueError(f"BitBirch fingerprint output for stratum {subset_key!r} is invalid: type={type(fps).__name__}, shape={getattr(fps, 'shape', None)}, dtype={getattr(fps, 'dtype', None)}, expected_shape={expected_shape}, expected_dtype=uint8.")
    tree = bblean.BitBirch(threshold=threshold, branching_factor=branching_factor, merge_criterion="tolerance-diameter", tolerance=tolerance)
    tree.fit(fps, input_is_packed=True, n_features=fp_size)
    clusters = _validate_cluster_partition(tree.get_cluster_mol_ids(sort=True), molecule_count)
    cluster_ids = np.empty(molecule_count, dtype=np.int32)
    for cid, indices in enumerate(clusters):
        cluster_ids[indices] = cid
    molecule_weights = np.ones(molecule_count, dtype=np.int64)
    assignment = _assign_clusters_to_splits(
        cluster_ids, molecule_weights, test_fraction, validate_fraction,
        random_seed=local_seed, ordering_contract="primary-class-v2",
    )
    fractions = np.array([1.0 - test_fraction - validate_fraction, validate_fraction, test_fraction])
    actual = np.bincount(assignment, minlength=3).astype(int)
    errors = {}
    for fold, fraction in enumerate(fractions):
        target = molecule_count * fraction
        if target > 0:
            errors[str(fold)] = abs(int(actual[fold]) - target) / target
    bitbirch_counts = actual.tolist()
    fallback = bool(positive and any(error > 0.50 for error in errors.values()))
    if fallback:
        assignment = _allocate_positive_groups(molecule_count, test_fraction, validate_fraction, random.Random(local_seed))
        outcome = "random_fallback_gt_50_percent"
    else:
        outcome = "bitbirch"
    final_counts = np.bincount(assignment, minlength=3).astype(int).tolist()
    cluster_sizes = np.asarray([len(cluster) for cluster in clusters], dtype=np.int64)
    large_mask = (100 * cluster_sizes) > (3 * molecule_count)
    return assignment, {
        "outcome": outcome,
        "molecule_count": molecule_count,
        "cluster_count": len(clusters),
        "fold_counts": final_counts,
        "bitbirch_fold_counts": bitbirch_counts,
        "fold_relative_errors": errors,
        "local_seed": local_seed,
        "large_cluster_count": int(large_mask.sum()),
        "small_cluster_count": int((~large_mask).sum()),
        "large_cluster_molecules": int(cluster_sizes[large_mask].sum()),
        "small_cluster_molecules": int(cluster_sizes[~large_mask].sum()),
    }


def _primary_class_bitbirch_assignment(
    controls: pl.DataFrame, test_fraction: float, validate_fraction: float, random_seed: int,
    bitbirch_threshold: float, bitbirch_fp_kind: str, bitbirch_fp_size: int,
    bitbirch_branching_factor: int, bitbirch_tolerance: float, column: str,
) -> tuple[np.ndarray, dict[str, object]]:
    """Split each primary-positive class and the negative stratum independently."""
    assignments = np.empty(controls.height, dtype=np.int32)
    outcomes: dict[str, object] = {}
    for subset in sorted(controls["primary_class"].unique().to_list(), key=lambda value: (-1 if value is None else int(value))):
        mask = controls["primary_class"].is_null() if subset is None else (controls["primary_class"] == subset)
        indices = np.flatnonzero(mask.to_numpy())
        keys = controls[indices][column].to_list()
        smiles = controls[indices]["representative_smiles"].to_list()
        result, outcome = _bitbirch_subset_assignment(
            keys, smiles, random_seed, "negative" if subset is None else f"class:{int(subset)}",
            test_fraction, validate_fraction, bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size,
            bitbirch_branching_factor, bitbirch_tolerance, positive=subset is not None,
        )
        assignments[indices] = result
        outcomes["negative" if subset is None else str(int(subset))] = outcome
    return assignments, outcomes


@log_function
def split_by_bitbirch_stratified(
    base_dataset_path: Path,
    split_dir: Path,
    column: str = "base_inchikey",
    test_fraction: float = 0.1,
    validate_fraction: float = 0.1,
    positive_column: str = "universal_all_classes",
    random_seed: int = 42,
    bitbirch_threshold: float = 0.3,
    bitbirch_fp_kind: str = "ecfp4",
    bitbirch_fp_size: int = 2048,
    bitbirch_branching_factor: int = 50,
    bitbirch_tolerance: float = 0.8,
) -> BitBirchSplitSinkResult:
    """Create the active primary-class, molecule-weighted BitBirch split sinks."""
    base_dataset_path = Path(base_dataset_path)
    split_dir = Path(split_dir)
    if not base_dataset_path.is_file():
        raise FileNotFoundError(f"BitBirch source parquet does not exist: {base_dataset_path}")
    _validate_split_fractions(test_fraction, validate_fraction)
    _validate_bitbirch_params(
        bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size,
        bitbirch_branching_factor, bitbirch_tolerance,
    )

    source = pl.scan_parquet(base_dataset_path)
    source_schema = source.collect_schema()
    required = {column, positive_column, "smiles"}
    missing = sorted(required - set(source_schema.names()))
    if missing:
        raise ValueError(
            f"BitBirch source {base_dataset_path} is missing columns {missing}; "
            f"schema={source_schema}."
        )
    key_nulls = source.filter(pl.col(column).is_null()).select(column).head(5).collect()
    if key_nulls.height:
        raise ValueError(
            f"BitBirch source has null molecule keys in {column!r}; "
            f"sample={key_nulls.to_dicts()}, schema={source_schema}."
        )
    ann_dtype = source_schema[positive_column]
    if not isinstance(ann_dtype, pl.Array):
        raise ValueError(
            f"BitBirch class annotations must use a fixed-size array schema; "
            f"column={positive_column!r}, dtype={ann_dtype}, schema={source_schema}."
        )
    class_width = ann_dtype.shape[0]
    if class_width != len(FLAT_CLASSES):
        raise ValueError(
            f"BitBirch class annotation width must equal len(FLAT_CLASSES): "
            f"column={positive_column!r}, width={class_width}, expected={len(FLAT_CLASSES)}, "
            f"dtype={ann_dtype}."
        )

    # Array aggregation is lazy; each bit is reduced across all spectra of a
    # molecule and the single collected table is the complete control plane.
    array_exprs = []
    for bit in range(class_width):
        bit_values = pl.col(positive_column).implode().list.eval(
            pl.element().arr.get(bit).max()
        ).list.get(0)
        null_values = pl.col(positive_column).implode().list.eval(
            pl.element().arr.get(bit).is_null().any()
        ).list.get(0)
        min_values = pl.col(positive_column).implode().list.eval(
            pl.element().arr.get(bit).min()
        ).list.get(0)
        array_exprs.extend([
            bit_values.alias(f"_class_bit_{bit}"),
            min_values.alias(f"_class_min_{bit}"),
            null_values.alias(f"_class_null_{bit}"),
        ])
    control_lf = source.select([column, "smiles", positive_column]).group_by(column).agg(
        [pl.len().alias("spectrum_count"),
         pl.col("smiles").drop_nulls().sort().first().alias("representative_smiles"),
         *array_exprs]
    )
    controls = control_lf.collect()
    _empty_or_invalid_annotation_error(controls, positive_column)
    if controls[column].n_unique() != controls.height:
        raise ValueError(
            f"Projected molecule keys are not unique: rows={controls.height}, "
            f"unique={controls[column].n_unique()}, sample={controls.head(5).to_dicts()}."
        )
    controls = controls.sort(column)

    bit_columns = [f"_class_bit_{i}" for i in range(class_width)]
    min_columns = [f"_class_min_{i}" for i in range(class_width)]
    null_columns = [f"_class_null_{i}" for i in range(class_width)]
    invalid_nulls = controls.filter(pl.any_horizontal([pl.col(c) for c in null_columns]))
    if invalid_nulls.height:
        raise ValueError(
            f"BitBirch class annotations contain null values; sample="
            f"{invalid_nulls.select([column, *null_columns]).head(5).to_dicts()}, "
            f"schema={source_schema}."
        )
    if controls["representative_smiles"].null_count():
        sample = controls.filter(pl.col("representative_smiles").is_null()).head(5)
        raise ValueError(
            f"BitBirch molecules have no non-null representative SMILES; "
            f"sample={sample.to_dicts()}, schema={source_schema}."
        )
    bit_values = controls.select(bit_columns).to_numpy()
    min_values = controls.select(min_columns).to_numpy()
    if (not np.isfinite(bit_values).all() or not np.isfinite(min_values).all()
            or (min_values < 0).any() or (bit_values < 0).any() or (bit_values > 1).any()):
        raise ValueError(
            f"BitBirch class annotations contain invalid values; expected finite values "
            f"in [0, 1], sample={controls.select([column, *bit_columns, *min_columns]).head(5).to_dicts()}."
        )
    primary = []
    for row in bit_values:
        positive = np.flatnonzero(row > 0.5)
        primary.append(int(positive[0]) if positive.size else None)
    for key, smiles in zip(controls[column].to_list(), controls["representative_smiles"].to_list()):
        if Chem.MolFromSmiles(smiles) is None:
            raise ValueError(
                f"Invalid representative SMILES {smiles!r} for molecule {key!r}; "
                f"source={base_dataset_path}."
            )
    controls = controls.with_columns(pl.Series("primary_class", primary))

    assignments, subset_outcomes = _primary_class_bitbirch_assignment(
        controls, test_fraction, validate_fraction, random_seed,
        bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size,
        bitbirch_branching_factor, bitbirch_tolerance, column,
    )
    if np.any((assignments < 0) | (assignments > 2)):
        raise RuntimeError(f"BitBirch produced invalid split IDs: {assignments.tolist()}")
    if validate_fraction == 0 and np.any(assignments == 1):
        raise RuntimeError(f"Validation fraction is zero but assignments contain validation IDs: {assignments.tolist()}")
    if test_fraction == 0 and np.any(assignments == 2):
        raise RuntimeError(f"Test fraction is zero but assignments contain test IDs: {assignments.tolist()}")
    controls = controls.with_columns(pl.Series("split_id", assignments))
    expected = controls.select([column, "split_id", "spectrum_count"])
    if expected[column].n_unique() != controls.height:
        raise RuntimeError(f"Assignment relation has duplicate molecule keys: {expected.head(5).to_dicts()}")

    split_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{split_dir.name}.staging-", dir=str(split_dir.parent)))
    paths = {
        0: stage_dir / "train_base.parquet",
        1: stage_dir / "val_base.parquet",
        2: stage_dir / "test_base.parquet",
    }
    for sid in (0, 1, 2):
        selected = expected.filter(pl.col("split_id") == sid)
        if selected.height == 0:
            # Polars 1.42 cannot sink an empty lazy join containing Array
            # columns (it panics while concatenating zero arrays). Materialize
            # the source schema explicitly; this remains a schemaful parquet
            # sink and avoids silently omitting an intentional empty split.
            empty = pl.DataFrame({
                name: pl.Series(name, [], dtype=dtype)
                for name, dtype in source_schema.items()
            })
            empty.write_parquet(paths[sid])
            continue
        output = source.join(
            selected.lazy().select([column, "split_id"]),
            on=column, how="inner", validate="m:1", nulls_equal=True,
            maintain_order="left",
        ).select(source_schema.names())
        output.sink_parquet(paths[sid])

    # One combined lazy output validation collection. The expected relation is
    # already in memory; no source rewrite, sorting, or merge join is involved.
    combined = pl.concat([
        pl.scan_parquet(paths[sid]).select([column]).with_columns(pl.lit(sid).alias("output_split"))
        for sid in (0, 1, 2)
    ], how="vertical_relaxed")
    joined = combined.join(expected.lazy(), on=column, how="left", validate="m:1", nulls_equal=True)
    metrics = joined.group_by([column, "output_split"]).agg(
        [pl.len().alias("output_rows"), pl.col("split_id").first().alias("expected_split"),
         pl.col("spectrum_count").first().alias("expected_rows")]
    ).collect()
    if metrics.height == 0 and controls.height:
        raise RuntimeError("BitBirch sinks produced no output rows for a non-empty source.")
    output_rows = int(metrics["output_rows"].sum()) if metrics.height else 0
    unknown = metrics.filter(pl.col("expected_split").is_null()).height if metrics.height else 0
    expected_molecules = controls.height
    output_molecules = metrics.filter(pl.col("expected_split").is_not_null())[column].n_unique() if metrics.height else 0
    duplicate_molecules = metrics.filter(pl.col("expected_split").is_not_null()).group_by(column).len().filter(pl.col("len") > 1).height if metrics.height else 0
    mismatched = metrics.filter(
        pl.col("expected_split").is_not_null() & (pl.col("expected_split") != pl.col("output_split"))
    ).height if metrics.height else 0
    if metrics.height:
        output_counts = metrics.group_by(column).agg(
            pl.col("output_rows").sum().alias("output_rows")
        )
        per_molecule_counts = (
            expected.select([
                column,
                pl.col("spectrum_count").alias("expected_rows"),
            ])
            .join(output_counts, on=column, how="left")
            .with_columns(pl.col("output_rows").fill_null(0))
        )
        count_mismatches = per_molecule_counts.filter(
            pl.col("output_rows") != pl.col("expected_rows")
        )
    else:
        count_mismatches = expected.select([
            column,
            pl.col("spectrum_count").alias("expected_rows"),
            pl.lit(0).alias("output_rows"),
        ])
    if (output_rows != int(controls["spectrum_count"].sum()) or unknown or
            output_molecules != expected_molecules or duplicate_molecules or mismatched or
            count_mismatches.height):
        mismatch_sample = count_mismatches.head(5).to_dicts()
        raise RuntimeError(
            f"BitBirch sink validation failed: output_rows={output_rows}, "
            f"expected_rows={int(controls['spectrum_count'].sum())}, unknown={unknown}, "
            f"output_molecules={output_molecules}, expected_molecules={expected_molecules}, "
            f"duplicate_molecules={duplicate_molecules}, mismatched={mismatched}, "
            f"spectrum_count_mismatches={count_mismatches.height}, "
            f"spectrum_count_mismatch_sample={mismatch_sample}."
        )
    row_counts = [
        int(metrics.filter(pl.col("output_split") == sid)["output_rows"].sum())
        if metrics.height else 0 for sid in (0, 1, 2)
    ]
    molecule_counts = [
        int(expected.filter(pl.col("split_id") == sid).height) for sid in (0, 1, 2)
    ]
    assignment_map = {
        str(key): int(fold)
        for key, fold in zip(expected[column].to_list(), expected["split_id"].to_list())
    }
    subset_counts: dict[str, dict[str, object]] = {}
    for subset in sorted(controls["primary_class"].unique().to_list(), key=lambda value: (-1 if value is None else int(value))):
        subset_name = "negative" if subset is None else str(int(subset))
        subset_rows = controls.filter(
            pl.col("primary_class").is_null() if subset is None else pl.col("primary_class") == subset
        )
        subset_fold_molecules = [
            int(subset_rows.filter(pl.col("split_id") == sid).height) for sid in (0, 1, 2)
        ]
        subset_fold_spectra = [
            int(subset_rows.filter(pl.col("split_id") == sid)["spectrum_count"].sum())
            for sid in (0, 1, 2)
        ]
        subset_counts[subset_name] = {
            "molecules": int(subset_rows.height),
            "spectra": int(subset_rows["spectrum_count"].sum()),
            "fold_molecules": subset_fold_molecules,
            "fold_spectra": subset_fold_spectra,
        }
    payload = {
        "schema": BITBIRCH_SPLIT_SCHEMA,
        "molecule_key": column,
        "splitting_config": {
            "seed": int(random_seed), "test_fraction": float(test_fraction),
            "validate_fraction": float(validate_fraction),
            "bitbirch_threshold": float(bitbirch_threshold),
            "bitbirch_fp_kind": bitbirch_fp_kind, "bitbirch_fp_size": int(bitbirch_fp_size),
            "bitbirch_branching_factor": int(bitbirch_branching_factor),
            "bitbirch_tolerance": float(bitbirch_tolerance),
        },
        "flat_classes": list(FLAT_CLASSES),
        "class_order_digest": class_order_digest(list(FLAT_CLASSES)),
        "annotation_width": len(FLAT_CLASSES),
        "primary_class_rule": "OR spectra vectors per molecule; lowest positive FLAT_CLASSES index",
        "fallback_contract": "positive strata only; fallback when any enabled fold relative error is strictly greater than 0.50; equality retains BitBirch; negative clusters remain whole",
        "ordering_contract": (
            "primary-class-v2: clusters >3% of each molecule stratum are processed first "
            "in descending size with stable cluster-ID tiebreak; clusters <=3% are "
            "seed-permuted; greedy largest-deficit allocation; whole clusters"
        ),
        "subset_outcomes": subset_outcomes,
        "subset_counts": subset_counts,
        "totals": {
            "molecules": controls.height, "spectra": int(controls["spectrum_count"].sum()),
            "fold_molecules": molecule_counts, "fold_spectra": row_counts,
        },
        "assignment_digest": assignment_digest(assignment_map),
    }
    # Publication is exclusive: track only artifacts linked by this invocation
    # so a validation/fault-injection failure cannot delete another writer's
    # cache. TokenDataEngine may have created harmless empty scaffolding first.
    from .split_manifest import read_and_validate as validate_staged_manifest
    published_parquets: list[Path] = []
    manifest_published = False
    split_dir_created = False
    try:
        if split_dir.exists() and not _is_harmless_directory_structure(split_dir):
            raise FileExistsError(
                f"Refusing to publish BitBirch split {split_dir}: existing cache artifacts "
                "must be reused only after manifest validation or removed explicitly."
            )
        publish_split_manifest(payload, stage_dir)
        validate_staged_manifest(stage_dir, expected_config=payload["splitting_config"])
        (stage_dir / "split_manifest.json").unlink()
        try:
            split_dir.mkdir(parents=True, exist_ok=False)
            split_dir_created = True
        except FileExistsError:
            # The directory may be harmless scaffolding created by the data
            # engine. Recheck immediately before linking staged files so a
            # concurrent writer cannot turn it into an overwrite target.
            if not _is_harmless_directory_structure(split_dir):
                raise FileExistsError(
                    f"Concurrent writer created cache artifacts in BitBirch split {split_dir}; "
                    "refusing to overwrite them."
                )
        for sid in (0, 1, 2):
            # Hard-link then unlink, rather than os.replace: this publishes each
            # parquet without ever overwriting a file created concurrently.
            destination = split_dir / paths[sid].name
            try:
                os.link(stage_dir / paths[sid].name, destination)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"Concurrent writer created {destination}; refusing to overwrite it."
                ) from exc
            published_parquets.append(destination)
            (stage_dir / paths[sid].name).unlink()
        # Recheck the publication lock before the manifest becomes visible.
        if (
            sorted(path.name for path in split_dir.glob("*_base.parquet"))
            != ["test_base.parquet", "train_base.parquet", "val_base.parquet"]
            or (split_dir / "split_manifest.json").exists()
            or not _is_harmless_directory_structure(
                split_dir,
                allowed_files={"train_base.parquet", "val_base.parquet", "test_base.parquet"},
            )
        ):
            raise FileExistsError(
                f"BitBirch split publication changed concurrently at {split_dir}; manifest was not published."
            )
        publish_split_manifest(payload, split_dir)
        manifest_published = True
        validate_staged_manifest(split_dir, expected_config=payload["splitting_config"])
    except BaseException:
        # The manifest is published last. If its validation fails, remove only
        # the manifest and parquet links made above by this invocation.
        if manifest_published:
            try:
                (split_dir / "split_manifest.json").unlink()
            except FileNotFoundError:
                pass
        for artifact in published_parquets:
            try:
                artifact.unlink()
            except FileNotFoundError:
                pass
        if split_dir_created:
            try:
                split_dir.rmdir()
            except OSError:
                # A concurrent writer may have populated this directory; never
                # recursively remove it as part of our cleanup.
                pass
        raise
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return BitBirchSplitSinkResult(
        split_dir / "train_base.parquet", split_dir / "val_base.parquet", split_dir / "test_base.parquet", row_counts[0], row_counts[1], row_counts[2],
        molecule_counts[0], molecule_counts[1], molecule_counts[2],
        int(controls["spectrum_count"].sum()), controls.height,
    )


def _resolve_ood_pairs(
    ood_class_pairs: list,
) -> tuple[list[int], list[int], list[tuple]]:
    """
    Resolve OOD class pairs from config (class names) to class indices.

    Same-role repetition is allowed (a class may appear as A in any number of
    pairs, and likewise for B).  Cross-role membership — the same class as both
    A and B, including ``A == B`` within a single pair — is rejected.

    Args:
        ood_class_pairs: List of [trainval_class_name, test_class_name] pairs.

    Returns:
        ood_trainval_indices: sorted *unique* class indices for `a` classes.
        ood_test_indices: sorted *unique* class indices for `b` classes.
        ood_pair_specs: list of (a_idx, b_idx, a_name, b_name) tuples,
          preserving every configured pair occurrence in exact input order
          (may contain repeated entries for duplicate directed pairs).

    Raises:
        ValueError: on invalid class names, cross-role membership,
          or same-pair A == B.
    """
    ood_trainval_indices: list[int] = []
    ood_test_indices: list[int] = []
    ood_pair_specs: list[tuple] = []
    # Maps from class name to first pair index where it was seen in each role.
    seen_a: dict[str, int] = {}
    seen_b: dict[str, int] = {}

    for i, pair in enumerate(ood_class_pairs):
        if len(pair) != 2:
            raise ValueError(
                f"ood_class_pairs[{i}]: expected [trainval_class, test_class] "
                f"pair of length 2, got {pair!r} (length {len(pair)})."
            )
        a_name, b_name = pair

        for j, name in enumerate((a_name, b_name)):
            if name not in FLAT_CLASSES:
                raise ValueError(
                    f"ood_class_pairs: class name {name!r} at pair index {i} "
                    f"position {j} is not in FLAT_CLASSES "
                    f"({len(FLAT_CLASSES)} classes). "
                    f"Valid names: {FLAT_CLASSES}."
                )

        # Reject A == B in the same pair
        if a_name == b_name:
            raise ValueError(
                f"ood_class_pairs[{i}]: class {a_name!r} appears as both "
                f"trainval and test in the same pair {pair!r}. "
                f"A class cannot be in both roles."
            )

        # Reject cross-role: a_name was previously a B class
        if a_name in seen_b:
            prev_idx = seen_b[a_name]
            raise ValueError(
                f"ood_class_pairs: class {a_name!r} at pair index {i} "
                f"position 0 (A) was previously used as a B class "
                f"at pair index {prev_idx}. "
                f"A class cannot be in both roles. Current pair: {pair!r}."
            )

        # Reject cross-role: b_name was previously an A class
        if b_name in seen_a:
            prev_idx = seen_a[b_name]
            raise ValueError(
                f"ood_class_pairs: class {b_name!r} at pair index {i} "
                f"position 1 (B) was previously used as an A class "
                f"at pair index {prev_idx}. "
                f"A class cannot be in both roles. Current pair: {pair!r}."
            )

        # Track role membership (allow same-role repetition)
        if a_name not in seen_a:
            seen_a[a_name] = i
        if b_name not in seen_b:
            seen_b[b_name] = i

        a_idx = FLAT_CLASSES.index(a_name)
        b_idx = FLAT_CLASSES.index(b_name)
        ood_trainval_indices.append(a_idx)
        ood_test_indices.append(b_idx)
        ood_pair_specs.append((a_idx, b_idx, a_name, b_name))

    return sorted(set(ood_trainval_indices)), sorted(set(ood_test_indices)), ood_pair_specs


@log_function
def split_by_bitbirch_ood(
    frame: pl.DataFrame,
    column: str = "base_inchikey",
    test_fraction: float = 0.1,
    validate_fraction: float = 0.1,
    positive_column: str = "universal_all_classes",
    random_seed: int = 42,
    bitbirch_threshold: float = 0.3,
    bitbirch_fp_kind: str = "ecfp4",
    bitbirch_fp_size: int = 2048,
    bitbirch_branching_factor: int = 50,
    bitbirch_tolerance: float = 0.8,
    ood_class_pairs: Optional[List[List[str]]] = None,
) -> tuple[pl.DataFrame, Optional[pl.DataFrame], pl.DataFrame]:
    """
    OOD (Out-of-Distribution) split with random positive-class assignment
    and BitBirch clustering for negatives.

    Splits molecules so that entire chemical classes are held out as test
    (OOD) sets while training on the remaining classes.  Each element of
    *ood_class_pairs* is a pair ``[trainval_class, test_class]`` — molecules
    whose primary class is *trainval_class* go to train/val, while molecules
    whose primary class is *test_class* go entirely to test.

    Molecules whose primary class is *trainval_class* but also contain a
    substructure from the paired *test_class* are **reassigned** to the test
    split (multi-positive guarding).

    Remaining positive classes are assigned randomly, while the negative
    class is split with BitBirch, using the global *test_fraction* and
    *validate_fraction*.

    .. note::
       The holdout is based on each molecule's **primary class** (first
       positive bit in FLAT_CLASSES order).  A molecule whose *primary*
       class is a configured ``B`` class is guaranteed to be in test.
       A molecule whose primary class is a configured ``A`` class is
       guaranteed to be in train/validation (unless it is also positive
       for any ``B`` class — see multi-positive reassignment above).
       A molecule whose primary class is unrelated to any OOD pair is
       **not** guaranteed to be held out of train/validation even if a
       non-primary label bit is positive for a ``B`` class; it follows
       the remaining-class split (random for positives, BitBirch for
       negatives).

    Parameters
    ----------
    frame :
        Input DataFrame.  Must contain *column*, *positive_column*, and
        ``smiles``.
    column :
        Grouping key (defaults to ``base_inchikey``).
    test_fraction, validate_fraction :
        Target fractions for the "remaining" subset.
    positive_column :
        Column of binary class vectors (e.g. ``universal_all_classes``).
    random_seed :
        Random seed.
    bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size :
        BitBirch fingerprint parameters.
    bitbirch_branching_factor, bitbirch_tolerance :
        BitBirch tree parameters.
    ood_class_pairs :
        List of [trainval_class_name, test_class_name] pairs.  Class names
        must be in ``FLAT_CLASSES``.

    Returns
    -------
    (train_df, val_df_or_None, test_df)
    """
    # -------------------------------------------------------------------------
    # Phase A — Validation & OOD pair resolution
    # -------------------------------------------------------------------------
    required = {column, positive_column, "smiles"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"split_by_bitbirch_ood: required column(s) {missing} "
            f"missing from input. Available: {sorted(frame.columns)}"
        )

    if frame.height == 0:
        if validate_fraction <= 0:
            return pl.DataFrame(), None, pl.DataFrame()
        return pl.DataFrame(), pl.DataFrame(), pl.DataFrame()

    _validate_bitbirch_params(
        bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size,
        bitbirch_branching_factor, bitbirch_tolerance,
    )

    if ood_class_pairs is None or len(ood_class_pairs) == 0:
        raise ValueError(
            f"split_by_bitbirch_ood: ood_class_pairs must be a non-empty "
            f"list of [trainval_class, test_class] pairs, "
            f"got {ood_class_pairs!r}."
        )

    ood_trainval_indices, ood_test_indices, ood_pair_specs = (
        _resolve_ood_pairs(ood_class_pairs)
    )

    pl.set_random_seed(random_seed)
    rnd = random.Random(random_seed)

    # -------------------------------------------------------------------------
    # Phase B — Group & classify (same logic as split_by_bitbirch_stratified)
    # -------------------------------------------------------------------------
    groups_raw = list(frame.group_by(column).__iter__())
    groups_raw.sort(key=lambda x: str(x[0]))

    # subset_key: int (class index) or None (negative)
    subsets: Dict[object, List[tuple]] = {}
    group_smiles: Dict[object, str] = {}

    for key, grp in groups_raw:
        scalar_key = key[0] if isinstance(key, tuple) else key
        primary_class = _group_primary_class(grp[positive_column])
        subsets.setdefault(primary_class, []).append((scalar_key, grp))

        # All subsets validate a representative SMILES before assignment;
        # only negatives subsequently use it to generate fingerprints.
        smiles_list = [s for s in grp["smiles"].to_list() if s is not None]
        if not smiles_list:
            raise ValueError(
                f"split_by_bitbirch_ood: group {scalar_key!r} has no "
                f"non-null SMILES. Cannot validate the split input."
            )
        group_smiles[scalar_key] = sorted(smiles_list)[0]

    print(f"[split_by_bitbirch_ood] {len(groups_raw)} groups in "
          f"{len(subsets)} subsets (classes + negatives).")

    # -------------------------------------------------------------------------
    # Phase C — Classify subsets into roles
    # -------------------------------------------------------------------------
    # C.1 — Initial role assignment
    subset_roles: Dict[object, str] = {}  # subset_key -> role string
    ood_trainval_keys: set = set(ood_trainval_indices)
    ood_test_keys: set = set(ood_test_indices)

    for subset_key in subsets:
        if subset_key is not None and subset_key in ood_test_keys:
            subset_roles[subset_key] = "ood_test"
        elif subset_key is not None and subset_key in ood_trainval_keys:
            subset_roles[subset_key] = "ood_trainval"
        else:
            subset_roles[subset_key] = "remaining"

    # C.2 — Multi-positive reassignment: if a molecule is positive for
    #       both class A (train+val) and class B (test), put the overlap
    #       with class B (test).  This ensures no B-positive molecule leaks
    #       into training, keeping the OOD experiment clean.  These
    #       molecules are excluded from OOD scoring (ood_is_pure=False)
    #       because they're trivially positive for A.
    reassigned_count = 0
    for a_idx in ood_trainval_indices:
        if a_idx not in subsets:
            continue
        group_list = subsets[a_idx]
        kept_groups = []
        for key, grp_df in group_list:
            # OR all class vectors in this group
            # Determine vector length from the first non-null annotation
            # (using FLAT_CLASSES length would fail when data uses a subset)
            vec_len = None
            for ann in grp_df[positive_column]:
                if ann is not None:
                    vec_len = len(np.array(ann, dtype=np.float32))
                    break
            if vec_len is None:
                raise ValueError(
                    f"split_by_bitbirch_ood: group {key!r} has no non-null "
                    f"annotations in column {positive_column!r}."
                )
            or_vector = np.zeros(vec_len, dtype=np.float32)
            for ann in grp_df[positive_column]:
                if ann is not None:
                    arr = np.array(ann, dtype=np.float32)
                    or_vector = np.maximum(or_vector, arr)

            # Check if any ood_test bit is positive
            matched_b_idx = None
            for b_idx in ood_test_indices:
                if or_vector[b_idx] > 0.5:
                    matched_b_idx = b_idx
                    break

            if matched_b_idx is not None:
                # Move group to the corresponding ood_test subset
                subsets.setdefault(matched_b_idx, []).append((key, grp_df))
                subset_roles[matched_b_idx] = "ood_test"
                reassigned_count += 1
            else:
                kept_groups.append((key, grp_df))

        if kept_groups:
            subsets[a_idx] = kept_groups
        else:
            del subsets[a_idx]
            del subset_roles[a_idx]

    if reassigned_count > 0:
        print(f"[split_by_bitbirch_ood] Reassigned {reassigned_count} "
              f"multi-positive groups from ood_trainval to ood_test.")

    # VALIDATION: each OOD class must have a non-empty subset
    for a_idx in ood_trainval_indices:
        if a_idx not in subsets:
            a_name = FLAT_CLASSES[a_idx]
            raise ValueError(
                f"split_by_bitbirch_ood: OOD trainval class {a_name!r} "
                f"(index {a_idx}) has no molecules after multi-positive "
                f"reassignment."
            )
    for b_idx in ood_test_indices:
        if b_idx not in subsets:
            b_name = FLAT_CLASSES[b_idx]
            raise ValueError(
                f"split_by_bitbirch_ood: OOD test class {b_name!r} "
                f"(index {b_idx}) has no molecules. "
                f"Check that ood_class_pairs references valid classes "
                f"present in the data."
            )

    # Warn if any OOD-trainval class has very few molecules
    for a_idx in ood_trainval_indices:
        if a_idx in subsets:
            total_mols = len(subsets[a_idx])
            if total_mols <= 5:
                a_name = FLAT_CLASSES[a_idx]
                print(f"[split_by_bitbirch_ood] WARNING: OOD trainval class "
                      f"{a_name!r} (index {a_idx}) only has {total_mols} "
                      f"molecules — split quality may be poor.")

    # Build a mapping from ood_test index to class name for logging
    ood_test_names = {b_idx: b_name for (_, b_idx, _, b_name) in ood_pair_specs}
    ood_trainval_names = {a_idx: a_name for (a_idx, _, a_name, _) in ood_pair_specs}

    # -------------------------------------------------------------------------
    # Phase D — Process each subset by role
    # -------------------------------------------------------------------------
    train_pieces, val_pieces, test_pieces = [], [], []

    for subset_key, group_list in subsets.items():
        role = subset_roles[subset_key]
        label = f"class_{subset_key}" if subset_key is not None else "negative"

        spectra_counts = np.array(
            [g.height for _, g in group_list], dtype=np.int64
        )
        M = len(group_list)

        if role == "ood_test":
            # All molecules go to test — no random or BitBirch split needed.
            b_name = ood_test_names.get(
                subset_key,
                (subset_key if subset_key is not None else "?")
            )
            split_ids = np.full(M, 2, dtype=np.int32)  # all test
            n_spectra = int(spectra_counts.sum())
            print(f"  [ood_test:{b_name}] M={M} molecules "
                  f"\u2192 all test ({n_spectra} spectra)")

        elif role == "ood_trainval":
            a_name = ood_trainval_names.get(
                subset_key,
                (subset_key if subset_key is not None else "?")
            )
            if M <= 2:
                split_ids = _random_assign(
                    M, 0.0, validate_fraction, rnd,
                )
            else:
                split_ids = _cluster_and_assign_subset(
                    subset_key, group_list, group_smiles, spectra_counts,
                    0.0, validate_fraction,
                    bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size,
                    bitbirch_branching_factor, bitbirch_tolerance, rnd,
                )
            n_train = int(sum(spectra_counts[i] for i in range(M)
                              if split_ids[i] == 0))
            n_val = int(sum(spectra_counts[i] for i in range(M)
                            if split_ids[i] == 1))
            print(f"  [ood_trainval:{a_name}] M={M} molecules, "
                  f"train={n_train} val={n_val} test=0 spectra")

        else:  # role == "remaining" (random positives, BitBirch negatives)
            if M <= 2:
                split_ids = _random_assign(
                    M, test_fraction, validate_fraction, rnd,
                )
            else:
                split_ids = _cluster_and_assign_subset(
                    subset_key, group_list, group_smiles, spectra_counts,
                    test_fraction, validate_fraction,
                    bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size,
                    bitbirch_branching_factor, bitbirch_tolerance, rnd,
                )
            n_train = int(sum(spectra_counts[i] for i in range(M)
                              if split_ids[i] == 0))
            n_val = int(sum(spectra_counts[i] for i in range(M)
                            if split_ids[i] == 1))
            n_test = int(sum(spectra_counts[i] for i in range(M)
                             if split_ids[i] == 2))
            print(f"  [remaining:{label}] M={M} molecules, "
                  f"train={n_train} val={n_val} test={n_test} spectra")

        # Map split assignment back to group DataFrames
        for (k, grp_df), sid in zip(group_list, split_ids):
            if sid == 0:
                train_pieces.append(grp_df)
            elif sid == 1:
                val_pieces.append(grp_df)
            else:
                test_pieces.append(grp_df)

    # -------------------------------------------------------------------------
    # Phase E — Concatenate
    # -------------------------------------------------------------------------
    train_df = _safe_concat(train_pieces)
    test_df = _safe_concat(test_pieces)

    if validate_fraction > 0 and val_pieces:
        val_df = _safe_concat(val_pieces)
    else:
        val_df = None

    # --- Final summary ---
    val_rows = val_df.height if val_df is not None else 0
    print(f"[split_by_bitbirch_ood] Final: train={train_df.height}, "
          f"val={val_rows}, test={test_df.height} "
          f"(input={frame.height}, "
          f"output={train_df.height + val_rows + test_df.height})")

    return train_df, val_df, test_df
