import polars as pl
import numpy as np
import random
from typing import Optional, Iterable, Set, Literal, List, Dict

from .logging_utils import log_call, log_function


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

    # Drop rows with missing SMILES — mces_splitting cannot handle None values
    n_before = frame.height
    frame = frame.filter(pl.col("smiles").is_not_null())
    n_after = frame.height
    if n_after < n_before:
        print(
            f"[split_by_mces] Dropped {n_before - n_after} rows with missing 'smiles' "
            f"before MCES splitting."
        )
    if frame.height == 0:
        raise ValueError(
            f"MCES splitting: after filtering out null smiles, dataframe is empty. "
            f"Original height was {n_before}."
        )

    # Validate and standardize SMILES via parallel_rdkit MS-Ready conversion.
    # Sentinel values returned by msready_smiles_parallel:
    #   ""           -> invalid/unparseable SMILES
    #   "<INORGANIC>" -> inorganic molecule (no carbon)
    # Both must be dropped before mces_splitting.
    from parallel_rdkit import msready_smiles_parallel

    smiles_raw = frame["smiles"].to_list()
    with log_call(
        "parallel_rdkit.msready_smiles_parallel", n_smiles=len(smiles_raw)
    ):
        msready = msready_smiles_parallel(smiles_raw)

    valid_mask = [s not in ("", "<INORGANIC>") and s is not None for s in msready]
    n_invalid = len(msready) - sum(valid_mask)
    if n_invalid > 0:
        print(
            f"[split_by_mces] Dropped {n_invalid} rows with invalid/inorganic SMILES "
            f"(sentinel values: '', '<INORGANIC>', 'NOT FOUND', etc.)."
        )

    # Replace original SMILES with standardized MS-Ready versions
    frame = frame.with_columns(pl.Series("smiles", msready))
    frame = frame.filter(pl.Series(valid_mask))

    if frame.height == 0:
        raise ValueError(
            f"MCES splitting: after filtering out invalid/inorganic smiles, dataframe is empty. "
            f"Original height was {n_before}."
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
