import polars as pl
import numpy as np
import random
from typing import Optional, Iterable, Set, Literal, List, Dict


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


def split_by_given_column_balanced_positives(
    frame: pl.DataFrame,
    column: str = 'base_inchikey',
    test_fraction: float = 0.1,
    validate_fraction: float = 0.1,
    positive_column: str = 'mol_annotation',
    positive_index: int = 0,
    random_seed: int = 42,
    splitting_method: Literal["random", "mces"] = "random"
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
    if splitting_method == "mces":
        raise NotImplementedError("MCES splitting is not implemented yet.")
    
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
