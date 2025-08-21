import polars as pl



def split_by_given_column(
    frame: pl.DataFrame, 
    column: str='base_inchikey', 
    test_fraction: float=0.1, 
    validate_fraction: float=0.1,
    sort_by_column: bool = False,
    smallest_groups_in_test: bool = False) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Splits a DataFrame or LazyFrame into training, validation, and test sets based on a given column. random splitting. dandom seed is always 42
    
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

    Example:
        if column is name, then the data is split by the name of the molecule- so the same molecule can't be in both the test and the train set.
        if column is formula, then the data is split by the formula of the molecule- so the isomers can't be in both the test and the train set.
        this means the fractions are not exact, but the data is column-property-disjoint.
    """
    pl.set_random_seed(42)
    if sort_by_column:
        frame = frame.sort(column,descending=True)
    groupes = frame.group_by(column).__iter__()
    test_data = []
    validate_data = []
    vaidation_spectra_count = 0
    train_data = []
    train_spectra_count = 0
    if smallest_groups_in_test:
        sorted_groupes = sorted(groupes, key=lambda x: x[1].height, reverse=True)
        groupes = sorted_groupes
        
    for size, group in groupes:

        if train_spectra_count < frame.height*(1-test_fraction-validate_fraction):
            train_data.append(group)
            train_spectra_count += group.height
        else:
            if vaidation_spectra_count < frame.height*validate_fraction:
                validate_data.append(group)
                vaidation_spectra_count += group.height
            else:
                test_data.append(group)

    
    test_data = pl.concat(test_data)
    if validate_data == []:
        validate_data = None
    else:
        validate_data = pl.concat(validate_data)
    train_data = pl.concat(train_data)


    return train_data, validate_data, test_data
