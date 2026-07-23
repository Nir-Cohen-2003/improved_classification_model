"""
Schema definitions for data files in the spectral library pipeline.

These schemas define the expected columns and their types for validation.
"""

import polars as pl
from src.data.mol_annotation import FLAT_CLASSES, EMBEDDING_DIMS


def is_numeric_type(dtype) -> bool:
    """Check if a Polars dtype is numeric but not Boolean."""
    return dtype == pl.Null or (dtype != pl.Boolean and dtype.is_numeric())


def validate_precursor_mz(df: pl.DataFrame, file_path: str = "") -> list[str]:
    """Return diagnostics for the required finite, positive precursor m/z input."""
    prefix = f"{file_path}: " if file_path else ""
    if "precursor_mz" not in df.columns:
        return [f"{prefix}Missing required precursor_mz column; available columns={df.columns}"]
    dtype = df.schema["precursor_mz"]
    if dtype == pl.Boolean or not dtype.is_numeric():
        return [f"{prefix}Column 'precursor_mz' must be numeric and non-Boolean; got {dtype}."]
    valid = (
        pl.col("precursor_mz").is_not_null()
        & pl.col("precursor_mz").cast(pl.Float64).is_finite()
        & (pl.col("precursor_mz") > 0)
    )
    invalid = df.filter(~pl.coalesce([valid, pl.lit(False)]))
    if invalid.height:
        sample_columns = [c for c in ("spectrum_id", "mol_label", "precursor_mz") if c in df.columns]
        return [
            f"{prefix}precursor_mz must be finite and positive; invalid_rows={invalid.height}, "
            f"sample={invalid.select(sample_columns).head(5).to_dicts()}"
        ]
    return []


def get_base_dtype(dtype):
    """Get the base dtype without shape information for comparison."""
    dtype_str = str(dtype)
    if "Array(" in dtype_str:
        # Extract inner type from Array(inner_type, shape=(...))
        # e.g., Array(Int32, shape=(7,)) -> Int32
        start = dtype_str.find("(") + 1
        end = dtype_str.find(",")
        return dtype_str[start:end]
    elif "List(" in dtype_str:
        # Extract inner type from List(inner_type)
        start = dtype_str.find("(") + 1
        end = dtype_str.rfind(")")
        return dtype_str[start:end]
    return dtype_str


# Required columns that must exist in all data files (full_dataset and splits)
# Using actual types from the data source
REQUIRED_BASE_COLUMNS = {
    "spectrum_id": pl.UInt32,
    "smiles": pl.Utf8,
    "base_inchikey": pl.Utf8,
    "mol_label": pl.UInt32,
    # Formula arrays are integers (atom counts)
    "precursor_formula_array": pl.Array(pl.Int32, shape=(12,)),  # Shape depends on formula_length config
    "DBE": pl.Float64,  # From source data
    "precursor_mz": pl.Float64,  # From source data
    "collision_energy_NCE": pl.Float64,  # From source data
    "ion_mode": pl.Utf8,
    "instrument_type": pl.Utf8,
    "precursor_type": pl.Utf8,
    "cleaned_normalized_intensity": pl.List(pl.Float64),  # From source data
    "cleaned_fragment_formulas": pl.List(pl.Array(pl.Int64, shape=(12,))),  # From source data
    "num_clean_peaks": pl.UInt32,
}

# Columns that must be numeric (accept any Int/Float variant)
NUMERIC_COLUMNS = {
    "DBE",
    "precursor_mz",
    "collision_energy_NCE",
}

# Columns with array/list inner types that must be numeric
NUMERIC_ARRAY_COLUMNS = {
    "precursor_formula_array",
    "cleaned_normalized_intensity",
    "cleaned_fragment_formulas",
}


def get_annotation_column_schema(annotation_type: str, n_classes: int = len(FLAT_CLASSES), n_bits: int = 2048, embedding_dim: int = 0) -> dict:
    """
    Get the schema for the annotation column based on annotation type.
    
    Args:
        annotation_type: One of "fingerprint", "all_classes", "class_<name>", or a known embedding model name
        n_classes: Number of classes for "all_classes" mode (default len(FLAT_CLASSES))
        n_bits: Number of bits for "fingerprint" mode (default 2048)
        embedding_dim: Dimension for embedding annotation types (default 0, auto-resolved if possible)
    
    Returns:
        Dictionary mapping column name to dtype
    """
    if annotation_type == "fingerprint":
        return {"mol_annotation_fingerprint": pl.Array(pl.Int8, shape=(n_bits,))}
    elif annotation_type == "all_classes":
        return {"mol_annotation_all_classes": pl.Array(pl.Float32, shape=(n_classes,))}
    elif annotation_type.startswith("class_"):
        return {f"mol_annotation_{annotation_type}": pl.Array(pl.Float32, shape=(2,))}
    elif annotation_type == "class":
        # Legacy class mode (defaults to single class)
        return {"mol_annotation_class": pl.Array(pl.Float32, shape=(2,))}
    elif annotation_type in EMBEDDING_DIMS:
        dim = EMBEDDING_DIMS[annotation_type]
        return {f"mol_annotation_embedding_{annotation_type}": pl.Array(pl.Float32, shape=(dim,))}
    else:
        # Fallback: try to extract model name from legacy "embedding_" prefix for backward compatibility
        if annotation_type.startswith("embedding_"):
            model_name = annotation_type[len("embedding_"):]
            dim = EMBEDDING_DIMS.get(model_name, embedding_dim)
            if dim == 0:
                raise ValueError(
                    f"Cannot determine embedding dimension for annotation_type='{annotation_type}'. "
                    f"Unknown model '{model_name}'. Known models: {list(EMBEDDING_DIMS.keys())}"
                )
            return {f"mol_annotation_embedding_{model_name}": pl.Array(pl.Float32, shape=(dim,))}
        raise ValueError(f"Unknown annotation_type: {annotation_type}")


def get_full_dataset_schema(annotation_type: str, formula_length: int = 12, **kwargs) -> dict:
    """
    Get the minimal schema for target full_dataset.parquet.
    
    Args:
        annotation_type: The annotation type being used
        formula_length: Length of formula arrays (default 12)
        **kwargs: Additional arguments for annotation column (n_classes, n_bits)
    
    Returns:
        Dictionary mapping column names to dtypes
    """
    # Full dataset in target dir is just a concatenation of splits, so it has same columns
    schema = {"spectrum_id": pl.UInt32}
    annotation_schema = get_annotation_column_schema(annotation_type, **kwargs)
    schema.update(annotation_schema)
    
    if annotation_type in ("class", "all_classes") or annotation_type.startswith("class_"):
        ann_col = list(annotation_schema.keys())[0]
        schema["possible_targets"] = annotation_schema[ann_col]
        
    return schema


def get_split_schema(annotation_type: str, formula_length: int = 12, **kwargs) -> dict:
    """
    Get the minimal schema for target split parquet files (train.parquet, val.parquet, test.parquet).
    
    Split files now only contain spectrum_id and the requested annotations, plus possible_targets.
    
    Args:
        annotation_type: The primary annotation type being used
        formula_length: Length of formula arrays (default 12)
        **kwargs: Additional arguments for annotation column (n_classes, n_bits)
    
    Returns:
        Dictionary mapping column names to dtypes
    """
    schema = {"spectrum_id": pl.UInt32}
    
    # Add primary annotation column
    annotation_schema = get_annotation_column_schema(annotation_type, **kwargs)
    schema.update(annotation_schema)
    
    # Add possible_targets column (present in splits when using class/all_classes)
    if annotation_type in ("class", "all_classes") or annotation_type.startswith("class_"):
        # possible_targets has same shape as annotation
        ann_col = list(annotation_schema.keys())[0]
        ann_dtype = annotation_schema[ann_col]
        schema["possible_targets"] = ann_dtype
    
    return schema


def _get_inner_type(dtype_str: str) -> str:
    """Extract the innermost type from a complex type string."""
    # For Array(Int32, shape=(7,)) -> Int32
    # For List(Array(Int64, shape=(7,))) -> Int64
    # For List(Float64) -> Float64
    
    # Keep extracting inner type until we get to a simple type
    while "Array(" in dtype_str or "List(" in dtype_str:
        if "Array(" in dtype_str:
            # Find the opening paren after "Array"
            start = dtype_str.find("Array(") + len("Array(")
            # Find the comma that separates type from shape
            if ", shape=" in dtype_str:
                end = dtype_str.find(", shape=", start)
            else:
                # Count parentheses to find matching close
                count = 1
                end = start
                while count > 0 and end < len(dtype_str):
                    if dtype_str[end] == '(':
                        count += 1
                    elif dtype_str[end] == ')':
                        count -= 1
                    end += 1
                end -= 1  # Adjust to position of the closing paren
            dtype_str = dtype_str[start:end].strip()
        elif "List(" in dtype_str:
            start = dtype_str.find("List(") + len("List(")
            # For List(Array(...)) we need to find the matching close paren
            if "Array(" in dtype_str[start:]:
                # Find the end of the Array inside
                count = 1
                end = start
                while count > 0 and end < len(dtype_str):
                    if dtype_str[end] == '(':
                        count += 1
                    elif dtype_str[end] == ')':
                        count -= 1
                    end += 1
                end -= 1  # Position of closing paren
                # We want to keep the Array(...) part for next iteration
                dtype_str = dtype_str[start:end].strip()
            else:
                # Simple List(Type) - get the content
                end = len(dtype_str) - 1  # Remove trailing )
                dtype_str = dtype_str[start:end].strip()
    
    return dtype_str


def _check_type_compatible(actual_dtype, expected_dtype, col_name: str) -> tuple[bool, str]:
    """
    Check if actual dtype is compatible with expected dtype.
    
    Returns:
        (is_compatible, error_message_if_not)
    """
    actual_str = str(actual_dtype)
    expected_str = str(expected_dtype)
    
    # For numeric columns, accept any numeric type
    if col_name in NUMERIC_COLUMNS:
        if not is_numeric_type(actual_dtype):
            return False, f"expected numeric type, got {actual_dtype}"
        return True, ""
    
    # For array/list columns with numeric content, check inner type is numeric
    if col_name in NUMERIC_ARRAY_COLUMNS:
        actual_inner = _get_inner_type(actual_str)
        if is_numeric_type(actual_inner):
            # Also check shape matches for arrays
            if "shape=" in expected_str and "shape=" in actual_str:
                expected_shape_start = expected_str.find("shape=")
                actual_shape_start = actual_str.find("shape=")
                if expected_shape_start != -1 and actual_shape_start != -1:
                    expected_shape = expected_str[expected_shape_start:expected_str.find(")", expected_shape_start)+1]
                    actual_shape = actual_str[actual_shape_start:actual_str.find(")", actual_shape_start)+1]
                    if expected_shape != actual_shape:
                        return False, f"shape mismatch: expected {expected_shape}, got {actual_shape}"
            return True, ""
        return False, f"expected numeric array type, got {actual_dtype}"
    
    # For complex types (Array, List), check structure matches
    if "Array(" in expected_str and "Array(" in actual_str:
        # Extract and compare shapes
        expected_shape_start = expected_str.find("shape=")
        actual_shape_start = actual_str.find("shape=")
        if expected_shape_start != -1 and actual_shape_start != -1:
            expected_shape = expected_str[expected_shape_start:expected_str.find(")", expected_shape_start)+1]
            actual_shape = actual_str[actual_shape_start:actual_str.find(")", actual_shape_start)+1]
            if expected_shape != actual_shape:
                return False, f"shape mismatch: expected {expected_shape}, got {actual_shape}"
        
        # For non-numeric arrays, require exact match
        if actual_str != expected_str:
            return False, f"expected {expected_dtype}, got {actual_dtype}"
        return True, ""
    
    # For List types, check inner type compatibility
    if "List(" in expected_str and "List(" in actual_str:
        if actual_str != expected_str:
            return False, f"expected {expected_dtype}, got {actual_dtype}"
        return True, ""
    
    # For simple types, require exact match
    if actual_str != expected_str:
        return False, f"expected {expected_dtype}, got {actual_dtype}"
    return True, ""


def validate_schema(df: pl.DataFrame, expected_schema: dict, file_path: str = "") -> list:
    """
    Validate a DataFrame against an expected schema.
    
    Args:
        df: The DataFrame to validate
        expected_schema: Dictionary of column names to expected dtypes
        file_path: Path to file (for error messages)
    
    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []
    prefix = f"{file_path}: " if file_path else ""
    
    # Check for missing columns
    expected_cols = set(expected_schema.keys())
    actual_cols = set(df.columns)
    
    missing = expected_cols - actual_cols
    if missing:
        errors.append(f"{prefix}Missing required columns: {sorted(missing)}")
    
    # Check column types (only for columns that exist)
    for col_name, expected_dtype in expected_schema.items():
        if col_name in df.columns:
            actual_dtype = df.schema[col_name]
            is_compatible, error_msg = _check_type_compatible(actual_dtype, expected_dtype, col_name)
            if not is_compatible:
                errors.append(f"{prefix}Column '{col_name}' type mismatch: {error_msg}")
    
    return errors


def validate_dataframe(df: pl.DataFrame, annotation_type: str, formula_length: int = 12, 
                       file_path: str = "", is_split: bool = False) -> list:
    """
    Convenience function to validate a DataFrame with the appropriate schema.
    
    Args:
        df: DataFrame to validate
        annotation_type: The annotation type (fingerprint, all_classes, class_X)
        formula_length: Length of formula arrays
        file_path: Path for error messages
        is_split: Whether this is a split file (includes possible_targets)
    
    Returns:
        List of validation errors (empty if valid)
    """
    if is_split:
        schema = get_split_schema(annotation_type, formula_length)
    else:
        schema = get_full_dataset_schema(annotation_type, formula_length)
    
    return validate_schema(df, schema, file_path)
