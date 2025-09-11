import polars as pl
import numpy as np

def fragments_like_amphetamine(annotated_chromatogram) -> pl.DataFrame:
    """
    Check if a given spectrum passed some heuristic fragmentation rules for
    amphetamine-like compounds.
    The rule is this:
    we must have at least 1 fragment that has over 5 carbons and 1 nitrogen, but its neutral loss has at least 2 carbons and no nitrogen.

    Args:
        annotated_chromatogram (pl.DataFrame): The annotated chromatogram with formulas for all precursors and fragments to check.

    Returns:
        pl.DataFrame: DataFrame with fragmentation rules.
    """
    # Apply the fragmentation rules
    rules_passed = annotated_chromatogram.with_columns(
        fragments_like_amphetamine=pl.struct(
            ["Formula_array", "clean_spectrum_formula_array"]
        ).map_batches(
            function = lambda x: _fragments_like_amphetamine_batch(
               x.struct.field("Formula_array").to_numpy(), x.struct.field("clean_spectrum_formula_array").to_numpy()
            ),
            return_dtype=pl.Boolean,
        )
    ).filter(
        pl.col("fragments_like_amphetamine")  # keep only those that passed the rules
    )

    return rules_passed


def _fragments_like_amphetamine_batch(Formula_arrays, fragment_formulas_list) -> pl.Series:
    results = []
    for Formula_array, fragment_formulas in zip(Formula_arrays, fragment_formulas_list):
        result = _fragments_like_amphetamine_single(Formula_array, fragment_formulas)
        results.append(result)
    return pl.Series(results)


def _fragments_like_amphetamine_single(Formula_array, fragment_formulas) -> bool:
    """
    Decide whether any fragment matches the rule:
      - fragment has >5 C and >=1 N
      - neutral loss (precursor - fragment) has >=2 C and 0 N

    Why:
      - Use broadcasting for correctness and clarity.
      - Fail fast on unexpected shapes to avoid subtle downstream bugs.
      - Only return True when the rule is satisfied by at least one fragment.

    Assumptions:
      - Formula_array is length 6.
      - fragment_formulas is shape (num_fragms, 6).
      - Element order: index 0 = C (carbon), index 2 = N (nitrogen).
    """
    Formula_array = np.asarray(Formula_array).ravel()
    fragment_formulas = np.asarray(fragment_formulas)


    # If there are no fragments, rule cannot be satisfied.
    if fragment_formulas.shape[0] == 0:
        return False

    # Element indices (documented above): C at 0, N at 2
    C_idx = 0
    N_idx = 2

    # Use broadcasting: result shape (num_fragms, 6)
    neutral_losses = Formula_array - fragment_formulas

    # Build masks for the rule components
    frag_has_C_gt5 = fragment_formulas[:, C_idx] > 5
    frag_has_N_ge1 = fragment_formulas[:, N_idx] >= 1
    loss_has_C_ge2 = neutral_losses[:, C_idx] >= 2
    loss_has_no_N = neutral_losses[:, N_idx] == 0

    candidates = frag_has_C_gt5 & frag_has_N_ge1 & loss_has_C_ge2 & loss_has_no_N

    if np.any(candidates):
        # Print only matched neutral losses to aid debugging when rule triggers.
        # print("Matched neutral losses:", neutral_losses[candidates])
        return True

    return False