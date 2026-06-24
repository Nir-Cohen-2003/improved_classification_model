import polars as pl
import numpy as np

def fragments_like_amphetamine(annotated_chromatogram: pl.DataFrame) -> pl.DataFrame:
    """
    Check if a given spectrum passed some heuristic fragmentation rules for
    amphetamine-like compounds.
    """
    return annotated_chromatogram.filter(
        pl.struct(["precursor_formula_array", "cleaned_fragment_formulas"]).map_batches(
            function=lambda x: _fragments_like_amphetamine_batch(
                x.struct.field("precursor_formula_array").to_numpy(),
                x.struct.field("cleaned_fragment_formulas").to_numpy(),
            ),
            return_dtype=pl.Boolean,
        )
    )


# Mapping of class names to their fragmentation rule functions
FRAGMENTATION_RULES = {
    "amphetamine": fragments_like_amphetamine,
}


def apply_fragmentation_rules(
    annotated_chromatogram: pl.DataFrame, target_classes: list[str]
) -> pl.DataFrame:
    """
    Apply fragmentation rules for the specified target classes.
    Only returns rows that pass at least one of the rules for the given classes.
    If a class has no rules, it's skipped for heuristic filtering.
    """
    if not target_classes:
        return pl.DataFrame(schema=annotated_chromatogram.schema)

    # Find which of our target classes actually have rules
    classes_with_rules = [c for c in target_classes if c in FRAGMENTATION_RULES]

    if not classes_with_rules:
        # If none of the requested classes have rules, we return an empty DF with correct schema
        # but the prompt says "for those with, apply and put it into the new file. 
        # if a class lacks fragmentation rules, don't have a column for it in the file with fragmentation rules."
        # This implies we only want results that passed SOME rule.
        return pl.DataFrame(schema=annotated_chromatogram.schema)

    results = []
    for cname in classes_with_rules:
        rule_func = FRAGMENTATION_RULES[cname]
        passed = rule_func(annotated_chromatogram)
        if not passed.is_empty():
            # Add a column indicating which class it passed for, if useful, 
            # but the main requirement is "one column per class" in the main results.
            # For the heuristic file, we'll just return the union of all that passed.
            results.append(passed)

    if not results:
        return pl.DataFrame(schema=annotated_chromatogram.schema)

    # Return unique rows that passed any of the rules
    return pl.concat(results).unique(subset=["spectrum_id"])


def _fragments_like_amphetamine_batch(
precursor_formula_arrays, fragment_formulas_list) -> pl.Series:
    results = []
    for precursor_formula_array, fragment_formulas in zip(precursor_formula_arrays, fragment_formulas_list):
        result = _fragments_like_amphetamine_single(precursor_formula_array, fragment_formulas)
        results.append(result)
    return pl.Series(results)


def _fragments_like_amphetamine_single(precursor_formula_array, fragment_formulas) -> bool:
    """
    Decide whether any fragment matches the rule:
      - fragment has >5 C and >=1 N
      - neutral loss (precursor - fragment) has >=2 C and 0 N

    Why:
      - Use broadcasting for correctness and clarity.
      - Fail fast on unexpected shapes to avoid subtle downstream bugs.
      - Only return True when the rule is satisfied by at least one fragment.

    Assumptions:
      - precursor_formula_array is the reduced 7-element array: [H, C, N, O, P, S, Halogen_sum]
      - Element order: H=0, C=1, N=2.
    """
    precursor_formula_array = np.asarray(precursor_formula_array).ravel()
    fragment_formulas = np.asarray(fragment_formulas)


    # If there are no fragments, rule cannot be satisfied.
    if fragment_formulas.shape[0] == 0:
        return False

    # Element indices (H=0, C=1, N=2)
    C_idx = 1
    N_idx = 2

    # Use broadcasting: result shape (num_fragms, 7)
    neutral_losses = precursor_formula_array - fragment_formulas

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