"""
Tests for graph construction correctness.

Test 1 (test_small_batch_graphs_by_hand):
    Builds graphs from a small set of hand-defined spectra using the single-process
    path (<=1000 spectra). Prints the resulting graphs so they can be verified by hand.

Test 2 (test_parallel_matches_sequential):
    Replicates the same small spectra set to >1000 entries to trigger the multi-process
    path, then verifies that every graph matches the single-process result exactly.

Both tests share the same spectra definitions via the `make_test_dataframe` helper.

Note: ``get_graphs`` returns plain dicts (not PyG ``Data`` objects). Dict keys
are: "x" (node features), "ei" (edge_index), "ea" (edge_attr or None),
"e" (energy), "sid" (spectrum_id), "m" (mass), "ml" (mol_label or None).
"""

import numpy as np
import polars as pl

from src.configs import FinetuneDataConfig
from src.data.graph_building.graph_builder import get_graphs

# ---------------------------------------------------------------------------
# Shared test spectra definitions
# ---------------------------------------------------------------------------

# formula_length = 7 means each fragment formula is [H, C, N, O, P, S, Halogen]
FORMULA_LENGTH = 7

# Each "spectrum" is a dict with hand-chosen values.
# Fragment formulas are designed so that edge relationships are easy to verify:
#
#   Spectrum A (3 fragments, mass=100):
#     frag0: [4, 2, 0, 1, 0, 0, 0]  (C2H4O)
#     frag1: [2, 1, 0, 1, 0, 0, 0]  (CH2O)
#     frag2: [2, 1, 0, 0, 0, 0, 0]  (CH2)
#
#     Expected undirected_tree edges (element-wise >= check):
#       frag0 - frag1: diff = [2,1,0,0,0,0,0]  all >= 0 => edge exists
#       frag0 - frag2: diff = [2,1,0,1,0,0,0]  all >= 0 => edge exists
#       frag1 - frag2: diff = [0,0,0,1,0,0,0]  all >= 0 => edge exists
#     So 3 pairs => 6 directed edges (both directions for each pair).
#
#   Spectrum B (2 fragments, mass=200):
#     frag0: [6, 3, 1, 0, 0, 0, 0]  (C3H6N)
#     frag1: [4, 2, 0, 0, 0, 0, 0]  (C2H4)
#
#     Expected undirected_tree edges:
#       frag0 - frag1: diff = [2,1,1,0,0,0,0]  all >= 0 => edge exists
#     So 1 pair => 2 directed edges.
#
#   Spectrum C (3 fragments, mass=150):
#     frag0: [3, 1, 0, 0, 0, 0, 0]
#     frag1: [0, 0, 1, 1, 0, 0, 0]
#     frag2: [1, 1, 0, 0, 0, 0, 0]
#
#     Expected undirected_tree edges:
#       frag0 - frag1: diff = [3,1,-1,-1,0,0,0]  mixed sign => no edge
#       frag0 - frag2: diff = [2,0,0,0,0,0,0]    all >= 0 => edge exists
#       frag1 - frag2: diff = [-1,-1,1,1,0,0,0]  mixed sign => no edge
#     So 1 pair => 2 directed edges.

SPECTRA = [
    {
        "spectrum_id": 1,
        "precursor_mass": 100.0,
        "Collision_energy_NCE": 30.0,
        "Ion_mode": "P",
        "formulas": [
            [4, 2, 0, 1, 0, 0, 0],
            [2, 1, 0, 1, 0, 0, 0],
            [2, 1, 0, 0, 0, 0, 0],
        ],
        "intensities": [1000.0, 500.0, 250.0],
        "dbe": [1.0, 1.0, 0.5],
        "mol_annotation": [1, 0, 0],  # dummy class label
        "mol_label": 0,
    },
    {
        "spectrum_id": 2,
        "precursor_mass": 200.0,
        "Collision_energy_NCE": 25.0,
        "Ion_mode": "P",
        "formulas": [[6, 3, 1, 0, 0, 0, 0], [4, 2, 0, 0, 0, 0, 0]],
        "intensities": [800.0, 400.0],
        "dbe": [2.0, 1.0],
        "mol_annotation": [0, 1, 0],
        "mol_label": 1,
    },
    {
        "spectrum_id": 3,
        "precursor_mass": 150.0,
        "Collision_energy_NCE": 35.0,
        "Ion_mode": "N",
        "formulas": [
            [3, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0],
        ],
        "intensities": [600.0, 300.0, 150.0],
        "dbe": [0.5, 1.5, 0.5],
        "mol_annotation": [0, 0, 1],
        "mol_label": 2,
    },
]


def make_test_dataframe(spectra: list[dict], n_repeats: int = 1) -> pl.DataFrame:
    """
    Build a Polars DataFrame from the hand-defined spectra dicts.

    If n_repeats > 1, the spectra are replicated with unique spectrum_ids,
    which is used to exceed the parallel threshold.
    """
    rows = []
    sid_counter = 0
    for rep in range(n_repeats):
        for spec in spectra:
            sid_counter += 1
            rows.append(
                {
                    "spectrum_id": sid_counter,
                    "precursor_mass": spec["precursor_mass"],
                    "Collision_energy_NCE": spec["Collision_energy_NCE"],
                    "Ion_mode": spec["Ion_mode"],
                    "clean_spectrum_formula_array": spec["formulas"],
                    "clean_spectrum_intensity": spec["intensities"],
                    "spectrum_DBE": spec["dbe"],
                    "num_clean_peaks": len(spec["formulas"]),
                    "mol_annotation": spec["mol_annotation"],
                    "mol_label": spec["mol_label"],
                }
            )
    return pl.DataFrame(rows)


def _graph_to_summary(g: dict) -> dict:
    """Convert a single graph dict (from get_graphs) into a serialisable summary."""
    edge_attr = g["ea"]
    return {
        "spectrum_id": int(g["sid"]),
        "num_nodes": int(g["x"].shape[0]),
        "num_edges": int(g["ei"].shape[1]),
        "x": g["x"].tolist(),
        "edge_index": g["ei"].tolist(),
        "edge_attr": edge_attr.tolist() if edge_attr is not None else [],
        "energy": float(g["e"]),
        "mass": float(g["m"]),
    }


def graphs_to_summary(graphs: list[dict]) -> list[dict]:
    """Convert a list of graph dicts into serialisable summaries for comparison."""
    return [_graph_to_summary(g) for g in graphs]


def print_graph_summary(summary: dict, label: str = "") -> None:
    """Pretty-print a single graph summary."""
    prefix = f"[{label}] " if label else ""
    print(f"\n{prefix}Spectrum ID: {summary['spectrum_id']}")
    print(f"  mass={summary['mass']:.4f}, energy={summary['energy']:.4f}")
    print(f"  num_nodes={summary['num_nodes']}, num_edges={summary['num_edges']}")
    print(f"  x (node features):")
    for node_idx, row in enumerate(summary["x"]):
        print(f"    node {node_idx}: {row}")
    print(f"  edge_index: {summary['edge_index']}")
    if summary["edge_attr"]:
        print(f"  edge_attr:")
        for edge_idx, attr in enumerate(summary["edge_attr"]):
            src = summary["edge_index"][0][edge_idx]
            dst = summary["edge_index"][1][edge_idx]
            print(f"    edge ({src}->{dst}): {attr}")


# ---------------------------------------------------------------------------
# Test 1: Small batch, hand-verifiable
# ---------------------------------------------------------------------------


def test_small_batch_graphs_by_hand():
    """
    Build graphs from the 3 hand-defined spectra using the single-process path.
    Print results for manual verification.
    """
    df = make_test_dataframe(SPECTRA, n_repeats=1)
    data_config = FinetuneDataConfig(
        formula_length=FORMULA_LENGTH,
        graph_type="undirected_tree",
        annotations_to_generate=["class"],
    )

    graphs = get_graphs(df, data_config, inference=False)

    print("\n" + "=" * 70)
    print("TEST 1: Small batch (single-process) — 3 hand-defined spectra")
    print("=" * 70)

    # get_graphs preserves the input row order (spectrum_id ascending),
    # so graphs are in the same order as SPECTRA: A (sid=1), B (sid=2),
    # C (sid=3).
    summaries = graphs_to_summary(graphs)
    for s in summaries:
        print_graph_summary(s, label="small")

    # --- Structural assertions ---
    assert len(graphs) == 3, f"Expected 3 graphs, got {len(graphs)}"

    # Input order: A (sid=1), B (sid=2), C (sid=3)
    g_a, g_b, g_c = graphs[0], graphs[1], graphs[2]

    # Spectrum A: 3 fragments, 6 edges (3 pairs, each bidirectional)
    assert g_a["x"].shape[0] == 3, (
        f"Spectrum A: expected 3 nodes, got {g_a['x'].shape[0]}"
    )
    assert g_a["ei"].shape[1] == 6, (
        f"Spectrum A: expected 6 edges, got {g_a['ei'].shape[1]}"
    )

    # Spectrum B: 2 fragments, 2 edges (1 pair, bidirectional)
    assert g_b["x"].shape[0] == 2, (
        f"Spectrum B: expected 2 nodes, got {g_b['x'].shape[0]}"
    )
    assert g_b["ei"].shape[1] == 2, (
        f"Spectrum B: expected 2 edges, got {g_b['ei'].shape[1]}"
    )

    # Spectrum C: 3 fragments, 2 edges (only frag0-frag2 pair)
    assert g_c["x"].shape[0] == 3, (
        f"Spectrum C: expected 3 nodes, got {g_c['x'].shape[0]}"
    )
    assert g_c["ei"].shape[1] == 2, (
        f"Spectrum C: expected 2 edges, got {g_c['ei'].shape[1]}"
    )

    # --- Edge attribute sign correctness (the bug we fixed) ---
    # For each pair of edges (i->j) and (j->i), the edge attrs should be negations.
    for g, name in [(g_a, "A"), (g_b, "B"), (g_c, "C")]:
        ei = g["ei"]  # (2, num_edges)
        ea = g["ea"]  # (num_edges, formula_length) or None
        if ea is None or ea.size == 0:
            continue
        for k in range(ei.shape[1]):
            src, dst = int(ei[0, k]), int(ei[1, k])
            # Find the reverse edge
            for m in range(ei.shape[1]):
                if int(ei[0, m]) == dst and int(ei[1, m]) == src:
                    forward_attr = ea[k]
                    reverse_attr = ea[m]
                    assert np.allclose(forward_attr, -reverse_attr), (
                        f"Spectrum {name}: edge ({src}->{dst}) attr "
                        f"{forward_attr.tolist()} is not the negation of reverse "
                        f"edge ({dst}->{src}) attr {reverse_attr.tolist()}. "
                        f"The undirected tree diff sign fix may not be applied."
                    )
                    break

    # --- All edge indices must be valid ---
    for g, name in [(g_a, "A"), (g_b, "B"), (g_c, "C")]:
        ei = g["ei"]
        if ei.size > 0:
            assert int(ei.min()) >= 0, f"Spectrum {name}: negative edge index"
            assert int(ei.max()) < g["x"].shape[0], (
                f"Spectrum {name}: edge index {int(ei.max())} >= num_nodes "
                f"{g['x'].shape[0]}"
            )

    print("\n--- All assertions passed for small batch test ---")


# ---------------------------------------------------------------------------
# Test 2: Parallel path — replicate spectra and compare
# ---------------------------------------------------------------------------


def test_parallel_matches_sequential():
    """
    Replicate the 3 spectra enough times to exceed PARALLEL_THRESHOLD (1000),
    then compare each graph against the single-process reference.
    """
    # --- Single-process reference (3 spectra) ---
    df_small = make_test_dataframe(SPECTRA, n_repeats=1)
    data_config = FinetuneDataConfig(
        formula_length=FORMULA_LENGTH,
        graph_type="undirected_tree",
        annotations_to_generate=["class"],
    )
    ref_graphs = get_graphs(df_small, data_config, inference=False)
    # Build a mass-indexed reference (get_graphs preserves input row order;
    # SPECTRA order is A=100, B=200, C=150). Matching by mass keeps the test
    # robust to the input-order guarantee (the parallel run yields in the
    # same order, so this is also positional, but mass-based lookup is
    # explicit and avoids silent order coupling).
    ref_by_mass = {_graph_to_summary(g)["mass"]: _graph_to_summary(g) for g in ref_graphs}
    ref_summaries = graphs_to_summary(ref_graphs)

    # --- Parallel path: 400 repeats * 3 spectra = 1200 > 1000 threshold ---
    N_REPEATS = 17_000
    df_large = make_test_dataframe(SPECTRA, n_repeats=N_REPEATS)
    par_graphs = get_graphs(df_large, data_config, inference=False)

    print("\n" + "=" * 70)
    print(
        f"TEST 2: Parallel path — {N_REPEATS} repeats x 3 spectra = {N_REPEATS * 3} graphs"
    )
    print("=" * 70)

    assert len(par_graphs) == N_REPEATS * 3, (
        f"Expected {N_REPEATS * 3} graphs, got {len(par_graphs)}"
    )

    # The pattern repeats in input order (A, B, C), not mass-sorted order.
    # Each group of N_REPEATS should match the corresponding reference graph
    # identified by mass.
    mismatches = 0
    for i, g in enumerate(par_graphs):
        mass = float(g["m"])

        if mass not in ref_by_mass:
            print(f"  MISMATCH: graph {i} has unexpected mass {mass}")
            mismatches += 1
            continue
        ref = ref_by_mass[mass]

        par_summary = _graph_to_summary(g)

        # Compare node features
        if not np.allclose(par_summary["x"], ref["x"]):
            print(f"  MISMATCH graph {i} (mass={mass}): node features differ")
            print(f"    parallel: {par_summary['x']}")
            print(f"    reference: {ref['x']}")
            mismatches += 1
            continue

        # Compare edge_index
        if par_summary["edge_index"] != ref["edge_index"]:
            print(f"  MISMATCH graph {i} (mass={mass}): edge_index differs")
            print(f"    parallel: {par_summary['edge_index']}")
            print(f"    reference: {ref['edge_index']}")
            mismatches += 1
            continue

        # Compare edge_attr
        if not np.allclose(par_summary["edge_attr"], ref["edge_attr"]):
            print(f"  MISMATCH graph {i} (mass={mass}): edge_attr differs")
            print(f"    parallel: {par_summary['edge_attr']}")
            print(f"    reference: {ref['edge_attr']}")
            mismatches += 1
            continue

    if mismatches == 0:
        print(
            f"\n  All {N_REPEATS * 3} parallel graphs match their sequential references exactly."
        )
        # Print one sample from each mass group for visual confirmation
        for ref_s in ref_summaries:
            print_graph_summary(ref_s, label="reference")
    else:
        print(f"\n  FAILED: {mismatches} mismatches out of {N_REPEATS * 3} graphs.")

    assert mismatches == 0, (
        f"{mismatches} graphs did not match the sequential reference"
    )
    print("\n--- All assertions passed for parallel vs sequential test ---")


# ---------------------------------------------------------------------------
# Test 3: Single graph consistency — run same spectrum 3 times alone
# ---------------------------------------------------------------------------


def test_single_graph_repeated():
    """
    Take one of the spectra and build its graph 3 times in isolation.
    All 3 results must be identical.
    """
    spec = SPECTRA[1]  # Use spectrum 2 (mass=200, 2 fragments) — simplest case
    df_single = pl.DataFrame(
        [
            {
                "spectrum_id": spec["spectrum_id"],
                "precursor_mass": spec["precursor_mass"],
                "Collision_energy_NCE": spec["Collision_energy_NCE"],
                "Ion_mode": spec["Ion_mode"],
                "clean_spectrum_formula_array": spec["formulas"],
                "clean_spectrum_intensity": spec["intensities"],
                "spectrum_DBE": spec["dbe"],
                "num_clean_peaks": len(spec["formulas"]),
                "mol_annotation": spec["mol_annotation"],
                "mol_label": spec["mol_label"],
            }
        ]
    )

    data_config = FinetuneDataConfig(
        formula_length=FORMULA_LENGTH,
        graph_type="undirected_tree",
        annotations_to_generate=["class"],
    )

    print("\n" + "=" * 70)
    print("TEST 3: Single graph consistency — run same spectrum 3 times alone")
    print("=" * 70)

    graphs = []
    for i in range(3):
        g = get_graphs(df_single, data_config, inference=False)[0]
        graphs.append(g)
        print(
            f"\n[run {i+1}] Spectrum ID: {g['sid']}, "
            f"nodes={g['x'].shape[0]}, edges={g['ei'].shape[1]}"
        )

    mismatches = 0
    for i in range(3):
        for j in range(i + 1, 3):
            s1 = _graph_to_summary(graphs[i])
            s2 = _graph_to_summary(graphs[j])

            if s1["x"] != s2["x"]:
                print(f"  MISMATCH run {i+1} vs run {j+1}: node features differ")
                mismatches += 1
                continue

            if s1["edge_index"] != s2["edge_index"]:
                print(f"  MISMATCH run {i+1} vs run {j+1}: edge_index differs")
                mismatches += 1
                continue

            if not np.allclose(s1["edge_attr"], s2["edge_attr"]):
                print(f"  MISMATCH run {i+1} vs run {j+1}: edge_attr differs")
                mismatches += 1
                continue

    if mismatches == 0:
        print(f"\n  All 3 runs produced identical graphs.")

    assert mismatches == 0, f"{mismatches} mismatches found in single-graph consistency test"
    print("\n--- All assertions passed for single graph repeated test ---")


# ---------------------------------------------------------------------------
# Test 4: Random sampling from parallel results with proper matching
# ---------------------------------------------------------------------------


def test_random_parallel_sampling():
    """
    Replicate spectra many times, then randomly sample multiple graphs from the
    parallel run and compare each against the corresponding reference.
    Matching is done by precursor_mass, not spectrum_id (which is unique per replication).
    """
    N_REPEATS = 500  # 500 * 3 = 1500 graphs
    df_large = make_test_dataframe(SPECTRA, n_repeats=N_REPEATS)
    data_config = FinetuneDataConfig(
        formula_length=FORMULA_LENGTH,
        graph_type="undirected_tree",
        annotations_to_generate=["class"],
    )

    ref_graphs = {}
    for spec in SPECTRA:
        df_ref = pl.DataFrame(
            [
                {
                    "spectrum_id": spec["spectrum_id"],
                    "precursor_mass": spec["precursor_mass"],
                    "Collision_energy_NCE": spec["Collision_energy_NCE"],
                    "Ion_mode": spec["Ion_mode"],
                    "clean_spectrum_formula_array": spec["formulas"],
                    "clean_spectrum_intensity": spec["intensities"],
                    "spectrum_DBE": spec["dbe"],
                    "num_clean_peaks": len(spec["formulas"]),
                    "mol_annotation": spec["mol_annotation"],
                    "mol_label": spec["mol_label"],
                }
            ]
        )
        g = get_graphs(df_ref, data_config, inference=False)[0]
        ref_graphs[spec["precursor_mass"]] = _graph_to_summary(g)

    par_graphs = get_graphs(df_large, data_config, inference=False)

    print("\n" + "=" * 70)
    print(f"TEST 4: Random sampling — {N_REPEATS} repeats, 10 random samples")
    print("=" * 70)

    np.random.seed(42)
    sample_indices = np.random.choice(len(par_graphs), size=10, replace=False)

    mismatches = 0
    for idx in sorted(sample_indices):
        g = par_graphs[idx]
        mass = float(g["m"])

        if mass not in ref_graphs:
            print(f"  ERROR: mass {mass} not found in reference")
            mismatches += 1
            continue

        par_summary = _graph_to_summary(g)
        ref_summary = ref_graphs[mass]

        match = True
        if not np.allclose(par_summary["x"], ref_summary["x"]):
            print(f"  MISMATCH at index {idx} (mass={mass}): node features")
            match = False
        elif par_summary["edge_index"] != ref_summary["edge_index"]:
            print(f"  MISMATCH at index {idx} (mass={mass}): edge_index")
            match = False
        elif not np.allclose(par_summary["edge_attr"], ref_summary["edge_attr"]):
            print(f"  MISMATCH at index {idx} (mass={mass}): edge_attr")
            match = False

        if not match:
            mismatches += 1
        else:
            print(
                f"  OK index {idx} (mass={mass:.1f}): "
                f"nodes={par_summary['num_nodes']}, edges={par_summary['num_edges']}"
            )

    if mismatches == 0:
        print(f"\n  All 10 randomly sampled graphs matched their references.")
    else:
        print(f"\n  FAILED: {mismatches} mismatches in sampled graphs.")

    assert mismatches == 0, f"{mismatches} sampled graphs did not match"
    print("\n--- All assertions passed for random sampling test ---")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_small_batch_graphs_by_hand()
    test_single_graph_repeated()
    test_parallel_matches_sequential()
    test_random_parallel_sampling()
    print("\n" + "=" * 70)
    print("ALL TESTS PASSED")
    print("=" * 70)
