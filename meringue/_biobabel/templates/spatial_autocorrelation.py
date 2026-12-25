"""Spatial autocorrelation template.

Workflow: meringue.spatial_autocorrelation
Steps:
1. clean_counts — filter low-quality genes and cells.
2. normalize_counts — convert retained counts to CPM.
3. get_spatial_neighbors — build the retained-cell Delaunay graph.
4. get_spatial_patterns — compute global Moran moments and BH p-values.
5. filter_spatial_patterns — require local LISA support.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def run(counts: pd.DataFrame, pos: pd.DataFrame) -> dict[str, object]:
    """Run the workflow on tiny in-memory genes-by-cells data."""
    import meringue

    clean = meringue.clean_counts(counts, plot=False)  # step 1
    normalized = meringue.normalize_counts(clean, log=False, verbose=False)  # step 2
    retained_pos = pos.loc[normalized.columns]
    weight = meringue.get_spatial_neighbors(retained_pos, verbose=False)  # step 3
    patterns = meringue.get_spatial_patterns(normalized, weight, verbose=False)  # step 4
    selected = meringue.filter_spatial_patterns(  # step 5
        normalized,
        patterns,
        weight,
        alpha=0.05,
        min_percent_cells=0.05,
        details=True,
        verbose=False,
    )
    return {
        "clean": clean,
        "normalized": normalized,
        "weight": weight,
        "patterns": patterns,
        "selected": selected,
    }


def main() -> None:
    cells = [f"cell_{i}" for i in range(8)]
    counts = pd.DataFrame(
        [[5, 2, 1, 4, 3, 2, 5, 1], [1, 4, 6, 2, 1, 5, 2, 4],
         [3, 1, 2, 5, 6, 1, 4, 2], [2, 5, 1, 3, 2, 4, 1, 5]],
        index=[f"gene_{i}" for i in range(4)], columns=cells,
    )
    pos = pd.DataFrame(
        {"x": [0, 1, 2, 3, 0, 1, 2, 3], "y": [0, 0, 0, 0, 1, 1.2, 1, 1.3]},
        index=cells,
    )
    result = run(counts, pos)
    print("spatial_autocorrelation:", result["patterns"].shape, result["selected"].shape)


if __name__ == "__main__":
    main()
