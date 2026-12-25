"""Spatial-pattern grouping template.

Workflow: meringue.spatial_pattern_grouping
Steps:
1. get_spatial_neighbors — build the spatial graph for selected genes.
2. spatial_cross_cor_matrix — compute pairwise SCC for selected genes.
3. group_sig_spatial_patterns — return hierarchy, groups, and profiles.
"""

from __future__ import annotations

import pandas as pd


def run(pos: pd.DataFrame, expression: pd.DataFrame) -> dict[str, object]:
    """Group an already selected gene set on a newly built spatial graph."""
    import meringue

    spatial_weights = meringue.get_spatial_neighbors(pos, verbose=False)  # step 1
    scc = meringue.spatial_cross_cor_matrix(expression, spatial_weights)  # step 2
    grouped = meringue.group_sig_spatial_patterns(  # step 3
        pos, expression, scc, hclust_method="ward.D", deep_split=2,
        plot=False, verbose=False,
    )
    return {"weight": spatial_weights, "scc": scc, "grouped": grouped}


def main() -> None:
    cells = [f"cell_{i}" for i in range(8)]
    pos = pd.DataFrame(
        {"x": [0, 1, 2, 3, 0, 1, 2, 3], "y": [0, 0, 0, 0, 1, 1.2, 1, 1.3]},
        index=cells,
    )
    values = [[5, 2, 1, 4, 3, 2, 5, 1], [1, 4, 6, 2, 1, 5, 2, 4],
              [3, 1, 2, 5, 6, 1, 4, 2], [2, 5, 1, 3, 2, 4, 1, 5]]
    expression = pd.DataFrame(values, index=[f"gene_{i}" for i in range(4)], columns=cells)
    result = run(pos, expression)
    print("spatial_pattern_grouping:", result["scc"].shape, len(result["grouped"]["prs"]))


if __name__ == "__main__":
    main()
