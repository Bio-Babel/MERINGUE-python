"""Spatial cross-correlation permutation template.

Workflow: meringue.spatial_cross_correlation_permutation
Steps:
1. get_spatial_neighbors — define the spatial graph.
2. spatial_cross_cor — estimate observed SCC.
3. spatial_cross_cor_test — compute the permutation p-value.
"""

from __future__ import annotations

import pandas as pd


def run(pos: pd.DataFrame, expression_a: pd.Series, expression_b: pd.Series) -> dict[str, object]:
    """Estimate and test SCC for two named gene vectors."""
    import meringue

    weight = meringue.get_spatial_neighbors(pos, verbose=False)  # step 1
    scc = meringue.spatial_cross_cor(expression_a, expression_b, weight)  # step 2
    pvalue = meringue.spatial_cross_cor_test(  # step 3
        expression_a, expression_b, weight, n=99, ncores=1, plot=False,
    )
    return {"weight": weight, "scc": scc, "pvalue": pvalue}


def main() -> None:
    cells = [f"cell_{i}" for i in range(8)]
    pos = pd.DataFrame(
        {"x": [0, 1, 2, 3, 0, 1, 2, 3], "y": [0, 0, 0, 0, 1, 1.2, 1, 1.3]},
        index=cells,
    )
    expression_a = pd.Series([1, 2, 3, 4, 2, 3, 4, 5], index=cells)
    expression_b = pd.Series([2, 1, 4, 3, 3, 2, 5, 4], index=cells)
    result = run(pos, expression_a, expression_b)
    print("spatial_cross_correlation_permutation:", result["scc"], result["pvalue"])


if __name__ == "__main__":
    main()
