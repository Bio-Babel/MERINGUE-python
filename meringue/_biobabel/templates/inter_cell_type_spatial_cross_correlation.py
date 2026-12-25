"""Inter-cell-type spatial cross-correlation template.

Workflow: meringue.inter_cell_type_spatial_cross_correlation
Steps:
1. get_spatial_neighbors — define the initial spatial graph.
2. get_inter_cell_type_weight — retain cross-group edges.
3. spatial_cross_cor — measure SCC on the filtered graph.
4. inter_cell_type_spatial_cross_cor — measure explicitly masked SCC.
5. spatial_cross_cor_test — compute the permutation p-value.
6. plot_inter_cell_type_spatial_cross_cor — render the diagnostic scatter.
"""

from __future__ import annotations

import os
import tempfile

_MPL_CONFIG = tempfile.TemporaryDirectory(prefix="meringue-biobabel-")
os.environ.setdefault("MPLCONFIGDIR", _MPL_CONFIG.name)
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd


def run(
    pos: pd.DataFrame,
    expression_a: pd.Series,
    expression_b: pd.Series,
    group_a: list[str],
    group_b: list[str],
) -> dict[str, object]:
    """Compare cross-cell-type SCC summaries and return a plot Axes."""
    import meringue

    weight = meringue.get_spatial_neighbors(pos, verbose=False)  # step 1
    cross_weight = meringue.get_inter_cell_type_weight(  # step 2
        group_a, group_b, weight, plot=False,
    )
    scc = meringue.spatial_cross_cor(expression_a, expression_b, cross_weight)  # step 3
    inter_scc = meringue.inter_cell_type_spatial_cross_cor(  # step 4
        expression_a, expression_b, group_a, group_b, cross_weight,
    )
    pvalue = meringue.spatial_cross_cor_test(  # step 5
        expression_a, expression_b, cross_weight, n=99, ncores=1, plot=False,
    )
    ax = meringue.plot_inter_cell_type_spatial_cross_cor(  # step 6
        expression_a, expression_b, group_a, group_b, cross_weight, show=False,
    )
    return {"weight": cross_weight, "scc": scc, "inter_scc": inter_scc, "pvalue": pvalue, "ax": ax}


def main() -> None:
    import matplotlib.pyplot as plt

    cells = [f"cell_{i}" for i in range(8)]
    pos = pd.DataFrame(
        {"x": [0, 1, 2, 3, 0, 1, 2, 3], "y": [0, 0, 0, 0, 1, 1.2, 1, 1.3]},
        index=cells,
    )
    expression_a = pd.Series([1, 2, 3, 4, 2, 3, 4, 5], index=cells)
    expression_b = pd.Series([2, 1, 4, 3, 3, 2, 5, 4], index=cells)
    group_a, group_b = cells[:4], cells[4:]
    result = run(pos, expression_a, expression_b, group_a, group_b)
    print("inter_cell_type_spatial_cross_correlation:", result["scc"], result["inter_scc"], result["pvalue"])
    plt.close(result["ax"].figure)


if __name__ == "__main__":
    main()
