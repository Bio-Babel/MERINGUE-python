"""Cross-layer spatial autocorrelation template.

Workflow: meringue.cross_layer_spatial_autocorrelation
Steps:
1. get_cross_layer_neighbors — connect consecutive tissue sections.
2. get_spatial_patterns — compute Moran statistics on the combined graph.
3. filter_spatial_patterns — require significance and local LISA support.
"""

from __future__ import annotations

import pandas as pd


def run(layers: list[pd.DataFrame], expression: pd.DataFrame) -> dict[str, object]:
    """Analyze ordered, identifier-aligned tissue sections."""
    import meringue

    weight = meringue.get_cross_layer_neighbors(layers, k=3)  # step 1
    patterns = meringue.get_spatial_patterns(expression, weight, verbose=False)  # step 2
    selected = meringue.filter_spatial_patterns(  # step 3
        expression, patterns, weight, alpha=0.05, min_percent_cells=0.0125,
        details=True, verbose=False,
    )
    return {"weight": weight, "patterns": patterns, "selected": selected}


def main() -> None:
    layer_a = pd.DataFrame(
        {"x": [0, 1, 2, 0, 1, 2], "y": [0, 0, 0, 1, 1, 1]},
        index=[f"a_{i}" for i in range(6)],
    )
    layer_b = pd.DataFrame(
        {"x": [0.2, 1.2, 2.2, 0.2, 1.2, 2.2], "y": [0.1, 0.1, 0.1, 1.1, 1.1, 1.1]},
        index=[f"b_{i}" for i in range(6)],
    )
    cells = list(layer_a.index) + list(layer_b.index)
    expression = pd.DataFrame(
        [[5, 2, 1, 4, 3, 2, 4, 2, 1, 5, 3, 2],
         [1, 4, 6, 2, 1, 5, 2, 4, 6, 1, 2, 5],
         [3, 1, 2, 5, 6, 1, 5, 2, 1, 3, 6, 2]],
        index=["gene_0", "gene_1", "gene_2"], columns=cells,
    )
    result = run([layer_a, layer_b], expression)
    print("cross_layer_spatial_autocorrelation:", result["weight"].shape, result["selected"].shape)


if __name__ == "__main__":
    main()
