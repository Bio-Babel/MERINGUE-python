"""Single-gene Moran/LISA template.

Workflow: meringue.single_gene_moran_lisa
Steps:
1. get_spatial_neighbors — define the spatial graph.
2. moran_test — compute global Moran statistics.
3. lisa_test — compute local Moran statistics.
4. signed_lisa — attach centered-expression signs.
5. signed_lisa_plot — render the signed-LISA map without opening a GUI.
"""

from __future__ import annotations

import os
import tempfile

_MPL_CONFIG = tempfile.TemporaryDirectory(prefix="meringue-biobabel-")
os.environ.setdefault("MPLCONFIGDIR", _MPL_CONFIG.name)
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd


def run(pos: pd.DataFrame, expression: pd.Series) -> dict[str, object]:
    """Compute global/local statistics and return a signed-LISA plot Axes."""
    import meringue

    weight = meringue.get_spatial_neighbors(pos, verbose=False)  # step 1
    moran = meringue.moran_test(expression, weight)  # step 2
    lisa = meringue.lisa_test(expression, weight)  # step 3
    signed = meringue.signed_lisa(expression, weight)  # step 4
    ax = meringue.signed_lisa_plot(expression, pos, weight, show=False)  # step 5
    return {"weight": weight, "moran": moran, "lisa": lisa, "signed": signed, "ax": ax}


def main() -> None:
    import matplotlib.pyplot as plt

    cells = [f"cell_{i}" for i in range(8)]
    pos = pd.DataFrame(
        {"x": [0, 1, 2, 3, 0, 1, 2, 3], "y": [0, 0, 0, 0, 1, 1.2, 1, 1.3]},
        index=cells,
    )
    expression = pd.Series([1, 2, 3, 4, 2, 3, 4, 5], index=cells)
    result = run(pos, expression)
    print("single_gene_moran_lisa:", result["moran"]["observed"], result["lisa"].shape)
    plt.close(result["ax"].figure)


if __name__ == "__main__":
    main()
