"""Spatially informed clustering template.

Workflow: meringue.spatially_informed_clustering
Steps:
1. get_spatial_neighbors — build the spatial graph.
2. get_spatially_informed_clusters — weight PC-space edges by spatial paths.
3. plot_embedding — render communities without opening a GUI.
"""

from __future__ import annotations

import os
import tempfile

_MPL_CONFIG = tempfile.TemporaryDirectory(prefix="meringue-biobabel-")
os.environ.setdefault("MPLCONFIGDIR", _MPL_CONFIG.name)
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd


def run(pcs: pd.DataFrame, pos: pd.DataFrame, embedding: pd.DataFrame) -> dict[str, object]:
    """Cluster with spatial shortest-path weights and return a plot Axes."""
    import meringue

    weight = meringue.get_spatial_neighbors(pos, verbose=False)  # step 1
    clusters = meringue.get_spatially_informed_clusters(  # step 2
        pcs, weight, k=5, verbose=False,
    )
    ax = meringue.plot_embedding(  # step 3
        embedding, groups=clusters, show_legend=True, show=False,
    )
    return {"weight": weight, "clusters": clusters, "ax": ax}


def main() -> None:
    import matplotlib.pyplot as plt

    cells = [f"cell_{i}" for i in range(12)]
    pos = pd.DataFrame(
        {"x": [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
         "y": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]},
        index=cells,
    )
    pcs = pd.DataFrame(
        {"PC1": [0, 0.1, 0.2, 0.3, 1, 1.1, 1.2, 1.3, 2, 2.1, 2.2, 2.3],
         "PC2": [0, 0.2, 0.1, 0.3, 1, 1.2, 1.1, 1.3, 2, 2.2, 2.1, 2.3]},
        index=cells,
    )
    embedding = pcs.rename(columns={"PC1": "x", "PC2": "y"})
    result = run(pcs, pos, embedding)
    print("spatially_informed_clustering:", result["weight"].shape, result["clusters"].nunique())
    plt.close(result["ax"].figure)


if __name__ == "__main__":
    main()
