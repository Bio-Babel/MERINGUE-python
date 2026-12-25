"""Transcriptional clustering and marker template.

Workflow: meringue.transcriptional_clustering_markers
Steps:
1. get_clusters — detect PC-space Louvain communities.
2. get_differential_genes — run one-versus-all marker tests.
3. plot_embedding — render the communities without opening a GUI.
"""

from __future__ import annotations

import os
import tempfile

_MPL_CONFIG = tempfile.TemporaryDirectory(prefix="meringue-biobabel-")
os.environ.setdefault("MPLCONFIGDIR", _MPL_CONFIG.name)
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd


def run(pcs: pd.DataFrame, expression: pd.DataFrame, embedding: pd.DataFrame) -> dict[str, object]:
    """Cluster cells, test markers, and return a noninteractive plot Axes."""
    import meringue

    clusters = meringue.get_clusters(pcs, k=5, verbose=False)  # step 1
    differential = meringue.get_differential_genes(expression, clusters, verbose=False)  # step 2
    ax = meringue.plot_embedding(  # step 3
        embedding, groups=clusters, show_legend=True, show=False,
    )
    return {"clusters": clusters, "differential": differential, "ax": ax}


def main() -> None:
    import matplotlib.pyplot as plt

    cells = [f"cell_{i}" for i in range(12)]
    pcs = pd.DataFrame(
        {"PC1": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 5, 5.1, 5.2, 5.3, 5.4, 5.5],
         "PC2": [0, 0.2, 0.1, 0.3, 0.2, 0.4, 5, 5.2, 5.1, 5.3, 5.2, 5.4]},
        index=cells,
    )
    expression = pd.DataFrame(
        [[5, 4, 6, 5, 4, 6, 1, 2, 1, 2, 1, 2],
         [1, 2, 1, 2, 1, 2, 5, 4, 6, 5, 4, 6],
         [2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3]],
        index=["gene_0", "gene_1", "gene_2"], columns=cells,
    )
    embedding = pcs.rename(columns={"PC1": "x", "PC2": "y"})
    result = run(pcs, expression, embedding)
    print("transcriptional_clustering_markers:", len(result["differential"]))
    plt.close(result["ax"].figure)


if __name__ == "__main__":
    main()
