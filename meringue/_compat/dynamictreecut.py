"""Narrow hybrid dynamicTreeCut adapter used by pattern grouping."""

from __future__ import annotations

import numpy as np

from ._dtc_impl import cutreeHybrid

__all__ = ["cutree_dynamic"]


def cutree_dynamic(hc: dict[str, object], dist_matrix: np.ndarray, *, method: str = "hybrid", min_cluster_size: int = 0, deep_split: int = 0) -> np.ndarray:
    """Cut an R-style dendrogram with the hybrid dynamic-tree algorithm.

    Parameters
    ----------
    hc : dict[str, object]
        Output of :func:`meringue._compat.hclust.hclust`.
    dist_matrix : np.ndarray
        Full symmetric distance matrix used for branch scatter.
    method : str
        Only R's ``hybrid`` method is supported.
    min_cluster_size : int
        Minimum cluster size.
    deep_split : int
        Hybrid split-depth parameter (0 through 4).

    Returns
    -------
    np.ndarray
        Integer cluster labels, including zero for unassigned leaves.
    """
    if method != "hybrid":
        raise ValueError("only dynamicTreeCut method='hybrid' is supported")
    n = len(dist_matrix)
    linkage = np.empty((n - 1, 4), dtype=float)
    counts = np.ones(2 * n - 1, dtype=int)
    for i, (a, b) in enumerate(np.asarray(hc["merge"], dtype=int)):
        ai = -a - 1 if a < 0 else n + a - 1
        bi = -b - 1 if b < 0 else n + b - 1
        linkage[i, :2] = [ai, bi]
        linkage[i, 2] = float(np.asarray(hc["height"])[i])
        linkage[i, 3] = counts[ai] + counts[bi]
        counts[n + i] = linkage[i, 3]
    result = cutreeHybrid(linkage, np.asarray(dist_matrix, dtype=float), minClusterSize=min_cluster_size, deepSplit=deep_split, verbose=0)
    return np.asarray(result["labels"], dtype=int)
