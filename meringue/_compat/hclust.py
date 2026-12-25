"""R-compatible hierarchical clustering ported from stats::hclust's hclust.f."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["hclust", "as_dist"]


def as_dist(values: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Extract the lower-triangle condensed distances in R's storage order."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("distance matrix must be square")
    return np.array([array[i, j] for i in range(len(array)) for j in range(i)], dtype=float)


def hclust(condensed: np.ndarray, method: str = "complete", labels: pd.Index | list[str] | None = None) -> dict[str, object]:
    """Cluster using R's nearest-neighbor-chain agglomeration and tie rules.

    Parameters
    ----------
    condensed : np.ndarray
        Lower-triangle distances in R's ``as.dist`` order.
    method : str
        One of R's ``ward.D``, ``ward.D2``, ``single``, ``complete``,
        ``average``, ``mcquitty``, ``median``, or ``centroid``.
    labels : pd.Index | list[str] | None
        Leaf identifiers.

    Returns
    -------
    dict[str, object]
        R-style merge, height, order, labels, method, and call fields.
    """
    methods = {"ward.D": 1, "ward.D2": 8, "single": 2, "complete": 3, "average": 4, "mcquitty": 5, "median": 6, "centroid": 7}
    if method not in methods:
        raise ValueError(f"invalid clustering method: {method}")
    iopt = methods[method]
    diss = np.asarray(condensed, dtype=float).copy()
    n = int((1 + np.sqrt(1 + 8 * len(diss))) / 2)
    if n * (n - 1) // 2 != len(diss):
        raise ValueError("invalid condensed distance length")
    if n < 2:
        raise ValueError("must have at least 2 observations to cluster")
    if np.isnan(diss).any():
        raise ValueError("distances must be finite and nonnegative")
    if iopt == 8:
        diss *= diss

    def offset(i: int, j: int) -> int:
        # as.dist stores the lower triangle by rows; hclust accesses the
        # symmetric upper half, which maps back to the same lower entry.
        return i * (i - 1) // 2 + j

    def get(i: int, j: int) -> float:
        return 0.0 if i == j else diss[offset(max(i, j), min(i, j))]

    member = np.ones(n, dtype=int)
    flag = np.ones(n, dtype=bool)
    nn = np.zeros(n, dtype=int)
    disnn = np.full(n, 1e300)
    ia, ib, heights = [], [], []
    created = np.zeros(n, dtype=int)
    for i in range(n - 1):
        dmin = 1e300
        for j in range(i + 1, n):
            if dmin > get(i, j):
                dmin, nn[i] = get(i, j), j
        disnn[i] = dmin
    for _ in range(n - 1):
        candidates = np.where(flag[:-1])[0]
        im = candidates[np.argmin(disnn[candidates])]
        jm = nn[im]
        i2, j2 = sorted((int(im), int(jm)))
        step = len(ia) + 1
        ia.append(i2 + 1)
        ib.append(j2 + 1)
        dmin = get(i2, j2)
        heights.append(np.sqrt(dmin) if iopt == 8 else dmin)
        flag[j2] = False
        dmin = 1e300
        jj = 0
        for k in range(n):
            if flag[k] and k != i2:
                d1, d2 = get(i2, k), get(j2, k)
                d12 = get(i2, j2)
                ind = offset(max(i2, k), min(i2, k))
                if iopt in (1, 8):
                    value = ((member[i2] + member[k]) * d1 + (member[j2] + member[k]) * d2 - member[k] * d12) / (member[i2] + member[j2] + member[k])
                elif iopt == 2:
                    value = min(d1, d2)
                elif iopt == 3:
                    value = max(d1, d2)
                elif iopt == 4:
                    value = (member[i2] * d1 + member[j2] * d2) / (member[i2] + member[j2])
                elif iopt == 5:
                    value = (d1 + d2) / 2
                elif iopt == 6:
                    value = (d1 + d2 - d12 / 2) / 2
                else:
                    value = (member[i2] * d1 + member[j2] * d2 - member[i2] * member[j2] * d12 / (member[i2] + member[j2])) / (member[i2] + member[j2])
                diss[ind] = value
                if i2 < k:
                    if value < dmin:
                        dmin, jj = value, k
                elif value < disnn[k]:
                    disnn[k], nn[k] = value, i2
        member[i2] += member[j2]
        disnn[i2], nn[i2] = dmin, jj
        for i in range(n - 1):
            if flag[i] and (nn[i] == i2 or nn[i] == j2):
                dmin, jj = 1e300, 0
                for j in range(i + 1, n):
                    if flag[j] and get(i, j) < dmin:
                        dmin, jj = get(i, j), j
                disnn[i], nn[i] = dmin, jj
    raw = np.column_stack([ia, ib]).astype(int)
    # HCASS2 renumbers internal children by merge step, negates all codes,
    # and swaps only positive-first/negative-second pairs.
    converted = raw.copy()
    for i in range(n - 1):
        k = min(raw[i, 0], raw[i, 1])
        for j in range(i + 1, n - 1):
            if raw[j, 0] == k: converted[j, 0] = -(i + 1)
            if raw[j, 1] == k: converted[j, 1] = -(i + 1)
    converted = -converted
    for i in range(n - 1):
        a, b = converted[i]
        if a > 0 and b < 0:
            converted[i] = [b, a]
        elif a > 0 and b > 0:
            converted[i] = [min(a, b), max(a, b)]
    merge = converted
    iorder = [int(merge[-1, 0]), int(merge[-1, 1])]
    for step in range(n - 2, 0, -1):
        for j, value in enumerate(iorder):
            if value == step:
                a, b = map(int, merge[step - 1])
                iorder[j] = a
                iorder.insert(j + 1, b)
                break
    order = np.array([-value - 1 for value in iorder], dtype=int)
    if labels is None:
        labels = [str(i) for i in range(n)]
    return {"merge": merge, "height": np.asarray(heights), "order": np.asarray(order), "labels": pd.Index(labels), "method": method, "call": {"method": method, "dist.method": "euclidean"}}
