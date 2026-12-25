"""Grid interpolation compatible with MERINGUE's akima wrapper (R source: plot.R)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError
from scipy.interpolate import griddata

__all__ = ["interpolate_grid"]


def _winsorize(values: np.ndarray, trim: float) -> np.ndarray:
    if not np.isscalar(trim) or trim < 0 or trim > 0.5:
        raise ValueError("bad value for quantile threashold")
    if np.isnan(values).any():
        raise ValueError("missing values and NaN's in 'if' argument")
    limits = np.quantile(values, [trim, 1 - trim], method="linear")
    result = values.copy()
    result[result < limits[0]] = limits[0]
    result[result > limits[1]] = limits[1]
    return result


def interpolate_grid(
    pos: pd.DataFrame,
    gexp: pd.Series | np.ndarray,
    *,
    scale: bool = True,
    trim: float = 0,
    zlim: tuple[float, float] | None = None,
    fill: bool = True,
    bin_size: int = 100,
) -> dict[str, Any]:
    """Interpolate spatial values to a rectangular grid.

    Parameters
    ----------
    pos : pd.DataFrame
        Cell coordinates; the first two columns are x and y.
    gexp : pd.Series or np.ndarray
        Named feature values, or a subset of cells when ``fill=False``.
    scale : bool
        Center and divide by the sample standard deviation.
    trim : float
        Quantile winsorization threshold in [0, 0.5].
    zlim : tuple of float, optional
        Clipping limits; defaults to ``range(gexp)`` before scaling.
    fill : bool
        Fill missing cells with zero; otherwise retain only feature cells.
    bin_size : int
        Number of grid bins on each axis.

    Returns
    -------
    dict
        ``x`` and ``y`` are Series grid axes and ``z`` is a DataFrame with
        rows indexed by x and columns named by y, matching R's matrix
        orientation. Points outside the convex hull are missing (NaN).

    Notes
    -----
    SciPy's linear triangulation replaces akima. Cocircular or degenerate
    triangulations can therefore select different triangles, an approved
    deviation. The upstream three-to-nine-point zero-grid quirk is retained.
    """
    positions = pos if isinstance(pos, pd.DataFrame) else pd.DataFrame(pos)
    values = gexp if isinstance(gexp, pd.Series) else pd.Series(gexp)
    if not isinstance(bin_size, (int, np.integer)) or bin_size < 1:
        raise ValueError("binSize must be a positive integer")
    if positions.shape[1] < 2:
        raise ValueError("pos must contain at least two coordinate columns")
    if len(values) > len(positions) and not fill:
        # R's named subscripting still produces only the available cells.
        pass
    if len(positions) > len(values):
        print("Filling ..." if fill else "Removing regions with no feature value ...")
    if zlim is None:
        zlim = (float(np.nanmin(values.to_numpy(dtype=float))), float(np.nanmax(values.to_numpy(dtype=float))))
    if scale:
        raw = values.to_numpy(dtype=float)
        if np.isnan(raw).any():
            z = np.full(len(raw), np.nan)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                standard_deviation = raw.std(ddof=1)
            z = (raw - raw.mean()) / standard_deviation
    else:
        # Preserve the upstream undefined-symbol failure, rather than silently
        # using an uninitialized or unscaled value.
        raise NameError("name 'z' is not defined")
    z = _winsorize(z, trim)
    z[z < zlim[0]] = zlim[0]
    z[z > zlim[1]] = zlim[1]
    x = positions.iloc[:, 0].copy()
    y = positions.iloc[:, 1].copy()
    if fill:
        zb = np.zeros(len(positions), dtype=float)
        if isinstance(values.index, pd.RangeIndex):
            raise ValueError("replacement has length zero, row has zero")
        positions_for_values = positions.index.get_indexer(values.index)
        if (positions_for_values < 0).any():
            raise KeyError("feature names are not present in pos")
        zb[positions_for_values] = z
    else:
        if isinstance(values.index, pd.RangeIndex):
            raise ValueError("undefined columns selected")
        selected = positions.index.get_indexer(values.index)
        if (selected < 0).any():
            raise KeyError("feature names are not present in pos")
        x = x.iloc[selected]
        y = y.iloc[selected]
        zb = z
    coordinates = np.column_stack([x.to_numpy(dtype=float), y.to_numpy(dtype=float)])
    if len(np.unique(coordinates, axis=0)) != len(coordinates):
        raise ValueError("duplicate points in interpolation data")
    # Delaunay/Qhull owns the same degenerate-point validation as akima.
    if len(zb) >= 3:
        try:
            Delaunay(coordinates)
        except QhullError as exc:
            raise ValueError("all data collinear") from exc
    if np.isnan(zb).any():
        raise ValueError("missing values in data are not allowed")
    x_axis = np.linspace(np.nanmin(coordinates[:, 0]), np.nanmax(coordinates[:, 0]), bin_size)
    y_axis = np.linspace(np.nanmin(coordinates[:, 1]), np.nanmax(coordinates[:, 1]), bin_size)
    if 3 <= len(zb) <= 9:
        grid = np.zeros((bin_size, bin_size), dtype=float)
    else:
        grid_x, grid_y = np.meshgrid(x_axis, y_axis)
        grid = griddata(coordinates, zb, (grid_x, grid_y), method="linear")
    return {
        "x": pd.Series(x_axis, name="x"),
        "y": pd.Series(y_axis, name="y"),
        "z": pd.DataFrame(grid.T, index=pd.Index(x_axis, name="x"), columns=pd.Index(y_axis, name="y")),
    }
