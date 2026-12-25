"""Toroidal-shift helpers ported from R/tsm.R."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .rng import r_runif, set_seed

__all__ = ["bbox", "shift", "tor_shift", "rtor_shift"]


def _positions(pos: pd.DataFrame) -> pd.DataFrame:
    frame = pos.copy()
    if isinstance(frame.index, pd.RangeIndex):
        frame.index = pd.Index([str(i) for i in range(1, len(frame) + 1)])
    return frame


def bbox(pts: pd.DataFrame) -> pd.DataFrame:
    """Return the two-dimensional axis-aligned bounding rectangle.

    Parameters
    ----------
    pts : pd.DataFrame
        Positions with x and y columns.

    Returns
    -------
    pd.DataFrame
        Four corner rows of the x/y bounding box.
    """
    values = pts.iloc[:, :2].to_numpy(dtype=float)
    mins = np.nanmin(values, axis=0)
    maxs = np.nanmax(values, axis=0)
    return pd.DataFrame([[mins[0], mins[1]], [maxs[0], mins[1]], [maxs[0], maxs[1]], [mins[0], maxs[1]]], columns=pts.columns[:2])


def shift(pts: pd.DataFrame, xsh: float = 0.0, ysh: float = 0.0) -> pd.DataFrame:
    """Translate x/y coordinates, preserving z and identifiers.

    Parameters
    ----------
    pts : pd.DataFrame
        Positions to shift.
    xsh, ysh : float
        Translation offsets.

    Returns
    -------
    pd.DataFrame
        Shifted positions.
    """
    result = pts.copy()
    result.iloc[:, 0] = result.iloc[:, 0] + xsh
    result.iloc[:, 1] = result.iloc[:, 1] + ysh
    return result


def tor_shift(pts: pd.DataFrame, xsh: float, ysh: float, rect: pd.DataFrame | None = None) -> pd.DataFrame:
    """Wrap positions into a rectangle using R's modulo convention.

    Parameters
    ----------
    pts : pd.DataFrame
        Positions to wrap.
    xsh, ysh : float
        Shift offsets.
    rect : pd.DataFrame | None
        Bounding rectangle; computed from positions if omitted.

    Returns
    -------
    pd.DataFrame
        Wrapped positions.
    """
    if rect is None:
        rect = bbox(pts)
    result = pts.copy()
    xoff = rect.iloc[:, 0].min()
    yoff = rect.iloc[:, 1].min()
    xsc = rect.iloc[:, 0].max() - xoff
    ysc = rect.iloc[:, 1].max() - yoff
    result.iloc[:, 0] = (result.iloc[:, 0] - xoff + xsh) % xsc + xoff
    result.iloc[:, 1] = (result.iloc[:, 1] - yoff + ysh) % ysc + yoff
    return result


def rtor_shift(pts: pd.DataFrame, rect: pd.DataFrame | None = None, k: int = 4, seed: int = 0) -> pd.DataFrame:
    """Draw an R-seeded random shift within a ``bbox / k`` rectangle.

    Parameters
    ----------
    pts : pd.DataFrame
        Positions to shift.
    rect : pd.DataFrame | None
        Bounding rectangle override.
    k : int
        Number of toroidal boxes per axis.
    seed : int
        R-compatible seed.

    Returns
    -------
    pd.DataFrame
        Randomly shifted positions.
    """
    set_seed(seed)
    if rect is None:
        rect = bbox(pts) / k
    xsc = rect.iloc[:, 0].max() - rect.iloc[:, 0].min()
    ysc = rect.iloc[:, 1].max() - rect.iloc[:, 1].min()
    xsh, ysh = r_runif(2)
    return tor_shift(pts, xsh * xsc, ysh * ysc, rect)
