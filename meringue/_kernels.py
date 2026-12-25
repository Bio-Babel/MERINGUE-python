"""Thin typed wrappers around the standalone MERINGUE native kernels."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from . import _native

__all__ = ["unitize_c", "spatial_cross_cor_c", "spatial_cross_cor_matrix_c", "moran_test_c", "get_spatial_patterns_c"]


def _dense_array(value: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(value, pd.DataFrame):
        value = value.to_numpy(dtype=float)
    return np.ascontiguousarray(value, dtype=float)


def unitize_c(weight: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Row-unitize a square matrix with the native kernel.

    Parameters
    ----------
    weight : pd.DataFrame | np.ndarray
        Complete dense square weight matrix.

    Returns
    -------
    np.ndarray
        Row-unitized matrix in the original orientation.
    """
    return _native.unitize_c(_dense_array(weight))


def spatial_cross_cor_c(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray, weight: pd.DataFrame | np.ndarray) -> float:
    """Compute native scalar SCC without missing-value removal.

    Parameters
    ----------
    x, y : pd.Series | np.ndarray
        Complete equal-length feature vectors.
    weight : pd.DataFrame | np.ndarray
        Complete dense square weights.

    Returns
    -------
    float
        Native SCC, including R's nonfinite propagation.
    """
    return float(_native.spatial_cross_cor_c(np.ascontiguousarray(x, dtype=float), np.ascontiguousarray(y, dtype=float), _dense_array(weight)))


def spatial_cross_cor_matrix_c(sig_mat: pd.DataFrame | np.ndarray, weight: pd.DataFrame | np.ndarray, *, progress: Callable[[int], None] | None = None) -> np.ndarray:
    """Compute every ordered gene pair's native SCC.

    Parameters
    ----------
    sig_mat : pd.DataFrame | np.ndarray
        Genes × cells matrix.
    weight : pd.DataFrame | np.ndarray
        Cells × cells dense weights.
    progress : Callable[[int], None] | None
        Optional Python-side progress callback.

    Returns
    -------
    np.ndarray
        Genes × genes SCC matrix.
    """
    return _native.spatial_cross_cor_matrix_c(_dense_array(sig_mat), _dense_array(weight), progress)


def moran_test_c(x: pd.Series | np.ndarray, weight: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Compute the three native Moran moments.

    Parameters
    ----------
    x : pd.Series | np.ndarray
        Complete feature vector.
    weight : pd.DataFrame | np.ndarray
        Complete dense square weights.

    Returns
    -------
    np.ndarray
        ``[observed, expected, sd]``.
    """
    return _native.moran_test_c(np.ascontiguousarray(x, dtype=float), _dense_array(weight))


def get_spatial_patterns_c(mat: pd.DataFrame | np.ndarray, weight: pd.DataFrame | np.ndarray, *, progress: Callable[[int], None] | None = None) -> np.ndarray:
    """Compute native Moran moments for every gene.

    Parameters
    ----------
    mat : pd.DataFrame | np.ndarray
        Genes × cells matrix.
    weight : pd.DataFrame | np.ndarray
        Cells × cells dense weights.
    progress : Callable[[int], None] | None
        Optional Python-side progress callback.

    Returns
    -------
    np.ndarray
        Genes × three moment columns.
    """
    return _native.get_spatial_patterns_c(_dense_array(mat), _dense_array(weight), progress)
