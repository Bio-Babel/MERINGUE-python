"""Dense/sparse matrix helpers preserving R Matrix arithmetic semantics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

__all__ = ["as_frame", "as_dense", "as_series", "unitize", "check_square", "align_to_weight_names"]


def as_frame(value: Any, *, index: pd.Index | None = None, columns: pd.Index | None = None) -> pd.DataFrame:
    """Convert a supported matrix representation to a pandas DataFrame."""
    if isinstance(value, pd.DataFrame):
        frame = value.copy()
    else:
        array = value
        if hasattr(array, "toarray"):
            array = array.toarray()
        frame = pd.DataFrame(array, index=index, columns=columns)
    if index is not None:
        frame.index = index
    if columns is not None:
        frame.columns = columns
    return frame


def as_dense(frame: pd.DataFrame) -> pd.DataFrame:
    """Materialize sparse-backed columns as ordinary floating columns."""
    frame = frame.copy()
    for column in frame.columns:
        if isinstance(frame[column].dtype, pd.SparseDtype):
            frame[column] = frame[column].sparse.to_dense()
    return frame.astype(float)


def as_series(value: Any) -> pd.Series:
    """Convert a supported vector representation to a Series."""
    if isinstance(value, pd.Series):
        return value
    return pd.Series(value)


def check_square(weight: pd.DataFrame) -> None:
    """Raise when a weight matrix is not square, as the R wrappers do."""
    if weight.shape[0] != weight.shape[1]:
        raise ValueError("'weight' must be a square matrix")


def align_to_weight_names(vector: pd.Series | np.ndarray, weight: pd.DataFrame, *, strict: bool = True) -> np.ndarray:
    """Apply R character indexing by weight row names.

    R returns the first occurrence when the indexed vector has duplicate
    names.  Strict callers additionally require every weight name to occur
    in a named vector; non-strict callers substitute ``NA`` for absent names,
    matching ``y[rownames(weight)]`` in ``spatialCrossCor``.
    """
    if weight.shape[0] == 0:
        return np.empty(0, dtype=float)
    named = isinstance(vector, pd.Series) and not isinstance(vector.index, pd.RangeIndex)
    if not named:
        if strict:
            raise ValueError("Names in feature vector and adjacency weight matrix do not agree.")
        return np.full(weight.shape[0], np.nan, dtype=float)

    # ``Index.get_indexer`` requires unique labels.  Indexing the unique
    # first-occurrence labels therefore reproduces R's first-match behavior
    # without pandas' duplicate-label expansion.
    first_mask = ~vector.index.duplicated(keep="first")
    first_labels = vector.index[first_mask]
    first_positions = np.flatnonzero(first_mask)
    label_positions = first_labels.get_indexer(weight.index)
    if strict and (label_positions < 0).any():
        raise ValueError("Names in feature vector and adjacency weight matrix do not agree.")
    values = vector.to_numpy(dtype=float)
    if strict:
        return values[first_positions[label_positions]]
    result = np.full(weight.shape[0], np.nan, dtype=float)
    matched = label_positions >= 0
    result[matched] = values[first_positions[label_positions[matched]]]
    return result


def unitize(weight: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Row-unitize a dense matrix, replacing zero row-sum divisors by one."""
    values = np.asarray(weight, dtype=float)
    sums = values.sum(axis=1)
    sums[sums == 0] = 1
    return values / sums[:, None]
