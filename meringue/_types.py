"""Shared type aliases for the pandas-native MERINGUE API."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

Alternative = Literal["two.sided", "less", "greater"]
MatrixLike = pd.DataFrame | np.ndarray
VectorLike = pd.Series | np.ndarray
ResultDict = dict[str, Any]

__all__ = ["Alternative", "MatrixLike", "VectorLike", "ResultDict"]
