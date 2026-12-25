"""Ported from R/tests/testthat/testExt.R using exact R-generated fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from meringue.expression import get_differential_genes, winsorize

ROOT = Path(__file__).resolve().parent / "data" / "step8_core"


def test_winsorization() -> None:
    x = pd.read_csv(ROOT / "ext_x.csv")["value"]
    result = winsorize(x, 0.01)
    expected_upper = np.quantile(x, 0.99, method="linear")
    assert result.iloc[-1] == expected_upper
    assert result.iloc[-1] == x.iloc[:100].max()


def test_differential_expression() -> None:
    matrix = pd.read_csv(ROOT / "ext_mat.csv", index_col=0)
    matrix.columns = matrix.columns.astype(str)
    groups = pd.read_csv(ROOT / "ext_group.csv").set_index("cell")["group"]
    diff = pd.read_csv(ROOT / "ext_diff.csv")
    result = get_differential_genes(matrix, groups, verbose=False)
    for group in ("group1", "group2"):
        expected = set(diff.loc[diff["group"] == group, "gene"])
        significant = set(result[group].index[result[group]["Z"] > 3])
        assert len(significant & expected) == 100
