"""Ported from R/tests/testthat/testCpp.R using the full bundled mOB dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meringue._compat.rng import set_seed
from meringue._compat.stats import r_sample as r_sample_int
from meringue.correlation import lisa_test, moran_test, moran_test_deprecated, spatial_cross_cor, spatial_cross_cor_matrix
from meringue.data import load_staged_dataset
from meringue.preprocessing import normalize_counts
from meringue.spatial import get_spatial_neighbors, get_spatial_patterns


@pytest.fixture(scope="module")
def mob():
    data = load_staged_dataset("mOB")
    matrix = normalize_counts(data["counts"], verbose=False)
    weight = get_spatial_neighbors(data["pos"])
    return matrix, weight


def _check_moran_i_c_functions(mob) -> None:
    matrix, weight = mob
    indices = r_sample_int(len(matrix), 100) - 1
    expected = np.array([moran_test_deprecated(matrix.iloc[i], weight).to_numpy() for i in indices])
    actual = np.array([moran_test(matrix.iloc[i], weight).to_numpy() for i in indices])
    pd.testing.assert_frame_equal(pd.DataFrame(actual[:, :3]), pd.DataFrame(expected[:, :3]), check_dtype=False, rtol=1e-12, atol=1e-12)
    # R's 1-pnorm and SciPy's ndtr differ in the last bits of the lower tail.
    np.testing.assert_allclose(actual[:, 3], expected[:, 3], rtol=1e-10, atol=1e-12)



def test_moran(mob) -> None:
    set_seed(0)
    """Match the R testthat description parsed as Moran (apostrophe truncation)."""
    _check_moran_i_c_functions(mob)

def test_spatial_cross_correlation_cpp_functions_compiled_and_works_as_expected(mob) -> None:
    set_seed(1)
    matrix, weight = mob
    indices = r_sample_int(len(matrix), 100) - 1
    selected = matrix.iloc[indices]
    scc = spatial_cross_cor_matrix(selected, weight)
    moran = np.array([moran_test(matrix.iloc[i], weight)["observed"] for i in indices])
    np.testing.assert_allclose(moran, np.diag(scc), rtol=1e-12, atol=1e-12)
    for i, j in [(0, 1), (1, 2), (19, 9)]:
        assert spatial_cross_cor(selected.iloc[i], selected.iloc[j], weight) == pytest.approx(scc.iloc[i, j], rel=1e-12, abs=1e-12)


def test_lisa_works_as_expected(mob) -> None:
    set_seed(0)
    matrix, weight = mob
    indices = r_sample_int(len(matrix), 10) - 1
    global_i = np.array([moran_test(matrix.iloc[i], weight)["observed"] for i in indices])
    local_i = np.array([lisa_test(matrix.iloc[i], weight)["observed"].mean() for i in indices])
    np.testing.assert_allclose(global_i, local_i, rtol=1e-12, atol=1e-12)


def test_get_spatial_patterns_works(mob) -> None:
    set_seed(0)
    matrix, weight = mob
    indices = r_sample_int(len(matrix), 10) - 1
    expected = np.array([moran_test(matrix.iloc[i], weight)["observed"] for i in indices])
    actual = get_spatial_patterns(matrix.iloc[indices], weight, verbose=False)
    np.testing.assert_allclose(actual["observed"], expected, rtol=1e-12, atol=1e-12)


def test_optimized_scc_matrix_matches_live_r(mob) -> None:
    set_seed(1)
    matrix, weight = mob
    indices = r_sample_int(len(matrix), 10) - 1
    actual = spatial_cross_cor_matrix(matrix.iloc[indices], weight)
    root = Path(__file__).resolve().parent / "data" / "step8_core"
    expected = pd.read_csv(root / "native_matrix_r.csv", index_col=0)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_index_type=False, check_column_type=False, rtol=1e-12, atol=1e-12)