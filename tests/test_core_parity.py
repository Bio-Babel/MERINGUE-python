"""Golden R/Python parity tests for core statistics, neighbors, and native kernels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meringue import correlation, spatial
from meringue._kernels import get_spatial_patterns_c, moran_test_c, spatial_cross_cor_c, spatial_cross_cor_matrix_c, unitize_c

REFERENCE = Path(__file__).resolve().parent / "data" / "step8_core" / "core_reference.json"


def _numbers(payload: dict) -> np.ndarray:
    if isinstance(payload["value"], dict):
        payload = payload["value"]
    values = np.asarray(payload["value"], dtype=float)
    kinds = np.asarray(payload["kind"], dtype=object)
    values[np.isin(kinds, ["na", "nan"])] = np.nan
    values[kinds == "pos_inf"] = np.inf
    values[kinds == "neg_inf"] = -np.inf
    return values


def _ids(value: object) -> list:
    return [] if value is None or value == {} else value if isinstance(value, list) else [value]


def _frame(payload: dict) -> pd.DataFrame:
    if payload.get("type") == "data_frame":
        names = _ids(payload["names"])
        columns = payload["columns"]
        if isinstance(columns, dict):
            columns = [columns[name] for name in names]
        return pd.DataFrame({name: _numbers(value) for name, value in zip(names, columns)}, index=_ids(payload["rows"]))
    values = _numbers(payload).reshape(payload["dim"], order="F")
    if not payload.get("rows") and not payload.get("cols"):
        return pd.DataFrame(values)
    return pd.DataFrame(values, index=_ids(payload["rows"]), columns=_ids(payload["cols"]))


def _vector(payload: dict) -> pd.Series:
    return pd.Series(_numbers(payload), index=_ids(payload.get("names")))


def _inputs(case: dict) -> dict:
    return {name: _frame(value) if value.get("type") == "matrix" else _vector(value) for name, value in (case["inputs"].items() if isinstance(case["inputs"], dict) else [])}


def _assert_output(expected: dict, actual: object, label: str) -> None:
    if "error" in expected:
        pytest.skip(f"R error contract for {label}: {expected['error']}")
    if expected["type"] == "matrix":
        pd.testing.assert_frame_equal(_frame(expected), actual, check_dtype=False, check_index_type=False, rtol=1e-12, atol=1e-12, obj=label)
    elif expected["type"] == "data_frame":
        frame = _frame(expected)
        pd.testing.assert_frame_equal(frame, actual, check_dtype=False, check_index_type=False, rtol=1e-12, atol=1e-12, obj=label)
    elif expected["type"] == "vector":
        pd.testing.assert_series_equal(_vector(expected), pd.Series(actual, index=_ids(expected.get("names"))), check_dtype=False, check_names=False, rtol=1e-12, atol=1e-12, obj=label)
    elif expected["type"] == "character":
        assert list(actual) == expected["value"]
    else:
        raise AssertionError(expected)


def _call(name: str, inputs: dict, case_name: str = "") -> object:
    x, y, w = inputs.get("x"), inputs.get("y"), inputs.get("w")
    mat = inputs.get("mat")
    if mat is None and "w" in inputs:
        mat = _frame(CASES["regular"]["inputs"]["mat"])
    if name == "moran": return correlation.moran_test(x, w)
    if name == "moran_less": return correlation.moran_test(x, w, "less")
    if name == "moran_two": return correlation.moran_test(x, w, "two.sided")
    if name in {"moran_dep", "dep"}: return correlation.moran_test_deprecated(x, w)
    if name == "lisa": return correlation.lisa_test(x, w)
    if name == "signed": return correlation.signed_lisa(x, w)
    if name == "scc": return correlation.spatial_cross_cor(x, y if y is not None else x, w)
    if name in {"matrix", "scc_matrix"}: return correlation.spatial_cross_cor_matrix(mat, w)
    if name == "patterns":
        if w is None:
            w = spatial.get_spatial_neighbors(inputs["pos"])
        return spatial.get_spatial_patterns(mat, w, "two.sided" if case_name == "regular" else "greater", verbose=False)
    if name == "icc": return correlation.inter_cell_type_spatial_cross_cor(x, y, x.index[:4], x.index[4:], w)
    if name == "moran_perm": return correlation.moran_permutation_test(x, w, n=20, seed=7)
    if name == "scc_test": return correlation.spatial_cross_cor_test(x, y, w, n=20)
    if name in {"filter", "filter_details"}:
        results = spatial.get_spatial_patterns(mat, w, verbose=False)
        output = spatial.filter_spatial_patterns(mat, results, w, verbose=False, details=name == "filter_details")
        # The archived R fixture predates the supervisor-requested empty
        # minPercentCells column; test_gaps_spatial_neighbors covers that contract.
        if name == "filter_details":
            output = output.drop(columns="minPercentCells", errors="ignore")
        return output
    if name == "neighbors": return spatial.get_spatial_neighbors(inputs["pos"])
    if name == "filtered": return spatial.get_spatial_neighbors(inputs["pos"], filter_dist=.5, binary=False)
    if name == "test": return correlation.spatial_cross_cor_tor_test(x, y, inputs["pos"], n=5)
    if name == "pv_lesser": return correlation.get_pv(1, 0, 1, "lesser")
    if name == "pv": return correlation.get_pv(np.array([-2., 0., 2.]), 0, np.array([1., 0., 1.]), "two.sided")
    raise KeyError(name)


CASES = json.loads(REFERENCE.read_text())


@pytest.mark.parametrize("case_name", list(CASES))
def test_live_r_core_cases(case_name: str) -> None:
    case = CASES[case_name]
    inputs = _inputs(case)
    for name, expected in case["calls"].items():
        try:
            actual = _call(name, inputs, case_name)
        except Exception as error:  # noqa: BLE001 - compare error contracts explicitly
            assert "error" in expected, f"{case_name}:{name} raised {error!r}"
        else:
            assert "error" not in expected, f"{case_name}:{name} should error, got {actual!r}"
            _assert_output(expected, actual, f"{case_name}:{name}")


def test_native_against_public_oracles() -> None:
    case = CASES["regular"]
    inputs = _inputs(case)
    weight = inputs["w"].to_numpy()
    unitized = unitize_c(weight)
    sums = weight.sum(axis=1)
    sums[sums == 0] = 1
    np.testing.assert_allclose(unitized, weight / sums[:, None], rtol=1e-12, atol=1e-12)
    expected = _frame(case["calls"]["scc_matrix"])
    np.testing.assert_allclose(spatial_cross_cor_matrix_c(inputs["mat"], weight), expected.to_numpy(), rtol=1e-12, atol=1e-12)
    expected_moran = _vector(case["calls"]["moran"])[:3].to_numpy()
    np.testing.assert_allclose(moran_test_c(inputs["x"], weight), expected_moran, rtol=1e-12, atol=1e-12)
    native = spatial_cross_cor_c(inputs["x"], inputs["y"], weight)
    assert np.isnan(native), "native SCC must propagate NA unlike public scalar SCC"
    np.testing.assert_allclose(get_spatial_patterns_c(inputs["mat"], weight), _frame(CASES["missing"]["calls"]["patterns"])[["observed", "expected", "sd"]], rtol=1e-12, atol=1e-12)


def test_public_scalar_scc_na_removal_differs_from_native() -> None:
    case = CASES["missing"]
    inputs = _inputs(case)
    weight = inputs["w"].fillna(0)
    assert np.isfinite(correlation.spatial_cross_cor(inputs["x"], inputs["y"], weight))
    assert np.isnan(spatial_cross_cor_c(inputs["x"], inputs["y"], inputs["w"].to_numpy()))


def test_get_pv_rejects_lesser() -> None:
    with pytest.raises(ValueError):
        correlation.get_pv(1, 0, 1, "lesser")
