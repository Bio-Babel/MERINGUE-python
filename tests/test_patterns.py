"""R-golden tests for pattern grouping and R-compatible hierarchical clustering."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meringue._compat.dynamictreecut import cutree_dynamic
from meringue._compat.hclust import as_dist, hclust
from meringue.data import load_staged_dataset
from meringue.spatial import group_sig_spatial_patterns

ROOT = Path(__file__).resolve().parent / "data" / "step8_core"


def _linkage(result: dict, expected: dict) -> None:
    np.testing.assert_array_equal(result["merge"], np.asarray(expected["merge"], dtype=int).reshape(-1, 2))
    np.testing.assert_allclose(result["height"], expected["height"], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(result["order"], np.asarray(expected["order"], dtype=int) - 1)
    assert list(result["labels"]) == expected["labels"]


@pytest.mark.parametrize("name", ["pattern_drosophila", "pattern_mOB", "pattern_mouseCoronal"])
def test_dynamic_tree_cut_exact_r_fixture(name: str) -> None:
    bundle = load_staged_dataset(name)
    expected_hc = bundle["hclust"]
    result = hclust(as_dist(bundle["distM"]), method=str(expected_hc["method"].iloc[0]), labels=expected_hc["labels"])
    np.testing.assert_array_equal(result["merge"], expected_hc["merge"].to_numpy())
    np.testing.assert_allclose(result["height"], expected_hc["height"], rtol=1e-12, atol=1e-12)
    labels = cutree_dynamic(result, bundle["distM"].to_numpy(), min_cluster_size=int(bundle["parameters"]["minClusterSize"].iloc[0]), deep_split=int(bundle["parameters"]["deepSplit"].iloc[0]))
    np.testing.assert_array_equal(labels, bundle["groups"].to_numpy())


@pytest.mark.parametrize("method", ["ward.D", "ward.D2", "single", "complete", "average", "mcquitty", "median", "centroid"])
def test_every_hclust_method_matches_live_r(method: str) -> None:
    expected = json.loads((ROOT / "hclust_methods_reference.json").read_text())[method]
    distance = pd.read_csv(ROOT / "hclust_distance.csv", index_col=0)
    result = hclust(as_dist(distance), method=method, labels=distance.index)
    _linkage(result, expected)


def test_group_sig_spatial_patterns_matches_live_r() -> None:
    bundle = load_staged_dataset("pattern_drosophila")
    result = group_sig_spatial_patterns(bundle["inputs"]["pos"], bundle["inputs"]["mat"], bundle["inputs"]["scc"], hclust_method="ward.D", deep_split=2, plot=False, verbose=False)
    reference = json.loads((ROOT / "pattern_group_reference.json").read_text())
    np.testing.assert_array_equal(result["hc"]["merge"], np.asarray(reference["merge"]))
    np.testing.assert_allclose(result["hc"]["height"], reference["height"], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(result["groups"].to_numpy(), np.asarray(reference["groups"], dtype=int))
    expected = pd.read_csv(ROOT / "pattern_prs.csv", index_col=0)
    actual = pd.DataFrame(result["prs"])
    expected.index = [str(value).removeprefix("X") for value in expected.index]
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_index_type=False, rtol=1e-12, atol=1e-12)
