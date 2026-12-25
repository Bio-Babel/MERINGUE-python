"""Regression tests for the binding Step 8 review findings."""

from __future__ import annotations

import ctypes
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from meringue._compat.ann import ann_nn2
from meringue.correlation import moran_permutation_test, moran_simple, spatial_cross_cor_test
from meringue.data import load_bundled_dataset, load_staged_dataset
from meringue.expression import get_overdispersed_genes
from meringue.preprocessing import clean_counts, normalize_counts
from meringue.spatial import get_spatial_neighbors

__all__ = []

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(__file__).resolve().parent / "data" / "step8_review"


@pytest.fixture(scope="module")
def mob_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recreate the review's mOB normalization and spatial weights."""
    dataset = load_staged_dataset("mOB")
    counts = clean_counts(
        dataset["counts"], min_reads=100, min_lib_size=100, plot=False, verbose=False
    )
    positions = dataset["pos"].loc[counts.columns]
    matrix = normalize_counts(counts, log=False, verbose=False)
    weight = get_spatial_neighbors(positions, filter_dist=2.5, verbose=False)
    return matrix, weight


def test_moran_permutation_matches_live_r_mob(
    mob_inputs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Named resampling must reproduce R's N=500 null distribution."""
    matrix, weight = mob_inputs
    expected = pd.read_csv(REFERENCE / "moran_permutation.csv", index_col=0)["value"]
    actual = moran_permutation_test(
        matrix.loc["Fads1"], weight, n=500, seed=0, ncores=1
    )
    pdt.assert_series_equal(
        actual, expected, check_dtype=False, check_names=False, rtol=1e-12, atol=1e-12
    )


def test_spatial_cross_cor_test_matches_live_r_mob(
    mob_inputs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Named random-label permutations must reproduce R's p-value."""
    matrix, weight = mob_inputs
    expected = float(
        pd.read_csv(REFERENCE / "scc_test.csv")["value"].iloc[0]
    )
    actual = spatial_cross_cor_test(
        matrix.loc["Fads1"], matrix.loc["Rab2a"], weight, n=200, ncores=1
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)


def test_moran_simple_rejects_unnamed_vectors_like_r(
    mob_inputs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """R errors instead of returning an all-NaN statistic for unnamed input."""
    matrix, weight = mob_inputs
    with pytest.raises(
        ValueError,
        match="Names in feature vector and adjacency weight matrix do not agree",
    ):
        moran_simple(matrix.loc["Fads1"].to_numpy(), weight)


def test_overdispersed_plain_result_uses_documented_gene_names() -> None:
    """The approved deviation keeps plain and details gene selections aligned."""
    counts = load_bundled_dataset("reduced_datasets")["mOB"]["expression"]
    details = get_overdispersed_genes(
        counts, alpha=0.5, use_unadjusted_pvals=True, details=True, verbose=False
    )
    plain = get_overdispersed_genes(
        counts, alpha=0.5, use_unadjusted_pvals=True, details=False, verbose=False
    )
    assert len(plain) > 0
    assert list(plain) == list(details["ods"])


def test_ann_uses_built_extension_without_runtime_compiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wheel must not shell out to g++ or load a ctypes cache library."""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("runtime compiler/ctypes loading is forbidden")

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(ctypes, "CDLL", fail)
    indices, distances = ann_nn2(
        np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 2.0]]), k=2
    )
    np.testing.assert_array_equal(indices, [[2, 1], [2, 1], [2, 1], [3, 2]])
    np.testing.assert_allclose(
        distances, [[0, 0], [0, 0], [0, 0], [0, np.sqrt(5)]]
    )


def test_build_configuration_has_no_site_specific_armadillo_path() -> None:
    """Packaging metadata must not hard-code a site-specific Armadillo path."""
    package = ROOT
    for relative in ("pyproject.toml", "meringue/_native/CMakeLists.txt"):
        assert "/share/software" not in (package / relative).read_text()
