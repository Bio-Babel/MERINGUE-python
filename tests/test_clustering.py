"""Self-contained clustering tests against live R/igraph references.

R 4.4.3, igraph 2.3.4, and RANN 2.6.2 generated the expected simplified edge
lists and modularities.  No test invokes R or reads probe artifacts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from meringue.clustering import (
    get_clusters,
    get_spatially_informed_clusters,
)


@pytest.fixture
def pcs() -> pd.DataFrame:
    """Twelve PC vectors with exact duplicates and equal-distance ties."""
    return pd.DataFrame(
        {
            "PC1": [0, 0, 0, 1, 1, 2, 2, 2, 3, 4, 4, 4],
            "PC2": [0, 0, 0, 2, 2, 1, 3, 3, 0, 1, 1, 1],
        },
        index=pd.Index([f"p{i}" for i in range(1, 13)], name="cell"),
    )


@pytest.fixture
def spatial_weight() -> pd.DataFrame:
    """Asymmetric edge-count adjacency with a four-cell connected graph."""
    return pd.DataFrame(
        [[0, 1, 2, 0], [1, 0, 0, 3], [2, 0, 0, 0], [0, 3, 0, 0]],
        index=list("abcd"), columns=list("abcd"), dtype=float,
    )


def adjusted_rand_index(left: np.ndarray, right: np.ndarray) -> float:
    """Compute ARI without adding scikit-learn as a runtime dependency."""
    left, right = np.asarray(left), np.asarray(right)
    if np.array_equal(left, right):
        return 1.0
    if len(np.unique(left)) == len(np.unique(right)) == 1:
        return 1.0
    if len(np.unique(left)) == 1 or len(np.unique(right)) == 1:
        return 0.0
    table = pd.crosstab(left, right).to_numpy()
    choose_two = table * (table - 1) / 2
    rows, columns = table.sum(axis=1), table.sum(axis=0)
    row_pairs = (rows * (rows - 1) / 2).sum()
    column_pairs = (columns * (columns - 1) / 2).sum()
    expected = row_pairs * column_pairs / (len(left) * (len(left) - 1) / 2)
    return float((choose_two.sum() - expected) / ((row_pairs + column_pairs) / 2 - expected))


def assert_graph(
    graph: object, expected: list[tuple[int, int, float]]
) -> None:
    """Assert exact edge order, endpoints, weights, and named vertices."""
    actual = [
        (int(a) + 1, int(b) + 1, float(weight))
        for (a, b), weight in zip(
            graph.get_edgelist(), graph.es["weight"], strict=True
        )
    ]
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
        rtol=1e-12, atol=1e-12,
    )
    assert list(graph.vs["name"]) == [str(i) for i in range(1, graph.vcount() + 1)]


@pytest.mark.parametrize(
    ("weighted", "k", "edges", "modularity", "labels"),
    [
        (
            False, 2,
            [(1, 2, 1), (1, 3, 1), (2, 3, 2), (4, 5, 2), (6, 9, 1),
             (7, 8, 2), (9, 11, 1), (10, 11, 1), (10, 12, 2), (11, 12, 1)],
            0.693877551020408, [1, 1, 1, 2, 2, 3, 4, 4, 3, 3, 3, 3],
        ),
        (
            False, 3,
            [(1, 2, 2), (1, 3, 2), (2, 3, 2), (4, 5, 2), (4, 6, 2),
             (4, 7, 1), (4, 8, 1), (5, 6, 1), (6, 9, 1), (7, 8, 2),
             (9, 11, 1), (9, 12, 1), (10, 11, 2), (10, 12, 2), (11, 12, 2)],
            0.613715277777778, [1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3],
        ),
        (
            True, 2,
            [(1, 2, 1), (1, 3, 1), (2, 3, 2), (4, 5, 2),
             (6, 9, 1 / (1 + np.sqrt(2))), (7, 8, 2),
             (9, 11, 1 / (1 + np.sqrt(2))), (10, 11, 1), (10, 12, 2),
             (11, 12, 1)],
            0.712498465492309, [1, 1, 1, 2, 2, 3, 4, 4, 3, 3, 3, 3],
        ),
        (
            True, 3,
            [(1, 2, 2), (1, 3, 2), (2, 3, 2), (4, 5, 2),
             (4, 6, 0.828427124746190),
             (4, 7, 1 / (1 + np.sqrt(2))), (4, 8, 1 / (1 + np.sqrt(2))),
             (5, 6, 1 / (1 + np.sqrt(2))), (6, 9, 1 / (1 + np.sqrt(2))),
             (7, 8, 2), (9, 11, 1 / (1 + np.sqrt(2))),
             (9, 12, 1 / (1 + np.sqrt(2))), (10, 11, 2), (10, 12, 2),
             (11, 12, 2)],
            0.650802661558131, [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 4],
        ),
    ],
)
def test_clusters_exact_graph_modularity_and_ari(
    pcs: pd.DataFrame, weighted: bool, k: int,
    edges: list[tuple[int, int, float]], modularity: float, labels: list[int],
) -> None:
    details = get_clusters(pcs, k, weight=weighted, verbose=True, details=True)
    assert_graph(details["g"], edges)
    assert details["mod"] == pytest.approx(modularity, abs=1e-12)
    assert adjusted_rand_index(details["com"].astype(int), np.asarray(labels)) >= 0.99
    ordinary = get_clusters(pcs, k, weight=weighted)
    assert isinstance(ordinary, pd.Series)
    assert isinstance(ordinary.dtype, pd.CategoricalDtype)
    assert not ordinary.dtype.ordered
    pdt.assert_index_equal(ordinary.index, pcs.index)
    np.testing.assert_array_equal(ordinary.astype(int), details["com"].astype(int))


def test_clusters_k1_and_custom_method(pcs: pd.DataFrame) -> None:
    details = get_clusters(pcs, 1, verbose=True, details=True)
    assert_graph(
        details["g"],
        [(1, 3, 1), (2, 3, 1), (4, 5, 1), (7, 8, 1),
         (10, 11, 1), (10, 12, 1)],
    )
    custom = get_clusters(
        pcs, 2,
        method=lambda graph: np.zeros(graph.vcount(), dtype=np.int64),
        verbose=True, details=True,
    )
    assert set(custom["com"].astype(int)) == {0}
    assert custom["mod"] == pytest.approx(0.0, abs=1e-15)


def test_clusters_errors(pcs: pd.DataFrame, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(RuntimeError, match="object 'mod' not found"):
        get_clusters(pcs, 2, details=True)
    with pytest.raises(ValueError, match="differing number of rows: 0, 12"):
        get_clusters(pcs, 0)
    with pytest.raises(RuntimeError, match="TRUE/FALSE"):
        get_clusters(pcs, 0, weight=True)
    with pytest.raises(ValueError, match="more nearest neighbours"):
        get_clusters(pcs, 13)
    with pytest.raises(ValueError, match="more nearest neighbours"):
        get_clusters(pcs.iloc[:0], 1)
    with pytest.raises(RuntimeError, match="TRUE/FALSE"):
        get_clusters(pcs.iloc[:1], 1, verbose=True)
    missing = pcs.copy()
    missing.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NA/NaN/Inf"):
        get_clusters(missing, 2)
    get_clusters(pcs, 2, verbose=True)
    output = capsys.readouterr().out
    assert "finding approximate nearest neighbors ..." in output
    assert "graph modularity:" in output


@pytest.mark.parametrize(
    ("case", "edges", "modularity"),
    [
        (
            "binary",
            [(1, 2, 1.5), (1, 3, 1.5), (2, 3, 8 / 3), (3, 4, 1.25)],
            0.0,
        ),
        (
            "alpha0",
            [(1, 2, 2.0), (1, 3, 2.0), (2, 3, 3.0), (3, 4, 4 / 3)],
            0.0,
        ),
        (
            "directed",
            [(1, 2, 1.5), (1, 3, 4 / 3), (2, 3, 3.0), (3, 4, 1.0)],
            0.0,
        ),
        (
            "directed_inf",
            [(1, 2, 1.5), (1, 3, 4 / 3), (2, 3, 3.0), (3, 4, 1.0)],
            0.0,
        ),
        (
            "k1",
            [(1, 3, 1.5), (2, 3, 4 / 3)],
            0.0,
        ),
    ],
)
def test_spatial_graph_weights_match_live_r(
    pcs: pd.DataFrame, spatial_weight: pd.DataFrame, case: str,
    edges: list[tuple[int, int, float]], modularity: float,
) -> None:
    weight = spatial_weight.copy()
    kwargs: dict[str, object] = {}
    if case in {"directed", "directed_inf"}:
        weight = pd.DataFrame(0.0, index=list("abcd"), columns=list("abcd"))
        # 0.25 is an edge count below one and creates no c->d edge in igraph.
        weight.iloc[0, 1], weight.iloc[1, 2], weight.iloc[2, 3] = 5, 1, 0.25
        if case == "directed_inf":
            weight.iloc[2, 3] = np.inf
    if case == "alpha0":
        kwargs["alpha"] = 0
    result = get_spatially_informed_clusters(
        pcs.iloc[:4], weight, 1 if case == "k1" else 2,
        verbose=True, details=True, **kwargs,
    )
    assert_graph(result["g"], edges)
    assert result["mod"] == pytest.approx(modularity, abs=1e-12)
    if case == "k1":
        assert adjusted_rand_index(result["com"].astype(int), [1, 1, 1, 2]) == 1.0
    else:
        assert set(result["com"].astype(int)) == {1}


def test_spatial_disconnected_and_negative_adjacency(
    pcs: pd.DataFrame, spatial_weight: pd.DataFrame
) -> None:
    disconnected = spatial_weight.copy()
    disconnected.iloc[2, 3] = disconnected.iloc[3, 2] = 1
    result = get_spatially_informed_clusters(
        pcs.iloc[:4], disconnected, 2, verbose=True, details=True
    )
    assert_graph(
        result["g"],
        [(1, 2, 1.5), (1, 3, 1.5), (2, 3, 8 / 3), (3, 4, 1.5)],
    )
    negative = spatial_weight.copy()
    negative.iloc[0, 1] = -1
    with pytest.raises(ValueError, match="Edge counts should be non-negative"):
        get_spatially_informed_clusters(pcs.iloc[:4], negative, 2)


def test_spatial_errors(pcs: pd.DataFrame, spatial_weight: pd.DataFrame) -> None:
    with pytest.raises(RuntimeError, match="object 'mod' not found"):
        get_spatially_informed_clusters(pcs.iloc[:4], spatial_weight, 2, details=True)
    missing = spatial_weight.copy()
    missing.iloc[0, 1] = np.nan
    with pytest.raises(ValueError, match="adjacency matrix contains NAs"):
        get_spatially_informed_clusters(pcs.iloc[:4], missing, 2)
    with pytest.raises(ValueError, match="more nearest neighbours"):
        get_spatially_informed_clusters(pcs.iloc[:0], spatial_weight, 1)
    with pytest.raises(ValueError, match="invalid vertex names"):
        get_spatially_informed_clusters(pcs, spatial_weight, 2)
    with pytest.raises(ValueError, match="subscript out of bounds"):
        get_spatially_informed_clusters(pcs.iloc[:4], spatial_weight, 0)
