"""Hybrid tree-cut branches that reassign objects within a dendrogram branch.

Both cases are synthetic correlation matrices. ``r_groups.json`` holds the labels from
R ``dynamicTreeCut::cutreeDynamic`` on ``hclust(d, "ward.D")``, called as in
``MERINGUE::groupSigSpatialPatterns``. The first case reassigns a small cluster, the
second a leftover unlabeled gene; both used ``np.in1d``, which NumPy 2.4 removed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meringue import group_sig_spatial_patterns

DATA = Path(__file__).parent / "data" / "dynamic_tree_cut"
CASES = json.loads((DATA / "r_groups.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=[case["file"] for case in CASES])
def test_within_branch_reassignment_matches_r(case) -> None:
    scc = pd.read_csv(DATA / case["file"], index_col=0)
    cells = [f"c{i}" for i in range(6)]
    rng = np.random.default_rng(0)
    mat = pd.DataFrame(rng.random((len(scc), 6)), index=scc.index, columns=cells)
    pos = pd.DataFrame(rng.random((6, 2)), index=cells, columns=["x", "y"])
    result = group_sig_spatial_patterns(
        pos, mat, scc, hclust_method="ward.D", deep_split=case["deep_split"],
        min_cluster_size=case["min_cluster_size"], plot=False, verbose=False,
    )
    assert [int(group) for group in result["groups"]] == case["groups"]
