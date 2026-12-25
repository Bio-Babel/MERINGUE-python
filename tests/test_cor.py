"""Ported from R/tests/testthat/testCor.R with exact R-generated inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from meringue._compat.rng import r_permute, set_seed
from meringue.correlation import spatial_cross_cor
from meringue.neighbors import get_inter_cell_type_weight
from meringue.spatial import get_spatial_neighbors

ROOT = Path(__file__).resolve().parent / "data" / "step8_core"


def test_simulate_inter_cell_type_spatial_cross_correlation_tests() -> None:
    pos = pd.read_csv(ROOT / "cor_pos.csv", index_col=0)
    pos.columns = ["x", "y"]
    pos.index = pos.index.astype(str)
    expression = pd.read_csv(ROOT / "cor_expression.csv").set_index("cell")
    expression.index = expression.index.astype(str)
    ct_a = pd.read_csv(ROOT / "cor_ctA.csv")["cell"].astype(str).tolist()
    ct_b = pd.read_csv(ROOT / "cor_ctB.csv")["cell"].astype(str).tolist()
    weight = pd.read_csv(ROOT / "cor_weight.csv", index_col=0)
    weight.index = weight.columns = weight.index.astype(str)
    weight_ic = get_inter_cell_type_weight(ct_a, ct_b, weight, pos, plot=False)
    pd.testing.assert_frame_equal(weight_ic, weight)
    weight = get_spatial_neighbors(pos, filter_dist=1)
    weight_ic = get_inter_cell_type_weight(ct_a, ct_b, weight, pos, plot=False)
    gexp_a, gexp_b = expression["A"], expression["B"]
    correlation = pearsonr(gexp_a, gexp_b).statistic
    score = spatial_cross_cor(gexp_a, gexp_b, weight_ic)
    null = []
    for i in range(1, 1001):
        set_seed(i)
        ar, br = gexp_a.copy(), gexp_b.copy()
        ar.index = gexp_a.index.to_numpy()[r_permute(len(ar))]
        br.index = gexp_b.index.to_numpy()[r_permute(len(br))]
        null.append(spatial_cross_cor(ar, br, weight_ic))
    assert score > correlation
    assert score > np.mean(null)
