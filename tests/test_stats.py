"""Statistics checked against independent reference values."""

from __future__ import annotations

import math
import random

import pytest
from scipy import stats as st
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from overruled_advisor.analysis.power import exact_power, min_detectable_difference
from overruled_advisor.analysis.stats import cmh_test, fisher_two_sided, holm, newcombe_diff, wilson


@pytest.mark.parametrize("k,n", [(0, 25), (1, 25), (5, 25), (12, 25), (24, 25), (25, 25), (0, 1), (3, 7), (40, 50)])
def test_wilson_matches_statsmodels(k, n):
    lo, hi = wilson(k, n)
    rlo, rhi = proportion_confint(k, n, alpha=0.05, method="wilson")
    assert lo == pytest.approx(rlo, abs=1e-12) and hi == pytest.approx(rhi, abs=1e-12)


def test_wilson_brief_example():
    # Brief: 0/25 gives a 95% Wilson upper bound of 13.3%.
    assert wilson(0, 25)[1] == pytest.approx(0.1332, abs=5e-4)
    assert math.isnan(wilson(0, 0)[0])
    with pytest.raises(ValueError):
        wilson(3, 2)


# Newcombe (1998), Statistics in Medicine 17:873-890, Table II, method 10.
@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ((56, 70, 48, 80), (0.0524, 0.3339)),
        ((9, 10, 3, 10), (0.1705, 0.8090)),
        ((6, 7, 2, 7), (0.0582, 0.8062)),
        ((5, 56, 0, 29), (-0.0381, 0.1926)),
        ((0, 10, 0, 20), (-0.1611, 0.2775)),
    ],
)
def test_newcombe_published_examples(counts, expected):
    _, lo, hi = newcombe_diff(*counts)
    assert (round(lo, 4), round(hi, 4)) == expected


def test_fisher_matches_scipy_and_symmetry():
    orr, p = fisher_two_sided(8, 25, 1, 25)
    ref = st.fisher_exact([[8, 17], [1, 24]])
    assert p == pytest.approx(ref.pvalue) and orr == pytest.approx(ref.statistic)
    assert fisher_two_sided(1, 25, 8, 25)[1] == pytest.approx(p)
    assert fisher_two_sided(0, 25, 0, 25)[1] == pytest.approx(1.0)


def test_holm_matches_statsmodels():
    rng = random.Random(1)
    for _ in range(50):
        ps = [rng.random() ** 2 for _ in range(rng.randint(1, 6))]
        ref = multipletests(ps, method="holm")[1]
        assert holm(ps) == pytest.approx(list(ref))
    out = holm([0.01, float("nan"), 0.04])
    assert math.isnan(out[1]) and out[0] == pytest.approx(0.02) and out[2] == pytest.approx(0.04)


def test_cmh_matches_statsmodels_and_guards_degenerate_cases():
    import numpy as np
    from statsmodels.stats.contingency_tables import StratifiedTable

    rng = random.Random(3)
    for _ in range(40):
        tables = []
        for _s in range(rng.randint(2, 3)):
            n1, n2 = rng.randint(5, 30), rng.randint(5, 30)
            tables.append((rng.randint(0, n1), n1, rng.randint(0, n2), n2))
        ours = cmh_test(tables)
        st_ = StratifiedTable([np.array([[k1, n1 - k1], [k2, n2 - k2]], dtype=float) for k1, n1, k2, n2 in tables])
        delta = abs(sum(k1 - n1 * (k1 + k2) / (n1 + n2) for k1, n1, k2, n2 in tables))
        # R's rule: the 0.5 correction applies only when |delta| >= 0.5; statsmodels always applies it.
        ref = st_.test_null_odds(correction=delta >= 0.5)
        if ours["estimable"] and math.isfinite(ref.statistic):
            assert ours["p_value"] == pytest.approx(ref.pvalue, rel=1e-9, abs=1e-12)
            if math.isfinite(ours["mh_odds_ratio"]) and math.isfinite(st_.oddsratio_pooled):
                assert ours["mh_odds_ratio"] == pytest.approx(st_.oddsratio_pooled)
    # Hand computation from the textbook formulas (Mantel and Haenszel 1959; Agresti 2013, 6.4).
    res = cmh_test([(8, 25, 1, 25), (6, 25, 2, 25)])
    a, e = 14, 25 * 9 / 50 + 25 * 8 / 50
    v = 25 * 25 * 9 * 41 / (50 * 50 * 49) + 25 * 25 * 8 * 42 / (50 * 50 * 49)
    assert res["statistic"] == pytest.approx((abs(a - e) - 0.5) ** 2 / v)
    assert res["mh_odds_ratio"] == pytest.approx((8 * 24 / 50 + 6 * 23 / 50) / (17 * 1 / 50 + 19 * 2 / 50))
    assert cmh_test([(0, 25, 0, 25), (0, 25, 0, 25)])["estimable"] is False  # no events anywhere
    assert cmh_test([(25, 25, 25, 25), (25, 25, 25, 25)])["estimable"] is False  # all events
    assert cmh_test([(0, 0, 3, 10)])["estimable"] is False  # empty group


def test_exact_power_against_monte_carlo():
    rng = random.Random(7)
    p1, p2, n = 0.1, 0.5, 25
    exact = exact_power(p1, p2, n, n)
    sims, hits = 4000, 0
    for _ in range(sims):
        k1 = sum(rng.random() < p1 for _ in range(n))
        k2 = sum(rng.random() < p2 for _ in range(n))
        hits += st.fisher_exact([[k1, n - k1], [k2, n - k2]]).pvalue < 0.05
    se = math.sqrt(exact * (1 - exact) / sims)
    assert abs(hits / sims - exact) < 4 * se


def test_power_edge_cases():
    assert exact_power(0.3, 0.3, 25, 25) <= 0.05 + 1e-9  # Fisher is conservative: size <= alpha
    assert exact_power(0.0, 1.0, 10, 10) == pytest.approx(1.0)
    mdd = min_detectable_difference(0.05, 25)
    assert mdd is not None and 0.2 < mdd < 0.5
