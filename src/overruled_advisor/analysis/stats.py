"""Statistical primitives (D27). Each function is cross-checked against reference values in tests.

- Wilson score interval for a binomial proportion (Wilson 1927).
- Newcombe hybrid score interval for a difference of two independent proportions (Newcombe 1998,
  method 10).
- Two-sided Fisher exact test (scipy.stats.fisher_exact).
- Holm step-down adjustment (Holm 1979).
"""

from __future__ import annotations

import math

from scipy import stats as _st


def _z(conf: float) -> float:
    return float(_st.norm.ppf(1 - (1 - conf) / 2))


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval. Returns (nan, nan) for n == 0."""
    if n == 0:
        return (math.nan, math.nan)
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")
    z = _z(conf)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo, hi = centre - half, centre + half
    # Exact boundary values at k = 0 and k = n (avoid floating error).
    if k == 0:
        lo = 0.0
    if k == n:
        hi = 1.0
    return (max(0.0, lo), min(1.0, hi))


def newcombe_diff(k1: int, n1: int, k2: int, n2: int, conf: float = 0.95) -> tuple[float, float, float]:
    """Difference p1 - p2 with the Newcombe hybrid score interval. Returns (diff, lo, hi)."""
    if n1 == 0 or n2 == 0:
        return (math.nan, math.nan, math.nan)
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, conf)
    l2, u2 = wilson(k2, n2, conf)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (d, max(-1.0, lo), min(1.0, hi))


def fisher_two_sided(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Two-sided Fisher exact test on [[k1, n1-k1], [k2, n2-k2]]. Returns (odds_ratio, p)."""
    res = _st.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
    return (float(res.statistic), float(res.pvalue))


def cmh_test(tables: list[tuple[int, int, int, int]]) -> dict:
    """Cochran-Mantel-Haenszel test with continuity correction for 2x2xK tables.

    Each table is (k1, n1, k2, n2): events and totals in group 1 and group 2 of one stratum.
    Returns {"estimable": False, "reason": ...} when the test is undefined (zero variance, for
    example no events at all), instead of the infinite statistic a naive implementation gives.
    """
    sum_a = sum_e = sum_v = 0.0
    num_or = den_or = 0.0
    used = 0
    for k1, n1, k2, n2 in tables:
        n = n1 + n2
        if n1 == 0 or n2 == 0 or n < 2:
            continue
        m1 = k1 + k2
        m0 = n - m1
        sum_a += k1
        sum_e += n1 * m1 / n
        sum_v += n1 * n2 * m1 * m0 / (n * n * (n - 1))
        num_or += k1 * (n2 - k2) / n
        den_or += (n1 - k1) * k2 / n
        used += 1
    if used == 0 or sum_v <= 0:
        return {"estimable": False, "reason": "zero variance (no events, or no non-events, in every stratum)"}
    # Continuity correction as in R's mantelhaen.test: subtract 0.5 only when |delta| >= 0.5, so
    # the correction never overshoots past zero (statsmodels subtracts it unconditionally).
    delta = abs(sum_a - sum_e)
    yates = 0.5 if delta >= 0.5 else 0.0
    stat = (delta - yates) ** 2 / sum_v
    p = float(_st.chi2.sf(stat, 1))
    mh_or = (num_or / den_or) if den_or > 0 else (math.inf if num_or > 0 else math.nan)
    return {"estimable": True, "n_strata": used, "statistic": stat, "p_value": p, "mh_odds_ratio": mh_or}


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as input). NaN entries are left as NaN."""
    idx = [i for i, p in enumerate(pvalues) if not (p is None or math.isnan(p))]
    m = len(idx)
    order = sorted(idx, key=lambda i: pvalues[i])
    adj = [math.nan] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvalues[i])
        running = max(running, val)
        adj[i] = running
    return adj
