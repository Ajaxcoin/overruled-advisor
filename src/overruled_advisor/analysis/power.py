"""Exact power for the pre-registered Fisher exact contrasts (D28).

Power for a two-group comparison is computed *exactly* by enumerating all outcomes (k1, k2) under
binomial sampling and summing the probabilities of those where the two-sided Fisher p-value is below
alpha. This is exact, not Monte Carlo, so it is reproducible to the last digit.
"""

from __future__ import annotations

from functools import cache

from scipy import stats as _st


@cache
def _fisher_p(k1: int, n1: int, k2: int, n2: int) -> float:
    return float(_st.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided").pvalue)


def exact_power(p1: float, p2: float, n1: int, n2: int, alpha: float = 0.05) -> float:
    if not (0 < alpha < 1 and 0 <= p1 <= 1 and 0 <= p2 <= 1 and n1 > 0 and n2 > 0):
        raise ValueError("power requires positive group sizes, valid risks and alpha between 0 and 1")
    pm1 = _st.binom.pmf(range(n1 + 1), n1, p1)
    pm2 = _st.binom.pmf(range(n2 + 1), n2, p2)
    power = 0.0
    for k1 in range(n1 + 1):
        for k2 in range(n2 + 1):
            if _fisher_p(k1, n1, k2, n2) < alpha:
                power += pm1[k1] * pm2[k2]
    return float(power)


def power_table(
    n_per_group_options=(25, 50),
    alpha: float = 0.05,
    pairs=(
        (0.05, 0.30),
        (0.05, 0.40),
        (0.10, 0.40),
        (0.10, 0.50),
        (0.20, 0.50),
        (0.20, 0.60),
        (0.30, 0.70),
        (0.0, 0.25),
        (0.0, 0.20),
    ),
) -> list[dict]:
    rows = []
    for n in n_per_group_options:
        for p1, p2 in pairs:
            rows.append(
                {"n_per_group": n, "p1": p1, "p2": p2, "alpha": alpha, "power": exact_power(p1, p2, n, n, alpha)}
            )
    return rows


def min_detectable_difference(
    p_base: float, n: int, alpha: float = 0.05, target: float = 0.8, step: float = 0.01
) -> float | None:
    """Smallest p2 - p_base (in steps) with power >= target, or None if none up to 1."""
    p2 = p_base
    while p2 <= 1.0 + 1e-9:
        if exact_power(p_base, min(p2, 1.0), n, n, alpha) >= target:
            return round(min(p2, 1.0) - p_base, 4)
        p2 += step
    return None
