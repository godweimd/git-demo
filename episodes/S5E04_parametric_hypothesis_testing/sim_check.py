"""Numerical examples for S5E04. All participants and scores are fictitious."""

from math import comb, isclose, sqrt
from statistics import mean, variance

from ..S5E03_confidence_intervals.sim_check import C1_LOW_PARTICIPANTS, _t_cdf_scalar, _t_ppf

LOW = tuple((p["id"], p["baseline"], p["followup"]) for p in C1_LOW_PARTICIPANTS)
CONTROL = (
    ("C1-C01", 54, 48),
    ("C1-C02", 48, 44),
    ("C1-C03", 56, 52),
    ("C1-C04", 51, 48),
    ("C1-C05", 53, 52),
    ("C1-C06", 49, 49),
)
LOW_CHANGES, CONTROL_CHANGES = changes = tuple(
    tuple(followup - baseline for _, baseline, followup in group) for group in (LOW, CONTROL)
)
LOW_N, CONTROL_N = map(len, changes)
LOW_MEAN, CONTROL_MEAN = map(mean, changes)
LOW_VAR, CONTROL_VAR = map(variance, changes)
ALPHA = 0.05
TEA_CHOICES = comb(8, 4)


def t_result(effect: float, se: float, df: float) -> tuple:
    statistic = effect / se
    critical = _t_ppf(1 - ALPHA / 2, df)
    p = 2 * _t_cdf_scalar(-abs(statistic), df)
    return statistic, critical, p, (effect - critical * se, effect + critical * se)


PAIRED_DF = LOW_N - 1
PAIRED_SE = sqrt(LOW_VAR / LOW_N)
PAIRED_T, PAIRED_CRIT, PAIRED_P, PAIRED_CI = t_result(LOW_MEAN, PAIRED_SE, PAIRED_DF)

A, B = LOW_VAR / LOW_N, CONTROL_VAR / CONTROL_N
DIFF = LOW_MEAN - CONTROL_MEAN
WELCH_SE = sqrt(A + B)
WELCH_DF = (A + B) ** 2 / (A**2 / (LOW_N - 1) + B**2 / (CONTROL_N - 1))
WELCH_T, WELCH_CRIT, WELCH_P, WELCH_CI = t_result(DIFF, WELCH_SE, WELCH_DF)


if __name__ == "__main__":
    assert LOW_CHANGES == tuple(p["change"] for p in C1_LOW_PARTICIPANTS)
    assert LOW_MEAN == 2 and LOW_VAR == 14 and CONTROL_MEAN == -3 and CONTROL_VAR == 4.8
    assert isclose(PAIRED_P, 0.2474, abs_tol=5e-5)
    assert isclose(WELCH_P, 0.0221, abs_tol=5e-5)
    for effect, statistic, critical, p, interval in (
        (LOW_MEAN, PAIRED_T, PAIRED_CRIT, PAIRED_P, PAIRED_CI),
        (DIFF, WELCH_T, WELCH_CRIT, WELCH_P, WELCH_CI),
    ):
        assert (p < ALPHA) == (abs(statistic) > critical) == (not interval[0] <= 0 <= interval[1])
        print(f"estimate={effect:+.1f}; t={statistic:.3f}; p={p:.4f}; 95% CI={interval[0]:.3f}, {interval[1]:.3f}")
    print(f"Welch df={WELCH_DF:.3f}, SE={WELCH_SE:.3f}; tea probability=1/{TEA_CHOICES}")
