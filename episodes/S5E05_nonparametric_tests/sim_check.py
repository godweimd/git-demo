"""Deterministic numerical verification & exact distributions for S5E05 (Nonparametric Tests).

Every statistic, p-value, permutation histogram, and stress test shown on screen or
narrated in S5E05 is computed and cross-checked here. All clinical and AI examples
are fictitious teaching datasets (Center 1 Low-dose & Control reuse S5E03/S5E04).
"""

from collections import Counter
from itertools import combinations, product
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..S5E03_confidence_intervals.sim_check import _t_cdf_scalar
from ..S5E04_parametric_hypothesis_testing.sim_check import (
    CONTROL,
    CONTROL_CHANGES,
    LOW,
    LOW_CHANGES,
    PAIRED_P,
    PAIRED_T,
    WELCH_DF,
    WELCH_P,
    WELCH_T,
)

ALPHA = 0.05

# ---------------------------------------------------------------------------
# Part A: §9.1 Pearson Goodness-of-Fit (n = 24, pre-specified 3 change grades)
# ---------------------------------------------------------------------------
GOF_LABELS = ("下降 (< −2)", "持平 ([−2, +2])", "上升 (> +2)")
GOF_SHORT = ("下降", "持平", "上升")
GOF_PROBS = (0.25, 0.50, 0.25)
GOF_N = 24
GOF_EXP = tuple(int(round(GOF_N * p)) for p in GOF_PROBS)  # (6, 12, 6)
GOF_OBS = (3, 12, 9)
GOF_DEV = tuple(o - e for o, e in zip(GOF_OBS, GOF_EXP))   # (-3, 0, +3)
GOF_TERMS = tuple((o - e) ** 2 / e for o, e in zip(GOF_OBS, GOF_EXP))  # (1.5, 0.0, 1.5)
GOF_CHI2 = sum(GOF_TERMS)                                  # 3.0
GOF_DF = len(GOF_OBS) - 1                                  # 2
GOF_CRIT = -2.0 * math.log(ALPHA)                          # 5.9914645... (exact for df=2)
GOF_P_CHI2 = math.exp(-GOF_CHI2 / 2.0)                     # 0.2231301... (exact for df=2)


def exact_multinomial_gof_p(n: int, probs: Sequence[float], stat_obs: float) -> float:
    """Exact multinomial P(X^2 >= stat_obs) for 3 categories."""
    exp = [n * p for p in probs]
    log_n_fact = math.lgamma(n + 1)
    p_tail = 0.0
    for n1 in range(n + 1):
        for n2 in range(n - n1 + 1):
            n3 = n - n1 - n2
            stat = (n1 - exp[0]) ** 2 / exp[0] + (n2 - exp[1]) ** 2 / exp[1] + (n3 - exp[2]) ** 2 / exp[2]
            if stat >= stat_obs - 1e-12:
                log_p = (
                    log_n_fact
                    - math.lgamma(n1 + 1)
                    - math.lgamma(n2 + 1)
                    - math.lgamma(n3 + 1)
                    + n1 * math.log(probs[0])
                    + n2 * math.log(probs[1])
                    + n3 * math.log(probs[2])
                )
                p_tail += math.exp(log_p)
    return p_tail


GOF_P_EXACT = exact_multinomial_gof_p(GOF_N, GOF_PROBS, GOF_CHI2)  # 0.2493


def chi2_df2_pdf(x: np.ndarray) -> np.ndarray:
    """Exact PDF of chi-square with df=2: 0.5 * exp(-x/2) for x >= 0."""
    return np.where(x >= 0.0, 0.5 * np.exp(-0.5 * x), 0.0)


# ---------------------------------------------------------------------------
# Part B: §9.2 Two-sample Wilcoxon Rank-Sum / Mann-Whitney U (C1 Low vs Ctrl)
# ---------------------------------------------------------------------------
def compute_average_ranks(items: Sequence[Tuple[float, str, str]]) -> List[Dict[str, Any]]:
    """Sort pooled (value, group, pid) ascending and compute average ranks for ties."""
    ordered = sorted(items, key=lambda r: (r[0], 0 if r[1] == "C" else 1, r[2]))
    out: List[Dict[str, Any]] = []
    i = 0
    n = len(ordered)
    while i < n:
        j = i
        while j < n and ordered[j][0] == ordered[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        tied = (j - i) > 1
        for k in range(i, j):
            val, grp, pid = ordered[k]
            out.append({
                "pos": k + 1,
                "value": val,
                "group": grp,
                "id": pid,
                "rank": avg_rank,
                "tied": tied,
            })
        i = j
    return out


POOLED_ITEMS: List[Dict[str, Any]] = compute_average_ranks(
    [(f - b, "L", pid) for pid, b, f in LOW] + [(f - b, "C", pid) for pid, b, f in CONTROL]
)
POOLED_RANKS: Tuple[float, ...] = tuple(item["rank"] for item in POOLED_ITEMS)
N_LOW = len(LOW_CHANGES)      # 6
N_CTRL = len(CONTROL_CHANGES) # 6
N_TOTAL = N_LOW + N_CTRL      # 12
TOTAL_RANK_SUM = N_TOTAL * (N_TOTAL + 1) / 2.0  # 78.0

W_LOW = sum(item["rank"] for item in POOLED_ITEMS if item["group"] == "L")   # 53.0
W_CTRL = sum(item["rank"] for item in POOLED_ITEMS if item["group"] == "C")  # 25.0
W_MEAN = N_LOW * (N_TOTAL + 1) / 2.0                                         # 39.0
U_LOW = W_LOW - N_LOW * (N_LOW + 1) / 2.0                                    # 32.0
U_CTRL = W_CTRL - N_CTRL * (N_CTRL + 1) / 2.0                                # 4.0
U_MAX = N_LOW * N_CTRL                                                       # 36

# Exact label-swap permutation distribution over all C(12, 6) = 924 labelings
PERM_TOTAL = math.comb(N_TOTAL, N_LOW)                                       # 924
_PERM_SUMS = [sum(comb) for comb in combinations(POOLED_RANKS, N_LOW)]
PERM_COUNTS: Dict[float, int] = dict(sorted(Counter(_PERM_SUMS).items()))
PERM_EXTREME_HIGH = sum(1 for w in _PERM_SUMS if w >= W_LOW - 1e-12)         # 11
PERM_EXTREME_LOW = sum(1 for w in _PERM_SUMS if w <= W_CTRL + 1e-12)         # 11
PERM_EXTREME_2S = sum(1 for w in _PERM_SUMS if abs(w - W_MEAN) >= abs(W_LOW - W_MEAN) - 1e-12)  # 22
PERM_P_EXACT = PERM_EXTREME_2S / PERM_TOTAL                                  # 0.0238095...

# Tie-corrected normal approximation
_TIE_GROUPS = [c for c in Counter(item["value"] for item in POOLED_ITEMS).values() if c > 1]
_TIE_ADJ = sum(t**3 - t for t in _TIE_GROUPS) / (N_TOTAL * (N_TOTAL - 1))
W_VAR_TIE = (N_LOW * N_CTRL / 12.0) * (N_TOTAL + 1 - _TIE_ADJ)               # 38.5909...
W_SD_TIE = math.sqrt(W_VAR_TIE)                                              # 6.21215...
W_Z_TIE = (W_LOW - W_MEAN) / W_SD_TIE                                        # 2.2536...
W_P_NORM = math.erfc(abs(W_Z_TIE) / math.sqrt(2.0))                          # 0.02422...

# Deterministic sample of random label-swaps for animation frames
_RNG_PERM = np.random.default_rng(20265501)
SAMPLE_SHUFFLES: List[Tuple[int, ...]] = [
    tuple(sorted(int(i) for i in _RNG_PERM.choice(N_TOTAL, size=N_LOW, replace=False)))
    for _ in range(48)
]

# ---------------------------------------------------------------------------
# Outlier stress test: C1-L06 changed from +7 to +37
# ---------------------------------------------------------------------------
OUTLIER_LOW = (-3, -1, 1, 3, 5, 37)
OUTLIER_MEAN_L = float(np.mean(OUTLIER_LOW))                                 # 7.0
OUTLIER_VAR_L = float(np.var(OUTLIER_LOW, ddof=1))                           # 224.0
_VAR_C = float(np.var(CONTROL_CHANGES, ddof=1))                              # 4.8
OUTLIER_DIFF = OUTLIER_MEAN_L - float(np.mean(CONTROL_CHANGES))              # 10.0
_A_OUT, _B_OUT = OUTLIER_VAR_L / N_LOW, _VAR_C / N_CTRL
OUTLIER_WELCH_SE = math.sqrt(_A_OUT + _B_OUT)                                # 6.1752...
OUTLIER_WELCH_T = OUTLIER_DIFF / OUTLIER_WELCH_SE                            # 1.6194...
OUTLIER_WELCH_DF = (_A_OUT + _B_OUT) ** 2 / (_A_OUT**2 / (N_LOW - 1) + _B_OUT**2 / (N_CTRL - 1))  # 5.214...
OUTLIER_WELCH_P = 2.0 * _t_cdf_scalar(-abs(OUTLIER_WELCH_T), OUTLIER_WELCH_DF)  # 0.1639...

# ---------------------------------------------------------------------------
# Part C: §9.3 Paired nonparametric tests on C1 Low-dose (-3, -1, 1, 3, 5, 7)
# ---------------------------------------------------------------------------
SIGN_POS = sum(1 for d in LOW_CHANGES if d > 0)                              # 4
SIGN_NEG = sum(1 for d in LOW_CHANGES if d < 0)                              # 2
SIGN_TOTAL = 2 ** N_LOW                                                      # 64
SIGN_P_2S = 2.0 * sum(math.comb(N_LOW, k) for k in range(SIGN_POS, N_LOW + 1)) / SIGN_TOTAL  # 0.6875

# Wilcoxon Signed-Rank on LOW_CHANGES: |d| = (3, 1, 1, 3, 5, 7)
_SR_RAW = compute_average_ranks([(abs(d), "+" if d > 0 else "-", pid) for (pid, _, _), d in zip(LOW, LOW_CHANGES)])
SIGNED_RANK_ITEMS = _SR_RAW
SR_W_PLUS = sum(item["rank"] for item in SIGNED_RANK_ITEMS if item["group"] == "+")   # 16.0
SR_W_MINUS = sum(item["rank"] for item in SIGNED_RANK_ITEMS if item["group"] == "-")  # 5.0
SR_MEAN = sum(item["rank"] for item in SIGNED_RANK_ITEMS) / 2.0                       # 10.5
_SR_ALL = [
    sum(item["rank"] for item, s in zip(SIGNED_RANK_ITEMS, signs) if s > 0)
    for signs in product((-1, 1), repeat=N_LOW)
]
SR_EXTREME_2S = sum(1 for wp in _SR_ALL if abs(wp - SR_MEAN) >= abs(SR_W_PLUS - SR_MEAN) - 1e-12)  # 22
SR_P_EXACT = SR_EXTREME_2S / len(_SR_ALL)                                             # 0.34375

# ---------------------------------------------------------------------------
# Part D: AI Evaluation Contrasts (Fictitious teaching datasets)
# ---------------------------------------------------------------------------
# 1. Output category Goodness-of-Fit (n = 100 independent prompts)
AI_GOF_LABELS = ("直接回答", "追问澄清", "拒答")
AI_GOF_PROBS = (0.50, 0.35, 0.15)
AI_GOF_N = 100
AI_GOF_EXP = (50, 35, 15)
AI_GOF_OBS = (36, 40, 24)
AI_GOF_CHI2 = sum((o - e) ** 2 / e for o, e in zip(AI_GOF_OBS, AI_GOF_EXP))  # 10.0342857...
AI_GOF_DF = 2
AI_GOF_P = math.exp(-AI_GOF_CHI2 / 2.0)                                      # 0.006623...

# 2. Independent human ordinal ratings (1-5 stars), 8 prompts each
AI_SCORES_A = (5, 5, 4, 4, 4, 3, 3, 2)
AI_SCORES_B = (4, 3, 3, 3, 2, 2, 2, 1)
AI_POOLED = compute_average_ranks(
    [(v, "A", f"A{i+1}") for i, v in enumerate(AI_SCORES_A)]
    + [(v, "B", f"B{i+1}") for i, v in enumerate(AI_SCORES_B)]
)
AI_W_A = sum(item["rank"] for item in AI_POOLED if item["group"] == "A")     # 88.0
AI_W_B = sum(item["rank"] for item in AI_POOLED if item["group"] == "B")     # 48.0
AI_U_A = AI_W_A - 8 * 9 / 2.0                                                # 52.0
AI_U_TOTAL = 8 * 8                                                           # 64
AI_WIN_PROB = AI_U_A / AI_U_TOTAL                                            # 0.8125
_AI_RANKS = tuple(item["rank"] for item in AI_POOLED)
_AI_MEAN = 8 * 17 / 2.0                                                      # 68.0
_AI_ALL_W = [sum(c) for c in combinations(_AI_RANKS, 8)]
AI_PERM_TOTAL = len(_AI_ALL_W)                                               # 12870
AI_PERM_EXT = sum(1 for w in _AI_ALL_W if abs(w - _AI_MEAN) >= abs(AI_W_A - _AI_MEAN) - 1e-12)  # 582
AI_PERM_P = AI_PERM_EXT / AI_PERM_TOTAL                                      # 0.04522...


def verify_all() -> Dict[str, Any]:
    assert sum(GOF_OBS) == sum(GOF_EXP) == GOF_N == 24
    assert math.isclose(GOF_CHI2, 3.0, abs_tol=1e-12)
    assert math.isclose(GOF_CRIT, 5.9915, abs_tol=5e-5)
    assert math.isclose(GOF_P_CHI2, 0.2231, abs_tol=5e-5)
    assert math.isclose(GOF_P_EXACT, 0.2493, abs_tol=5e-5)

    assert W_LOW == 53.0 and W_CTRL == 25.0 and W_LOW + W_CTRL == TOTAL_RANK_SUM == 78.0
    assert U_LOW == 32.0 and U_CTRL == 4.0 and U_LOW + U_CTRL == U_MAX == 36
    assert PERM_TOTAL == 924 and PERM_EXTREME_HIGH == 11 and PERM_EXTREME_2S == 22
    assert math.isclose(PERM_P_EXACT, 0.0238, abs_tol=5e-5)
    assert math.isclose(W_Z_TIE, 2.254, abs_tol=5e-4)
    assert math.isclose(W_P_NORM, 0.0242, abs_tol=5e-5)

    assert math.isclose(OUTLIER_VAR_L, 224.0, abs_tol=1e-9)
    assert math.isclose(OUTLIER_WELCH_SE, 6.175, abs_tol=5e-4)
    assert math.isclose(OUTLIER_WELCH_T, 1.619, abs_tol=5e-4)
    assert math.isclose(OUTLIER_WELCH_P, 0.1639, abs_tol=5e-5)

    assert SIGN_POS == 4 and SIGN_NEG == 2 and math.isclose(SIGN_P_2S, 0.6875, abs_tol=1e-9)
    assert SR_W_PLUS == 16.0 and SR_W_MINUS == 5.0 and SR_EXTREME_2S == 22
    assert math.isclose(SR_P_EXACT, 0.34375, abs_tol=1e-9)

    assert math.isclose(AI_GOF_CHI2, 10.0343, abs_tol=5e-5)
    assert math.isclose(AI_GOF_P, 0.0066, abs_tol=5e-5)
    assert AI_W_A == 88.0 and AI_W_B == 48.0 and AI_U_A == 52.0
    assert AI_PERM_TOTAL == 12870 and AI_PERM_EXT == 582
    assert math.isclose(AI_PERM_P, 0.0452, abs_tol=5e-5)

    return {
        "gof": {
            "n": GOF_N, "probs": GOF_PROBS, "exp": GOF_EXP, "obs": GOF_OBS,
            "chi2": GOF_CHI2, "df": GOF_DF, "crit": round(GOF_CRIT, 4),
            "p_chi2": round(GOF_P_CHI2, 4), "p_exact": round(GOF_P_EXACT, 4),
        },
        "rank_sum": {
            "W_low": W_LOW, "W_ctrl": W_CTRL, "U_low": U_LOW, "U_ctrl": U_CTRL,
            "perm_total": PERM_TOTAL, "perm_extreme_2s": PERM_EXTREME_2S,
            "p_exact": round(PERM_P_EXACT, 4), "z_tie": round(W_Z_TIE, 3),
            "p_norm": round(W_P_NORM, 4),
        },
        "outlier": {
            "welch_t_orig": round(WELCH_T, 3), "welch_p_orig": round(WELCH_P, 4),
            "welch_df_orig": round(WELCH_DF, 3),
            "var_low_out": OUTLIER_VAR_L, "se_out": round(OUTLIER_WELCH_SE, 3),
            "t_out": round(OUTLIER_WELCH_T, 3), "df_out": round(OUTLIER_WELCH_DF, 2),
            "p_out": round(OUTLIER_WELCH_P, 4),
        },
        "paired": {
            "paired_t": round(PAIRED_T, 3), "paired_p": round(PAIRED_P, 4),
            "sign_pos": SIGN_POS, "sign_p": SIGN_P_2S,
            "sr_w_plus": SR_W_PLUS, "sr_w_minus": SR_W_MINUS,
            "sr_ext": SR_EXTREME_2S, "sr_p": round(SR_P_EXACT, 4),
        },
        "ai": {
            "gof_chi2": round(AI_GOF_CHI2, 3), "gof_p": round(AI_GOF_P, 4),
            "rank_W_A": AI_W_A, "rank_W_B": AI_W_B, "rank_U_A": AI_U_A,
            "win_prob": AI_WIN_PROB, "perm_total": AI_PERM_TOTAL,
            "perm_ext": AI_PERM_EXT, "p_exact": round(AI_PERM_P, 4),
        },
    }


if __name__ == "__main__":
    summary = verify_all()
    out = Path(__file__).resolve().parent / "work" / "sim_data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("S5E05 numerical verification PASSED.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
