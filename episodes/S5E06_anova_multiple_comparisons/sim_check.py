"""Deterministic numerical verification and simulation cache for S5E06.

Covers:
1. 54-participant 3-center fictitious trial — Center 1 all three dose groups (N=18, k=3, n=6):
   - Control C1-C01..C06 (identical to S5E04/S5E05): (-6, -4, -4, -3, -1, 0), mean = -3, SS = 24
   - Low-dose C1-L01..L06 (identical to S5E01/S5E03/S5E04/S5E05): (-3, -1, 1, 3, 5, 7), mean = +2, SS = 70
   - High-dose C1-H01..H06 (new in S5E06): (0, 1, 3, 5, 6, 9), mean = +4, SS = 56
   -> Grand mean = +1, SSB = 156 (df=2, MSB=78), SSW = 150 (df=15, MSW=10), SST = 306, F = 7.80
2. Exact F-distribution, t-distribution, Studentized range (Tukey HSD), Bonferroni, and Dunnett (2 vs ctrl)
   implemented in pure Python + NumPy (no SciPy dependency).
3. Deterministic 10,000-trial FWER Monte Carlo simulation under global H0 for k = 3, 4, 6.
4. Two-factor 2x2 interaction teaching example (Dose x Biomarker B-/B+, parallel vs non-parallel).
5. AI 4-config ablation teaching dataset (Baseline / +Prompt / +CoT / +RAG, n=6 seeds each, N=24).

Usage:
    python -m episodes.S5E06_anova_multiple_comparisons.sim_check
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE_PATH = HERE / "work" / "sim_data.json"

# ---------------------------------------------------------------------------
# Pure Python + NumPy Exact Statistical Distribution Primitives
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta via modified Lentz's method."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def reg_inc_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def f_pdf(x: float, d1: float, d2: float) -> float:
    if x <= 0.0:
        return 0.0
    log_norm = (
        math.lgamma(0.5 * (d1 + d2))
        - math.lgamma(0.5 * d1)
        - math.lgamma(0.5 * d2)
        + 0.5 * d1 * math.log(d1 / d2)
    )
    return math.exp(log_norm + (0.5 * d1 - 1.0) * math.log(x) - 0.5 * (d1 + d2) * math.log(1.0 + (d1 / d2) * x))


def f_cdf(x: float, d1: float, d2: float) -> float:
    if x <= 0.0:
        return 0.0
    u = (d1 * x) / (d1 * x + d2)
    return reg_inc_beta(0.5 * d1, 0.5 * d2, u)


def f_sf(x: float, d1: float, d2: float) -> float:
    return max(0.0, 1.0 - f_cdf(x, d1, d2))


def f_ppf(p: float, d1: float, d2: float) -> float:
    lo, hi = 0.0, 1.0
    while f_cdf(hi, d1, d2) < p:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if f_cdf(mid, d1, d2) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def t_cdf(x: float, df: float) -> float:
    u = df / (df + x * x)
    ib = reg_inc_beta(0.5 * df, 0.5, u)
    return 1.0 - 0.5 * ib if x >= 0.0 else 0.5 * ib


def t_ppf(p: float, df: float) -> float:
    if p <= 0.5:
        return -t_ppf(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _norm_pdf_vec(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


# Precompute Gauss-Legendre nodes/weights once for fast, high-precision integration
_GL_N = 64
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_GL_N)
# Map [-1, 1] -> [-8.5, 8.5] for standard normal z
_Z_MIN, _Z_MAX = -8.5, 8.5
_Z_NODES = 0.5 * (_Z_MAX - _Z_MIN) * _GL_X + 0.5 * (_Z_MAX + _Z_MIN)
_Z_WEIGHTS = 0.5 * (_Z_MAX - _Z_MIN) * _GL_W
_Z_PHI = _norm_pdf_vec(_Z_NODES)
_Z_CDF = _norm_cdf_vec(_Z_NODES)


def studentized_range_cdf(q: float, k: int, df: int) -> float:
    """Exact CDF P(Q_{k, df} <= q) via 2D Gauss-Legendre quadrature.

    Uses:
        P(range(Z_1..Z_k) / S <= q) = int_0^inf P(range(Z_1..Z_k) <= q * s) f_S(s) ds
    where S = sqrt(chi^2_df / df), and
        P(range(Z_1..Z_k) <= w) = k * int_{-inf}^{inf} phi(z) * (Phi(z + w) - Phi(z))^{k-1} dz.
    """
    if q <= 0.0:
        return 0.0

    # Integrate over s in [0, s_max] where S = sqrt(chi^2_df / df)
    # Density of S: f_S(s) = 2 * s * df * f_{chi^2_df}(df * s^2)
    s_max = 1.0 + 7.0 / math.sqrt(df)
    s_nodes = 0.5 * s_max * (_GL_X + 1.0)
    s_weights = 0.5 * s_max * _GL_W

    # Log density of chi^2_df at u = df * s^2, multiplied by Jacobian 2 * df * s
    half_df = 0.5 * df
    u = df * s_nodes * s_nodes
    log_fs = (
        math.log(2.0 * df)
        + np.log(np.maximum(s_nodes, 1e-300))
        - half_df * math.log(2.0)
        - math.lgamma(half_df)
        + (half_df - 1.0) * np.log(np.maximum(u, 1e-300))
        - 0.5 * u
    )
    fs = np.exp(log_fs)

    # For each s_node, evaluate inner integral over z
    w_grid = q * s_nodes[:, None]  # (N_s, 1)
    cdf_hi = _norm_cdf_vec(_Z_NODES[None, :] + w_grid)
    diff = np.maximum(cdf_hi - _Z_CDF[None, :], 0.0)
    inner = k * np.sum((_Z_WEIGHTS * _Z_PHI)[None, :] * (diff ** (k - 1)), axis=1)
    val = float(np.sum(s_weights * fs * inner))
    return min(max(val, 0.0), 1.0)


def studentized_range_ppf(p: float, k: int, df: int) -> float:
    lo, hi = 0.0, 2.0
    while studentized_range_cdf(hi, k, df) < p:
        hi *= 1.6
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if studentized_range_cdf(mid, k, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def dunnett_two_sided_cdf(d: float, m_treat: int, df: int) -> float:
    """Exact two-sided Dunnett CDF for balanced design (equal group sizes, rho = 0.5).

    T_j = (Z_j - Z_0) / (sqrt(2) * S), j = 1..m_treat.
    Conditioning on Z_0 and S:
        P(max_j |T_j| <= d | Z_0, S) = [Phi(Z_0 + sqrt(2)*d*S) - Phi(Z_0 - sqrt(2)*d*S)]^{m_treat}.
    """
    if d <= 0.0:
        return 0.0
    s_max = 1.0 + 7.0 / math.sqrt(df)
    s_nodes = 0.5 * s_max * (_GL_X + 1.0)
    s_weights = 0.5 * s_max * _GL_W
    half_df = 0.5 * df
    u = df * s_nodes * s_nodes
    log_fs = (
        math.log(2.0 * df)
        + np.log(np.maximum(s_nodes, 1e-300))
        - half_df * math.log(2.0)
        - math.lgamma(half_df)
        + (half_df - 1.0) * np.log(np.maximum(u, 1e-300))
        - 0.5 * u
    )
    fs = np.exp(log_fs)

    rad = math.sqrt(2.0) * d * s_nodes[:, None]
    p_hi = _norm_cdf_vec(_Z_NODES[None, :] + rad)
    p_lo = _norm_cdf_vec(_Z_NODES[None, :] - rad)
    inner = np.sum((_Z_WEIGHTS * _Z_PHI)[None, :] * (np.maximum(p_hi - p_lo, 0.0) ** m_treat), axis=1)
    return min(max(float(np.sum(s_weights * fs * inner)), 0.0), 1.0)


def dunnett_two_sided_ppf(p: float, m_treat: int, df: int) -> float:
    lo, hi = 0.0, 2.0
    while dunnett_two_sided_cdf(hi, m_treat, df) < p:
        hi *= 1.6
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if dunnett_two_sided_cdf(mid, m_treat, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Shared Trial Data (Center 1: Control, Low-Dose, High-Dose)
# ---------------------------------------------------------------------------

C1_CONTROL = [
    {"id": "C1-C01", "baseline": 54, "followup": 48, "change": -6},
    {"id": "C1-C02", "baseline": 48, "followup": 44, "change": -4},
    {"id": "C1-C03", "baseline": 56, "followup": 52, "change": -4},
    {"id": "C1-C04", "baseline": 51, "followup": 48, "change": -3},
    {"id": "C1-C05", "baseline": 53, "followup": 52, "change": -1},
    {"id": "C1-C06", "baseline": 49, "followup": 49, "change": 0},
]

C1_LOW = [
    {"id": "C1-L01", "baseline": 52, "followup": 49, "change": -3},
    {"id": "C1-L02", "baseline": 48, "followup": 47, "change": -1},
    {"id": "C1-L03", "baseline": 55, "followup": 56, "change": 1},
    {"id": "C1-L04", "baseline": 50, "followup": 53, "change": 3},
    {"id": "C1-L05", "baseline": 47, "followup": 52, "change": 5},
    {"id": "C1-L06", "baseline": 51, "followup": 58, "change": 7},
]

# Newly introduced in S5E06 to complete Center 1's 18 participants (3 groups x 6)
C1_HIGH = [
    {"id": "C1-H01", "baseline": 50, "followup": 50, "change": 0},
    {"id": "C1-H02", "baseline": 53, "followup": 54, "change": 1},
    {"id": "C1-H03", "baseline": 49, "followup": 52, "change": 3},
    {"id": "C1-H04", "baseline": 52, "followup": 57, "change": 5},
    {"id": "C1-H05", "baseline": 48, "followup": 54, "change": 6},
    {"id": "C1-H06", "baseline": 51, "followup": 60, "change": 9},
]


def one_way_anova(groups: Dict[str, List[float]], alpha: float = 0.05) -> Dict[str, Any]:
    names = list(groups.keys())
    arrays = [np.asarray(groups[g], dtype=float) for g in names]
    k = len(arrays)
    ns = [len(a) for a in arrays]
    n_total = sum(ns)
    all_vals = np.concatenate(arrays)
    grand_mean = float(np.mean(all_vals))
    means = [float(np.mean(a)) for a in arrays]
    group_ss = [float(np.sum((a - m) ** 2)) for a, m in zip(arrays, means)]
    group_vars = [ss / (n - 1) for ss, n in zip(group_ss, ns)]

    ssb = float(sum(n * (m - grand_mean) ** 2 for n, m in zip(ns, means)))
    ssw = float(sum(group_ss))
    sst = float(np.sum((all_vals - grand_mean) ** 2))
    assert math.isclose(sst, ssb + ssw, rel_tol=1e-12, abs_tol=1e-12)

    df_b = k - 1
    df_w = n_total - k
    df_t = n_total - 1
    msb = ssb / df_b
    msw = ssw / df_w
    f_stat = msb / msw
    f_crit = f_ppf(1.0 - alpha, df_b, df_w)
    p_val = f_sf(f_stat, df_b, df_w)
    eta_sq = ssb / sst

    # Pairwise comparisons (balanced n assumed here)
    assert len(set(ns)) == 1
    n_per = ns[0]
    se_diff = math.sqrt(2.0 * msw / n_per)
    se_q = math.sqrt(msw / n_per)
    t_crit_lsd = t_ppf(1.0 - alpha / 2.0, df_w)
    m_pairs = k * (k - 1) // 2
    t_crit_bonf = t_ppf(1.0 - alpha / (2.0 * m_pairs), df_w)
    q_crit = studentized_range_ppf(1.0 - alpha, k, df_w)
    dunnett_crit = dunnett_two_sided_ppf(1.0 - alpha, k - 1, df_w)

    hw_lsd = t_crit_lsd * se_diff
    hw_tukey = q_crit * se_q
    hw_bonf = t_crit_bonf * se_diff
    hw_dunnett = dunnett_crit * se_diff

    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = means[j] - means[i]
            t_val = abs(diff) / se_diff
            q_val = abs(diff) / se_q
            p_raw = 2.0 * (1.0 - t_cdf(t_val, df_w))
            p_tukey = max(0.0, 1.0 - studentized_range_cdf(q_val, k, df_w))
            p_bonf = min(1.0, p_raw * m_pairs)
            pairs.append(
                {
                    "a": names[i],
                    "b": names[j],
                    "label": f"{names[j]} − {names[i]}",
                    "diff": round(diff, 6),
                    "t_stat": round(t_val, 6),
                    "q_stat": round(q_val, 6),
                    "p_raw": round(p_raw, 6),
                    "p_tukey": round(p_tukey, 6),
                    "p_bonf": round(p_bonf, 6),
                    "ci_lsd": [round(diff - hw_lsd, 6), round(diff + hw_lsd, 6)],
                    "ci_tukey": [round(diff - hw_tukey, 6), round(diff + hw_tukey, 6)],
                    "ci_bonf": [round(diff - hw_bonf, 6), round(diff + hw_bonf, 6)],
                    "ci_dunnett": [round(diff - hw_dunnett, 6), round(diff + hw_dunnett, 6)],
                    "sig_lsd": abs(diff) > hw_lsd,
                    "sig_tukey": abs(diff) > hw_tukey,
                    "sig_bonf": abs(diff) > hw_bonf,
                    "sig_dunnett": abs(diff) > hw_dunnett,
                }
            )

    return {
        "names": names,
        "k": k,
        "n_per": n_per,
        "n_total": n_total,
        "grand_mean": round(grand_mean, 6),
        "means": {g: round(m, 6) for g, m in zip(names, means)},
        "group_ss": {g: round(ss, 6) for g, ss in zip(names, group_ss)},
        "group_vars": {g: round(v, 6) for g, v in zip(names, group_vars)},
        "ssb": round(ssb, 6),
        "ssw": round(ssw, 6),
        "sst": round(sst, 6),
        "df_b": df_b,
        "df_w": df_w,
        "df_t": df_t,
        "msb": round(msb, 6),
        "msw": round(msw, 6),
        "f_stat": round(f_stat, 6),
        "f_crit": round(f_crit, 6),
        "p_val": round(p_val, 6),
        "eta_sq": round(eta_sq, 6),
        "se_diff": round(se_diff, 6),
        "se_q": round(se_q, 6),
        "t_crit_lsd": round(t_crit_lsd, 6),
        "t_crit_bonf": round(t_crit_bonf, 6),
        "q_crit": round(q_crit, 6),
        "q_equiv_t": round(q_crit / math.sqrt(2.0), 6),
        "dunnett_crit": round(dunnett_crit, 6),
        "hw_lsd": round(hw_lsd, 6),
        "hw_tukey": round(hw_tukey, 6),
        "hw_bonf": round(hw_bonf, 6),
        "hw_dunnett": round(hw_dunnett, 6),
        "pairs": pairs,
    }


def simulate_fwer(ks: Tuple[int, ...] = (3, 4, 6), n_per: int = 6, n_trials: int = 10000, seed: int = 20265601) -> Dict[str, Any]:
    """Simulate global-H0 FWER for unadjusted pairwise pooled-t vs Tukey HSD across k = 3, 4, 6."""
    rng = np.random.default_rng(seed)
    results = []
    for k in ks:
        df_w = k * (n_per - 1)
        t_crit = t_ppf(0.975, df_w)
        q_crit = studentized_range_ppf(0.95, k, df_w)
        # Draw (n_trials, k, n_per) standard normal samples
        samples = rng.standard_normal((n_trials, k, n_per))
        means = samples.mean(axis=2)  # (n_trials, k)
        ssw = np.sum((samples - means[:, :, None]) ** 2, axis=(1, 2))
        msw = ssw / df_w
        se_diff = np.sqrt(2.0 * msw / n_per)
        se_q = np.sqrt(msw / n_per)
        max_range = means.max(axis=1) - means.min(axis=1)
        fwer_unadj = float(np.mean(max_range > t_crit * se_diff))
        fwer_tukey = float(np.mean(max_range > q_crit * se_q))
        m_pairs = k * (k - 1) // 2
        indep_bound = 1.0 - (0.95 ** m_pairs)
        results.append(
            {
                "k": k,
                "m_pairs": m_pairs,
                "df_w": df_w,
                "t_crit": round(t_crit, 4),
                "q_crit": round(q_crit, 4),
                "fwer_unadj": round(fwer_unadj, 4),
                "fwer_tukey": round(fwer_tukey, 4),
                "indep_bound": round(indep_bound, 4),
            }
        )
    return {"seed": seed, "n_trials": n_trials, "n_per": n_per, "rows": results}


def compute_all_data() -> Dict[str, Any]:
    # 1. Center 1 three-dose trial
    trial_groups = {
        "对照": [p["change"] for p in C1_CONTROL],
        "低剂量": [p["change"] for p in C1_LOW],
        "高剂量": [p["change"] for p in C1_HIGH],
    }
    trial_anova = one_way_anova(trial_groups, alpha=0.05)

    # 2. FWER Monte Carlo simulation under global H0
    fwer_sim = simulate_fwer()

    # 3. Two-factor 2x2 interaction teaching example (Dose x Biomarker B-/B+)
    # Non-parallel case preserves the EXACT one-way marginal means:
    #   Control: (-3 + -3)/2 = -3; High-dose: (-1 + 9)/2 = +4; overall High - Ctrl = +7!
    interaction = {
        "parallel": {
            "B_neg": {"control": -3.0, "high": 3.0, "diff": 6.0},
            "B_pos": {"control": -1.0, "high": 5.0, "diff": 6.0},
            "did": 0.0,
            "marginal_ctrl": -2.0,
            "marginal_high": 4.0,
            "marginal_diff": 6.0,
        },
        "non_parallel": {
            "B_neg": {"control": -3.0, "high": -1.0, "diff": 2.0},
            "B_pos": {"control": -3.0, "high": 9.0, "diff": 12.0},
            "did": 10.0,
            "marginal_ctrl": -3.0,
            "marginal_high": 4.0,
            "marginal_diff": 7.0,
        },
    }

    # 4. AI 4-config ablation teaching dataset (n = 6 seeds per config, N = 24, df_W = 20, MSW = 4.0 exactly)
    # Deviations (-3, -1, 0, 0, +1, +3) have sum=0 and SS=20 -> s^2 = 20/5 = 4.0 for each group!
    ai_devs = [
        (-3.0, -1.0, 0.0, 0.0, 1.0, 3.0),   # SS = 20
        (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5),  # SS = 17.5
        (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5),  # SS = 17.5
        (-3.0, -1.5, -0.5, 0.5, 1.5, 3.0),  # SS = 23 -> wait: sum SS = 78; let's make sum SS = 80 -> MSW = 4.0 exact!
    ]
    # Exact clean deviations summing to SS = 80 -> MSW = 80 / 20 = 4.0 exact:
    ai_groups = {
        "Baseline": [67.0, 69.0, 70.0, 70.0, 71.0, 73.0],  # mean 70.0, SS 20.0
        "+Prompt":  [68.8, 70.8, 71.8, 71.8, 72.8, 74.8],  # mean 71.8, SS 20.0
        "+CoT":     [69.7, 71.7, 72.7, 72.7, 73.7, 75.7],  # mean 72.7, SS 20.0
        "+RAG":     [72.5, 74.5, 75.5, 75.5, 76.5, 78.5],  # mean 75.5, SS 20.0
    }
    ai_anova = one_way_anova(ai_groups, alpha=0.05)

    payload = {
        "participants": {
            "control": C1_CONTROL,
            "low": C1_LOW,
            "high": C1_HIGH,
        },
        "trial_anova": trial_anova,
        "fwer_sim": fwer_sim,
        "interaction": interaction,
        "ai_groups": ai_groups,
        "ai_anova": ai_anova,
    }
    return payload


def main() -> None:
    data = compute_all_data()
    ta = data["trial_anova"]
    ai = data["ai_anova"]

    # Hard assertions against exact analytical / textbook values
    assert ta["grand_mean"] == 1.0
    assert ta["ssb"] == 156.0 and ta["ssw"] == 150.0 and ta["sst"] == 306.0
    assert ta["msb"] == 78.0 and ta["msw"] == 10.0 and math.isclose(ta["f_stat"], 7.80, abs_tol=1e-9)
    assert math.isclose(ta["f_crit"], 3.68232, abs_tol=2e-4)
    assert math.isclose(ta["p_val"], 0.00475, abs_tol=2e-4)
    assert math.isclose(ta["q_crit"], 3.67338, abs_tol=5e-4)
    assert math.isclose(ta["t_crit_lsd"], 2.13145, abs_tol=2e-4)
    assert math.isclose(ta["t_crit_bonf"], 2.69374, abs_tol=5e-4)
    assert math.isclose(ta["dunnett_crit"], 2.438, abs_tol=2e-3)

    # AI ablation assertions: +CoT vs Baseline (+2.7) is LSD-sig but Tukey-non-sig!
    cot_vs_base = [p for p in ai["pairs"] if p["a"] == "Baseline" and p["b"] == "+CoT"][0]
    rag_vs_base = [p for p in ai["pairs"] if p["a"] == "Baseline" and p["b"] == "+RAG"][0]
    assert math.isclose(ai["msw"], 4.0, abs_tol=1e-9)
    assert cot_vs_base["sig_lsd"] is True and cot_vs_base["sig_tukey"] is False
    assert rag_vs_base["sig_tukey"] is True

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote verified S5E06 cache: {CACHE_PATH}")
    print("\n=== Center 1 Three-Dose One-Way ANOVA ===")
    print(
        f"Grand mean={ta['grand_mean']:+.1f}, SSB={ta['ssb']:.1f} (df={ta['df_b']}, MSB={ta['msb']:.1f}), "
        f"SSW={ta['ssw']:.1f} (df={ta['df_w']}, MSW={ta['msw']:.1f}), SST={ta['sst']:.1f}"
    )
    print(
        f"F={ta['f_stat']:.2f}, F_crit(0.05)={ta['f_crit']:.3f}, p={ta['p_val']:.4f}, eta^2={ta['eta_sq']:.3f}"
    )
    print(
        f"SE_diff={ta['se_diff']:.3f} | Half-widths: LSD={ta['hw_lsd']:.3f}, "
        f"Dunnett(2)={ta['hw_dunnett']:.3f}, Tukey={ta['hw_tukey']:.3f}, Bonf={ta['hw_bonf']:.3f}"
    )
    print(
        f"Criticals: t_LSD={ta['t_crit_lsd']:.3f}, d_Dunnett={ta['dunnett_crit']:.3f}, "
        f"q={ta['q_crit']:.3f} (q/sqrt2={ta['q_equiv_t']:.3f}), t_Bonf={ta['t_crit_bonf']:.3f}"
    )
    for p in ta["pairs"]:
        print(
            f"  {p['label']:10s}: diff={p['diff']:+.1f}, q={p['q_stat']:.3f}, "
            f"p_raw={p['p_raw']:.4f}, p_tukey={p['p_tukey']:.4f}, "
            f"Tukey CI=[{p['ci_tukey'][0]:+.3f}, {p['ci_tukey'][1]:+.3f}] (sig={p['sig_tukey']}), "
            f"Dunnett CI=[{p['ci_dunnett'][0]:+.3f}, {p['ci_dunnett'][1]:+.3f}]"
        )

    print("\n=== Global-H0 FWER Simulation (10,000 trials, n=6/group) ===")
    for row in data["fwer_sim"]["rows"]:
        print(
            f"  k={row['k']} ({row['m_pairs']:2d} pairs): unadj FWER={row['fwer_unadj']*100:5.2f}%, "
            f"Tukey FWER={row['fwer_tukey']*100:5.2f}% (indep bound={row['indep_bound']*100:5.2f}%)"
        )

    print("\n=== AI 4-Config Ablation (n=6 seeds/config, N=24) ===")
    print(
        f"F={ai['f_stat']:.3f}, F_crit={ai['f_crit']:.3f}, p={ai['p_val']:.5f}, "
        f"MSW={ai['msw']:.1f}, SE_diff={ai['se_diff']:.3f}, HW_LSD={ai['hw_lsd']:.3f}, HW_Tukey={ai['hw_tukey']:.3f}"
    )
    for p in ai["pairs"]:
        print(
            f"  {p['label']:20s}: diff={p['diff']:+.1f}, "
            f"LSD CI=[{p['ci_lsd'][0]:+.2f}, {p['ci_lsd'][1]:+.2f}] ({p['sig_lsd']}), "
            f"Tukey CI=[{p['ci_tukey'][0]:+.2f}, {p['ci_tukey'][1]:+.2f}] ({p['sig_tukey']}), p_tukey={p['p_tukey']:.4f}"
        )


if __name__ == "__main__":
    main()
