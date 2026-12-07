"""Deterministic numerical & Monte Carlo verification for S5E03 (Confidence Intervals).

Every number shown on screen or narrated in S5E03 is computed and cross-checked
here with fixed RNG seeds so the visuals, script, and DESCRIPTION.md stay 100% consistent.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# Shared 54-participant fictitious 3-center trial (S5E01-S5E08 anchor)
# Center 1 Low-dose group: exact illustrative changes (-3, -1, 1, 3, 5, 7)
# ---------------------------------------------------------------------------
C1_LOW_PARTICIPANTS: List[Dict[str, Any]] = [
    {"id": "C1-L01", "baseline": 52, "followup": 49, "change": -3},
    {"id": "C1-L02", "baseline": 48, "followup": 47, "change": -1},
    {"id": "C1-L03", "baseline": 55, "followup": 56, "change": 1},
    {"id": "C1-L04", "baseline": 50, "followup": 53, "change": 3},
    {"id": "C1-L05", "baseline": 47, "followup": 52, "change": 5},
    {"id": "C1-L06", "baseline": 51, "followup": 58, "change": 7},
]


def _normal_pdf(x: np.ndarray, mu: float = 0.0, sigma: float = 1.0) -> np.ndarray:
    z = (x - mu) / sigma
    return np.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def _t_pdf(x: np.ndarray, df: int) -> np.ndarray:
    v = float(df)
    log_c = math.lgamma(0.5 * (v + 1.0)) - math.lgamma(0.5 * v) - 0.5 * math.log(v * math.pi)
    return np.exp(log_c - 0.5 * (v + 1.0) * np.log1p((x * x) / v))


def _t_cdf_scalar(x: float, df: int) -> float:
    """High-precision Student-t CDF via adaptive Simpson integration of the t PDF."""
    if x == 0.0:
        return 0.5
    sign = 1.0 if x > 0.0 else -1.0
    ax = abs(x)
    v = float(df)
    log_c = math.lgamma(0.5 * (v + 1.0)) - math.lgamma(0.5 * v) - 0.5 * math.log(v * math.pi)

    def f(u: float) -> float:
        return math.exp(log_c - 0.5 * (v + 1.0) * math.log1p((u * u) / v))

    n = 2000
    h = ax / n
    total = f(0.0) + f(ax)
    for i in range(1, n):
        total += (4.0 if i % 2 == 1 else 2.0) * f(i * h)
    area = total * h / 3.0
    return 0.5 + sign * area


def _t_ppf(p: float, df: int) -> float:
    """Inverse Student-t CDF via bisection (accurate to 1e-10)."""
    assert 0.5 < p < 1.0
    lo, hi = 0.0, 20.0
    while _t_cdf_scalar(hi, df) < p:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _t_cdf_scalar(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_all_data() -> Dict[str, Any]:
    # 1. Exact worked example: Center 1 Low-dose group (n = 6, df = 5)
    xs = np.array([p["change"] for p in C1_LOW_PARTICIPANTS], dtype=float)
    for p in C1_LOW_PARTICIPANTS:
        assert p["followup"] - p["baseline"] == p["change"]
    n_low = len(xs)
    df_low = n_low - 1
    mean_low = float(np.mean(xs))
    ss_low = float(np.sum((xs - mean_low) ** 2))
    var_low = float(np.var(xs, ddof=1))
    sd_low = float(np.sqrt(var_low))
    se_low = float(sd_low / math.sqrt(n_low))

    t_crit_90 = _t_ppf(0.95, df_low)
    t_crit_95 = _t_ppf(0.975, df_low)
    t_crit_99 = _t_ppf(0.995, df_low)
    z_crit_95 = 1.959963984540054

    half_90 = t_crit_90 * se_low
    half_95 = t_crit_95 * se_low
    half_99 = t_crit_99 * se_low
    half_z_wrong = z_crit_95 * se_low

    ci95_lo = mean_low - half_95
    ci95_hi = mean_low + half_95
    ci90 = [mean_low - half_90, mean_low + half_90]
    ci99 = [mean_low - half_99, mean_low + half_99]
    ci_z_wrong = [mean_low - half_z_wrong, mean_low + half_z_wrong]

    # Single-sample t stat vs H0: mu = 0 (for S5E04 preview duality!)
    t_stat_h0 = mean_low / se_low
    p_val_h0 = 2.0 * (1.0 - _t_cdf_scalar(abs(t_stat_h0), df_low))

    assert abs(mean_low - 2.0) < 1e-12
    assert abs(var_low - 14.0) < 1e-12
    assert abs(round(t_crit_95, 3) - 2.571) < 1e-9
    assert abs(round(ci95_lo, 3) - (-1.927)) < 1e-9
    assert abs(round(ci95_hi, 3) - 5.927) < 1e-9
    assert abs(round(t_stat_h0, 3) - 1.309) < 1e-9
    assert abs(round(p_val_h0, 4) - 0.2474) < 1e-9

    # 2. Repeated-sampling coverage simulation (M=100 showcase + M=10,000 long-run)
    # Fixed population N(mu=2, sigma=4), n=6, df=5
    mu_pop = 2.0
    sigma_pop = 4.0
    n_sim = 6

    rng100 = np.random.default_rng(20265301)
    draws_100 = rng100.normal(mu_pop, sigma_pop, size=(100, n_sim))
    means_100 = draws_100.mean(axis=1)
    sds_100 = draws_100.std(axis=1, ddof=1)
    ses_100 = sds_100 / math.sqrt(n_sim)
    lo_100 = means_100 - t_crit_95 * ses_100
    hi_100 = means_100 + t_crit_95 * ses_100
    cov_100 = (lo_100 <= mu_pop) & (mu_pop <= hi_100)
    cov_100_count = int(cov_100.sum())

    intervals_100 = [
        {
            "idx": i + 1,
            "mean": round(float(means_100[i]), 3),
            "se": round(float(ses_100[i]), 3),
            "lo": round(float(lo_100[i]), 3),
            "hi": round(float(hi_100[i]), 3),
            "covered": bool(cov_100[i]),
        }
        for i in range(100)
    ]

    # Long-run 10,000 rounds comparing true t_5 CI vs naive z=1.96 CI
    rng10k = np.random.default_rng(20265302)
    draws_10k = rng10k.normal(mu_pop, sigma_pop, size=(10000, n_sim))
    m_10k = draws_10k.mean(axis=1)
    se_10k = draws_10k.std(axis=1, ddof=1) / math.sqrt(n_sim)
    cov_t_10k = float(np.mean((m_10k - t_crit_95 * se_10k <= mu_pop) & (mu_pop <= m_10k + t_crit_95 * se_10k)))
    cov_z_10k = float(np.mean((m_10k - z_crit_95 * se_10k <= mu_pop) & (mu_pop <= m_10k + z_crit_95 * se_10k)))
    # Exact theoretical coverage when misusing z=1.96 under t_5: P(|T_5| <= 1.96)
    cov_z_theo = 2.0 * _t_cdf_scalar(z_crit_95, df_low) - 1.0

    # 3. AI benchmark paired score gap 95% CIs (continuing S5E01: mu=+1.5, sigma=8.0)
    ai_mu = 1.5
    ai_sigma = 8.0
    rng_ai = np.random.default_rng(20265303)
    ai_pool = rng_ai.normal(ai_mu, ai_sigma, size=400)
    ai_cases = []
    for n_q in (25, 100, 400):
        sub = ai_pool[:n_q]
        m_q = float(sub.mean())
        sd_q = float(sub.std(ddof=1))
        se_q = sd_q / math.sqrt(n_q)
        tc_q = _t_ppf(0.975, n_q - 1)
        hw_q = tc_q * se_q
        lo_q = m_q - hw_q
        hi_q = m_q + hw_q
        ai_cases.append(
            {
                "n": n_q,
                "df": n_q - 1,
                "mean": round(m_q, 2),
                "sd": round(sd_q, 2),
                "se": round(se_q, 2),
                "t_crit": round(tc_q, 3),
                "half_width": round(hw_q, 2),
                "lo": round(lo_q, 2),
                "hi": round(hi_q, 2),
                "crosses_zero": bool(lo_q <= 0.0 <= hi_q),
            }
        )

    # 4. §7.4 Large-sample proportion 95% CI: 20 positive out of 100 observations
    n_prop = 100
    k_prop = 20
    p_hat = k_prop / n_prop  # 0.20
    se_prop = math.sqrt(p_hat * (1.0 - p_hat) / n_prop)  # 0.04
    hw_prop = z_crit_95 * se_prop  # 0.07839856
    prop_lo = p_hat - hw_prop      # 0.12160
    prop_hi = p_hat + hw_prop      # 0.27840
    assert abs(p_hat - 0.20) < 1e-12
    assert abs(se_prop - 0.04) < 1e-12
    assert abs(round(prop_lo, 3) - 0.122) < 1e-9
    assert abs(round(prop_hi, 3) - 0.278) < 1e-9

    # Also verify proportion coverage via 10,000 binomial draws at p=0.20, n=100
    rng_prop = np.random.default_rng(20265304)
    k_sim = rng_prop.binomial(n_prop, p_hat, size=10000)
    ph_sim = k_sim / n_prop
    se_sim = np.sqrt(ph_sim * (1.0 - ph_sim) / n_prop)
    prop_cov_10k = float(np.mean((ph_sim - z_crit_95 * se_sim <= p_hat) & (p_hat <= ph_sim + z_crit_95 * se_sim)))

    # 5. Curve grids for t_5 vs N(0,1)
    x_grid = np.linspace(-4.8, 4.8, 241)

    return {
        "c1_low": {
            "participants": C1_LOW_PARTICIPANTS,
            "n": n_low,
            "df": df_low,
            "mean": mean_low,
            "ss": ss_low,
            "var": var_low,
            "sd": sd_low,
            "se": se_low,
            "t_crit_90": round(t_crit_90, 4),
            "t_crit_95": round(t_crit_95, 4),
            "t_crit_99": round(t_crit_99, 4),
            "z_crit_95": round(z_crit_95, 4),
            "half_90": round(half_90, 4),
            "half_95": round(half_95, 4),
            "half_99": round(half_99, 4),
            "half_z_wrong": round(half_z_wrong, 4),
            "ci95": [round(ci95_lo, 3), round(ci95_hi, 3)],
            "ci90": [round(ci90[0], 3), round(ci90[1], 3)],
            "ci99": [round(ci99[0], 3), round(ci99[1], 3)],
            "ci_z_wrong": [round(ci_z_wrong[0], 3), round(ci_z_wrong[1], 3)],
            "t_stat_h0": round(t_stat_h0, 4),
            "p_val_h0": round(p_val_h0, 4),
        },
        "coverage_sim": {
            "mu": mu_pop,
            "sigma": sigma_pop,
            "n": n_sim,
            "df": n_sim - 1,
            "cov_100_count": cov_100_count,
            "miss_100_count": 100 - cov_100_count,
            "intervals_100": intervals_100,
            "cov_t_10k_pct": round(cov_t_10k * 100.0, 2),
            "cov_z_10k_pct": round(cov_z_10k * 100.0, 2),
            "cov_z_theo_pct": round(cov_z_theo * 100.0, 2),
        },
        "ai_sim": {
            "mu": ai_mu,
            "sigma": ai_sigma,
            "cases": ai_cases,
        },
        "proportion": {
            "n": n_prop,
            "k": k_prop,
            "p_hat": p_hat,
            "se": se_prop,
            "z_crit_95": round(z_crit_95, 4),
            "half_width": round(hw_prop, 4),
            "ci95": [round(prop_lo, 3), round(prop_hi, 3)],
            "cov_10k_pct": round(prop_cov_10k * 100.0, 2),
        },
        "curves": {
            "x": x_grid.tolist(),
            "t5_pdf": _t_pdf(x_grid, 5).tolist(),
            "z_pdf": _normal_pdf(x_grid, 0.0, 1.0).tolist(),
        },
    }


def main() -> None:
    data = compute_all_data()
    low = data["c1_low"]
    cov = data["coverage_sim"]
    ai = data["ai_sim"]
    prop = data["proportion"]

    print("=== S5E03 Numerical Verification ===")
    print(f"C1 Low-dose (n={low['n']}, df={low['df']}): mean={low['mean']}, s={low['sd']:.4f}, SE={low['se']:.4f}")
    print(f"  t_0.025,5 = {low['t_crit_95']:.4f} (3dp: {low['t_crit_95']:.3f}), half-width = {low['half_95']:.4f}")
    print(f"  95% t-CI  = [{low['ci95'][0]:.3f}, {low['ci95'][1]:.3f}]")
    print(f"  90% t-CI  = [{low['ci90'][0]:.3f}, {low['ci90'][1]:.3f}] (t={low['t_crit_90']:.3f})")
    print(f"  99% t-CI  = [{low['ci99'][0]:.3f}, {low['ci99'][1]:.3f}] (t={low['t_crit_99']:.3f})")
    print(f"  Wrong z-CI= [{low['ci_z_wrong'][0]:.3f}, {low['ci_z_wrong'][1]:.3f}] (z=1.960)")
    print(f"  H0 mu=0   : t = {low['t_stat_h0']:.4f}, two-sided p = {low['p_val_h0']:.4f}")
    print(f"Coverage simulation N(mu={cov['mu']}, sigma={cov['sigma']}), n={cov['n']}:")
    print(f"  100 showcase CIs: {cov['cov_100_count']}/100 covered ({cov['miss_100_count']} misses)")
    print(f"  10,000 rounds   : t_5 CI = {cov['cov_t_10k_pct']:.2f}%, wrong z=1.96 CI = {cov['cov_z_10k_pct']:.2f}% (theo {cov['cov_z_theo_pct']:.2f}%)")
    print("AI paired gap 95% CIs (true mu=+1.5, sigma=8.0):")
    for c in ai["cases"]:
        print(f"  n={c['n']:>3}: mean={c['mean']:+.2f}, SE={c['se']:.2f}, t={c['t_crit']:.3f}, 95% CI=[{c['lo']:+.2f}, {c['hi']:+.2f}], crosses_0={c['crosses_zero']}")
    print(f"Proportion CI (k={prop['k']}, n={prop['n']}): p_hat={prop['p_hat']:.2f}, SE={prop['se']:.3f}, 95% CI=[{prop['ci95'][0]:.3f}, {prop['ci95'][1]:.3f}], 10k cov={prop['cov_10k_pct']:.2f}%")

    out_path = Path(__file__).resolve().parent / "work" / "sim_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"Saved simulation cache: {out_path}")


if __name__ == "__main__":
    main()
