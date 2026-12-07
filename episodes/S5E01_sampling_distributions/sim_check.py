"""Deterministic numerical & Monte Carlo verification for S5E01.

Every number shown on screen or narrated in S5E01 is computed and cross-checked
here with fixed RNG seeds so the visuals, script, and DESCRIPTION.md stay 100% consistent.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


# ---------------------------------------------------------------------------
# Shared 54-participant fictitious 3-center trial (S5E01-S5E08 anchor)
# ---------------------------------------------------------------------------
# Center 1 Low-dose group: exact illustrative changes (-3, -1, 1, 3, 5, 7)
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


def _chi2_pdf(x: np.ndarray, df: int) -> np.ndarray:
    k = float(df)
    out = np.zeros_like(x, dtype=float)
    mask = x > 0
    xm = x[mask]
    log_c = -0.5 * k * math.log(2.0) - math.lgamma(0.5 * k)
    out[mask] = np.exp(log_c + (0.5 * k - 1.0) * np.log(xm) - 0.5 * xm)
    return out


def _t_pdf(x: np.ndarray, df: int) -> np.ndarray:
    v = float(df)
    log_c = math.lgamma(0.5 * (v + 1.0)) - math.lgamma(0.5 * v) - 0.5 * math.log(v * math.pi)
    return np.exp(log_c - 0.5 * (v + 1.0) * np.log1p((x * x) / v))


def _f_pdf(x: np.ndarray, d1: int, d2: int) -> np.ndarray:
    a, b = float(d1), float(d2)
    out = np.zeros_like(x, dtype=float)
    mask = x > 0
    xm = x[mask]
    log_beta = math.lgamma(0.5 * a) + math.lgamma(0.5 * b) - math.lgamma(0.5 * (a + b))
    log_num = 0.5 * a * math.log(a / b) + (0.5 * a - 1.0) * np.log(xm)
    log_den = 0.5 * (a + b) * np.log1p((a / b) * xm)
    out[mask] = np.exp(log_num - log_den - log_beta)
    return out


def compute_all_data() -> Dict[str, Any]:
    # 1. Exact worked example: Center 1 Low-dose group (n = 6)
    xs = np.array([p["change"] for p in C1_LOW_PARTICIPANTS], dtype=float)
    for p in C1_LOW_PARTICIPANTS:
        assert p["followup"] - p["baseline"] == p["change"]
    n_low = len(xs)
    mean_low = float(np.mean(xs))
    devs_low = (xs - mean_low).tolist()
    ss_low = float(np.sum((xs - mean_low) ** 2))
    var_low = float(np.var(xs, ddof=1))
    sd_low = float(np.sqrt(var_low))
    se_low = float(sd_low / math.sqrt(n_low))

    assert abs(mean_low - 2.0) < 1e-12
    assert abs(ss_low - 70.0) < 1e-12
    assert abs(var_low - 14.0) < 1e-12
    assert abs(sd_low - math.sqrt(14.0)) < 1e-12
    assert abs(se_low - math.sqrt(14.0 / 6.0)) < 1e-12

    # 2. Repeated sampling simulation from N(mu=2, sigma=4): n=6 vs n=24 (M=2000 rounds)
    mu_pop = 2.0
    sigma_pop = 4.0
    n_rounds = 2000
    rng_pop = np.random.default_rng(20265101)
    draws_n6 = rng_pop.normal(mu_pop, sigma_pop, size=(n_rounds, 6))
    means_n6 = draws_n6.mean(axis=1)
    sds_n6 = draws_n6.std(axis=1, ddof=1)

    rng_pop24 = np.random.default_rng(20265102)
    draws_n24 = rng_pop24.normal(mu_pop, sigma_pop, size=(n_rounds, 24))
    means_n24 = draws_n24.mean(axis=1)

    se_theo_n6 = sigma_pop / math.sqrt(6.0)
    se_theo_n24 = sigma_pop / math.sqrt(24.0)
    se_theo_n96 = sigma_pop / math.sqrt(96.0)

    # First 8 showcase rounds for step-by-step animation
    showcase_rounds_n6 = [
        {"points": [round(float(v), 2) for v in draws_n6[i]], "mean": round(float(means_n6[i]), 3)}
        for i in range(8)
    ]

    # 3. AI benchmark re-sampling illustration: item-level gap ~ N(mu=+1.5, sigma=8.0)
    ai_mu = 1.5
    ai_sigma = 8.0
    rng_ai = np.random.default_rng(20265103)
    ai_items_100 = rng_ai.normal(ai_mu, ai_sigma, size=100)
    ai_n_list = [25, 100, 400]
    ai_stats = {}
    for n_q in ai_n_list:
        se_q = ai_sigma / math.sqrt(n_q)
        # Exact theoretical P(mean < 0) = Phi(-mu / se)
        p_neg = 0.5 * math.erfc((ai_mu / se_q) / math.sqrt(2.0))
        sim_means = rng_ai.normal(ai_mu, ai_sigma, size=(4000, n_q)).mean(axis=1)
        ai_stats[str(n_q)] = {
            "n": n_q,
            "se_theo": round(se_q, 3),
            "p_neg_theo_pct": round(p_neg * 100.0, 2),
            "sim_means_sample": [round(float(v), 3) for v in sim_means[:240]],
        }

    # Opening hook: 6 repeated 25-question benchmark draws showing jitter around +1.5
    rng_hook = np.random.default_rng(20265104)
    hook_rounds = [round(float(v), 2) for v in rng_hook.normal(ai_mu, ai_sigma / 5.0, size=6)]
    # Make sure first draw is clearly positive and one draw dips below zero for clear visual storytelling
    # Use deterministic actual draws from seed 20265104 (let's verify them in output)

    # 4. Normal geometry (n=3) showcase vector for 3D orthogonal projection
    # Pick a clean 3D sample vector x = (1.0, 3.0, 5.0)? Wait: pick non-symmetric so projection is vivid:
    # x = (0.5, 4.2, 2.8) -> mean = 2.5, xbar_vec = (2.5, 2.5, 2.5), e = (-2.0, 1.7, 0.3), dot(e, 1) = 0
    geom_x = [0.5, 4.2, 2.8]
    geom_mean = sum(geom_x) / 3.0
    geom_e = [round(v - geom_mean, 4) for v in geom_x]
    assert abs(sum(geom_e)) < 1e-12

    # 5. Distribution curves for chi2(5), t(5), F(5, 10)
    x_chi2 = np.linspace(0.0, 18.0, 181)
    x_t = np.linspace(-4.5, 4.5, 181)
    x_f = np.linspace(0.0, 5.5, 181)

    return {
        "c1_low": {
            "participants": C1_LOW_PARTICIPANTS,
            "n": n_low,
            "mean": mean_low,
            "devs": devs_low,
            "ss": ss_low,
            "var": var_low,
            "sd": sd_low,
            "se": se_low,
        },
        "pop_sim": {
            "mu": mu_pop,
            "sigma": sigma_pop,
            "n_rounds": n_rounds,
            "se_theo_n6": se_theo_n6,
            "se_theo_n24": se_theo_n24,
            "se_theo_n96": se_theo_n96,
            "emp_mean_n6": float(means_n6.mean()),
            "emp_se_n6": float(means_n6.std(ddof=1)),
            "emp_avg_sd_n6": float(sds_n6.mean()),
            "emp_mean_n24": float(means_n24.mean()),
            "emp_se_n24": float(means_n24.std(ddof=1)),
            "means_n6": [round(float(v), 3) for v in means_n6],
            "means_n24": [round(float(v), 3) for v in means_n24],
            "showcase_rounds_n6": showcase_rounds_n6,
        },
        "ai_sim": {
            "mu": ai_mu,
            "sigma": ai_sigma,
            "items_100": [round(float(v), 2) for v in ai_items_100],
            "emp_item_sd": round(float(ai_items_100.std(ddof=1)), 2),
            "hook_rounds": hook_rounds,
            "by_n": ai_stats,
        },
        "geom": {
            "x": geom_x,
            "mean": geom_mean,
            "e": geom_e,
        },
        "curves": {
            "chi2_x": x_chi2.tolist(),
            "chi2_df5": _chi2_pdf(x_chi2, 5).tolist(),
            "chi2_df10": _chi2_pdf(x_chi2, 10).tolist(),
            "t_x": x_t.tolist(),
            "t_df5": _t_pdf(x_t, 5).tolist(),
            "z_pdf": _normal_pdf(x_t, 0.0, 1.0).tolist(),
            "f_x": x_f.tolist(),
            "f_5_10": _f_pdf(x_f, 5, 10).tolist(),
        },
    }


def main() -> None:
    data = compute_all_data()
    low = data["c1_low"]
    sim = data["pop_sim"]
    ai = data["ai_sim"]
    print("=== S5E01 Numerical Verification ===")
    print(f"C1 Low-dose (n={low['n']}): x = {[p['change'] for p in low['participants']]}")
    print(f"  mean = {low['mean']:.4f}, SS = {low['ss']:.4f}, s^2 = {low['var']:.4f}")
    print(f"  s = sqrt(14) = {low['sd']:.4f}, SE_hat = s/sqrt(6) = {low['se']:.4f}")
    print(f"Population N({sim['mu']}, {sim['sigma']}^2), M={sim['n_rounds']} rounds:")
    print(f"  n=6 : theo SE = {sim['se_theo_n6']:.4f} | emp SE = {sim['emp_se_n6']:.4f} | emp mean = {sim['emp_mean_n6']:.4f} | avg sample SD = {sim['emp_avg_sd_n6']:.4f}")
    print(f"  n=24: theo SE = {sim['se_theo_n24']:.4f} | emp SE = {sim['emp_se_n24']:.4f} | emp mean = {sim['emp_mean_n24']:.4f}")
    print(f"  n=96: theo SE = {sim['se_theo_n96']:.4f}")
    print(f"AI benchmark sim N(mu={ai['mu']}, sigma={ai['sigma']}):")
    print(f"  hook_rounds (n=25): {ai['hook_rounds']}")
    for k, v in ai["by_n"].items():
        print(f"  n={k:>3}: SE = {v['se_theo']:.3f}, P(mean<0) = {v['p_neg_theo_pct']:.2f}%")
    print(f"  100-item sample SD = {ai['emp_item_sd']:.2f}")

    out_path = Path(__file__).resolve().parent / "work" / "sim_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"Saved simulation cache: {out_path}")


if __name__ == "__main__":
    main()
