"""Deterministic numerical & Monte Carlo verification for S5E02.

Every number shown on screen or narrated in S5E02 is computed and cross-checked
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


def _irwin_hall_n4_pdf(s: np.ndarray) -> np.ndarray:
    """Exact PDF of sum of 4 i.i.d. Uniform(0, 1) variables on [0, 4]."""
    out = np.zeros_like(s, dtype=float)
    mask = (s > 0.0) & (s < 4.0)
    sm = s[mask]
    val = np.zeros_like(sm)
    for k, coeff in ((0, 1.0), (1, -4.0), (2, 6.0), (3, -4.0)):
        d = np.maximum(sm - k, 0.0)
        val += coeff * (d ** 3)
    out[mask] = val / 6.0
    return out


def _chi2_pdf(x: np.ndarray, df: int) -> np.ndarray:
    k = float(df)
    out = np.zeros_like(x, dtype=float)
    mask = x > 0.0
    xm = x[mask]
    log_c = -0.5 * k * math.log(2.0) - math.lgamma(0.5 * k)
    out[mask] = np.exp(log_c + (0.5 * k - 1.0) * np.log(xm) - 0.5 * xm)
    return out


def compute_all_data() -> Dict[str, Any]:
    # -----------------------------------------------------------------------
    # 1. Core worked example: Uniform(0, theta) sample (2, 4, 5, 7), n = 4
    # -----------------------------------------------------------------------
    u_sample = [2, 4, 5, 7]
    u_n = len(u_sample)
    u_mean = sum(u_sample) / u_n
    u_max = max(u_sample)
    u_mom = 2.0 * u_mean
    u_mle = float(u_max)
    u_ub = ((u_n + 1.0) / u_n) * u_max

    assert abs(u_mean - 4.5) < 1e-12
    assert abs(u_mom - 9.0) < 1e-12
    assert abs(u_mle - 7.0) < 1e-12
    assert abs(u_ub - 8.75) < 1e-12

    # Edge-case contradiction for MoM: (1, 1, 1, 9) -> 2*xbar = 6 < 9
    edge_sample = [1, 1, 1, 9]
    edge_mean = sum(edge_sample) / len(edge_sample)
    edge_mom = 2.0 * edge_mean
    assert abs(edge_mom - 6.0) < 1e-12 and edge_mom < max(edge_sample)

    # -----------------------------------------------------------------------
    # 2. Sampling distribution race: U(0, theta=10), n=4, M=5000 rounds
    # -----------------------------------------------------------------------
    theta_true = 10.0
    n_race = 4
    m_race = 5000
    rng_u = np.random.default_rng(20265201)
    u_draws = rng_u.uniform(0.0, theta_true, size=(m_race, n_race))
    est_mom = 2.0 * u_draws.mean(axis=1)
    est_mle = u_draws.max(axis=1)
    est_ub = ((n_race + 1.0) / n_race) * est_mle
    est_minmse = ((n_race + 2.0) / (n_race + 1.0)) * est_mle

    # Exact theoretical moments for theta = 10, n = 4
    theo_mom = {
        "mean": theta_true,
        "bias": 0.0,
        "var": (theta_true ** 2) / (3.0 * n_race),
        "sd": theta_true / math.sqrt(3.0 * n_race),
        "mse": (theta_true ** 2) / (3.0 * n_race),
    }
    theo_mle = {
        "mean": (n_race / (n_race + 1.0)) * theta_true,
        "bias": -theta_true / (n_race + 1.0),
        "var": (n_race / (((n_race + 1.0) ** 2) * (n_race + 2.0))) * (theta_true ** 2),
        "sd": math.sqrt(n_race / (((n_race + 1.0) ** 2) * (n_race + 2.0))) * theta_true,
        "mse": (2.0 / ((n_race + 1.0) * (n_race + 2.0))) * (theta_true ** 2),
    }
    theo_ub = {
        "mean": theta_true,
        "bias": 0.0,
        "var": (theta_true ** 2) / (n_race * (n_race + 2.0)),
        "sd": theta_true / math.sqrt(n_race * (n_race + 2.0)),
        "mse": (theta_true ** 2) / (n_race * (n_race + 2.0)),
    }
    theo_minmse = {
        "c": (n_race + 2.0) / (n_race + 1.0),
        "mean": (n_race * (n_race + 2.0) / ((n_race + 1.0) ** 2)) * theta_true,
        "bias": -theta_true / ((n_race + 1.0) ** 2),
        "mse": (theta_true ** 2) / ((n_race + 1.0) ** 2),
    }

    assert abs(theo_mom["mse"] - 100.0 / 12.0) < 1e-12
    assert abs(theo_mle["mse"] - 100.0 / 15.0) < 1e-12
    assert abs(theo_ub["mse"] - 100.0 / 24.0) < 1e-12
    assert abs(theo_minmse["mse"] - 4.0) < 1e-12

    def _emp_stats(arr: np.ndarray) -> Dict[str, float]:
        mean_v = float(np.mean(arr))
        bias_v = mean_v - theta_true
        var_v = float(np.var(arr, ddof=0))
        mse_v = float(np.mean((arr - theta_true) ** 2))
        return {
            "mean": round(mean_v, 3),
            "bias": round(bias_v, 3),
            "var": round(var_v, 3),
            "sd": round(math.sqrt(var_v), 3),
            "mse": round(mse_v, 3),
            "under_rate_pct": round(float(np.mean(arr < theta_true)) * 100.0, 2),
        }

    # Exact smooth PDF curves on [0, 18]
    x_grid = np.linspace(0.0, 18.0, 361)
    pdf_mom = (2.0 / theta_true) * _irwin_hall_n4_pdf((2.0 / theta_true) * x_grid)
    pdf_mle = np.where((x_grid >= 0.0) & (x_grid <= theta_true), 4.0 * (x_grid ** 3) / (theta_true ** 4), 0.0)
    ub_cap = ((n_race + 1.0) / n_race) * theta_true  # 12.5
    pdf_ub = np.where(
        (x_grid >= 0.0) & (x_grid <= ub_cap),
        (n_race / ub_cap) * ((x_grid / ub_cap) ** (n_race - 1)),
        0.0,
    )

    # Consistency & Efficiency curve across sample sizes n
    n_curve = [2, 3, 4, 6, 8, 12, 16, 24, 40]
    mse_by_n = [
        {
            "n": nv,
            "mom": round((theta_true ** 2) / (3.0 * nv), 4),
            "mle": round((2.0 * (theta_true ** 2)) / ((nv + 1.0) * (nv + 2.0)), 4),
            "ub": round((theta_true ** 2) / (nv * (nv + 2.0)), 4),
        }
        for nv in n_curve
    ]

    # -----------------------------------------------------------------------
    # 3. AI synthetic bounded queueing latency: U(0, theta=80 ms), n=8
    # -----------------------------------------------------------------------
    ai_theta = 80.0
    ai_n = 8
    ai_rounds = 4000
    rng_ai = np.random.default_rng(20265202)
    # Showcase single probe batch of n=8 requests (sorted for clear reading)
    ai_batch_raw = np.round(rng_ai.uniform(0.0, ai_theta, size=ai_n), 1)
    ai_batch = sorted(float(v) for v in ai_batch_raw)
    ai_batch_mean = float(np.mean(ai_batch))
    ai_batch_max = float(max(ai_batch))
    ai_batch_mom = 2.0 * ai_batch_mean
    ai_batch_mle = ai_batch_max
    ai_batch_ub = ((ai_n + 1.0) / ai_n) * ai_batch_max

    ai_draws = rng_ai.uniform(0.0, ai_theta, size=(ai_rounds, ai_n))
    ai_mom_sim = 2.0 * ai_draws.mean(axis=1)
    ai_mle_sim = ai_draws.max(axis=1)
    ai_ub_sim = ((ai_n + 1.0) / ai_n) * ai_mle_sim

    ai_theo = {
        "mom": {
            "bias": 0.0,
            "rmse": round(ai_theta / math.sqrt(3.0 * ai_n), 2),
        },
        "mle": {
            "bias": round(-ai_theta / (ai_n + 1.0), 2),
            "rmse": round(ai_theta * math.sqrt(2.0 / ((ai_n + 1.0) * (ai_n + 2.0))), 2),
        },
        "ub": {
            "bias": 0.0,
            "rmse": round(ai_theta / math.sqrt(ai_n * (ai_n + 2.0)), 2),
        },
    }

    def _ai_emp(arr: np.ndarray) -> Dict[str, float]:
        return {
            "mean": round(float(np.mean(arr)), 2),
            "bias": round(float(np.mean(arr) - ai_theta), 2),
            "rmse": round(float(math.sqrt(np.mean((arr - ai_theta) ** 2))), 2),
            "under_pct": round(float(np.mean(arr < ai_theta)) * 100.0, 1),
            "sample_dots": [round(float(v), 2) for v in arr[:160]],
        }

    # -----------------------------------------------------------------------
    # 4. Biostatistics: Shared 54-participant trial, Center 1 Low-dose (n=6)
    # -----------------------------------------------------------------------
    xs = np.array([p["change"] for p in C1_LOW_PARTICIPANTS], dtype=float)
    for p in C1_LOW_PARTICIPANTS:
        assert p["followup"] - p["baseline"] == p["change"]
    n_bio = len(xs)
    mean_bio = float(np.mean(xs))
    ss_bio = float(np.sum((xs - mean_bio) ** 2))
    var_mle_bio = ss_bio / n_bio
    sd_mle_bio = math.sqrt(var_mle_bio)
    se_mle_bio = sd_mle_bio / math.sqrt(n_bio)
    var_ub_bio = ss_bio / (n_bio - 1)
    sd_ub_bio = math.sqrt(var_ub_bio)
    se_ub_bio = sd_ub_bio / math.sqrt(n_bio)

    assert abs(mean_bio - 2.0) < 1e-12
    assert abs(ss_bio - 70.0) < 1e-12
    assert abs(var_mle_bio - 70.0 / 6.0) < 1e-12
    assert abs(var_ub_bio - 14.0) < 1e-12

    # Repeated sampling from N(mu=2, sigma^2=16), n=6, M=5000 rounds
    mu_pop = 2.0
    sigma_pop = 4.0
    var_pop = sigma_pop ** 2  # 16.0
    m_bio = 5000
    rng_bio = np.random.default_rng(20265203)
    bio_draws = rng_bio.normal(mu_pop, sigma_pop, size=(m_bio, n_bio))
    bio_means = bio_draws.mean(axis=1)
    bio_ss = np.sum((bio_draws - bio_means[:, None]) ** 2, axis=1)
    bio_var_mle = bio_ss / n_bio
    bio_var_ub = bio_ss / (n_bio - 1)

    # Check 95% t_5 CI coverage using unbiased s vs biased MLE sigma_hat (t_{0.975, 5} = 2.5705818)
    t_crit_5 = 2.5705818366147395
    half_ub = t_crit_5 * np.sqrt(bio_var_ub / n_bio)
    half_mle = t_crit_5 * np.sqrt(bio_var_mle / n_bio)
    cov_ub_pct = float(np.mean(np.abs(bio_means - mu_pop) <= half_ub)) * 100.0
    cov_mle_pct = float(np.mean(np.abs(bio_means - mu_pop) <= half_mle)) * 100.0

    # Exact theoretical variance estimator moments under N(mu, sigma^2=16), n=6
    bio_theo = {
        "true_var": var_pop,
        "mle": {
            "mean": var_pop * (n_bio - 1) / n_bio,  # 13.3333
            "bias": -var_pop / n_bio,               # -2.6667
            "bias_pct": -100.0 / n_bio,             # -16.67%
            "var": 2.0 * (n_bio - 1) * (var_pop ** 2) / (n_bio ** 2),  # 71.1111
            "mse": (2.0 * (n_bio - 1) + 1.0) * (var_pop ** 2) / (n_bio ** 2),  # 78.2222
        },
        "ub": {
            "mean": var_pop,                        # 16.0
            "bias": 0.0,
            "var": 2.0 * (var_pop ** 2) / (n_bio - 1),  # 102.4
            "mse": 2.0 * (var_pop ** 2) / (n_bio - 1),  # 102.4
        },
    }

    # Smooth PDFs for S^2 and sigma_hat_MLE^2 on [0, 48]
    v_grid = np.linspace(0.0, 48.0, 241)
    # (n-1)*S^2 / sigma^2 ~ chi2(5) -> S^2 = (sigma^2 / 5) * W -> f_{S^2}(v) = (5/sigma^2) * f_chi2((5/sigma^2)*v)
    scale_ub = (n_bio - 1) / var_pop
    scale_mle = n_bio / var_pop
    pdf_var_ub = scale_ub * _chi2_pdf(scale_ub * v_grid, n_bio - 1)
    pdf_var_mle = scale_mle * _chi2_pdf(scale_mle * v_grid, n_bio - 1)

    return {
        "worked_uniform": {
            "sample": u_sample,
            "n": u_n,
            "mean": u_mean,
            "max": u_max,
            "mom": u_mom,
            "mle": u_mle,
            "ub": u_ub,
            "edge_sample": edge_sample,
            "edge_mean": edge_mean,
            "edge_mom": edge_mom,
        },
        "uniform_race": {
            "theta": theta_true,
            "n": n_race,
            "rounds": m_race,
            "theo": {
                "mom": theo_mom,
                "mle": theo_mle,
                "ub": theo_ub,
                "minmse": theo_minmse,
            },
            "emp": {
                "mom": _emp_stats(est_mom),
                "mle": _emp_stats(est_mle),
                "ub": _emp_stats(est_ub),
                "minmse": _emp_stats(est_minmse),
            },
            "x_grid": x_grid.tolist(),
            "pdf_mom": pdf_mom.tolist(),
            "pdf_mle": pdf_mle.tolist(),
            "pdf_ub": pdf_ub.tolist(),
            "mse_by_n": mse_by_n,
        },
        "ai_latency": {
            "theta": ai_theta,
            "n": ai_n,
            "rounds": ai_rounds,
            "batch": ai_batch,
            "batch_mean": round(ai_batch_mean, 2),
            "batch_max": round(ai_batch_max, 2),
            "batch_mom": round(ai_batch_mom, 2),
            "batch_mle": round(ai_batch_mle, 2),
            "batch_ub": round(ai_batch_ub, 2),
            "theo": ai_theo,
            "emp": {
                "mom": _ai_emp(ai_mom_sim),
                "mle": _ai_emp(ai_mle_sim),
                "ub": _ai_emp(ai_ub_sim),
            },
        },
        "biostat_var": {
            "participants": C1_LOW_PARTICIPANTS,
            "n": n_bio,
            "mean": mean_bio,
            "ss": ss_bio,
            "var_mle": round(var_mle_bio, 4),
            "sd_mle": round(sd_mle_bio, 4),
            "se_mle": round(se_mle_bio, 4),
            "var_ub": round(var_ub_bio, 4),
            "sd_ub": round(sd_ub_bio, 4),
            "se_ub": round(se_ub_bio, 4),
            "pop_mu": mu_pop,
            "pop_sigma": sigma_pop,
            "pop_var": var_pop,
            "rounds": m_bio,
            "theo": bio_theo,
            "emp": {
                "mle_mean": round(float(np.mean(bio_var_mle)), 3),
                "mle_mse": round(float(np.mean((bio_var_mle - var_pop) ** 2)), 2),
                "ub_mean": round(float(np.mean(bio_var_ub)), 3),
                "ub_mse": round(float(np.mean((bio_var_ub - var_pop) ** 2)), 2),
                "cov_ub_pct": round(cov_ub_pct, 2),
                "cov_mle_pct": round(cov_mle_pct, 2),
            },
            "v_grid": v_grid.tolist(),
            "pdf_var_ub": pdf_var_ub.tolist(),
            "pdf_var_mle": pdf_var_mle.tolist(),
        },
    }


def main() -> None:
    data = compute_all_data()
    wu = data["worked_uniform"]
    ur = data["uniform_race"]
    ai = data["ai_latency"]
    bv = data["biostat_var"]

    print("=== S5E02 Numerical Verification ===")
    print(f"1. Uniform worked sample {wu['sample']} (n={wu['n']}):")
    print(f"   xbar={wu['mean']}, MoM={wu['mom']}, MLE={wu['mle']}, Unbiased={wu['ub']}")
    print(f"   Edge case {wu['edge_sample']} -> MoM={wu['edge_mom']} < max={max(wu['edge_sample'])}")
    print(f"2. U(0, {ur['theta']}) Race (n={ur['n']}, M={ur['rounds']}):")
    for k in ("mom", "mle", "ub"):
        t = ur["theo"][k]
        e = ur["emp"][k]
        print(
            f"   {k.upper():>3} | theo: mean={t['mean']:.2f}, bias={t['bias']:+.2f}, var={t['var']:.2f}, MSE={t['mse']:.2f}"
            f" | emp: mean={e['mean']:.2f}, var={e['var']:.2f}, MSE={e['mse']:.2f}"
        )
    print(f"   Min-MSE c*={ur['theo']['minmse']['c']:.2f}: theo MSE={ur['theo']['minmse']['mse']:.2f}")
    print(f"3. AI Synthetic Bounded Latency U(0, {ai['theta']} ms), n={ai['n']}:")
    print(f"   Batch: {ai['batch']}")
    print(f"   mean={ai['batch_mean']}, MoM={ai['batch_mom']}, MLE={ai['batch_mle']}, UB={ai['batch_ub']}")
    for k in ("mom", "mle", "ub"):
        t = ai["theo"][k]
        e = ai["emp"][k]
        print(f"   {k.upper():>3} | theo RMSE={t['rmse']:.2f} ms (bias {t['bias']:+.2f}) | emp RMSE={e['rmse']:.2f} ms, under={e['under_pct']}%")
    print(f"4. Biostat C1 Low-dose (n={bv['n']}): SS={bv['ss']}")
    print(f"   MLE var = {bv['var_mle']:.3f} (sd={bv['sd_mle']:.3f}, SE={bv['se_mle']:.3f})")
    print(f"   UB  var = {bv['var_ub']:.3f} (sd={bv['sd_ub']:.3f}, SE={bv['se_ub']:.3f})")
    print(f"   Sim N(2, 16), n=6, M={bv['rounds']}:")
    print(f"   MLE mean={bv['emp']['mle_mean']:.2f} (theo {bv['theo']['mle']['mean']:.2f}), MSE={bv['emp']['mle_mse']:.2f} (theo {bv['theo']['mle']['mse']:.2f}), 95% t-CI cov={bv['emp']['cov_mle_pct']:.2f}%")
    print(f"   UB  mean={bv['emp']['ub_mean']:.2f} (theo {bv['theo']['ub']['mean']:.2f}), MSE={bv['emp']['ub_mse']:.2f} (theo {bv['theo']['ub']['mse']:.2f}), 95% t-CI cov={bv['emp']['cov_ub_pct']:.2f}%")

    out_path = Path(__file__).resolve().parent / "work" / "sim_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"Saved simulation cache: {out_path}")


if __name__ == "__main__":
    main()
