"""Numerical computations and pedagogical simulations for S3E04 (Survival Analysis).

Every statistic cited in STORYBOARD.md, narration, charts, and DESCRIPTION.md is
computed deterministically here and cached for fast rendering.
"""

from functools import lru_cache
import math

import numpy as np


def kaplan_meier(times, events):
    """Exact Kaplan-Meier product-limit estimator with Greenwood standard errors.

    Returns dict with step coordinates (t, s, se, ci_lo, ci_hi), risk table rows,
    censoring coordinates (c_t, c_s), and median survival time (or None).
    """
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    order = np.argsort(times, kind="mergesort")
    times = times[order]
    events = events[order]

    n_total = len(times)
    unique_t = np.unique(times)

    step_t = [0.0]
    step_s = [1.0]
    step_se = [0.0]
    censor_t = []
    censor_s = []
    table = []

    s_cur = 1.0
    greenwood_sum = 0.0
    at_risk = n_total

    for t_val in unique_t:
        mask = times == t_val
        d_j = int(np.sum(events[mask] == 1))
        c_j = int(np.sum(events[mask] == 0))

        if d_j > 0:
            s_prev = s_cur
            s_cur = s_prev * (1.0 - d_j / at_risk)
            if at_risk > d_j:
                greenwood_sum += d_j / (at_risk * (at_risk - d_j))
            se_cur = s_cur * math.sqrt(greenwood_sum) if greenwood_sum > 0 else 0.0
            step_t.append(float(t_val))
            step_s.append(float(s_cur))
            step_se.append(float(se_cur))
            table.append(
                {
                    "t": float(t_val),
                    "n": int(at_risk),
                    "d": d_j,
                    "c": c_j,
                    "s": float(s_cur),
                    "se": float(se_cur),
                }
            )
        if c_j > 0:
            censor_t.append(float(t_val))
            censor_s.append(float(s_cur))
            if d_j == 0:
                table.append(
                    {
                        "t": float(t_val),
                        "n": int(at_risk),
                        "d": 0,
                        "c": c_j,
                        "s": float(s_cur),
                        "se": float(s_cur * math.sqrt(greenwood_sum) if greenwood_sum > 0 else 0.0),
                    }
                )
        at_risk -= d_j + c_j

    step_t = np.asarray(step_t, dtype=float)
    step_s = np.asarray(step_s, dtype=float)
    step_se = np.asarray(step_se, dtype=float)
    ci_lo = np.clip(step_s - 1.96 * step_se, 0.0, 1.0)
    ci_hi = np.clip(step_s + 1.96 * step_se, 0.0, 1.0)

    median = None
    below = np.where(step_s <= 0.5)[0]
    if len(below) > 0:
        median = float(step_t[below[0]])

    return {
        "t": step_t,
        "s": step_s,
        "se": step_se,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "censor_t": np.asarray(censor_t, dtype=float),
        "censor_s": np.asarray(censor_s, dtype=float),
        "table": table,
        "median": median,
    }


def eval_km_at(km, t_query):
    """Evaluate right-continuous KM step function at scalar or array t_query."""
    idx = np.searchsorted(km["t"], t_query, side="right") - 1
    idx = np.clip(idx, 0, len(km["s"]) - 1)
    return km["s"][idx]


def rmst_from_km(km, tau):
    """Exact area under the KM step curve on [0, tau]."""
    ts = km["t"]
    ss = km["s"]
    area = 0.0
    for i in range(len(ts)):
        t0 = ts[i]
        if t0 >= tau:
            break
        t1 = ts[i + 1] if i + 1 < len(ts) else tau
        t1 = min(t1, tau)
        area += ss[i] * max(0.0, t1 - t0)
    return float(area)


@lru_cache(maxsize=1)
def toy_10_cohort():
    """Pedagogical 10-patient cohort (24-month follow-up) for swimmer plot & KM walkthrough."""
    # (patient_id, observed_month, event_1_or_censored_0, reason)
    patients = [
        (1, 3.0, 1, "事件"),
        (2, 5.0, 0, "失访"),
        (3, 7.0, 1, "事件"),
        (4, 9.0, 0, "失访"),
        (5, 12.0, 1, "事件"),
        (6, 12.0, 1, "事件"),
        (7, 15.0, 0, "失访"),
        (8, 18.0, 1, "事件"),
        (9, 21.0, 0, "截止"),
        (10, 24.0, 0, "截止"),
    ]
    times = np.array([p[1] for p in patients], dtype=float)
    events = np.array([p[2] for p in patients], dtype=int)
    km = kaplan_meier(times, events)

    # Naive 1: drop censored patients completely
    ev_mask = events == 1
    km_drop = kaplan_meier(times[ev_mask], events[ev_mask])

    # Naive 2: treat censored patients as surviving past 24 months
    t_alive = np.where(ev_mask, times, 24.0)
    km_alive = kaplan_meier(t_alive, events)

    return {
        "patients": patients,
        "km": km,
        "km_drop": km_drop,
        "km_alive": km_alive,
        "s18_km": float(eval_km_at(km, 18.0)),
        "s18_drop": float(eval_km_at(km_drop, 18.0)),
        "s18_alive": float(eval_km_at(km_alive, 18.0)),
    }


@lru_cache(maxsize=1)
def censoring_bias_cohort():
    """2,000-patient teaching simulation proving why deleting or ignoring right censoring fails.

    True survival: Exponential with median = 18.0 months (lambda = ln(2)/18).
    Follow-up: administrative cutoff at 24 months + independent random dropout Exp(median=30m).
    """
    rng = np.random.default_rng(20260401)
    n = 2000
    true_median = 18.0
    lam_t = math.log(2.0) / true_median
    lam_c = math.log(2.0) / 30.0

    t_true = rng.exponential(1.0 / lam_t, size=n)
    c_drop = rng.exponential(1.0 / lam_c, size=n)
    c_time = np.minimum(c_drop, 24.0)

    obs_t = np.minimum(t_true, c_time)
    event = (t_true <= c_time).astype(int)

    km_valid = kaplan_meier(obs_t, event)
    km_drop = kaplan_meier(obs_t[event == 1], np.ones(int(np.sum(event)), dtype=int))
    obs_alive = np.where(event == 1, obs_t, 24.0)
    km_alive = kaplan_meier(obs_alive, event)

    true_s24 = math.exp(-lam_t * 24.0)
    km_s24 = float(eval_km_at(km_valid, 24.0))
    drop_s24 = float(eval_km_at(km_drop, 24.0))
    alive_s24 = float(eval_km_at(km_alive, 24.0))
    # Naive alive proportion at 24m (1 - total_events / n)
    naive_alive_prop24 = 1.0 - float(np.mean(event))

    return {
        "n": n,
        "n_events": int(np.sum(event)),
        "n_censored": int(n - np.sum(event)),
        "censor_pct": float(100.0 * (1.0 - np.mean(event))),
        "true_median": true_median,
        "lam_t": lam_t,
        "true_s24": true_s24,
        "km": km_valid,
        "km_drop": km_drop,
        "km_alive": km_alive,
        "km_median": float(km_valid["median"]),
        "drop_median": float(km_drop["median"]),
        "km_s24": km_s24,
        "drop_s24": drop_s24,
        "alive_s24": alive_s24,
        "naive_alive_prop24": naive_alive_prop24,
    }


@lru_cache(maxsize=1)
def cox_partial_likelihood_sim():
    """Simulate 1,000-patient two-arm Weibull survival cohort (true beta = -ln(2), HR = 0.50)
    and maximize the exact Cox partial log-likelihood via Newton-Raphson.
    """
    rng = np.random.default_rng(20260402)
    n = 1000
    x = np.concatenate([np.zeros(n // 2), np.ones(n // 2)])
    true_beta = -math.log(2.0)  # HR = 0.50
    shape = 1.25
    scale0 = 18.0
    u = rng.uniform(1e-9, 1.0 - 1e-9, size=n)
    # S(t|x) = exp(-(t/scale0)^shape * exp(beta*x))
    t_true = scale0 * (-np.log(u) / np.exp(true_beta * x)) ** (1.0 / shape)
    c_time = np.minimum(rng.uniform(10.0, 42.0, size=n), 36.0)
    obs_t = np.minimum(t_true, c_time)
    event = (t_true <= c_time).astype(int)

    order = np.argsort(obs_t, kind="mergesort")
    obs_t = obs_t[order]
    event = event[order]
    x = x[order]

    def partial_loglik(beta):
        eta = beta * x
        exp_eta = np.exp(eta)
        # Risk set sums from right to left (no ties in continuous simulation)
        rev_sum = np.cumsum(exp_eta[::-1])[::-1]
        ll = np.sum(event * (eta - np.log(rev_sum)))
        return float(ll)

    def score_and_info(beta):
        exp_eta = np.exp(beta * x)
        s0 = np.cumsum(exp_eta[::-1])[::-1]
        s1 = np.cumsum((x * exp_eta)[::-1])[::-1]
        s2 = np.cumsum(((x ** 2) * exp_eta)[::-1])[::-1]
        mean_x = s1 / s0
        var_x = s2 / s0 - mean_x ** 2
        score = float(np.sum(event * (x - mean_x)))
        info = float(np.sum(event * var_x))
        return score, info

    beta_hat = 0.0
    for _ in range(15):
        sc, inf = score_and_info(beta_hat)
        step = sc / inf
        beta_hat += step
        if abs(step) < 1e-10:
            break
    _, info_hat = score_and_info(beta_hat)
    se_beta = 1.0 / math.sqrt(info_hat)
    hr_hat = math.exp(beta_hat)
    hr_lo = math.exp(beta_hat - 1.96 * se_beta)
    hr_hi = math.exp(beta_hat + 1.96 * se_beta)

    grid = np.linspace(-1.45, 0.25, 171)
    ll_vals = np.array([partial_loglik(b) for b in grid])

    return {
        "n": n,
        "n_events": int(np.sum(event)),
        "true_beta": true_beta,
        "true_hr": 0.50,
        "beta_hat": float(beta_hat),
        "se_beta": float(se_beta),
        "hr_hat": float(hr_hat),
        "hr_ci": (float(hr_lo), float(hr_hi)),
        "grid": grid,
        "ll_vals": ll_vals,
        "ll_max": float(partial_loglik(beta_hat)),
    }


@lru_cache(maxsize=1)
def ai_eos_hazard_demo():
    """Discrete-time hazard h(t) = P(EOS at t | length >= t) and survival S(t) = P(L > t)
    for two LLM generation regimes (Concise vs Detailed reasoning).
    """
    ts = np.arange(1, 65, dtype=float)
    # Concise answer: hazard rises around token 18-32
    h_short = 0.008 + 0.115 / (1.0 + np.exp(-(ts - 22.0) / 4.2))
    s_short = np.cumprod(1.0 - h_short)
    # Detailed chain-of-thought: low early hazard, rises around token 45-60
    h_long = 0.004 + 0.085 / (1.0 + np.exp(-(ts - 48.0) / 5.5))
    s_long = np.cumprod(1.0 - h_long)

    med_short = int(ts[np.argmax(s_short <= 0.5)])
    med_long = int(ts[np.argmax(s_long <= 0.5)])
    return {
        "t": ts,
        "h_short": h_short,
        "s_short": s_short,
        "h_long": h_long,
        "s_long": s_long,
        "med_short": med_short,
        "med_long": med_long,
    }


@lru_cache(maxsize=1)
def keynote024_anchored_curves():
    """Pedagogical smooth/stepped KM reconstruction anchored to published KEYNOTE-024 milestones.

    Published anchors (Reck et al. NEJM 2016, N=305: 154 pembro vs 151 chemo; JCO 2021 5-yr update):
      - PFS: median 10.3m vs 6.0m, HR = 0.50 (95% CI 0.37-0.68, P < 0.001)
      - OS (5-yr): median 26.3m vs 13.4m, HR = 0.62 (95% CI 0.48-0.81),
                   5-year (60m) OS rate 31.9% vs 16.3%, effective crossover 66.0%.
    """
    # Calibrated anchor points (months, S(t)) matching published medians & 5-yr OS plateaus
    pembro_anchors = np.array([
        (0.0, 1.000), (3.0, 0.89), (6.0, 0.80), (12.0, 0.70), (18.0, 0.60),
        (24.0, 0.525), (26.3, 0.500), (36.0, 0.435), (48.0, 0.365), (60.0, 0.319), (66.0, 0.310),
    ])
    chemo_anchors = np.array([
        (0.0, 1.000), (3.0, 0.85), (6.0, 0.72), (12.0, 0.54), (13.4, 0.500),
        (18.0, 0.415), (24.0, 0.345), (36.0, 0.250), (48.0, 0.195), (60.0, 0.163), (66.0, 0.155),
    ])
    # Convert to fine stepped KM-like curves for visual realism
    def _stepify(anchors, seed, n_steps=38):
        rng = np.random.default_rng(seed)
        t_grid = np.sort(np.concatenate([anchors[:, 0], rng.uniform(0.8, 64.0, size=n_steps)]))
        t_grid = np.unique(np.round(t_grid, 2))
        s_grid = np.interp(t_grid, anchors[:, 0], anchors[:, 1])
        # Enforce exact monotonicity
        s_grid = np.minimum.accumulate(s_grid)
        censor_idx = np.linspace(len(t_grid) // 2, len(t_grid) - 2, 7, dtype=int)
        return t_grid, s_grid, t_grid[censor_idx], s_grid[censor_idx]

    tp, sp, ctp, csp = _stepify(pembro_anchors, 20260410)
    tc, sc, ctc, csc = _stepify(chemo_anchors, 20260411)
    return {
        "n_total": 305,
        "n_pembro": 154,
        "n_chemo": 151,
        "pfs_med_pembro": 10.3,
        "pfs_med_chemo": 6.0,
        "pfs_hr": 0.50,
        "pfs_ci": (0.37, 0.68),
        "os_med_pembro": 26.3,
        "os_med_chemo": 13.4,
        "os_hr": 0.62,
        "os_ci": (0.48, 0.81),
        "os_5yr_pembro": 31.9,
        "os_5yr_chemo": 16.3,
        "crossover_pct": 66.0,
        "pembro": (tp, sp, ctp, csp),
        "chemo": (tc, sc, ctc, csc),
    }


@lru_cache(maxsize=1)
def non_ph_rmst_sim():
    """Pedagogical non-proportional-hazards (crossing survival curves) + RMST(60m) example.

    Arm A (Standard): constant moderate hazard.
    Arm B (Delayed-effect / high-early-risk therapy): higher hazard in months 0-12,
    then steep drop in hazard after month 12 -> curves cross near month 18, long tail wins.
    """
    t = np.linspace(0.0, 60.0, 241)
    # Arm A: constant hazard 0.032 / month -> S_A(t) = exp(-0.032 t)
    h_a = np.full_like(t, 0.032)
    H_a = np.cumsum(h_a) * (t[1] - t[0])
    H_a[0] = 0.0
    s_a = np.exp(-H_a)

    # Arm B: early hazard 0.058 transitioning smoothly around t=10m down to 0.008 / month
    h_b = 0.008 + 0.050 / (1.0 + np.exp((t - 9.5) / 2.2))
    H_b = np.cumsum(h_b) * (t[1] - t[0])
    H_b[0] = 0.0
    s_b = np.exp(-H_b)

    cross_idx = int(np.where((t > 4.0) & (s_b >= s_a))[0][0])
    t_cross = float(t[cross_idx])
    rmst_a = float(np.trapezoid(s_a, t))
    rmst_b = float(np.trapezoid(s_b, t))
    delta_rmst = rmst_b - rmst_a

    # log(-log S(t)) vs log(t) for t >= 1.5
    mask = t >= 1.5
    log_t = np.log(t[mask])
    clog_a = np.log(-np.log(np.clip(s_a[mask], 1e-6, 1.0 - 1e-6)))
    clog_b = np.log(-np.log(np.clip(s_b[mask], 1e-6, 1.0 - 1e-6)))

    return {
        "t": t,
        "s_a": s_a,
        "s_b": s_b,
        "h_a": h_a,
        "h_b": h_b,
        "t_cross": t_cross,
        "rmst_a": rmst_a,
        "rmst_b": rmst_b,
        "delta_rmst": delta_rmst,
        "log_t": log_t,
        "clog_a": clog_a,
        "clog_b": clog_b,
    }


def main():
    toy = toy_10_cohort()
    print("=== 10-Patient Walkthrough ===")
    for row in toy["km"]["table"]:
        print(f"t={row['t']:4.0f} | n={row['n']:2d}, d={row['d']}, c={row['c']} | S={row['s']:.3f} (SE={row['se']:.3f})")
    print(f"KM median={toy['km']['median']}m | Drop-censored median={toy['km_drop']['median']}m | S(18) KM={toy['s18_km']:.3f} vs Drop={toy['s18_drop']:.3f} vs Alive={toy['s18_alive']:.3f}")

    bias = censoring_bias_cohort()
    print("\n=== 2,000-Patient Censoring Bias Simulation ===")
    print(f"Events={bias['n_events']}, Censored={bias['n_censored']} ({bias['censor_pct']:.1f}%)")
    print(f"True median={bias['true_median']:.1f}m | KM median={bias['km_median']:.1f}m | Drop-censored median={bias['drop_median']:.1f}m")
    print(f"S(24m): True={bias['true_s24']*100:.1f}% | KM={bias['km_s24']*100:.1f}% | Drop={bias['drop_s24']*100:.1f}% | Treat-as-alive={bias['naive_alive_prop24']*100:.1f}%")

    cox = cox_partial_likelihood_sim()
    print("\n=== 1,000-Patient Cox Partial Likelihood Fit ===")
    print(f"Events={cox['n_events']}/{cox['n']} | True beta={cox['true_beta']:.3f} (HR=0.50)")
    print(f"MLE beta_hat={cox['beta_hat']:.3f} +/- {cox['se_beta']:.3f} | HR_hat={cox['hr_hat']:.3f} (95% CI {cox['hr_ci'][0]:.2f}-{cox['hr_ci'][1]:.2f})")

    eos = ai_eos_hazard_demo()
    print("\n=== LLM <EOS> Discrete Hazard Demo ===")
    print(f"Concise median length={eos['med_short']} tokens | CoT median length={eos['med_long']} tokens")

    rmst = non_ph_rmst_sim()
    print("\n=== Non-PH Crossing Curves & RMST(60m) ===")
    print(f"Crossing time={rmst['t_cross']:.1f}m | RMST_A={rmst['rmst_a']:.1f}m, RMST_B={rmst['rmst_b']:.1f}m, Delta=+{rmst['delta_rmst']:.1f}m")


if __name__ == "__main__":
    main()
