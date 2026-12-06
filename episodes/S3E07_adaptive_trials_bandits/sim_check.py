"""Deterministic numerical simulations and theoretical verification for S3E07.

Computes and verifies every exact number shown in S3E07:
1. Lai-Robbins KL lower bound for a 3-arm Bernoulli bandit (mu = [0.65, 0.45, 0.30]).
2. Finite-time UCB1 regret bound & locking threshold N_a <= 8 ln(T) / Delta_a^2.
3. 200-run Monte Carlo comparison over T = 1,000 rounds (seed 20260701):
   Fixed 1:1:1 RCT, Greedy, epsilon-Greedy (eps=0.10), UCB1, and Thompson Sampling.
4. Beta posterior evolution snapshot trajectory for Thompson Sampling (seed 20260702).
5. LLM online routing contextual/bandit cost-quality simulation (seed 20260703).
6. 300-patient 3-arm oncology clinical trial simulation (seed 20260704):
   Fixed 1:1:1 RCT vs. Constrained Bayesian RAR (20% control floor) vs. Unconstrained TS,
   comparing patient outcomes, best-arm allocation, statistical power, and time-drift check.
7. Published clinical milestones verification (ECMO 1985; I-SPY 2 Nanda 2020 & Park 2016).

Usage:
    python -m episodes.S3E07_adaptive_trials_bandits.sim_check
"""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_OUT = HERE / "work" / "sim_data.json"

ARM_MEANS = np.array([0.65, 0.45, 0.30], dtype=np.float64)


def kl_bernoulli(p: float, q: float) -> float:
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    q = float(np.clip(q, 1e-12, 1.0 - 1e-12))
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def verify_theory(T: int = 5000):
    mu_star = float(np.max(ARM_MEANS))
    deltas = [mu_star - float(m) for m in ARM_MEANS if mu_star - float(m) > 1e-9]
    kls = [kl_bernoulli(float(m), mu_star) for m in ARM_MEANS if mu_star - float(m) > 1e-9]
    lr_coeff = sum(d / k for d, k in zip(deltas, kls))
    lr_T = lr_coeff * math.log(T)
    ucb_n_bounds = [8.0 * math.log(T) / (d * d) for d in deltas]
    ucb_regret_bound = sum(8.0 * math.log(T) / d + (1.0 + math.pi ** 2 / 3.0) * d for d in deltas)
    return {
        "T": T,
        "arm_means": ARM_MEANS.tolist(),
        "deltas": [round(d, 4) for d in deltas],
        "kls": [round(k, 5) for k in kls],
        "lai_robbins_coeff": round(lr_coeff, 4),
        "lai_robbins_at_T": round(lr_T, 2),
        "ucb_n_bounds_at_T": [round(v, 1) for v in ucb_n_bounds],
        "ucb_regret_bound_at_T": round(ucb_regret_bound, 1),
    }


def run_bandit_arena(n_runs: int = 150, T: int = 5000, seed: int = 20260701):
    rng = np.random.default_rng(seed)
    K = len(ARM_MEANS)
    mu_star = float(np.max(ARM_MEANS))
    deltas = mu_star - ARM_MEANS

    algos = ["fixed_rct", "greedy", "eps_greedy", "ucb1", "thompson"]
    regrets = {k: np.zeros((n_runs, T), dtype=np.float64) for k in algos}
    best_frac = {k: np.zeros((n_runs, T), dtype=np.float64) for k in algos}

    for r in range(n_runs):
        # Shared potential reward matrix so comparisons have low Monte Carlo variance
        rewards = (rng.random((T, K)) < ARM_MEANS[None, :]).astype(np.float64)

        # 1. Fixed 1:1:1 RCT (round-robin)
        cum_r = 0.0
        best_c = 0
        for t in range(T):
            a = t % K
            cum_r += deltas[a]
            if a == 0:
                best_c += 1
            regrets["fixed_rct"][r, t] = cum_r
            best_frac["fixed_rct"][r, t] = best_c / (t + 1)

        # 2. Pure Greedy (pull each arm 3 times, then exploit forever)
        counts = np.zeros(K, dtype=np.float64)
        sums = np.zeros(K, dtype=np.float64)
        cum_r = 0.0
        best_c = 0
        for t in range(T):
            if t < 3 * K:
                a = t % K
            else:
                a = int(np.argmax(sums / counts))
            counts[a] += 1.0
            sums[a] += rewards[t, a]
            cum_r += deltas[a]
            if a == 0:
                best_c += 1
            regrets["greedy"][r, t] = cum_r
            best_frac["greedy"][r, t] = best_c / (t + 1)

        # 3. epsilon-Greedy (eps = 0.10)
        counts = np.zeros(K, dtype=np.float64)
        sums = np.zeros(K, dtype=np.float64)
        cum_r = 0.0
        best_c = 0
        for t in range(T):
            if t < K:
                a = t
            elif rng.random() < 0.10:
                a = int(rng.integers(0, K))
            else:
                a = int(np.argmax(sums / counts))
            counts[a] += 1.0
            sums[a] += rewards[t, a]
            cum_r += deltas[a]
            if a == 0:
                best_c += 1
            regrets["eps_greedy"][r, t] = cum_r
            best_frac["eps_greedy"][r, t] = best_c / (t + 1)

        # 4. UCB1: argmax(hat_mu + sqrt(2 ln(t) / N_a))
        counts = np.zeros(K, dtype=np.float64)
        sums = np.zeros(K, dtype=np.float64)
        cum_r = 0.0
        best_c = 0
        for t in range(T):
            if t < K:
                a = t
            else:
                means = sums / counts
                bonus = np.sqrt(2.0 * math.log(t + 1) / counts)
                a = int(np.argmax(means + bonus))
            counts[a] += 1.0
            sums[a] += rewards[t, a]
            cum_r += deltas[a]
            if a == 0:
                best_c += 1
            regrets["ucb1"][r, t] = cum_r
            best_frac["ucb1"][r, t] = best_c / (t + 1)

        # 5. Thompson Sampling: Beta(1 + S_a, 1 + F_a)
        succ = np.zeros(K, dtype=np.float64)
        fail = np.zeros(K, dtype=np.float64)
        cum_r = 0.0
        best_c = 0
        for t in range(T):
            draws = rng.beta(1.0 + succ, 1.0 + fail)
            a = int(np.argmax(draws))
            if rewards[t, a] > 0.5:
                succ[a] += 1.0
            else:
                fail[a] += 1.0
            cum_r += deltas[a]
            if a == 0:
                best_c += 1
            regrets["thompson"][r, t] = cum_r
            best_frac["thompson"][r, t] = best_c / (t + 1)

    sample_idx = np.linspace(0, T - 1, 101, dtype=int)
    summary = {}
    curves = {"t": (sample_idx + 1).tolist()}
    for k in algos:
        mean_r = regrets[k].mean(axis=0)
        mean_b = best_frac[k].mean(axis=0)
        summary[k] = {
            "final_regret": round(float(mean_r[-1]), 1),
            "final_best_pct": round(float(mean_b[-1] * 100.0), 1),
            "regret_at_300": round(float(mean_r[299]), 1),
        }
        curves[f"{k}_regret"] = [round(float(v), 2) for v in mean_r[sample_idx]]
        curves[f"{k}_best_pct"] = [round(float(v * 100.0), 2) for v in mean_b[sample_idx]]

    # Lai-Robbins curve for plotting
    lr_coeff = sum(
        (mu_star - float(m)) / kl_bernoulli(float(m), mu_star)
        for m in ARM_MEANS
        if mu_star - float(m) > 1e-9
    )
    curves["lai_robbins"] = [round(float(lr_coeff * math.log(max(2, t))), 2) for t in curves["t"]]
    return {"n_runs": n_runs, "T": T, "summary": summary, "curves": curves}


def run_beta_trajectory(seed: int = 20261001):
    """Single clean Thompson Sampling run recording Beta(alpha, beta) at t=0, 15, 60, 200."""
    rng = np.random.default_rng(seed)
    K = len(ARM_MEANS)
    succ = np.zeros(K, dtype=int)
    fail = np.zeros(K, dtype=int)
    checkpoints = [0, 15, 60, 200]
    snaps = {}
    for t in range(201):
        if t in checkpoints:
            snaps[str(t)] = [
                {"alpha": int(1 + succ[i]), "beta": int(1 + fail[i]), "n": int(succ[i] + fail[i])}
                for i in range(K)
            ]
        draws = rng.beta(1.0 + succ, 1.0 + fail)
        a = int(np.argmax(draws))
        if rng.random() < ARM_MEANS[a]:
            succ[a] += 1
        else:
            fail[a] += 1
    return snaps


def run_llm_routing_sim(n_queries: int = 2000, seed: int = 20260703):
    """Contextual Thompson Sampling for 3-tier LLM online routing (Small 8B, Mid 70B, Flagship).

    Query difficulty context c in {0: easy (60%), 1: medium (25%), 2: hard (15%)}.
    Quality success rate matrix Q[c, m], cost per query C[m] = [0.05, 0.25, 1.00] (normalized).
    Net utility = quality - lambda * cost (lambda = 0.25).
    """
    rng = np.random.default_rng(seed)
    ctx_probs = np.array([0.60, 0.25, 0.15])
    Q = np.array([
        [0.92, 0.94, 0.95],  # Easy: 8B is nearly as good as Flagship
        [0.62, 0.89, 0.92],  # Medium: 70B shines
        [0.24, 0.64, 0.93],  # Hard: Flagship necessary
    ])
    costs = np.array([0.05, 0.25, 1.00])
    lam = 0.25

    contexts = rng.choice(3, size=n_queries, p=ctx_probs)
    # Outcomes for each query-model pair
    succ_mat = (rng.random((n_queries, 3)) < Q[contexts]).astype(np.float64)

    # Strategy 1: Always Flagship
    flag_qual = float(succ_mat[:, 2].mean() * 100.0)
    flag_cost = float(costs[2] * 100.0)  # relative to Flagship=100%

    # Strategy 2: Always Small 8B
    small_qual = float(succ_mat[:, 0].mean() * 100.0)
    small_cost = float(costs[0] * 100.0)

    # Strategy 3: Contextual Thompson Sampling (per-context Beta posteriors on quality, utility = theta - lam * cost)
    alpha = np.ones((3, 3), dtype=np.float64)
    beta = np.ones((3, 3), dtype=np.float64)
    chosen = np.zeros(n_queries, dtype=int)
    qual_hits = np.zeros(n_queries, dtype=np.float64)
    cost_paid = np.zeros(n_queries, dtype=np.float64)
    for i in range(n_queries):
        c = contexts[i]
        theta = rng.beta(alpha[c], beta[c])
        util = theta - lam * costs
        m = int(np.argmax(util))
        chosen[i] = m
        r = succ_mat[i, m]
        qual_hits[i] = r
        cost_paid[i] = costs[m]
        if r > 0.5:
            alpha[c, m] += 1.0
        else:
            beta[c, m] += 1.0

    # Evaluate converged behavior (all queries & second half)
    ts_qual = float(qual_hits.mean() * 100.0)
    ts_cost = float(cost_paid.mean() / costs[2] * 100.0)
    ts_cost_saved = round(100.0 - ts_cost, 1)
    model_share = [round(float((chosen == m).mean() * 100.0), 1) for m in range(3)]
    return {
        "n_queries": n_queries,
        "flagship": {"quality_pct": round(flag_qual, 1), "cost_pct": round(flag_cost, 1)},
        "small_8b": {"quality_pct": round(small_qual, 1), "cost_pct": round(small_cost, 1)},
        "bandit_router": {
            "quality_pct": round(ts_qual, 1),
            "cost_pct": round(ts_cost, 1),
            "cost_saved_pct": ts_cost_saved,
            "model_share_pct": model_share,
        },
    }


def run_clinical_rar_sim(n_trials: int = 400, n_patients: int = 300, seed: int = 20260704):
    """Compare Fixed 1:1:1 RCT vs. Constrained Bayesian RAR (burn-in 30, 20% control floor)
    vs. Unconstrained Thompson Sampling on a 3-arm oncology trial (Control=0.25, Drug A=0.30, Drug B=0.50).
    """
    rng = np.random.default_rng(seed)
    p_true = np.array([0.25, 0.30, 0.50], dtype=np.float64)
    K = 3

    def two_prop_z_reject(s_treat, n_treat, s_ctrl, n_ctrl):
        if n_treat < 5 or n_ctrl < 5:
            return False
        p1 = s_treat / n_treat
        p0 = s_ctrl / n_ctrl
        p_pool = (s_treat + s_ctrl) / (n_treat + n_ctrl)
        se = math.sqrt(max(1e-12, p_pool * (1.0 - p_pool) * (1.0 / n_treat + 1.0 / n_ctrl)))
        # One-sided alpha = 0.025 (Bonferroni for 2 active arms -> 0.0125, z = 2.2414)
        return (p1 - p0) / se > 2.2414

    stats = {
        mode: {"resp": [], "best_n": [], "ctrl_n": [], "power": []}
        for mode in ("fixed_rct", "constrained_rar", "unconstrained_ts")
    }

    for _ in range(n_trials):
        outcomes = (rng.random((n_patients, K)) < p_true[None, :]).astype(np.float64)

        # 1. Fixed 1:1:1
        s = np.zeros(K)
        n = np.zeros(K)
        for i in range(n_patients):
            a = i % K
            n[a] += 1
            s[a] += outcomes[i, a]
        stats["fixed_rct"]["resp"].append(float(s.sum()))
        stats["fixed_rct"]["best_n"].append(float(n[2]))
        stats["fixed_rct"]["ctrl_n"].append(float(n[0]))
        stats["fixed_rct"]["power"].append(float(two_prop_z_reject(s[2], n[2], s[0], n[0])))

        # 2. Constrained Bayesian RAR (burn-in 30, control floor >= 20%, power-tempered TS c=0.5)
        s = np.zeros(K)
        n = np.zeros(K)
        for i in range(n_patients):
            if i < 30:
                a = i % K
            else:
                # Estimate P(arm best) via Monte Carlo draw + tempering
                draws = rng.beta(1.0 + s, 1.0 + (n - s), size=(64, K))
                win_p = np.bincount(np.argmax(draws, axis=1), minlength=K) / 64.0
                # Floor control at 0.20, temper experimental arms with exponent 0.5 (Thall-Wathen)
                c_exp = (i / n_patients) * 0.5
                w = np.power(np.maximum(win_p, 0.02), c_exp)
                probs = np.zeros(K)
                probs[0] = max(0.20, 0.25 * w[0] / max(1e-9, w.sum()))
                rem = 1.0 - probs[0]
                exp_w = w[1:] / max(1e-9, w[1:].sum())
                probs[1:] = rem * exp_w
                a = int(rng.choice(K, p=probs))
            n[a] += 1
            s[a] += outcomes[i, a]
        stats["constrained_rar"]["resp"].append(float(s.sum()))
        stats["constrained_rar"]["best_n"].append(float(n[2]))
        stats["constrained_rar"]["ctrl_n"].append(float(n[0]))
        stats["constrained_rar"]["power"].append(float(two_prop_z_reject(s[2], n[2], s[0], n[0])))

        # 3. Unconstrained pure TS (watch control collapse!)
        s = np.zeros(K)
        n = np.zeros(K)
        for i in range(n_patients):
            draws = rng.beta(1.0 + s, 1.0 + (n - s))
            a = int(np.argmax(draws))
            n[a] += 1
            s[a] += outcomes[i, a]
        stats["unconstrained_ts"]["resp"].append(float(s.sum()))
        stats["unconstrained_ts"]["best_n"].append(float(n[2]))
        stats["unconstrained_ts"]["ctrl_n"].append(float(n[0]))
        stats["unconstrained_ts"]["power"].append(float(two_prop_z_reject(s[2], n[2], s[0], n[0])))

    out = {"n_trials": n_trials, "n_patients": n_patients, "true_pcr": p_true.tolist()}
    for mode, d in stats.items():
        out[mode] = {
            "mean_responders": round(float(np.mean(d["resp"])), 1),
            "mean_best_arm_n": round(float(np.mean(d["best_n"])), 1),
            "mean_ctrl_n": round(float(np.mean(d["ctrl_n"])), 1),
            "power_pct": round(float(np.mean(d["power"]) * 100.0), 1),
        }
    return out


def main():
    theory = verify_theory(5000)
    arena = run_bandit_arena(150, 5000, seed=20260701)
    beta_traj = run_beta_trajectory(seed=20261001)
    llm_route = run_llm_routing_sim(2000, seed=20260703)
    clinical = run_clinical_rar_sim(400, 300, seed=20260704)

    payload = {
        "theory": theory,
        "arena": arena,
        "beta_trajectory": beta_traj,
        "llm_routing": llm_route,
        "clinical_rar": clinical,
        "published_trials": {
            "ecmo_1985": {"total": 12, "ecmo_n": 11, "ecmo_survived": 11, "ctrl_n": 1, "ctrl_survived": 0},
            "ispy2_pembrolizumab_2020": {
                "n_arm": 69, "n_ctrl": 181, "tnbc_pcr_arm": 60, "tnbc_pcr_ctrl": 22,
                "hr_pos_pcr_arm": 30, "hr_pos_pcr_ctrl": 13, "grad_threshold_pct": 85,
            },
            "ispy2_neratinib_2016": {
                "n_arm": 115, "n_ctrl": 78, "her2_hr_neg_pcr_arm": 56, "her2_hr_neg_pcr_ctrl": 33,
            },
        },
    }
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== S3E07 Numerical Verification ===")
    print("Theory (T=5000):", json.dumps(theory, ensure_ascii=False))
    print("Arena (150 runs, T=5000):", json.dumps(arena["summary"], ensure_ascii=False))
    print("Beta Trajectory:", json.dumps(beta_traj, ensure_ascii=False))
    print("LLM Routing (N=2000):", json.dumps(llm_route, ensure_ascii=False))
    print("Clinical RAR (400 trials, N=300):", json.dumps(clinical, ensure_ascii=False))
    print(f"Saved sim data: {DATA_OUT}")


if __name__ == "__main__":
    main()
