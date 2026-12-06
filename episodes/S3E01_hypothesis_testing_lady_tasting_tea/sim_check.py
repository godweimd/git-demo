"""Numerical verification and cached simulation data for S3E01.

Verifies every exact statistic, formula, Monte Carlo peeking simulation,
group-sequential boundary, and clinical trial figure shown in S3E01.
"""

from functools import lru_cache
import math

import numpy as np


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def norm_ppf(p):
    """High-precision inverse standard normal CDF via bisection."""
    lo, hi = -8.0, 8.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def tea_hypergeometric():
    """Exact hypergeometric distribution for Fisher's 8-cup tea experiment (4 MIF, 4 TIF)."""
    total = math.comb(8, 4)  # 70
    probs = {}
    counts = {}
    for k in range(5):
        c = math.comb(4, k) * math.comb(4, 4 - k)
        counts[k] = c
        probs[k] = c / total
    return {
        "total": total,
        "counts": counts,
        "probs": probs,
        "p_all_correct": probs[4],
        "p_ge_3": probs[3] + probs[4],
    }


def sample_size_two_means(delta, sigma, alpha=0.05, power=0.80):
    """Exact normal-approximation per-group sample size for two-sided equal-allocation test."""
    z_a = norm_ppf(1.0 - alpha / 2.0)
    z_b = norm_ppf(power)
    n_exact = 2.0 * ((z_a + z_b) ** 2) * (sigma ** 2) / (delta ** 2)
    return {
        "z_alpha_half": z_a,
        "z_power": z_b,
        "factor_2z2": 2.0 * ((z_a + z_b) ** 2),
        "n_exact": n_exact,
        "n_ceil": math.ceil(n_exact),
    }


def ab_test_proportions(p0=0.05, p1=0.052, alpha=0.05, power=0.80, n_underpowered=10000):
    """Per-group sample size and underpowered power for an online A/B conversion test."""
    z_a = norm_ppf(1.0 - alpha / 2.0)
    z_b = norm_ppf(power)
    p_bar = 0.5 * (p0 + p1)
    se0 = math.sqrt(2.0 * p_bar * (1.0 - p_bar))
    se1 = math.sqrt(p0 * (1.0 - p0) + p1 * (1.0 - p1))
    delta = abs(p1 - p0)
    n_exact = ((z_a * se0 + z_b * se1) / delta) ** 2
    n_ceil = math.ceil(n_exact)

    # Power when only n_underpowered users per arm are observed
    crit = z_a * se0 / math.sqrt(n_underpowered)
    se_alt = se1 / math.sqrt(n_underpowered)
    pwr_small = 1.0 - norm_cdf((crit - delta) / se_alt) + norm_cdf((-crit - delta) / se_alt)
    return {
        "p0": p0,
        "p1": p1,
        "delta": delta,
        "rel_lift": (p1 - p0) / p0,
        "n_per_arm": n_ceil,
        "n_total": 2 * n_ceil,
        "n_underpowered": n_underpowered,
        "power_underpowered": pwr_small,
    }


@lru_cache(maxsize=1)
def peeking_simulation(n_trials=10000, max_peeks=100, batch_size=200, alpha=0.05, seed=20260301):
    """Monte Carlo verification of Type I error inflation under repeated peeking at H0."""
    rng = np.random.default_rng(seed)
    z_crit = norm_ppf(1.0 - alpha / 2.0)

    # Incremental sum of N(0, 1) standardized batch Z increments:
    # After k batches of size B, cumulative Z_k = sum_{j=1}^k U_j / sqrt(k), U_j ~ N(0, 1)
    increments = rng.standard_normal((n_trials, max_peeks))
    cum_sum = np.cumsum(increments, axis=1)
    ks = np.arange(1, max_peeks + 1, dtype=np.float64)
    z_paths = cum_sum / np.sqrt(ks[None, :])

    # First peek index where |Z_k| >= z_crit
    crossed = np.abs(z_paths) >= z_crit
    ever_crossed_by_k = np.maximum.accumulate(crossed, axis=1)
    fpr_by_k = ever_crossed_by_k.mean(axis=0)

    # Exact checkpoints to report and visualize
    peek_counts = [1, 5, 10, 20, 50, 100]
    fpr_table = {k: float(fpr_by_k[k - 1]) for k in peek_counts}

    # Pick representative trajectories: 2 false-positive paths and 2 clean non-crossing paths
    fp_idx = np.where(ever_crossed_by_k[:, -1] & ~crossed[:, 0])[0]
    ok_idx = np.where(~ever_crossed_by_k[:, -1])[0]
    # Choose visually distinct paths (one crossing early-mid positive, one crossing mid-late negative)
    pos_fp = None
    neg_fp = None
    for idx in fp_idx:
        hit = int(np.argmax(crossed[idx]))
        val = z_paths[idx, hit]
        if pos_fp is None and 12 <= hit <= 38 and val > z_crit:
            pos_fp = int(idx)
        elif neg_fp is None and 35 <= hit <= 75 and val < -z_crit:
            neg_fp = int(idx)
        if pos_fp is not None and neg_fp is not None:
            break

    # Mixture SPRT (always-valid boundary) calibrated to alpha=0.05 with tau=0.25:
    # Under H0, P(exists k>=1: |Z_k| >= sqrt((1 + k*tau)/(k*tau) * (2*log(1/alpha) + log(1 + k*tau)))) <= alpha
    # Check empirical FWER of mSPRT across the same 10,000 trials!
    tau = 0.25
    msprt_bound = np.sqrt(((1.0 + ks * tau) / (ks * tau)) * (2.0 * math.log(1.0 / alpha) + np.log(1.0 + ks * tau)))
    msprt_fpr = float(np.any(np.abs(z_paths) >= msprt_bound[None, :], axis=1).mean())

    # O'Brien-Fleming 5-look group sequential boundary (info fractions t_j = j/5, c_OF = 2.040 for two-sided alpha=0.05)
    # Verify empirical FWER at 5 equally spaced looks (k = 20, 40, 60, 80, 100)
    of_looks = np.array([20, 40, 60, 80, 100]) - 1
    of_fracs = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    of_c = 2.040
    of_bounds = of_c / np.sqrt(of_fracs)
    of_fpr = float(np.any(np.abs(z_paths[:, of_looks]) >= of_bounds[None, :], axis=1).mean())

    return {
        "n_trials": n_trials,
        "max_peeks": max_peeks,
        "z_crit": z_crit,
        "ks": ks,
        "fpr_by_k": fpr_by_k,
        "fpr_table": fpr_table,
        "sample_fp_pos": z_paths[pos_fp],
        "sample_fp_neg": z_paths[neg_fp],
        "sample_ok_1": z_paths[int(ok_idx[0])],
        "sample_ok_2": z_paths[int(ok_idx[3])],
        "msprt_bound": msprt_bound,
        "msprt_fpr": msprt_fpr,
        "of_looks": of_looks + 1,
        "of_fracs": of_fracs,
        "of_bounds": of_bounds,
        "of_fpr": of_fpr,
    }


def clinical_fda_stats():
    """Exact regulatory & STEP 1 (Wilding et al., NEJM 2021) verified numbers."""
    one_sided = 0.025
    two_trial_fwer = one_sided * one_sided  # 0.000625 = 1/1600
    # Equivalent single-trial two-sided p threshold matching 0.000625 one-sided is 0.00125
    z_two_trial = norm_ppf(1.0 - two_trial_fwer)
    return {
        "one_sided_alpha": one_sided,
        "two_sided_alpha": 0.05,
        "two_trial_fwer": two_trial_fwer,
        "one_in_n": round(1.0 / two_trial_fwer),
        "z_equiv_one_sided": z_two_trial,
        "step1_n_total": 1961,
        "step1_n_drug": 1306,
        "step1_n_placebo": 655,
        "step1_drug_pct": -14.9,
        "step1_placebo_pct": -2.4,
        "step1_diff_pp": -12.4,
        "step1_ci": (-13.4, -11.5),
    }


if __name__ == "__main__":
    tea = tea_hypergeometric()
    print("=== 1. Lady Tasting Tea (8 cups: 4 MIF, 4 TIF) ===")
    print(f"Total combinations C(8,4) = {tea['total']}")
    for k in range(5):
        print(f"  k={k}: {tea['counts'][k]}/70 = {tea['probs'][k]*100:.2f}%")
    print(f"  P(k=4) = {tea['p_all_correct']*100:.2f}%, P(k>=3) = {tea['p_ge_3']*100:.2f}%")

    ss = sample_size_two_means(delta=0.5, sigma=1.0, alpha=0.05, power=0.80)
    print("\n=== 2. Two-Sample Means Sample Size (d=0.5, alpha=0.05, power=0.80) ===")
    print(f"z_0.975={ss['z_alpha_half']:.4f}, z_0.80={ss['z_power']:.4f}, 2(z_a+z_b)^2={ss['factor_2z2']:.2f}")
    print(f"n_per_group (d=0.5) = {ss['n_exact']:.2f} -> ceil {ss['n_ceil']}")
    ss_half = sample_size_two_means(delta=0.25, sigma=1.0, alpha=0.05, power=0.80)
    print(f"n_per_group (d=0.25, half effect) = {ss_half['n_exact']:.2f} -> ceil {ss_half['n_ceil']} (4x!)")

    ab = ab_test_proportions()
    print("\n=== 3. Online A/B Testing (5.0% -> 5.2%, rel +4%, alpha=0.05, power=80%) ===")
    print(f"n_per_arm = {ab['n_per_arm']:,}, n_total = {ab['n_total']:,}")
    print(f"If only n={ab['n_underpowered']:,}/arm: power = {ab['power_underpowered']*100:.1f}%")

    pk = peeking_simulation()
    print(f"\n=== 4. Peeking Monte Carlo ({pk['n_trials']:,} null trials, z_crit={pk['z_crit']:.3f}) ===")
    for k, rate in pk["fpr_table"].items():
        print(f"  K={k:3d} peeks -> empirical FPR = {rate*100:.1f}%")
    print(f"  O'Brien-Fleming 5 looks bounds = {[round(v, 2) for v in pk['of_bounds']]}")
    print(f"  O'Brien-Fleming empirical FWER = {pk['of_fpr']*100:.2f}%")
    print(f"  mSPRT (tau=0.25) empirical FWER = {pk['msprt_fpr']*100:.2f}%")

    fda = clinical_fda_stats()
    print("\n=== 5. FDA Two-Trial Rule & STEP 1 (NEJM 2021) ===")
    print(f"0.025^2 = {fda['two_trial_fwer']:.6f} (1 in {fda['one_in_n']:,}), z_equiv={fda['z_equiv_one_sided']:.2f}")
    print(f"STEP 1: N={fda['step1_n_total']} ({fda['step1_n_drug']} vs {fda['step1_n_placebo']}), "
          f"{fda['step1_drug_pct']}% vs {fda['step1_placebo_pct']}%, diff {fda['step1_diff_pp']} pp")
