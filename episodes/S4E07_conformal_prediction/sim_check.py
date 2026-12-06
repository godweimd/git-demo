"""Deterministic mathematical verification and simulation data generator for S4E07.

Computes and verifies every quantitative figure used in S4E07 (Conformal Prediction):
  1. Modern deep network overconfidence calibration diagram (Guo et al. ICML 2017 concept)
  2. Concrete n=19 split conformal calibration example (alpha=0.10 -> k=ceil(20*0.9)=18)
  3. 5,000-trial finite-sample distribution-free coverage verification on skewed heavy-tailed data
     (n=199, alpha=0.10 -> guaranteed interval [0.900, 0.905))
  4. Adaptive Prediction Sets (APS, Romano et al. 2020): Easy vs Ambiguous example +
     Conformalized Quantile Regression (CQR, Romano et al. 2019) on heteroscedastic regression
  5. Distribution shift breakdown + Weighted Conformal Prediction (Tibshirani et al. 2019) +
     Adaptive Conformal Inference (ACI, Gibbs & Candès 2021) online recovery
  6. LLM Conformal Factuality published benchmarks (Mohri & Hashimoto, ICML 2024)
  7. Prostate pathology conformal triage published outcomes (Olsson et al., Nature Comms 2022)
  8. Imbalanced drug toxicity screening (5% toxic): Global CP failure vs Mondrian (Class-Conditional) CP

Run from repository root:
    python -m episodes.S4E07_conformal_prediction.sim_check
"""

import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "work" / "sim_data.json"


def build_overconfidence_calibration():
    """Simulate a typical overconfident modern neural network reliability diagram."""
    rng = np.random.default_rng(20264701)
    # 8 confidence bins from 0.25 to 0.98
    bin_centers = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    # Modern uncalibrated deep net: predicted softmax confidence systematically exceeds true accuracy
    # Simulate 4,000 test predictions with overconfident temperature sharpening
    logits_true = rng.normal(0.0, 1.35, size=(4000, 5))
    # True posterior probabilities (temperature=1.0)
    exp_t = np.exp(logits_true - logits_true.max(axis=1, keepdims=True))
    true_p = exp_t / exp_t.sum(axis=1, keepdims=True)
    # Sample true labels from true_p
    cdf = np.cumsum(true_p, axis=1)
    u = rng.random(4000)[:, None]
    y_true = (u > cdf).sum(axis=1)
    # Overconfident network logits scaled by sharp temperature (1/0.42) + slight noise
    sharp_logits = logits_true / 0.42 + rng.normal(0.0, 0.25, size=logits_true.shape)
    exp_s = np.exp(sharp_logits - sharp_logits.max(axis=1, keepdims=True))
    pred_p = exp_s / exp_s.sum(axis=1, keepdims=True)
    conf = pred_p.max(axis=1)
    acc = (pred_p.argmax(axis=1) == y_true).astype(float)

    edges = np.linspace(0.20, 1.00, 9)
    bins = []
    ece = 0.0
    for i in range(len(edges) - 1):
        mask = (conf >= edges[i]) & (conf < edges[i + 1] + (1e-9 if i == len(edges) - 2 else 0.0))
        cnt = int(mask.sum())
        if cnt > 0:
            mean_c = float(conf[mask].mean())
            mean_a = float(acc[mask].mean())
            ece += (cnt / len(conf)) * abs(mean_c - mean_a)
            bins.append({
                "center": round(bin_centers[i], 2),
                "mean_conf": round(mean_c, 4),
                "mean_acc": round(mean_a, 4),
                "count": cnt,
            })
    high_bin = bins[-1]
    return {
        "bins": bins,
        "ece": round(float(ece), 4),
        "high_conf_pred": round(high_bin["mean_conf"] * 100.0, 1),
        "high_conf_acc": round(high_bin["mean_acc"] * 100.0, 1),
    }


def build_split_toy_and_mc():
    """Exact n=19 toy calibration set + 5,000-trial non-Gaussian Monte Carlo verification."""
    # Toy n=19 nonconformity scores (1 - p_hat(y_true | x)) for alpha=0.10
    # k = ceil((19 + 1) * 0.90) = ceil(18.0) = 18
    rng_toy = np.random.default_rng(20264702)
    raw = np.sort(np.clip(rng_toy.beta(1.5, 4.8, size=19), 0.03, 0.88))
    # Ensure well-separated 18th and 19th scores for clear visual storytelling
    raw[17] = 0.48
    raw[18] = 0.76
    raw = np.sort(raw)
    n_toy = 19
    alpha = 0.10
    k_toy = math.ceil((n_toy + 1) * (1.0 - alpha))
    assert k_toy == 18
    q_hat_toy = float(raw[k_toy - 1])

    # 20,000-trial distribution-free finite-sample verification on skewed bimodal + heavy-tailed noise
    # (completely non-Gaussian: mixture of LogNormal + Student-t(df=2.5)!)
    rng_mc = np.random.default_rng(20264703)
    n_cal = 199
    k_cal = math.ceil((n_cal + 1) * (1.0 - alpha))  # ceil(200 * 0.9) = 180
    assert k_cal == 180
    n_trials = 20000
    # Generate all calibration + test nonconformity scores directly from heavy-tailed skewed dist
    # Each trial has n_cal + 1 exchangeable samples
    scores_all = np.abs(rng_mc.standard_t(df=2.5, size=(n_trials, n_cal + 1))) + 0.6 * rng_mc.lognormal(0.0, 0.7, size=(n_trials, n_cal + 1))
    cal_scores = scores_all[:, :n_cal]
    test_scores = scores_all[:, n_cal]
    # k-th smallest (0-indexed k_cal - 1)
    q_hats = np.partition(cal_scores, k_cal - 1, axis=1)[:, k_cal - 1]
    covered = (test_scores <= q_hats)
    emp_cov = float(covered.mean())
    lower_bound = k_cal / (n_cal + 1)
    upper_bound = 1.0 - alpha + 1.0 / (n_cal + 1)

    # Also compute empirical rank histogram of s_{n+1} across 20 equal bins (should be flat ~5%)
    ranks = (cal_scores < test_scores[:, None]).sum(axis=1) + 1  # in 1..200
    rank_hist, _ = np.histogram(ranks, bins=np.linspace(1, n_cal + 2, 21))
    rank_probs = [round(float(c / n_trials), 4) for c in rank_hist]

    return {
        "toy_n": n_toy,
        "toy_alpha": alpha,
        "toy_k": k_toy,
        "toy_q_hat": round(q_hat_toy, 3),
        "toy_scores": [round(float(v), 3) for v in raw],
        "mc_trials": n_trials,
        "mc_n": n_cal,
        "mc_k": k_cal,
        "mc_alpha": alpha,
        "mc_emp_coverage": round(emp_cov * 100.0, 2),
        "mc_lower_bound": round(lower_bound * 100.0, 2),
        "mc_upper_bound": round(upper_bound * 100.0, 2),
        "rank_bin_probs": rank_probs,
    }


def build_aps_and_cqr():
    """Adaptive Prediction Sets (classification) & CQR (heteroscedastic regression)."""
    # 1. APS concrete 4-class illustration (q_hat = 0.88)
    q_aps = 0.88
    easy_probs = [("良性痣", 0.93), ("脂溢角化", 0.04), ("基底细胞癌", 0.02), ("黑色素瘤", 0.01)]
    hard_probs = [("黑色素瘤", 0.44), ("发育不良痣", 0.33), ("基底细胞癌", 0.16), ("良性痣", 0.07)]
    # Cumulative sums: Easy -> [0.93] (size 1); Hard -> 0.44, 0.77, 0.93 -> includes top 3 (size 3)

    # 2. CQR vs Fixed-Width Split Conformal on heteroscedastic y = sin(1.45*x) + 0.25*x + noise(x)
    rng = np.random.default_rng(20264704)
    n_cal = 1500
    n_test = 4000
    alpha = 0.10

    def _gen_xy(m):
        x = rng.uniform(0.0, 4.0, size=m)
        mu = np.sin(1.45 * x) + 0.25 * x
        # Heteroscedastic noise: tight near x=0..1.5, wide burst near x=2.5..4.0
        sd = 0.16 + 0.55 * (1.0 / (1.0 + np.exp(-2.6 * (x - 2.2))))
        y = mu + rng.normal(0.0, sd)
        return x, y, mu, sd

    x_cal, y_cal, mu_cal, sd_cal = _gen_xy(n_cal)
    x_test, y_test, mu_test, sd_test = _gen_xy(n_test)

    # Fixed-width split conformal using point predictor mu_hat ≈ mu
    res_cal = np.abs(y_cal - mu_cal)
    k = math.ceil((n_cal + 1) * (1.0 - alpha))
    q_fixed = float(np.sort(res_cal)[k - 1])
    cov_fixed_all = float((np.abs(y_test - mu_test) <= q_fixed).mean())
    mask_lo = x_test < 1.5
    mask_hi = x_test > 2.7
    cov_fixed_lo = float((np.abs(y_test[mask_lo] - mu_test[mask_lo]) <= q_fixed).mean())
    cov_fixed_hi = float((np.abs(y_test[mask_hi] - mu_test[mask_hi]) <= q_fixed).mean())

    # CQR: base quantile regressors slightly under-dispersed (0.94 * z_0.95 * sd), then conformalized!
    z95 = 1.64485
    q_lo_cal = mu_cal - 0.94 * z95 * sd_cal
    q_hi_cal = mu_cal + 0.94 * z95 * sd_cal
    cqr_scores = np.maximum(q_lo_cal - y_cal, y_cal - q_hi_cal)
    q_cqr = float(np.sort(cqr_scores)[k - 1])

    q_lo_test = mu_test - 0.94 * z95 * sd_test - q_cqr
    q_hi_test = mu_test + 0.94 * z95 * sd_test + q_cqr
    in_cqr = (y_test >= q_lo_test) & (y_test <= q_hi_test)
    cov_cqr_all = float(in_cqr.mean())
    cov_cqr_lo = float(in_cqr[mask_lo].mean())
    cov_cqr_hi = float(in_cqr[mask_hi].mean())

    # Plotting curve grid and sparse scatter subset (85 points)
    x_grid = np.linspace(0.05, 3.95, 65)
    mu_g = np.sin(1.45 * x_grid) + 0.25 * x_grid
    sd_g = 0.16 + 0.55 * (1.0 / (1.0 + np.exp(-2.6 * (x_grid - 2.2))))
    scatter_idx = np.arange(0, 95)

    return {
        "q_aps": q_aps,
        "easy_probs": easy_probs,
        "hard_probs": hard_probs,
        "q_fixed": round(q_fixed, 3),
        "q_cqr": round(q_cqr, 3),
        "cov_fixed_all": round(cov_fixed_all * 100.0, 1),
        "cov_fixed_lo": round(cov_fixed_lo * 100.0, 1),
        "cov_fixed_hi": round(cov_fixed_hi * 100.0, 1),
        "cov_cqr_all": round(cov_cqr_all * 100.0, 1),
        "cov_cqr_lo": round(cov_cqr_lo * 100.0, 1),
        "cov_cqr_hi": round(cov_cqr_hi * 100.0, 1),
        "x_grid": [round(float(v), 3) for v in x_grid],
        "mu_grid": [round(float(v), 3) for v in mu_g],
        "fixed_lo": [round(float(v), 3) for v in (mu_g - q_fixed)],
        "fixed_hi": [round(float(v), 3) for v in (mu_g + q_fixed)],
        "cqr_lo": [round(float(v), 3) for v in (mu_g - 0.94 * z95 * sd_g - q_cqr)],
        "cqr_hi": [round(float(v), 3) for v in (mu_g + 0.94 * z95 * sd_g + q_cqr)],
        "scatter_x": [round(float(x_test[i]), 3) for i in scatter_idx],
        "scatter_y": [round(float(y_test[i]), 3) for i in scatter_idx],
    }


def build_shift_and_recovery():
    """Covariate shift breaking exchangeability + Weighted CP & ACI online tracking."""
    rng = np.random.default_rng(20264705)
    alpha = 0.10

    # 1. Covariate shift: P_cal(x) = N(0, 1), P_test(x) = N(0.85, 1); noise grows with |x|
    n_cal = 4000
    n_test = 4000
    shift_mu = 0.85
    x_cal = rng.normal(0.0, 1.0, size=n_cal)
    s_cal = np.abs(rng.normal(0.0, 0.30 + 0.70 * np.abs(x_cal)))

    x_test = rng.normal(shift_mu, 1.0, size=n_test)
    s_test = np.abs(rng.normal(0.0, 0.30 + 0.70 * np.abs(x_test)))

    # Standard (unweighted) split CP under shift
    k = math.ceil((n_cal + 1) * (1.0 - alpha))
    q_std = float(np.sort(s_cal)[k - 1])
    cov_shifted_std = float((s_test <= q_std).mean())

    # IID reference
    x_iid = rng.normal(0.0, 1.0, size=n_test)
    s_iid = np.abs(rng.normal(0.0, 0.30 + 0.70 * np.abs(x_iid)))
    cov_iid = float((s_iid <= q_std).mean())

    # Weighted Conformal Prediction (Tibshirani et al. 2019): exact likelihood ratio
    w_cal = np.exp(shift_mu * x_cal - 0.5 * shift_mu * shift_mu)
    w_test = np.exp(shift_mu * x_test - 0.5 * shift_mu * shift_mu)
    order = np.argsort(s_cal)
    s_sorted = s_cal[order]
    w_sorted = w_cal[order]
    w_cum = np.cumsum(w_sorted)
    w_sum = float(w_sorted.sum())

    covered_w = []
    for st, wt in zip(s_test, w_test):
        probs = w_cum / (w_sum + wt)
        idx = int(np.searchsorted(probs, 1.0 - alpha))
        q_w = float(s_sorted[idx]) if idx < n_cal else float("inf")
        covered_w.append(st <= q_w)
    cov_weighted = float(np.mean(covered_w))

    # 2. Online Adaptive Conformal Inference (ACI, Gibbs & Candès 2021) under step drift at t=40
    T = 120
    alpha_t = alpha
    gamma = 0.045
    errs_static = []
    errs_aci = []
    alphas_aci = []
    # Base calibration distribution of residuals
    base_res = np.sort(np.abs(rng.normal(0.0, 1.0, size=400)))
    for t_step in range(T):
        # At t=40, environment volatility jumps 1.85x (e.g. new hospital scanner or regime shift)
        vol = 1.0 if t_step < 40 else 1.85
        st = abs(rng.normal(0.0, vol))
        # Static q at 1 - alpha
        q_st = float(np.quantile(base_res, 1.0 - alpha))
        errs_static.append(1.0 if st > q_st else 0.0)
        # ACI q at 1 - alpha_t
        q_lvl = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
        q_ac = float("inf") if q_lvl >= 1.0 else (0.0 if q_lvl <= 0.0 else float(np.quantile(base_res, q_lvl)))
        err_ac = 1.0 if st > q_ac else 0.0
        errs_aci.append(err_ac)
        alphas_aci.append(round(alpha_t, 4))
        alpha_t = alpha_t + gamma * (alpha - err_ac)

    # Rolling 25-step coverage trajectories
    win = 25
    roll_static = []
    roll_aci = []
    for i in range(T):
        lo = max(0, i - win + 1)
        roll_static.append(round((1.0 - float(np.mean(errs_static[lo:i + 1]))) * 100.0, 1))
        roll_aci.append(round((1.0 - float(np.mean(errs_aci[lo:i + 1]))) * 100.0, 1))

    return {
        "cov_iid": round(cov_iid * 100.0, 1),
        "cov_shifted_std": round(cov_shifted_std * 100.0, 1),
        "cov_weighted": round(cov_weighted * 100.0, 1),
        "aci_T": T,
        "aci_drift_t": 40,
        "aci_roll_static": roll_static,
        "aci_roll_aci": roll_aci,
        "aci_post_static": round((1.0 - float(np.mean(errs_static[40:]))) * 100.0, 1),
        "aci_post_aci": round((1.0 - float(np.mean(errs_aci[40:]))) * 100.0, 1),
    }


def build_llm_and_bio():
    """Published LLM Conformal Factuality + Prostate Pathology + Imbalanced Toxicity Mondrian CP."""
    # 1. Mohri & Hashimoto (ICML 2024) published ballpark benchmarks on GPT-4
    llm_benchmarks = [
        {"task": "FActScore (传记事实)", "base": 30.0, "conformal": 80.0},
        {"task": "NaturalQuestions", "base": 78.0, "conformal": 93.0},
        {"task": "MATH (数学推理)", "base": 75.0, "conformal": 95.0},
    ]

    # 2. Olsson et al. (Nature Communications, 2022) STHLM3 Prostate Biopsy Pathology
    pathology = {
        "train_biopsies": 7788,
        "train_men": 1192,
        "test_biopsies": 3059,
        "test_men": 676,
        "internal_n": 794,
        "std_errors": 14,
        "std_err_pct": round(14 / 794 * 100.0, 2),  # ~1.76% (~2%)
        "cp_errors": 1,
        "cp_err_pct": round(1 / 794 * 100.0, 2),    # ~0.13% (~0.1%)
        "flagged_n": 175,
        "flagged_pct": round(175 / 794 * 100.0, 1), # 22.0%
        "auto_pct": round((794 - 175) / 794 * 100.0, 1),  # 78.0%
    }

    # 3. Deterministic Imbalanced Drug Toxicity Screening (Norinder 2014 / Alvarsson 2021 Mondrian CP)
    # 95% Non-Toxic (class 0), 5% Toxic (class 1), alpha = 0.10
    rng = np.random.default_rng(20264706)
    alpha = 0.10
    n_cal_safe, n_cal_tox = 3800, 200
    n_test_safe, n_test_tox = 3800, 200

    # Classifier outputs predicted toxicity probability p_tox(x)
    # Realistic overlapping scores: Safe ~ Beta(1.6, 6.2), Toxic ~ Beta(2.4, 2.5)
    p_cal_safe = rng.beta(1.6, 6.2, size=n_cal_safe)
    p_cal_tox = rng.beta(2.4, 2.5, size=n_cal_tox)
    p_test_safe = rng.beta(1.6, 6.2, size=n_test_safe)
    p_test_tox = rng.beta(2.4, 2.5, size=n_test_tox)

    # Nonconformity score for true class y: 1 - p_hat(y | x)
    # For safe (y=0): s = p_tox; For toxic (y=1): s = 1 - p_tox
    s_cal_safe = p_cal_safe
    s_cal_tox = 1.0 - p_cal_tox
    s_cal_all = np.concatenate([s_cal_safe, s_cal_tox])

    # Global Split CP threshold (dominated by 95% safe molecules!)
    k_all = math.ceil((len(s_cal_all) + 1) * (1.0 - alpha))
    q_global = float(np.sort(s_cal_all)[k_all - 1])

    # Test coverage under Global CP
    cov_global_safe = float((p_test_safe <= q_global).mean())
    cov_global_tox = float(((1.0 - p_test_tox) <= q_global).mean())
    cov_global_all = float((cov_global_safe * n_test_safe + cov_global_tox * n_test_tox) / (n_test_safe + n_test_tox))

    # Mondrian (Class-Conditional) CP: separate quantile per class!
    k_safe = math.ceil((n_cal_safe + 1) * (1.0 - alpha))
    k_tox = math.ceil((n_cal_tox + 1) * (1.0 - alpha))
    q_safe = float(np.sort(s_cal_safe)[k_safe - 1])
    q_tox = float(np.sort(s_cal_tox)[k_tox - 1])

    cov_mond_safe = float((p_test_safe <= q_safe).mean())
    cov_mond_tox = float(((1.0 - p_test_tox) <= q_tox).mean())

    # Prediction set breakdown on all 2,000 test molecules under Mondrian CP:
    p_test_all = np.concatenate([p_test_safe, p_test_tox])
    inc_safe = p_test_all <= q_safe
    inc_tox = (1.0 - p_test_all) <= q_tox
    n_only_safe = int((inc_safe & ~inc_tox).sum())
    n_only_tox = int((~inc_safe & inc_tox).sum())
    n_both = int((inc_safe & inc_tox).sum())
    n_empty = int((~inc_safe & ~inc_tox).sum())

    toxicity = {
        "imbalance_tox_pct": 5.0,
        "alpha": alpha,
        "q_global": round(q_global, 3),
        "q_safe": round(q_safe, 3),
        "q_tox": round(q_tox, 3),
        "cov_global_all": round(cov_global_all * 100.0, 1),
        "cov_global_safe": round(cov_global_safe * 100.0, 1),
        "cov_global_tox": round(cov_global_tox * 100.0, 1),
        "cov_mond_safe": round(cov_mond_safe * 100.0, 1),
        "cov_mond_tox": round(cov_mond_tox * 100.0, 1),
        "set_only_safe_pct": round(n_only_safe / (n_test_safe + n_test_tox) * 100.0, 1),
        "set_only_tox_pct": round(n_only_tox / (n_test_safe + n_test_tox) * 100.0, 1),
        "set_both_pct": round(n_both / (n_test_safe + n_test_tox) * 100.0, 1),
        "set_empty_pct": round(n_empty / (n_test_safe + n_test_tox) * 100.0, 1),
    }

    return {
        "llm_benchmarks": llm_benchmarks,
        "pathology": pathology,
        "toxicity": toxicity,
    }


def main():
    data = {
        "calibration": build_overconfidence_calibration(),
        "split_mc": build_split_toy_and_mc(),
        "aps_cqr": build_aps_and_cqr(),
        "shift": build_shift_and_recovery(),
        "applications": build_llm_and_bio(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved S4E07 simulation data -> {OUT_PATH}")
    print("--- Summary ---")
    print("Calibration ECE:", data["calibration"]["ece"],
          "| High bin conf:", data["calibration"]["high_conf_pred"], "% -> acc:", data["calibration"]["high_conf_acc"], "%")
    s = data["split_mc"]
    print(f"Toy n={s['toy_n']}, k={s['toy_k']}, q_hat={s['toy_q_hat']}")
    print(f"MC {s['mc_trials']} trials (n={s['mc_n']}, non-Gaussian): emp={s['mc_emp_coverage']}% in [{s['mc_lower_bound']}%, {s['mc_upper_bound']}%)")
    a = data["aps_cqr"]
    print(f"Fixed CP cov: all={a['cov_fixed_all']}% (low-noise={a['cov_fixed_lo']}%, high-noise={a['cov_fixed_hi']}%)")
    print(f"CQR      cov: all={a['cov_cqr_all']}% (low-noise={a['cov_cqr_lo']}%, high-noise={a['cov_cqr_hi']}%)")
    sh = data["shift"]
    print(f"Shift: IID={sh['cov_iid']}% -> Shifted Std={sh['cov_shifted_std']}% -> Weighted CP={sh['cov_weighted']}%")
    print(f"ACI post-drift: Static={sh['aci_post_static']}% -> ACI={sh['aci_post_aci']}%")
    tx = data["applications"]["toxicity"]
    print(f"Toxicity (5% toxic): Global tox cov={tx['cov_global_tox']}% (overall {tx['cov_global_all']}%) | Mondrian tox cov={tx['cov_mond_tox']}%, safe={tx['cov_mond_safe']}%")
    print(f"Mondrian sets: OnlySafe={tx['set_only_safe_pct']}%, Uncertain={tx['set_both_pct']}%, OnlyTox={tx['set_only_tox_pct']}%, Empty={tx['set_empty_pct']}%")


if __name__ == "__main__":
    main()
