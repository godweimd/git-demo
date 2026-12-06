"""Deterministic numerical calculations & pedagogical simulations for S3E06.

Run directly to verify every number cited in narration, charts, and DESCRIPTION.md:
    python -m episodes.S3E06_causal_inference_simpson_paradox.sim_check
"""

from functools import lru_cache
import math
import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@lru_cache(maxsize=1)
def kidney_stone_simpson():
    """Charig et al. (1986, BMJ) / Julious & Mullee (1994, BMJ) exact 700-patient counts."""
    # Treatment A = Open Surgery, Treatment B = Percutaneous Nephrolithotomy (PCNL)
    small_a = (81, 87)     # 93.10%
    small_b = (234, 270)   # 86.67%
    large_a = (192, 263)   # 73.00%
    large_b = (55, 80)     # 68.75%

    tot_a = (small_a[0] + large_a[0], small_a[1] + large_a[1])  # 273 / 350 = 78.00%
    tot_b = (small_b[0] + large_b[0], small_b[1] + large_b[1])  # 289 / 350 = 82.57%

    n_small = small_a[1] + small_b[1]  # 357
    n_large = large_a[1] + large_b[1]  # 343
    n_total = n_small + n_large        # 700
    p_small = n_small / n_total        # 0.5100
    p_large = n_large / n_total        # 0.4900

    r_small_a = small_a[0] / small_a[1]
    r_small_b = small_b[0] / small_b[1]
    r_large_a = large_a[0] / large_a[1]
    r_large_b = large_b[0] / large_b[1]
    r_tot_a = tot_a[0] / tot_a[1]
    r_tot_b = tot_b[0] / tot_b[1]

    # Backdoor adjustment P(Y=1 | do(X)) = sum_z P(Y=1 | X, Z=z) P(Z=z)
    do_a = r_small_a * p_small + r_large_a * p_large
    do_b = r_small_b * p_small + r_large_b * p_large

    return {
        "small_a": small_a,
        "small_b": small_b,
        "large_a": large_a,
        "large_b": large_b,
        "tot_a": tot_a,
        "tot_b": tot_b,
        "r_small_a": r_small_a,
        "r_small_b": r_small_b,
        "r_large_a": r_large_a,
        "r_large_b": r_large_b,
        "r_tot_a": r_tot_a,
        "r_tot_b": r_tot_b,
        "w_large_a": large_a[1] / tot_a[1],  # 263/350 = 75.1%
        "w_small_b": small_b[1] / tot_b[1],  # 270/350 = 77.1%
        "p_small": p_small,
        "p_large": p_large,
        "do_a": do_a,
        "do_b": do_b,
        "do_diff": do_a - do_b,
        "naive_diff": r_tot_a - r_tot_b,
    }


@lru_cache(maxsize=1)
def cornfield_sensitivity_curve(rr_obs=9.0):
    """Exact Cornfield (1959) & Ding-VanderWeele E-value boundary for observed RR."""
    # Minimum joint confounder strength: (RR_XU * RR_UY) / (RR_XU + RR_UY - 1) >= RR_obs
    # Solve for RR_UY as a function of RR_XU > RR_obs:
    # RR_UY = RR_obs * (RR_XU - 1) / (RR_XU - RR_obs)
    xs = np.linspace(rr_obs + 0.18, 45.0, 260)
    ys = rr_obs * (xs - 1.0) / (xs - rr_obs)
    e_val = rr_obs + math.sqrt(rr_obs * (rr_obs - 1.0))

    # Also compute a milder RR_obs = 2.0 comparison curve
    rr_mild = 2.0
    xs_mild = np.linspace(rr_mild + 0.08, 45.0, 240)
    ys_mild = rr_mild * (xs_mild - 1.0) / (xs_mild - rr_mild)
    e_val_mild = rr_mild + math.sqrt(rr_mild * (rr_mild - 1.0))

    return {
        "rr_obs": rr_obs,
        "e_val": e_val,
        "xs": xs,
        "ys": ys,
        "rr_mild": rr_mild,
        "e_val_mild": e_val_mild,
        "xs_mild": xs_mild,
        "ys_mild": ys_mild,
    }


@lru_cache(maxsize=1)
def spurious_ood_sim():
    """Pedagogical 2,000-sample simulation of ERM shortcut vs causal invariant classifier."""
    rng = np.random.default_rng(20260601)
    n_train = 2000
    n_test = 1000

    # True label Y in {0 (Camel), 1 (Cow)}
    # Causal shape feature X_c ~ N(1.55 * (2Y-1), 1.25^2) -> ~89% Bayes optimal
    # Spurious background feature X_bg ~ N(3.2 * (2B-1), 0.55^2) where P(B=Y) = 0.96 in-domain
    y_tr = rng.integers(0, 2, size=n_train)
    b_tr = np.where(rng.random(n_train) < 0.96, y_tr, 1 - y_tr)
    xc_tr = rng.normal(loc=1.55 * (2 * y_tr - 1), scale=1.25)
    xbg_tr = rng.normal(loc=3.2 * (2 * b_tr - 1), scale=0.55)

    # Fit simple ridge logistic regression (ERM uses both X_c and X_bg; Causal uses X_c only)
    def fit_logit(X, y, steps=350, lr=0.22, reg=1e-3):
        w = np.zeros(X.shape[1])
        for _ in range(steps):
            p = _sigmoid(X @ w)
            grad = (X.T @ (p - y)) / len(y) + reg * w
            w -= lr * grad
        return w

    X_tr_erm = np.column_stack([np.ones(n_train), xc_tr, xbg_tr])
    X_tr_cau = np.column_stack([np.ones(n_train), xc_tr])
    w_erm = fit_logit(X_tr_erm, y_tr)
    w_cau = fit_logit(X_tr_cau, y_tr)

    # In-domain test (P(B=Y) = 0.96)
    y_id = rng.integers(0, 2, size=n_test)
    b_id = np.where(rng.random(n_test) < 0.96, y_id, 1 - y_id)
    xc_id = rng.normal(loc=1.55 * (2 * y_id - 1), scale=1.25)
    xbg_id = rng.normal(loc=3.2 * (2 * b_id - 1), scale=0.55)
    acc_erm_id = float(np.mean((_sigmoid(np.column_stack([np.ones(n_test), xc_id, xbg_id]) @ w_erm) >= 0.5) == y_id))
    acc_cau_id = float(np.mean((_sigmoid(np.column_stack([np.ones(n_test), xc_id]) @ w_cau) >= 0.5) == y_id))

    # OOD test ("Cow on a Beach": background reversed, P(B=Y) = 0.08)
    y_ood = rng.integers(0, 2, size=n_test)
    b_ood = np.where(rng.random(n_test) < 0.08, y_ood, 1 - y_ood)
    xc_ood = rng.normal(loc=1.55 * (2 * y_ood - 1), scale=1.25)
    xbg_ood = rng.normal(loc=3.2 * (2 * b_ood - 1), scale=0.55)
    acc_erm_ood = float(np.mean((_sigmoid(np.column_stack([np.ones(n_test), xc_ood, xbg_ood]) @ w_erm) >= 0.5) == y_ood))
    acc_cau_ood = float(np.mean((_sigmoid(np.column_stack([np.ones(n_test), xc_ood]) @ w_cau) >= 0.5) == y_ood))

    return {
        "n_train": n_train,
        "n_test": n_test,
        "w_erm": w_erm,
        "w_cau": w_cau,
        "acc_erm_id": acc_erm_id,
        "acc_erm_ood": acc_erm_ood,
        "acc_cau_id": acc_cau_id,
        "acc_cau_ood": acc_cau_ood,
    }


@lru_cache(maxsize=1)
def propensity_score_sim():
    """Pedagogical 2,000-patient RWD simulation demonstrating confounding by indication,
    Propensity Score Matching (PSM), and IPTW recovery of true ATE = -6.0 (risk reduction)."""
    rng = np.random.default_rng(20260602)
    n = 2000
    # 4 baseline clinical covariates Z (severity, age, comorbidity, biomarker)
    Z = rng.normal(0.0, 1.0, size=(n, 4))
    # Doctors strongly prescribe treatment X=1 to sicker patients (positive weights on Z)
    logits = -0.30 + 1.05 * Z[:, 0] + 0.65 * Z[:, 1] + 0.50 * Z[:, 2] + 0.35 * Z[:, 3]
    p_true = _sigmoid(logits)
    X = (rng.random(n) < p_true).astype(int)

    # Outcome Y: Risk score (lower is better). True causal ATE = -6.0 points!
    # Sicker patients (higher Z) have much higher baseline risk score.
    true_ate = -6.0
    eps = rng.normal(0.0, 4.0, size=n)
    y0 = 50.0 + 9.5 * Z[:, 0] + 5.0 * Z[:, 1] + 4.2 * Z[:, 2] + 2.8 * Z[:, 3] + eps
    y1 = y0 + true_ate
    Y = np.where(X == 1, y1, y0)

    # Naive difference (severely confounded -> wrong sign!)
    naive_diff = float(Y[X == 1].mean() - Y[X == 0].mean())

    # Fit propensity score e_hat(Z) via Newton-Raphson logistic regression
    Xd = np.column_stack([np.ones(n), Z])
    beta = np.zeros(Xd.shape[1])
    for _ in range(15):
        p = _sigmoid(Xd @ beta)
        w = np.clip(p * (1.0 - p), 1e-6, None)
        H = Xd.T @ (Xd * w[:, None])
        g = Xd.T @ (p - X)
        beta -= np.linalg.solve(H + 1e-6 * np.eye(Xd.shape[1]), g)
    e_hat = np.clip(_sigmoid(Xd @ beta), 0.02, 0.98)

    # 1:1 nearest-neighbor caliper matching on logit(e_hat) without replacement
    logit_e = np.log(e_hat / (1.0 - e_hat))
    caliper = 0.2 * float(np.std(logit_e))
    idx_t = np.where(X == 1)[0]
    idx_c = np.where(X == 0)[0]
    # Shuffle treated order deterministically
    order = rng.permutation(len(idx_t))
    available = np.ones(len(idx_c), dtype=bool)
    matched_t = []
    matched_c = []
    for k in order:
        ti = idx_t[k]
        dists = np.abs(logit_e[idx_c] - logit_e[ti])
        dists[~available] = np.inf
        best = int(np.argmin(dists))
        if dists[best] <= caliper:
            available[best] = False
            matched_t.append(ti)
            matched_c.append(idx_c[best])
    matched_t = np.asarray(matched_t)
    matched_c = np.asarray(matched_c)

    psm_ate = float(Y[matched_t].mean() - Y[matched_c].mean())

    # IPTW (Hajek stabilized estimator)
    w1 = X / e_hat
    w0 = (1 - X) / (1.0 - e_hat)
    iptw_ate = float((w1 * Y).sum() / w1.sum() - (w0 * Y).sum() / w0.sum())

    # Standardized Mean Differences (SMD) before and after matching
    cov_names = ["病情严重度", "患者年龄", "合并症评分", "关键标志物"]
    smd_before = []
    smd_after = []
    for j in range(4):
        m1, m0 = Z[X == 1, j].mean(), Z[X == 0, j].mean()
        s_pool = math.sqrt(0.5 * (Z[X == 1, j].var(ddof=1) + Z[X == 0, j].var(ddof=1)))
        smd_before.append(abs(float((m1 - m0) / s_pool)))

        m1m, m0m = Z[matched_t, j].mean(), Z[matched_c, j].mean()
        smd_after.append(abs(float((m1m - m0m) / s_pool)))

    # Smooth histogram densities of e_hat for treated vs control
    bins = np.linspace(0.0, 1.0, 26)
    h1, _ = np.histogram(e_hat[X == 1], bins=bins, density=True)
    h0, _ = np.histogram(e_hat[X == 0], bins=bins, density=True)
    centers = 0.5 * (bins[:-1] + bins[1:])

    return {
        "n": n,
        "n_treated": int(X.sum()),
        "n_control": int((1 - X).sum()),
        "n_pairs": len(matched_t),
        "true_ate": true_ate,
        "naive_diff": naive_diff,
        "psm_ate": psm_ate,
        "iptw_ate": iptw_ate,
        "cov_names": cov_names,
        "smd_before": smd_before,
        "smd_after": smd_after,
        "hist_centers": centers,
        "hist_treated": h1,
        "hist_control": h0,
    }


def main():
    ks = kidney_stone_simpson()
    print("=== 1. Charig (1986, BMJ) Kidney Stone Simpson's Paradox ===")
    print(f"Overall: Open {ks['tot_a'][0]}/{ks['tot_a'][1]} ({ks['r_tot_a']*100:.1f}%) vs PCNL {ks['tot_b'][0]}/{ks['tot_b'][1]} ({ks['r_tot_b']*100:.1f}%) | diff={ks['naive_diff']*100:+.1f}pp")
    print(f"Small (<2cm): Open {ks['small_a'][0]}/{ks['small_a'][1]} ({ks['r_small_a']*100:.1f}%) vs PCNL {ks['small_b'][0]}/{ks['small_b'][1]} ({ks['r_small_b']*100:.1f}%)")
    print(f"Large (>=2cm): Open {ks['large_a'][0]}/{ks['large_a'][1]} ({ks['r_large_a']*100:.1f}%) vs PCNL {ks['large_b'][0]}/{ks['large_b'][1]} ({ks['r_large_b']*100:.1f}%)")
    print(f"Selection weights: Open large={ks['w_large_a']*100:.1f}%, PCNL small={ks['w_small_b']*100:.1f}%")
    print(f"Population mix: Small={ks['p_small']*100:.1f}%, Large={ks['p_large']*100:.1f}%")
    print(f"Backdoor do(): Open {ks['do_a']*100:.1f}% vs PCNL {ks['do_b']*100:.1f}% | ATE={ks['do_diff']*100:+.1f}pp")

    cf = cornfield_sensitivity_curve(9.0)
    print("\n=== 2. Cornfield (1959) & E-value ===")
    print(f"RR_obs = {cf['rr_obs']:.1f} -> min(RR_XU, RR_UY) >= {cf['rr_obs']:.1f}, E-value = {cf['e_val']:.2f}")
    print(f"RR_obs = {cf['rr_mild']:.1f} -> E-value = {cf['e_val_mild']:.2f}")

    ood = spurious_ood_sim()
    print("\n=== 3. Spurious Correlation & OOD Collapse Simulation ===")
    print(f"ERM weights (bias, shape, bg): {np.round(ood['w_erm'], 2)}")
    print(f"ERM accuracy: In-domain {ood['acc_erm_id']*100:.1f}% -> OOD {ood['acc_erm_ood']*100:.1f}%")
    print(f"Causal accuracy: In-domain {ood['acc_cau_id']*100:.1f}% -> OOD {ood['acc_cau_ood']*100:.1f}%")

    ps = propensity_score_sim()
    print("\n=== 4. 2,000-Patient RWD Propensity Score Simulation ===")
    print(f"Treated={ps['n_treated']}, Control={ps['n_control']}, Matched pairs={ps['n_pairs']}")
    print(f"True ATE = {ps['true_ate']:+.2f} | Naive = {ps['naive_diff']:+.2f} | PSM = {ps['psm_ate']:+.2f} | IPTW = {ps['iptw_ate']:+.2f}")
    for name, sb, sa in zip(ps["cov_names"], ps["smd_before"], ps["smd_after"]):
        print(f"  {name}: SMD before={sb:.3f} -> after={sa:.3f}")


if __name__ == "__main__":
    main()
