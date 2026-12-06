"""Numerical verification and cached simulation data for S3E03.

Verifies every exact formula and simulation in S3E03:
  1. Galton (1886) height regression-toward-mediocrity reproduction (205 mid-parents, 928 children)
  2. OLS orthogonal projection in R^n: X^T (y - y_hat) = 0 and Pythagorean decomposition
  3. Binary outcome failure of OLS vs Logistic Regression (logit, sigmoid, Odds Ratio e^beta)
  4. Hand-written IRLS (Newton-Raphson) MLE solver with quadratic convergence & concave log-likelihood
  5. Softmax K-class logistic regression + real 4-layer MLP Linear Probe (Alain & Bengio 2016)
  6. Case-control study OR invariance (Cornfield 1951; Prentice & Pyke 1979) on 100,000 population
  7. Framingham-inspired cardiovascular 10-year risk multivariate logistic regression + Forest Plot + AUC
"""

from functools import lru_cache
import math

import numpy as np


def sigmoid(z):
    z_arr = np.asarray(z, dtype=np.float64)
    return np.where(
        z_arr >= 0,
        1.0 / (1.0 + np.exp(-np.clip(z_arr, -500.0, 500.0))),
        np.exp(np.clip(z_arr, -500.0, 500.0)) / (1.0 + np.exp(np.clip(z_arr, -500.0, 500.0))),
    )


def softmax(logits, axis=-1):
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=axis, keepdims=True)
    ez = np.exp(z_shift)
    return ez / np.sum(ez, axis=axis, keepdims=True)


def fit_logistic_irls(X, y, max_iter=25, tol=1e-11, ridge=0.0):
    """Fit binary logistic regression via exact Newton-Raphson / IRLS with full iteration trace."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape
    beta = np.zeros(p, dtype=np.float64)
    history = []

    for it in range(max_iter):
        eta = X @ beta
        prob = sigmoid(eta)
        ll = float(np.sum(y * np.log(np.clip(prob, 1e-15, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - prob, 1e-15, 1.0))))
        grad = X.T @ (y - prob) - ridge * beta
        w = np.clip(prob * (1.0 - prob), 1e-12, 0.25)
        H_info = (X.T * w) @ X + ridge * np.eye(p)
        grad_norm = float(np.linalg.norm(grad))
        history.append(
            {
                "iter": it,
                "beta": beta.copy(),
                "loglik": ll,
                "grad_norm": grad_norm,
            }
        )
        step = np.linalg.solve(H_info, grad)
        beta_next = beta + step
        if float(np.linalg.norm(step)) < tol:
            beta = beta_next
            eta = X @ beta
            prob = sigmoid(eta)
            ll = float(np.sum(y * np.log(np.clip(prob, 1e-15, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - prob, 1e-15, 1.0))))
            grad = X.T @ (y - prob) - ridge * beta
            history.append(
                {
                    "iter": it + 1,
                    "beta": beta.copy(),
                    "loglik": ll,
                    "grad_norm": float(np.linalg.norm(grad)),
                }
            )
            break
        beta = beta_next

    eta = X @ beta
    prob = sigmoid(eta)
    w = np.clip(prob * (1.0 - prob), 1e-12, 0.25)
    H_info = (X.T * w) @ X + ridge * np.eye(p)
    cov = np.linalg.inv(H_info)
    se = np.sqrt(np.diag(cov))
    eigvals = np.linalg.eigvalsh(-H_info)  # eigenvalues of Hessian H = -X^T W X

    # Record parameter distance to optimum at each step
    for h in history:
        h["param_err"] = float(np.linalg.norm(h["beta"] - beta))

    return {
        "beta": beta,
        "se": se,
        "cov": cov,
        "prob": prob,
        "loglik": history[-1]["loglik"],
        "hessian_eigvals": eigvals,
        "history": history,
    }


def compute_roc_auc(y_true, y_score):
    """Exact ROC curve & AUC (C-statistic) via rank ordering."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    n_pos = int(y_sorted.sum())
    n_neg = len(y_sorted) - n_pos
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    tpr = np.concatenate([[0.0], tps / max(n_pos, 1)])
    fpr = np.concatenate([[0.0], fps / max(n_neg, 1)])
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


@lru_cache(maxsize=1)
def galton_height_sim(n_children=928, seed=18860303):
    """Pedagogical reproduction matching Galton (1886) summary parameters (205 mid-parents, 928 children)."""
    rng = np.random.default_rng(seed)
    mu_x, sd_x = 68.30, 1.79
    mu_y, sd_y = 68.10, 2.52
    rho_target = 0.459  # yields slope r * (sd_y / sd_x) ≈ 0.646 ≈ 2/3

    z1 = rng.standard_normal(n_children)
    z2 = rng.standard_normal(n_children)
    x = mu_x + sd_x * z1
    y = mu_y + sd_y * (rho_target * z1 + math.sqrt(1.0 - rho_target ** 2) * z2)

    # Exact OLS fit
    x_bar = float(np.mean(x))
    y_bar = float(np.mean(y))
    sx = float(np.std(x, ddof=1))
    sy = float(np.std(y, ddof=1))
    r = float(np.corrcoef(x, y)[0, 1])
    slope = r * (sy / sx)
    intercept = y_bar - slope * x_bar

    # Tall parents (+4 in above mean) vs Short parents (-4 in below mean)
    tall_pred_dev = slope * 4.0
    short_pred_dev = slope * (-4.0)

    return {
        "n_parents_reported": 205,
        "n_children": n_children,
        "x": x,
        "y": y,
        "x_bar": x_bar,
        "y_bar": y_bar,
        "sx": sx,
        "sy": sy,
        "r": r,
        "slope": slope,
        "intercept": intercept,
        "tall_pred_dev": tall_pred_dev,
        "short_pred_dev": short_pred_dev,
        "var_explained_frac": r ** 2,
        "var_residual_frac": 1.0 - r ** 2,
    }


@lru_cache(maxsize=1)
def ols_projection_demo():
    """Exact 3D orthogonal projection verification for OLS normal equations."""
    X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    y = np.array([1.2, 2.5, 2.9], dtype=np.float64)
    xtx = X.T @ X
    xty = X.T @ y
    beta_hat = np.linalg.solve(xtx, xty)
    y_hat = X @ beta_hat
    resid = y - y_hat
    ortho_check = X.T @ resid
    return {
        "X": X,
        "y": y,
        "beta_hat": beta_hat,
        "y_hat": y_hat,
        "resid": resid,
        "ortho_max_abs": float(np.max(np.abs(ortho_check))),
        "norm_y2": float(np.dot(y, y)),
        "norm_yhat2": float(np.dot(y_hat, y_hat)),
        "norm_e2": float(np.dot(resid, resid)),
        "pythag_err": abs(float(np.dot(y, y)) - (float(np.dot(y_hat, y_hat)) + float(np.dot(resid, resid)))),
    }


@lru_cache(maxsize=1)
def logistic_1d_demo(n=140, seed=20260303):
    """1D binary classification contrasting linear OLS overflow vs Logistic Regression + IRLS."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3.0, 3.0, size=n)
    x = np.sort(x)
    b0_true, b1_true = -0.35, 1.60
    p_true = sigmoid(b0_true + b1_true * x)
    y = rng.binomial(1, p_true).astype(np.float64)

    X = np.column_stack([np.ones(n), x])
    # OLS linear probability model
    beta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    y_ols_min = float(beta_ols[0] + beta_ols[1] * (-3.0))
    y_ols_max = float(beta_ols[0] + beta_ols[1] * (3.0))

    # Logistic regression via IRLS
    fit = fit_logistic_irls(X, y)
    b0_hat, b1_hat = float(fit["beta"][0]), float(fit["beta"][1])
    or_hat = math.exp(b1_hat)

    # Concave log-likelihood surface over (b0, b1) grid for contour plot
    b0_grid = np.linspace(b0_hat - 2.4, b0_hat + 2.4, 72)
    b1_grid = np.linspace(max(-0.5, b1_hat - 2.4), b1_hat + 2.4, 72)
    B0, B1 = np.meshgrid(b0_grid, b1_grid)
    LL = np.empty_like(B0)
    for i in range(B0.shape[0]):
        eta = B0[i, :, None] + B1[i, :, None] * x[None, :]
        pr = sigmoid(eta)
        LL[i] = np.sum(y[None, :] * np.log(np.clip(pr, 1e-12, 1.0)) + (1.0 - y[None, :]) * np.log(np.clip(1.0 - pr, 1e-12, 1.0)), axis=1)

    return {
        "n": n,
        "x": x,
        "y": y,
        "b0_true": b0_true,
        "b1_true": b1_true,
        "beta_ols": beta_ols,
        "y_ols_min": y_ols_min,
        "y_ols_max": y_ols_max,
        "fit": fit,
        "b0_hat": b0_hat,
        "b1_hat": b1_hat,
        "or_hat": or_hat,
        "b0_grid": b0_grid,
        "b1_grid": b1_grid,
        "LL": LL,
    }


@lru_cache(maxsize=1)
def ai_softmax_probe_sim(seed=20260304):
    """Real LLM softmax output example + trained 4-layer MLP with frozen Linear Probes (Alain & Bengio 2016)."""
    # 1. Softmax next-token probability example (K=5 top candidates from vocab)
    tokens = ["概率", "模型", "分布", "矩阵", "随机"]
    logits = np.array([3.4, 2.2, 1.5, 0.4, -0.3], dtype=np.float64)
    probs_t1 = softmax(logits)
    probs_t06 = softmax(logits / 0.6)
    probs_t18 = softmax(logits / 1.8)

    # 2. Real nonlinear two-spirals dataset + 4-layer MLP trained in NumPy
    # Shows smooth, monotonic rise in frozen Linear Probe accuracy across depth (Alain & Bengio 2016)
    rng = np.random.default_rng(seed)
    n_per = 220
    t_sp = np.linspace(0.25, 2.35 * math.pi, n_per)
    r_sp = 0.22 + 0.24 * t_sp
    x0 = np.column_stack([r_sp * np.cos(t_sp), r_sp * np.sin(t_sp)]) + rng.normal(0.0, 0.11, size=(n_per, 2))
    x1 = np.column_stack([-r_sp * np.cos(t_sp), -r_sp * np.sin(t_sp)]) + rng.normal(0.0, 0.11, size=(n_per, 2))

    X_raw = np.vstack([x0, x1])
    y_raw = np.concatenate([np.zeros(n_per), np.ones(n_per)])

    # Train/test split (70/30)
    perm = rng.permutation(len(y_raw))
    X_raw, y_raw = X_raw[perm], y_raw[perm]
    split = int(len(y_raw) * 0.70)
    X_tr, y_tr = X_raw[:split], y_raw[:split]
    X_te, y_te = X_raw[split:], y_raw[split:]

    # Train a clean 4-layer tanh MLP (2 -> 10 -> 12 -> 10 -> 2 -> 1)
    # Using final 2D hidden layer so we can literally plot its 2D linearly separable geometry!
    dims = [2, 10, 12, 10, 2]
    W = []
    b = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        W.append(rng.normal(0.0, math.sqrt(2.0 / (d_in + d_out)), size=(d_in, d_out)))
        b.append(np.zeros(d_out))
    w_out = rng.normal(0.0, 0.5, size=(dims[-1],))
    b_out = 0.0

    lr = 0.16
    for _ in range(1800):
        acts = [X_tr]
        h = X_tr
        for wl, bl in zip(W, b):
            h = np.tanh(h @ wl + bl)
            acts.append(h)
        logits_tr = h @ w_out + b_out
        p_tr = sigmoid(logits_tr)
        dlogits = (p_tr - y_tr) / len(y_tr)

        dw_out = acts[-1].T @ dlogits
        db_out = float(np.sum(dlogits))
        dh = np.outer(dlogits, w_out)
        dW = [None] * len(W)
        db = [None] * len(b)
        for l in range(len(W) - 1, -1, -1):
            dz = dh * (1.0 - acts[l + 1] ** 2)
            dW[l] = acts[l].T @ dz
            db[l] = np.sum(dz, axis=0)
            dh = dz @ W[l].T

        w_out -= lr * dw_out
        b_out -= lr * db_out
        for l in range(len(W)):
            W[l] -= lr * dW[l]
            b[l] -= lr * db[l]

    def _forward_all(Xin):
        hs = [Xin]
        h = Xin
        for wl, bl in zip(W, b):
            h = np.tanh(h @ wl + bl)
            hs.append(h)
        return hs

    hs_tr = _forward_all(X_tr)
    hs_te = _forward_all(X_te)

    # Fit independent frozen Linear Probes (logistic regression) at every layer 0..4
    layer_names = ["输入层", "第1层", "第2层", "第3层", "第4层"]
    probe_accs = []
    probe_betas = []
    for htr, hte in zip(hs_tr, hs_te):
        Xtr_aug = np.column_stack([np.ones(len(htr)), htr])
        Xte_aug = np.column_stack([np.ones(len(hte)), hte])
        fit_p = fit_logistic_irls(Xtr_aug, y_tr, ridge=1e-2)
        pred_te = (sigmoid(Xte_aug @ fit_p["beta"]) >= 0.5).astype(np.float64)
        probe_accs.append(float(np.mean(pred_te == y_te)))
        probe_betas.append(fit_p["beta"])

    return {
        "tokens": tokens,
        "logits": logits,
        "probs_t1": probs_t1,
        "probs_t06": probs_t06,
        "probs_t18": probs_t18,
        "layer_names": layer_names,
        "probe_accs": probe_accs,
        "X_raw": X_raw,
        "y_raw": y_raw,
        "H_last": _forward_all(X_raw)[-1],
        "beta_raw": probe_betas[0],
        "beta_last": probe_betas[-1],
    }


@lru_cache(maxsize=1)
def case_control_or_sim(n_pop=100000, n_cases_sample=500, n_ctrls_sample=500, seed=20260305):
    """Verify Cornfield (1951) & Prentice-Pyke (1979): case-control shifts intercept but preserves slope/OR."""
    rng = np.random.default_rng(seed)
    x_pop = rng.binomial(1, 0.30, size=n_pop).astype(np.float64)
    b0_true = -4.35
    b1_true = math.log(3.0)  # exact OR = 3.00
    p_pop = sigmoid(b0_true + b1_true * x_pop)
    y_pop = rng.binomial(1, p_pop).astype(np.float64)

    prevalence = float(np.mean(y_pop))
    case_idx = np.where(y_pop == 1.0)[0]
    ctrl_idx = np.where(y_pop == 0.0)[0]

    # Exact population logistic fit
    fit_pop = fit_logistic_irls(np.column_stack([np.ones(n_pop), x_pop]), y_pop)

    # 1:1 retrospective case-control sampling (500 cases + 500 controls)
    sel_cases = rng.choice(case_idx, size=n_cases_sample, replace=False)
    sel_ctrls = rng.choice(ctrl_idx, size=n_ctrls_sample, replace=False)
    sel = np.concatenate([sel_cases, sel_ctrls])
    x_cc = x_pop[sel]
    y_cc = y_pop[sel]
    fit_cc = fit_logistic_irls(np.column_stack([np.ones(len(sel)), x_cc]), y_cc)

    pi1 = n_cases_sample / len(case_idx)
    pi0 = n_ctrls_sample / len(ctrl_idx)
    theo_shift = math.log(pi1 / pi0)

    return {
        "n_pop": n_pop,
        "prevalence": prevalence,
        "b0_true": b0_true,
        "b1_true": b1_true,
        "or_true": math.exp(b1_true),
        "b0_pop": float(fit_pop["beta"][0]),
        "b1_pop": float(fit_pop["beta"][1]),
        "or_pop": math.exp(float(fit_pop["beta"][1])),
        "b0_cc": float(fit_cc["beta"][0]),
        "b1_cc": float(fit_cc["beta"][1]),
        "or_cc": math.exp(float(fit_cc["beta"][1])),
        "or_cc_ci": (
            math.exp(float(fit_cc["beta"][1] - 1.96 * fit_cc["se"][1])),
            math.exp(float(fit_cc["beta"][1] + 1.96 * fit_cc["se"][1])),
        ),
        "pi1": pi1,
        "pi0": pi0,
        "theo_shift": theo_shift,
        "emp_shift": float(fit_cc["beta"][0] - fit_pop["beta"][0]),
    }


@lru_cache(maxsize=1)
def framingham_risk_sim(n=4000, seed=20260306):
    """Framingham-inspired 10-year CHD multivariate logistic cohort simulation + Forest Plot + ROC."""
    rng = np.random.default_rng(seed)
    # Standardized / clinically interpretable risk units:
    # 1. Age (per +10 years centered at 50)
    age_10 = rng.normal(0.0, 0.95, size=n)
    # 2. Systolic BP (per +20 mmHg centered at 125)
    sbp_20 = 0.25 * age_10 + rng.normal(0.0, 0.90, size=n)
    # 3. Total Cholesterol (per +40 mg/dL centered at 200)
    chol_40 = 0.15 * age_10 + rng.normal(0.0, 0.95, size=n)
    # 4. Current smoker (0/1, ~30%)
    smoke = rng.binomial(1, 0.30, size=n).astype(np.float64)
    # 5. Diabetes (0/1, ~12%)
    diab = rng.binomial(1, 0.12, size=n).astype(np.float64)

    # Clinically realistic true log-odds effects inspired by Framingham Heart Study literature
    # Exact column order: [intercept, diab, smoke, age_10, sbp_20, chol_40]
    beta_true = np.array([-2.65, 0.81, 0.67, 0.62, 0.41, 0.28], dtype=np.float64)
    X = np.column_stack([np.ones(n), diab, smoke, age_10, sbp_20, chol_40])
    p_true = sigmoid(X @ beta_true)
    y = rng.binomial(1, p_true).astype(np.float64)

    fit = fit_logistic_irls(X, y)
    names = ["糖尿病 (是/否)", "当前吸烟 (是/否)", "年龄 (每+10岁)", "收缩压 (每+20)", "胆固醇 (每+40)"]
    rows = []
    for idx, name in enumerate(names, start=1):
        bj = float(fit["beta"][idx])
        sej = float(fit["se"][idx])
        rows.append(
            {
                "name": name,
                "beta": bj,
                "se": sej,
                "or": math.exp(bj),
                "ci_lo": math.exp(bj - 1.96 * sej),
                "ci_hi": math.exp(bj + 1.96 * sej),
            }
        )

    fpr, tpr, auc = compute_roc_auc(y, fit["prob"])

    # Two concrete patient profiles in exact column order [1, diab, smoke, age_10, sbp_20, chol_40]:
    # Patient A (Low Risk): non-diabetic (0), non-smoker (0), age 45 (-0.5), SBP 115 (-0.5), Chol 180 (-0.5)
    x_low = np.array([1.0, 0.0, 0.0, -0.5, -0.5, -0.5])
    # Patient B (High Risk): diabetic (1), smoker (1), age 65 (+1.5), SBP 155 (+1.5), Chol 240 (+1.0)
    x_high = np.array([1.0, 1.0, 1.0, 1.5, 1.5, 1.0])
    eta_low = float(x_low @ fit["beta"])
    eta_high = float(x_high @ fit["beta"])
    p_low = float(sigmoid(eta_low))
    p_high = float(sigmoid(eta_high))

    return {
        "n": n,
        "n_events": int(y.sum()),
        "event_rate": float(np.mean(y)),
        "fit": fit,
        "rows": rows,
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc,
        "eta_low": eta_low,
        "p_low": p_low,
        "eta_high": eta_high,
        "p_high": p_high,
    }


def main():
    g = galton_height_sim()
    print("=== 1. Galton (1886) Height Regression Reproduction ===")
    print(f"  n={g['n_children']} | r={g['r']:.3f} | slope={g['slope']:.3f} (~2/3=0.667)")
    print(f"  Parents +4 in -> Child pred +{g['tall_pred_dev']:.2f} in | Var split: r^2={g['var_explained_frac']*100:.1f}% + (1-r^2)={g['var_residual_frac']*100:.1f}%")

    ols = ols_projection_demo()
    print("\n=== 2. OLS Orthogonal Projection ===")
    print(f"  beta_hat={ols['beta_hat']} | max|X^T e|={ols['ortho_max_abs']:.2e} | Pythag err={ols['pythag_err']:.2e}")

    lg = logistic_1d_demo()
    print("\n=== 3. 1D OLS Failure vs Logistic Regression + IRLS ===")
    print(f"  OLS range on [-3, 3]: [{lg['y_ols_min']:.2f}, {lg['y_ols_max']:.2f}] (invalid probability!)")
    print(f"  Logistic MLE: b0={lg['b0_hat']:.3f}, b1={lg['b1_hat']:.3f}, OR=e^b1={lg['or_hat']:.2f}")
    print(f"  Hessian eigenvalues (strictly negative -> globally concave): {lg['fit']['hessian_eigvals']}")
    for h in lg["fit"]["history"]:
        print(f"    iter {h['iter']}: loglik={h['loglik']:.6f} | ||grad||={h['grad_norm']:.2e} | ||beta-beta*||={h['param_err']:.2e}")

    ai = ai_softmax_probe_sim()
    print("\n=== 4. AI Softmax & 4-Layer MLP Linear Probe ===")
    for tok, z, p in zip(ai["tokens"], ai["logits"], ai["probs_t1"]):
        print(f"  token={tok} | logit={z:+.1f} | softmax={p*100:5.1f}%")
    print("  Layer-wise Linear Probe Test Accuracy:")
    for name, acc in zip(ai["layer_names"], ai["probe_accs"]):
        print(f"    {name}: {acc*100:5.1f}%")

    cc = case_control_or_sim()
    print("\n=== 5. Case-Control Study OR Invariance (N=100,000, 1:1 500+500) ===")
    print(f"  True OR={cc['or_true']:.2f} | Prevalence={cc['prevalence']*100:.2f}%")
    print(f"  Full cohort:  b0={cc['b0_pop']:.3f}, b1={cc['b1_pop']:.3f}, OR={cc['or_pop']:.2f}")
    print(f"  Case-control: b0={cc['b0_cc']:.3f}, b1={cc['b1_cc']:.3f}, OR={cc['or_cc']:.2f} (95% CI {cc['or_cc_ci'][0]:.2f}-{cc['or_cc_ci'][1]:.2f})")
    print(f"  Intercept shift: theoretical={cc['theo_shift']:+.3f} vs empirical={cc['emp_shift']:+.3f}")

    fr = framingham_risk_sim()
    print("\n=== 6. Framingham-Inspired Multivariate Logistic Cohort (N=4,000) ===")
    print(f"  Events: {fr['n_events']}/{fr['n']} ({fr['event_rate']*100:.1f}%) | C-statistic (AUC)={fr['auc']:.3f}")
    for r in fr["rows"]:
        print(f"  {r['name']:16s} | beta={r['beta']:+.3f} | OR={r['or']:.2f} (95% CI {r['ci_lo']:.2f}-{r['ci_hi']:.2f})")
    print(f"  Patient Low-Risk:  eta={fr['eta_low']:+.2f} -> 10y CHD risk = {fr['p_low']*100:.1f}%")
    print(f"  Patient High-Risk: eta={fr['eta_high']:+.2f} -> 10y CHD risk = {fr['p_high']*100:.1f}%")


if __name__ == "__main__":
    main()
