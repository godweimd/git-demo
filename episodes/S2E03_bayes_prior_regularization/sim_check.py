"""Reproducible numerical verification for S2E03: Bayes' Theorem, Priors & Regularization.

Run from repository root:
    python -m episodes.S2E03_bayes_prior_regularization.sim_check
"""

import math
import numpy as np


def check_laplace_sunrise():
    days = 1_826_213
    prob = (days + 1) / (days + 2)
    odds_num = days + 1
    print(f"[Laplace Sunrise] n={days:,} => P = {days+1:,}/{days+2:,} = {prob:.10f} (odds {odds_num:,}:1)")

    # Small-sample coin flip: 3 heads in 3 flips
    k, n = 3, 3
    mle = k / n
    post_mean = (k + 1) / (n + 2)
    print(f"[Coin n=3, k=3] MLE = {mle:.2f}, Uniform Beta(1,1) posterior mean = {post_mean:.2f}")


def check_ridge_vs_lasso():
    """Real sparse linear regression (p=20, 3 true signals, n=25) comparing OLS, Ridge, Lasso."""
    rng = np.random.default_rng(20260303)
    n, p = 25, 20
    X = rng.normal(0.0, 1.0, size=(n, p))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    w_true = np.zeros(p)
    w_true[0], w_true[1], w_true[2] = 2.4, -1.8, 1.5
    sigma = 1.0
    y = X @ w_true + rng.normal(0.0, sigma, size=n)
    y = y - y.mean()

    # OLS
    w_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    # Ridge: min ||y - Xw||^2 + lam ||w||_2^2
    lam_l2 = 4.0
    w_ridge = np.linalg.solve(X.T @ X + lam_l2 * np.eye(p), X.T @ y)

    # Lasso via coordinate descent: min 0.5 ||y - Xw||^2 + alpha ||w||_1 (equiv lam_l1 = 2*alpha)
    alpha = 7.5
    w_lasso = np.zeros(p)
    col_norm2 = np.sum(X * X, axis=0)
    r = y.copy()
    for _ in range(400):
        for j in range(p):
            r += X[:, j] * w_lasso[j]
            rho = float(X[:, j] @ r)
            if rho > alpha:
                w_lasso[j] = (rho - alpha) / col_norm2[j]
            elif rho < -alpha:
                w_lasso[j] = (rho + alpha) / col_norm2[j]
            else:
                w_lasso[j] = 0.0
            r -= X[:, j] * w_lasso[j]

    nz_ols = int(np.sum(np.abs(w_ols) > 1e-6))
    nz_ridge = int(np.sum(np.abs(w_ridge) > 1e-6))
    nz_lasso = int(np.sum(np.abs(w_lasso) > 1e-6))
    noise_zero_lasso = int(np.sum(np.abs(w_lasso[3:]) <= 1e-6))
    err_ols = float(np.linalg.norm(w_ols - w_true))
    err_ridge = float(np.linalg.norm(w_ridge - w_true))
    err_lasso = float(np.linalg.norm(w_lasso - w_true))

    print(
        f"[Sparse Regression p={p}, 3 true + 17 noise, n={n}]\n"
        f"  OLS  : nonzero={nz_ols:2d}/20, ||w-w*||_2={err_ols:.3f}, true3={np.round(w_ols[:3], 2)}\n"
        f"  Ridge: nonzero={nz_ridge:2d}/20, ||w-w*||_2={err_ridge:.3f}, true3={np.round(w_ridge[:3], 2)}\n"
        f"  Lasso: nonzero={nz_lasso:2d}/20 (noise zeros={noise_zero_lasso}/17), "
        f"||w-w*||_2={err_lasso:.3f}, true3={np.round(w_lasso[:3], 2)}"
    )


def check_bayesian_regression_uncertainty():
    """1D Bayesian linear regression with RBF features showing epistemic uncertainty in gap & OOD."""
    rng = np.random.default_rng(1763)
    x_left = np.linspace(-2.4, -0.85, 8)
    x_right = np.linspace(0.85, 2.4, 8)
    x_train = np.concatenate([x_left, x_right])
    f_true = lambda x: np.sin(1.4 * x) + 0.25 * x
    sigma_y = 0.14
    y_train = f_true(x_train) + rng.normal(0.0, sigma_y, size=len(x_train))

    centers = np.linspace(-3.2, 3.2, 18)
    ell = 0.55

    def phi(x):
        x = np.atleast_1d(x)[:, None]
        return np.exp(-0.5 * ((x - centers[None, :]) / ell) ** 2)

    Phi = phi(x_train)
    tau2 = 1.0
    S_inv = np.eye(len(centers)) / tau2 + (Phi.T @ Phi) / (sigma_y**2)
    S_post = np.linalg.inv(S_inv)
    m_post = S_post @ (Phi.T @ y_train) / (sigma_y**2)

    x_grid = np.array([-2.0, 0.0, 3.0])
    Phi_g = phi(x_grid)
    var_epistemic = np.sum((Phi_g @ S_post) * Phi_g, axis=1)
    std_pred = np.sqrt(var_epistemic + sigma_y**2)
    print(
        f"[Bayesian RBF Uncertainty] pred std at in-dist(x=-2.0)={std_pred[0]:.3f}, "
        f"gap(x=0.0)={std_pred[1]:.3f}, OOD(x=3.0)={std_pred[2]:.3f}"
    )


def check_icl_bayesian_update():
    """Implicit Bayesian posterior over 4 latent concepts as in-context examples arrive."""
    # Likelihood of observing an example consistent with concept c (with small noise eps)
    # 4 candidate tasks: T0 (target), T1 (partially overlapping), T2, T3
    like_per_step = np.array([
        [0.85, 0.45, 0.15, 0.15],
        [0.85, 0.40, 0.15, 0.15],
        [0.85, 0.20, 0.15, 0.15],
        [0.85, 0.15, 0.15, 0.15],
        [0.85, 0.15, 0.15, 0.15],
    ])
    p = np.array([0.25, 0.25, 0.25, 0.25])
    print("[ICL Bayesian Concept Posterior]")
    print(f"  k=0: {np.round(p, 3)}")
    for k, lk in enumerate(like_per_step, start=1):
        p = p * lk
        p /= p.sum()
        print(f"  k={k}: {np.round(p, 3)}")


def check_cancer_screening():
    """Exact Bayes calculation for low-prevalence early cancer screening + sequential confirmation."""
    prev = 0.001  # 0.1% prevalence (10 in 10,000)
    sens = 0.99   # 99% sensitivity P(+ | D)
    spec = 0.99   # 99% specificity P(- | ~D), FP rate = 1%
    fpr = 1.0 - spec

    n_pop = 10_000
    n_sick = n_pop * prev
    n_healthy = n_pop * (1.0 - prev)
    tp = n_sick * sens
    fp = n_healthy * fpr
    ppv1 = tp / (tp + fp)

    # Sequential confirmation with a conditionally independent second test (same 99%/99%)
    ppv2 = (ppv1 * sens) / (ppv1 * sens + (1.0 - ppv1) * fpr)

    # Also check classic 1% prevalence (mammography-like)
    prev_1pct = 0.01
    ppv_1pct = (prev_1pct * sens) / (prev_1pct * sens + (1.0 - prev_1pct) * fpr)

    print(
        f"[Cancer Screening: prev={prev*100:.1f}%, sens={sens*100:.0f}%, spec={spec*100:.0f}%]\n"
        f"  Out of {n_pop:,}: sick={n_sick:.0f}, healthy={n_healthy:.0f}\n"
        f"  TP={tp:.2f}, FP={fp:.2f}, Total+={tp+fp:.2f} => PPV1 = {ppv1*100:.2f}%\n"
        f"  After independent 2nd positive test => PPV2 = {ppv2*100:.2f}%\n"
        f"  (If prev=1.0% with 99%/99% => PPV = {ppv_1pct*100:.2f}%)"
    )


if __name__ == "__main__":
    check_laplace_sunrise()
    check_ridge_vs_lasso()
    check_bayesian_regression_uncertainty()
    check_icl_bayesian_update()
    check_cancer_screening()
