"""Exact numerical simulations & verification for S2E07: Diffusion Models & Score SDE."""

import math
import numpy as np


def beta_t(t, b_min=0.1, b_max=10.0):
    return b_min + t * (b_max - b_min)


def alpha_bar(t, b_min=0.1, b_max=10.0):
    integral = b_min * t + 0.5 * (b_max - b_min) * (t ** 2)
    return np.exp(-integral)


def gmm_1d_pdf(x, t):
    """Exact marginal density p_t(x) of unit-variance 1D bimodal GMM under VP-SDE."""
    ab = float(alpha_bar(t))
    sa = math.sqrt(ab)
    var_noise = 1.0 - ab
    # Mean = 0.4*(-1.15) + 0.6*(0.767) = 0.0; total var = 0.4*(1.15^2+0.28^2)+0.6*(0.767^2+0.30^2) = 0.967 ~ 1.0
    comps = [(0.40, -1.15, 0.28), (0.60, 0.767, 0.30)]
    pdf = np.zeros_like(x, dtype=np.float64)
    for w, mu0, s0 in comps:
        mu_t = sa * mu0
        var_t = ab * (s0 ** 2) + var_noise
        pdf += w * np.exp(-0.5 * ((x - mu_t) ** 2) / var_t) / math.sqrt(2.0 * math.pi * var_t)
    return pdf


def gmm_2d_score(pts, t):
    """Exact analytical score nabla_x log p_t(x) for 2D bimodal GMM under VP-SDE.

    pts: shape (..., 2)
    """
    ab = float(alpha_bar(t))
    sa = math.sqrt(ab)
    var_noise = 1.0 - ab
    comps = [
        (0.45, np.array([-2.0, -0.7]), 0.48),
        (0.55, np.array([2.0, 0.7]), 0.52),
    ]
    pts = np.asarray(pts, dtype=np.float64)
    log_ws = []
    grads = []
    for w, mu0, s0 in comps:
        mu_t = sa * mu0
        var_t = ab * (s0 ** 2) + var_noise
        diff = pts - mu_t
        sq = np.sum(diff ** 2, axis=-1)
        log_p = math.log(w) - math.log(2.0 * math.pi * var_t) - 0.5 * sq / var_t
        log_ws.append(log_p)
        grads.append(-diff / var_t)
    log_ws = np.stack(log_ws, axis=-1)  # (..., 2)
    m = np.max(log_ws, axis=-1, keepdims=True)
    ws = np.exp(log_ws - m)
    ws /= np.sum(ws, axis=-1, keepdims=True)
    grads = np.stack(grads, axis=-2)  # (..., 2, 2)
    return np.sum(ws[..., :, None] * grads, axis=-2)


def run_brownian_msd():
    rng = np.random.default_rng(1905)
    n_particles = 400
    n_steps = 200
    dt = 0.05
    D = 0.5
    sigma = math.sqrt(2.0 * D * dt)
    steps = rng.normal(0.0, sigma, size=(n_particles, n_steps, 2))
    pos = np.concatenate([np.zeros((n_particles, 1, 2)), np.cumsum(steps, axis=1)], axis=1)
    ts = np.arange(n_steps + 1) * dt
    msd_x = np.mean(pos[:, :, 0] ** 2, axis=0)
    theory_x = 2.0 * D * ts
    ss_res = np.sum((msd_x - theory_x) ** 2)
    ss_tot = np.sum((msd_x - np.mean(msd_x)) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    print(f"[1] Brownian MSD (N={n_particles}, D={D}, T={ts[-1]:.1f}):")
    print(f"    Final MSD_x = {msd_x[-1]:.3f} (theory 2DT = {theory_x[-1]:.3f}), R^2 = {r2:.4f}")


def run_forward_entropy():
    xs = np.linspace(-6.0, 6.0, 4000)
    dx = xs[1] - xs[0]
    std_pdf = np.exp(-0.5 * xs ** 2) / math.sqrt(2.0 * math.pi)
    print("[2] Forward VP-SDE marginal collapse, entropy & KL to N(0,1):")
    for t in (0.0, 0.25, 0.60, 1.0):
        pdf = gmm_1d_pdf(xs, t)
        nz = (pdf > 1e-15) & (std_pdf > 1e-15)
        ent = -np.sum(pdf[nz] * np.log(pdf[nz])) * dx
        kl = np.sum(pdf[nz] * np.log(pdf[nz] / std_pdf[nz])) * dx
        print(f"    t={t:4.2f} | alpha_bar={alpha_bar(t):.4f} | H(p_t)={ent:.3f} nats | KL={kl:.4f}")
    h_std = 0.5 * math.log(2.0 * math.pi * math.e)
    print(f"    Standard Gaussian N(0,1) entropy = {h_std:.3f} nats")


def run_reverse_sde_vs_ode():
    rng = np.random.default_rng(2021)
    n = 2000
    x0_noise = rng.normal(0.0, 1.0, size=(n, 2))

    # Reverse SDE (100 Euler-Maruyama steps from t=1 -> 0.002)
    x_sde = x0_noise.copy()
    ts_sde = np.linspace(1.0, 0.002, 101)
    for i in range(len(ts_sde) - 1):
        t_cur, t_nxt = ts_sde[i], ts_sde[i + 1]
        dt = t_nxt - t_cur  # negative
        b = beta_t(t_cur)
        score = gmm_2d_score(x_sde, t_cur)
        drift = -0.5 * b * x_sde - b * score
        noise = rng.normal(0.0, 1.0, size=x_sde.shape) if i < len(ts_sde) - 2 else 0.0
        x_sde = x_sde + drift * dt + math.sqrt(b * abs(dt)) * noise

    # Probability Flow ODE (20 Heun steps from t=1 -> 0.002)
    x_ode = x0_noise.copy()
    ts_ode = np.linspace(1.0, 0.002, 21)
    for i in range(len(ts_ode) - 1):
        t_cur, t_nxt = ts_ode[i], ts_ode[i + 1]
        dt = t_nxt - t_cur
        b1 = beta_t(t_cur)
        f1 = -0.5 * b1 * x_ode - 0.5 * b1 * gmm_2d_score(x_ode, t_cur)
        x_pred = x_ode + f1 * dt
        b2 = beta_t(t_nxt)
        f2 = -0.5 * b2 * x_pred - 0.5 * b2 * gmm_2d_score(x_pred, t_nxt)
        x_ode = x_ode + 0.5 * (f1 + f2) * dt

    sde_right = float(np.mean(x_sde[:, 0] > 0.0)) * 100.0
    ode_right = float(np.mean(x_ode[:, 0] > 0.0)) * 100.0
    print("[3] 2D Reverse SDE (100 steps) vs Probability Flow ODE (20 steps):")
    print(f"    True right-mode mass = 55.0%")
    print(f"    Reverse SDE (100 steps) right-mode = {sde_right:.1f}%, mean_right = {x_sde[x_sde[:,0]>0].mean(axis=0).round(2)}")
    print(f"    Prob Flow ODE (20 steps) right-mode = {ode_right:.1f}%, mean_right = {x_ode[x_ode[:,0]>0].mean(axis=0).round(2)}")


def run_dsm_equivalence():
    """Verify ESM and DSM differ by a constant independent of theta."""
    rng = np.random.default_rng(2011)
    n = 40000
    t = 0.35
    ab = float(alpha_bar(t))
    sa = math.sqrt(ab)
    sn = math.sqrt(1.0 - ab)
    # Sample x0 from unit-variance 1D bimodal GMM
    u = rng.random(n)
    x0 = np.where(u < 0.40, rng.normal(-1.15, 0.28, n), rng.normal(0.767, 0.30, n))
    eps = rng.normal(0.0, 1.0, n)
    xt = sa * x0 + sn * eps
    # Exact marginal score via finite difference on exact log pdf
    h = 1e-5
    true_score = (np.log(gmm_1d_pdf(xt + h, t)) - np.log(gmm_1d_pdf(xt - h, t))) / (2 * h)
    cond_score = -eps / sn
    print("[4] ESM vs DSM constant-gap verification (N=40,000, t=0.35):")
    diffs = []
    for theta in (-0.8, -0.3, 0.2):
        s_theta = theta * xt
        esm = float(np.mean((s_theta - true_score) ** 2))
        dsm = float(np.mean((s_theta - cond_score) ** 2))
        diffs.append(dsm - esm)
        print(f"    theta={theta:+.1f} | ESM={esm:.4f} | DSM={dsm:.4f} | DSM-ESM={dsm-esm:.4f}")
    print(f"    Max gap drift across theta = {max(diffs) - min(diffs):.4f} (theoretically 0)")


def run_cfg_demo():
    """Verify Classifier-Free Guidance sharpening for w=0, 1.0, 3.5."""
    rng = np.random.default_rng(2022)
    n = 1500
    x_init = rng.normal(0.0, 1.0, size=(n, 2))
    mu_a = np.array([-1.8, 1.0])
    mu_b = np.array([1.8, -0.8])
    s0 = 0.55

    def score_cond(pts, t, mu):
        ab = float(alpha_bar(t))
        var_t = ab * (s0 ** 2) + (1.0 - ab)
        return -(pts - math.sqrt(ab) * mu) / var_t

    def score_uncond(pts, t):
        ab = float(alpha_bar(t))
        sa = math.sqrt(ab)
        var_t = ab * (s0 ** 2) + (1.0 - ab)
        d_a = pts - sa * mu_a
        d_b = pts - sa * mu_b
        la = -0.5 * np.sum(d_a ** 2, axis=-1) / var_t
        lb = -0.5 * np.sum(d_b ** 2, axis=-1) / var_t
        m = np.maximum(la, lb)
        wa = np.exp(la - m)
        wb = np.exp(lb - m)
        z = wa + wb
        return (wa[:, None] * (-d_a / var_t) + wb[:, None] * (-d_b / var_t)) / z[:, None]

    print("[5] Classifier-Free Guidance (target class B = (1.8, -0.8)):")
    ts = np.linspace(1.0, 0.005, 41)
    for w in (0.0, 1.0, 3.5):
        x = x_init.copy()
        for i in range(len(ts) - 1):
            tc, tn = ts[i], ts[i + 1]
            dt = tn - tc
            b = beta_t(tc)
            su = score_uncond(x, tc)
            sc = score_cond(x, tc, mu_b)
            s_cfg = su + w * (sc - su)
            x = x + (-0.5 * b * x - 0.5 * b * s_cfg) * dt
        hit_b = float(np.mean(x[:, 0] > 0.0)) * 100.0
        std_b = float(np.std(x[x[:, 0] > 0.0], axis=0).mean())
        mean_b = x[x[:, 0] > 0.0].mean(axis=0).round(2)
        print(f"    w={w:3.1f} | Target-B hit={hit_b:5.1f}% | cluster mean={mean_b} | spread std={std_b:.2f}")


if __name__ == "__main__":
    run_brownian_msd()
    run_forward_entropy()
    run_reverse_sde_vs_ode()
    run_dsm_equivalence()
    run_cfg_demo()
