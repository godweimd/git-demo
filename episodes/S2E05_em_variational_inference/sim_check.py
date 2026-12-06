"""Independent numerical verification for S2E05: EM Algorithm & Variational Inference.

Run from repository root:
    python -m episodes.S2E05_em_variational_inference.sim_check
"""

import math
import numpy as np


def norm_pdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))


def gmm_log_likelihood(x, pi_b, mu_a, mu_b, sd_a, sd_b):
    p = (1.0 - pi_b) * norm_pdf(x, mu_a, sd_a) + pi_b * norm_pdf(x, mu_b, sd_b)
    return float(np.sum(np.log(p + 1e-300)))


def gmm_em_trace(x, init_params, n_iters=10):
    """Run exact 1D 2-component Gaussian Mixture EM and return full trace."""
    pi_b, mu_a, mu_b, sd_a, sd_b = init_params
    history = []
    for it in range(n_iters + 1):
        pa = (1.0 - pi_b) * norm_pdf(x, mu_a, sd_a)
        pb = pi_b * norm_pdf(x, mu_b, sd_b)
        tot = pa + pb + 1e-300
        gamma = pb / tot  # responsibility of cluster B
        ll = float(np.sum(np.log(tot)))
        history.append(
            {
                "iter": it,
                "pi_b": float(pi_b),
                "mu_a": float(mu_a),
                "mu_b": float(mu_b),
                "sd_a": float(sd_a),
                "sd_b": float(sd_b),
                "ll": ll,
                "gamma": gamma.copy(),
            }
        )
        if it == n_iters:
            break
        # M-step
        w_b = float(np.sum(gamma))
        w_a = float(np.sum(1.0 - gamma))
        pi_b = w_b / len(x)
        mu_a = float(np.sum((1.0 - gamma) * x) / w_a)
        mu_b = float(np.sum(gamma * x) / w_b)
        sd_a = math.sqrt(float(np.sum((1.0 - gamma) * (x - mu_a) ** 2) / w_a))
        sd_b = math.sqrt(float(np.sum(gamma * (x - mu_b) ** 2) / w_b))
    return history


def main():
    print("=== 1. Jensen's Inequality concrete numeric check ===")
    u1, u2 = 0.6, 3.4
    w1, w2 = 0.4, 0.6
    eu = w1 * u1 + w2 * u2
    ln_eu = math.log(eu)
    e_lnu = w1 * math.log(u1) + w2 * math.log(u2)
    print(f"u1={u1}, u2={u2}, weights=({w1}, {w2})")
    print(f"E[U] = {eu:.4f}")
    print(f"ln(E[U]) = {ln_eu:.4f}")
    print(f"E[ln U]  = {e_lnu:.4f}")
    print(f"Jensen gap = {ln_eu - e_lnu:.4f} > 0")

    print("\n=== 2. Exact ELBO + KL = log p(x) decomposition (discrete 2-state latent) ===")
    # Single observation x with joint p(x, z=0) = 0.12, p(x, z=1) = 0.28 -> p(x) = 0.40
    joint = np.array([0.12, 0.28])
    px = float(joint.sum())
    log_px = math.log(px)
    post = joint / px  # true posterior = (0.30, 0.70)
    for name, q in [("Bad q=(0.80, 0.20)", np.array([0.80, 0.20])),
                    ("Mid q=(0.50, 0.50)", np.array([0.50, 0.50])),
                    ("Exact posterior q=(0.30, 0.70)", post)]:
        elbo = float(np.sum(q * np.log(joint / q)))
        kl = float(np.sum(q * np.log(q / post)))
        print(f"  {name:32s}: ELBO={elbo:.4f}, KL={kl:.4f}, ELBO+KL={elbo+kl:.4f} (log p(x)={log_px:.4f})")

    print("\n=== 3. 1D Parameter-Slice ELBO Touching-Bound Geometry ===")
    # Fix synthetic bimodal data (n=60, seed=42), vary mu_b while holding others fixed
    rng = np.random.default_rng(42)
    x_a = rng.normal(-1.8, 0.80, size=27)
    x_b = rng.normal(1.9, 0.85, size=33)
    x = np.concatenate([x_a, x_b])

    # Slice over theta = mu_b in [-0.5, 3.5] with fixed pi_b=0.55, mu_a=-1.8, sd_a=0.80, sd_b=0.85
    def ll_slice(theta):
        return gmm_log_likelihood(x, 0.55, -1.8, theta, 0.80, 0.85)

    def responsibilities(theta):
        pa = 0.45 * norm_pdf(x, -1.8, 0.80)
        pb = 0.55 * norm_pdf(x, theta, 0.85)
        return pb / (pa + pb + 1e-300)

    def elbo_slice(theta, gamma):
        log_pa = np.log(0.45 * norm_pdf(x, -1.8, 0.80) + 1e-300)
        log_pb = np.log(0.55 * norm_pdf(x, theta, 0.85) + 1e-300)
        q_a = np.clip(1.0 - gamma, 1e-15, 1.0)
        q_b = np.clip(gamma, 1e-15, 1.0)
        return float(np.sum(q_a * (log_pa - np.log(q_a)) + q_b * (log_pb - np.log(q_b))))

    th0 = 0.25
    g0 = responsibilities(th0)
    th1 = float(np.sum(g0 * x) / np.sum(g0))
    g1 = responsibilities(th1)
    th2 = float(np.sum(g1 * x) / np.sum(g1))
    print(f"Slice start theta_0 = {th0:.3f}: ll={ll_slice(th0):.3f}, ELBO(q0,th0)={elbo_slice(th0,g0):.3f}")
    print(f"After M-step 1 theta_1 = {th1:.3f}: ELBO(q0,th1)={elbo_slice(th1,g0):.3f}, ll={ll_slice(th1):.3f}")
    print(f"After M-step 2 theta_2 = {th2:.3f}: ELBO(q1,th2)={elbo_slice(th2,g1):.3f}, ll={ll_slice(th2):.3f}")
    assert abs(ll_slice(th0) - elbo_slice(th0, g0)) < 1e-9
    assert ll_slice(th1) >= elbo_slice(th1, g0) - 1e-9
    assert elbo_slice(th1, g0) >= elbo_slice(th0, g0) - 1e-9

    print("\n=== 4. Full 1D 2-Component GMM EM Convergence (n=60) ===")
    trace = gmm_em_trace(x, init_params=(0.50, -0.35, 0.45, 1.35, 1.35), n_iters=10)
    for row in [trace[0], trace[1], trace[2], trace[3], trace[5], trace[8], trace[10]]:
        print(
            f"  iter {row['iter']:2d}: mu_A={row['mu_a']:+.3f} (sd={row['sd_a']:.2f}), "
            f"mu_B={row['mu_b']:+.3f} (sd={row['sd_b']:.2f}), pi_B={row['pi_b']:.2f}, LL={row['ll']:.2f}"
        )
    lls = [r["ll"] for r in trace]
    assert all(lls[i + 1] >= lls[i] - 1e-9 for i in range(len(lls) - 1)), "EM LL must be monotone!"
    print("  Monotonicity check PASSED (every step delta_LL >= 0).")

    print("\n=== 5. Reparameterization Trick Variance Reduction Check ===")
    # Toy objective E_{z ~ N(mu, sd^2)} [z^2] = mu^2 + sd^2, true grad w.r.t. mu is 2*mu
    rng_v = np.random.default_rng(7)
    mu_true, sd_true = 2.0, 1.0
    n_mc = 20000
    eps = rng_v.standard_normal(n_mc)
    z = mu_true + sd_true * eps
    # Score-function (REINFORCE) estimator: f(z) * d/dmu log N(z; mu, sd^2) = z^2 * (z - mu) / sd^2
    g_reinforce = (z ** 2) * (z - mu_true) / (sd_true ** 2)
    # Pathwise (Reparameterization) estimator: df/dz * dz/dmu = 2 * z * 1
    g_reparam = 2.0 * z
    var_rf = float(np.var(g_reinforce))
    var_rp = float(np.var(g_reparam))
    print(f"True grad = {2*mu_true:.2f}")
    print(f"  REINFORCE mean={np.mean(g_reinforce):.3f}, Var={var_rf:.2f}")
    print(f"  Reparam   mean={np.mean(g_reparam):.3f}, Var={var_rp:.2f}")
    print(f"  Variance reduction ratio = {var_rf / var_rp:.1f}x")

    print("\n=== 6. scVI Batch Correction Teaching Simulation (180 cells, 3 types x 2 batches) ===")
    rng_sc = np.random.default_rng(2025)
    # 3 biological cell types in 2D latent space z
    centers = np.array([[-2.2, -1.2], [2.1, -1.1], [0.1, 2.2]])
    batch_shift = np.array([2.5, -1.4])  # strong technical batch shift in raw space
    z_list, raw_list, ctype_list, batch_list = [], [], [], []
    for c in range(3):
        for b in range(2):
            pts_z = centers[c] + rng_sc.normal(0, 0.42, size=(30, 2))
            # Raw space has batch shift + slight scale distortion
            pts_raw = pts_z * 0.72 + (batch_shift * (0.5 if b == 1 else -0.5)) + rng_sc.normal(0, 0.25, size=(30, 2))
            z_list.append(pts_z)
            raw_list.append(pts_raw)
            ctype_list.append(np.full(30, c))
            batch_list.append(np.full(30, b))
    Z = np.vstack(z_list)
    RAW = np.vstack(raw_list)
    CT = np.concatenate(ctype_list)
    BA = np.concatenate(batch_list)

    def mean_silhouette(pts, labels):
        n = len(pts)
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        sils = []
        for i in range(n):
            same = (labels == labels[i]) & (np.arange(n) != i)
            a = float(np.mean(dists[i, same]))
            b = min(float(np.mean(dists[i, labels == lbl])) for lbl in np.unique(labels) if lbl != labels[i])
            sils.append((b - a) / max(a, b))
        return float(np.mean(sils))

    print(f"  Raw space  -> bio silhouette={mean_silhouette(RAW, CT):.3f}, batch silhouette={mean_silhouette(RAW, BA):.3f}")
    print(f"  scVI space -> bio silhouette={mean_silhouette(Z, CT):.3f}, batch silhouette={mean_silhouette(Z, BA):.3f}")


if __name__ == "__main__":
    main()
