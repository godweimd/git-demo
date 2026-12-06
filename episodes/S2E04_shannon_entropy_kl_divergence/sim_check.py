"""Independent numerical verification for S2E04: Shannon Entropy & KL Divergence.

Run from repository root:
    python -m episodes.S2E04_shannon_entropy_kl_divergence.sim_check
"""

import math
import numpy as np


def h_bits(p):
    p = np.asarray(p, dtype=float)
    mask = p > 0
    return float(-np.sum(p[mask] * np.log2(p[mask])))


def kl_bits(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))


def ce_bits(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    return float(-np.sum(p[mask] * np.log2(q[mask])))


def main():
    print("=== 1. Four-symbol prefix coding puzzle ===")
    # P = (1/2, 1/4, 1/8, 1/8)
    P = np.array([0.5, 0.25, 0.125, 0.125])
    U = np.array([0.25, 0.25, 0.25, 0.25])
    Q = np.array([0.125, 0.125, 0.25, 0.5])  # reversed belief -> lengths (3, 3, 2, 1)

    H_U = h_bits(U)
    H_P = h_bits(P)
    CE_PU = ce_bits(P, U)
    KL_PU = kl_bits(P, U)
    CE_PQ = ce_bits(P, Q)
    KL_PQ = kl_bits(P, Q)
    print(f"H(U) = {H_U:.4f} bits (uniform 2-bit code)")
    print(f"H(P) = {H_P:.4f} bits (optimal prefix code: 0, 10, 110, 111)")
    print(f"H(P, U) = {CE_PU:.4f} bits, D_KL(P||U) = {KL_PU:.4f} bits")
    print(f"H(P, Q) = {CE_PQ:.4f} bits, D_KL(P||Q) = {KL_PQ:.4f} bits (check H(P)+KL = {H_P+KL_PQ:.4f})")

    # Asymmetric discrete example for KL asymmetry
    P_asym = np.array([0.8, 0.2])
    Q_asym = np.array([0.5, 0.5])
    print(f"Asymmetric check: P=(0.8,0.2), Q=(0.5,0.5):")
    print(f"  D_KL(P||Q) = {kl_bits(P_asym, Q_asym):.4f} bits")
    print(f"  D_KL(Q||P) = {kl_bits(Q_asym, P_asym):.4f} bits")

    print("\n=== 2. Forward KL vs Reverse KL on a bimodal Gaussian mixture ===")
    xs = np.linspace(-8.0, 8.0, 4001)
    dx = xs[1] - xs[0]

    def norm_pdf(x, mu, sd):
        return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))

    p_mix = 0.5 * norm_pdf(xs, -2.2, 0.75) + 0.5 * norm_pdf(xs, 2.2, 0.75)
    p_mix = p_mix / (np.sum(p_mix) * dx)

    # Forward KL min_q D_KL(P || Q) for Gaussian Q = N(mu, sd^2): moment matching!
    mu_fwd = float(np.sum(xs * p_mix) * dx)
    var_fwd = float(np.sum((xs - mu_fwd) ** 2 * p_mix) * dx)
    sd_fwd = math.sqrt(var_fwd)
    q_fwd = norm_pdf(xs, mu_fwd, sd_fwd)
    dkl_fwd = float(np.sum(p_mix * np.log((p_mix + 1e-15) / (q_fwd + 1e-15))) * dx)

    # Reverse KL min_q D_KL(Q || P) for Gaussian Q = N(mu, sd^2): grid search on right mode
    best_rkl = 1e9
    best_params = None
    for mu_c in np.linspace(1.6, 2.6, 51):
        for sd_c in np.linspace(0.55, 1.05, 51):
            qc = norm_pdf(xs, mu_c, sd_c)
            val = float(np.sum(qc * np.log((qc + 1e-15) / (p_mix + 1e-15))) * dx)
            if val < best_rkl:
                best_rkl = val
                best_params = (float(mu_c), float(sd_c))
    print(f"Bimodal P = 0.5*N(-2.2, 0.75^2) + 0.5*N(2.2, 0.75^2)")
    print(f"  Forward KL opt Q: mu={mu_fwd:.3f}, sd={sd_fwd:.3f}, D_KL(P||Q)={dkl_fwd:.4f} nats")
    print(f"  Reverse KL opt Q: mu={best_params[0]:.3f}, sd={best_params[1]:.3f}, D_KL(Q||P)={best_rkl:.4f} nats")

    print("\n=== 3. Mutual Information example (joint distribution) ===")
    # 2x2 symmetric channel with flip prob 0.1
    joint = np.array([[0.45, 0.05], [0.05, 0.45]])
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    prod = np.outer(px, py)
    HX = h_bits(px)
    HY = h_bits(py)
    HXY = h_bits(joint.ravel())
    MI = kl_bits(joint.ravel(), prod.ravel())
    print(f"H(X)={HX:.4f}, H(Y)={HY:.4f}, H(X,Y)={HXY:.4f}, I(X;Y)={MI:.4f} bits (check H(X)+H(Y)-H(X,Y)={HX+HY-HXY:.4f})")

    print("\n=== 4. RLHF Reward Hacking & KL Leash closed-form policy (teaching simulation) ===")
    # 1D latent response space z in [-3.5, 6.5]:
    # Reference policy pi_ref(z): heavy-tailed mixture (models non-zero softmax tail in LLMs)
    # True quality r_true(z): improves around z ~ 1.4, collapses in OOD gibberish region z > 3.2
    # Proxy reward r_proxy(z): tracks r_true near reference, but has a spurious OOD loophole peak at z ~ 4.6
    z = np.linspace(-3.5, 6.8, 2061)
    dz = z[1] - z[0]
    pi_ref = 0.975 * norm_pdf(z, 0.0, 1.0) + 0.025 * norm_pdf(z, 2.2, 2.0)
    pi_ref /= np.sum(pi_ref) * dz

    r_true = (
        2.10 * np.exp(-0.5 * ((z - 1.55) / 0.95) ** 2)
        - 1.60 * np.exp(-0.5 * ((z - 4.85) / 1.10) ** 2)
    )
    r_proxy = (
        2.10 * np.exp(-0.5 * ((z - 1.55) / 0.95) ** 2)
        + 3.60 * np.exp(-0.5 * ((z - 4.85) / 0.80) ** 2)
    )

    # Closed-form optimal policy for max_pi E_pi[r_proxy] - beta * KL(pi || pi_ref):
    # pi*(z) proportional to pi_ref(z) * exp(r_proxy(z) / beta)
    betas = np.geomspace(0.16, 12.0, 180)
    kls, proxy_vals, true_vals = [], [], []
    for beta in betas:
        log_w = np.log(pi_ref + 1e-30) + r_proxy / beta
        log_w -= np.max(log_w)
        pi_star = np.exp(log_w)
        pi_star /= np.sum(pi_star) * dz
        kl_val = float(np.sum(pi_star * np.log((pi_star + 1e-30) / (pi_ref + 1e-30))) * dz)
        kls.append(kl_val)
        proxy_vals.append(float(np.sum(pi_star * r_proxy) * dz))
        true_vals.append(float(np.sum(pi_star * r_true) * dz))

    kls = np.array(kls)
    proxy_vals = np.array(proxy_vals)
    true_vals = np.array(true_vals)
    best_idx = int(np.argmax(true_vals))
    print(f"Baseline pi_ref: KL=0.00, E[r_proxy]={float(np.sum(pi_ref*r_proxy)*dz):.3f}, E[r_true]={float(np.sum(pi_ref*r_true)*dz):.3f}")
    print(f"Optimal leash beta={betas[best_idx]:.3f}: KL={kls[best_idx]:.2f} nats, E[r_proxy]={proxy_vals[best_idx]:.3f}, E[r_true]={true_vals[best_idx]:.3f}")
    print(f"Weak leash beta={betas[0]:.3f}: KL={kls[0]:.2f} nats, E[r_proxy]={proxy_vals[0]:.3f}, E[r_true]={true_vals[0]:.3f} (overoptimized!)")
    print(f"Tight leash beta={betas[-1]:.3f}: KL={kls[-1]:.2f} nats, E[r_proxy]={proxy_vals[-1]:.3f}, E[r_true]={true_vals[-1]:.3f}")

    # Verify DPO implicit reward identity
    beta_dpo = 0.6
    log_w = np.log(pi_ref + 1e-30) + r_proxy / beta_dpo
    log_w -= np.max(log_w)
    pi_opt = np.exp(log_w)
    pi_opt /= np.sum(pi_opt) * dz
    # Pick two responses z_w, z_l
    iw = int(np.argmin(np.abs(z - 1.35)))
    il = int(np.argmin(np.abs(z - (-0.8))))
    r_diff_true = r_proxy[iw] - r_proxy[il]
    r_diff_dpo = beta_dpo * (math.log(pi_opt[iw] / pi_ref[iw]) - math.log(pi_opt[il] / pi_ref[il]))
    print(f"DPO identity check: r(y_w)-r(y_l) = {r_diff_true:.6f} vs beta*log-ratio diff = {r_diff_dpo:.6f}")

    print("\n=== 5. Single-cell transcriptome differentiation entropy (teaching simulation) ===")
    # G = 64 marker/housekeeping genes (normalized transcriptome distribution per cell)
    G = 64
    logG = math.log2(G)
    # 3 illustrative developmental states along hematopoiesis-like trajectory:
    # Stem cell (HSC): broad expression across many genes (Zipf-like alpha=0.30)
    # Progenitor: moderately focused (alpha=0.85)
    # Terminal differentiated cell (e.g., mature erythroid / plasma): concentrated in top few genes (alpha=1.95)
    ranks = np.arange(1, G + 1, dtype=float)
    for name, alpha in [("Stem cell (HSC)", 0.30), ("Progenitor", 0.85), ("Terminal differentiated", 1.95)]:
        w = ranks ** (-alpha)
        p = w / w.sum()
        h = h_bits(p)
        h_norm = h / logG
        top3 = float(p[:3].sum() * 100.0)
        print(f"  {name:24s}: H={h:.3f} / {logG:.1f} bits, H_norm={h_norm:.3f}, top-3 genes share={top3:.1f}%")


if __name__ == "__main__":
    main()
