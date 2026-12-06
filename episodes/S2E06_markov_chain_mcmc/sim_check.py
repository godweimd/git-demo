"""Numerical verification script for S2E06: Markov Chains & MCMC.

Verifies every exact calculation and simulation shown on screen:
1. Markov (1913) Eugene Onegin 20,000-letter vowel/consonant transition matrix & convergence
2. Combinatorial explosion of partition function Z (including Levinthal's paradox)
3. Exact detailed balance & Metropolis-Hastings bimodal simulation + step-size diagnostics
4. LLM Boltzmann softmax (Temperature T = 0.2, 1.0, 1.8) & Top-p (0.90) nucleus truncation
5. Rugged double-well potential: single cold chain trapped vs. Replica Exchange (Parallel Tempering)
"""

import math
import numpy as np


def check_pushkin_markov():
    print("=== 1. Markov (1913) Eugene Onegin ===")
    N = 20000
    n_v = 8638
    n_c = N - n_v  # 11362
    n_vv = 1104
    # In Markov's 20,000-letter sequence, pairs count is ~20,000 (or 19,999); using standard transition counts:
    p_v = n_v / N
    p_c = n_c / N
    exp_vv_indep = N * (p_v ** 2)

    p_vv = n_vv / n_v
    p_vc = 1.0 - p_vv
    # Exact stationary preservation: p_v * p_vc = p_c * p_cv  =>  n_cv = n_vc = 8638 - 1104 = 7534
    n_vc = n_v - n_vv  # 7534
    p_cv = n_vc / n_c
    p_cc = 1.0 - p_cv

    P = np.array([[p_vv, p_vc], [p_cv, p_cc]])
    eigvals = np.linalg.eigvals(P)
    lambda2 = p_vv - p_cv  # exact second eigenvalue for 2x2 stochastic matrix
    pi_v = p_cv / (p_vc + p_cv)
    pi_c = p_vc / (p_vc + p_cv)

    print(f"V={n_v} ({p_v:.4f}), C={n_c} ({p_c:.4f})")
    print(f"Independent expected VV = {exp_vv_indep:.1f}, Markov observed VV = {n_vv}")
    print(f"P = [[{p_vv:.4f}, {p_vc:.4f}], [{p_cv:.4f}, {p_cc:.4f}]]")
    print(f"Stationary pi = ({pi_v:.4f}, {pi_c:.4f}), lambda2 = {lambda2:.4f} (|lambda2|={abs(lambda2):.4f})")
    for start_name, p0 in [("Pure V", [1.0, 0.0]), ("Half", [0.5, 0.5]), ("Pure C", [0.0, 1.0])]:
        v = np.array(p0)
        traj = [round(float(v[0]), 3)]
        for _ in range(6):
            v = v @ P
            traj.append(round(float(v[0]), 3))
        print(f"  {start_name}: P(V) steps 0..6 = {traj}")


def check_combinatorial_z():
    print("\n=== 2. Partition Function Explosion ===")
    print(f"1D 10 bins:          10^1   = {10**1:,}")
    print(f"10 Ising spins:      2^10   = {2**10:,}")
    print(f"10 rotatable bonds:  12^10  = {12**10:.2e}")
    print(f"100-res protein:     3^100  = {3**100:.2e}")
    age_universe_yr = 1.38e10
    sec_per_yr = 3.15576e7
    search_yr = (3**100) / (1e13 * sec_per_yr)
    print(f"Exhaustive search at 1e13 conf/s = {search_yr:.2e} years (universe = {age_universe_yr:.2e} yr)")


def target_bimodal_pdf(x):
    g1 = 0.35 * np.exp(-0.5 * ((x + 2.4) / 0.70) ** 2) / (0.70 * math.sqrt(2.0 * math.pi))
    g2 = 0.65 * np.exp(-0.5 * ((x - 2.0) / 0.95) ** 2) / (0.95 * math.sqrt(2.0 * math.pi))
    return g1 + g2


def run_mh_1d(sigma_q, n_steps=4500, burn_in=200, x0=-6.0, seed=2026):
    rng = np.random.default_rng(seed)
    x = float(x0)
    px = float(target_bimodal_pdf(x))
    chain = np.empty(n_steps, dtype=np.float64)
    accepted = 0
    for i in range(n_steps):
        prop = x + rng.normal(0.0, sigma_q)
        p_prop = float(target_bimodal_pdf(prop))
        alpha = min(1.0, p_prop / max(px, 1e-300))
        if rng.random() < alpha:
            x = prop
            px = p_prop
            accepted += 1
        chain[i] = x
    samples = chain[burn_in:]
    acc_rate = accepted / n_steps
    right_mass = float(np.mean(samples > 0.0))
    return chain, samples, acc_rate, right_mass


def check_mh_diagnostics():
    print("\n=== 3. Metropolis-Hastings Bimodal Simulation ===")
    xs = np.linspace(-7, 7, 2001)
    true_right = float(np.trapezoid(target_bimodal_pdf(xs[xs > 0]), xs[xs > 0]))
    print(f"True right-mode probability mass (x > 0): {true_right:.4f}")
    for name, sq in [("Too small (0.15)", 0.15), ("Optimal (1.80)", 1.80), ("Too large (12.0)", 12.0)]:
        chain, samples, acc, rmass = run_mh_1d(sq, n_steps=4500, burn_in=200, x0=-6.0, seed=42)
        # Lag-1 autocorrelation
        s0 = samples[:-1] - np.mean(samples)
        s1 = samples[1:] - np.mean(samples)
        ac1 = float(np.dot(s0, s1) / max(np.dot(s0, s0), 1e-12))
        print(f"  {name:18s}: accept={acc*100:5.1f}%, right_mass={rmass:.3f}, lag1_ac={ac1:.3f}, first_pos_step={int(np.argmax(chain > 0)) if np.any(chain > 0) else -1}")


def check_llm_decoding():
    print("\n=== 4. LLM Decoding (Temperature & Top-p) ===")
    tokens = ["概率", "世界", "模型", "矩阵", "秩序", "分子", "彩虹", "薯条"]
    logits = np.array([4.20, 3.65, 3.20, 2.55, 2.15, 1.50, 0.25, -0.35])
    for T in (0.2, 1.0, 1.8):
        z = (logits - np.max(logits)) / T
        p = np.exp(z)
        p /= np.sum(p)
        cum = np.cumsum(p)
        k_top_p = int(np.searchsorted(cum, 0.90) + 1)
        print(f"  T={T:.1f}: probs={[round(float(v), 3) for v in p]} | top-p(0.90) keeps {k_top_p} tokens: {tokens[:k_top_p]}")


def double_well_energy(x):
    """Asymmetric rugged double-well potential:
    Left metastable trap around x=-1.85 (E ~ 0.90), barrier at x=0 (E ~ 5.60),
    Right deep native basin around x=+1.95 (E ~ 0.00).
    """
    return 0.42 * (x ** 2 - 3.6) ** 2 - 0.28 * x + 0.35


def check_replica_exchange():
    print("\n=== 5. Protein / Ligand Rugged Landscape: Cold MH vs Replica Exchange ===")
    xs = np.linspace(-3.4, 3.4, 2001)
    E = double_well_energy(xs)
    E_shift = E - np.min(E)
    T_cold = 0.45
    boltz = np.exp(-E_shift / T_cold)
    boltz /= np.trapezoid(boltz, xs)
    true_native = float(np.trapezoid(boltz[xs > 0], xs[xs > 0]))
    e_left = float(np.min(E_shift[xs < 0]))
    e_bar = float(np.max(E_shift[(xs > -1.0) & (xs < 1.0)]))
    e_right = float(np.min(E_shift[xs > 0]))
    print(f"Left trap E={e_left:.2f}, Barrier E={e_bar:.2f} (dE={e_bar-e_left:.2f}), Native well E={e_right:.2f}")
    print(f"Exact Boltzmann native basin mass (x>0) at T={T_cold}: {true_native*100:.1f}%")

    # 1) Single cold chain starting in left misfolded trap x=-1.9
    rng = np.random.default_rng(7)
    n_steps = 3000
    x = -1.9
    ex = float(double_well_energy(x))
    cold_traj = np.empty(n_steps)
    crossings_cold = 0
    for i in range(n_steps):
        prop = x + rng.normal(0.0, 0.35)
        ep = float(double_well_energy(prop))
        if rng.random() < min(1.0, math.exp(-(ep - ex) / T_cold)):
            if (x < 0 and prop > 0) or (x > 0 and prop < 0):
                crossings_cold += 1
            x, ex = prop, ep
        cold_traj[i] = x
    print(f"Cold-only MH: crossings={crossings_cold}, native fraction={np.mean(cold_traj[300:] > 0)*100:.1f}%")

    # 2) Replica Exchange MCMC (4 temperatures)
    rng = np.random.default_rng(7)
    temps = [0.45, 0.95, 1.85, 3.40]
    betas = [1.0 / T for T in temps]
    sigmas = [0.35, 0.55, 0.85, 1.25]
    xs_rep = [-1.9, -1.9, -1.9, -1.9]
    es_rep = [float(double_well_energy(v)) for v in xs_rep]
    remc_cold = np.empty(n_steps)
    remc_hot = np.empty(n_steps)
    swaps_accepted = 0
    crossings_remc = 0
    for i in range(n_steps):
        # Local MH move on each replica
        for k in range(len(temps)):
            prop = xs_rep[k] + rng.normal(0.0, sigmas[k])
            ep = float(double_well_energy(prop))
            if rng.random() < min(1.0, math.exp(-betas[k] * (ep - es_rep[k]))):
                xs_rep[k], es_rep[k] = prop, ep
        # Swap attempt every 4 steps
        if i % 4 == 0:
            parity = (i // 4) % 2
            for k in range(parity, len(temps) - 1, 2):
                delta = (betas[k] - betas[k + 1]) * (es_rep[k] - es_rep[k + 1])
                if delta >= 0 or rng.random() < math.exp(delta):
                    prev0 = xs_rep[0]
                    xs_rep[k], xs_rep[k + 1] = xs_rep[k + 1], xs_rep[k]
                    es_rep[k], es_rep[k + 1] = es_rep[k + 1], es_rep[k]
                    swaps_accepted += 1
                    if k == 0 and ((prev0 < 0 and xs_rep[0] > 0) or (prev0 > 0 and xs_rep[0] < 0)):
                        crossings_remc += 1
        remc_cold[i] = xs_rep[0]
        remc_hot[i] = xs_rep[-1]
    print(f"REMC (4 replicas): swaps={swaps_accepted}, cold crossings={crossings_remc}, native fraction={np.mean(remc_cold[300:] > 0)*100:.1f}%")


if __name__ == "__main__":
    check_pushkin_markov()
    check_combinatorial_z()
    check_mh_diagnostics()
    check_llm_decoding()
    check_replica_exchange()
