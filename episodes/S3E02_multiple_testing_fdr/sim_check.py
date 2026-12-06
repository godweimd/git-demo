"""Numerical verification and cached simulation data for S3E02.

Verifies every exact formula, FWER explosion table, Bonferroni power collapse,
Benjamini-Hochberg step-up example and Monte Carlo FDR check, AI multi-benchmark
SOTA/hyperparameter snooping simulation, 20,000-gene RNA-seq volcano simulation,
and GWAS Manhattan genome-wide significance threshold shown in S3E02.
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
    lo, hi = -10.0, 10.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def two_sided_p_from_z(z_arr):
    """Vectorized two-sided normal p-value using math.erfc."""
    z_abs = np.abs(np.asarray(z_arr, dtype=np.float64))
    vec_erfc = np.vectorize(math.erfc)
    return vec_erfc(z_abs / math.sqrt(2.0))


def bh_adjust(pvals):
    """Exact Benjamini-Hochberg adjusted p-values (q-values) and step-up rejection mask."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_adj = ranked * (m / ranks)
    # Step-up monotone envelope from right to left
    adj_ranked = np.minimum.accumulate(raw_adj[::-1])[::-1]
    adj_ranked = np.clip(adj_ranked, 0.0, 1.0)
    adj = np.empty_like(adj_ranked)
    adj[order] = adj_ranked
    return adj


def bh_reject(pvals, q=0.05):
    """Return boolean rejection mask and largest index k* for BH procedure."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    thresh = (np.arange(1, m + 1, dtype=np.float64) / m) * q
    passed = np.where(ranked <= thresh)[0]
    k_star = int(passed[-1] + 1) if len(passed) > 0 else 0
    mask = np.zeros(m, dtype=bool)
    if k_star > 0:
        mask[order[:k_star]] = True
    return mask, k_star


def fwer_explosion_stats(alpha=0.05):
    """Exact FWER = 1 - (1 - alpha)^m across test counts m."""
    ms = [1, 5, 10, 20, 50, 100, 1000, 20000]
    table = {m: 1.0 - (1.0 - alpha) ** m for m in ms}
    return {
        "alpha": alpha,
        "table": table,
        "salmon_voxels": 8064,
        "salmon_alpha": 0.001,
        "salmon_expected_fp": 8064 * 0.001,
        "salmon_observed_fp": 16,
        "rnaseq_genes": 20000,
        "rnaseq_expected_fp_at_005": 20000 * 0.05,
    }


def bonferroni_power_collapse(mu=3.5, alpha=0.05):
    """Compare single-test power vs Bonferroni power for fixed signal Z ~ N(mu, 1)."""
    ms = [1, 10, 20, 100, 1000, 20000, 1000000]
    rows = []
    for m in ms:
        a_prime = alpha / m
        z_crit = norm_ppf(1.0 - a_prime / 2.0)
        power = (1.0 - norm_cdf(z_crit - mu)) + norm_cdf(-z_crit - mu)
        rows.append(
            {
                "m": m,
                "alpha_prime": a_prime,
                "z_crit": z_crit,
                "power": power,
            }
        )
    return {"mu": mu, "alpha": alpha, "rows": rows}


def bh_worked_example():
    """Pedagogical m=10 example with q=0.10 illustrating largest-k* step-up rescue."""
    p_sorted = np.array([0.001, 0.008, 0.025, 0.042, 0.048, 0.075, 0.140, 0.310, 0.620, 0.890])
    m = len(p_sorted)
    q = 0.10
    ranks = np.arange(1, m + 1)
    bh_line = (ranks / m) * q
    bonf_thresh = q / m  # 0.010 at family level 0.10
    mask_bh, k_star = bh_reject(p_sorted, q=q)
    q_vals = bh_adjust(p_sorted)
    mask_bonf = p_sorted <= bonf_thresh
    return {
        "m": m,
        "q": q,
        "p_sorted": p_sorted,
        "ranks": ranks,
        "bh_line": bh_line,
        "bonf_thresh": bonf_thresh,
        "k_star": k_star,
        "mask_bh": mask_bh,
        "mask_bonf": mask_bonf,
        "q_vals": q_vals,
    }


@lru_cache(maxsize=1)
def bh_monte_carlo_check(n_rep=5000, m=100, m0=80, mu_alt=3.0, q=0.05, seed=20260302):
    """Verify exact theorem E[V/max(R,1)] = (m0/m)*q under independence vs Bonferroni."""
    rng = np.random.default_rng(seed)
    m1 = m - m0
    fdps_bh = np.empty(n_rep)
    tprs_bh = np.empty(n_rep)
    fwer_bonf = np.empty(n_rep)
    tprs_bonf = np.empty(n_rep)
    fdps_raw = np.empty(n_rep)

    bonf_cut = q / m
    for r in range(n_rep):
        z = rng.standard_normal(m)
        z[m0:] += mu_alt
        p = two_sided_p_from_z(z)

        # Raw p < q
        rej_raw = p <= q
        R_raw = int(rej_raw.sum())
        V_raw = int(rej_raw[:m0].sum())
        fdps_raw[r] = V_raw / R_raw if R_raw > 0 else 0.0

        # BH
        rej_bh, _ = bh_reject(p, q=q)
        R_bh = int(rej_bh.sum())
        V_bh = int(rej_bh[:m0].sum())
        S_bh = int(rej_bh[m0:].sum())
        fdps_bh[r] = V_bh / R_bh if R_bh > 0 else 0.0
        tprs_bh[r] = S_bh / m1

        # Bonferroni
        rej_b = p <= bonf_cut
        V_b = int(rej_b[:m0].sum())
        S_b = int(rej_b[m0:].sum())
        fwer_bonf[r] = 1.0 if V_b > 0 else 0.0
        tprs_bonf[r] = S_b / m1

    return {
        "n_rep": n_rep,
        "m": m,
        "m0": m0,
        "m1": m1,
        "q": q,
        "theoretical_bh_fdr": (m0 / m) * q,
        "empirical_bh_fdr": float(fdps_bh.mean()),
        "empirical_bh_tpr": float(tprs_bh.mean()),
        "empirical_bonf_fwer": float(fwer_bonf.mean()),
        "empirical_bonf_tpr": float(tprs_bonf.mean()),
        "empirical_raw_fdr": float(fdps_raw.mean()),
    }


@lru_cache(maxsize=1)
def ai_benchmark_snooping_sim(n_trials=10000, n_benchmarks=50, alpha=0.05, seed=20260303):
    """Simulate evaluating a zero-gain AI model across 50 independent benchmarks."""
    rng = np.random.default_rng(seed)
    z_mat = rng.standard_normal((n_trials, n_benchmarks))
    p_mat = two_sided_p_from_z(z_mat)

    any_sig_two_sided = np.any(p_mat < alpha, axis=1)
    n_sig_per_trial = (p_mat < alpha).sum(axis=1)
    max_pos_z = np.max(z_mat, axis=1)
    best_one_sided_p = np.array([1.0 - norm_cdf(float(v)) for v in max_pos_z])

    # Count how many trials pass BH at q=0.05 under the global null
    bh_any = 0
    for i in range(n_trials):
        _, k_star = bh_reject(p_mat[i], q=alpha)
        if k_star > 0:
            bh_any += 1

    # Pick one clean illustrative 50-benchmark run (3 raw false positives, 0 after BH)
    demo_idx = None
    for i in range(n_trials):
        cnt = int((p_mat[i] < alpha).sum())
        _, k_star = bh_reject(p_mat[i], q=alpha)
        if cnt == 3 and k_star == 0 and float(np.max(z_mat[i])) > 2.35 and float(np.max(z_mat[i])) < 2.85:
            demo_idx = i
            break
    if demo_idx is None:
        demo_idx = 0

    # Hyperparameter winner's curse (100 random configs, true gain = 0, validation std = 0.8%)
    hp_rng = np.random.default_rng(seed + 17)
    val_gains = hp_rng.normal(0.0, 0.80, size=100)
    test_gains = hp_rng.normal(0.0, 0.80, size=100)
    best_hp = int(np.argmax(val_gains))

    return {
        "n_trials": n_trials,
        "n_benchmarks": n_benchmarks,
        "alpha": alpha,
        "theoretical_any_fp": 1.0 - (1.0 - alpha) ** n_benchmarks,
        "empirical_any_fp": float(any_sig_two_sided.mean()),
        "mean_fp_count": float(n_sig_per_trial.mean()),
        "mean_best_z": float(max_pos_z.mean()),
        "median_best_one_sided_p": float(np.median(best_one_sided_p)),
        "bh_any_fp_rate": bh_any / n_trials,
        "demo_z": z_mat[demo_idx],
        "demo_p": p_mat[demo_idx],
        "hp_val_gains": val_gains,
        "hp_test_gains": test_gains,
        "hp_best_idx": best_hp,
        "hp_best_val": float(val_gains[best_hp]),
        "hp_best_test": float(test_gains[best_hp]),
    }


@lru_cache(maxsize=1)
def rnaseq_volcano_sim(n_genes=20000, n_true=500, seed=20260310):
    """Teaching simulation of 20,000-gene RNA-seq differential expression (19,500 null + 500 DE)."""
    rng = np.random.default_rng(seed)
    n_null = n_genes - n_true
    is_true = np.zeros(n_genes, dtype=bool)
    is_true[n_null:] = True

    # Null genes: Z ~ N(0, 1), log2FC ~ Z * SE
    se_null = rng.uniform(0.16, 0.34, size=n_null)
    z_null = rng.standard_normal(n_null)
    lfc_null = z_null * se_null

    # True DE genes: realistic mixture of moderate-to-strong effects (up/down regulated)
    signs = rng.choice([-1.0, 1.0], size=n_true)
    se_true = rng.uniform(0.18, 0.32, size=n_true)
    mu_z = rng.uniform(2.5, 6.2, size=n_true)
    z_true = signs * (mu_z + rng.standard_normal(n_true))
    lfc_true = z_true * se_true

    z_all = np.concatenate([z_null, z_true])
    lfc_all = np.concatenate([lfc_null, lfc_true])
    p_all = np.clip(two_sided_p_from_z(z_all), 1e-16, 1.0)
    neg_log10_p = -np.log10(p_all)

    # Three decision rules
    raw_mask = p_all < 0.05
    bonf_thresh = 0.05 / n_genes
    bonf_mask = p_all < bonf_thresh
    bh_mask, bh_k_star = bh_reject(p_all, q=0.05)
    bh_p_cutoff = float(np.sort(p_all)[bh_k_star - 1]) if bh_k_star > 0 else 0.0

    def _summarize(mask):
        R = int(mask.sum())
        V = int((mask & ~is_true).sum())
        S = int((mask & is_true).sum())
        fdp = V / R if R > 0 else 0.0
        recall = S / n_true
        return {"R": R, "V": V, "S": S, "fdp": fdp, "recall": recall}

    return {
        "n_genes": n_genes,
        "n_null": n_null,
        "n_true": n_true,
        "is_true": is_true,
        "lfc": lfc_all,
        "p": p_all,
        "neg_log10_p": neg_log10_p,
        "bonf_thresh": bonf_thresh,
        "bonf_neg_log10": -math.log10(bonf_thresh),
        "bh_p_cutoff": bh_p_cutoff,
        "bh_neg_log10": -math.log10(max(bh_p_cutoff, 1e-16)),
        "raw_mask": raw_mask,
        "bonf_mask": bonf_mask,
        "bh_mask": bh_mask,
        "raw": _summarize(raw_mask),
        "bonf": _summarize(bonf_mask),
        "bh": _summarize(bh_mask),
    }


@lru_cache(maxsize=1)
def gwas_manhattan_sim(n_bg=3200, seed=20260305):
    """Illustrative 22-chromosome GWAS Manhattan plot with 5e-8 genome-wide significance line."""
    rng = np.random.default_rng(seed)
    # Relative lengths of human autosomes chr1..chr22
    chr_lens = np.array(
        [249, 243, 198, 191, 181, 171, 159, 145, 138, 134, 135, 133, 114, 107, 102, 90, 83, 80, 59, 64, 47, 51],
        dtype=np.float64,
    )
    chr_cum = np.concatenate([[0.0], np.cumsum(chr_lens)])
    total_len = float(chr_cum[-1])
    chr_centers = 0.5 * (chr_cum[:-1] + chr_cum[1:]) / total_len

    # Background null SNPs (uniform p, slightly skewed toward tail for visual clarity of top points)
    xs = rng.uniform(0.0, 1.0, size=n_bg)
    chrs = np.searchsorted(chr_cum / total_len, xs, side="right") - 1
    chrs = np.clip(chrs, 0, 21)
    p_bg = rng.uniform(0.0, 1.0, size=n_bg)
    # Keep visual density crisp: include all background points with realistic -log10(p) up to ~4.8
    y_bg = -np.log10(np.clip(p_bg, 2e-5, 1.0))

    # Three realistic LD association peaks: chr1, chr6 (MHC-like), chr16 (FTO-like)
    peaks = [
        (0, 0.42, 10.6),   # chr 1
        (5, 0.35, 13.4),   # chr 6
        (15, 0.58, 9.5),   # chr 16
    ]
    px_list, py_list, pc_list = [], [], []
    for c_idx, rel_pos, max_y in peaks:
        center_x = (chr_cum[c_idx] + rel_pos * chr_lens[c_idx]) / total_len
        for _ in range(38):
            dx = rng.normal(0.0, 0.0042)
            dist = abs(dx) / 0.0042
            val = max_y * math.exp(-0.55 * dist) + rng.normal(0.0, 0.75)
            val = float(np.clip(val, 1.8, max_y + 0.3))
            px_list.append(float(np.clip(center_x + dx, 0.002, 0.998)))
            py_list.append(val)
            pc_list.append(c_idx)

    # Also a few suggestive sub-threshold bumps (between 1e-5 and 5e-8)
    for c_idx, rel_pos, max_y in [(2, 0.60, 6.2), (10, 0.48, 5.7)]:
        center_x = (chr_cum[c_idx] + rel_pos * chr_lens[c_idx]) / total_len
        for _ in range(16):
            dx = rng.normal(0.0, 0.0038)
            dist = abs(dx) / 0.0038
            val = max_y * math.exp(-0.65 * dist) + rng.normal(0.0, 0.55)
            px_list.append(float(np.clip(center_x + dx, 0.002, 0.998)))
            py_list.append(float(np.clip(val, 1.8, 6.8)))
            pc_list.append(c_idx)

    return {
        "chr_edges": chr_cum / total_len,
        "chr_centers": chr_centers,
        "bg_x": xs,
        "bg_y": y_bg,
        "bg_chr": chrs,
        "peak_x": np.array(px_list),
        "peak_y": np.array(py_list),
        "peak_chr": np.array(pc_list),
        "gwas_line": -math.log10(5e-8),     # 7.30103
        "sugg_line": -math.log10(1e-5),     # 5.0
        "m_eff": 1_000_000,
    }


def main():
    fwer = fwer_explosion_stats()
    print("=== 1. FWER Explosion (alpha = 0.05) ===")
    for m, val in fwer["table"].items():
        print(f"  m={m:>6d} -> FWER = {val*100:6.2f}%")
    print(f"  Salmon: {fwer['salmon_voxels']} voxels @ p<0.001 -> E[FP]={fwer['salmon_expected_fp']:.2f}, observed=16")
    print(f"  RNA-seq: 20,000 null genes @ p<0.05 -> E[FP]={fwer['rnaseq_expected_fp_at_005']:.0f}")

    bp = bonferroni_power_collapse()
    print("\n=== 2. Bonferroni Power Collapse (Z ~ N(3.5, 1)) ===")
    for row in bp["rows"]:
        print(
            f"  m={row['m']:>7d} | alpha'={row['alpha_prime']:.2e} | z_crit={row['z_crit']:.2f} | Power={row['power']*100:5.1f}%"
        )

    ex = bh_worked_example()
    print("\n=== 3. BH Worked Example (m=10, q=0.10) ===")
    print(f"  k* = {ex['k_star']} (Bonferroni rejects {int(ex['mask_bonf'].sum())})")
    for k, p, th, qv, rb in zip(ex["ranks"], ex["p_sorted"], ex["bh_line"], ex["q_vals"], ex["mask_bh"]):
        print(f"  k={k:2d} | p={p:.3f} | (k/m)q={th:.3f} | q_val={qv:.3f} | BH={'REJ' if rb else '---'}")

    mc = bh_monte_carlo_check()
    print("\n=== 4. BH Monte Carlo Verification (5,000 reps, m=100, m0=80, q=0.05) ===")
    print(f"  Theoretical BH FDR = (m0/m)*q = {mc['theoretical_bh_fdr']*100:.2f}%")
    print(f"  Empirical   BH FDR = {mc['empirical_bh_fdr']*100:.2f}% | BH Recall = {mc['empirical_bh_tpr']*100:.1f}%")
    print(f"  Empirical Bonf FWER = {mc['empirical_bonf_fwer']*100:.2f}% | Bonf Recall = {mc['empirical_bonf_tpr']*100:.1f}%")
    print(f"  Empirical Raw p<0.05 FDR = {mc['empirical_raw_fdr']*100:.2f}%")

    ai = ai_benchmark_snooping_sim()
    print("\n=== 5. AI 50-Benchmark Snooping (10,000 null trials) ===")
    print(f"  Theoretical >=1 FP = {ai['theoretical_any_fp']*100:.2f}% | Empirical = {ai['empirical_any_fp']*100:.2f}%")
    print(f"  Mean FP benchmarks per run = {ai['mean_fp_count']:.2f} | Mean max Z = {ai['mean_best_z']:.2f}")
    print(f"  BH q=0.05 >=1 FP rate = {ai['bh_any_fp_rate']*100:.2f}%")
    print(f"  100-HP Winner's Curse: best val = +{ai['hp_best_val']:.2f}% -> test = {ai['hp_best_test']:+.2f}%")

    rna = rnaseq_volcano_sim()
    print("\n=== 6. 20,000-Gene RNA-seq Volcano Simulation (19,500 null + 500 DE) ===")
    for name in ("raw", "bonf", "bh"):
        s = rna[name]
        print(
            f"  {name:>4s} | R={s['R']:4d} | True S={s['S']:3d} (Recall {s['recall']*100:5.1f}%) | False V={s['V']:4d} | FDP={s['fdp']*100:5.1f}%"
        )
    print(f"  Thresholds: -log10(0.05)=1.30 | -log10(BH)={rna['bh_neg_log10']:.2f} | -log10(Bonf)={rna['bonf_neg_log10']:.2f}")

    gw = gwas_manhattan_sim()
    print("\n=== 7. GWAS Manhattan Threshold ===")
    print(f"  m_eff = {gw['m_eff']:,} | p = 5e-8 | -log10(p) = {gw['gwas_line']:.2f}")


if __name__ == "__main__":
    main()
