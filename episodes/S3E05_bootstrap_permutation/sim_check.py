"""Deterministic numerical verification and cached simulation data for S3E05.

Run directly from repository root:
    python -m episodes.S3E05_bootstrap_permutation.sim_check
"""

from functools import lru_cache
import math

import numpy as np


# ---------------------------------------------------------------------------
# 1. Darwin (1876) / Fisher (1935): 15 pairs of Zea mays (cross - self, in 1/8 inch)
# ---------------------------------------------------------------------------

DARWIN_DIFFS = np.array(
    [49, -67, 8, 16, 6, 23, 28, 41, 14, 29, 56, 24, 75, 60, -48],
    dtype=np.float64,
)


@lru_cache(maxsize=1)
def darwin_permutation_exact():
    """Exact paired sign-flip permutation test over all 2^15 = 32,768 sign combinations."""
    d = DARWIN_DIFFS
    n = len(d)
    obs_mean = float(np.mean(d))
    obs_sum = float(np.sum(d))

    # Exact enumeration of all 2^15 sign vectors via bitmask
    bits = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
    signs = bits * 2.0 - 1.0  # -1 or +1
    perm_means = (signs @ d) / n

    n_total = len(perm_means)
    n_ge_two_sided = int(np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
    n_ge_one_sided = int(np.sum(perm_means >= obs_mean - 1e-12))
    p_two_sided = n_ge_two_sided / n_total
    p_one_sided = n_ge_one_sided / n_total

    # Classical paired t-statistic for comparison
    sd = float(np.std(d, ddof=1))
    t_stat = obs_mean / (sd / math.sqrt(n))

    return {
        "diffs": d,
        "n": n,
        "obs_sum": obs_sum,
        "obs_mean": obs_mean,
        "sd": sd,
        "t_stat": t_stat,
        "perm_means": perm_means,
        "n_total": n_total,
        "n_ge_two_sided": n_ge_two_sided,
        "n_ge_one_sided": n_ge_one_sided,
        "p_two_sided": p_two_sided,
        "p_one_sided": p_one_sided,
    }


# ---------------------------------------------------------------------------
# 2. Plug-in ECDF & 36.8% OOB Demo
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def ecdf_plug_in_demo():
    """Sample of n=20 from a mildly skewed Gamma distribution for ECDF visualization."""
    rng = np.random.default_rng(20260501)
    sample = np.sort(rng.gamma(shape=3.2, scale=1.4, size=20))
    # True CDF approximated densely via MC for clean smooth curve without scipy
    rng_ref = np.random.default_rng(20260599)
    ref = rng_ref.gamma(shape=3.2, scale=1.4, size=200_000)
    xs = np.linspace(0.0, 12.0, 240)
    true_cdf = np.searchsorted(np.sort(ref), xs, side="right") / len(ref)

    # Toy 10-slot resample for 36.8% OOB visual
    rng_oob = np.random.default_rng(20260502)
    counts_10 = np.bincount(rng_oob.integers(0, 10, size=10), minlength=10)
    # Curve of (1 - 1/n)^n for n = 2..60
    ns = np.arange(2, 61)
    oob_probs = (1.0 - 1.0 / ns) ** ns
    return {
        "sample": sample,
        "xs": xs,
        "true_cdf": true_cdf,
        "counts_10": counts_10,
        "n_oob_10": int(np.sum(counts_10 == 0)),
        "ns": ns,
        "oob_probs": oob_probs,
        "inv_e": math.exp(-1.0),
    }


# ---------------------------------------------------------------------------
# 3. Skewed Biomarker Expression: Bootstrap Median CI (n=40, B=2,000)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def skewed_median_bootstrap():
    """Log-normal skewed biomarker expression sample (n=40); B=2,000 bootstrap medians."""
    rng = np.random.default_rng(20260503)
    # True median = exp(2.0) = 7.389
    x = rng.lognormal(mean=2.0, sigma=0.72, size=40)
    obs_med = float(np.median(x))
    obs_mean = float(np.mean(x))

    B = 2000
    idx = rng.integers(0, len(x), size=(B, len(x)))
    boot_meds = np.median(x[idx], axis=1)
    se_boot = float(np.std(boot_meds, ddof=1))
    ci_pct = (float(np.percentile(boot_meds, 2.5)), float(np.percentile(boot_meds, 97.5)))
    ci_norm = (obs_med - 1.96 * se_boot, obs_med + 1.96 * se_boot)

    # Compute BCa interval (bias-corrected & accelerated)
    # z0 = Phi^{-1}(prop(boot < obs))
    prop_lt = float(np.mean(boot_meds < obs_med))
    # Jackknife acceleration a
    jack = np.array([np.median(np.delete(x, i)) for i in range(len(x))])
    jack_diff = np.mean(jack) - jack
    denom = 6.0 * (np.sum(jack_diff ** 2) ** 1.5)
    acc = float(np.sum(jack_diff ** 3) / denom) if denom > 1e-12 else 0.0

    return {
        "x": x,
        "n": len(x),
        "B": B,
        "true_median": math.exp(2.0),
        "obs_med": obs_med,
        "obs_mean": obs_mean,
        "boot_meds": boot_meds,
        "se_boot": se_boot,
        "ci_pct": ci_pct,
        "ci_norm": ci_norm,
        "prop_lt": prop_lt,
        "acc": acc,
    }


# ---------------------------------------------------------------------------
# 4. Bootstrap Failure Counterexample: Uniform(0, theta) Maximum (theta=10, n=30)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def uniform_max_failure():
    """Compare true sampling distribution of max(X) vs bootstrap distribution."""
    rng = np.random.default_rng(20260504)
    theta = 10.0
    n = 30
    x = rng.uniform(0.0, theta, size=n)
    x_max = float(np.max(x))

    B = 4000
    idx = rng.integers(0, n, size=(B, n))
    boot_max = np.max(x[idx], axis=1)
    hit_rate = float(np.mean(boot_max >= x_max - 1e-12))

    # True sampling distribution of max(X_1..X_n) ~ Beta(n, 1) * theta
    # PDF: f(m) = n * m^(n-1) / theta^n on [0, theta]
    grid = np.linspace(8.2, 10.0, 200)
    true_pdf = n * (grid ** (n - 1)) / (theta ** n)
    theo_hit = 1.0 - (1.0 - 1.0 / n) ** n

    return {
        "theta": theta,
        "n": n,
        "x_max": x_max,
        "boot_max": boot_max,
        "hit_rate": hit_rate,
        "theo_hit": theo_hit,
        "grid": grid,
        "true_pdf": true_pdf,
    }


# ---------------------------------------------------------------------------
# 5. Bagging / Random Forest & OOB Error Convergence Simulation
# ---------------------------------------------------------------------------


def _fit_stump_tree_1d(x, y, max_depth=4, min_leaf=4):
    """Simple deterministic 1D regression tree (high variance when unbagged)."""

    def _build(xs, ys, depth):
        if depth == 0 or len(xs) < 2 * min_leaf or np.std(ys) < 1e-6:
            return ("leaf", float(np.mean(ys)))
        order = np.argsort(xs)
        xs_s, ys_s = xs[order], ys[order]
        best_loss = float("inf")
        best_split = None
        # Candidate splits at midpoints
        for i in range(min_leaf, len(xs_s) - min_leaf + 1):
            if xs_s[i] == xs_s[i - 1]:
                continue
            yl, yr = ys_s[:i], ys_s[i:]
            loss = float(np.sum((yl - np.mean(yl)) ** 2) + np.sum((yr - np.mean(yr)) ** 2))
            if loss < best_loss:
                best_loss = loss
                best_split = 0.5 * (xs_s[i - 1] + xs_s[i])
        if best_split is None:
            return ("leaf", float(np.mean(ys)))
        mask = xs <= best_split
        return ("node", best_split, _build(xs[mask], ys[mask], depth - 1), _build(xs[~mask], ys[~mask], depth - 1))

    return _build(x, y, max_depth)


def _predict_tree_1d(tree, xq):
    out = np.empty(len(xq), dtype=np.float64)

    def _eval(node, mask):
        if node[0] == "leaf":
            out[mask] = node[1]
            return
        _, thr, left, right = node
        ml = mask & (xq <= thr)
        mr = mask & (~ml)
        if np.any(ml):
            _eval(left, ml)
        if np.any(mr):
            _eval(right, mr)

    _eval(tree, np.ones(len(xq), dtype=bool))
    return out


@lru_cache(maxsize=1)
def bagging_oob_simulation():
    """1D noisy sine regression: Single unpruned CART tree vs Bagged Ensemble + OOB vs Test MSE."""
    rng = np.random.default_rng(20260505)
    n_train = 80
    x_tr = rng.uniform(0.0, 2.0 * math.pi, size=n_train)
    y_tr = np.sin(x_tr) + rng.normal(0.0, 0.55, size=n_train)

    x_te = np.linspace(0.0, 2.0 * math.pi, 300)
    y_te_clean = np.sin(x_te)
    y_te = y_te_clean + rng.normal(0.0, 0.55, size=len(x_te))

    single_tree = _fit_stump_tree_1d(x_tr, y_tr, max_depth=8, min_leaf=1)
    single_pred = _predict_tree_1d(single_tree, x_te)
    single_test_mse = float(np.mean((single_pred - y_te) ** 2))

    B = 80
    oob_sum = np.zeros(n_train, dtype=np.float64)
    oob_cnt = np.zeros(n_train, dtype=np.int32)
    test_sum = np.zeros(len(x_te), dtype=np.float64)

    bs = np.arange(1, B + 1)
    oob_mse_curve = np.zeros(B, dtype=np.float64)
    test_mse_curve = np.zeros(B, dtype=np.float64)
    oob_fracs = []

    for b in range(B):
        idx = rng.integers(0, n_train, size=n_train)
        in_bag = np.zeros(n_train, dtype=bool)
        in_bag[idx] = True
        oob_mask = ~in_bag
        oob_fracs.append(float(np.mean(oob_mask)))

        tree = _fit_stump_tree_1d(x_tr[idx], y_tr[idx], max_depth=8, min_leaf=1)
        if np.any(oob_mask):
            oob_sum[oob_mask] += _predict_tree_1d(tree, x_tr[oob_mask])
            oob_cnt[oob_mask] += 1
        test_sum += _predict_tree_1d(tree, x_te)

        valid = oob_cnt > 0
        oob_mse_curve[b] = float(np.mean((oob_sum[valid] / oob_cnt[valid] - y_tr[valid]) ** 2))
        test_mse_curve[b] = float(np.mean((test_sum / (b + 1) - y_te) ** 2))

    bag_pred = test_sum / B
    return {
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_te": x_te,
        "y_te_clean": y_te_clean,
        "single_pred": single_pred,
        "bag_pred": bag_pred,
        "single_test_mse": single_test_mse,
        "final_test_mse": float(test_mse_curve[-1]),
        "final_oob_mse": float(oob_mse_curve[-1]),
        "mean_oob_frac": float(np.mean(oob_fracs)),
        "bs": bs,
        "oob_mse_curve": oob_mse_curve,
        "test_mse_curve": test_mse_curve,
    }


# ---------------------------------------------------------------------------
# 6. LLM Benchmark Evaluation: Paired Bootstrap & Paired Permutation on F1 (N=500)
# ---------------------------------------------------------------------------


def _f1_from_counts(tp, fp, fn):
    denom = 2.0 * tp + fp + fn
    return np.where(denom > 0, (2.0 * tp) / denom, 0.0)


@lru_cache(maxsize=1)
def llm_paired_eval_sim():
    """500-item extraction benchmark comparing Model A vs Model B using macro/micro F1."""
    rng = np.random.default_rng(20260506)
    n = 500
    # Shared item difficulty causes strong positive correlation between A and B
    diff = rng.normal(0.0, 1.0, size=n)
    p_a = 1.0 / (1.0 + np.exp(-(1.30 - 0.85 * diff)))
    p_b = 1.0 / (1.0 + np.exp(-(1.52 - 0.85 * diff)))

    # Binary label y (prevalence ~ 0.42)
    y = (rng.uniform(size=n) < 0.42).astype(np.int32)
    # Correctness correlated across models on same item
    u_shared = rng.uniform(size=n)
    corr_a = (0.65 * u_shared + 0.35 * rng.uniform(size=n)) < p_a
    corr_b = (0.65 * u_shared + 0.35 * rng.uniform(size=n)) < p_b

    pred_a = np.where(corr_a, y, 1 - y)
    pred_b = np.where(corr_b, y, 1 - y)

    tp_a = ((pred_a == 1) & (y == 1)).astype(np.float64)
    fp_a = ((pred_a == 1) & (y == 0)).astype(np.float64)
    fn_a = ((pred_a == 0) & (y == 1)).astype(np.float64)

    tp_b = ((pred_b == 1) & (y == 1)).astype(np.float64)
    fp_b = ((pred_b == 1) & (y == 0)).astype(np.float64)
    fn_b = ((pred_b == 0) & (y == 1)).astype(np.float64)

    f1_a = float(_f1_from_counts(tp_a.sum(), fp_a.sum(), fn_a.sum()))
    f1_b = float(_f1_from_counts(tp_b.sum(), fp_b.sum(), fn_b.sum()))
    obs_delta = f1_b - f1_a

    # Paired Bootstrap (B = 2,000)
    B = 2000
    idx = rng.integers(0, n, size=(B, n))
    boot_f1_a = _f1_from_counts(tp_a[idx].sum(axis=1), fp_a[idx].sum(axis=1), fn_a[idx].sum(axis=1))
    boot_f1_b = _f1_from_counts(tp_b[idx].sum(axis=1), fp_b[idx].sum(axis=1), fn_b[idx].sum(axis=1))
    boot_deltas = boot_f1_b - boot_f1_a
    ci_delta = (float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5)))
    se_paired = float(np.std(boot_deltas, ddof=1))

    # Unpaired Bootstrap for contrast (ignores shared-item correlation)
    idx_u = rng.integers(0, n, size=(B, n))
    boot_f1_b_u = _f1_from_counts(tp_b[idx_u].sum(axis=1), fp_b[idx_u].sum(axis=1), fn_b[idx_u].sum(axis=1))
    se_unpaired = float(np.std(boot_f1_b_u - boot_f1_a, ddof=1))

    # Paired Permutation Test (B = 2,000): randomly swap (A, B) prediction per item
    swaps = rng.integers(0, 2, size=(B, n)).astype(bool)
    tp_1 = np.where(swaps, tp_b, tp_a).sum(axis=1)
    fp_1 = np.where(swaps, fp_b, fp_a).sum(axis=1)
    fn_1 = np.where(swaps, fn_b, fn_a).sum(axis=1)
    tp_2 = np.where(swaps, tp_a, tp_b).sum(axis=1)
    fp_2 = np.where(swaps, fp_a, fp_b).sum(axis=1)
    fn_2 = np.where(swaps, fn_a, fn_b).sum(axis=1)
    perm_deltas = _f1_from_counts(tp_2, fp_2, fn_2) - _f1_from_counts(tp_1, fp_1, fn_1)
    p_perm = float((1 + np.sum(np.abs(perm_deltas) >= abs(obs_delta))) / (B + 1))

    return {
        "n": n,
        "B": B,
        "f1_a": f1_a,
        "f1_b": f1_b,
        "obs_delta": obs_delta,
        "boot_deltas": boot_deltas,
        "ci_delta": ci_delta,
        "se_paired": se_paired,
        "se_unpaired": se_unpaired,
        "perm_deltas": perm_deltas,
        "p_perm": p_perm,
    }


# ---------------------------------------------------------------------------
# 7. Biomarker ROC & Stratified Bootstrap AUC Confidence Band (N=240)
# ---------------------------------------------------------------------------


def _roc_and_auc(scores, labels):
    """Exact ROC curve (FPR, TPR) and Mann-Whitney AUC."""
    order = np.argsort(-scores)
    y_sorted = labels[order]
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


def _delong_se(pos_scores, neg_scores):
    """Exact DeLong (1988) standard error for single-marker AUC."""
    m, n = len(pos_scores), len(neg_scores)
    # Placement matrix psi(X_i, Y_j) = 1 if X_i > Y_j, 0.5 if equal, 0 else
    diff = pos_scores[:, None] - neg_scores[None, :]
    psi = (diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)
    v10 = np.mean(psi, axis=1)
    v01 = np.mean(psi, axis=0)
    s10 = float(np.var(v10, ddof=1))
    s01 = float(np.var(v01, ddof=1))
    return math.sqrt(s10 / m + s01 / n)


@lru_cache(maxsize=1)
def biomarker_roc_bootstrap():
    """240-patient early-detection cohort (100 cases, 140 controls) + B=2,000 stratified bootstrap."""
    rng = np.random.default_rng(20260507)
    n_pos, n_neg = 100, 140
    pos = rng.normal(1.42, 1.05, size=n_pos)
    neg = rng.normal(0.0, 1.00, size=n_neg)

    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(n_pos, dtype=np.int32), np.zeros(n_neg, dtype=np.int32)])
    fpr, tpr, obs_auc = _roc_and_auc(scores, labels)
    delong_se = _delong_se(pos, neg)
    delong_ci = (obs_auc - 1.96 * delong_se, obs_auc + 1.96 * delong_se)

    fpr_grid = np.linspace(0.0, 1.0, 101)
    B = 2000
    boot_aucs = np.zeros(B, dtype=np.float64)
    boot_tprs = np.zeros((B, len(fpr_grid)), dtype=np.float64)

    for b in range(B):
        p_b = pos[rng.integers(0, n_pos, size=n_pos)]
        n_b = neg[rng.integers(0, n_neg, size=n_neg)]
        sc_b = np.concatenate([p_b, n_b])
        lb_b = labels
        f_b, t_b, a_b = _roc_and_auc(sc_b, lb_b)
        boot_aucs[b] = a_b
        boot_tprs[b] = np.interp(fpr_grid, f_b, t_b)

    tpr_lo = np.percentile(boot_tprs, 2.5, axis=0)
    tpr_hi = np.percentile(boot_tprs, 97.5, axis=0)
    auc_ci = (float(np.percentile(boot_aucs, 2.5)), float(np.percentile(boot_aucs, 97.5)))
    boot_se = float(np.std(boot_aucs, ddof=1))

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "B": B,
        "fpr": fpr,
        "tpr": tpr,
        "fpr_grid": fpr_grid,
        "tpr_lo": tpr_lo,
        "tpr_hi": tpr_hi,
        "obs_auc": obs_auc,
        "boot_aucs": boot_aucs,
        "boot_se": boot_se,
        "auc_ci": auc_ci,
        "delong_se": delong_se,
        "delong_ci": delong_ci,
    }


# ---------------------------------------------------------------------------
# 8. Felsenstein (1985) Phylogenetic Tree Bootstrap Support Simulation
# ---------------------------------------------------------------------------


def _upgma_clades(seqs):
    """Build UPGMA rooted tree from aligned integer sequences (5 taxa x L sites) and return internal clades."""
    k, L = seqs.shape
    # Pairwise Hamming distance
    dist = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            d = float(np.mean(seqs[i] != seqs[j]))
            dist[i, j] = dist[j, i] = d

    clusters = [{i} for i in range(k)]
    clades = set()
    active = list(range(k))
    dmat = dist.copy()

    while len(active) > 2:
        best = (float("inf"), -1, -1)
        for ii in range(len(active)):
            for jj in range(ii + 1, len(active)):
                a, b = active[ii], active[jj]
                val = dmat[a, b]
                if val < best[0]:
                    best = (val, ii, jj)
        _, ii, jj = best
        a, b = active[ii], active[jj]
        merged = clusters[a] | clusters[b]
        clades.add(frozenset(merged))

        # Update average distances into slot a
        na, nb = len(clusters[a]), len(clusters[b])
        for c in active:
            if c != a and c != b:
                new_d = (na * dmat[a, c] + nb * dmat[b, c]) / (na + nb)
                dmat[a, c] = dmat[c, a] = new_d
        clusters[a] = merged
        active.pop(jj)
    return clades


@lru_cache(maxsize=1)
def phylo_bootstrap_sim():
    """5-taxon DNA alignment (L=200 sites) with strong clades (A,B), (C,D) and ambiguous deep split."""
    rng = np.random.default_rng(20260508)
    L = 200
    # 0=A, 1=C, 2=G, 3=T
    anc = rng.integers(0, 4, size=L)

    def mutate(seq, rate):
        out = seq.copy()
        flip = rng.uniform(size=L) < rate
        n_flip = int(np.sum(flip))
        if n_flip > 0:
            shift = rng.integers(1, 4, size=n_flip)
            out[flip] = (out[flip] + shift) % 4
        return out

    # Outgroup E splits early; (A,B) has strong synapomorphies, (C,D) has a very short
    # internal branch representing rapid radiation so its bootstrap support is weak (~55%)
    e_seq = mutate(anc, 0.24)
    abcd = mutate(anc, 0.08)
    ab_anc = mutate(abcd, 0.09)
    a_seq = mutate(ab_anc, 0.06)
    b_seq = mutate(ab_anc, 0.06)

    cd_anc = mutate(abcd, 0.012)
    c_seq = mutate(cd_anc, 0.12)
    d_seq = mutate(cd_anc, 0.12)

    seqs = np.vstack([a_seq, b_seq, c_seq, d_seq, e_seq])
    orig_clades = _upgma_clades(seqs)

    B = 1000
    cnt_ab = 0
    cnt_cd = 0
    cnt_abcd = 0
    for _ in range(B):
        cols = rng.integers(0, L, size=L)
        cl = _upgma_clades(seqs[:, cols])
        if frozenset({0, 1}) in cl:
            cnt_ab += 1
        if frozenset({2, 3}) in cl:
            cnt_cd += 1
        if frozenset({0, 1, 2, 3}) in cl:
            cnt_abcd += 1

    return {
        "seqs": seqs,
        "L": L,
        "B": B,
        "orig_clades": orig_clades,
        "support_ab": 100.0 * cnt_ab / B,
        "support_cd": 100.0 * cnt_cd / B,
        "support_abcd": 100.0 * cnt_abcd / B,
    }


def main():
    d = darwin_permutation_exact()
    print(f"[1] Darwin (1876) / Fisher (1935): n={d['n']}, sum={d['obs_sum']:.0f}, mean={d['obs_mean']:.2f} (1/8 in)")
    print(f"    Exact 2^15={d['n_total']}: two-sided extreme={d['n_ge_two_sided']} => p={d['p_two_sided']:.4f}; one-sided={d['n_ge_one_sided']} => p={d['p_one_sided']:.4f}; t={d['t_stat']:.3f}")

    e = ecdf_plug_in_demo()
    print(f"[2] 36.8% OOB: e^-1={e['inv_e']:.4f}, 1-e^-1={1-e['inv_e']:.4f}; toy n=10 counts={e['counts_10'].tolist()} (OOB={e['n_oob_10']}/10)")

    s = skewed_median_bootstrap()
    print(f"[3] Skewed Median (n={s['n']}, B={s['B']}): true={s['true_median']:.2f}, obs_med={s['obs_med']:.2f}, obs_mean={s['obs_mean']:.2f}, SE_boot={s['se_boot']:.2f}")
    print(f"    95% Percentile CI=({s['ci_pct'][0]:.2f}, {s['ci_pct'][1]:.2f}); Normal CI=({s['ci_norm'][0]:.2f}, {s['ci_norm'][1]:.2f})")

    u = uniform_max_failure()
    print(f"[4] Uniform(0,{u['theta']:.0f}) Max Failure (n={u['n']}): obs_max={u['x_max']:.3f}, boot hit max={u['hit_rate']*100:.1f}% (theory {u['theo_hit']*100:.1f}%)")

    b = bagging_oob_simulation()
    print(f"[5] Bagging & OOB (n=80, B=80): Single Tree Test MSE={b['single_test_mse']:.3f} -> Bagged Test MSE={b['final_test_mse']:.3f}, OOB MSE={b['final_oob_mse']:.3f}, avg OOB={b['mean_oob_frac']*100:.1f}%")

    l = llm_paired_eval_sim()
    print(f"[6] LLM Paired Eval (N={l['n']}, B={l['B']}): F1_A={l['f1_a']*100:.2f}%, F1_B={l['f1_b']*100:.2f}%, delta=+{l['obs_delta']*100:.2f}pp")
    print(f"    Paired 95% CI=({l['ci_delta'][0]*100:+.2f}pp, {l['ci_delta'][1]*100:+.2f}pp), SE_paired={l['se_paired']*100:.2f}pp vs SE_unpaired={l['se_unpaired']*100:.2f}pp, p_perm={l['p_perm']:.4f}")

    r = biomarker_roc_bootstrap()
    print(f"[7] Biomarker ROC (n={r['n_pos']}+{r['n_neg']}, B={r['B']}): AUC={r['obs_auc']:.3f}, Boot SE={r['boot_se']:.3f}, Boot 95% CI=({r['auc_ci'][0]:.3f}, {r['auc_ci'][1]:.3f})")
    print(f"    DeLong SE={r['delong_se']:.3f}, DeLong 95% CI=({r['delong_ci'][0]:.3f}, {r['delong_ci'][1]:.3f})")

    p = phylo_bootstrap_sim()
    print(f"[8] Phylo Bootstrap (L={p['L']}, B={p['B']}): (A,B)={p['support_ab']:.1f}%, (C,D)={p['support_cd']:.1f}%, (A,B,C,D)={p['support_abcd']:.1f}%")


if __name__ == "__main__":
    main()
