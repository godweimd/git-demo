"""Deterministic simulations and numerical verification for S4E03:
PCA, SVD, and the Secret of the Low-Rank World.

Generates `work/sim_data.json` containing all verified datasets, SVD spectra,
rank-k reconstructions, LoRA fine-tuning benchmark & simulation numbers, and
single-cell RNA-seq Marchenko-Pastur / ALRA / gene-module metrics.

Usage (from repository root):
    python -m episodes.S4E03_pca_svd_low_rank.sim_check
"""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "work" / "sim_data.json"


def sim_pearson_2d():
    """2D correlated biological measurement cloud (illustrative)
    comparing OLS vertical fit vs Pearson 1901 orthogonal (PCA) fit."""
    rng = np.random.default_rng(20264301)
    n = 48
    theta = math.radians(42.0)
    u1 = np.array([math.cos(theta), math.sin(theta)])
    u2 = np.array([-math.sin(theta), math.cos(theta)])
    z1 = rng.normal(0.0, 2.25, size=n)
    z2 = rng.normal(0.0, 0.92, size=n)
    X = np.outer(z1, u1) + np.outer(z2, u2)
    X -= X.mean(axis=0, keepdims=True)

    # Covariance eigendecomposition
    S = (X.T @ X) / n
    evals, evecs = np.linalg.eigh(S)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    v1 = evecs[:, 0]
    if v1[0] < 0:
        v1 = -v1
    v2 = evecs[:, 1]
    if v2[1] < 0:
        v2 = -v2

    # OLS y on x
    x, y = X[:, 0], X[:, 1]
    ols_slope = float(np.dot(x, y) / np.dot(x, x))
    pca_slope = float(v1[1] / v1[0])

    # Residuals
    ols_vert_mse = float(np.mean((y - ols_slope * x) ** 2))
    ols_u = np.array([1.0, ols_slope]) / math.hypot(1.0, ols_slope)
    ols_orth_mse = float(np.mean(np.sum((X - np.outer(X @ ols_u, ols_u)) ** 2, axis=1)))
    pca_orth_mse = float(np.mean(np.sum((X - np.outer(X @ v1, v1)) ** 2, axis=1)))

    # Pythagorean decomposition check: total energy == projected var + residual mse
    total_energy = float(np.mean(np.sum(X ** 2, axis=1)))
    proj_var_v1 = float(np.mean((X @ v1) ** 2))
    assert abs(total_energy - (proj_var_v1 + pca_orth_mse)) < 1e-10
    assert abs(proj_var_v1 - evals[0]) < 1e-10
    assert abs(pca_orth_mse - evals[1]) < 1e-10

    angles_deg = list(range(0, 181, 3))
    sweep_var = []
    sweep_res = []
    for deg in angles_deg:
        rad = math.radians(deg)
        u = np.array([math.cos(rad), math.sin(rad)])
        pv = float(np.mean((X @ u) ** 2))
        sweep_var.append(round(pv, 4))
        sweep_res.append(round(total_energy - pv, 4))

    return {
        "points": [[round(float(px), 4), round(float(py), 4)] for px, py in X],
        "v1": [round(float(v1[0]), 5), round(float(v1[1]), 5)],
        "v2": [round(float(v2[0]), 5), round(float(v2[1]), 5)],
        "lambda1": round(float(evals[0]), 4),
        "lambda2": round(float(evals[1]), 4),
        "var_ratio_1": round(float(evals[0] / (evals[0] + evals[1])), 4),
        "total_energy": round(total_energy, 4),
        "ols_slope": round(ols_slope, 4),
        "pca_slope": round(pca_slope, 4),
        "ols_vert_mse": round(ols_vert_mse, 4),
        "ols_orth_mse": round(ols_orth_mse, 4),
        "pca_orth_mse": round(pca_orth_mse, 4),
        "angles_deg": angles_deg,
        "sweep_var": sweep_var,
        "sweep_res": sweep_res,
    }


def sim_svd_2x2_geometry():
    """Clean 2x2 matrix for the visual SVD Rotate -> Stretch -> Rotate dance."""
    A = np.array([[2.15, 0.95], [0.55, 1.35]], dtype=float)
    U, s, Vt = np.linalg.svd(A)
    if np.linalg.det(U) < 0:
        U[:, 1] *= -1
        Vt[1, :] *= -1
    if np.linalg.det(Vt) < 0:
        U[:, 1] *= -1
        Vt[1, :] *= -1
    return {
        "A": A.round(4).tolist(),
        "U": U.round(5).tolist(),
        "sigma": s.round(4).tolist(),
        "Vt": Vt.round(5).tolist(),
    }


def sim_low_rank_image():
    """Create a crisp 72x72 multi-structure visual matrix (centered around 0 for true
    singular-value energy accounting, displayed via normalized intensity) showing
    dramatic low-rank compression from rank 1 -> 3 -> 6 -> 12."""
    rng = np.random.default_rng(20264302)
    h, w = 72, 72
    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx - w * 0.5) / (w * 0.44)
    ny = (yy - h * 0.5) / (h * 0.44)
    r = np.sqrt(nx ** 2 + ny ** 2)

    # Rich geometric interference pattern (rings + diagonal ridges + spiral lobe + center core)
    sig = (
        1.10 * np.exp(-((r - 0.62) ** 2) / 0.022)
        + 0.95 * np.exp(-(nx ** 2 + ny ** 2) / 0.055)
        + 0.72 * np.cos(3.4 * nx + 2.7 * ny) * np.exp(-0.55 * r ** 2)
        + 0.58 * np.sin(4.2 * nx - 3.6 * ny) * np.exp(-0.65 * r ** 2)
        + 0.48 * np.exp(-((nx - 0.55) ** 2 + (ny + 0.52) ** 2) / 0.035)
        - 0.48 * np.exp(-((nx + 0.55) ** 2 + (ny - 0.52) ** 2) / 0.035)
    )
    # Center to zero-mean so rank-1 doesn't merely reflect a constant brightness offset
    sig = sig - sig.mean()
    sig = sig / np.max(np.abs(sig))
    mat = sig + rng.normal(0.0, 0.045, size=(h, w))

    U, s, Vt = np.linalg.svd(mat, full_matrices=False)
    total_frob2 = float(np.sum(s ** 2))

    # Map matrix values to [0, 1] for visualization using fixed symmetric bounds [-1, 1]
    def _to_vis(M):
        return np.clip((M + 1.0) * 0.5, 0.0, 1.0).round(3).tolist()

    ranks = [1, 3, 6, 12]
    recons = {}
    stats = {}
    for k in ranks:
        Xk = (U[:, :k] * s[:k]) @ Vt[:k, :]
        err_frob = float(np.linalg.norm(mat - Xk, "fro"))
        err_spec = float(np.linalg.norm(mat - Xk, 2))
        theo_frob = float(math.sqrt(np.sum(s[k:] ** 2)))
        theo_spec = float(s[k])
        assert abs(err_frob - theo_frob) < 1e-8
        assert abs(err_spec - theo_spec) < 1e-8
        energy = float(np.sum(s[:k] ** 2) / total_frob2)
        storage_ratio = float((k * (h + w + 1)) / (h * w))
        recons[str(k)] = _to_vis(Xk)
        stats[str(k)] = {
            "energy_pct": round(energy * 100.0, 1),
            "storage_pct": round(storage_ratio * 100.0, 1),
            "frob_err": round(err_frob, 3),
            "spec_err": round(err_spec, 3),
        }

    cum_energy = (np.cumsum(s ** 2) / total_frob2 * 100.0).round(2).tolist()
    return {
        "size": [h, w],
        "original": _to_vis(mat),
        "singular_values": s[:24].round(4).tolist(),
        "cum_energy_pct": cum_energy[:24],
        "recons": recons,
        "stats": stats,
    }


def sim_lora_adaptation():
    """Deterministic teacher-student linear adaptation simulation showing why
    low-rank LoRA updates (dW = B @ A) match or beat full fine-tuning under
    limited downstream samples, plus published GPT-3 175B metrics (Hu et al., ICLR 2022)."""
    rng = np.random.default_rng(20264303)
    d = 64
    true_rank = 4
    n_train = 180
    n_test = 600

    W0 = rng.normal(0.0, 1.0 / math.sqrt(d), size=(d, d))
    B_true = rng.normal(0.0, 0.55, size=(d, true_rank))
    A_true = rng.normal(0.0, 0.55, size=(true_rank, d)) / math.sqrt(true_rank)
    tail = rng.normal(0.0, 0.012, size=(d, d))
    dW_true = B_true @ A_true + tail
    W_star = W0 + dW_true

    X_tr = rng.normal(0.0, 1.0, size=(n_train, d))
    X_te = rng.normal(0.0, 1.0, size=(n_test, d))
    noise_tr = rng.normal(0.0, 0.42, size=(n_train, d))
    Y_tr = X_tr @ W_star.T + noise_tr
    Y_te = X_te @ W_star.T

    R_tr = Y_tr - X_tr @ W0.T
    R_te = Y_te - X_te @ W0.T

    dW_ols_T = np.linalg.lstsq(X_tr, R_tr, rcond=None)[0]
    Y_hat_ols = X_tr @ dW_ols_T
    _, _, Vt_y = np.linalg.svd(Y_hat_ols, full_matrices=False)

    zero_shot_mse = float(np.mean(R_te ** 2))

    ranks = [1, 2, 4, 8, 16, 32, 64]
    rank_results = []
    for r in ranks:
        if r == d:
            dW_r_T = dW_ols_T
            params = d * d
        else:
            P_r = Vt_y[:r, :].T @ Vt_y[:r, :]
            dW_r_T = dW_ols_T @ P_r
            params = 2 * d * r
        train_mse = float(np.mean((R_tr - X_tr @ dW_r_T) ** 2))
        test_mse = float(np.mean((R_te - X_te @ dW_r_T) ** 2))
        rank_results.append({
            "rank": r,
            "params": params,
            "param_pct": round(params / (d * d) * 100.0, 1),
            "train_mse": round(train_mse, 4),
            "test_mse": round(test_mse, 4),
        })

    s_true = np.linalg.svd(dW_true, compute_uv=False)
    s_ols = np.linalg.svd(dW_ols_T.T, compute_uv=False)

    gpt3_table4 = [
        {"method": "全量微调 (Full FT)", "params_m": 175255.8, "pct": 100.0, "wikisql": 73.8, "mnli": 89.5, "samsum_r1": 52.0},
        {"method": "AdapterH (Large)", "params_m": 40.1, "pct": 0.0229, "wikisql": 73.2, "mnli": 91.5, "samsum_r1": 53.2},
        {"method": "LoRA (37.7M)", "params_m": 37.7, "pct": 0.0215, "wikisql": 74.0, "mnli": 91.6, "samsum_r1": 53.4},
        {"method": "LoRA (4.7M)", "params_m": 4.7, "pct": 0.0027, "wikisql": 73.4, "mnli": 91.7, "samsum_r1": 53.8},
    ]

    return {
        "d": d,
        "true_rank": true_rank,
        "n_train": n_train,
        "zero_shot_mse": round(zero_shot_mse, 4),
        "rank_results": rank_results,
        "s_true_top12": s_true[:12].round(4).tolist(),
        "s_ols_top12": s_ols[:12].round(4).tolist(),
        "gpt3_table4": gpt3_table4,
    }


def gavish_donoho_omega(beta: float) -> float:
    """Optimal hard threshold coefficient omega(beta) for unknown noise level
    (Gavish & Donoho, 2014, IEEE Trans. Inf. Theory, Eq. (4)):
        tau* = omega(beta) * y_med,  beta = m / n <= 1.
    """
    return 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43


def sim_scrna_svd_alra():
    """Deterministic scRNA-seq matrix denoising:
    1) Marchenko-Pastur noise bulk & Gavish-Donoho optimal hard threshold (exact 4-spike recovery)
    2) ALRA zero-preserving low-rank imputation (Linderman et al., 2022, Nature Communications)
    3) Gene co-expression modules from SVD right singular vectors V.
    """
    rng = np.random.default_rng(20264304)
    n_cells = 400
    n_genes = 800
    beta = n_cells / n_genes  # 0.5

    # 4 immune cell states (100 cells each) + 1 shared housekeeping program (rank = 5)
    labels = np.repeat(np.arange(4), n_cells // 4)
    cell_names = ["CD8+ T", "B 细胞", "单核细胞", "NK 细胞"]

    # 4 specific immune gene co-expression modules (each 90 genes) + 90 housekeeping genes + 350 silent genes
    W_cell = np.zeros((n_cells, 5))
    W_cell[labels == 0, 0] = rng.uniform(1.6, 2.4, size=100)
    W_cell[labels == 0, 1] = rng.uniform(1.1, 1.8, size=100)
    W_cell[labels == 3, 1] = rng.uniform(1.5, 2.3, size=100)
    W_cell[labels == 1, 2] = rng.uniform(1.6, 2.4, size=100)
    W_cell[labels == 2, 3] = rng.uniform(1.6, 2.4, size=100)
    # Program 4: Cross-lineage cell-cycle / proliferation module (~45% of cells across all 4 types)
    prolif = rng.random(size=n_cells) < 0.45
    W_cell[prolif, 4] = rng.uniform(1.5, 2.3, size=int(prolif.sum()))

    H_gene = np.zeros((5, n_genes))
    H_gene[0, 0:90] = rng.uniform(0.95, 1.45, size=90)
    H_gene[1, 90:180] = rng.uniform(0.95, 1.45, size=90)
    H_gene[2, 180:270] = rng.uniform(0.95, 1.45, size=90)
    H_gene[3, 270:360] = rng.uniform(0.95, 1.45, size=90)
    H_gene[4, 360:450] = rng.uniform(0.85, 1.35, size=90)

    X_true = W_cell @ H_gene  # exact rank-5 biological signal with exact biological zeros
    bio_pos_mask = X_true > 0.0

    # --- Part A: Exact Spiked Matrix Model (Marchenko-Pastur + Gavish-Donoho) ---
    sigma_n = 0.35
    Z_noise = rng.normal(0.0, sigma_n, size=X_true.shape)
    X_mp = 0.45 * X_true + Z_noise
    U_mp, s_mp, Vt_mp = np.linalg.svd(X_mp, full_matrices=False)

    mp_edge = sigma_n * (math.sqrt(n_cells) + math.sqrt(n_genes))
    mp_lower = sigma_n * (math.sqrt(n_genes) - math.sqrt(n_cells))
    omega = gavish_donoho_omega(beta)
    s_med = float(np.median(s_mp))
    gd_thresh = omega * s_med
    n_spikes = int(np.sum(s_mp > gd_thresh))
    assert n_spikes == 5, f"Expected 5 spikes, got {n_spikes}"

    # RMSE before vs after Gavish-Donoho rank-5 SVD denoising
    X_sig_mp = 0.45 * X_true
    X_mp_den = (U_mp[:, :n_spikes] * s_mp[:n_spikes]) @ Vt_mp[:n_spikes, :]
    mp_rmse_raw = float(np.sqrt(np.mean((X_mp - X_sig_mp) ** 2)))
    mp_rmse_den = float(np.sqrt(np.mean((X_mp_den - X_sig_mp) ** 2)))

    bulk_s = s_mp[n_spikes:]
    hist_counts, hist_edges = np.histogram(bulk_s, bins=24, range=(0.0, mp_edge * 1.15), density=True)
    hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])

    s_grid = np.linspace(mp_lower + 0.08, mp_edge - 0.08, 120)
    lam_grid = (s_grid ** 2) / n_genes
    lam_p = (sigma_n ** 2) * ((1.0 + math.sqrt(beta)) ** 2)
    lam_m = (sigma_n ** 2) * ((1.0 - math.sqrt(beta)) ** 2)
    rho_lam = np.sqrt(np.maximum(0.0, (lam_p - lam_grid) * (lam_grid - lam_m))) / (
        2.0 * math.pi * beta * (sigma_n ** 2) * lam_grid
    )
    rho_s = rho_lam * (2.0 * s_grid / n_genes)

    # --- Part B: ALRA Zero-Preserving Imputation under 65% Technical Dropout ---
    # True biological zeros remain 0 in observed counts; expressed entries experience 65% dropout + capture jitter.
    dropout_prob = 0.65
    keep_mask = rng.random(size=X_true.shape) > dropout_prob
    expr_noisy = np.maximum(0.15, X_true + rng.normal(0.0, 0.25, size=X_true.shape))
    X_alra_in = np.where(bio_pos_mask & keep_mask, expr_noisy, 0.0)

    # Evaluate on the 450 active genes (360 lineage markers + 90 housekeeping genes)
    M_true = X_true[:, :450]
    M_in = X_alra_in[:, :450]
    m_bio_zero = M_true == 0.0
    m_bio_pos = M_true > 0.0
    m_dropped = m_bio_pos & (~keep_mask[:, :450])

    U_a, s_a, Vt_a = np.linalg.svd(M_in, full_matrices=False)
    # Standard rank-5 SVD approximation (coupled via shared housekeeping -> ripples appear on ALL bio zeros!)
    M_svd = (U_a[:, :5] * s_a[:5]) @ Vt_a[:5, :]

    # ALRA: per-gene adaptive threshold at abs(0.001 quantile) of negative tail
    M_alra = M_svd.copy()
    gene_thresholds = np.abs(np.quantile(M_svd, 0.001, axis=0))
    for j in range(450):
        tau = gene_thresholds[j]
        col = M_alra[:, j]
        col[col <= tau] = 0.0
        obs_nz = M_in[:, j] > 0
        imp_nz = col > 0
        if np.sum(obs_nz) > 5 and np.sum(imp_nz) > 5:
            m_obs, sd_obs = M_in[obs_nz, j].mean(), M_in[obs_nz, j].std()
            m_imp, sd_imp = col[imp_nz].mean(), col[imp_nz].std()
            if sd_imp > 1e-6:
                col[imp_nz] = np.maximum(0.0, (col[imp_nz] - m_imp) * (sd_obs / sd_imp) + m_obs)
        M_alra[:, j] = col

    svd_bio_zero_pct = float(np.mean(np.abs(M_svd[m_bio_zero]) < 1e-4) * 100.0)
    alra_bio_zero_pct = float(np.mean(M_alra[m_bio_zero] == 0.0) * 100.0)
    alra_dropout_rec_pct = float(np.mean(M_alra[m_dropped] > 0.0) * 100.0)

    def _corr(A, B):
        return float(np.corrcoef(A.ravel(), B.ravel())[0, 1])

    corr_raw = _corr(M_in, M_true)
    corr_svd = _corr(M_svd, M_true)
    corr_alra = _corr(M_alra, M_true)

    # Example T-cell marker gene (gene 12) SVD distribution on biological zeros vs expressed cells
    g_ex = 12
    svd_bio_zeros_ex = M_svd[labels != 0, g_ex]
    svd_expr_ex = M_svd[labels == 0, g_ex]
    alra_tau_ex = float(gene_thresholds[g_ex])

    # 2D PCA cell embedding from denoised X_mp
    Xc_mp = X_mp - X_mp.mean(axis=0, keepdims=True)
    U_c, s_c, _ = np.linalg.svd(Xc_mp, full_matrices=False)
    coords_pc = U_c[:, :2] * s_c[:2]
    sub_idx = np.concatenate([np.arange(c * 100, c * 100 + 36) for c in range(4)])

    # Gene co-expression module loadings (top 4 non-DC right singular vectors on 4 immune gene blocks)
    Mc_in = M_in[:, :360] - M_in[:, :360].mean(axis=0, keepdims=True)
    _, _, Vt_mod = np.linalg.svd(Mc_in, full_matrices=False)
    V_top4 = Vt_mod[:4, :360].copy()
    block_loadings = np.zeros((4, 4))
    for k in range(4):
        row = V_top4[k]
        bmeans = [float(np.mean(row[b * 90:(b + 1) * 90])) for b in range(4)]
        if abs(min(bmeans)) > abs(max(bmeans)):
            row = -row
            V_top4[k] = row
        for b in range(4):
            block_loadings[k, b] = float(np.mean(row[b * 90:(b + 1) * 90]))

    # Downsampled 24x32 heatmap patch (6 cells/type x 8 genes/module)
    cell_sel = np.concatenate([np.arange(c * 100, c * 100 + 6) for c in range(4)])
    gene_sel = np.concatenate([np.arange(b * 90, b * 90 + 8) for b in range(4)])
    vmax = float(M_true.max())
    hm_raw = np.clip(M_in[np.ix_(cell_sel, gene_sel)] / vmax, 0.0, 1.0).round(3).tolist()
    hm_alra = np.clip(M_alra[np.ix_(cell_sel, gene_sel)] / vmax, 0.0, 1.0).round(3).tolist()

    return {
        "n_cells": n_cells,
        "n_genes": n_genes,
        "beta": beta,
        "sigma_noise": sigma_n,
        "dropout_pct": int(dropout_prob * 100),
        "mp_lower": round(mp_lower, 3),
        "mp_edge": round(mp_edge, 3),
        "gd_omega": round(omega, 3),
        "s_median": round(s_med, 3),
        "gd_threshold": round(gd_thresh, 3),
        "n_spikes_detected": n_spikes,
        "mp_rmse_raw": round(mp_rmse_raw, 4),
        "mp_rmse_den": round(mp_rmse_den, 4),
        "mp_rmse_drop_pct": round((1.0 - mp_rmse_den / mp_rmse_raw) * 100.0, 1),
        "top_10_singular": s_mp[:10].round(3).tolist(),
        "hist_centers": hist_centers.round(3).tolist(),
        "hist_counts": hist_counts.round(4).tolist(),
        "mp_curve_s": s_grid.round(3).tolist(),
        "mp_curve_pdf": rho_s.round(4).tolist(),
        "alra_metrics": {
            "svd_bio_zero_pct": round(svd_bio_zero_pct, 1),
            "alra_bio_zero_pct": round(alra_bio_zero_pct, 1),
            "alra_dropout_rec_pct": round(alra_dropout_rec_pct, 1),
            "corr_raw": round(corr_raw, 3),
            "corr_svd": round(corr_svd, 3),
            "corr_alra": round(corr_alra, 3),
            "example_tau": round(alra_tau_ex, 3),
            "svd_zero_vals": np.sort(svd_bio_zeros_ex)[::5].round(3).tolist(),
            "svd_expr_vals": np.sort(svd_expr_ex)[::2].round(3).tolist(),
        },
        "cell_names": cell_names,
        "pc_points": [
            [round(float(coords_pc[i, 0]), 3), round(float(coords_pc[i, 1]), 3), int(labels[i])]
            for i in sub_idx
        ],
        "block_loadings": block_loadings.round(4).tolist(),
        "hm_raw": hm_raw,
        "hm_alra": hm_alra,
    }


def main():
    data = {
        "pearson_2d": sim_pearson_2d(),
        "svd_2x2": sim_svd_2x2_geometry(),
        "low_rank_image": sim_low_rank_image(),
        "lora": sim_lora_adaptation(),
        "scrna": sim_scrna_svd_alra(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    p2 = data["pearson_2d"]
    print(f"[Pearson 2D] lambda1={p2['lambda1']}, lambda2={p2['lambda2']}, "
          f"var1={p2['var_ratio_1']*100:.1f}%, ols_slope={p2['ols_slope']} vs pca_slope={p2['pca_slope']}, "
          f"PCA orth MSE={p2['pca_orth_mse']} vs OLS orth MSE={p2['ols_orth_mse']}")

    img = data["low_rank_image"]
    for k, st in img["stats"].items():
        print(f"[Image Rank {k:>2}] energy={st['energy_pct']:5.1f}%, storage={st['storage_pct']:5.1f}%, "
              f"frob_err={st['frob_err']}, spec_err={st['spec_err']}")

    lr = data["lora"]
    print(f"[LoRA Sim d={lr['d']}, r*={lr['true_rank']}, n={lr['n_train']}] zero_shot_mse={lr['zero_shot_mse']}")
    for row in lr["rank_results"]:
        print(f"  rank={row['rank']:>2} ({row['param_pct']:5.1f}% params): "
              f"train_mse={row['train_mse']:.4f}, test_mse={row['test_mse']:.4f}")

    sc = data["scrna"]
    am = sc["alra_metrics"]
    print(f"[scRNA MP/GD] spikes={sc['n_spikes_detected']}, top6={sc['top_10_singular'][:6]}, "
          f"MP_edge={sc['mp_edge']}, GD_thresh={sc['gd_threshold']} (omega={sc['gd_omega']}), "
          f"RMSE: {sc['mp_rmse_raw']} -> {sc['mp_rmse_den']} (-{sc['mp_rmse_drop_pct']}%)")
    print(f"[scRNA ALRA] bio_zero_preserved: SVD={am['svd_bio_zero_pct']}% -> ALRA={am['alra_bio_zero_pct']}%; "
          f"dropout_recovered={am['alra_dropout_rec_pct']}%; corr: raw={am['corr_raw']} -> SVD={am['corr_svd']} -> ALRA={am['corr_alra']}")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
