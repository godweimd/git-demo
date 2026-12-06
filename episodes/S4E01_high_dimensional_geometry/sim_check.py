"""Deterministic mathematical verification & simulation data for S4E01.

Generates `work/sim_data.json` used directly by the animation renderers so that
every curve, histogram, percentile, and accuracy metric shown on screen is
reproducible and mathematically exact.

Usage (from repository root):
    python -m episodes.S4E01_high_dimensional_geometry.sim_check
"""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "work" / "sim_data.json"


def compute_orange_peel():
    """Volume fraction of core (1 - eps)^d and peel 1 - (1 - eps)^d for eps = 0.01."""
    eps = 0.01
    dims_curve = [int(d) for d in np.unique(np.round(np.geomspace(1, 1000, 120)))]
    curve = [
        {
            "d": d,
            "core_frac": float((1.0 - eps) ** d),
            "peel_frac": float(1.0 - (1.0 - eps) ** d),
        }
        for d in dims_curve
    ]
    milestones = {}
    for d in (2, 3, 10, 50, 100, 300, 500, 1000):
        core = float((1.0 - eps) ** d)
        milestones[str(d)] = {
            "d": d,
            "core_frac": core,
            "peel_frac": float(1.0 - core),
        }
    return {"eps": eps, "milestones": milestones, "curve": curve}


def compute_sphere_cube_and_corner():
    """Unit hypersphere volume V_d(1), ratio to [-1,1]^d cube, and corner-ball center sphere radius."""
    table = []
    for d in range(1, 26):
        log_vd = (d / 2.0) * math.log(math.pi) - math.lgamma(d / 2.0 + 1.0)
        vd = math.exp(log_vd)
        cube_vol = 2.0 ** d
        ratio = vd / cube_vol
        # 2^d corner balls of radius 1 centered at (+-1, ..., +-1) inside outer cube [-2, 2]^d (half-side = 2)
        center_radius = math.sqrt(d) - 1.0
        table.append(
            {
                "d": d,
                "unit_ball_vol": vd,
                "cube_ratio": ratio,
                "center_radius": center_radius,
                "protrudes_box": center_radius > 2.0,
            }
        )
    peak = max(table, key=lambda r: r["unit_ball_vol"])
    return {
        "peak_dim": peak["d"],
        "peak_vol": peak["unit_ball_vol"],
        "outer_half_side": 2.0,
        "table": table,
    }


def compute_gaussian_soap_bubble():
    """Exact radial density of ||x|| / sqrt(d) for x ~ N(0, I_d), plus Monte Carlo check."""
    rng = np.random.default_rng(20260401)
    u_grid = np.linspace(0.02, 2.2, 220)  # u = r / sqrt(d)
    densities = {}
    summary = {}
    for d in (2, 10, 100, 1000):
        # r = u * sqrt(d), log f(u) = (d-1) log(u) - d/2 * u^2 + const
        log_p = (d - 1.0) * np.log(u_grid) - 0.5 * d * (u_grid ** 2)
        log_p -= np.max(log_p)
        p = np.exp(log_p)
        # Normalize area to 1 on grid for plotting comparison
        area = float(np.trapezoid(p, u_grid))
        p_norm = p / area
        densities[str(d)] = [float(v) for v in p_norm]

        # Monte Carlo sample norms (chi distribution)
        chi2 = rng.chisquare(df=d, size=4000)
        radii = np.sqrt(chi2)
        u_vals = radii / math.sqrt(d)
        within_band = float(np.mean(np.abs(radii - math.sqrt(d)) <= math.sqrt(2.0)))
        within_10pct = float(np.mean(np.abs(u_vals - 1.0) <= 0.10))
        summary[str(d)] = {
            "sqrt_d": math.sqrt(d),
            "mean_r": float(np.mean(radii)),
            "std_r": float(np.std(radii)),
            "rel_std_r2": math.sqrt(2.0 / d),
            "within_sqrt2_band": within_band,
            "within_10pct_shell": within_10pct,
        }
    return {"u_grid": [float(v) for v in u_grid], "densities": densities, "summary": summary}


def compute_distance_collapse():
    """Pairwise Euclidean distance concentration for N=400 standard Gaussian points across dimensions."""
    rng = np.random.default_rng(20260402)
    n_pts = 400
    dims = [2, 5, 10, 30, 100, 300, 1000, 3000]
    records = []
    hist_bins = np.linspace(0.2, 2.0, 55)  # normalized distance D / sqrt(2d)
    hist_centers = 0.5 * (hist_bins[:-1] + hist_bins[1:])
    histograms = {}

    for d in dims:
        X = rng.standard_normal((n_pts, d))
        # Exact pairwise squared distances via Gram matrix
        sq = np.sum(X * X, axis=1)
        D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0)
        D = np.sqrt(D2)
        np.fill_diagonal(D, np.nan)
        d_min_per = np.nanmin(D, axis=1)
        d_max_per = np.nanmax(D, axis=1)
        contrast = float(np.mean((d_max_per - d_min_per) / d_min_per))
        ratio_max_min = float(np.mean(d_max_per / d_min_per))

        iu = np.triu_indices(n_pts, k=1)
        pair_norm = D[iu] / math.sqrt(2.0 * d)
        records.append(
            {
                "d": d,
                "mean_ratio_max_min": ratio_max_min,
                "relative_contrast": contrast,
                "pair_norm_std": float(np.std(pair_norm)),
                "p05_norm": float(np.percentile(pair_norm, 5)),
                "p95_norm": float(np.percentile(pair_norm, 95)),
            }
        )
        if d in (2, 30, 1000):
            counts, _ = np.histogram(pair_norm, bins=hist_bins, density=True)
            histograms[str(d)] = [float(v) for v in counts]

    return {
        "n_pts": n_pts,
        "records": records,
        "hist_centers": [float(v) for v in hist_centers],
        "histograms": histograms,
    }


def compute_almost_orthogonal():
    """Angle distribution of random unit vectors on S^{d-1} & exponential capacity."""
    rng = np.random.default_rng(20260403)
    angle_grid = np.linspace(0.0, 180.0, 181)
    theta_rad = np.deg2rad(angle_grid)
    sin_t = np.sin(theta_rad)
    angle_pdfs = {}
    stats = {}

    for d in (3, 30, 300, 4096):
        # Exact pdf of angle theta in [0, pi] between random unit vectors in R^d is proportional to sin(theta)^(d-2)
        power = d - 2
        with np.errstate(divide="ignore"):
            log_pdf = power * np.log(np.maximum(sin_t, 1e-300))
        log_pdf -= np.max(log_pdf)
        pdf = np.exp(log_pdf)
        pdf /= float(np.trapezoid(pdf, angle_grid))
        angle_pdfs[str(d)] = [float(v) for v in pdf]

        # Empirical check using 20,000 random unit vector inner products (v1 coordinate by rotational symmetry)
        # v1 ~ Beta((d-1)/2, (d-1)/2) shifted to [-1, 1]
        z = rng.beta(0.5 * (d - 1), 0.5 * (d - 1), size=30000)
        cos_vals = 2.0 * z - 1.0
        deg_vals = np.rad2deg(np.arccos(np.clip(cos_vals, -1.0, 1.0)))
        stats[str(d)] = {
            "theoretical_cos_sd": 1.0 / math.sqrt(d),
            "empirical_cos_sd": float(np.std(cos_vals)),
            "angle_sd_deg": float(np.std(deg_vals)),
            "frac_within_5deg": float(np.mean(np.abs(deg_vals - 90.0) <= 5.0)),
            "frac_within_10deg": float(np.mean(np.abs(deg_vals - 90.0) <= 10.0)),
        }

    # Capacity benchmark: how many pairwise eps-almost-orthogonal vectors via union bound M ~ exp(d * eps^2 / 4)
    # Using strict spherical cap bound P(|<u,v>| >= eps) <= 2 exp(-d eps^2 / 2) => M >= floor(exp(d eps^2 / 4))
    eps_tol = math.cos(math.radians(80.0))  # +/- 10 deg => |cos| <= 0.17365
    capacity_rows = []
    for d in (3, 10, 50, 200, 512, 1024, 4096):
        log10_m = (d * (eps_tol ** 2) / 4.0) / math.log(10.0)
        capacity_rows.append(
            {
                "d": d,
                "strict_orthogonal": d,
                "almost_orthogonal_log10": float(log10_m),
            }
        )

    # Empirical test in d=4096: draw 2,000 random unit vectors (1,999,000 pairs)
    U = rng.standard_normal((2000, 4096))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    G = np.abs(U @ U.T)
    np.fill_diagonal(G, 0.0)
    iu = np.triu_indices(2000, k=1)
    off = G[iu]
    emp_4096 = {
        "n_vectors": 2000,
        "n_pairs": int(len(off)),
        "mean_abs_cos": float(np.mean(off)),
        "p99_abs_cos": float(np.percentile(off, 99)),
        "max_abs_cos": float(np.max(off)),
        "max_angle_dev_deg": float(90.0 - math.degrees(math.acos(float(np.max(off))))),
    }

    return {
        "angle_grid": [float(v) for v in angle_grid],
        "angle_pdfs": angle_pdfs,
        "stats": stats,
        "eps_10deg": eps_tol,
        "capacity_rows": capacity_rows,
        "emp_4096": emp_4096,
    }


def compute_jl_experiment():
    """Johnson-Lindenstrauss random Gaussian projection from d=20,000 -> k={50, 200, 800}."""
    rng = np.random.default_rng(20260404)
    n_pts = 300
    d_orig = 20000
    # Generate N structured points in 20,000D (4 clusters + broad high-D spread)
    centers = rng.standard_normal((4, d_orig)) * 0.45
    labels = np.repeat(np.arange(4), n_pts // 4)
    X = centers[labels] + rng.standard_normal((n_pts, d_orig)) * 1.0

    sq = np.sum(X * X, axis=1)
    D_orig = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0))
    iu = np.triu_indices(n_pts, k=1)
    d0 = D_orig[iu]

    ratio_bins = np.linspace(0.65, 1.35, 71)
    ratio_centers = 0.5 * (ratio_bins[:-1] + ratio_bins[1:])
    results = {}

    for k in (50, 200, 800):
        R = rng.standard_normal((d_orig, k)) / math.sqrt(k)
        Y = X @ R
        sq_y = np.sum(Y * Y, axis=1)
        D_proj = np.sqrt(np.maximum(sq_y[:, None] + sq_y[None, :] - 2.0 * (Y @ Y.T), 0.0))
        ratios = D_proj[iu] / d0
        hist, _ = np.histogram(ratios, bins=ratio_bins, density=True)
        results[str(k)] = {
            "k": k,
            "mean_ratio": float(np.mean(ratios)),
            "std_ratio": float(np.std(ratios)),
            "within_10pct": float(np.mean(np.abs(ratios - 1.0) <= 0.10)),
            "within_15pct": float(np.mean(np.abs(ratios - 1.0) <= 0.15)),
            "min_ratio": float(np.min(ratios)),
            "max_ratio": float(np.max(ratios)),
            "hist": [float(v) for v in hist],
        }

    # Theoretical JL minimum k curves for eps=0.20 vs N (Dasgupta-Gupta bound k = 4 ln(N) / (eps^2/2 - eps^3/3))
    n_grid = [100, 1000, 10000, 100000, 1000000, 10000000]
    jl_bound_eps20 = [
        {"N": n, "k_theory": int(math.ceil(4.0 * math.log(n) / (0.20 ** 2 / 2.0 - 0.20 ** 3 / 3.0)))}
        for n in n_grid
    ]

    return {
        "n_pts": n_pts,
        "n_pairs": int(len(d0)),
        "d_orig": d_orig,
        "ratio_centers": [float(v) for v in ratio_centers],
        "projections": results,
        "jl_bound_eps20": jl_bound_eps20,
    }


def compute_superposition_toy():
    """Toy Superposition experiment (cf. Elhage et al., 2022) + 4096D semantic capacity demo."""
    rng = np.random.default_rng(20260405)
    # 5 sparse features packed into 2D as regular pentagon (72 deg apart, cos 72 = 0.309)
    # Compare reconstruction interference with sparse activation (1 active feature at a time)
    angles_5 = np.deg2rad(np.arange(5) * 72.0 + 18.0)
    W5 = np.stack([np.cos(angles_5), np.sin(angles_5)], axis=1)  # (5, 2)
    # In d=4096, pack M=16,384 (4x dimension) unit feature directions; measure interference when s=8 features active
    d = 4096
    M = 16384
    s_active = 8
    # Simulate 2,000 sparse activations directly via random Gaussian inner products (exact distribution for unit vectors)
    # Signal = 1.0; interference on inactive feature = sum of s_active independent N(0, 1/d) terms ~ N(0, s_active/d)
    interf_sd = math.sqrt(s_active / d)  # sqrt(8/4096) = 0.0442
    interf_samples = rng.normal(0.0, interf_sd, size=50000)
    # After ReLU(x - b) with threshold b = 0.20:
    b_thresh = 0.20
    false_fire_rate = float(np.mean(interf_samples > b_thresh))
    return {
        "pentagon_coords": [[float(x), float(y)] for x, y in W5],
        "pentagon_max_cos": float(math.cos(math.radians(72.0))),
        "d_llm": d,
        "m_features": M,
        "s_active": s_active,
        "interf_sd": interf_sd,
        "relu_bias": b_thresh,
        "false_fire_rate": false_fire_rate,
    }


def _knn_accuracy_and_silhouette(X, labels, k=10):
    """Exact pairwise Euclidean kNN leave-one-out accuracy, silhouette score, and within/between distance stats."""
    sq = np.sum(X * X, axis=1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0))
    n = len(labels)
    D_inf = D.copy()
    np.fill_diagonal(D_inf, np.inf)

    # kNN accuracy
    nn_idx = np.argpartition(D_inf, k, axis=1)[:, :k]
    correct = 0
    for i in range(n):
        neigh_labels = labels[nn_idx[i]]
        vals, counts = np.unique(neigh_labels, return_counts=True)
        pred = vals[np.argmax(counts)]
        if pred == labels[i]:
            correct += 1
    acc = correct / n

    # Silhouette
    uniq = np.unique(labels)
    sils = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        a_i = float(np.mean(D[i, same]))
        b_i = min(float(np.mean(D[i, labels == c])) for c in uniq if c != labels[i])
        sils[i] = (b_i - a_i) / max(a_i, b_i, 1e-12)

    # Distance contrast D_max / D_min
    d_min = np.min(D_inf, axis=1)
    d_max = np.max(D, axis=1)
    ratio_max_min = float(np.mean(d_max / d_min))

    # Within-class vs Between-class pairwise distances (normalized by overall median)
    iu = np.triu_indices(n, k=1)
    d_pairs = D[iu]
    same_mask = labels[iu[0]] == labels[iu[1]]
    med = float(np.median(d_pairs))
    d_same = d_pairs[same_mask] / med
    d_diff = d_pairs[~same_mask] / med

    return {
        "knn_acc": float(acc),
        "silhouette": float(np.mean(sils)),
        "ratio_max_min": ratio_max_min,
        "same_mean_norm": float(np.mean(d_same)),
        "diff_mean_norm": float(np.mean(d_diff)),
        "d_same": d_same,
        "d_diff": d_diff,
        "nn_idx": nn_idx,
    }


def compute_scrna_20k():
    """Pedagogical 20,000-gene scRNA-seq simulation (4 immune cell types: T, B, Mono, NK).

    Incorporates realistic scRNA-seq high dropout sparsity + technical noise across
    19,880 background genes vs 120 lineage marker genes, demonstrating why raw
    20,000D Euclidean kNN fails and how HVG (2,000) -> PCA (30D) -> kNN graph
    restores clean separation.
    """
    rng = np.random.default_rng(20260406)
    n_per_type = 100
    n_types = 4
    n_cells = n_per_type * n_types  # 400 cells
    n_genes = 20000
    n_markers = 120  # 30 markers per immune cell type (T, B, Monocyte, NK)
    type_names = ["T 细胞", "B 细胞", "单核细胞", "NK 细胞"]
    labels = np.repeat(np.arange(n_types), n_per_type)

    # Background 20,000 genes: log-normalized technical/dropout fluctuations
    # Variance heterogeneity across background genes + subtle cell-level library size noise
    X = rng.normal(0.0, 1.0, size=(n_cells, n_genes)).astype(np.float32)
    bg_scale = rng.uniform(0.55, 0.96, size=n_genes).astype(np.float32)
    X *= bg_scale[None, :]
    # Subtle cell-level technical capture-efficiency jitter across all genes (realistic scRNA artifact)
    lib_jitter = rng.normal(0.0, 0.16, size=(n_cells, 1)).astype(np.float32)
    X += lib_jitter

    # Inject 120 true cell-type specific marker genes (30 per type) with realistic dropout (35% dropout)
    for c in range(n_types):
        cols = slice(c * 30, (c + 1) * 30)
        rows = labels == c
        detected = (rng.random((n_per_type, 30)) > 0.30).astype(np.float32)
        X[rows, cols] += detected * 1.65
        # T and NK share partial cytotoxic program (realistic immunology)
        if c == 0:
            det_nk = (rng.random((n_per_type, 8)) > 0.45).astype(np.float32)
            X[labels == 3, 0:8] += det_nk * 0.75
        if c == 3:
            det_t = (rng.random((n_per_type, 8)) > 0.45).astype(np.float32)
            X[labels == 0, 90:98] += det_t * 0.75

    # 1) Raw 20,000D Euclidean evaluation
    raw_res = _knn_accuracy_and_silhouette(X, labels, k=10)

    # 2) HVG selection: top 2,000 highest-variance genes
    gene_vars = np.var(X, axis=0)
    hvg_idx = np.argsort(gene_vars)[-2000:]
    markers_captured = int(np.sum(hvg_idx < n_markers))
    X_hvg = X[:, hvg_idx]
    hvg_res = _knn_accuracy_and_silhouette(X_hvg, labels, k=10)

    # 3) PCA to 10 dimensions on centered HVG matrix (standard Seurat PBMC dims=1:10 elbow)
    X_c = X_hvg - np.mean(X_hvg, axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
    X_pca10 = U[:, :10] * S[:10]
    pca10_res = _knn_accuracy_and_silhouette(X_pca10, labels, k=10)

    # 2D layout using PC1 & PC2 of the top biological signal (normalized to [-1, 1])
    # Use a clean spectral/2D projection from top 3 PCs (orthogonal projection emphasizing all 4 clusters)
    # Specifically, project 4-cluster 3D PCA onto an isometric 2D view so all 4 immune clusters separate cleanly
    P3 = U[:, :3] * S[:3]
    iso_mat = np.array([[0.86, 0.28], [-0.42, 0.84], [0.28, -0.46]], dtype=np.float32)
    coords_2d = P3 @ iso_mat
    c_min = np.min(coords_2d, axis=0)
    c_max = np.max(coords_2d, axis=0)
    coords_norm = 2.0 * (coords_2d - c_min) / (c_max - c_min) - 1.0

    # Build sparse k=6 kNN graph edges in PCA-10 space for drawing
    edges = []
    nn6 = pca10_res["nn_idx"][:, :6]
    seen = set()
    for i in range(n_cells):
        for j in nn6[i]:
            a, b = (int(i), int(j)) if i < j else (int(j), int(i))
            if (a, b) not in seen:
                seen.add((a, b))
                edges.append([a, b, int(labels[a] == labels[b])])

    # Histograms of normalized within-class vs between-class distances for Raw 20kD vs PCA 10D
    bins = np.linspace(0.35, 1.65, 53)
    centers = 0.5 * (bins[:-1] + bins[1:])
    raw_same_h, _ = np.histogram(raw_res["d_same"], bins=bins, density=True)
    raw_diff_h, _ = np.histogram(raw_res["d_diff"], bins=bins, density=True)
    pca_same_h, _ = np.histogram(pca10_res["d_same"], bins=bins, density=True)
    pca_diff_h, _ = np.histogram(pca10_res["d_diff"], bins=bins, density=True)

    # Subsample 160 cells (40 per type) for crisp clean vector rendering of kNN graph
    keep = np.concatenate([np.arange(c * n_per_type, c * n_per_type + 40) for c in range(n_types)])
    keep_map = {int(old): idx for idx, old in enumerate(keep)}
    sub_nodes = [
        {"x": float(coords_norm[old, 0]), "y": float(coords_norm[old, 1]), "c": int(labels[old])}
        for old in keep
    ]
    sub_edges = []
    for a, b, same in edges:
        if a in keep_map and b in keep_map:
            sub_edges.append([keep_map[a], keep_map[b], same])

    return {
        "n_cells": n_cells,
        "n_genes": n_genes,
        "n_markers": n_markers,
        "markers_captured_in_hvg": markers_captured,
        "type_names": type_names,
        "raw_20k": {
            "knn_acc": raw_res["knn_acc"],
            "silhouette": raw_res["silhouette"],
            "ratio_max_min": raw_res["ratio_max_min"],
            "same_mean_norm": raw_res["same_mean_norm"],
            "diff_mean_norm": raw_res["diff_mean_norm"],
        },
        "hvg_2k": {
            "knn_acc": hvg_res["knn_acc"],
            "silhouette": hvg_res["silhouette"],
            "ratio_max_min": hvg_res["ratio_max_min"],
        },
        "pca_10": {
            "knn_acc": pca10_res["knn_acc"],
            "silhouette": pca10_res["silhouette"],
            "ratio_max_min": pca10_res["ratio_max_min"],
            "same_mean_norm": pca10_res["same_mean_norm"],
            "diff_mean_norm": pca10_res["diff_mean_norm"],
        },
        "dist_hist": {
            "centers": [float(v) for v in centers],
            "raw_same": [float(v) for v in raw_same_h],
            "raw_diff": [float(v) for v in raw_diff_h],
            "pca_same": [float(v) for v in pca_same_h],
            "pca_diff": [float(v) for v in pca_diff_h],
        },
        "graph_2d": {
            "nodes": sub_nodes,
            "edges": sub_edges[:420],
        },
    }


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "orange_peel": compute_orange_peel(),
        "sphere_cube": compute_sphere_cube_and_corner(),
        "soap_bubble": compute_gaussian_soap_bubble(),
        "distance_collapse": compute_distance_collapse(),
        "almost_orthogonal": compute_almost_orthogonal(),
        "jl_experiment": compute_jl_experiment(),
        "superposition": compute_superposition_toy(),
        "scrna_20k": compute_scrna_20k(),
    }
    OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")

    # Print clean verification digest
    op = data["orange_peel"]["milestones"]
    print(
        f"[Orange Peel eps=1%] d=3 peel={op['3']['peel_frac']*100:.1f}% | "
        f"d=100 peel={op['100']['peel_frac']*100:.1f}% | "
        f"d=500 peel={op['500']['peel_frac']*100:.2f}% | "
        f"d=1000 peel={op['1000']['peel_frac']*100:.3f}% (core={op['1000']['core_frac']*100:.4f}%)"
    )

    sc = data["sphere_cube"]
    t_map = {r["d"]: r for r in sc["table"]}
    print(
        f"[Sphere/Cube] Peak V_d at d={sc['peak_dim']} ({sc['peak_vol']:.3f}) | "
        f"ratio d=2:{t_map[2]['cube_ratio']*100:.1f}%, d=3:{t_map[3]['cube_ratio']*100:.1f}%, "
        f"d=10:{t_map[10]['cube_ratio']*100:.2f}%, d=20:{t_map[20]['cube_ratio']:.2e}"
    )
    print(
        f"[Corner Ball r_d=sqrt(d)-1 vs box=2] d=2:{t_map[2]['center_radius']:.3f} | "
        f"d=4:{t_map[4]['center_radius']:.3f} | d=9:{t_map[9]['center_radius']:.3f} | "
        f"d=10:{t_map[10]['center_radius']:.3f} (protrudes={t_map[10]['protrudes_box']})"
    )

    sb = data["soap_bubble"]["summary"]
    print(
        f"[Soap Bubble] d=1000: sqrt(d)={sb['1000']['sqrt_d']:.2f}, mean_r={sb['1000']['mean_r']:.2f}, "
        f"std_r={sb['1000']['std_r']:.2f}, within +-sqrt(2)={sb['1000']['within_sqrt2_band']*100:.1f}%"
    )

    dc = {r["d"]: r for r in data["distance_collapse"]["records"]}
    print(
        f"[Distance Collapse N=400] Dmax/Dmin: d=2:{dc[2]['mean_ratio_max_min']:.2f}x | "
        f"d=10:{dc[10]['mean_ratio_max_min']:.2f}x | d=100:{dc[100]['mean_ratio_max_min']:.2f}x | "
        f"d=1000:{dc[1000]['mean_ratio_max_min']:.2f}x | d=3000:{dc[3000]['mean_ratio_max_min']:.2f}x"
    )

    ao = data["almost_orthogonal"]
    print(
        f"[Almost Orthogonal] SD(angle): d=3:{ao['stats']['3']['angle_sd_deg']:.1f}deg | "
        f"d=30:{ao['stats']['30']['angle_sd_deg']:.1f}deg | d=300:{ao['stats']['300']['angle_sd_deg']:.2f}deg | "
        f"d=4096:{ao['stats']['4096']['angle_sd_deg']:.2f}deg (cos SD={ao['stats']['4096']['theoretical_cos_sd']:.4f})"
    )
    print(
        f"[4096D 2000 random vecs] max |cos|={ao['emp_4096']['max_abs_cos']:.4f} "
        f"(max dev from 90deg = {ao['emp_4096']['max_angle_dev_deg']:.2f} deg)"
    )

    jl = data["jl_experiment"]["projections"]
    print(
        f"[JL 20,000D -> k] k=50 within +-15%:{jl['50']['within_15pct']*100:.1f}% | "
        f"k=200 within +-15%:{jl['200']['within_15pct']*100:.1f}% | "
        f"k=800 within +-10%:{jl['800']['within_10pct']*100:.1f}%, within +-15%:{jl['800']['within_15pct']*100:.1f}%"
    )

    sp = data["superposition"]
    print(
        f"[Superposition 4096D M=16384 s=8] interf_sd={sp['interf_sd']:.4f}, "
        f"false_fire(>0.20)={sp['false_fire_rate']*100:.4f}%"
    )

    rna = data["scrna_20k"]
    print(
        f"[scRNA-seq 20,000 genes] markers in HVG={rna['markers_captured_in_hvg']}/{rna['n_markers']} | "
        f"Raw 20kD: kNN={rna['raw_20k']['knn_acc']*100:.1f}%, sil={rna['raw_20k']['silhouette']:.3f}, Dmax/Dmin={rna['raw_20k']['ratio_max_min']:.2f} | "
        f"HVG 2kD: kNN={rna['hvg_2k']['knn_acc']*100:.1f}%, sil={rna['hvg_2k']['silhouette']:.3f} | "
        f"PCA 10D: kNN={rna['pca_10']['knn_acc']*100:.1f}%, sil={rna['pca_10']['silhouette']:.3f}, Dmax/Dmin={rna['pca_10']['ratio_max_min']:.2f}, "
        f"same/diff={rna['pca_10']['same_mean_norm']:.2f}/{rna['pca_10']['diff_mean_norm']:.2f}"
    )


if __name__ == "__main__":
    main()
