"""Deterministic numerical verification & data generator for S4E05:
Contrastive Learning & Mutual Information — Teaching Images, Text, and Proteins One Language.

Generates `work/sim_data.json` so every number, curve, heatmap, and claim in the
storyboard, narration, scenes, and description is 100% reproducible and verified.

Usage (from repo root):
    python -m episodes.S4E05_contrastive_learning_mutual_info.sim_check
"""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "work" / "sim_data.json"


# ---------------------------------------------------------------------------
# 1. NCE (Gutmann & Hyvarinen 2010): Estimating Unnormalized Density & log Z
# ---------------------------------------------------------------------------
def run_nce_1d_demo():
    rng = np.random.default_rng(20264501)

    # True unnormalized energy model: log p_tilde(x; theta) = a1*x + a2*x^2 + a3*x^3 + a4*x^4
    # Quartic double-well potential: bimodal, non-Gaussian, analytic partition function unavailable in elementary closed form
    theta_true = np.array([0.22, 1.35, -0.06, -0.34], dtype=np.float64)

    def basis(x):
        return np.stack([x, x**2, x**3, x**4], axis=-1)

    def log_p_tilde(x, th):
        return basis(x) @ th

    # High-precision numerical quadrature only for ground-truth verification & sampling
    xg = np.linspace(-3.4, 3.4, 1601)
    dx = xg[1] - xg[0]
    lt_true = log_p_tilde(xg, theta_true)
    lt_max = np.max(lt_true)
    Z_true = float(np.sum(np.exp(lt_true - lt_max)) * dx * np.exp(lt_max))
    log_Z_true = float(math.log(Z_true))
    p_true_grid = np.exp(lt_true - log_Z_true)

    # Sample true data via discrete inverse-CDF on fine grid + small jitter
    cdf = np.cumsum(p_true_grid * dx)
    cdf /= cdf[-1]
    n_data = 3000
    u = rng.uniform(0.0, 1.0, size=n_data)
    x_data = np.interp(u, cdf, xg) + rng.normal(0.0, dx * 0.5, size=n_data)

    # Known tractable noise distribution p_n(x) = N(0, sigma_n^2)
    sigma_n = 1.85
    k_ratio = 5
    n_noise = n_data * k_ratio
    x_noise = rng.normal(0.0, sigma_n, size=n_noise)

    def log_p_noise(x):
        return -0.5 * math.log(2.0 * math.pi * sigma_n**2) - 0.5 * (x / sigma_n) ** 2

    # NCE logistic regression: params = [theta_1..4, c], where log p_model(x) = log p_tilde(x; theta) + c (c = -log Z)
    X_all = np.concatenate([x_data, x_noise])
    y_all = np.concatenate([np.ones(n_data), np.zeros(n_noise)])
    Phi_all = np.concatenate([basis(X_all), np.ones((len(X_all), 1))], axis=1)
    offset = log_p_noise(X_all) + math.log(k_ratio)

    # Newton-Raphson optimization of NCE log-likelihood (zero integral evaluation!)
    w = np.zeros(5, dtype=np.float64)
    for _ in range(30):
        logits = Phi_all @ w - offset
        logits = np.clip(logits, -35.0, 35.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = Phi_all.T @ (y_all - probs) / len(X_all)
        wt = probs * (1.0 - probs)
        hess = -(Phi_all.T * wt) @ Phi_all / len(X_all) - 1e-6 * np.eye(5)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.linalg.norm(step) < 1e-9:
            break

    theta_hat = w[:4]
    c_hat = float(w[4])
    log_Z_hat = -c_hat

    # Downsampled plotting grid (121 points)
    x_plot = np.linspace(-3.2, 3.2, 121)
    p_true_plot = np.exp(log_p_tilde(x_plot, theta_true) - log_Z_true)
    p_nce_plot = np.exp(log_p_tilde(x_plot, theta_hat) + c_hat)
    p_noise_plot = np.exp(log_p_noise(x_plot))

    area_nce = float(np.trapezoid(p_nce_plot, x_plot)) if hasattr(np, "trapezoid") else float(np.trapz(p_nce_plot, x_plot))
    l1_err = float(np.mean(np.abs(p_true_plot - p_nce_plot)))
    log_Z_rel_err = abs(log_Z_hat - log_Z_true) / abs(log_Z_true) * 100.0

    # Histogram of sampled data for subtle visual reference
    hist_counts, hist_edges = np.histogram(x_data, bins=28, range=(-3.2, 3.2), density=True)

    return {
        "n_data": n_data,
        "k_ratio": k_ratio,
        "sigma_n": sigma_n,
        "log_Z_true": round(log_Z_true, 4),
        "log_Z_hat": round(log_Z_hat, 4),
        "log_Z_abs_err": round(abs(log_Z_hat - log_Z_true), 4),
        "log_Z_rel_err_pct": round(log_Z_rel_err, 2),
        "area_nce": round(area_nce, 4),
        "mean_abs_density_err": round(l1_err, 4),
        "x_plot": [round(float(v), 4) for v in x_plot],
        "p_true": [round(float(v), 5) for v in p_true_plot],
        "p_nce": [round(float(v), 5) for v in p_nce_plot],
        "p_noise": [round(float(v), 5) for v in p_noise_plot],
        "hist_centers": [round(float(0.5 * (hist_edges[i] + hist_edges[i + 1])), 4) for i in range(len(hist_counts))],
        "hist_density": [round(float(v), 5) for v in hist_counts],
    }


# ---------------------------------------------------------------------------
# 2. InfoNCE Mutual Information Lower Bound: log(N) - L_InfoNCE <= I(X; Y)
# ---------------------------------------------------------------------------
def run_mi_bound_sweep():
    rng = np.random.default_rng(20264502)
    d = 4
    rho = 0.92
    # Exact analytical MI for d-dim correlated Gaussian pairs: I(X;Y) = -(d/2) * ln(1 - rho^2)
    true_mi = float(-0.5 * d * math.log(1.0 - rho**2))
    one_m_r2 = 1.0 - rho**2

    # Optimal critic score log(p(y|x)/p(y)) = -0.5*d*ln(1-rho^2) - (rho^2*||x||^2 + rho^2*||y||^2 - 2*rho*x.y)/(2*(1-rho^2))
    def opt_score_matrix(X, Y):
        # X: (B, d), Y: (B, M, d) -> returns (B, M)
        x2 = np.sum(X**2, axis=-1, keepdims=True)  # (B, 1)
        y2 = np.sum(Y**2, axis=-1)  # (B, M)
        xy = np.einsum("bd,bmd->bm", X, Y)
        return -0.5 * d * math.log(one_m_r2) - (rho**2 * x2 + rho**2 * y2 - 2.0 * rho * xy) / (2.0 * one_m_r2)

    N_list = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    rows = []
    n_trials = 3000
    for N in N_list:
        X = rng.normal(0.0, 1.0, size=(n_trials, d))
        eps = rng.normal(0.0, 1.0, size=(n_trials, d))
        Y_pos = rho * X + math.sqrt(one_m_r2) * eps  # (B, d)
        Y_neg = rng.normal(0.0, 1.0, size=(n_trials, N - 1, d))  # independent marginal p(y)=N(0,I)
        Y_all = np.concatenate([Y_pos[:, None, :], Y_neg], axis=1)  # (B, N, d)

        scores = opt_score_matrix(X, Y_all)
        s_max = np.max(scores, axis=1, keepdims=True)
        lse = s_max[:, 0] + np.log(np.sum(np.exp(scores - s_max), axis=1))
        loss = float(np.mean(lse - scores[:, 0]))
        log_n = math.log(N)
        mi_lb = log_n - loss
        assert mi_lb <= true_mi + 0.03, f"MI bound violated at N={N}: {mi_lb} > {true_mi}"
        rows.append(
            {
                "N": N,
                "log_N": round(log_n, 4),
                "infonce_loss": round(loss, 4),
                "mi_lower_bound": round(mi_lb, 4),
                "capture_pct": round(mi_lb / true_mi * 100.0, 1),
            }
        )

    return {
        "dim": d,
        "rho": rho,
        "true_mi_nats": round(true_mi, 4),
        "sweep": rows,
    }


# ---------------------------------------------------------------------------
# 3. Hypersphere Geometry: Collapse vs Alignment & Uniformity (Wang & Isola 2020)
# ---------------------------------------------------------------------------
def run_hypersphere_geom():
    rng = np.random.default_rng(20264503)
    n_classes = 4
    per_class = 10
    n_total = n_classes * per_class
    labels = np.repeat(np.arange(n_classes), per_class)

    # Helper metrics on S^1 (unit vectors)
    def calc_metrics(U, V):
        align = float(np.mean(np.sum((U - V) ** 2, axis=1)))
        # Pairwise uniformity over all distinct pairs
        diff = U[:, None, :] - U[None, :, :]
        sq_dist = np.sum(diff**2, axis=-1)
        mask = ~np.eye(len(U), dtype=bool)
        uniform = float(math.log(np.mean(np.exp(-2.0 * sq_dist[mask]))))
        # Nearest-centroid linear separability accuracy
        centroids = np.array([U[labels == c].mean(axis=0) for c in range(n_classes)])
        centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8)
        preds = np.argmax(V @ centroids.T, axis=1)
        acc = float(np.mean(preds == labels) * 100.0)
        return round(align, 4), round(uniform, 4), round(acc, 1)

    # State A: Collapse (positive alignment only, no negative repulsion)
    base_ang = 0.72
    ang_u_col = base_ang + rng.normal(0.0, 0.06, size=n_total)
    ang_v_col = ang_u_col + rng.normal(0.0, 0.025, size=n_total)
    U_col = np.stack([np.cos(ang_u_col), np.sin(ang_u_col)], axis=1)
    V_col = np.stack([np.cos(ang_v_col), np.sin(ang_v_col)], axis=1)
    al_col, un_col, acc_col = calc_metrics(U_col, V_col)

    # State B: InfoNCE (Alignment + Uniformity on S^1)
    # Optimize angles directly with InfoNCE on S^1 starting from noisy init
    class_targets = np.array([0.35, 0.35 + math.pi / 2, 0.35 + math.pi, 0.35 + 3 * math.pi / 2])
    ang_u_opt = class_targets[labels] + rng.normal(0.0, 0.14, size=n_total)
    ang_v_opt = ang_u_opt + rng.normal(0.0, 0.075, size=n_total)
    # Run 60 steps of exact S^1 InfoNCE gradient descent on (ang_u, ang_v) to verify genuine dynamics
    tau = 0.22
    lr = 0.18
    for _ in range(60):
        U = np.stack([np.cos(ang_u_opt), np.sin(ang_u_opt)], axis=1)
        V = np.stack([np.cos(ang_v_opt), np.sin(ang_v_opt)], axis=1)
        S = (U @ V.T) / tau
        S -= np.max(S, axis=1, keepdims=True)
        P = np.exp(S)
        P /= np.sum(P, axis=1, keepdims=True)
        # Positive pulls same-class pair together, negatives push apart
        # d(-log P_ii)/d(ang_u_i) = sum_j (P_ij - I_ij) * (-sin(ang_u_i - ang_v_j)) / tau
        sin_diff = np.sin(ang_u_opt[:, None] - ang_v_opt[None, :])
        grad_u = np.sum((P - np.eye(n_total)) * (-sin_diff), axis=1) / (tau * n_total)
        # Same symmetric term for v
        S2 = (V @ U.T) / tau
        S2 -= np.max(S2, axis=1, keepdims=True)
        P2 = np.exp(S2)
        P2 /= np.sum(P2, axis=1, keepdims=True)
        grad_v = np.sum((P2 - np.eye(n_total)) * (sin_diff.T), axis=1) / (tau * n_total)
        ang_u_opt -= lr * grad_u
        ang_v_opt -= lr * grad_v

    U_opt = np.stack([np.cos(ang_u_opt), np.sin(ang_u_opt)], axis=1)
    V_opt = np.stack([np.cos(ang_v_opt), np.sin(ang_v_opt)], axis=1)
    al_opt, un_opt, acc_opt = calc_metrics(U_opt, V_opt)

    return {
        "labels": [int(c) for c in labels],
        "collapse": {
            "ang_u": [round(float(a), 4) for a in ang_u_col],
            "ang_v": [round(float(a), 4) for a in ang_v_col],
            "align_loss": al_col,
            "uniform_loss": un_col,
            "linear_acc_pct": acc_col,
        },
        "infonce": {
            "ang_u": [round(float(a), 4) for a in ang_u_opt],
            "ang_v": [round(float(a), 4) for a in ang_v_opt],
            "align_loss": al_opt,
            "uniform_loss": un_opt,
            "linear_acc_pct": acc_opt,
        },
    }


# ---------------------------------------------------------------------------
# 4. Temperature tau Dynamics: Hard-Negative Weighting & False-Negative Tradeoff
# ---------------------------------------------------------------------------
def run_temperature_hard_neg():
    rng = np.random.default_rng(20264504)

    # 16 negative similarities sorted from hardest to easiest
    neg_sims = np.array(
        [0.84, 0.76, 0.68, 0.59, 0.50, 0.41, 0.31, 0.22, 0.14, 0.05, -0.04, -0.13, -0.22, -0.31, -0.40, -0.49]
    )
    taus_demo = [0.03, 0.07, 0.25, 1.00]
    weight_profiles = {}
    for tau in taus_demo:
        logits = neg_sims / tau
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        weight_profiles[f"{tau:.2f}"] = {
            "weights": [round(float(v), 5) for v in w],
            "top1_pct": round(float(w[0] * 100.0), 1),
            "top3_pct": round(float(np.sum(w[:3]) * 100.0), 1),
            "eff_negatives": round(float(1.0 / np.sum(w**2)), 2),
        }

    # Sweep tau on a 2-layer MLP encoder with in-batch semantic false negatives (Wang & Liu CVPR 2021):
    # A flexible encoder with tiny tau (~0.015) aggressively pushes same-class false negatives apart,
    # shattering semantic clusters; huge tau (~1.0) blurs class boundaries -> clear inverted-U around tau=0.07-0.12.
    d_in, d_hid, d_emb = 16, 48, 8
    n_cls = 8
    prototypes = rng.normal(0.0, 1.0, size=(n_cls, d_in))
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)

    n_train = 320
    y_cls = rng.integers(0, n_cls, size=n_train)
    base_tr = prototypes[y_cls] + rng.normal(0.0, 0.35, size=(n_train, d_in))
    X_tr = base_tr + rng.normal(0.0, 0.14, size=(n_train, d_in))
    Y_tr = base_tr + rng.normal(0.0, 0.14, size=(n_train, d_in))

    n_test = 240
    y_cls_te = rng.integers(0, n_cls, size=n_test)
    X_te = prototypes[y_cls_te] + rng.normal(0.0, 0.38, size=(n_test, d_in))

    W1_0 = rng.normal(0.0, 0.35, size=(d_in, d_hid))
    b1_0 = np.zeros(d_hid)
    W2_0 = rng.normal(0.0, 0.25, size=(d_hid, d_emb))

    tau_grid = [0.015, 0.025, 0.04, 0.07, 0.12, 0.20, 0.35, 0.60, 1.00]
    sweep_results = []
    batch_sz = 80  # ~10 same-class false negatives per batch!
    for tau in tau_grid:
        W1, b1, W2 = W1_0.copy(), b1_0.copy(), W2_0.copy()
        lr = 0.06
        for _ in range(90):
            perm = rng.permutation(n_train)
            for b0 in range(0, n_train, batch_sz):
                idx = perm[b0 : b0 + batch_sz]
                xb, yb = X_tr[idx], Y_tr[idx]
                h1x = np.tanh(xb @ W1 + b1)
                ux = h1x @ W2
                nx = np.linalg.norm(ux, axis=1, keepdims=True) + 1e-8
                hx = ux / nx

                h1y = np.tanh(yb @ W1 + b1)
                uy = h1y @ W2
                ny = np.linalg.norm(uy, axis=1, keepdims=True) + 1e-8
                hy = uy / ny

                logits = (hx @ hy.T) / tau
                lc = logits - np.max(logits, axis=1, keepdims=True)
                P = np.exp(lc)
                P /= np.sum(P, axis=1, keepdims=True)
                dS = (P - np.eye(len(idx))) / (len(idx) * tau)

                lt = logits.T
                ltc = lt - np.max(lt, axis=1, keepdims=True)
                P2 = np.exp(ltc)
                P2 /= np.sum(P2, axis=1, keepdims=True)
                dS = 0.5 * (dS + ((P2 - np.eye(len(idx))) / (len(idx) * tau)).T)

                dhx = dS @ hy
                dhy = dS.T @ hx
                dux = (dhx - hx * np.sum(dhx * hx, axis=1, keepdims=True)) / nx
                duy = (dhy - hy * np.sum(dhy * hy, axis=1, keepdims=True)) / ny

                gW2 = h1x.T @ dux + h1y.T @ duy + 1e-3 * W2
                dh1x = (dux @ W2.T) * (1.0 - h1x**2)
                dh1y = (duy @ W2.T) * (1.0 - h1y**2)
                gW1 = xb.T @ dh1x + yb.T @ dh1y + 1e-3 * W1
                gb1 = np.sum(dh1x + dh1y, axis=0)

                gn = math.sqrt(float(np.sum(gW1**2) + np.sum(gW2**2) + np.sum(gb1**2)))
                if gn > 6.0:
                    scale_g = 6.0 / gn
                    gW1 *= scale_g
                    gW2 *= scale_g
                    gb1 *= scale_g
                W1 -= lr * gW1
                b1 -= lr * gb1
                W2 -= lr * gW2

        # Evaluate 5-NN semantic cluster accuracy on held-out test set
        h1_te = np.tanh(X_te @ W1 + b1)
        u_te = h1_te @ W2
        h_te = u_te / (np.linalg.norm(u_te, axis=1, keepdims=True) + 1e-8)
        sim = h_te @ h_te.T
        np.fill_diagonal(sim, -9.0)
        top5_cls = y_cls_te[np.argsort(-sim, axis=1)[:, :5]]
        same_cls_p5 = float(np.mean(top5_cls == y_cls_te[:, None]) * 100.0)
        class_acc = float(np.mean(top5_cls[:, 0] == y_cls_te) * 100.0)
        sweep_results.append(
            {
                "tau": tau,
                "class_top1_pct": round(class_acc, 1),
                "semantic_p5_pct": round(same_cls_p5, 1),
            }
        )

    best_row = max(sweep_results, key=lambda r: r["semantic_p5_pct"])
    return {
        "neg_sims": [round(float(v), 2) for v in neg_sims],
        "weight_profiles": weight_profiles,
        "tau_sweep": sweep_results,
        "best_tau": best_row["tau"],
        "best_semantic_p5_pct": best_row["semantic_p5_pct"],
    }


# ---------------------------------------------------------------------------
# 5. RAG Vector Retrieval Simulation: Unaligned vs In-Batch vs Hard-Negative InfoNCE
# ---------------------------------------------------------------------------
def run_rag_retrieval_sim():
    rng = np.random.default_rng(20264505)
    n_docs = 600
    n_topics = 15
    d_sem = 12
    d_decoy = 12  # strong lexical keyword traps (same surface words, wrong answer)
    d_lex = 40

    topic_centers = rng.normal(0.0, 1.0, size=(n_topics, d_sem))
    topic_centers /= np.linalg.norm(topic_centers, axis=1, keepdims=True)
    doc_topics = rng.integers(0, n_topics, size=n_docs)
    z_doc = topic_centers[doc_topics] + rng.normal(0.0, 0.36, size=(n_docs, d_sem))
    z_doc /= np.linalg.norm(z_doc, axis=1, keepdims=True)

    # Strong synonym / paraphrase gap between query and passage surface vectors
    M_d = rng.normal(0.0, 1.0, size=(d_sem, d_lex))
    M_q = 0.18 * M_d + 0.98 * rng.normal(0.0, 1.0, size=(d_sem, d_lex))
    M_decoy = rng.normal(0.0, 1.0, size=(d_decoy, d_lex))

    kw_sig = rng.normal(0.0, 1.15, size=(n_docs, d_decoy))
    D_raw = z_doc @ M_d + kw_sig @ M_decoy + rng.normal(0.0, 0.40, size=(n_docs, d_lex))
    Q_raw = (z_doc + rng.normal(0.0, 0.14, size=(n_docs, d_sem))) @ M_q + kw_sig @ M_decoy + rng.normal(0.0, 0.40, size=(n_docs, d_lex))
    # Hard lexical decoys: copy surface keywords with higher weight, but completely wrong semantics
    wrong_z = z_doc[rng.permutation(n_docs)]
    D_decoy = wrong_z @ M_d + 1.45 * (kw_sig @ M_decoy) + rng.normal(0.0, 0.40, size=(n_docs, d_lex))

    D_tr, D_te = D_raw[:450], D_raw[450:]
    Q_tr, Q_te = Q_raw[:450], Q_raw[450:]
    Dec_tr, Dec_te = D_decoy[:450], D_decoy[450:]
    Corpus_te = np.concatenate([D_te, Dec_te], axis=0)

    def eval_retrieval(Qe, Ce):
        Qn = Qe / (np.linalg.norm(Qe, axis=1, keepdims=True) + 1e-8)
        Cn = Ce / (np.linalg.norm(Ce, axis=1, keepdims=True) + 1e-8)
        S = Qn @ Cn.T
        order = np.argsort(-S, axis=1)
        n_q = len(Qe)
        ranks = np.array([int(np.where(order[i] == i)[0][0]) + 1 for i in range(n_q)])
        r1 = float(np.mean(ranks <= 1) * 100.0)
        r5 = float(np.mean(ranks <= 5) * 100.0)
        mrr = float(np.mean(1.0 / ranks))
        decoy_fooled = float(np.mean(order[:, 0] == (np.arange(n_q) + n_q)) * 100.0)
        return {
            "recall_at_1": round(r1, 1),
            "recall_at_5": round(r5, 1),
            "mrr": round(mrr, 3),
            "decoy_fooled_pct": round(decoy_fooled, 1),
        }

    raw_metrics = eval_retrieval(Q_te, Corpus_te)

    def train_biencoder(use_hard_neg: bool):
        Wq = rng.normal(0.0, 0.15, size=(d_lex, 16))
        Wd = rng.normal(0.0, 0.15, size=(d_lex, 16))
        tau = 0.08
        lr = 0.06
        n_tr = len(Q_tr)
        for _ in range(110):
            perm = rng.permutation(n_tr)
            for b0 in range(0, n_tr, 45):
                idx = perm[b0 : b0 + 45]
                qb, db = Q_tr[idx], D_tr[idx]
                B = len(idx)
                cand_d = np.concatenate([db, Dec_tr[idx]], axis=0) if use_hard_neg else db
                uq, ud = qb @ Wq, cand_d @ Wd
                nq = np.linalg.norm(uq, axis=1, keepdims=True) + 1e-8
                nd = np.linalg.norm(ud, axis=1, keepdims=True) + 1e-8
                hq, hd = uq / nq, ud / nd

                logits = (hq @ hd.T) / tau
                lc = logits - np.max(logits, axis=1, keepdims=True)
                P = np.exp(lc)
                P /= np.sum(P, axis=1, keepdims=True)
                target = np.zeros_like(P)
                target[np.arange(B), np.arange(B)] = 1.0
                dS = (P - target) / (B * tau)

                dhq = dS @ hd
                dhd = dS.T @ hq
                duq = (dhq - hq * np.sum(dhq * hq, axis=1, keepdims=True)) / nq
                dud = (dhd - hd * np.sum(dhd * hd, axis=1, keepdims=True)) / nd
                Wq -= lr * (qb.T @ duq + 1e-3 * Wq)
                Wd -= lr * (cand_d.T @ dud + 1e-3 * Wd)
        return eval_retrieval(Q_te @ Wq, Corpus_te @ Wd)

    inbatch_metrics = train_biencoder(use_hard_neg=False)
    hardneg_metrics = train_biencoder(use_hard_neg=True)

    return {
        "n_docs_total": n_docs,
        "n_test_queries": len(Q_te),
        "n_test_corpus": len(Corpus_te),
        "raw_lexical": raw_metrics,
        "infonce_inbatch": inbatch_metrics,
        "infonce_hardneg": hardneg_metrics,
    }


# ---------------------------------------------------------------------------
# 6. Bio-Multimodal Simulation: H&E Pathology <-> Spatial Transcriptomics (BLEEP-style)
# ---------------------------------------------------------------------------
def run_bio_spatial_alignment():
    rng = np.random.default_rng(20264506)
    niches = ["肿瘤核心", "免疫浸润", "间质纤维", "缺氧坏死"]
    marker_genes = ["EPCAM", "CD3D", "COL1A1", "VEGFA"]
    n_spots = 480
    n_train = 360
    n_test = n_spots - n_train
    d_lat = 8
    d_img = 32
    d_gene = 160

    niche_ids = np.repeat(np.arange(4), n_spots // 4)
    perm_all = rng.permutation(n_spots)
    niche_ids = niche_ids[perm_all]

    # Rich 8D continuous tumor-microenvironment latent state per spot
    niche_centers = np.zeros((4, d_lat))
    for c in range(4):
        niche_centers[c, 2 * c] = 1.55
        niche_centers[c, 2 * c + 1] = 1.05
    Z = niche_centers[niche_ids] + rng.normal(0.0, 0.70, size=(n_spots, d_lat))

    # H&E morphology features: nonlinear histology texture + multiplicative staining intensity drift
    W_h1 = rng.normal(0.0, 0.55, size=(d_lat, 24))
    b_h1 = rng.uniform(-1.0, 1.0, size=24)
    W_h2 = rng.normal(0.0, 0.55, size=(24, d_img))
    H_nonlin = np.sin(1.25 * (Z @ W_h1) + b_h1) + 0.55 * np.tanh(Z @ W_h1)
    stain_gain = rng.lognormal(0.0, 0.72, size=(n_spots, 1))
    X_img = stain_gain * (H_nonlin @ W_h2) + rng.normal(0.0, 0.25, size=(n_spots, d_img))

    # Spatial transcriptomics expression: 4 canonical markers + 156 correlated pathway genes + 35% 10x Visium dropout
    W_gene = rng.normal(0.0, 0.50, size=(d_lat, d_gene))
    for c in range(4):
        W_gene[:, c] = 0.0
        W_gene[2 * c, c] = 1.45
        W_gene[2 * c + 1, c] = 1.05
    G_clean = np.maximum(0.0, 1.15 + Z @ W_gene)
    dropout_mask = (rng.uniform(0.0, 1.0, size=(n_spots, d_gene)) > 0.35).astype(np.float64)
    G_obs = np.maximum(0.0, (G_clean + rng.normal(0.0, 0.42, size=(n_spots, d_gene))) * dropout_mask)

    # Row-normalize visual descriptors for contrastive encoder (cosine-sphere invariance to staining gain)
    X_img_raw_s = (X_img - X_img[:n_train].mean(0)) / (X_img[:n_train].std(0) + 1e-6)
    X_img_s = X_img / (np.linalg.norm(X_img, axis=1, keepdims=True) + 1e-8)
    X_img_s = (X_img_s - X_img_s[:n_train].mean(0)) / (X_img_s[:n_train].std(0) + 1e-6)
    G_obs_s = (G_obs - G_obs[:n_train].mean(0)) / (G_obs[:n_train].std(0) + 1e-6)

    Xi_tr, Xi_te = X_img_s[:n_train], X_img_s[n_train:]
    Xi_raw_tr, Xi_raw_te = X_img_raw_s[:n_train], X_img_raw_s[n_train:]
    Xg_tr, Xg_te = G_obs_s[:n_train], G_obs_s[n_train:]
    G_te_true = G_clean[n_train:]
    G_tr_obs = G_obs[:n_train]
    niche_tr, niche_te = niche_ids[:n_train], niche_ids[n_train:]

    def norm_rows(A):
        return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)

    d_hid, d_proj = 48, 16
    params = {
        "Wi1": rng.normal(0.0, 0.22, size=(d_img, d_hid)),
        "bi1": np.zeros(d_hid),
        "Wi2": rng.normal(0.0, 0.22, size=(d_hid, d_proj)),
        "Wg1": rng.normal(0.0, 0.12, size=(d_gene, d_hid)),
        "bg1": np.zeros(d_hid),
        "Wg2": rng.normal(0.0, 0.22, size=(d_hid, d_proj)),
    }
    adam_m = {k: np.zeros_like(v) for k, v in params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in params.items()}

    def fwd_img(X):
        h1 = np.tanh(X @ params["Wi1"] + params["bi1"])
        u = h1 @ params["Wi2"]
        return h1, u, norm_rows(u)

    def fwd_gene(X):
        h1 = np.tanh(X @ params["Wg1"] + params["bg1"])
        u = h1 @ params["Wg2"]
        return h1, u, norm_rows(u)

    _, _, hi_before = fwd_img(Xi_te)
    _, _, hg_before = fwd_gene(Xg_te)
    S_before = hi_before @ hg_before.T

    tau = 0.08
    lr = 0.008
    step_t = 0
    for _ in range(160):
        perm = rng.permutation(n_train)
        for b0 in range(0, n_train, 60):
            step_t += 1
            idx = perm[b0 : b0 + 60]
            xi, xg = Xi_tr[idx], Xg_tr[idx]
            h1i, ui, hi = fwd_img(xi)
            h1g, ug, hg = fwd_gene(xg)
            ni = np.linalg.norm(ui, axis=1, keepdims=True) + 1e-8
            ng = np.linalg.norm(ug, axis=1, keepdims=True) + 1e-8

            logits = (hi @ hg.T) / tau
            lc = logits - np.max(logits, axis=1, keepdims=True)
            P1 = np.exp(lc)
            P1 /= np.sum(P1, axis=1, keepdims=True)
            dS1 = (P1 - np.eye(len(idx))) / (len(idx) * tau)

            lt = logits.T
            ltc = lt - np.max(lt, axis=1, keepdims=True)
            P2 = np.exp(ltc)
            P2 /= np.sum(P2, axis=1, keepdims=True)
            dS2 = ((P2 - np.eye(len(idx))) / (len(idx) * tau)).T

            dS = 0.5 * (dS1 + dS2)
            dhi = dS @ hg
            dhg = dS.T @ hi
            dui = (dhi - hi * np.sum(dhi * hi, axis=1, keepdims=True)) / ni
            dug = (dhg - hg * np.sum(dhg * hg, axis=1, keepdims=True)) / ng

            dh1i = (dui @ params["Wi2"].T) * (1.0 - h1i**2)
            dh1g = (dug @ params["Wg2"].T) * (1.0 - h1g**2)
            grads = {
                "Wi2": h1i.T @ dui + 3e-3 * params["Wi2"],
                "Wi1": xi.T @ dh1i + 3e-3 * params["Wi1"],
                "bi1": np.sum(dh1i, axis=0),
                "Wg2": h1g.T @ dug + 3e-3 * params["Wg2"],
                "Wg1": xg.T @ dh1g + 3e-3 * params["Wg1"],
                "bg1": np.sum(dh1g, axis=0),
            }
            for k, g in grads.items():
                adam_m[k] = 0.9 * adam_m[k] + 0.1 * g
                adam_v[k] = 0.999 * adam_v[k] + 0.001 * (g * g)
                m_hat = adam_m[k] / (1.0 - 0.9**step_t)
                v_hat = adam_v[k] / (1.0 - 0.999**step_t)
                params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    _, _, hi_tr = fwd_img(Xi_tr)
    _, _, hg_tr = fwd_gene(Xg_tr)
    _, _, hi_after = fwd_img(Xi_te)
    _, _, hg_after = fwd_gene(Xg_te)
    S_after = hi_after @ hg_after.T

    def retrieval_stats(S_mat):
        order = np.argsort(-S_mat, axis=1)
        ranks = np.array([int(np.where(order[i] == i)[0][0]) + 1 for i in range(len(S_mat))])
        r5 = float(np.mean(ranks <= 5) * 100.0)
        r10 = float(np.mean(ranks <= 10) * 100.0)
        diag_m = float(np.mean(np.diag(S_mat)))
        off_m = float(np.mean(S_mat[~np.eye(len(S_mat), dtype=bool)]))
        return round(r5, 1), round(r10, 1), round(diag_m, 3), round(off_m, 3)

    r5_b, r10_b, diag_b, off_b = retrieval_stats(S_before)
    r5_a, r10_a, diag_a, off_a = retrieval_stats(S_after)

    gene_protos_before = norm_rows(np.array([hg_before[niche_te == c].mean(0) for c in range(4)]))
    zs_acc_before = float(np.mean(np.argmax(hi_before @ gene_protos_before.T, axis=1) == niche_te) * 100.0)

    gene_protos_after = norm_rows(np.array([hg_tr[niche_tr == c].mean(0) for c in range(4)]))
    zs_acc_after = float(np.mean(np.argmax(hi_after @ gene_protos_after.T, axis=1) == niche_te) * 100.0)

    sim_q_ref = hi_after @ hg_tr.T
    top_k = 14
    G_pred_bleep = np.zeros((n_test, 4))
    for i in range(n_test):
        nn_idx = np.argsort(-sim_q_ref[i])[:top_k]
        w_nn = np.exp((sim_q_ref[i, nn_idx] - np.max(sim_q_ref[i, nn_idx])) / 0.09)
        w_nn /= np.sum(w_nn)
        G_pred_bleep[i] = w_nn @ G_tr_obs[nn_idx, :4]

    # Direct linear MSE regression baseline on raw standardized image descriptors (vulnerable to stain gain & nonlinearity)
    reg_lam = 18.0
    W_ridge = np.linalg.solve(Xi_raw_tr.T @ Xi_raw_tr + reg_lam * np.eye(d_img), Xi_raw_tr.T @ G_tr_obs[:, :4])
    G_pred_ridge = Xi_raw_te @ W_ridge

    marker_corrs = []
    for m_idx, gname in enumerate(marker_genes):
        r_bleep = float(np.corrcoef(G_te_true[:, m_idx], G_pred_bleep[:, m_idx])[0, 1])
        r_ridge = float(np.corrcoef(G_te_true[:, m_idx], G_pred_ridge[:, m_idx])[0, 1])
        std_true = float(np.std(G_te_true[:, m_idx]))
        var_ratio_bleep = float(np.std(G_pred_bleep[:, m_idx]) / std_true)
        var_ratio_ridge = float(np.std(G_pred_ridge[:, m_idx]) / std_true)
        marker_corrs.append(
            {
                "gene": gname,
                "niche": niches[m_idx],
                "r_bleep": round(r_bleep, 3),
                "r_ridge": round(r_ridge, 3),
                "std_ratio_bleep": round(var_ratio_bleep, 2),
                "std_ratio_ridge": round(var_ratio_ridge, 2),
            }
        )

    sample_idx = []
    for c in range(4):
        c_idxs = np.where(niche_te == c)[0]
        best3 = c_idxs[np.argsort(-np.diag(S_after)[c_idxs])[:3]]
        sample_idx.extend(best3.tolist())
    sample_idx = np.array(sample_idx)
    mat_before_12 = S_before[np.ix_(sample_idx, sample_idx)]
    mat_after_12 = S_after[np.ix_(sample_idx, sample_idx)]

    def to_01(M):
        lo, hi_v = float(np.min(M)), float(np.max(M))
        return [[round(float((M[r, c] - lo) / max(1e-6, hi_v - lo)), 4) for c in range(M.shape[1])] for r in range(M.shape[0])]

    return {
        "n_spots_total": n_spots,
        "n_train": n_train,
        "n_test": n_test,
        "niches": niches,
        "before": {
            "recall_at_5": r5_b,
            "recall_at_10": r10_b,
            "diag_sim": diag_b,
            "off_diag_sim": off_b,
            "zeroshot_niche_acc": round(zs_acc_before, 1),
            "heatmap_12": to_01(mat_before_12),
        },
        "after": {
            "recall_at_5": r5_a,
            "recall_at_10": r10_a,
            "diag_sim": diag_a,
            "off_diag_sim": off_a,
            "zeroshot_niche_acc": round(zs_acc_after, 1),
            "heatmap_12": to_01(mat_after_12),
        },
        "marker_genes": marker_corrs,
        "mean_marker_r_bleep": round(float(np.mean([m["r_bleep"] for m in marker_corrs])), 3),
        "mean_marker_r_ridge": round(float(np.mean([m["r_ridge"] for m in marker_corrs])), 3),
    }


def main():
    data = {
        "nce_1d_demo": run_nce_1d_demo(),
        "mi_bound_sweep": run_mi_bound_sweep(),
        "hypersphere_geom": run_hypersphere_geom(),
        "temperature_hard_neg": run_temperature_hard_neg(),
        "rag_retrieval_sim": run_rag_retrieval_sim(),
        "bio_spatial_alignment": run_bio_spatial_alignment(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved simulation data to {OUT_PATH}")
    print("\n=== S4E05 NUMERICAL SUMMARY ===")
    nce = data["nce_1d_demo"]
    print(f"[1] NCE 1D: true log Z = {nce['log_Z_true']}, NCE est = {nce['log_Z_hat']} (err={nce['log_Z_rel_err_pct']}%), area={nce['area_nce']}, L1={nce['mean_abs_density_err']}")
    mi = data["mi_bound_sweep"]
    print(f"[2] InfoNCE MI Bound (d={mi['dim']}, rho={mi['rho']}, true I={mi['true_mi_nats']} nats):")
    for r in mi["sweep"]:
        if r["N"] in (4, 16, 64, 256, 1024, 2048):
            print(f"    N={r['N']:4d} | log N={r['log_N']:.3f} | L={r['infonce_loss']:.3f} | LB={r['mi_lower_bound']:.3f} ({r['capture_pct']}%)")
    hs = data["hypersphere_geom"]
    print(f"[3] Hypersphere: Collapse(align={hs['collapse']['align_loss']}, unif={hs['collapse']['uniform_loss']}, acc={hs['collapse']['linear_acc_pct']}%) "
          f"vs InfoNCE(align={hs['infonce']['align_loss']}, unif={hs['infonce']['uniform_loss']}, acc={hs['infonce']['linear_acc_pct']}%)")
    th = data["temperature_hard_neg"]
    print(f"[4] Temperature tau: best tau={th['best_tau']} (semantic 5-NN={th['best_semantic_p5_pct']}%)")
    for k, v in th["weight_profiles"].items():
        print(f"    tau={k}: top1={v['top1_pct']}%, top3={v['top3_pct']}%, eff_N={v['eff_negatives']}")
    print("    tau sweep:", [(r["tau"], r["semantic_p5_pct"], r["class_top1_pct"]) for r in th["tau_sweep"]])
    rag = data["rag_retrieval_sim"]
    print(f"[5] RAG Retrieval: Raw(R@1={rag['raw_lexical']['recall_at_1']}%, R@5={rag['raw_lexical']['recall_at_5']}%, decoy={rag['raw_lexical']['decoy_fooled_pct']}%) "
          f"-> InBatch(R@1={rag['infonce_inbatch']['recall_at_1']}%, R@5={rag['infonce_inbatch']['recall_at_5']}%, decoy={rag['infonce_inbatch']['decoy_fooled_pct']}%) "
          f"-> HardNeg(R@1={rag['infonce_hardneg']['recall_at_1']}%, R@5={rag['infonce_hardneg']['recall_at_5']}%, decoy={rag['infonce_hardneg']['decoy_fooled_pct']}%)")
    bio = data["bio_spatial_alignment"]
    print(f"[6] Bio H&E<->Spatial: Before(R@10={bio['before']['recall_at_10']}%, ZS={bio['before']['zeroshot_niche_acc']}%) "
          f"-> After(R@10={bio['after']['recall_at_10']}%, ZS={bio['after']['zeroshot_niche_acc']}%)")
    print(f"    Marker genes mean r: BLEEP={bio['mean_marker_r_bleep']} vs Ridge={bio['mean_marker_r_ridge']}")
    for m in bio["marker_genes"]:
        print(f"      {m['gene']:6s} ({m['niche']}): BLEEP r={m['r_bleep']} (std_ratio={m['std_ratio_bleep']}) vs Ridge r={m['r_ridge']} (std_ratio={m['std_ratio_ridge']})")


if __name__ == "__main__":
    main()
