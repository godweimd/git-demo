"""Deterministic mathematical verification and simulation data generator for S4E06.

Computes and verifies every quantitative figure used in S4E06:
  1. Zipf's law & scale-invariance power-law benchmark (1935/1949)
  2. Chinchilla parametric loss surface L(N, D) = E + A/N^alpha + B/D^beta (Hoffmann et al., 2022)
     - Exact Lagrange optimal (N*(C), D*(C)) and golden balance check alpha*A/N^alpha == beta*B/D^beta
     - Iso-compute tangent contours and lower envelope power law L_opt(C) - E ~ C^(-alpha*beta/(alpha+beta))
  3. Heavy-tailed feature spectrum tail-integral verification: sum_{k>N} k^(-gamma) vs N^(-(gamma-1))/(gamma-1)
  4. Kaplan (2020) vs Chinchilla (2022) compute-optimal frontier & Gopher (280B/300B) vs Chinchilla (70B/1.4T)
  5. Inference-optimal total lifecycle FLOPs C_total = 6*N*D_train + 2*N*D_infer & Llama 3 8B overtraining
  6. Data-constrained scaling laws (Muennighoff et al., 2023): effective data D' saturation (R_D* = 15.39)
  7. Biomedical scaling: ESM-2 protein scaling & single-cell shot-noise floor + redundancy vs diversity simulation

Run from repository root:
    python -m episodes.S4E06_scaling_laws.sim_check
"""

import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "work" / "sim_data.json"

# Hoffmann et al. (NeurIPS 2022, Approach 3) exact fitted Chinchilla constants
CHIN_E = 1.69
CHIN_A = 406.4
CHIN_B = 410.7
CHIN_ALPHA = 0.34
CHIN_BETA = 0.28


def chinchilla_loss(N: float, D: float) -> float:
    return CHIN_E + CHIN_A * (N ** (-CHIN_ALPHA)) + CHIN_B * (D ** (-CHIN_BETA))


def chinchilla_opt_nd(C: float):
    """Exact closed-form Lagrange solution for min L(N, D) s.t. 6*N*D = C."""
    a = CHIN_BETA / (CHIN_ALPHA + CHIN_BETA)
    b = CHIN_ALPHA / (CHIN_ALPHA + CHIN_BETA)
    G = ((CHIN_ALPHA * CHIN_A) / (CHIN_BETA * CHIN_B)) ** (1.0 / (CHIN_ALPHA + CHIN_BETA))
    N_opt = G * ((C / 6.0) ** a)
    D_opt = (1.0 / G) * ((C / 6.0) ** b)
    return N_opt, D_opt, a, b, G


def build_zipf_data():
    rng = np.random.default_rng(20264601)
    ranks = np.logspace(0, 4, 45)
    s_exp = 1.04
    # Ideal power law + tiny realistic corpus scatter
    ideal_freq = 0.105 * (ranks ** (-s_exp))
    noisy_freq = ideal_freq * np.exp(rng.normal(0.0, 0.055, size=len(ranks)))
    return {
        "exponent": s_exp,
        "ranks": [round(float(r), 3) for r in ranks],
        "ideal_freq": [float(f) for f in ideal_freq],
        "corpus_freq": [float(f) for f in noisy_freq],
    }


def build_lagrange_and_envelope():
    # Compute reference budget C0 = 1e22 FLOPs for exact Lagrange tangent visualization
    C0 = 1e22
    N_star, D_star, a_exp, b_exp, G_const = chinchilla_opt_nd(C0)
    L_star = chinchilla_loss(N_star, D_star)
    term_N = CHIN_A * (N_star ** (-CHIN_ALPHA))
    term_D = CHIN_B * (D_star ** (-CHIN_BETA))
    lhs_balance = CHIN_ALPHA * term_N
    rhs_balance = CHIN_BETA * term_D
    assert abs(lhs_balance - rhs_balance) < 1e-10, "Lagrange balance mismatch!"
    assert abs(6.0 * N_star * D_star - C0) / C0 < 1e-10, "Compute constraint mismatch!"

    # Iso-compute loss profile along 6*N*D = C0
    logN_grid = np.linspace(math.log10(N_star) - 1.35, math.log10(N_star) + 1.35, 81)
    iso_profile = []
    for ln in logN_grid:
        N = 10.0 ** ln
        D = C0 / (6.0 * N)
        iso_profile.append({
            "log10_N": round(float(ln), 4),
            "log10_D": round(float(math.log10(D)), 4),
            "loss": round(float(chinchilla_loss(N, D)), 5),
        })

    # Contour levels starting EXACTLY at L_star (tangent to 6ND=C at (N*, D*)) plus 3 worse levels
    # For a fixed target excess loss dL = L - E > 0, D(N) = (B / (dL - A/N^alpha))^(1/beta)
    contours = []
    for delta in (0.0, 0.12, 0.26, 0.44):
        L_lvl = L_star + delta
        dL = L_lvl - CHIN_E
        N_min = (CHIN_A / dL) ** (1.0 / CHIN_ALPHA) * 1.006
        logN_c = np.linspace(math.log10(N_min), 11.4, 160)
        if delta == 0.0:
            # Ensure the exact tangency point (N*, D*) is included on the tangent contour
            logN_c = np.sort(np.unique(np.append(logN_c, math.log10(N_star))))
        pts = []
        for ln in logN_c:
            N = 10.0 ** ln
            rem = dL - CHIN_A * (N ** (-CHIN_ALPHA))
            if rem <= 1e-6:
                continue
            D = (CHIN_B / rem) ** (1.0 / CHIN_BETA)
            lD = math.log10(D)
            if 8.5 <= lD <= 13.0 and 7.5 <= ln <= 11.5:
                pts.append([round(float(ln), 4), round(float(lD), 4)])
        contours.append({"loss": round(float(L_lvl), 4), "is_tangent": delta == 0.0, "points": pts})

    # Envelope curves: 4 well-spaced fixed model sizes across wide compute span (0.025x to 40x C_opt)
    # so each fixed-N curve visibly flares upward on both sides of the straight golden envelope
    fixed_models = [
        ("100M", 1e8),
        ("800M", 8e8),
        ("6B", 6e9),
        ("50B", 5e10),
    ]
    envelope_curves = []
    for name, N_val in fixed_models:
        D_at_opt = ((CHIN_BETA * CHIN_B) / (CHIN_ALPHA * CHIN_A) * (N_val ** CHIN_ALPHA)) ** (1.0 / CHIN_BETA)
        C_at_opt = 6.0 * N_val * D_at_opt
        C_vals = np.logspace(math.log10(C_at_opt) - 1.65, math.log10(C_at_opt) + 1.85, 64)
        pts = []
        for C_val in C_vals:
            D_val = C_val / (6.0 * N_val)
            excess = chinchilla_loss(N_val, D_val) - CHIN_E
            pts.append([round(float(math.log10(C_val)), 4), round(float(math.log10(excess)), 4)])
        envelope_curves.append({
            "name": name,
            "N": N_val,
            "C_opt_log10": round(float(math.log10(C_at_opt)), 4),
            "excess_opt_log10": round(float(math.log10(chinchilla_loss(N_val, D_at_opt) - CHIN_E)), 4),
            "points": pts,
        })

    # Optimal lower envelope line across C in [1e18, 1e25]
    env_C = np.logspace(18.0, 25.0, 40)
    env_line = []
    for C_val in env_C:
        no, do, _, _, _ = chinchilla_opt_nd(C_val)
        exc = chinchilla_loss(no, do) - CHIN_E
        env_line.append([round(float(math.log10(C_val)), 4), round(float(math.log10(exc)), 4)])

    env_exponent = (CHIN_ALPHA * CHIN_BETA) / (CHIN_ALPHA + CHIN_BETA)
    return {
        "E": CHIN_E,
        "A": CHIN_A,
        "B": CHIN_B,
        "alpha": CHIN_ALPHA,
        "beta": CHIN_BETA,
        "a_opt": round(a_exp, 4),
        "b_opt": round(b_exp, 4),
        "envelope_exp": round(env_exponent, 5),
        "C0": C0,
        "N_star": N_star,
        "D_star": D_star,
        "L_star": round(L_star, 4),
        "term_N": round(term_N, 4),
        "term_D": round(term_D, 4),
        "balance_val": round(lhs_balance, 5),
        "iso_profile": iso_profile,
        "contours": contours,
        "envelope_curves": envelope_curves,
        "envelope_line": env_line,
    }


def build_spectrum_origin():
    """Verify exact tail-sum vs calculus integral for heavy-tailed feature spectra lambda_k = k^(-gamma)."""
    K_max = 100000
    ks = np.arange(1, K_max + 1, dtype=np.float64)
    gammas = [1.5, 2.0, 2.5]
    N_cuts = [5, 10, 20, 40, 80, 160, 320, 640, 1280]
    curves = []
    for g in gammas:
        lam = ks ** (-g)
        total = np.sum(lam)
        # Analytic infinite tail beyond K_max: K_max^(1-g)/(g-1)
        tail_inf = (K_max ** (1.0 - g)) / (g - 1.0)
        cum = np.cumsum(lam)
        pts = []
        for nc in N_cuts:
            exact_tail = float((total - cum[nc - 1]) + tail_inf)
            integral_approx = float((nc ** (1.0 - g)) / (g - 1.0))
            pts.append({
                "N": nc,
                "exact_tail": exact_tail,
                "integral": integral_approx,
                "log10_N": round(math.log10(nc), 4),
                "log10_err": round(math.log10(exact_tail), 4),
            })
        # Empirical log-log slope over N in [40, 1280]
        xs = np.array([p["log10_N"] for p in pts if p["N"] >= 40])
        ys = np.array([p["log10_err"] for p in pts if p["N"] >= 40])
        slope = float(np.polyfit(xs, ys, 1)[0])
        curves.append({
            "gamma": g,
            "theory_slope": round(-(g - 1.0), 3),
            "empirical_slope": round(slope, 3),
            "points": pts,
        })
    # Also first 28 bars for gamma = 1.6 visual bar spectrum
    bars_28 = [round(float((k ** -1.6)), 5) for k in range(1, 29)]
    return {"curves": curves, "bars_gamma_1_6": bars_28}


def build_kaplan_vs_chinchilla():
    """Compare Kaplan (2020) vs Chinchilla (2022) trajectories and published Gopher vs Chinchilla results."""
    # Compute C from 1e19 to 1e25 FLOPs
    C_grid = np.logspace(19.0, 25.0, 40)
    # Chinchilla rule of thumb: D = 20*N => C = 6*N*(20*N) = 120*N^2 => N = sqrt(C/120), D = 20*N
    chin_line = []
    # Kaplan (2020): N ~ C^0.73, D ~ C^0.27 anchored near GPT-3/Gopher regime (at C = 5.76e23, N ~ 280B, D ~ 340B)
    C_anchor = 5.76e23
    N_kap_anchor = 2.8e11
    kap_line = []
    for C in C_grid:
        N_c = math.sqrt(C / 120.0)
        D_c = 20.0 * N_c
        chin_line.append([round(math.log10(N_c), 4), round(math.log10(D_c), 4)])

        N_k = N_kap_anchor * ((C / C_anchor) ** 0.73)
        D_k = C / (6.0 * N_k)
        kap_line.append([round(math.log10(N_k), 4), round(math.log10(D_k), 4)])

    models = {
        "gopher": {
            "name": "Gopher",
            "params_B": 280.0,
            "tokens_T": 0.30,
            "tokens_per_param": round(300.0 / 280.0, 2),
            "mmlu": 60.0,
            "log10_N": round(math.log10(280e9), 4),
            "log10_D": round(math.log10(300e9), 4),
        },
        "chinchilla": {
            "name": "Chinchilla",
            "params_B": 70.0,
            "tokens_T": 1.40,
            "tokens_per_param": round(1400.0 / 70.0, 1),
            "mmlu": 67.5,
            "log10_N": round(math.log10(70e9), 4),
            "log10_D": round(math.log10(1.4e12), 4),
        },
        "gpt3": {
            "name": "GPT-3",
            "params_B": 175.0,
            "tokens_T": 0.30,
            "tokens_per_param": round(300.0 / 175.0, 2),
            "mmlu": 43.9,
            "log10_N": round(math.log10(175e9), 4),
            "log10_D": round(math.log10(300e9), 4),
        },
    }
    return {
        "chinchilla_line": chin_line,
        "kaplan_line": kap_line,
        "models": models,
        "kaplan_exponents": {"alpha_N": 0.076, "alpha_D": 0.095, "alpha_C": 0.050, "a": 0.73, "b": 0.27},
        "chinchilla_exponents": {"a_combined": 0.50, "b_combined": 0.50, "tokens_per_param": 20},
    }


def build_inference_economics():
    """Total lifecycle FLOPs C_total(N) = 6*N*D_train(N; L0) + 2*N*D_infer for fixed target loss L0."""
    # Fix target quality L0 = 2.04 on Chinchilla loss surface
    L0 = 2.04
    dL0 = L0 - CHIN_E  # 0.35
    N_min = (CHIN_A / dL0) ** (1.0 / CHIN_ALPHA) * 1.15
    logN = np.linspace(math.log10(N_min), 11.4, 90)
    scenarios = [
        ("仅看训练 (D_inf = 0)", 0.0),
        ("中等推理 (10T 推理词元)", 1e13),
        ("海量推理 (100T 推理词元)", 1e14),
    ]
    curves = []
    for label_str, D_inf in scenarios:
        pts = []
        best_N = None
        best_C = float("inf")
        best_Dtrain = None
        for ln in logN:
            N = 10.0 ** ln
            rem = dL0 - CHIN_A * (N ** (-CHIN_ALPHA))
            if rem <= 1e-6:
                continue
            D_tr = (CHIN_B / rem) ** (1.0 / CHIN_BETA)
            C_tot = 6.0 * N * D_tr + 2.0 * N * D_inf
            if C_tot < best_C:
                best_C = C_tot
                best_N = N
                best_Dtrain = D_tr
            pts.append([round(float(ln), 4), round(float(math.log10(C_tot)), 4)])
        curves.append({
            "label": label_str,
            "D_infer": D_inf,
            "best_N_B": round(best_N / 1e9, 2),
            "best_Dtrain_T": round(best_Dtrain / 1e12, 2),
            "best_tok_per_param": round(best_Dtrain / best_N, 1),
            "best_log10_N": round(math.log10(best_N), 4),
            "best_log10_C": round(math.log10(best_C), 4),
            "points": pts,
        })
    return {
        "target_loss": L0,
        "curves": curves,
        "llama3_8b": {
            "params_B": 8.0,
            "chinchilla_tokens_T": 0.16,
            "actual_tokens_T": 15.0,
            "tokens_per_param": 1875,
            "overtrain_ratio": round(15.0 / 0.16, 1),
        },
    }


def build_data_wall():
    """Muennighoff et al. (NeurIPS 2023) effective data saturation & Epoch AI (ICML 2024) data stock."""
    R_D_star = 15.39
    epochs = np.linspace(1.0, 64.0, 80)
    eff_curve = []
    for ep in epochs:
        R_D = ep - 1.0
        D_eff_ratio = 1.0 + R_D_star * (1.0 - math.exp(-R_D / R_D_star))
        eff_curve.append([round(float(ep), 3), round(float(D_eff_ratio), 4)])

    # Check exact benchmark milestones
    def _deff(ep):
        rd = ep - 1.0
        return 1.0 + R_D_star * (1.0 - math.exp(-rd / R_D_star))

    milestones = {
        "ep_4_eff": round(_deff(4.0), 2),
        "ep_4_retention_pct": round(100.0 * _deff(4.0) / 4.0, 1),
        "ep_16_eff": round(_deff(16.0), 2),
        "ep_16_retention_pct": round(100.0 * _deff(16.0) / 16.0, 1),
        "ep_64_eff": round(_deff(64.0), 2),
        "ep_64_retention_pct": round(100.0 * _deff(64.0) / 64.0, 1),
        "asymptotic_cap": round(1.0 + R_D_star, 2),
    }

    # Loss vs Compute bending under fixed unique data U_D = 100B vs 1T vs unlimited (wide C=1e21..1e26)
    C_vals = np.logspace(21.0, 26.0, 56)
    bending_curves = []
    for name, U_D in [("无限新数据 (Chinchilla 理想)", None), ("U_D = 1T 唯一词元", 1e12), ("U_D = 100B 唯一词元", 1e11)]:
        pts = []
        for C in C_vals:
            N_opt, D_opt, _, _, _ = chinchilla_opt_nd(C)
            if U_D is None:
                D_eff = D_opt
            else:
                if D_opt <= U_D:
                    D_eff = D_opt
                else:
                    R_D = (D_opt / U_D) - 1.0
                    D_eff = U_D * (1.0 + R_D_star * (1.0 - math.exp(-R_D / R_D_star)))
            loss = chinchilla_loss(N_opt, D_eff)
            pts.append([round(math.log10(C), 4), round(loss, 4)])
        bending_curves.append({"name": name, "U_D": U_D, "points": pts})

    return {
        "R_D_star": R_D_star,
        "eff_curve": eff_curve,
        "milestones": milestones,
        "bending_curves": bending_curves,
        "epoch_ai_stock_T": 300,
        "epoch_ai_window": "2026–2032",
    }


def build_bio_scaling():
    """Act IV: ESM-2 protein scaling (published milestones) + deterministic single-cell scaling simulation."""
    # Published ESM-2 scale family (Lin et al., Science 2023)
    # Note: 8M..15B parameter scales; CAMEO/CASP14 TM-score trajectory illustrates structural emergence
    # (published headline benchmarks: ESM-2 8M PPL ~12.7 -> 15B ~3.6; ESMFold 3B CAMEO TM 0.83 / CASP14 0.68)
    esm2_scales = [
        {"name": "8M", "log10_N": 6.903, "N_M": 8},
        {"name": "35M", "log10_N": 7.544, "N_M": 35},
        {"name": "150M", "log10_N": 8.176, "N_M": 150},
        {"name": "650M", "log10_N": 8.813, "N_M": 650},
        {"name": "3B", "log10_N": 9.477, "N_M": 3000},
        {"name": "15B", "log10_N": 10.176, "N_M": 15000},
    ]
    # Smooth power-law fit anchored strictly at published 8M (~12.7) and 15B (~3.6) perplexity endpoints
    # plus published ESMFold 3B CAMEO (0.83) / CASP14 (0.68) benchmarks
    p0, p1 = 12.7, 3.6
    log_min, log_max = 6.903, 10.176
    for s in esm2_scales:
        u = (s["log10_N"] - log_min) / (log_max - log_min)
        # Log-linear interpolation between 12.7 and 3.6
        ppl = p0 * ((p1 / p0) ** u)
        s["ppl_schematic"] = round(float(ppl), 2)
    # Published emergence milestones
    protein_published = {
        "esm2_8m_ppl": 12.7,
        "esm2_15b_ppl": 3.6,
        "esmfold_3b_cameo_tm": 0.83,
        "esmfold_3b_casp14_tm": 0.68,
        "metagenomic_structures_M": 617,
        "cheng_2024_models": 300,
        "cheng_2024_seqs_M": 939,
    }

    # Deterministic single-cell scaling simulation (teaching illustration, seed 20264602):
    # Compares:
    #  1) Clean low-E diverse text-like regime: E = 0.25, full unique data
    #  2) Redundant noisy single-cell atlas: E_shot = 0.68 (high UMI dropout/shot noise) + effective states saturate at U_cells = 1.5M
    #  3) Diverse perturbation + deep sequencing single-cell regime: E_deep = 0.42 + effective states 12x larger (U_cells = 18M)
    cells_grid = np.logspace(4.0, 8.0, 45)  # 10k cells to 100M cells
    sc_text_ref = []
    sc_redundant = []
    sc_diverse = []

    def _eff_cells(c, u_cap, r_star=6.0):
        if c <= u_cap:
            return c
        r = (c / u_cap) - 1.0
        return u_cap * (1.0 + r_star * (1.0 - math.exp(-r / r_star)))

    for c in cells_grid:
        lc = round(math.log10(c), 4)
        # Clean low-E reference
        loss_clean = 0.22 + 8.5 * (c ** (-0.28))
        # Noisy redundant atlas (high shot noise floor 0.68 + saturates after ~500k unique states)
        c_eff_red = _eff_cells(c, 5e5, r_star=4.0)
        loss_red = 0.68 + 8.5 * (c_eff_red ** (-0.28))
        # Diverse perturbation + deeper sequencing (lower shot noise floor 0.40 + 20x higher diversity cap 10M)
        c_eff_div = _eff_cells(c, 1.5e7, r_star=6.0)
        loss_div = 0.40 + 8.5 * (c_eff_div ** (-0.28))
        sc_text_ref.append([lc, round(loss_clean, 4)])
        sc_redundant.append([lc, round(loss_red, 4)])
        sc_diverse.append([lc, round(loss_div, 4)])

    # Check exact numerical drop from 1M to 100M cells (100x more cells!)
    idx_1m = int(np.argmin(np.abs(cells_grid - 1e6)))
    idx_100m = len(cells_grid) - 1
    red_gain_pct = round(100.0 * (sc_redundant[idx_1m][1] - sc_redundant[idx_100m][1]) / sc_redundant[idx_1m][1], 1)
    div_gain_pct = round(100.0 * (sc_diverse[idx_1m][1] - sc_diverse[idx_100m][1]) / sc_diverse[idx_1m][1], 1)

    return {
        "esm2_scales": esm2_scales,
        "protein_published": protein_published,
        "single_cell_sim": {
            "clean_ref": sc_text_ref,
            "redundant_noisy": sc_redundant,
            "diverse_deep": sc_diverse,
            "E_shot_floor": 0.68,
            "E_deep_floor": 0.40,
            "red_1m_to_100m_drop_pct": red_gain_pct,
            "div_1m_to_100m_drop_pct": div_gain_pct,
        },
    }


def main():
    data = {
        "zipf": build_zipf_data(),
        "lagrange": build_lagrange_and_envelope(),
        "spectrum": build_spectrum_origin(),
        "kaplan_chinchilla": build_kaplan_vs_chinchilla(),
        "inference_econ": build_inference_economics(),
        "data_wall": build_data_wall(),
        "bio_scaling": build_bio_scaling(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    lg = data["lagrange"]
    sp = data["spectrum"]["curves"]
    inf = data["inference_econ"]["curves"]
    dw = data["data_wall"]["milestones"]
    sc = data["bio_scaling"]["single_cell_sim"]

    print(f"Wrote verified S4E06 simulation data -> {OUT_PATH}", flush=True)
    print(f"  Chinchilla Lagrange (C=1e22): N*={lg['N_star']/1e9:.2f}B, D*={lg['D_star']/1e9:.1f}B, L*={lg['L_star']:.4f}", flush=True)
    print(f"  Exponents: a={lg['a_opt']}, b={lg['b_opt']}, envelope={lg['envelope_exp']}, balance={lg['balance_val']}", flush=True)
    for c in sp:
        print(f"  Spectrum gamma={c['gamma']}: theory slope={c['theory_slope']}, empirical={c['empirical_slope']}", flush=True)
    for c in inf:
        print(f"  Lifecycle [{c['label']}]: N*={c['best_N_B']}B, D_train*={c['best_Dtrain_T']}T ({c['best_tok_per_param']} tok/param)", flush=True)
    print(f"  Data Wall (R_D*=15.39): 4 ep -> {dw['ep_4_eff']}x ({dw['ep_4_retention_pct']}%), 64 ep -> {dw['ep_64_eff']}x ({dw['ep_64_retention_pct']}%), cap={dw['asymptotic_cap']}x", flush=True)
    print(f"  Single-cell sim (1M->100M cells): redundant drop={sc['red_1m_to_100m_drop_pct']}%, diverse drop={sc['div_1m_to_100m_drop_pct']}%", flush=True)


if __name__ == "__main__":
    main()
