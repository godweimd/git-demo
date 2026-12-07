"""Deterministic numerical verification for S5E07 (Correlation & Regression Analysis).

Every statistic, sum of squares, t-interval, confidence/prediction band, residual diagnostic,
AI regression example, and 54-participant ANCOVA result shown on screen or narrated in S5E07
is computed and cross-checked here so visuals, narration, and DESCRIPTION.md stay 100% consistent.

All clinical trial and AI benchmark datasets are fictitious teaching datasets; Center 1 Control
(C1-C01..C06) and Center 1 Low-dose (C1-L01..C06) reuse S5E01/S5E03/S5E04/S5E05 identically.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..S5E03_confidence_intervals.sim_check import _t_cdf_scalar, _t_ppf
from ..S5E04_parametric_hypothesis_testing.sim_check import CONTROL as C1_CONTROL, LOW as C1_LOW

ALPHA = 0.05

# ---------------------------------------------------------------------------
# Shared 54-participant fictitious 3-center trial (3 centers x 3 arms x 6 = 54)
# Format: (participant_id, center, arm, baseline, followup)
# Center 1 Control & Low-dose match S5E01/S5E03/S5E04/S5E05 bit-for-bit.
# ---------------------------------------------------------------------------
CONTROL_18: Tuple[Tuple[str, int, str, int, int], ...] = (
    # Center 1 (exact S5E04/S5E05 values: changes = -6,-4,-4,-3,-1,0)
    ("C1-C01", 1, "C", 54, 48),
    ("C1-C02", 1, "C", 48, 44),
    ("C1-C03", 1, "C", 56, 52),
    ("C1-C04", 1, "C", 51, 48),
    ("C1-C05", 1, "C", 53, 52),
    ("C1-C06", 1, "C", 49, 49),
    # Center 2
    ("C2-C01", 2, "C", 40, 41),
    ("C2-C02", 2, "C", 44, 42),
    ("C2-C03", 2, "C", 47, 47),
    ("C2-C04", 2, "C", 55, 51),
    ("C2-C05", 2, "C", 59, 53),
    ("C2-C06", 2, "C", 63, 59),
    # Center 3
    ("C3-C01", 3, "C", 39, 39),
    ("C3-C02", 3, "C", 43, 45),
    ("C3-C03", 3, "C", 46, 44),
    ("C3-C04", 3, "C", 52, 51),
    ("C3-C05", 3, "C", 58, 56),
    ("C3-C06", 3, "C", 62, 57),
)

LOW_18: Tuple[Tuple[str, int, str, int, int], ...] = (
    # Center 1 (exact S5E01/S5E03/S5E04/S5E05 values: changes = -3,-1,1,3,5,7)
    ("C1-L01", 1, "L", 52, 49),
    ("C1-L02", 1, "L", 48, 47),
    ("C1-L03", 1, "L", 55, 56),
    ("C1-L04", 1, "L", 50, 53),
    ("C1-L05", 1, "L", 47, 52),
    ("C1-L06", 1, "L", 51, 58),
    # Center 2
    ("C2-L01", 2, "L", 39, 44),
    ("C2-L02", 2, "L", 42, 46),
    ("C2-L03", 2, "L", 45, 50),
    ("C2-L04", 2, "L", 56, 56),
    ("C2-L05", 2, "L", 60, 61),
    ("C2-L06", 2, "L", 64, 62),
    # Center 3
    ("C3-L01", 3, "L", 40, 42),
    ("C3-L02", 3, "L", 44, 49),
    ("C3-L03", 3, "L", 46, 48),
    ("C3-L04", 3, "L", 54, 57),
    ("C3-L05", 3, "L", 58, 60),
    ("C3-L06", 3, "L", 61, 64),
)

HIGH_18: Tuple[Tuple[str, int, str, int, int], ...] = (
    # Center 1
    ("C1-H01", 1, "H", 45, 53),
    ("C1-H02", 1, "H", 49, 57),
    ("C1-H03", 1, "H", 53, 58),
    ("C1-H04", 1, "H", 50, 60),
    ("C1-H05", 1, "H", 56, 62),
    ("C1-H06", 1, "H", 58, 65),
    # Center 2
    ("C2-H01", 2, "H", 41, 49),
    ("C2-H02", 2, "H", 44, 54),
    ("C2-H03", 2, "H", 48, 55),
    ("C2-H04", 2, "H", 55, 63),
    ("C2-H05", 2, "H", 60, 65),
    ("C2-H06", 2, "H", 64, 69),
    # Center 3
    ("C3-H01", 3, "H", 42, 52),
    ("C3-H02", 3, "H", 46, 53),
    ("C3-H03", 3, "H", 51, 59),
    ("C3-H04", 3, "H", 54, 60),
    ("C3-H05", 3, "H", 59, 66),
    ("C3-H06", 3, "H", 63, 68),
)

ALL_54: Tuple[Tuple[str, int, str, int, int], ...] = CONTROL_18 + LOW_18 + HIGH_18


def simple_linear_regression(x: Sequence[float], y: Sequence[float], alpha: float = ALPHA) -> Dict[str, Any]:
    """Exact OLS simple linear regression + correlation + inference diagnostics."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    n = len(xa)
    df = n - 2
    xbar = float(np.mean(xa))
    ybar = float(np.mean(ya))
    dx = xa - xbar
    dy = ya - ybar
    lxx = float(np.sum(dx * dx))
    lyy = float(np.sum(dy * dy))
    lxy = float(np.sum(dx * dy))

    sx = math.sqrt(lxx / (n - 1))
    sy = math.sqrt(lyy / (n - 1))
    r = lxy / math.sqrt(lxx * lyy)
    r2 = r * r

    b1 = lxy / lxx
    b0 = ybar - b1 * xbar
    yhat = b0 + b1 * xa
    resid = ya - yhat

    sst = lyy
    ssr = float(np.sum((yhat - ybar) ** 2))
    sse = float(np.sum(resid * resid))
    assert math.isclose(sst, ssr + sse, rel_tol=1e-11, abs_tol=1e-9)
    assert math.isclose(r2, ssr / sst, rel_tol=1e-11, abs_tol=1e-9)
    assert math.isclose(b1, r * (sy / sx), rel_tol=1e-11, abs_tol=1e-11)
    assert abs(float(np.sum(resid))) < 1e-10
    assert abs(float(np.sum(xa * resid))) < 1e-9

    se2 = sse / df
    se = math.sqrt(se2)
    se_b1 = se / math.sqrt(lxx)
    se_b0 = se * math.sqrt(1.0 / n + (xbar * xbar) / lxx)

    t_crit = _t_ppf(1.0 - alpha / 2.0, df)
    t_b1 = b1 / se_b1
    t_r = r * math.sqrt(df) / math.sqrt(1.0 - r2)
    assert math.isclose(t_b1, t_r, rel_tol=1e-11, abs_tol=1e-11)
    p_b1 = 2.0 * _t_cdf_scalar(-abs(t_b1), df)

    ci_b1 = (b1 - t_crit * se_b1, b1 + t_crit * se_b1)
    ci_b0 = (b0 - t_crit * se_b0, b0 + t_crit * se_b0)

    def intervals_at(x0: float) -> Dict[str, float]:
        y0 = b0 + b1 * x0
        lev = 1.0 / n + ((x0 - xbar) ** 2) / lxx
        se_mean = se * math.sqrt(lev)
        se_pred = se * math.sqrt(1.0 + lev)
        half_ci = t_crit * se_mean
        half_pi = t_crit * se_pred
        return {
            "x0": float(x0),
            "yhat": float(y0),
            "se_mean": float(se_mean),
            "se_pred": float(se_pred),
            "half_ci": float(half_ci),
            "half_pi": float(half_pi),
            "ci": (float(y0 - half_ci), float(y0 + half_ci)),
            "pi": (float(y0 - half_pi), float(y0 + half_pi)),
        }

    return {
        "n": n,
        "df": df,
        "x": xa.tolist(),
        "y": ya.tolist(),
        "xbar": xbar,
        "ybar": ybar,
        "lxx": lxx,
        "lyy": lyy,
        "lxy": lxy,
        "sx": sx,
        "sy": sy,
        "r": r,
        "r2": r2,
        "b0": b0,
        "b1": b1,
        "yhat": yhat.tolist(),
        "resid": resid.tolist(),
        "sst": sst,
        "ssr": ssr,
        "sse": sse,
        "se2": se2,
        "se": se,
        "se_b0": se_b0,
        "se_b1": se_b1,
        "t_crit": t_crit,
        "t_b1": t_b1,
        "p_b1": p_b1,
        "ci_b1": ci_b1,
        "ci_b0": ci_b0,
        "intervals_at": intervals_at,
    }


def multiple_linear_regression(X: np.ndarray, y: np.ndarray, names: Sequence[str], alpha: float = ALPHA) -> Dict[str, Any]:
    """Exact OLS multiple linear regression via (X^T X)^{-1} X^T y."""
    n, p = X.shape
    df = n - p
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    yhat = X @ beta
    resid = y - yhat
    ybar = float(np.mean(y))
    sst = float(np.sum((y - ybar) ** 2))
    sse = float(np.sum(resid * resid))
    ssr = sst - sse
    r2 = ssr / sst
    adj_r2 = 1.0 - (sse / df) / (sst / (n - 1))
    se2 = sse / df
    se = math.sqrt(se2)
    cov_beta = se2 * xtx_inv
    se_beta = np.sqrt(np.diag(cov_beta))
    t_crit = _t_ppf(1.0 - alpha / 2.0, df)

    coefs: Dict[str, Dict[str, Any]] = {}
    for idx, name in enumerate(names):
        b = float(beta[idx])
        sb = float(se_beta[idx])
        tv = b / sb
        pv = 2.0 * _t_cdf_scalar(-abs(tv), df)
        coefs[name] = {
            "est": b,
            "se": sb,
            "t": tv,
            "p": pv,
            "ci": (b - t_crit * sb, b + t_crit * sb),
        }

    return {
        "n": n,
        "p": p,
        "df": df,
        "beta": beta.tolist(),
        "se_beta": se_beta.tolist(),
        "yhat": yhat.tolist(),
        "resid": resid.tolist(),
        "sst": sst,
        "ssr": ssr,
        "sse": sse,
        "r2": r2,
        "adj_r2": adj_r2,
        "se2": se2,
        "se": se,
        "t_crit": t_crit,
        "coefs": coefs,
    }


# ---------------------------------------------------------------------------
# 1. Core §11.1 & §11.2 dataset: All 18 Low-dose participants (Baseline X -> Follow-up Y)
# ---------------------------------------------------------------------------
LOW_X = tuple(row[3] for row in LOW_18)
LOW_Y = tuple(row[4] for row in LOW_18)
LOW_REG = simple_linear_regression(LOW_X, LOW_Y)
LOW_AT_50 = LOW_REG["intervals_at"](50.0)
LOW_AT_62 = LOW_REG["intervals_at"](62.0)

# Swap X and Y to demonstrate regression asymmetry vs r symmetry
LOW_REG_YX = simple_linear_regression(LOW_Y, LOW_X)

# ---------------------------------------------------------------------------
# 2. Nonlinear zero-correlation counterexample (U-shaped parabola, n=13)
# ---------------------------------------------------------------------------
NONLIN_X = tuple(float(k) for k in range(-6, 7))
NONLIN_Y = tuple(0.28 * (x * x) - 3.5 for x in NONLIN_X)
NONLIN_R = float(np.corrcoef(NONLIN_X, NONLIN_Y)[0, 1])

# ---------------------------------------------------------------------------
# 3. AI Evaluation Regression (n = 24 fictitious RAG benchmark queries)
# X = retrieved context semantic similarity (0.25 .. 0.93)
# Y = human-calibrated answer quality score (0 .. 100)
# ---------------------------------------------------------------------------
AI_POINTS: Tuple[Tuple[float, float], ...] = (
    (0.26, 44.0), (0.30, 56.5), (0.33, 45.0), (0.36, 59.0),
    (0.40, 49.5), (0.43, 64.5), (0.46, 55.0), (0.49, 69.0),
    (0.52, 57.5), (0.55, 71.5), (0.58, 59.0), (0.61, 75.5),
    (0.64, 65.5), (0.67, 79.0), (0.70, 67.5), (0.73, 82.0),
    (0.75, 70.5), (0.78, 86.0), (0.81, 74.5), (0.84, 87.5),
    (0.86, 89.0), (0.89, 77.5), (0.91, 92.5), (0.94, 84.5),
)
AI_X = tuple(p[0] for p in AI_POINTS)
AI_Y = tuple(p[1] for p in AI_POINTS)
AI_REG = simple_linear_regression(AI_X, AI_Y)
AI_AT_75 = AI_REG["intervals_at"](0.75)
AI_AT_90 = AI_REG["intervals_at"](0.90)

# ---------------------------------------------------------------------------
# 4. §11.3 Multiple Linear Regression on all 54 trial participants
# Unadjusted: Y = b0 + b_low * I_low + b_high * I_high
# Adjusted:   Y = b0 + b_base * X + b_low * I_low + b_high * I_high
# Interaction check: add X*I_low and X*I_high to verify parallel slopes
# ---------------------------------------------------------------------------
_ALL_X = np.array([row[3] for row in ALL_54], dtype=float)
_ALL_Y = np.array([row[4] for row in ALL_54], dtype=float)
_I_LOW = np.array([1.0 if row[2] == "L" else 0.0 for row in ALL_54], dtype=float)
_I_HIGH = np.array([1.0 if row[2] == "H" else 0.0 for row in ALL_54], dtype=float)
_ONES = np.ones(len(ALL_54), dtype=float)

MLR_UNADJ = multiple_linear_regression(
    np.column_stack([_ONES, _I_LOW, _I_HIGH]),
    _ALL_Y,
    names=("intercept", "low_vs_ctrl", "high_vs_ctrl"),
)

MLR_ADJ = multiple_linear_regression(
    np.column_stack([_ONES, _ALL_X, _I_LOW, _I_HIGH]),
    _ALL_Y,
    names=("intercept", "baseline", "low_vs_ctrl", "high_vs_ctrl"),
)

MLR_INTER = multiple_linear_regression(
    np.column_stack([_ONES, _ALL_X - np.mean(_ALL_X), _I_LOW, _I_HIGH, (_ALL_X - np.mean(_ALL_X)) * _I_LOW, (_ALL_X - np.mean(_ALL_X)) * _I_HIGH]),
    _ALL_Y,
    names=("intercept", "baseline_c", "low_vs_ctrl", "high_vs_ctrl", "x_by_low", "x_by_high"),
)

# Arm-level summary stats for all 54 participants
ARM_SUMMARY = {}
for arm_code, rows in (("C", CONTROL_18), ("L", LOW_18), ("H", HIGH_18)):
    bx = np.array([r[3] for r in rows], dtype=float)
    fy = np.array([r[4] for r in rows], dtype=float)
    ch = fy - bx
    ARM_SUMMARY[arm_code] = {
        "n": len(rows),
        "mean_base": float(np.mean(bx)),
        "mean_fup": float(np.mean(fy)),
        "mean_chg": float(np.mean(ch)),
        "sd_fup": float(np.std(fy, ddof=1)),
    }

# ---------------------------------------------------------------------------
# 5. Galton (1886) illustrative scatter cloud (seed 18860707, slope ~ 2/3)
# ---------------------------------------------------------------------------
_RNG_G = np.random.default_rng(18860707)
_G_MID = _RNG_G.normal(68.3, 1.85, size=140)
_G_CHILD = 68.3 + (2.0 / 3.0) * (_G_MID - 68.3) + _RNG_G.normal(0.0, 1.90, size=140)
GALTON_PTS = [(round(float(mx), 2), round(float(cy), 2)) for mx, cy in zip(_G_MID, _G_CHILD)]
GALTON_REG = simple_linear_regression(_G_MID, _G_CHILD)

# ---------------------------------------------------------------------------
# 6. Residual diagnostic stylized bad patterns (curved & funnel)
# ---------------------------------------------------------------------------
_RNG_DIAG = np.random.default_rng(20265702)
DIAG_FITTED = np.linspace(42.0, 64.0, 24)
DIAG_CURVE_E = -0.055 * ((DIAG_FITTED - 53.0) ** 2) + 2.2 + _RNG_DIAG.normal(0.0, 0.55, size=24)
DIAG_FUNNEL_E = _RNG_DIAG.normal(0.0, 1.0, size=24) * (0.45 + 0.22 * (DIAG_FITTED - 42.0))


def verify_all() -> Dict[str, Any]:
    # 1. Exact reuse of S5E04 Center 1 Control & Low-dose
    assert tuple((r[0], r[3], r[4]) for r in CONTROL_18[:6]) == C1_CONTROL
    assert tuple((r[0], r[3], r[4]) for r in LOW_18[:6]) == C1_LOW
    assert len(ALL_54) == 54

    # 2. Core Low-dose regression checks
    assert LOW_REG["n"] == 18 and LOW_REG["df"] == 16
    assert abs(NONLIN_R) < 1e-12
    assert LOW_AT_50["half_pi"] > 3.5 * LOW_AT_50["half_ci"]
    assert LOW_AT_62["half_ci"] > LOW_AT_50["half_ci"]

    # 3. ANCOVA parallel slopes check (interactions not significant)
    assert MLR_INTER["coefs"]["x_by_low"]["p"] > 0.20
    assert MLR_INTER["coefs"]["x_by_high"]["p"] > 0.20
    # Baseline adjustment shrinks residual SE and boosts R^2 markedly
    assert MLR_ADJ["se"] < 0.65 * MLR_UNADJ["se"]
    assert MLR_ADJ["r2"] > 0.80

    summary = {
        "low_18": {
            "n": LOW_REG["n"],
            "df": LOW_REG["df"],
            "xbar": round(LOW_REG["xbar"], 4),
            "ybar": round(LOW_REG["ybar"], 4),
            "lxx": round(LOW_REG["lxx"], 4),
            "lyy": round(LOW_REG["lyy"], 4),
            "lxy": round(LOW_REG["lxy"], 4),
            "sx": round(LOW_REG["sx"], 4),
            "sy": round(LOW_REG["sy"], 4),
            "r": round(LOW_REG["r"], 4),
            "r2": round(LOW_REG["r2"], 4),
            "b0": round(LOW_REG["b0"], 4),
            "b1": round(LOW_REG["b1"], 4),
            "sst": round(LOW_REG["sst"], 4),
            "ssr": round(LOW_REG["ssr"], 4),
            "sse": round(LOW_REG["sse"], 4),
            "se2": round(LOW_REG["se2"], 4),
            "se": round(LOW_REG["se"], 4),
            "se_b1": round(LOW_REG["se_b1"], 4),
            "t_crit": round(LOW_REG["t_crit"], 4),
            "t_b1": round(LOW_REG["t_b1"], 4),
            "p_b1": LOW_REG["p_b1"],
            "ci_b1": [round(v, 4) for v in LOW_REG["ci_b1"]],
            "at_50": {k: (round(v, 4) if isinstance(v, float) else [round(z, 4) for z in v]) for k, v in LOW_AT_50.items()},
            "at_62": {k: (round(v, 4) if isinstance(v, float) else [round(z, 4) for z in v]) for k, v in LOW_AT_62.items()},
            "max_abs_resid": round(max(abs(e) for e in LOW_REG["resid"]), 4),
            "swap_b1_xy": round(LOW_REG_YX["b1"], 4),
        },
        "ai_24": {
            "n": AI_REG["n"],
            "df": AI_REG["df"],
            "r": round(AI_REG["r"], 4),
            "r2": round(AI_REG["r2"], 4),
            "b0": round(AI_REG["b0"], 4),
            "b1": round(AI_REG["b1"], 4),
            "se": round(AI_REG["se"], 4),
            "se_b1": round(AI_REG["se_b1"], 4),
            "t_b1": round(AI_REG["t_b1"], 4),
            "p_b1": AI_REG["p_b1"],
            "ci_b1": [round(v, 4) for v in AI_REG["ci_b1"]],
            "at_75": {k: (round(v, 4) if isinstance(v, float) else [round(z, 4) for z in v]) for k, v in AI_AT_75.items()},
            "at_90": {k: (round(v, 4) if isinstance(v, float) else [round(z, 4) for z in v]) for k, v in AI_AT_90.items()},
        },
        "mlr_54": {
            "arm_summary": ARM_SUMMARY,
            "unadj": {
                "r2": round(MLR_UNADJ["r2"], 4),
                "se": round(MLR_UNADJ["se"], 4),
                "df": MLR_UNADJ["df"],
                "coefs": {
                    k: {"est": round(v["est"], 4), "se": round(v["se"], 4), "t": round(v["t"], 4), "p": v["p"], "ci": [round(z, 4) for z in v["ci"]]}
                    for k, v in MLR_UNADJ["coefs"].items()
                },
            },
            "adj": {
                "r2": round(MLR_ADJ["r2"], 4),
                "adj_r2": round(MLR_ADJ["adj_r2"], 4),
                "se": round(MLR_ADJ["se"], 4),
                "df": MLR_ADJ["df"],
                "coefs": {
                    k: {"est": round(v["est"], 4), "se": round(v["se"], 4), "t": round(v["t"], 4), "p": v["p"], "ci": [round(z, 4) for z in v["ci"]]}
                    for k, v in MLR_ADJ["coefs"].items()
                },
            },
            "interaction_p": {
                "x_by_low": round(MLR_INTER["coefs"]["x_by_low"]["p"], 4),
                "x_by_high": round(MLR_INTER["coefs"]["x_by_high"]["p"], 4),
            },
        },
        "galton_sim": {
            "n": GALTON_REG["n"],
            "r": round(GALTON_REG["r"], 4),
            "b1": round(GALTON_REG["b1"], 4),
        },
    }
    return summary


if __name__ == "__main__":
    summary = verify_all()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    out = Path(__file__).resolve().parent / "work" / "sim_data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out}")
