"""Deterministic numerical & statistical verification for S5E08 (Experimental Design).

Every number shown on screen, narrated in episode_audio.py, or cited in DESCRIPTION.md
is computed and asserted here so visuals, narration, and release copy stay 100% consistent.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via Lentz continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc_reg(b, a, 1.0 - x)

    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(ln_bt) / a

    # Lentz's algorithm for continued fraction
    fpmin = 1e-30
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        # Even step
        num = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + num * d
        c = 1.0 + num / c
        if abs(d) < fpmin:
            d = fpmin
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        # Odd step
        num = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + num * d
        c = 1.0 + num / c
        if abs(d) < fpmin:
            d = fpmin
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return front * h


def f_sf(val: float, d1: int, d2: int) -> float:
    """Exact upper-tail survival function P(F_{d1,d2} >= val)."""
    if val <= 0.0:
        return 1.0
    x = d2 / (d2 + d1 * val)
    return _betainc_reg(0.5 * d2, 0.5 * d1, x)


def f_ppf(q: float, d1: int, d2: int) -> float:
    """Inverse CDF (quantile) of F_{d1, d2} via bisection."""
    lo, hi = 0.0, 1.0
    while 1.0 - f_sf(hi, d1, d2) < q:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 1.0 - f_sf(mid, d1, d2) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def f_pdf(x: np.ndarray, d1: int, d2: int) -> np.ndarray:
    a, b = float(d1), float(d2)
    out = np.zeros_like(x, dtype=float)
    mask = x > 0
    xm = x[mask]
    log_beta = math.lgamma(0.5 * a) + math.lgamma(0.5 * b) - math.lgamma(0.5 * (a + b))
    log_num = 0.5 * a * math.log(a / b) + (0.5 * a - 1.0) * np.log(xm)
    log_den = 0.5 * (a + b) * np.log1p((a / b) * xm)
    out[mask] = np.exp(log_num - log_den - log_beta)
    return out


# Standard L4(2^3) orthogonal array: rows of (A, B, C) in {1, 2}
L4_DESIGN: List[Tuple[int, int, int]] = [
    (1, 1, 1),
    (1, 2, 2),
    (2, 1, 2),
    (2, 2, 1),
]


def _analyze_l4_single(y_vals: List[float]) -> Dict[str, Any]:
    """Compute range analysis & saturated ANOVA for a single-replicate L4(2^3)."""
    y = np.asarray(y_vals, dtype=float)
    assert len(y) == 4
    grand = float(np.mean(y))
    ss_total = float(np.sum((y - grand) ** 2))
    factors = {}
    for col_idx, name in enumerate(("A", "B", "C")):
        lvl1 = [float(y[i]) for i, row in enumerate(L4_DESIGN) if row[col_idx] == 1]
        lvl2 = [float(y[i]) for i, row in enumerate(L4_DESIGN) if row[col_idx] == 2]
        k1, k2 = sum(lvl1), sum(lvl2)
        m1, m2 = k1 / 2.0, k2 / 2.0
        diff = m2 - m1
        r_val = abs(diff)
        ss = 2.0 * (m1 - grand) ** 2 + 2.0 * (m2 - grand) ** 2
        factors[name] = {
            "K1": round(k1, 4),
            "K2": round(k2, 4),
            "mean1": round(m1, 4),
            "mean2": round(m2, 4),
            "diff_2_minus_1": round(diff, 4),
            "R": round(r_val, 4),
            "SS": round(ss, 4),
            "df": 1,
            "best_level": 2 if m2 >= m1 else 1,
        }
    ss_sum = sum(f["SS"] for f in factors.values())
    assert abs(ss_sum - ss_total) < 1e-9
    return {
        "y": [float(v) for v in y],
        "grand_mean": round(grand, 4),
        "SS_total": round(ss_total, 4),
        "df_total": 3,
        "df_error": 0,
        "SS_error": 0.0,
        "factors": factors,
    }


def _analyze_l4_replicated(replicates: List[List[float]]) -> Dict[str, Any]:
    """Compute ANOVA with pure error for a balanced r-replicate L4(2^3)."""
    assert len(replicates) == 4
    r = len(replicates[0])
    assert all(len(cell) == r for cell in replicates) and r >= 2
    n_total = 4 * r
    all_y = np.array([v for cell in replicates for v in cell], dtype=float)
    grand = float(np.mean(all_y))
    cell_means = [float(np.mean(cell)) for cell in replicates]
    ss_total = float(np.sum((all_y - grand) ** 2))
    ss_error = float(sum(sum((v - m) ** 2 for v in cell) for cell, m in zip(replicates, cell_means)))
    df_error = 4 * (r - 1)
    ms_error = ss_error / df_error

    f_crit_05 = f_ppf(0.95, 1, df_error)
    f_crit_01 = f_ppf(0.99, 1, df_error)

    factors = {}
    for col_idx, name in enumerate(("A", "B", "C")):
        lvl1 = [v for i, row in enumerate(L4_DESIGN) if row[col_idx] == 1 for v in replicates[i]]
        lvl2 = [v for i, row in enumerate(L4_DESIGN) if row[col_idx] == 2 for v in replicates[i]]
        m1 = float(np.mean(lvl1))
        m2 = float(np.mean(lvl2))
        diff = m2 - m1
        r_val = abs(diff)
        ss = len(lvl1) * (m1 - grand) ** 2 + len(lvl2) * (m2 - grand) ** 2
        f_stat = ss / ms_error
        p_val = f_sf(f_stat, 1, df_error)
        factors[name] = {
            "mean1": round(m1, 4),
            "mean2": round(m2, 4),
            "diff_2_minus_1": round(diff, 4),
            "R": round(r_val, 4),
            "SS": round(ss, 4),
            "df": 1,
            "MS": round(ss, 4),
            "F": round(f_stat, 4),
            "p": round(p_val, 6),
            "sig_05": bool(p_val < 0.05),
            "best_level": 2 if m2 >= m1 else 1,
        }

    ss_check = sum(f["SS"] for f in factors.values()) + ss_error
    assert abs(ss_check - ss_total) < 1e-9

    return {
        "r": r,
        "N": n_total,
        "replicates": replicates,
        "cell_means": [round(m, 4) for m in cell_means],
        "grand_mean": round(grand, 4),
        "SS_total": round(ss_total, 4),
        "df_total": n_total - 1,
        "SS_error": round(ss_error, 4),
        "df_error": df_error,
        "MS_error": round(ms_error, 4),
        "F_crit_05": round(f_crit_05, 4),
        "F_crit_01": round(f_crit_01, 4),
        "factors": factors,
    }


def compute_all_data() -> Dict[str, Any]:
    # 1. Orthogonality & Aliasing check on coded L4(2^3)
    coded = np.array([[-1 if lvl == 1 else 1 for lvl in row] for row in L4_DESIGN], dtype=int)
    a_col, b_col, c_col = coded[:, 0], coded[:, 1], coded[:, 2]
    ab_col = a_col * b_col
    assert int(np.dot(a_col, b_col)) == 0
    assert int(np.dot(a_col, c_col)) == 0
    assert int(np.dot(b_col, c_col)) == 0
    assert np.array_equal(c_col, -ab_col), "Expected C = -A*B in standard L4(2^3)"

    # 2. Core worked example from CHANNEL_ROADMAP.md: y = (10, 14, 18, 26)
    core_single = _analyze_l4_single([10.0, 14.0, 18.0, 26.0])
    assert core_single["grand_mean"] == 17.0
    assert core_single["factors"]["A"]["R"] == 10.0
    assert core_single["factors"]["B"]["R"] == 6.0
    assert core_single["factors"]["C"]["R"] == 2.0
    assert core_single["SS_total"] == 140.0
    assert core_single["factors"]["A"]["SS"] == 100.0
    assert core_single["factors"]["B"]["SS"] == 36.0
    assert core_single["factors"]["C"]["SS"] == 4.0

    # Two indistinguishable true worlds on L4(2^3) producing exact (10, 14, 18, 26)
    all_8 = [(a, b, c) for a in (1, 2) for b in (1, 2) for c in (1, 2)]
    world1_y = []  # y = 17 + 5A + 3B - 1C + 0*AB
    world2_y = []  # y = 17 + 5A + 3B + 0*C + 1*AB
    for a, b, c in all_8:
        ca, cb, cc = (-1 if a == 1 else 1), (-1 if b == 1 else 1), (-1 if c == 1 else 1)
        world1_y.append(17 + 5 * ca + 3 * cb - 1 * cc)
        world2_y.append(17 + 5 * ca + 3 * cb + 1 * ca * cb)
    for row, y_obs in zip(L4_DESIGN, [10, 14, 18, 26]):
        idx = all_8.index(row)
        assert world1_y[idx] == y_obs and world2_y[idx] == y_obs

    # 3. Replicated L4(2^3) (r=2, N=8) unlocking pure error & ANOVA F-tests
    core_rep = _analyze_l4_replicated([[9.0, 11.0], [12.0, 16.0], [17.0, 19.0], [24.0, 28.0]])
    assert core_rep["cell_means"] == [10.0, 14.0, 18.0, 26.0]
    assert core_rep["SS_error"] == 20.0
    assert core_rep["df_error"] == 4
    assert core_rep["MS_error"] == 5.0
    assert core_rep["factors"]["A"]["F"] == 40.0
    assert core_rep["factors"]["B"]["F"] == 14.4
    assert core_rep["factors"]["C"]["F"] == 1.6
    assert core_rep["factors"]["A"]["sig_05"] is True
    assert core_rep["factors"]["B"]["sig_05"] is True
    assert core_rep["factors"]["C"]["sig_05"] is False

    # 4. AI binary config screening (Reranker A, Context B, Prompt C)
    ai_single = _analyze_l4_single([68.0, 71.0, 77.0, 84.0])
    assert ai_single["factors"]["A"]["diff_2_minus_1"] == 11.0
    assert ai_single["factors"]["B"]["diff_2_minus_1"] == 5.0
    assert ai_single["factors"]["C"]["diff_2_minus_1"] == -2.0
    ai_confirmation = {
        "combo": (2, 2, 2),
        "label": "开重排 · 16k · 结构化",
        "additive_pred": 82.0,  # 75 + 5.5 + 2.5 - 1.0 = 82.0
        "observed": 86.0,       # true synergy AB (+2) + true C (+1) lifts it above 84.0!
    }

    # 5. Biostatistics imaging calibration workflow: Exposure(A), Smoothing(B), Threshold(C)
    # Untested optimum A2 B1 C1 (120ms, weak smoothing, low threshold) predicted at 90.0!
    bio_rep = _analyze_l4_replicated([[79.0, 81.0], [68.0, 72.0], [85.0, 87.0], [82.0, 86.0]])
    assert bio_rep["cell_means"] == [80.0, 70.0, 86.0, 84.0]
    assert bio_rep["grand_mean"] == 80.0
    assert bio_rep["factors"]["A"]["R"] == 10.0
    assert bio_rep["factors"]["B"]["R"] == 6.0
    assert bio_rep["factors"]["C"]["R"] == 4.0
    assert bio_rep["MS_error"] == 5.0
    assert bio_rep["factors"]["A"]["F"] == 40.0
    assert bio_rep["factors"]["B"]["F"] == 14.4
    assert bio_rep["factors"]["C"]["F"] == 6.4
    bio_confirmation = {
        "combo": (2, 1, 1),
        "label": "120 ms · 弱平滑 · 低阈值",
        "additive_pred": 90.0,  # 80 + 5 + 3 + 2 = 90.0
        "replicates": [89.0, 91.0],
        "mean": 90.0,
    }

    # 6. F(1, 4) curve for plotting
    fx = np.linspace(0.05, 44.0, 260)
    # Note: F(1,4) diverges near 0, clamp display y in scenes
    fy = f_pdf(fx, 1, 4)

    return {
        "l4_design": [list(r) for r in L4_DESIGN],
        "l4_coded": coded.tolist(),
        "ab_product": ab_col.tolist(),
        "all_8_corners": [list(r) for r in all_8],
        "world1_y": world1_y,
        "world2_y": world2_y,
        "core_single": core_single,
        "core_rep": core_rep,
        "ai_screening": {
            "analysis": ai_single,
            "confirmation": ai_confirmation,
        },
        "biostat_workflow": {
            "analysis": bio_rep,
            "confirmation": bio_confirmation,
        },
        "f14_curve": {
            "x": [round(float(v), 4) for v in fx],
            "y": [round(float(v), 6) for v in fy],
            "crit_05": round(core_rep["F_crit_05"], 4),
            "crit_01": round(core_rep["F_crit_01"], 4),
        },
    }


def main() -> None:
    data = compute_all_data()
    cs = data["core_single"]
    cr = data["core_rep"]
    ai = data["ai_screening"]["analysis"]
    bio = data["biostat_workflow"]["analysis"]

    print("=== S5E08 Numerical Verification ===")
    print(f"Core L4(2^3) single replicate y = {cs['y']} (mean={cs['grand_mean']}, SS_T={cs['SS_total']})")
    for k in ("A", "B", "C"):
        f = cs["factors"][k]
        print(f"  Factor {k}: K1={f['K1']}, K2={f['K2']}, m1={f['mean1']}, m2={f['mean2']}, R={f['R']}, SS={f['SS']}")

    print(f"\nCore L4(2^3) x 2 replicates (N={cr['N']}, SS_e={cr['SS_error']}, df_e={cr['df_error']}, MS_e={cr['MS_error']}, F_0.05={cr['F_crit_05']}):")
    for k in ("A", "B", "C"):
        f = cr["factors"][k]
        print(f"  Factor {k}: SS={f['SS']}, F={f['F']:.2f}, p={f['p']:.4f}, sig={f['sig_05']}")

    print(f"\nAI Screening L4(2^3) y = {ai['y']} (mean={ai['grand_mean']}):")
    for k in ("A", "B", "C"):
        f = ai["factors"][k]
        print(f"  Factor {k}: m1={f['mean1']}, m2={f['mean2']}, diff={f['diff_2_minus_1']:+.1f}, R={f['R']}")

    print(f"\nBiostat Workflow L4(2^3) x 2 replicates (cell_means={bio['cell_means']}, MS_e={bio['MS_error']}):")
    for k in ("A", "B", "C"):
        f = bio["factors"][k]
        print(f"  Factor {k}: m1={f['mean1']}, m2={f['mean2']}, R={f['R']}, F={f['F']:.2f}, p={f['p']:.4f}, sig={f['sig_05']}")

    out = Path(__file__).resolve().parent / "work" / "sim_data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved simulation cache: {out}")


if __name__ == "__main__":
    main()
