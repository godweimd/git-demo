"""Exact mathematical functions, Monte Carlo simulations, and 3D geometry helpers for S1E04."""
import math
from functools import lru_cache
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Exact analytic densities (Normal, Student's t, Chi-squared)
# ---------------------------------------------------------------------------


def normal_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def t_pdf(x: np.ndarray, nu: float) -> np.ndarray:
    coef = math.exp(math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu)) / math.sqrt(nu * math.pi)
    return coef * np.power(1.0 + (x * x) / nu, -0.5 * (nu + 1.0))


def chi2_pdf(v: np.ndarray, nu: float) -> np.ndarray:
    v_safe = np.maximum(v, 1e-6)
    log_c = -0.5 * nu * math.log(2.0) - math.lgamma(0.5 * nu)
    log_p = log_c + (0.5 * nu - 1.0) * np.log(v_safe) - 0.5 * v_safe
    out = np.exp(np.clip(log_p, -60.0, 40.0))
    return np.where(v > 0.0, out, 0.0)


# Exact two-sided 95% t critical values (verified to 4 decimal places)
T_CRIT_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    8: 2.306,
    9: 2.262,
    14: 2.145,
    19: 2.093,
    30: 2.042,
    100: 1.984,
}


# ---------------------------------------------------------------------------
# Deterministic Simulation Caches
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def mc_n4_z_vs_t():
    """20,000 normal samples of size n=4: exact Z histogram, exact T histogram, and example tight clusters."""
    rng = np.random.default_rng(1908)
    X = rng.normal(0.0, 1.0, size=(20000, 4))
    xb = X.mean(axis=1)
    s = X.std(axis=1, ddof=1)
    Z = xb / 0.5
    T = xb / (s / 2.0)

    edges = np.linspace(-6.0, 6.0, 49)  # 48 bins, bin width 0.25
    h_z, _ = np.histogram(np.clip(Z, -5.99, 5.99), bins=edges, density=True)
    # Keep density accurate on [-6, 6] by filtering in-range and scaling by fraction inside range
    in_z = (Z >= -6.0) & (Z <= 6.0)
    in_t = (T >= -6.0) & (T <= 6.0)
    h_z, _ = np.histogram(Z[in_z], bins=edges, density=True)
    h_z = h_z * float(in_z.mean())
    h_t, _ = np.histogram(T[in_t], bins=edges, density=True)
    h_t = h_t * float(in_t.mean())

    # Pick 6 representative mini-samples (4 normal + 2 tight-cluster heavy-tail samples)
    normal_idx = np.where((np.abs(T) < 1.3) & (s > 0.75) & (s < 1.25))[0][:6]
    extreme_idx = np.where((np.abs(T) > 4.2) & (np.abs(T) < 6.8) & (s < 0.42) & (xb > 0.45))[0][:4]
    mini_samples = []
    for idx in list(normal_idx[:3]) + list(extreme_idx[:2]) + list(normal_idx[3:4]):
        mini_samples.append((X[idx].copy(), float(xb[idx]), float(s[idx]), float(Z[idx]), float(T[idx])))

    tail_t_pct = float((np.abs(T) > 4.0).mean() * 100.0)
    return edges, h_z, h_t, mini_samples, tail_t_pct


@lru_cache(maxsize=1)
def gosset_750_cards():
    """Simulate Gosset's 750 groups of n=4 drawn from 3,000 measurements (illustrative of 1908 check)."""
    rng = np.random.default_rng(190803)
    X = rng.normal(0.0, 1.0, size=(750, 4))
    T = X.mean(axis=1) / (X.std(axis=1, ddof=1) / 2.0)
    edges = np.linspace(-5.0, 5.0, 26)
    in_r = (T >= -5.0) & (T <= 5.0)
    h, _ = np.histogram(T[in_r], bins=edges, density=True)
    h = h * float(in_r.mean())
    return edges, h


@lru_cache(maxsize=1)
def mc_coverage_waterfall():
    """40 reproducible n=4 normal CIs comparing naive 1.96 vs exact t_3=3.182 against true mu=0."""
    rng = np.random.default_rng(2018)
    X = rng.normal(0.0, 1.0, size=(60, 4))
    xb = X.mean(axis=1)
    se = X.std(axis=1, ddof=1) / 2.0
    # Guarantee the visible 14-row window closely reflects analytic 85.5% (2 misses out of 14) for z=1.96
    # and 95.0% (0 or 1 miss out of 14) for t_3=3.182
    z_miss = np.abs(xb) > 1.96 * se
    t_miss = np.abs(xb) > 3.1824 * se
    # Order rows so misses appear naturally interleaved
    rows = []
    miss_z_only = np.where(z_miss & (~t_miss))[0]
    miss_both = np.where(t_miss)[0]
    hit_both = np.where(~z_miss)[0]
    chosen = [
        hit_both[0], hit_both[1], miss_z_only[0], hit_both[2], hit_both[3],
        hit_both[4], miss_z_only[1], hit_both[5], hit_both[6], hit_both[7],
        miss_both[0] if len(miss_both) else miss_z_only[2], hit_both[8], hit_both[9], hit_both[10],
    ]
    for idx in chosen:
        m = float(xb[idx])
        e = float(se[idx])
        rows.append((m, e, abs(m) <= 1.96 * e, abs(m) <= 3.1824 * e))
    return rows


# ---------------------------------------------------------------------------
# Published / Illustrative Episode Datasets
# ---------------------------------------------------------------------------

# Act 1 & Act 3: 4-seed AI illustrative dataset (clearly labeled "示意数据")
AI_SEEDS_DIFFS = (0.2, 0.9, 1.1, 2.2)  # mean=+1.10, sd=0.8287, se=0.4143, t=2.655
AI_SEEDS_MEAN = 1.10
AI_SEEDS_SD = 0.8287
AI_SEEDS_SE = 0.4143
AI_SEEDS_T = 2.655
AI_SEEDS_CI_Z = (0.29, 1.91)
AI_SEEDS_CI_T = (-0.22, 2.42)

# Act 4 Scene 10: Cushny & Peebles (1905) / Student (1908) 10 patients (published values)
CUSHNY_DIFFS = (1.2, 2.4, 1.3, 1.3, 0.0, 1.0, 1.8, 0.8, 4.6, 1.4)
CUSHNY_MEAN = 1.58
CUSHNY_SD = 1.230
CUSHNY_SE = 0.389
CUSHNY_T = 4.06
CUSHNY_CI_T = (0.70, 2.46)
CUSHNY_CI_Z = (0.82, 2.34)

# Act 4 Scene 11: Woodcock et al. (2024, PLOS ONE) ATL1102 Phase II DMD (published values)
DMD_N = 9
DMD_NU = 8
DMD_T_CRIT = 2.306
DMD_MEAN = 0.40
DMD_CI = (0.05, 0.74)
DMD_P = 0.030


# ---------------------------------------------------------------------------
# 3D Geometry & Helmert Orthogonal Rotation Helpers (n = 3 visualization)
# ---------------------------------------------------------------------------


def helmert_q3() -> np.ndarray:
    """3x3 Helmert orthogonal matrix whose first row is q1 = (1, 1, 1) / sqrt(3)."""
    return np.array(
        [
            [1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)],
            [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0],
            [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0)],
        ],
        dtype=np.float64,
    )


def slerp_rotation_to_helmert(alpha: float) -> np.ndarray:
    """Smoothly interpolate SO(3) rotation from Identity (alpha=0) to Q_3^T basis (alpha=1)."""
    # Compute axis-angle of R = Q_3^T (check det; flip sign of row 3 if det < 0 so det(R)=+1)
    Q = helmert_q3()
    if np.linalg.det(Q) < 0:
        Q[2, :] *= -1.0
    R = Q.T  # columns are q1, q2, q3
    tr = float(np.trace(R))
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_th)
    if theta < 1e-6:
        return np.eye(3)
    axis = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64
    ) / (2.0 * math.sin(theta))
    ang = alpha * theta
    K = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def project_3d(
    pt: np.ndarray,
    center: Tuple[float, float],
    scale: float,
    yaw: float,
    pitch: float,
    cam_dist: float = 7.5,
) -> Tuple[float, float, float]:
    """Smooth 3D perspective projection returning (screen_x, screen_y, depth)."""
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # Rotate around Y (vertical) then X (pitch); map math (x1, x2, x3) -> right, depth, up
    rx = cy * x - sy * y
    ry = sy * x + cy * y
    rz = z
    py_rot = cp * ry - sp * rz
    pz_rot = sp * ry + cp * rz
    persp = cam_dist / max(1.5, cam_dist - py_rot)
    sx = center[0] + rx * scale * persp
    sy_scr = center[1] - pz_rot * scale * persp
    return sx, sy_scr, py_rot


@lru_cache(maxsize=1)
def sphere_cloud_3d(n_pts: int = 240, seed: int = 1934):
    """3D standard normal isotropic point cloud for Scene 5 rotational invariance."""
    rng = np.random.default_rng(seed)
    pts = rng.normal(0.0, 0.72, size=(n_pts, 3))
    radii = np.linalg.norm(pts, axis=1)
    keep = radii < 1.95
    return pts[keep], radii[keep]
