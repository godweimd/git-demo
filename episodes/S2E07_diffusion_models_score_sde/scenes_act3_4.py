"""Act 3 & Act 4 animated scenes for S2E07 (Multiscale AI, CFG, RFdiffusion, AlphaFold 3, Season 2 Finale)."""

import math
from functools import lru_cache

import numpy as np
from PIL import Image

from .scenes_act1_2 import _alpha_bar, _beta_t
from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    INK,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_curved_arrow_hi,
    draw_dashed_line,
    formula,
    heading,
    label,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Cached procedural visuals & simulations for Act 3 & Act 4
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _multiscale_totem_image(t_val, size=144):
    """Generate a procedural 'Bell-curve & Rings' emblem denoised at noise level t_val."""
    yy, xx = np.mgrid[0:size, 0:size]
    u = (xx - size * 0.5) / (size * 0.44)
    v = (size * 0.5 - yy) / (size * 0.44)

    # Clean signal: radiant Gaussian bell curve + concentric harmonic rings + crisp vertical axis
    bell_y = 1.25 * np.exp(-1.55 * (u ** 2)) - 0.58
    dist_bell = np.abs(v - bell_y)
    bell_glow = np.exp(-((dist_bell / 0.085) ** 2))
    bell_fill = np.where((v < bell_y) & (v > -0.60), 0.30 * np.exp(-0.7 * (u ** 2)), 0.0)
    r = np.sqrt(u ** 2 + (v + 0.05) ** 2)
    ring1 = 0.65 * np.exp(-(((r - 0.88) / 0.055) ** 2))
    # Fine high-frequency interference ripples inside the bell
    fine = np.where((v < bell_y) & (v > -0.60), 0.22 * (0.5 + 0.5 * np.sin(24.0 * u) * np.cos(20.0 * v)), 0.0)
    base_line = 0.70 * np.exp(-(((v + 0.60) / 0.032) ** 2)) * np.where(np.abs(u) < 1.02, 1.0, 0.0)

    # Compose clean RGB in [0, 1]
    clean_r = np.clip(0.05 + 0.42 * bell_glow + 0.16 * bell_fill + 0.78 * ring1 + 0.45 * fine + 0.30 * base_line, 0.0, 1.0)
    clean_g = np.clip(0.08 + 0.74 * bell_glow + 0.36 * bell_fill + 0.60 * ring1 + 0.72 * fine + 0.42 * base_line, 0.0, 1.0)
    clean_b = np.clip(0.14 + 0.96 * bell_glow + 0.65 * bell_fill + 0.34 * ring1 + 0.52 * fine + 0.56 * base_line, 0.0, 1.0)
    clean = np.stack([clean_r, clean_g, clean_b], axis=-1)

    # Apply progressive coarse-to-fine frequency suppression + additive Gaussian noise at t_val
    rng = np.random.default_rng(7700 + int(round(t_val * 100)))
    ab = _alpha_bar(t_val)
    sa = math.sqrt(ab)
    sn = math.sqrt(max(0.0, 1.0 - ab))

    # Low-pass blur of clean signal for intermediate t so coarse structure appears before fine texture
    if t_val > 0.02:
        # Simple separable Gaussian blur in Fourier domain
        fy = np.fft.fftfreq(size)[:, None]
        fx = np.fft.fftfreq(size)[None, :]
        freq2 = fx ** 2 + fy ** 2
        sigma_f = max(0.04, 0.48 * (1.0 - t_val) + 0.03)
        lp = np.exp(-freq2 / (2.0 * sigma_f * sigma_f))
        blurred = np.empty_like(clean)
        for ch in range(3):
            blurred[:, :, ch] = np.fft.ifft2(np.fft.fft2(clean[:, :, ch]) * lp).real
        clean = np.clip(blurred, 0.0, 1.0)

    noise = rng.normal(0.5, 0.28, size=clean.shape)
    mixed = np.clip(sa * clean + sn * noise, 0.0, 1.0)
    rgb = (mixed * 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").convert("RGBA")


@lru_cache(maxsize=1)
def _cfg_sim_cache():
    """Exact 2D Classifier-Free Guidance simulation matching sim_check.py (w = 0.0, 1.0, 3.5)."""
    rng = np.random.default_rng(2022)
    n = 900
    x_init = rng.normal(0.0, 1.0, size=(n, 2))
    mu_a = np.array([-1.8, 1.0])
    mu_b = np.array([1.8, -0.8])
    s0 = 0.55

    def score_cond(pts, tc, mu):
        ab = _alpha_bar(tc)
        var_t = ab * (s0 ** 2) + (1.0 - ab)
        return -(pts - math.sqrt(ab) * mu) / var_t

    def score_uncond(pts, tc):
        ab = _alpha_bar(tc)
        sa = math.sqrt(ab)
        var_t = ab * (s0 ** 2) + (1.0 - ab)
        d_a = pts - sa * mu_a
        d_b = pts - sa * mu_b
        la = -0.5 * np.sum(d_a ** 2, axis=-1) / var_t
        lb = -0.5 * np.sum(d_b ** 2, axis=-1) / var_t
        m = np.maximum(la, lb)
        wa = np.exp(la - m)
        wb = np.exp(lb - m)
        z = wa + wb
        return (wa[:, None] * (-d_a / var_t) + wb[:, None] * (-d_b / var_t)) / z[:, None]

    ts = np.linspace(1.0, 0.005, 41)
    out = {}
    for w in (0.0, 1.0, 3.5):
        x = x_init.copy()
        for i in range(len(ts) - 1):
            tc, tn = ts[i], ts[i + 1]
            dt = tn - tc
            b = _beta_t(tc)
            su = score_uncond(x, tc)
            sc = score_cond(x, tc, mu_b)
            s_cfg = su + w * (sc - su)
            x = x + (-0.5 * b * x - 0.5 * b * s_cfg) * dt
        out[w] = x[:320]
    return out


@lru_cache(maxsize=1)
def _rfdiffusion_helix_cache():
    """Precompute 3D coordinates of a two-helix de novo binder and its noisy SE(3) initial cloud."""
    rng = np.random.default_rng(2023)
    # 28 residues forming a sleek alpha-helix hairpin docking into target pocket on the left
    n_res = 28
    clean = np.zeros((n_res, 3), dtype=np.float64)
    for i in range(n_res):
        if i < 13:
            u = i / 12.0
            ang = i * 1.75
            clean[i] = [0.25 + 0.34 * math.cos(ang), -1.35 + 2.55 * u, 0.34 * math.sin(ang)]
        elif i < 16:
            # Hairpin loop
            u = (i - 12) / 4.0
            clean[i] = [0.45 + 0.95 * u, 1.25 + 0.25 * math.sin(u * math.pi), 0.15 * math.cos(u * math.pi)]
        else:
            j = i - 16
            u = j / 11.0
            ang = j * 1.75 + 0.8
            clean[i] = [1.45 + 0.32 * math.cos(ang), 1.15 - 2.35 * u, 0.32 * math.sin(ang)]

    noisy = rng.normal(0.0, 1.55, size=(n_res, 3)) + np.array([0.85, 0.0, 0.0])
    rand_rot = rng.uniform(-math.pi, math.pi, size=(n_res, 2))
    return clean, noisy, rand_rot


# ---------------------------------------------------------------------------
# Scene 8: ai_denoising_multiscale (Coarse-to-fine image denoising + spectra)
# ---------------------------------------------------------------------------


def draw_ai_denoising_multiscale(draw, step, elapsed, t):
    heading(draw, "从粗到细：多尺度生成")
    subheading(draw, "高噪声先定全局轮廓，低噪声精修纹理细节，再借 VAE 潜空间大幅降维", "第三幕 · AI 大模型映射")

    # Top row: 4 denoised frames of the procedural Bell-curve totem (t = 1.0 -> 0.0)
    stages = [
        (1.00, "t = 1.00", "纯高斯噪声", CORAL),
        (0.55, "t = 0.55", "低频轮廓浮现", GOLD),
        (0.22, "t = 0.22", "中频结构成形", BLUE),
        (0.00, "t = 0.00", "高频纹理精修", MINT),
    ]
    n_vis = 1 if step == 0 else (2 if step == 1 else 4)
    img_sz = 130
    gap = 96
    start_x = 130
    img_y = 220
    canvas = getattr(draw, "_canvas", None)

    for i in range(n_vis):
        tv, t_str, desc, accent = stages[i]
        px = start_x + i * (img_sz + gap)
        a = progress(elapsed, 0.65) if (i >= n_vis - 1 and step <= 2) else 1.0

        tile = _multiscale_totem_image(tv, size=img_sz)
        if canvas is not None:
            if a < 0.999:
                tile = tile.copy()
                tile.putalpha(tile.getchannel("A").point(lambda v: int(round(v * a))))
            canvas.alpha_composite(tile, dest=(px, img_y))

        def _frame(d, m, s, _px=px, _accent=accent, _a=a, _i=i):
            d.rectangle((*m(_px, img_y), *m(_px + img_sz, img_y + img_sz)), outline=(*_accent, int(215 * _a)), width=2 * s)
            if _i < n_vis - 1:
                ay = img_y + img_sz / 2
                draw_arrow_hi(d, m(_px + img_sz + 14, ay), m(_px + img_sz + gap - 14, ay), (*MUTED, int(205 * _a)), width=2 * s, head_len=11 * s)

        aa_overlay(draw, (px - 6, img_y - 6, px + img_sz + gap + 6, img_y + img_sz + 6), _frame)

        cx = px + img_sz / 2
        label(draw, (cx, img_y - 14), t_str, 17, color(accent, a), role="math_bold", anchor="ms")
        label(draw, (cx, img_y + img_sz + 14), desc, 16, color(WHITE, a), role="sans_bold", anchor="mt")

    # Bottom left: Spectral recovery curves across reverse time t: 1 -> 0
    ax_box = (116, 444, 676, 566)
    x0, y0, x1, y1 = ax_box
    draw_axis(
        draw,
        ax_box,
        x_ticks=((0.0, "t=1.0 (噪声)"), (0.5, "t=0.5"), (1.0, "t=0.0 (清晰)")),
        y_ticks=((0.0, "0%"), (1.0, "100%")),
        x_label="",
        y_label="频段信噪恢复度",
    )

    p_curv = progress(elapsed, 1.1) if step == 2 else (0.35 if step == 1 else (0.12 if step == 0 else 1.0))

    def _draw_spectra(d, m, s):
        us = np.linspace(0.0, p_curv, 100)
        # Logistic unlock curves for low / mid / high spatial frequencies
        specs = [
            (0.24, 14.0, GOLD, "低频构图"),
            (0.56, 14.0, BLUE, "中频部件"),
            (0.82, 16.0, MINT, "高频纹理"),
        ]
        for center, slope, col, _ in specs:
            pts = []
            for u in us:
                val = 1.0 / (1.0 + math.exp(-slope * (u - center)))
                pts.append(m(x0 + (x1 - x0) * u, y1 - (y1 - y0) * val))
            if len(pts) >= 2:
                d.line(pts, fill=(*col, 240), width=3 * s, joint="curve")

    aa_overlay(draw, (x0 - 4, y0 - 4, x1 + 6, y1 + 4), _draw_spectra)
    # Clean horizontal legend cleanly above the plot so zero text ever touches a curve
    label(draw, (x0 + 218, y0 - 14), "● 低频构图先确立", 14, GOLD, role="sans_bold", anchor="lb")
    label(draw, (x0 + 360, y0 - 14), "● 中频部件成形", 14, BLUE, role="sans_bold", anchor="lb")
    label(draw, (x0 + 484, y0 - 14), "● 高频纹理收尾", 14, MINT, role="sans_bold", anchor="lb")

    # Bottom right: Latent Diffusion bridge (connecting S2E05 VAE, kept cleanly above mascot)
    if step >= 3:
        a3 = progress(elapsed, 0.65)
        rx = 724
        draw.line((rx - 20, 424, rx - 20, 566), fill=FAINT, width=1)
        label(draw, (rx, 426), "潜空间扩散（Stable Diffusion / DiT）", 19, color(VIOLET, a3), role="sans_bold")
        label(draw, (rx, 460), "① 借 S2E05 VAE 编码器压缩百万像素 → 紧凑潜向量 z", 16, color(WHITE, a3))
        label(draw, (rx, 490), "② 在低维潜空间跑同一条扩散 SDE / ODE", 16, color(BLUE, a3))
        label(draw, (rx, 520), "③ 解码器还原高清图像与连贯视频帧", 16, color(MINT, a3))


# ---------------------------------------------------------------------------
# Scene 9: cfg_guidance (Bayes decomposition + Classifier-Free Guidance 2D sim)
# ---------------------------------------------------------------------------


def draw_cfg_guidance(draw, step, elapsed, t):
    heading(draw, "听懂人类指令：CFG 引导")
    subheading(draw, "贝叶斯定理拆解条件分数：无外挂分类器，用权重 w 掌控贴题与多样性", "第三幕 · 条件生成")

    # Step 1+: Bayes decomposition -> CFG formula
    if step >= 1:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        label(draw, (90, 206), "贝叶斯定理（S2E03）取对数求梯度：", 16, color(VIOLET, a1), role="sans_bold")
        formula(
            draw,
            (90, 244),
            r"\nabla_x \log p_t(x \mid c) = \nabla_x \log p_t(x) + \nabla_x \log p_t(c \mid x)",
            22,
            color(WHITE, a1),
            anchor="lm",
        )
    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        label(draw, (644, 206), "Classifier-Free Guidance (Ho & Salimans 2022)：", 16, color(GOLD, a2), role="sans_bold")
        formula(
            draw,
            (644, 244),
            r"\hat{s}_\theta(x, c) = s_\theta(x, ∅) + w\,(s_\theta(x, c) - s_\theta(x, ∅))",
            21,
            color(GOLD, a2),
            anchor="lm",
        )

    # Bottom: 3-panel real 2D CFG simulation (w = 0.0, 1.0, 3.5)
    sim = _cfg_sim_cache()
    panels = [
        (0.0, "w = 0.0（无条件）", "目标峰 B 命中 49.9%", "两峰均分 · 完全无视提示词", CORAL),
        (1.0, "w = 1.0（标准条件）", "目标峰 B 命中 99.9%", "std = 0.54 · 忠实条件后验", BLUE),
        (3.5, "w = 3.5（强 CFG 引导）", "目标峰 B 命中 100.0%", "std = 0.43 · 更锐利贴题", MINT),
    ]
    n_vis = 1 if step <= 1 else (2 if step == 2 else 3)
    pw, ph, gap = 312, 224, 40
    start_x, py0 = 92, 304
    xmin, xmax = -3.8, 3.8
    ymin, ymax = -2.6, 2.6

    for i in range(n_vis):
        w_val, title_s, stat1, stat2, accent = panels[i]
        px0 = start_x + i * (pw + gap)
        px1, py1 = px0 + pw, py0 + ph
        a = progress(elapsed, 0.65) if (i == n_vis - 1 and step >= 2) else 1.0
        pts = sim[w_val]

        def to_px(wx, wy, _px0=px0):
            return (
                _px0 + (wx - xmin) / (xmax - xmin) * pw,
                py1 - (wy - ymin) / (ymax - ymin) * ph,
            )

        def _paint_cfg(d, m, s, _px0=px0, _px1=px1, _pts=pts, _accent=accent, _a=a):
            d.line((*m(_px0, py1), *m(_px1, py1)), fill=(*FAINT, int(190 * _a)), width=2 * s)
            d.line((*m(_px0, py0), *m(_px0, py1)), fill=(*FAINT, int(190 * _a)), width=2 * s)
            # Class A (other) & Class B (prompt target c) circles
            for (mx, my), col, dash in (((-1.8, 1.0), MUTED, True), ((1.8, -0.8), MINT, False)):
                p_tl = to_px(mx - 0.85, my + 0.85)
                p_br = to_px(mx + 0.85, my - 0.85)
                d.ellipse((*m(*p_tl), *m(*p_br)), outline=(*col, int((110 if dash else 190) * _a)), width=2 * s)

            # Scattered generated samples
            for k in range(_pts.shape[0]):
                wx, wy = float(_pts[k, 0]), float(_pts[k, 1])
                if xmin < wx < xmax and ymin < wy < ymax:
                    px, py = to_px(wx, wy)
                    p = m(px, py)
                    r = 2.4 * s
                    d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(*_accent, int(195 * _a)))

        aa_overlay(draw, (px0 - 4, py0 - 4, px1 + 4, py1 + 4), _paint_cfg)

        cx = (px0 + px1) / 2
        label(draw, (cx, py0 - 14), title_s, 18, color(accent, a), role="sans_bold", anchor="ms")
        # In-plot labels for A and target B placed in clean open corners
        ax_pt = to_px(-2.55, 2.30)
        bx_pt = to_px(1.85, 0.92)
        label(draw, (ax_pt[0], ax_pt[1]), "类别 A", 14, color(MUTED, a), anchor="mm")
        label(draw, (bx_pt[0], bx_pt[1]), "提示词目标 B", 14, color(MINT, a), role="sans_bold", anchor="mm")
        label(draw, (cx, py1 + 16), stat1, 16, color(WHITE, a), role="sans_bold", anchor="mt")
        label(draw, (cx, py1 + 40), stat2, 15, color(MUTED, a), anchor="mt")


# ---------------------------------------------------------------------------
# Scene 10: rfdiffusion_design (3D SE(3) protein denoising + Nature 2023 data)
# ---------------------------------------------------------------------------


def draw_rfdiffusion_design(draw, step, elapsed, t):
    heading(draw, "RFdiffusion：从噪声造新蛋白")
    subheading(draw, "Watson et al. (Nature 2023)：在三维刚体空间 SE(3) 反向去噪，从头设计全新结合体", "第四幕 · 生物医药落地")

    clean, noisy, rand_rot = _rfdiffusion_helix_cache()

    # Interpolation factor from noisy cloud (0) -> folded alpha-helix binder (1)
    if step == 0:
        fold = 0.08
    elif step == 1:
        fold = 0.25
    elif step == 2:
        fold = 0.25 + 0.75 * progress(elapsed, 1.6)
    else:
        fold = 1.0

    # Left 3D perspective stage: Target receptor pocket + denoising binder
    cx, cy = 328, 396
    yaw = 0.28 * math.sin(t * 0.45)

    def proj3d(pt):
        x, y, z = pt[0], pt[1], pt[2]
        xr = x * math.cos(yaw) + z * math.sin(yaw)
        zr = -x * math.sin(yaw) + z * math.cos(yaw)
        persp = 4.8 / (4.8 - zr)
        return (cx + (xr - 0.35) * 108.0 * persp, cy - y * 92.0 * persp, zr)

    def _draw_protein(d, m, s):
        # Target receptor concave binding pocket (left blue ribbon/surface arc)
        pocket_pts = []
        for k in range(42):
            ang = math.radians(-78 + 156 * k / 41.0)
            px = -1.65 + 0.95 * math.cos(ang)
            py = 1.55 * math.sin(ang)
            sx, sy, _ = proj3d((px, py, 0.0))
            pocket_pts.append(m(sx, sy))
        # Thick glowing target receptor silhouette
        d.line(pocket_pts, fill=(*BLUE, 60), width=26 * s, joint="curve")
        d.line(pocket_pts, fill=(*BLUE, 215), width=5 * s, joint="curve")

        # Current 3D residue coordinates interpolated between noisy & clean
        cur = (1.0 - fold) * noisy + fold * clean
        # Draw smooth continuous 3D alpha-helix ribbon with depth shading as structure coalesces
        if fold > 0.30:
            ribbon_alpha = min(1.0, (fold - 0.30) / 0.45)
            # Smooth Catmull-Rom / dense helical ribbon interpolation
            dense = []
            for i in range(len(cur) - 1):
                p0 = cur[max(0, i - 1)]
                p1 = cur[i]
                p2 = cur[i + 1]
                p3 = cur[min(len(cur) - 1, i + 2)]
                for sub in range(8):
                    u = sub / 8.0
                    u2, u3 = u * u, u * u * u
                    pt = 0.5 * (
                        (2 * p1)
                        + (-p0 + p2) * u
                        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2
                        + (-p0 + 3 * p1 - 3 * p2 + p3) * u3
                    )
                    dense.append(proj3d(pt))
            dense.append(proj3d(cur[-1]))
            # Soft outer glow ribbon
            pts_all = [m(p[0], p[1]) for p in dense]
            d.line(pts_all, fill=(*MINT, int(68 * ribbon_alpha)), width=15 * s, joint="curve")
            # Depth-shaded segments so front turns shine brighter than back turns
            for j in range(len(dense) - 1):
                z_mid = 0.5 * (dense[j][2] + dense[j + 1][2])
                depth_k = max(0.38, min(1.0, 0.72 + 0.55 * z_mid))
                seg_col = tuple(int(round(c * depth_k)) for c in MINT)
                w_seg = int(round((3.4 + 2.4 * depth_k) * s))
                d.line((*m(dense[j][0], dense[j][1]), *m(dense[j + 1][0], dense[j + 1][1])), fill=(*seg_col, int(245 * ribbon_alpha)), width=w_seg)

        # Draw each residue's SE(3) rigid frame (C-alpha node + tiny local orientation triad)
        for i in range(len(cur)):
            sx, sy, zr = proj3d(cur[i])
            p = m(sx, sy)
            # Local orientation vector shrinks disorder to aligned tangent as fold -> 1
            ang1 = rand_rot[i, 0] * (1.0 - fold) + 0.4 * fold
            len_ax = 11.0 * (1.0 - 0.45 * fold)
            p_u = m(sx + len_ax * math.cos(ang1), sy + len_ax * math.sin(ang1))
            p_v = m(sx - len_ax * math.sin(ang1), sy + len_ax * math.cos(ang1))
            d.line((*p, *p_u), fill=(*GOLD, int(195 * (1.0 - 0.35 * fold))), width=2 * s)
            d.line((*p, *p_v), fill=(*CORAL, int(185 * (1.0 - 0.45 * fold))), width=2 * s)
            r = (4.6 + 0.8 * zr) * s
            dot_col = MINT if fold > 0.65 else (GOLD if fold > 0.30 else CORAL)
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(*dot_col, 240))

        # Interface hydrogen-bond dashed contacts when docked (step == 3)
        if step >= 3:
            a3 = progress(elapsed, 0.65)
            for idx_b, py_t in ((2, -0.95), (6, -0.10), (10, 0.78)):
                p_tar = proj3d((-0.78, py_t, 0.0))[:2]
                p_bin = proj3d(cur[idx_b])[:2]
                draw_dashed_line(d, m(*p_tar), m(*p_bin), (*GOLD, int(225 * a3)), width=2 * s, dash=6 * s, gap=5 * s)

    aa_overlay(draw, (84, 214, 578, 574), _draw_protein)
    label(draw, (170, 232), "致病靶点口袋", 17, BLUE, role="sans_bold", anchor="mm")
    stage_lbl = "纯 SE(3) 噪声云" if fold < 0.3 else ("三维反向去噪中..." if fold < 0.95 else "全新从头设计结合体")
    label(draw, (428, 232), stage_lbl, 17, MINT if fold > 0.9 else GOLD, role="sans_bold", anchor="mm")
    label(draw, (328, 586), "示意动画：3D 坐标高斯噪声 + 刚体旋转噪声同步去噪", 15, MUTED, anchor="mm")

    # Right: Watson et al. (Nature 2023) real experimental data
    rx = 626
    label(draw, (rx, 224), "湿实验结合体命中率对比（Watson et al., Nature 2023）", 19, WHITE, role="sans_bold")

    # Horizontal bar comparison
    bar_x0, bar_max_w = rx, 340
    # Bar 1: Traditional Rosetta physics
    a1 = progress(elapsed, 0.65) if step == 1 else (1.0 if step >= 1 else 0.45)
    label(draw, (bar_x0, 268), "传统物理能量法（Rosetta，同组靶点盲筛）", 16, color(MUTED, a1))
    draw.rectangle((bar_x0, 298, bar_x0 + 18, 326), fill=color(CORAL, a1))
    label(draw, (bar_x0 + 28, 312), "< 1%（往往需测试上万条候选序列）", 16, color(CORAL, a1), role="sans_bold", anchor="lm")

    # Bar 2: RFdiffusion (19% -> ~100x jump)
    if step >= 2:
        a2 = progress(elapsed, 0.85) if step == 2 else 1.0
        label(draw, (bar_x0, 354), "RFdiffusion（5 个靶点 × 仅测 95 条/靶点，全命中）", 16, color(MINT, a2), role="sans_bold")
        bw = int(round(bar_max_w * 0.88 * a2))
        draw.rectangle((bar_x0, 384, bar_x0 + max(4, bw), 416), fill=color(MINT, a2))
        label(draw, (bar_x0 + bw + 14, 400), "19%（提升 ~100×）", 19, color(GOLD, a2), role="sans_bold", anchor="lm")

    if step >= 3:
        a3 = progress(elapsed, 0.70)
        draw.line((rx, 446, 1110, 446), fill=FAINT, width=1)
        label(draw, (rx, 464), "冷冻电镜原子级实测验证（HA 流感血凝素结合体）：", 17, color(BLUE, a3), role="sans_bold")
        label(draw, (rx, 496), "· 无需亲和力成熟即达纳摩尔级结合（~30 nM）", 16, color(WHITE, a3))
        label(draw, (rx, 524), "· 冷冻电镜实测骨架 RMSD 仅 0.63 Å（原子级精度）", 17, color(GOLD, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 11: alphafold3_allatom (All-atom unified diffusion + PoseBusters bars)
# ---------------------------------------------------------------------------


def draw_alphafold3_allatom(draw, step, elapsed, t):
    heading(draw, "AlphaFold 3：全原子扩散")
    subheading(draw, "Abramson et al. (Nature 2024)：抛弃刚体特化框架，全生物分子统一去噪", "第四幕 · 全原子范式")

    # Left: Unified all-atom cloud coalescing into Protein + DNA + Small-Molecule Ligand + Ion
    cx, cy = 326, 396
    coalesce = 0.15 if step == 0 else (0.55 if step == 1 else (progress(elapsed, 1.35) if step == 2 else 1.0))

    def _draw_allatom(d, m, s):
        # Soft cosmic sphere representing unified 3D coordinate space
        rad = 164
        d.ellipse((*m(cx - rad, cy - rad), *m(cx + rad, cy + rad)), fill=(10, 18, 30, 115), outline=(*FAINT, 150), width=2 * s)

        rng = np.random.default_rng(2024)
        # 1) Protein chain arc (Blue)
        prot_clean = np.array([[cx - 108 + 12 * k, cy - 86 + 38 * math.sin(k * 0.65)] for k in range(14)])
        prot_noisy = rng.normal([cx, cy], [92, 92], size=prot_clean.shape)
        prot = (1.0 - coalesce) * prot_noisy + coalesce * prot_clean
        if coalesce > 0.45:
            d.line([m(*p) for p in prot], fill=(*BLUE, int(230 * coalesce)), width=4 * s, joint="curve")
        for p in prot:
            pm = m(*p)
            r = 4.2 * s
            d.ellipse((pm[0] - r, pm[1] - r, pm[0] + r, pm[1] + r), fill=(*BLUE, 240))

        # 2) DNA double-helix fragment (Violet)
        dna1_c = np.array([[cx - 94 + 20 * k, cy + 78 + 18 * math.sin(k * 0.9)] for k in range(10)])
        dna2_c = np.array([[cx - 94 + 20 * k, cy + 78 - 18 * math.sin(k * 0.9)] for k in range(10)])
        dna1_n = rng.normal([cx, cy], [95, 95], size=dna1_c.shape)
        dna2_n = rng.normal([cx, cy], [95, 95], size=dna2_c.shape)
        dna1 = (1.0 - coalesce) * dna1_n + coalesce * dna1_c
        dna2 = (1.0 - coalesce) * dna2_n + coalesce * dna2_c
        if coalesce > 0.50:
            al = int(215 * coalesce)
            d.line([m(*p) for p in dna1], fill=(*VIOLET, al), width=3 * s, joint="curve")
            d.line([m(*p) for p in dna2], fill=(*VIOLET, al), width=3 * s, joint="curve")
            for p1, p2 in zip(dna1, dna2):
                d.line((*m(*p1), *m(*p2)), fill=(*VIOLET, int(125 * coalesce)), width=1 * s)
        for p in np.vstack([dna1, dna2]):
            pm = m(*p)
            r = 3.2 * s
            d.ellipse((pm[0] - r, pm[1] - r, pm[0] + r, pm[1] + r), fill=(*VIOLET, 235))

        # 3) Small-molecule drug hexagonal ring + side group (Gold)
        ring_c = np.array([
            [cx + 64 + 26 * math.cos(k * math.pi / 3.0), cy - 8 + 26 * math.sin(k * math.pi / 3.0)]
            for k in range(6)
        ])
        ring_n = rng.normal([cx, cy], [88, 88], size=ring_c.shape)
        ring = (1.0 - coalesce) * ring_n + coalesce * ring_c
        if coalesce > 0.55:
            pts_r = [m(*p) for p in ring] + [m(*ring[0])]
            d.line(pts_r, fill=(*GOLD, int(240 * coalesce)), width=3 * s)
        for p in ring:
            pm = m(*p)
            r = 4.4 * s
            d.ellipse((pm[0] - r, pm[1] - r, pm[0] + r, pm[1] + r), fill=(*GOLD, 245))

        # 4) Metal catalytic ion (Mint)
        ion_c = np.array([cx + 12.0, cy - 10.0])
        ion_n = np.array([cx - 65.0, cy + 35.0])
        ion = (1.0 - coalesce) * ion_n + coalesce * ion_c
        pm = m(*ion)
        r_i = 6.5 * s
        d.ellipse((pm[0] - r_i, pm[1] - r_i, pm[0] + r_i, pm[1] + r_i), fill=(*MINT, 250))

    aa_overlay(draw, (cx - 174, cy - 174, cx + 174, cy + 174), _draw_allatom)
    label(draw, (cx, 218), "统一 3D 全原子扩散模块（Pairformer → Diffusion）", 17, WHITE, role="sans_bold", anchor="ms")

    # Legend below circle
    leg_y = 582
    label(draw, (148, leg_y), "● 蛋白质", 15, BLUE, role="sans_bold", anchor="mm")
    label(draw, (254, leg_y), "● DNA/RNA", 15, VIOLET, role="sans_bold", anchor="mm")
    label(draw, (376, leg_y), "● 小分子药", 15, GOLD, role="sans_bold", anchor="mm")
    label(draw, (486, leg_y), "● 金属离子", 15, MINT, role="sans_bold", anchor="mm")

    # Right: Architecture shift + PoseBusters real benchmark bars
    rx = 580
    label(draw, (rx, 224), "从 AlphaFold 2 到 AlphaFold 3 的底层跃迁", 19, BLUE, role="sans_bold")
    label(draw, (rx, 256), "AF2：氨基酸刚体框架 + 扭转角（难以统一小分子）", 16, MUTED)
    label(draw, (rx, 284), "AF3：直接对原始原子坐标反向去噪，万物统一建模", 16, MINT, role="sans_bold")

    if step >= 3:
        a3 = progress(elapsed, 0.85)
        draw.line((rx, 324, 1146, 324), fill=FAINT, width=1)
        label(draw, (rx, 342), "PoseBusters 蛋白-配体盲对接成功率（RMSD < 2 Å）", 18, color(WHITE, a3), role="sans_bold")

        bars = [
            ("AlphaFold 3（全原子扩散）", 76.4, MINT),
            ("AutoDock Vina（传统物理对接）", 52.3, GOLD),
            ("RoseTTAFold All-Atom", 42.0, BLUE),
        ]
        max_w = 430
        for idx, (name, pct, col) in enumerate(bars):
            by = 382 + idx * 54
            label(draw, (rx, by), name, 15, color(WHITE if idx == 0 else MUTED, a3), role="sans_bold" if idx == 0 else "sans")
            bw = int(round(max_w * (pct / 100.0) * a3))
            draw.rectangle((rx, by + 24, rx + max(4, bw), by + 44), fill=color(col, a3))
            label(draw, (rx + bw + 12, by + 34), f"{pct:.1f}%", 18, color(col, a3), role="math_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 12: season2_finale (Season 2 Grand Unification Blueprint: S2E01 -> S2E07)
# ---------------------------------------------------------------------------


def draw_season2_finale(draw, step, elapsed, t):
    heading(draw, "第二季全景：七块拼图合龙")
    subheading(draw, "信息、似然与推断：七集百年统计思想，最终汇入同一条生成方程", "第二季终章 · 全景蓝图")

    nodes = [
        ("S2E01", "最大似然", "定下目标", 166, 290, BLUE),
        ("S2E02", "Fisher 信息", "精度天花板", 352, 290, BLUE),
        ("S2E03", "贝叶斯先验", "正则与引导", 538, 290, VIOLET),
        ("S2E04", "熵与 KL 散度", "分布标尺", 724, 290, CORAL),
        ("S2E05", "EM 与 ELBO", "变分下界", 910, 290, MINT),
        ("S2E06", "MCMC / 朗之万", "避开 Z 采样", 1096, 290, GOLD),
    ]
    hub_x, hub_y = 630, 496

    a0 = progress(elapsed, 0.75) if step == 0 else 1.0
    a1 = progress(elapsed, 0.85) if step == 1 else (0.0 if step == 0 else 1.0)

    def _draw_map(d, m, s):
        # Subtle sequential spine across S2E01 -> S2E06
        for i in range(len(nodes) - 1):
            x1, y1 = nodes[i][3] + 68, nodes[i][4]
            x2, y2 = nodes[i + 1][3] - 68, nodes[i + 1][4]
            draw_arrow_hi(d, m(x1, y1), m(x2, y2), (*FAINT, int(210 * a0)), width=2 * s, head_len=8 * s)

        # Converging golden arcs into S2E07 hub on step 1
        if step >= 1:
            for _, _, _, nx, ny, col in nodes:
                ctrl_x = (nx + hub_x) * 0.5
                ctrl_y = 416
                draw_curved_arrow_hi(
                    d,
                    m(nx, ny + 44),
                    m(ctrl_x, ctrl_y),
                    m(hub_x + (nx - hub_x) * 0.24, hub_y - 54),
                    (*col, int(195 * a1)),
                    width=2 * s,
                    head_len=10 * s,
                )

        # Draw upper 6 wider capsule-ellipse nodes so labels have generous padding
        for idx, (_, _, _, nx, ny, col) in enumerate(nodes):
            al = a0 if idx < 4 else (a1 if step >= 1 else a0 * 0.45)
            rx_n, ry_n = 66, 42
            d.ellipse((*m(nx - rx_n, ny - ry_n), *m(nx + rx_n, ny + ry_n)), fill=(*col, int(28 * al)), outline=(*col, int(235 * al)), width=2 * s)

        # Draw S2E07 grand finale central ellipse (wide enough for generous text padding)
        if step >= 1:
            rx_h, ry_h = 304, 56
            d.ellipse(
                (*m(hub_x - rx_h, hub_y - ry_h), *m(hub_x + rx_h, hub_y + ry_h)),
                fill=(*GOLD, int(34 * a1)),
                outline=(*GOLD, int(245 * a1)),
                width=3 * s,
            )

    aa_overlay(draw, (84, 214, 1188, 580), _draw_map)

    for idx, (ep, title_s, sub_s, nx, ny, col) in enumerate(nodes):
        al = a0 if idx < 4 else (a1 if step >= 1 else a0 * 0.45)
        label(draw, (nx, ny - 14), ep, 15, color(col, al), role="math_bold", anchor="mm")
        label(draw, (nx, ny + 10), title_s, 15, color(WHITE, al), role="sans_bold", anchor="mm")
        label(draw, (nx, ny - 60), sub_s, 14, color(MUTED, al), anchor="ms")

    if step >= 1:
        label(draw, (hub_x, hub_y - 16), "S2E07 · 扩散模型与 Score SDE", 22, color(GOLD, a1), role="sans_bold", anchor="mm")
        label(draw, (hub_x, hub_y + 18), "ELBO 训练分数场  +  贝叶斯引导  =  从纯噪声创造新世界", 15, color(WHITE, a1), anchor="mm")


# ---------------------------------------------------------------------------
# Scene 13: outro (Minimalist pure-black philosophy + Season 3 teaser)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.85) if step == 0 else 1.0
    # Subtle golden score-arrow horizon accent
    def _accent(d, m, s):
        d.line((*m(390, 392), *m(890, 392)), fill=(*GOLD, int(150 * a0)), width=2 * s)
        # Tiny symmetric converging dots
        for k in (-3, -2, -1, 1, 2, 3):
            px = 640 + k * 66
            r = 2.6 * s
            p = m(px, 392)
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(*BLUE, int(165 * a0)))
        pc = m(640, 392)
        rc = 4.5 * s
        d.ellipse((pc[0] - rc, pc[1] - rc, pc[0] + rc, pc[1] + rc), fill=(*GOLD, int(235 * a0)))

    aa_overlay(draw, (370, 376, 910, 410), _accent)

    label(
        draw,
        (640, 316),
        "熵增抹平了万物，",
        40,
        color(WHITE, a0),
        role="serif_heavy",
        anchor="mm",
    )
    label(
        draw,
        (640, 366),
        "而对数密度的梯度，替时间留下了回家的路标。",
        34,
        color(GOLD, a0),
        role="serif_heavy",
        anchor="mm",
    )

    if step >= 1:
        a1 = progress(elapsed, 0.75)
        label(
            draw,
            (640, 452),
            "第二季《信息、似然与推断》圆满收官",
            22,
            color(BLUE, a1),
            role="sans_bold",
            anchor="mm",
        )
        label(
            draw,
            (640, 494),
            "第三季预告：检验、因果与生命科学  ·  S3E01《女士品茶与假设检验的百年之争》",
            18,
            color(MUTED, a1),
            anchor="mm",
        )
