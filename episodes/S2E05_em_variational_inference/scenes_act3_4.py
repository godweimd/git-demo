"""Act 3 & Act 4 animated scenes for S2E05 (VAE, reparameterization, diffusion ELBO, scVI, takeaway & outro)."""

import math
from functools import lru_cache

import numpy as np

import cinekit as ck

from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    HEIGHT,
    INK,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    WIDTH,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    formula,
    heading,
    label,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Cached real numerical data (100% consistent with sim_check.py)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _scvi_sim():
    """180-cell (3 cell types x 2 batches) teaching simulation matching sim_check.py."""
    rng_sc = np.random.default_rng(2025)
    centers = np.array([[-2.2, -1.2], [2.1, -1.1], [0.1, 2.2]])
    batch_shift = np.array([2.5, -1.4])
    z_list, raw_list, ctype_list, batch_list = [], [], [], []
    for c in range(3):
        for b in range(2):
            pts_z = centers[c] + rng_sc.normal(0, 0.42, size=(30, 2))
            pts_raw = pts_z * 0.72 + (batch_shift * (0.5 if b == 1 else -0.5)) + rng_sc.normal(0, 0.25, size=(30, 2))
            z_list.append(pts_z)
            raw_list.append(pts_raw)
            ctype_list.append(np.full(30, c))
            batch_list.append(np.full(30, b))
    return (
        np.vstack(raw_list),
        np.vstack(z_list),
        np.concatenate(ctype_list),
        np.concatenate(batch_list),
    )


@lru_cache(maxsize=1)
def _vae_latent_clouds():
    """Two contrasting 2D latent spaces: no-KL islands vs KL-regularized unit Gaussian cloud."""
    rng = np.random.default_rng(77)
    # 3 isolated clusters far apart with dead zones between them
    iso_centers = [(-2.3, -1.7), (2.2, -1.6), (0.1, 2.1)]
    reg_centers = [(-0.82, -0.55), (0.82, -0.50), (0.04, 0.85)]
    iso_pts, reg_pts, cls = [], [], []
    for k in range(3):
        base = rng.normal(0, 1.0, size=(24, 2))
        iso_pts.append(base * 0.30 + iso_centers[k])
        reg_pts.append(base * 0.48 + reg_centers[k])
        cls.append(np.full(24, k))
    return np.vstack(iso_pts), np.vstack(reg_pts), np.concatenate(cls)


# ---------------------------------------------------------------------------
# Scene 8: vae_arch (Kingma & Welling 2013 VAE pipeline + latent space tug-of-war)
# ---------------------------------------------------------------------------


def draw_vae_arch(draw, step, elapsed, t):
    heading(draw, "VAE：把变分推断装进神经网络")
    subheading(draw, "Kingma & Welling (2013)：用编码器一步预测近似后验参数", "第三幕 · AI 与大模型")

    a_step = progress(elapsed, 0.60)

    # Top half: sleek frameless neural pipeline x -> Encoder phi -> (mu, sigma) -> z -> Decoder theta -> x_hat
    cy = 282

    def _paint_pipeline(d, m, s):
        # Input node x
        d.ellipse((*m(112, cy - 28), *m(168, cy + 28)), fill=(16, 28, 46, 235), outline=(*BLUE, 240), width=3 * s)

        # Encoder trapezoid (VIOLET)
        enc_a = 1.0 if step >= 1 else 0.55
        enc_poly = [m(228, cy - 48), m(382, cy - 26), m(382, cy + 26), m(228, cy + 48)]
        d.polygon(enc_poly, fill=(*VIOLET, int(38 * enc_a)), outline=(*VIOLET, int(235 * enc_a)))
        d.line(enc_poly + [enc_poly[0]], fill=(*VIOLET, int(235 * enc_a)), width=2 * s)
        draw_arrow_hi(d, m(172, cy), m(222, cy), (*BLUE, int(230 * enc_a)), width=3 * s, head_len=11 * s)

        # Bottleneck parameters (mu, sigma) & latent z
        if step >= 1:
            b_a = a_step if step == 1 else 1.0
            draw_arrow_hi(d, m(386, cy - 14), m(446, cy - 24), (*GOLD, int(230 * b_a)), width=2 * s, head_len=10 * s)
            draw_arrow_hi(d, m(386, cy + 14), m(446, cy + 24), (*GOLD, int(230 * b_a)), width=2 * s, head_len=10 * s)
            # mu & sigma pills
            d.rounded_rectangle((*m(452, cy - 44), *m(536, cy - 6)), radius=10 * s, fill=(32, 26, 14, int(235 * b_a)), outline=(*GOLD, int(235 * b_a)), width=2 * s)
            d.rounded_rectangle((*m(452, cy + 6), *m(536, cy + 44)), radius=10 * s, fill=(32, 26, 14, int(235 * b_a)), outline=(*GOLD, int(235 * b_a)), width=2 * s)

        if step >= 2:
            c_a = a_step if step == 2 else 1.0
            draw_arrow_hi(d, m(540, cy - 24), m(596, cy - 6), (*GOLD, int(235 * c_a)), width=2 * s, head_len=10 * s)
            draw_arrow_hi(d, m(540, cy + 24), m(596, cy + 6), (*GOLD, int(235 * c_a)), width=2 * s, head_len=10 * s)
            # Latent z circle with gentle pulse
            rp = 28 + 2.2 * math.sin(t * 2.8)
            d.ellipse((*m(628 - rp, cy - rp), *m(628 + rp, cy + rp)), fill=(38, 30, 12, int(235 * c_a)), outline=(*GOLD, int(245 * c_a)), width=3 * s)

            # Decoder trapezoid (MINT)
            dec_poly = [m(716, cy - 26), m(870, cy - 48), m(870, cy + 48), m(716, cy + 26)]
            d.polygon(dec_poly, fill=(*MINT, int(36 * c_a)), outline=(*MINT, int(235 * c_a)))
            d.line(dec_poly + [dec_poly[0]], fill=(*MINT, int(235 * c_a)), width=2 * s)
            draw_arrow_hi(d, m(660, cy), m(710, cy), (*GOLD, int(235 * c_a)), width=3 * s, head_len=11 * s)

            # Output x_hat
            draw_arrow_hi(d, m(874, cy), m(928, cy), (*MINT, int(235 * c_a)), width=3 * s, head_len=11 * s)
            d.ellipse((*m(934, cy - 28), *m(990, cy + 28)), fill=(14, 34, 28, int(235 * c_a)), outline=(*MINT, int(245 * c_a)), width=3 * s)

    aa_overlay(draw, (96, 212, 1020, 354), _paint_pipeline)

    label(draw, (140, cy), "x", 28, BLUE, role="math_bold", anchor="mm")
    label(draw, (305, cy - 10), "编码器", 20, VIOLET, role="sans_bold", anchor="mm")
    formula(draw, (305, cy + 16), r"q_\phi(z \mid x)", 17, WHITE, anchor="mm", color_map={"q": GOLD, "z": GOLD, "x": BLUE, "φ": VIOLET})

    if step >= 1:
        b_a = a_step if step == 1 else 1.0
        formula(draw, (494, cy - 25), r"\mu_\phi(x)", 19, color(GOLD, b_a), anchor="mm", color_map={"μ": GOLD, "φ": VIOLET, "x": BLUE})
        formula(draw, (494, cy + 25), r"\sigma_\phi(x)", 19, color(GOLD, b_a), anchor="mm", color_map={"σ": GOLD, "φ": VIOLET, "x": BLUE})
    if step >= 2:
        c_a = a_step if step == 2 else 1.0
        label(draw, (628, cy), "z", 28, color(GOLD, c_a), role="math_bold", anchor="mm")
        label(draw, (793, cy - 10), "解码器", 20, color(MINT, c_a), role="sans_bold", anchor="mm")
        formula(draw, (793, cy + 16), r"p_\theta(x \mid z)", 17, color(WHITE, c_a), anchor="mm", color_map={"p": MINT, "x": BLUE, "z": GOLD, "θ": MINT})
        label(draw, (962, cy), "x̂", 28, color(MINT, c_a), role="math_bold", anchor="mm")

    # Bottom half: ELBO objective on left + 2D latent space morphing on right
    if step >= 2:
        c_a = a_step if step == 2 else 1.0
        label(draw, (88, 386), "端到端优化目标（同一条 ELBO）：", 19, color(MUTED, c_a), role="sans_bold")
        formula(
            draw,
            (88, 438),
            r"\mathcal{L}_{\text{VAE}} = \mathbb{E}_{q_\phi}[\log p_\theta(x|z)] - D_{\text{KL}}(q_\phi(z|x) ‖ N(0,I))",
            20,
            color(WHITE, c_a),
            color_map={"p": MINT, "x": BLUE, "q": GOLD, "z": GOLD, "θ": MINT, "φ": VIOLET, "D": CORAL},
        )
        label(draw, (88, 490), "• 摊销推断：所有样本共享编码器权重 φ，一次前向即可推断", 17, color(VIOLET, c_a))
        label(draw, (88, 522), "• 闭式 KL：高斯到标准正态的 KL 有解析公式，零采样误差", 17, color(CORAL, c_a))

    if step >= 3:
        iso_pts, reg_pts, cls = _vae_latent_clouds()
        # Smoothly morph from isolated islands (no KL) -> regularized continuous unit Gaussian
        morph = ck.smoothstep(0.3, 2.2, elapsed)
        pal = (BLUE, GOLD, MINT)
        box = (786, 376, 1076, 566)
        bx0, by0, bx1, by1 = box
        cx_l, cy_l = (bx0 + bx1) / 2, (by0 + by1) / 2

        def _paint_latent(d, m, s):
            # Subtle axes
            d.line((*m(bx0 + 16, cy_l), *m(bx1 - 16, cy_l)), fill=(*FAINT, 140), width=1 * s)
            d.line((*m(cx_l, by0 + 12), *m(cx_l, by1 - 12)), fill=(*FAINT, 140), width=1 * s)
            # Standard normal 1-sigma & 2-sigma contour rings fading in with KL
            if morph > 0.05:
                for rad_u, al in ((36, 150), (68, 95)):
                    d.ellipse((*m(cx_l - rad_u, cy_l - rad_u), *m(cx_l + rad_u, cy_l + rad_u)),
                              outline=(*CORAL, int(al * morph)), width=2 * s)
            # Morphing latent points
            pts_now = iso_pts * (1.0 - morph) + reg_pts * morph
            for i, (pt, k) in enumerate(zip(pts_now, cls)):
                px = cx_l + float(pt[0]) * 38.0
                py = cy_l - float(pt[1]) * 32.0
                d.ellipse((*m(px - 3.6, py - 3.6), *m(px + 3.6, py + 3.6)), fill=(*pal[int(k)], 225))

        aa_overlay(draw, (bx0 - 6, by0 - 6, bx1 + 6, by1 + 6), _paint_latent)
        state_txt = "无 KL：离散孤岛（采样死区）" if morph < 0.45 else "加 KL：揉进 N(0,I) 连续流形"
        state_col = CORAL if morph < 0.45 else MINT
        label(draw, (cx_l, by0 - 8), state_txt, 17, state_col, role="sans_bold", anchor="ms")


# ---------------------------------------------------------------------------
# Scene 9: reparam_trick (Blocked vs Reparameterized graph + 21.1x variance bar)
# ---------------------------------------------------------------------------


def draw_reparam_trick(draw, step, elapsed, t):
    heading(draw, "重参数化：让梯度穿过随机节点")
    subheading(draw, "把随机性请到计算图旁路，让反向传播丝滑流回编码器", "第三幕 · 工程破局")

    a_step = progress(elapsed, 0.60)
    cy = 326

    # Left side: Blocked stochastic sampling node
    def _paint_left(d, m, s):
        # mu, sigma nodes
        d.rounded_rectangle((*m(104, cy - 58), *m(192, cy - 16)), radius=10 * s, fill=(24, 20, 38, 235), outline=(*VIOLET, 235), width=2 * s)
        d.rounded_rectangle((*m(104, cy + 16), *m(192, cy + 58)), radius=10 * s, fill=(24, 20, 38, 235), outline=(*VIOLET, 235), width=2 * s)
        # Larger stochastic circle z ~ N(mu, sigma^2) so complete distribution fits crisply
        d.ellipse((*m(254, cy - 46), *m(350, cy + 46)), fill=(44, 16, 18, 235), outline=(*CORAL, 245), width=3 * s)
        # Loss node
        d.rounded_rectangle((*m(412, cy - 28), *m(492, cy + 28)), radius=10 * s, fill=(18, 30, 44, 235), outline=(*BLUE, 235), width=2 * s)
        # Forward arrows
        draw_arrow_hi(d, m(196, cy - 34), m(252, cy - 16), (*MUTED, 210), width=2 * s, head_len=10 * s)
        draw_arrow_hi(d, m(196, cy + 34), m(252, cy + 16), (*MUTED, 210), width=2 * s, head_len=10 * s)
        draw_arrow_hi(d, m(354, cy), m(406, cy), (*MUTED, 210), width=2 * s, head_len=10 * s)
        # Blocked backward gradient arrow + pulsing Coral X
        draw_arrow_hi(d, m(410, cy + 52), m(356, cy + 52), (*CORAL, 240), width=3 * s, head_len=11 * s)
        pulse = 1.0 + 0.12 * math.sin(t * 4.0)
        xr = 11 * pulse
        xc, yc = 302, cy + 60
        d.line((*m(xc - xr, yc - xr), *m(xc + xr, yc + xr)), fill=(*CORAL, 255), width=4 * s)
        d.line((*m(xc - xr, yc + xr), *m(xc + xr, yc - xr)), fill=(*CORAL, 255), width=4 * s)

    aa_overlay(draw, (92, 224, 508, 424), _paint_left)
    label(draw, (298, 214), "直接采样：梯度在此断路", 19, CORAL, role="sans_bold", anchor="ms")
    formula(draw, (148, cy - 37), r"\mu_\phi", 23, VIOLET, anchor="mm", color_map={"μ": VIOLET, "φ": VIOLET})
    formula(draw, (148, cy + 37), r"\sigma_\phi", 23, VIOLET, anchor="mm", color_map={"σ": VIOLET, "φ": VIOLET})
    label(draw, (302, cy - 14), "随机抽签", 14, CORAL, role="sans_bold", anchor="mm")
    formula(draw, (302, cy + 12), r"z \sim N(\mu,\sigma^2)", 15, WHITE, anchor="mm", color_map={"z": GOLD})
    label(draw, (452, cy), "ELBO", 19, BLUE, role="math_bold", anchor="mm")
    formula(draw, (302, cy + 88), r"\nabla_\phi \text{ 无法穿过抽签！}", 17, CORAL, anchor="mm", color_map={"φ": CORAL})

    # Right side: Reparameterized deterministic path z = mu + sigma * eps
    if step >= 1:
        r_a = a_step if step == 1 else 1.0
        # Divider line
        draw.line((542, 216, 542, 418), fill=FAINT, width=1)

        def _paint_right(d, m, s):
            # Noise pill eps ~ N(0, I) cleanly centered BELOW the symmetric right header
            d.rounded_rectangle((*m(762, cy - 92), *m(886, cy - 52)), radius=18 * s, fill=(44, 18, 22, int(235 * r_a)), outline=(*CORAL, int(240 * r_a)), width=2 * s)
            # mu, sigma nodes
            d.rounded_rectangle((*m(584, cy - 58), *m(672, cy - 16)), radius=10 * s, fill=(24, 20, 38, int(235 * r_a)), outline=(*VIOLET, int(235 * r_a)), width=2 * s)
            d.rounded_rectangle((*m(584, cy + 16), *m(672, cy + 58)), radius=10 * s, fill=(24, 20, 38, int(235 * r_a)), outline=(*VIOLET, int(235 * r_a)), width=2 * s)

            if step >= 2:
                f_a = a_step if step == 2 else 1.0
                # Deterministic multiply & add node z = mu + sigma * eps
                d.rounded_rectangle((*m(732, cy - 28), *m(916, cy + 28)), radius=12 * s, fill=(14, 34, 28, int(235 * f_a)), outline=(*MINT, int(245 * f_a)), width=3 * s)
                d.rounded_rectangle((*m(982, cy - 28), *m(1066, cy + 28)), radius=10 * s, fill=(18, 30, 44, int(235 * f_a)), outline=(*BLUE, int(235 * f_a)), width=2 * s)

                # Forward deterministic arrows
                draw_arrow_hi(d, m(824, cy - 50), m(824, cy - 30), (*CORAL, int(235 * f_a)), width=2 * s, head_len=8 * s)
                draw_arrow_hi(d, m(676, cy - 34), m(728, cy - 12), (*VIOLET, int(235 * f_a)), width=2 * s, head_len=10 * s)
                draw_arrow_hi(d, m(676, cy + 34), m(728, cy + 12), (*VIOLET, int(235 * f_a)), width=2 * s, head_len=10 * s)
                draw_arrow_hi(d, m(920, cy), m(976, cy), (*MINT, int(235 * f_a)), width=2 * s, head_len=10 * s)

                # Glowing MINT backward gradient flow from ELBO straight back to mu & sigma!
                draw_arrow_hi(d, m(980, cy + 52), m(678, cy + 52), (*MINT, int(245 * f_a)), width=3 * s, head_len=12 * s)
                # Animated traveling gradient pulse bead
                u_p = (t * 0.55) % 1.0
                bx = 976 - u_p * (976 - 684)
                d.ellipse((*m(bx - 5.5, cy + 52 - 5.5), *m(bx + 5.5, cy + 52 + 5.5)), fill=(*WHITE, int(245 * f_a)))

        aa_overlay(draw, (570, 218, 1084, 424), _paint_right)
        # Symmetric right header aligned with left header at y=214!
        label(draw, (824, 214), "重参数化：随机走旁路", 19, color(MINT, r_a), role="sans_bold", anchor="ms")
        label(draw, (824, cy - 72), "ε ~ N(0, I)", 16, color(CORAL, r_a), role="math_bold", anchor="mm")
        formula(draw, (628, cy - 37), r"\mu_\phi", 23, color(VIOLET, r_a), anchor="mm", color_map={"μ": VIOLET, "φ": VIOLET})
        formula(draw, (628, cy + 37), r"\sigma_\phi", 23, color(VIOLET, r_a), anchor="mm", color_map={"σ": VIOLET, "φ": VIOLET})
        if step >= 2:
            f_a = a_step if step == 2 else 1.0
            label(draw, (824, cy), "z = μ + σ · ε", 20, color(MINT, f_a), role="math_bold", anchor="mm")
            label(draw, (1024, cy), "ELBO", 19, color(BLUE, f_a), role="math_bold", anchor="mm")
            formula(draw, (830, cy + 84), r"\leftarrow \text{ 确定性加乘主路，梯度 } \nabla_\phi \text{ 丝滑回传！}", 17, color(MINT, f_a), anchor="mm", color_map={"φ": MINT})

    # Bottom numeric verification bars (matches sim_check.py: 83.13 vs 3.94 = 21.1x)
    if step >= 3:
        a3 = a_step
        label(draw, (96, 456), "20,000 次蒙特卡洛验算（目标 E[z²]，真梯度 = 4.00）：", 19, color(WHITE, a3), role="sans_bold")
        bx0 = 338
        max_w = 560.0
        w_rf = max_w * progress(elapsed, 0.85)
        w_rp = max_w * (3.94 / 83.13) * progress(elapsed, 0.85)

        def _paint_bars(d, m, s):
            d.rounded_rectangle((*m(bx0, 492), *m(bx0 + w_rf, 522)), radius=6 * s, fill=(*CORAL, int(215 * a3)))
            d.rounded_rectangle((*m(bx0, 538), *m(bx0 + max(10.0, w_rp), 568)), radius=6 * s, fill=(*MINT, int(235 * a3)))

        aa_overlay(draw, (bx0 - 4, 488, bx0 + int(max_w) + 12, 574), _paint_bars)
        label(draw, (324, 507), "REINFORCE 得分函数", 17, color(CORAL, a3), role="sans_bold", anchor="rm")
        label(draw, (bx0 + w_rf + 14, 507), "Var = 83.13", 18, color(CORAL, a3), role="math_bold", anchor="lm")
        label(draw, (324, 553), "重参数化路径梯度", 17, color(MINT, a3), role="sans_bold", anchor="rm")
        label(draw, (bx0 + max(10.0, w_rp) + 14, 553), "Var = 3.94  （方差直降 21.1 倍！）", 18, color(MINT, a3), role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 10: diffusion_elbo (T-step Hierarchical VAE -> DDPM ELBO paving S2E07)
# ---------------------------------------------------------------------------


def draw_diffusion_elbo(draw, step, elapsed, t):
    heading(draw, "从 VAE 到扩散模型的 ELBO")
    subheading(draw, "Ho, Jain & Abbeel (2020 DDPM)：把单步隐变量拉长成 T 步去噪链", "第三幕 · 铺路季终集 S2E07")

    a_step = progress(elapsed, 0.60)
    # 5 visual nodes along the chain: x_0, x_1, ..., x_{t-1}, x_t, ..., x_T
    xs = [160, 366, 580, 794, 1004]
    cy = 288
    noise_levels = [0.0, 0.25, 0.58, 0.84, 1.0]
    tags_tex = [r"x_0", r"x_1", r"x_{t-1}", r"x_t", r"x_T"]
    sub_tags = ["清晰样本", "微噪", "中间态", "重噪", "纯高斯 N(0,I)"]

    rng_n = np.random.default_rng(19)
    base_dots = rng_n.normal(0, 1.0, size=(28, 2))
    # Structured ring signal for x_0
    angs = np.linspace(0, 2 * math.pi, 28, endpoint=False)
    ring_pts = np.stack([np.cos(angs), np.sin(angs)], axis=-1)

    def _paint_chain(d, m, s):
        # Forward noising arrows (top, CORAL)
        fwd_a = 1.0 if step >= 1 else 0.55
        for i in range(4):
            draw_arrow_hi(d, m(xs[i] + 42, cy - 18), m(xs[i + 1] - 42, cy - 18), (*CORAL, int(225 * fwd_a)), width=2 * s, head_len=10 * s)

        # Reverse denoising arrows (bottom, MINT)
        if step >= 1:
            rev_a = a_step if step == 1 else 1.0
            for i in range(4):
                draw_arrow_hi(d, m(xs[i + 1] - 42, cy + 18), m(xs[i] + 42, cy + 18), (*MINT, int(235 * rev_a)), width=2 * s, head_len=10 * s)

        # Nodes with animated ring -> Gaussian snow transition
        for idx, (cx, nl) in enumerate(zip(xs, noise_levels)):
            col_ring = BLUE if idx == 0 else (CORAL if idx == 4 else GOLD)
            d.ellipse((*m(cx - 38, cy - 38), *m(cx + 38, cy + 38)), fill=(12, 18, 28, 235), outline=(*col_ring, 230), width=2 * s)
            # Draw 28 particles interpolating from clean circle (x_0) to pure Gaussian cloud (x_T)
            rot = t * 0.35 * (1.0 - nl)
            cr, sr = math.cos(rot), math.sin(rot)
            for j in range(28):
                rx = ring_pts[j, 0] * cr - ring_pts[j, 1] * sr
                ry = ring_pts[j, 0] * sr + ring_pts[j, 1] * cr
                px_u = rx * (1.0 - nl) + base_dots[j, 0] * 0.55 * nl
                py_u = ry * (1.0 - nl) + base_dots[j, 1] * 0.55 * nl
                px = cx + ck.clamp(px_u, -1.25, 1.25) * 21.0
                py = cy + ck.clamp(py_u, -1.25, 1.25) * 21.0
                pcol = BLUE if idx == 0 else (MUTED if idx == 4 else _lerp_rgb(BLUE, CORAL, nl))
                d.ellipse((*m(px - 2.3, py - 2.3), *m(px + 2.3, py + 2.3)), fill=(*pcol, 230))

    aa_overlay(draw, (112, 232, 1056, 348), _paint_chain)

    formula(draw, (580, 224), r"\text{前向固定加噪 } q(x_t \mid x_{t-1}) \;\to", 19, CORAL, anchor="mm")
    for cx, tg, stg in zip(xs, tags_tex, sub_tags):
        formula(draw, (cx, cy + 54), tg, 21, WHITE, anchor="mm")
        label(draw, (cx, cy + 76), stg, 14, MUTED, role="sans", anchor="mt")

    if step >= 1:
        rev_a = a_step if step == 1 else 1.0
        formula(draw, (580, 396), r"\leftarrow\; \text{反向神经网络去噪 } p_\theta(x_{t-1} \mid x_t)", 19, color(MINT, rev_a), anchor="mm")

    # Lower half: Exact DDPM Multi-step ELBO (t=2..T KL sum + t=1 recon) -> Noise prediction MSE
    if step >= 2:
        a2 = a_step if step == 2 else 1.0
        label(draw, (92, 434), "T 步层级 ELBO（DDPM, Ho et al. 2020）：", 19, color(GOLD, a2), role="sans_bold")
        formula(
            draw,
            (92, 484),
            r"\log p_\theta(x_0) \ge \mathbb{E}_q[\log p_\theta(x_0|x_1)] - \sum_{t=2}^{T} D_{\text{KL}}(q(x_{t-1}|x_t, x_0) ‖ p_\theta(x_{t-1}|x_t)) + C",
            21,
            color(WHITE, a2),
            color_map={"p": MINT, "x": BLUE, "q": CORAL, "θ": VIOLET, "D": CORAL},
        )
    if step >= 3:
        a3 = a_step
        label(draw, (92, 542), "两个同方差高斯 KL 直接化简为：", 19, color(MINT, a3), role="sans_bold")
        formula(
            draw,
            (416, 550),
            r"\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}\left[\,‖\varepsilon - \varepsilon_\theta(x_t, t)‖^2\,\right]",
            27,
            color(MINT, a3),
            color_map={"ε": CORAL, "θ": VIOLET, "x": BLUE},
        )


def _lerp_rgb(c0, c1, frac):
    f = ck.clamp(float(frac), 0.0, 1.0)
    return tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))


# ---------------------------------------------------------------------------
# Scene 11: scvi_single_cell (Lopez et al. 2018 Nature Methods scVI batch correction)
# ---------------------------------------------------------------------------


def draw_scvi_single_cell(draw, step, elapsed, t):
    heading(draw, "单细胞 scVI：洗去批次迷雾")
    subheading(draw, "Lopez et al. (2018, Nature Methods)：用条件变分推断解耦生物真相与技术噪声", "第四幕 · 生物统计主场")

    raw_pts, z_pts, ctype, batch = _scvi_sim()
    a_step = progress(elapsed, 0.65)
    pal = (BLUE, GOLD, MINT)

    # Left scatter plot: Raw space split by technical batch
    left_box = (96, 240, 444, 514)
    lx0, ly0, lx1, ly1 = left_box
    draw_axis(draw, left_box, show_y=True)
    label(draw, ((lx0 + lx1) / 2, ly0 - 12), "原始测序空间（教学示意 · 180 细胞）", 17, CORAL, role="sans_bold", anchor="ms")

    # Right scatter plot: scVI latent space z (revealed smoothly at step >= 4, ghosted at step 3)
    right_box = (728, 240, 1076, 514)
    rx0, ry0, rx1, ry1 = right_box

    def map_pts(pts, box):
        bx0, by0, bx1, by1 = box
        cx_b, cy_b = (bx0 + bx1) / 2, (by0 + by1) / 2
        sx = (bx1 - bx0) / 9.4
        sy = (by1 - by0) / 8.2
        return cx_b + pts[:, 0] * sx, cy_b - pts[:, 1] * sy

    raw_x, raw_y = map_pts(raw_pts, left_box)
    z_x, z_y = map_pts(z_pts, right_box)

    def _draw_scatter(d, m, s, xs_p, ys_p, alpha_val):
        for i in range(len(xs_p)):
            px = float(xs_p[i]) + 1.2 * math.sin(t * 1.4 + i * 0.35)
            py = float(ys_p[i]) + 1.2 * math.cos(t * 1.2 + i * 0.5)
            col = pal[int(ctype[i])]
            if batch[i] == 0:
                # Batch 1: solid circle
                r = 4.2
                d.ellipse((*m(px - r, py - r), *m(px + r, py + r)), fill=(*col, int(230 * alpha_val)))
            else:
                # Batch 2: crisp hollow triangle
                r = 5.4
                tri = [m(px, py - r), m(px - r * 0.9, py + r * 0.75), m(px + r * 0.9, py + r * 0.75)]
                d.polygon(tri, outline=(*col, int(240 * alpha_val)), fill=(*INK, int(180 * alpha_val)))
                d.line(tri + [tri[0]], fill=(*col, int(245 * alpha_val)), width=2 * s)

    raw_a = a_step if step == 0 else 1.0
    aa_overlay(draw, (lx0 - 10, ly0 - 10, lx1 + 10, ly1 + 10), lambda d, m, s: _draw_scatter(d, m, s, raw_x, raw_y, raw_a))

    # Batch split dashed divider on raw plot when step >= 1
    if step >= 1:
        b1_a = a_step if step == 1 else 1.0
        aa_overlay(
            draw,
            (lx0, ly0, lx1, ly1),
            lambda d, m, s: draw_dashed_line(d, m(lx0 + 135, ly0 + 12), m(lx1 - 80, ly1 - 12), (*CORAL, int(190 * b1_a)), width=2 * s, dash=8 * s, gap=6 * s),
        )
        label(draw, (lx1 - 12, ly0 + 14), "● Batch 1（左上）", 15, color(WHITE, b1_a), role="sans_bold", anchor="rt")
        label(draw, (lx1 - 12, ly0 + 36), "△ Batch 2（右下）", 15, color(CORAL, b1_a), role="sans_bold", anchor="rt")
        label(draw, (lx0, ly1 + 22), "生物轮廓 0.35   批次隔离 0.30", 16, color(CORAL, b1_a), role="sans_bold")

    # Center column: scVI conditional variational architecture (step >= 2) with generous padding
    if step >= 2:
        m_a = a_step if step == 2 else 1.0
        mx = 586

        def _paint_mid(d, m, s):
            draw_arrow_hi(d, m(452, 376), m(482, 376), (*BLUE, int(220 * m_a)), width=2 * s, head_len=9 * s)
            d.rounded_rectangle((*m(486, 278), *m(686, 474)), radius=14 * s, fill=(14, 22, 34, int(235 * m_a)), outline=(*VIOLET, int(230 * m_a)), width=2 * s)
            if step >= 4:
                draw_arrow_hi(d, m(690, 376), m(720, 376), (*MINT, int(235 * a_step)), width=3 * s, head_len=11 * s)

        aa_overlay(draw, (446, 270, 728, 482), _paint_mid)
        label(draw, (mx, 302), "scVI 变分模型", 19, color(VIOLET, m_a), role="sans_bold", anchor="mm")
        formula(draw, (mx, 336), r"\text{编码器 } q_\phi(z, l \mid x, s)", 15, color(GOLD, m_a), anchor="mm", color_map={"q": GOLD, "z": MINT, "φ": VIOLET})
        label(draw, (mx, 366), "z：纯净生物状态", 15, color(MINT, m_a), role="sans_bold", anchor="mm")
        label(draw, (mx, 391), "l：技术测序深度", 15, color(MUTED, m_a), role="sans", anchor="mm")
        if step >= 3:
            d_a = a_step if step == 3 else 1.0
            formula(draw, (mx, 422), r"\text{解码器 } p_\theta(x \mid z, l, s)", 15, color(BLUE, d_a), anchor="mm", color_map={"p": BLUE, "z": MINT, "θ": VIOLET})
            label(draw, (mx, 450), "ZINB 计数 · 最大化 ELBO", 14, color(CORAL, d_a), role="sans_bold", anchor="mm")

    # Right scatter plot: Corrected latent space z (step >= 4)
    if step >= 4:
        draw_axis(draw, right_box, show_y=True)
        label(draw, ((rx0 + rx1) / 2, ry0 - 12), "scVI 潜空间 z（批次完全混匀）", 17, color(MINT, a_step), role="sans_bold", anchor="ms")
        aa_overlay(draw, (rx0 - 10, ry0 - 10, rx1 + 10, ry1 + 10), lambda d, m, s: _draw_scatter(d, m, s, z_x, z_y, a_step))
        # Cell type cluster labels placed cleanly beside clusters
        label(draw, (rx0 + 22, ry1 - 34), "T 细胞", 15, color(BLUE, a_step), role="sans_bold")
        label(draw, (rx1 - 24, ry1 - 34), "B 细胞", 15, color(GOLD, a_step), role="sans_bold", anchor="rt")
        label(draw, (rx1 - 24, ry0 + 24), "单核细胞", 15, color(MINT, a_step), role="sans_bold", anchor="rt")
        label(draw, (rx0, ry1 + 22), "生物轮廓 0.81   批次隔离 -0.01", 16, color(MINT, a_step), role="sans_bold")

    # Subtle bottom-left legend for cell types
    label(draw, (96, 568), "颜色 = 3 类真实细胞亚群    形状 = 2 家医院测序批次（● Batch 1 / △ Batch 2）", 16, MUTED)


# ---------------------------------------------------------------------------
# Scene 12: takeaway (Clean frameless 3-column synthesis)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "看不见的变量，看得见的下界")
    subheading(draw, "同一条 ELBO 恒等式，贯通百年统计、深度生成与生命科学", "第四幕 · 知识收束")

    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    a1 = progress(elapsed, 0.65) if step >= 1 else 0.0

    cols = [
        (
            "EM 算法",
            "精确 E 步 · 后验可算",
            BLUE,
            r"q(z) = p_\theta(z \mid x)",
            ["令 KL 间隙清零，下界紧贴真值", "E/M 交替抬升，似然绝不倒退", "高斯混合拆解无标签隐亚群"],
        ),
        (
            "变分推断与 VAE",
            "近似后验 · 积分难算",
            GOLD,
            r"\min_{q_\phi} D_{\text{KL}}(q_\phi ‖ p)",
            ["高维积分不可算，转向优化 ELBO", "重构贴合 vs 先验 KL 双项拔河", "重参数化让梯度丝滑穿过随机"],
        ),
        (
            "扩散模型与 scVI",
            "统一 ELBO · 前沿落地",
            MINT,
            r"\log p_\theta(x) \ge \text{ELBO}",
            ["DDPM 多步层级 ELBO 化为去噪误差", "scVI 解耦细胞生物状态与测序批次", "铺路 S2E07 扩散与 AI 蛋白设计"],
        ),
    ]

    xs_left = [92, 444, 796]
    # Subtle vertical glow dividers (no boxy cards!)
    draw.line((416, 232, 416, 540), fill=FAINT, width=1)
    draw.line((768, 232, 768, 540), fill=FAINT, width=1)

    for idx, (title, sub, accent, eq, bullets) in enumerate(cols):
        al = a0 if idx < 2 else (a0 * 0.45 + 0.55 * a1 if step >= 1 else a0 * 0.55)
        al = ck.clamp(al, 0.0, 1.0)
        x = xs_left[idx]
        # Accent top hairline
        w_bar = 64 + 10 * math.sin(t * 2.0 + idx)
        draw.line((x, 234, x + w_bar, 234), fill=color(accent, al), width=3)
        label(draw, (x, 250), title, 28, color(WHITE, al), role="serif_heavy")
        label(draw, (x, 290), sub, 17, color(accent, al), role="sans_bold")
        formula(draw, (x, 344), eq, 22, color(WHITE, al))
        for b_i, text in enumerate(bullets):
            label(draw, (x, 396 + b_i * 40), "• " + text, 17, color(MUTED if step == 0 and idx == 2 else WHITE, al))

    if step >= 1:
        label(
            draw,
            (580, 582),
            "1894 皮尔逊  →  1906 詹森  →  1977 EM  →  2013 VAE  →  2018 scVI  →  2020 DDPM",
            18,
            color(MINT, a1),
            role="sans_bold",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 13: outro (Minimalist pure-black golden epigram)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.85) if step == 0 else 1.0
    a1 = progress(elapsed, 0.80) if step >= 1 else 0.0

    # Delicate breathing hairline glow above quote
    half_w = 180 + 18 * math.sin(t * 1.4)
    draw.line((WIDTH / 2 - half_w, 266, WIDTH / 2 + half_w, 266), fill=color(MINT, a0 * 0.75), width=2)

    label(
        draw,
        (WIDTH / 2, 336),
        "看不见隐变量时，抬高下界，就是逼近真相。",
        42,
        color(WHITE, a0),
        role="serif_heavy",
        anchor="mm",
    )

    if step >= 1:
        label(
            draw,
            (WIDTH / 2, 412),
            "下一集预告 · S2E06  马尔可夫链与 MCMC：在天文数字空间里寻宝",
            22,
            color(GOLD, a1),
            role="sans",
            anchor="mm",
        )
        label(
            draw,
            (WIDTH / 2, 456),
            "Pearson 1894 · Jensen 1906 · DLR 1977 · Kingma & Welling 2013 · Lopez et al. 2018 · Ho et al. 2020",
            14,
            color(FAINT, a1),
            role="sans",
            anchor="mm",
        )
        label(
            draw,
            (WIDTH / 2, 492),
            "钟形之外  BeyondTheBell  ·  第二季第五集",
            18,
            color(MUTED, a1),
            role="sans",
            anchor="mm",
        )
