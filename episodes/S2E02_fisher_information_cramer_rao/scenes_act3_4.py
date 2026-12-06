"""Act 3 & Act 4 animated scenes for S2E02 (Natural Gradient, K-FAC/EWC, PK D-optimal design, Outro)."""

import math
from functools import lru_cache

import numpy as np

import cinekit as ck

from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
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
# Cached real numerical trajectories (Natural Gradient & PK D-optimal design)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _natgrad_vs_gd_sim():
    """Real 1D Gaussian mean NLL trajectories comparing ordinary GD vs Natural Gradient at small sigma."""
    x_bar, sigma = 0.0, 0.35
    # With sigma=0.35, curvature 1/sigma^2 ≈ 8.16; lr=0.22 gives 1 - lr/sigma^2 ≈ -0.796 (damped oscillation!)
    lr = 0.22
    mu_gd, mu_ng = [1.0], [1.0]
    for _ in range(12):
        grad_gd = (mu_gd[-1] - x_bar) / (sigma**2)
        mu_gd.append(mu_gd[-1] - lr * grad_gd)
        grad_ng = (mu_ng[-1] - x_bar) / (sigma**2)
        mu_ng.append(mu_ng[-1] - lr * (sigma**2) * grad_ng)
    return sigma, lr, np.asarray(mu_gd), np.asarray(mu_ng)


@lru_cache(maxsize=1)
def _pk_two_point_data():
    """Exact 2-point D-optimal comparison for single-compartment C(t) = exp(-k t)/V, t_half = 6h."""
    k = math.log(2.0) / 6.0
    schemes = [
        ("0 h + 8.66 h (D-最优)", [0.0, 1.0 / k], MINT),
        ("2 h + 4 h", [2.0, 4.0], GOLD),
        ("0.5 h + 1 h", [0.5, 1.0], CORAL),
        ("24 h + 48 h", [24.0, 48.0], CORAL),
    ]
    rows = []
    base_se = None
    for name, ts, col in schemes:
        t_arr = np.asarray(ts, dtype=float)
        c = np.exp(-k * t_arr)
        g = np.stack([-c, -t_arr * c], axis=1)
        cov = np.linalg.inv(g.T @ g)
        se_k = float(np.sqrt(cov[1, 1]))
        if base_se is None:
            base_se = se_k
        rows.append((name, ts, se_k / base_se, cov, col))
    return k, rows


# ---------------------------------------------------------------------------
# Scene 8: natural_gradient (Amari 1998)
# ---------------------------------------------------------------------------


def draw_natural_gradient(draw, step, elapsed, t):
    heading(draw, "自然梯度：换一把尺走下坡")
    subheading(draw, "Amari (1998) · 在等 KL 球内寻找最速下降方向", "第三幕 · 深度学习")

    sigma, lr, mu_gd, mu_ng = _natgrad_vs_gd_sim()

    # Top formula row (cleanly split left/right)
    formula(draw, (96, 222), r"\theta \leftarrow \theta - η \nabla L(\theta)", 28, CORAL if step <= 1 else MUTED)
    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        formula(
            draw,
            (606, 222),
            r"\theta \leftarrow \theta - η\, I(\theta)^{-1} \nabla L(\theta)",
            28,
            color(MINT, a2),
        )
    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        formula(
            draw,
            (606, 268),
            r"- η \cdot \sigma^2 \cdot \frac{\mu - \bar{x}}{\sigma^2} = - η(\mu - \bar{x})",
            22,
            color(GOLD, a3),
        )

    # Side-by-side real optimization trajectories (right edge <= 1036 for >=75px Sigma clearance)
    lbox = (96, 344, 526, 532)
    rbox = (606, 344, 1036, 532)
    draw.line((566, 206, 566, 545), fill=FAINT, width=1)

    xs = np.linspace(-1.15, 1.15, 140)
    ys_loss = 0.5 * (xs / sigma) ** 2
    y_max = 0.5 * (1.15 / sigma) ** 2 * 1.05

    def _draw_traj(box, traj, col, title, reveal_steps, show_title=True):
        bx0, by0, bx1, by1 = box
        draw_axis(draw, box, x_ticks=((0.0, "−1"), (0.5, "真值"), (1.0, "+1")), y_label="负对数似然", show_y=True)

        def _to_xy(xv, yv):
            return (
                bx0 + (xv + 1.15) / 2.30 * (bx1 - bx0),
                by1 - ck.clamp(yv / y_max, 0.0, 1.0) * (by1 - by0),
            )

        n_pts = max(1, min(len(traj), reveal_steps))

        def _paint(d, m, s):
            curve = [m(*_to_xy(xv, yv)) for xv, yv in zip(xs, ys_loss)]
            d.line(curve, fill=(*FAINT, 240), width=2 * s, joint="curve")
            zx = bx0 + 0.5 * (bx1 - bx0)
            draw_dashed_line(d, m(zx, by0 + 8), m(zx, by1), (*GOLD, 130), width=2 * s, dash=6 * s, gap=5 * s)
            # Draw discrete gradient steps jumping along the parabola
            for i in range(n_pts - 1):
                p0 = m(*_to_xy(traj[i], 0.5 * (traj[i] / sigma) ** 2))
                p1 = m(*_to_xy(traj[i + 1], 0.5 * (traj[i + 1] / sigma) ** 2))
                d.line((*p0, *p1), fill=(*col, 235), width=3 * s)
            for i in range(n_pts):
                px, py = m(*_to_xy(traj[i], 0.5 * (traj[i] / sigma) ** 2))
                r = (5.5 if i == n_pts - 1 else 4.0) * s
                d.ellipse((px - r, py - r, px + r, py + r), fill=(*col, 255))

        aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint)
        if show_title:
            label(draw, (bx1, by0 - 12), title, 17, col, "sans_bold", anchor="rb")

    gd_steps = int(2 + 10 * progress(elapsed, 1.4)) if step == 1 else (1 if step == 0 else len(mu_gd))
    _draw_traj(lbox, mu_gd, CORAL, f"普通梯度（σ={sigma}, η={lr}）：剧烈震荡", gd_steps)

    if step >= 2:
        ng_steps = int(2 + 10 * progress(elapsed, 1.4)) if step in (2, 3) else len(mu_ng)
        _draw_traj(rbox, mu_ng, MINT, "自然梯度：消去 σ²，笔直收敛", ng_steps)

    if step >= 4:
        a4 = progress(elapsed, 0.55)
        label(
            draw,
            (580, 582),
            "Amari (1998)：在线自然梯度具有 Fisher 有效性，渐近达到 Cramér–Rao 下界",
            20,
            color(MINT, a4),
            "sans_bold",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 9: kfac_ewc (Martens & Grosse 2015; Kirkpatrick et al. 2017)
# ---------------------------------------------------------------------------


def draw_kfac_ewc(draw, step, elapsed, t):
    heading(draw, "K-FAC 与 EWC：信息矩阵走向大模型")
    subheading(draw, "如何给十亿参数算信息矩阵？又如何用它防止灾难性遗忘？", "两个核心落地")

    draw.line((608, 210, 608, 540), fill=FAINT, width=1)

    # --- Left Panel: K-FAC (Martens & Grosse, 2015) ---
    a_k = progress(elapsed, 0.55) if step <= 1 else 1.0
    label(draw, (92, 212), "K-FAC · 克罗内克近似曲率", 23, color(MINT, a_k), "serif_heavy")
    label(draw, (92, 242), "Martens & Grosse (2015 · ICML)", 16, color(MUTED, a_k))

    # Draw p x p big matrix: exact 6x6 grid (180px = 6 * 30px) with 3 exact 2x2 diagonal blocks (60px)
    mx0, my0, msz = 104, 284, 180
    draw.rectangle((mx0, my0, mx0 + msz, my0 + msz), outline=FAINT, width=2)
    cell = msz // 6
    for k in range(1, 6):
        off = k * cell
        draw.line((mx0 + off, my0, mx0 + off, my0 + msz), fill=(28, 39, 56), width=1)
        draw.line((mx0, my0 + off, mx0 + msz, my0 + off), fill=(28, 39, 56), width=1)
    blk = cell * 2
    for b in range(3):
        bx = mx0 + b * blk
        by = my0 + b * blk
        col_b = MINT if (step >= 1 and b == 1) else BLUE
        draw.rectangle(
            (bx, by, bx + blk, by + blk),
            fill=(col_b[0] // 4, col_b[1] // 4, col_b[2] // 4),
            outline=col_b,
            width=2,
        )
    label(draw, (mx0 + msz // 2, my0 + msz + 18), "p × p 巨大信息矩阵", 16, MUTED, anchor="mt")

    if step >= 1:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        def _paint_kfac_arrow(d, m, s):
            draw_arrow_hi(d, m(mx0 + msz + 14, my0 + msz // 2), m(mx0 + msz + 62, my0 + msz // 2), (*MINT, int(255 * a1)), width=3 * s, head_len=12 * s)
        aa_overlay(draw, (mx0 + msz + 6, my0 + msz // 2 - 20, mx0 + msz + 72, my0 + msz // 2 + 20), _paint_kfac_arrow)

        ax0, ay0, asz = 358, 326, 74
        draw.rectangle((ax0, ay0, ax0 + asz, ay0 + asz), fill=(22, 54, 46), outline=color(MINT, a1), width=2)
        label(draw, (ax0 + asz // 2, ay0 + asz // 2), "A", 26, color(MINT, a1), "math_it", anchor="mm")
        label(draw, (ax0 + asz + 24, ay0 + asz // 2), "⊗", 28, color(WHITE, a1), "math", anchor="mm")
        gx0 = ax0 + asz + 48
        draw.rectangle((gx0, ay0, gx0 + asz, ay0 + asz), fill=(26, 44, 68), outline=color(BLUE, a1), width=2)
        label(draw, (gx0 + asz // 2, ay0 + asz // 2), "G", 26, color(BLUE, a1), "math_it", anchor="mm")

        formula(draw, (96, 514), r"(A ⊗ G)^{-1} = A^{-1} ⊗ G^{-1}", 25, color(WHITE, a1))
        label(draw, (356, 424), "激活协方差  ⊗  梯度协方差", 16, color(MUTED, a1))

    # --- Right Panel: EWC (Kirkpatrick et al., 2017) ---
    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (636, 212), "EWC · 弹性权重巩固", 23, color(GOLD, a2), "serif_heavy")
        label(draw, (636, 242), "Kirkpatrick et al. (2017 · PNAS · 教学示意)", 16, color(MUTED, a2))

        if step >= 3:
            a3 = progress(elapsed, 0.55) if step == 3 else 1.0
            formula(
                draw,
                (636, 294),
                r"\mathcal{L}(\theta) = \mathcal{L}_B(\theta) + \sum_i \frac{\lambda}{2} F_i (\theta_i - \theta^*_{A,i})^2",
                23,
                color(WHITE, a3),
            )

        weights_info = [
            (0.92, MINT),
            (0.18, BLUE),
            (0.86, MINT),
            (0.14, BLUE),
            (0.22, BLUE),
            (0.90, MINT),
            (0.16, BLUE),
        ]
        base_y = 486
        wx_start = 666
        wx_gap = 60
        move_frac = progress(elapsed, 1.1) if step == 3 else (1.0 if step >= 4 else 0.15)

        def _paint_springs(d, m, s):
            draw_dashed_line(d, m(636, base_y), m(1056, base_y), (*GOLD, 195), width=2 * s, dash=7 * s, gap=6 * s)
            for idx, (f_imp, col) in enumerate(weights_info):
                wx = wx_start + idx * wx_gap
                is_stiff = f_imp > 0.5
                # Stiff high-Fisher spring: visible tight bright coils holding weight close to anchor
                # Loose low-Fisher spring: thin stretched coils allowing weight to move freely
                shift_px = (34.0 if is_stiff else 108.0) * move_frac + (1.5 if is_stiff else 3.0) * math.sin(t * 2.8 + idx)
                wy = base_y - shift_px
                n_coils = 8 if is_stiff else 6
                amp = 9.5 if is_stiff else 4.5
                pts = [m(wx, base_y)]
                for c in range(1, n_coils):
                    yy = base_y - (shift_px - (10.0 if is_stiff else 7.0)) * (c / n_coils)
                    xx = wx + (amp if c % 2 == 1 else -amp)
                    pts.append(m(xx, yy))
                pts.append(m(wx, wy + (9.0 if is_stiff else 6.0)))
                spring_w = (3 if is_stiff else 2) * s
                d.line(pts, fill=(*col, 240 if is_stiff else 140), width=spring_w)
                px, py = m(wx, wy)
                r = (9.5 if is_stiff else 7.0) * s
                d.ellipse((px - r, py - r, px + r, py + r), fill=(*col, 255))

        aa_overlay(draw, (630, 340, 1068, 506), _paint_springs)
        label(draw, (636, 502), "虚线：任务 A 最优参数  |  绿：硬弹簧拴住  |  蓝：自由适应任务 B", 15, MUTED)

    if step >= 4:
        a4 = progress(elapsed, 0.55)
        label(
            draw,
            (580, 582),
            "同一个 I(θ)：一边告诉我们该怎么走，一边告诉我们该保护谁",
            22,
            color(GOLD, a4),
            "serif_heavy",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 10: pk_design (D-optimal blood sampling in pharmacokinetics)
# ---------------------------------------------------------------------------


def draw_pk_design(draw, step, elapsed, t):
    heading(draw, "抽几次血、何时抽，才能把剂量估得最准")
    subheading(draw, "单室静脉推注模型（半衰期 6 h，精准估计 V、k 以指导后续给药剂量）", "第四幕 · 生物医药 · 教学示意")

    k, rows = _pk_two_point_data()
    t_opt = 1.0 / k  # 8.656 h

    # Left: Concentration-time curve on [0, 48] h, calibrated so C(0) = 1.0 sits exactly on 1.0 tick
    cbox = (96, 256, 566, 486)
    cx0, cy0, cx1, cy1 = cbox
    draw_axis(
        draw,
        cbox,
        x_ticks=((0.0, "0h"), (t_opt / 48.0, "8.7h"), (0.5, "24h"), (1.0, "48h")),
        y_ticks=((0.0, "0"), (0.5, "0.5"), (1.0, "1.0")),
        x_label="采血时间 t",
        y_label="归一化浓度 C(t)/C(0)",
    )

    ts_grid = np.linspace(0.0, 48.0, 180)
    cs_grid = np.exp(-k * ts_grid)

    def _to_c(tv, cv):
        return (cx0 + (tv / 48.0) * (cx1 - cx0), cy1 - cv * (cy1 - cy0))

    curve_frac = progress(elapsed, 1.0) if step == 0 else 1.0
    n_c = max(2, int(len(ts_grid) * curve_frac))

    def _paint_pk(d, m, s):
        pts = [m(*_to_c(tv, cv)) for tv, cv in zip(ts_grid[:n_c], cs_grid[:n_c])]
        d.line(pts, fill=(*BLUE, 245), width=3 * s, joint="curve")

        # Highlight D-optimal pins at t1=0, t2=1/k
        if step >= 1:
            for tv in (0.0, t_opt):
                cv = math.exp(-k * tv)
                px, py = _to_c(tv, cv)
                draw_dashed_line(d, m(px, py), m(px, cy1), (*MINT, 215), width=2 * s, dash=6 * s, gap=5 * s)
                mx, my = m(px, py)
                r = (6.5 + (1.2 * math.sin(t * 3.0) if step >= 2 else 0.0)) * s
                d.ellipse((mx - r, my - r, mx + r, my + r), fill=(*MINT, 255))

        # At step 3, also mark suboptimal late pair (24h, 48h) in coral
        if step >= 3:
            for tv in (24.0, 48.0):
                cv = math.exp(-k * tv)
                px, py = _to_c(tv, cv)
                mx, my = m(px, py)
                r = 5.5 * s
                d.ellipse((mx - r, my - r, mx + r, my + r), fill=(*CORAL, 240))

    aa_overlay(draw, (cx0 - 10, cy0 - 10, cx1 + 10, cy1 + 10), _paint_pk)
    if step >= 2:
        p2x, p2y = _to_c(t_opt, math.exp(-1.0))
        formula(draw, (p2x + 14, p2y - 6), r"t_2 = 1/k \approx 8.66\text{ h}", 19, MINT)
    if step >= 3:
        label(draw, (cx0 + (cx1 - cx0) * 0.68, cy1 - 52), "24h + 48h：信号几乎耗尽", 15, CORAL, anchor="mm")

    # Right panel: Steps 0..2 derivation (right edge <= 1030 for >=80px Sigma clearance)
    if step <= 2:
        formula(draw, (614, 248), r"C(t) = \frac{D}{V} e^{-kt}", 33, WHITE)
        label(draw, (614, 298), "待估参数：分布容积 V、消除速率 k", 19, MUTED)
        if step >= 1:
            a1 = progress(elapsed, 0.55) if step == 1 else 1.0
            label(draw, (614, 344), "D-最优目标：最大化信息矩阵行列式", 20, color(GOLD, a1), "sans_bold")
            formula(
                draw,
                (614, 398),
                r"\det I \propto \left[ e^{-k(t_1+t_2)} (t_2 - t_1) \right]^2",
                26,
                color(MINT, a1),
            )
        if step >= 2:
            a2 = progress(elapsed, 0.55)
            draw.rounded_rectangle((614, 444, 1028, 524), radius=10, outline=color(MINT, a2), width=2)
            formula(
                draw,
                (821, 472),
                r"t_1 = 0\text{ h},\quad t_2 = 1/k \approx 8.66\text{ h}",
                22,
                color(WHITE, a2),
                anchor="mm",
            )
            label(draw, (821, 504), "D-最优两点（约 1.44 个半衰期，信息量最大）", 15, color(MINT, a2), anchor="mm")
    else:
        a3 = progress(elapsed, 0.65) if step == 3 else 1.0
        label(draw, (614, 218), "消除速率 k 的标准误（相对最优方案）", 21, WHITE, "sans_bold")

        bx0 = 614
        max_bar = 340.0
        for idx, (name, _, mult, _, col) in enumerate(rows):
            y = 266 + idx * 66
            label(draw, (bx0, y), name, 18, WHITE if idx > 0 else MINT, "sans_bold" if idx == 0 else "sans")
            frac = math.log1p(mult) / math.log1p(34.0)
            w = max(24.0, max_bar * frac * a3)
            draw.rectangle((bx0, y + 26, bx0 + w, y + 46), fill=col)
            label(draw, (bx0 + w + 12, y + 36), f"{mult:.1f}×", 19, col, "math_bold", anchor="lm")

    prov = (
        "出处框架：D'Argenio (1981)；实际药物需用先验参数迭代更新，本图为单室等方差模型示意"
        if step <= 2
        else "出处框架：D'Argenio (1981)；实际药物需用先验参数迭代更新，上表与曲线为单室等方差模型示意"
    )
    label(draw, (96, 578), prov, 16, MUTED)


# ---------------------------------------------------------------------------
# Scene 11: takeaway (One number, three uses)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一个数，三种用法")
    subheading(draw, "同一个 Fisher 信息 I(θ)，串起估计、优化与实验设计", "全集回顾")

    draw.line((448, 224, 448, 500), fill=FAINT, width=1)
    draw.line((818, 224, 818, 500), fill=FAINT, width=1)

    cols = [
        (264, "1. 估计精度", r"\text{Var}(T) \ge \frac{1}{n\,I(\theta)}", "无偏估计的理论天花板", CORAL),
        (633, "2. 模型优化", r"\theta \leftarrow \theta - η\,I^{-1}\nabla L", "参数空间的度量尺与权重弹簧", MINT),
        (986, "3. 实验设计", r"\max\; \det I(\theta)", "决定样本该放在哪几个时刻", BLUE),
    ]

    for idx, (cx, title, expr, note, col) in enumerate(cols):
        a = progress(elapsed - idx * 0.14, 0.55) if step == 0 else 1.0
        label(draw, (cx, 250), title, 26, color(col, a), "serif_heavy", anchor="mm")
        formula(draw, (cx, 344), expr, 27, color(WHITE, a), anchor="mm")
        label(draw, (cx, 424), note, 18, color(MUTED, a), anchor="mm")

    if step >= 1:
        a1 = progress(elapsed, 0.6)
        draw.line((96, 520, 1080, 520), fill=FAINT, width=1)
        label(
            draw,
            (580, 560),
            "知道天花板在哪，也要看清前提：无偏性与支撑集不随参数移动",
            22,
            color(GOLD, a1),
            "serif_heavy",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 12: outro
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.7) if step == 0 else 1.0
    label(draw, (WIDTH / 2, 228), "钟形之外", 66, color(WHITE, a0), role="serif_heavy", anchor="mm")
    label(
        draw,
        (WIDTH / 2, 332),
        "信息决定精度的上限，也决定下一步该往哪里走",
        30,
        color(GOLD, a0),
        role="serif_heavy",
        anchor="mm",
    )
    label(draw, (WIDTH / 2, 420), "S2E02 · Fisher 信息与 Cramér–Rao 下界", 20, color(MINT, a0), anchor="mm")
    label(
        draw,
        (WIDTH / 2, 476),
        "Fisher (1925) · Rao (1945) · Cramér (1946) · Amari (1998) · Martens & Grosse (2015) · Kirkpatrick (2017) · D'Argenio (1981)",
        14,
        color(MUTED, a0),
        anchor="mm",
    )
    if step >= 1:
        a1 = progress(elapsed, 0.65)
        label(draw, (WIDTH / 2, 540), "下一集预告：贝叶斯定理 — 先验、正则化与不确定性", 20, color(BLUE, a1), anchor="mm")
