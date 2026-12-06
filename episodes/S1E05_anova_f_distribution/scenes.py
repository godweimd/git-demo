r"""
Frameless pitch-black mathematical cinema for:
S1E05 "费雪、方差分析与 F 分布" (钟形之外 · BeyondTheBell)

Visual & Pedagogical Standards:
- Pure pitch-black frameless stage + Cambria Math semantic-colored formulas + 2x AA graphics
- Zero glass cards, zero grid noise, zero top HUD bars, zero tofu glyphs
- Continuous mathematical motion across all beats (no static PPT freeze frames)
- Little Sigma (matte indigo blue) synchronized with WAV RMS speech level + real-time gaze tracking
"""
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

import cinekit as ck
from cinekit.easing import ColorRGB, clamp, ease_in_out_cubic, ease_out_cubic, lerp, smoothstep

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FISHER_IMG = HERE / "assets" / "fisher.jpg"

# Strict 3Blue1Brown minimal cinema palette
PURE_WHITE: ColorRGB = (248, 250, 252)
SOFT_WHITE: ColorRGB = (206, 214, 226)
MUTED_AXIS: ColorRGB = (128, 138, 154)
ICE_BLUE: ColorRGB = (116, 206, 248)
ICE_BRIGHT: ColorRGB = (196, 238, 255)
CORAL_RED: ColorRGB = (238, 92, 90)
CORAL_BRIGHT: ColorRGB = (255, 168, 158)
GOLD: ColorRGB = (246, 198, 92)
GOLD_BRIGHT: ColorRGB = (255, 232, 164)

MATH_COLORS = {
    "k": (*CORAL_RED, 255),
    "σ": (*CORAL_RED, 255),
    "α": (*CORAL_RED, 255),
    "μ": (*GOLD, 255),
    "F": (*GOLD_BRIGHT, 255),
    "τ": (*GOLD, 255),
    "n": (*ICE_BLUE, 255),
    "N": (*ICE_BLUE, 255),
    "β": (*ICE_BRIGHT, 255),
}


def _dim_math_colors(alpha_i: int, is_active: bool) -> Dict[str, Tuple[int, int, int, int]]:
    if is_active:
        return {k: (v[0], v[1], v[2], alpha_i) for k, v in MATH_COLORS.items()}
    return {
        "k": (246, 152, 148, alpha_i),
        "σ": (246, 152, 148, alpha_i),
        "α": (246, 152, 148, alpha_i),
        "μ": (242, 206, 134, alpha_i),
        "F": (248, 224, 166, alpha_i),
        "τ": (242, 206, 134, alpha_i),
        "n": (158, 214, 244, alpha_i),
        "N": (158, 214, 244, alpha_i),
        "β": (190, 224, 246, alpha_i),
    }


# ---------------------------------------------------------------------------
# Mathematical & Statistical Helpers (Deterministic Caches)
# ---------------------------------------------------------------------------


def _f_pdf(x: np.ndarray, d1: float, d2: float) -> np.ndarray:
    """Exact probability density of Snedecor's F(d1, d2) distribution."""
    log_norm = (
        math.lgamma(0.5 * (d1 + d2))
        - math.lgamma(0.5 * d1)
        - math.lgamma(0.5 * d2)
        + 0.5 * d1 * math.log(d1 / d2)
    )
    xs = np.maximum(x, 1e-6)
    log_val = log_norm + (0.5 * d1 - 1.0) * np.log(xs) - 0.5 * (d1 + d2) * np.log1p((d1 / d2) * xs)
    out = np.exp(log_val)
    out[x <= 0.0] = 0.0
    return out


@lru_cache(maxsize=2)
def _anova_groups_data(seed: int = 1925):
    """4 synthetic groups (n=6 each, N=24) with clean between-group separation & residuals."""
    rng = np.random.default_rng(seed)
    means_true = [3.1, 4.4, 5.8, 3.9]
    groups = []
    for m in means_true:
        pts = m + rng.normal(0.0, 0.55, size=6)
        pts = pts - pts.mean() + m
        groups.append(pts)
    all_vals = np.concatenate(groups)
    grand_mean = float(all_vals.mean())
    group_means = [float(g.mean()) for g in groups]
    return groups, group_means, grand_mean


@lru_cache(maxsize=2)
def _wheat_block_data(seed: int = 1919):
    """4 soil fertility blocks x 4 fertilizer treatments (yields showing block gradient)."""
    rng = np.random.default_rng(seed)
    block_eff = np.array([-1.5, -0.5, 0.6, 1.4])
    treat_eff = np.array([0.0, 0.9, 1.7, 0.5])
    base = 5.0
    grid = base + block_eff[:, None] + treat_eff[None, :] + rng.normal(0.0, 0.28, size=(4, 4))
    return grid


@lru_cache(maxsize=2)
def _ai_ablation_data(seed: int = 2026):
    """4 model configs x 5 random seeds (illustrative synthetic benchmark scores %)."""
    rng = np.random.default_rng(seed)
    configs = ["基线模型", "+模块 A", "+模块 B", "+联合方案"]
    means = [76.2, 77.0, 77.4, 79.1]
    scores = []
    for m in means:
        pts = m + rng.normal(0.0, 0.58, size=5)
        pts = pts - pts.mean() + m
        scores.append(pts)
    return configs, scores, means


# ---------------------------------------------------------------------------
# 2x Supersampled Anti-Aliased Drawing Primitives
# ---------------------------------------------------------------------------


def _draw_minimal_axes(
    img: Image.Image,
    plot: ck.PlotArea,
    xticks: Sequence[Tuple[float, str]] = (),
    yticks: Sequence[Tuple[float, str]] = (),
    xlabel_expr: str = "",
    ylabel_text: str = "",
    alpha: float = 1.0,
    show_y: bool = True,
) -> Image.Image:
    a = clamp(alpha)
    if a <= 0.01:
        return img
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    ax_col = (*MUTED_AXIS, int(195 * a))
    tx_col = (*SOFT_WHITE, int(225 * a))
    f_tick_math = ck.get_font("math", 21)
    f_tick_sans = ck.get_font("sans_med", 19)

    d.line([(plot.x0, plot.y1), (plot.x1, plot.y1)], fill=ax_col, width=2)
    if show_y:
        d.line([(plot.x0, plot.y0), (plot.x0, plot.y1)], fill=ax_col, width=2)

    for xv, lbl in xticks:
        px, _ = plot.to_px(xv, plot.ymin)
        if plot.x0 - 2 <= px <= plot.x1 + 2:
            d.line([(px, plot.y1), (px, plot.y1 + 6)], fill=ax_col, width=2)
            f_use = f_tick_math if lbl.isascii() else f_tick_sans
            d.text((px, plot.y1 + 14), lbl, font=f_use, fill=tx_col, anchor="mt")

    if show_y:
        for yv, lbl in yticks:
            _, py = plot.to_px(plot.xmin, yv)
            if plot.y0 - 2 <= py <= plot.y1 + 2:
                d.line([(plot.x0 - 6, py), (plot.x0, py)], fill=ax_col, width=2)
                f_use = f_tick_math if lbl.isascii() else f_tick_sans
                d.text((plot.x0 - 12, py), lbl, font=f_use, fill=tx_col, anchor="rm")

    if xlabel_expr:
        ck.draw_math_expr(
            d, (plot.x1 + 18, plot.y1), xlabel_expr, size=24,
            fill=(*PURE_WHITE, int(235 * a)), anchor="lm", color_map=_dim_math_colors(int(235 * a), True),
        )
    if ylabel_text:
        d.text((plot.x0, plot.y0 - 16), ylabel_text, font=ck.get_font("sans_med", 22), fill=tx_col, anchor="lb")

    img.alpha_composite(ov)
    return img


def _draw_aa_curve(
    img: Image.Image,
    plot: ck.PlotArea,
    xs: np.ndarray,
    ys: np.ndarray,
    color: ColorRGB,
    progress: float = 1.0,
    width: int = 3,
    alpha: float = 1.0,
    soft_glow: bool = True,
    spark_u: Optional[float] = None,
) -> Image.Image:
    p = clamp(progress)
    a = clamp(alpha)
    if p <= 0.005 or a <= 0.005 or len(xs) < 2:
        return img

    n_vis = max(2, int(round(len(xs) * p)))
    pad = 22
    bx0 = max(0, int(plot.x0) - pad)
    by0 = max(0, int(plot.y0) - pad)
    bx1 = min(img.size[0], int(plot.x1) + pad)
    by1 = min(img.size[1], int(plot.y1) + pad)
    cw, ch = max(16, bx1 - bx0), max(16, by1 - by0)

    hi = Image.new("RGBA", (cw * 2, ch * 2), (0, 0, 0, 0))
    dh = ImageDraw.Draw(hi)
    pts_hi = []
    for xv, yv in zip(xs[:n_vis], ys[:n_vis]):
        px, py = plot.to_px(float(xv), float(yv))
        pts_hi.append(((px - bx0) * 2.0, (py - by0) * 2.0))

    dh.line(pts_hi, fill=(*color, int(248 * a)), width=max(2, int(round(width * 2))), joint="curve")

    if spark_u is not None and 0.0 <= spark_u <= 1.0:
        si = min(len(pts_hi) - 1, max(0, int(spark_u * (len(pts_hi) - 1))))
        sx, sy = pts_hi[si]
        dh.ellipse([sx - 18, sy - 18, sx + 18, sy + 18], fill=(*color, int(120 * a)))
        dh.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], fill=(255, 255, 255, int(250 * a)))

    lo = hi.resize((cw, ch), Image.Resampling.LANCZOS)
    if soft_glow:
        full_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        full_layer.paste(lo, (bx0, by0))
        img = ck.composite_glow(img, full_layer, blur_big=7.0, blur_mid=2.0)
    else:
        img.alpha_composite(lo, dest=(bx0, by0))
    return img


def _fill_curve_feathered(
    img: Image.Image,
    plot: ck.PlotArea,
    xs: np.ndarray,
    ys: np.ndarray,
    color: ColorRGB,
    max_alpha: float = 0.25,
) -> Image.Image:
    if max_alpha <= 0.005 or len(xs) < 2:
        return img
    tmp = ck.fill_curve_gradient(Image.new("RGBA", img.size, (0, 0, 0, 0)), plot, xs, ys, color, max_alpha=max_alpha)
    arr = np.asarray(tmp, dtype=np.float32)
    x0_i, x1_i = max(0, int(plot.x0)), min(img.size[0], int(plot.x1))
    span = max(1, x1_i - x0_i)
    u = np.linspace(0.0, 1.0, span, dtype=np.float32)
    fade = np.clip(np.minimum(u / 0.20, (1.0 - u) / 0.20), 0.0, 1.0)
    fade = (fade * fade * (3.0 - 2.0 * fade))[None, :]
    arr[:, x0_i:x1_i, 3] *= fade
    arr[:, :x0_i, 3] = 0.0
    arr[:, x1_i:, 3] = 0.0
    img.alpha_composite(Image.fromarray(arr.astype(np.uint8), mode="RGBA"))
    return img


def _draw_dashed_h(d: ImageDraw.ImageDraw, x0: float, x1: float, y: float, fill, width: int = 2, dash: int = 10, gap: int = 8):
    x = x0
    while x < x1:
        d.line([(x, y), (min(x + dash, x1), y)], fill=fill, width=width)
        x += dash + gap


def _draw_dashed_v(d: ImageDraw.ImageDraw, x: float, y0: float, y1: float, fill, width: int = 2, dash: int = 10, gap: int = 8):
    y = y0
    while y < y1:
        d.line([(x, y), (x, min(y + dash, y1))], fill=fill, width=width)
        y += dash + gap


def _draw_arrow_2x(
    img: Image.Image,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: Tuple[int, int, int, int],
    width: int = 4,
    head_len: float = 16.0,
) -> Image.Image:
    """Draw a crisp 2x anti-aliased vector arrow."""
    hi = Image.new("RGBA", (img.size[0] * 2, img.size[1] * 2), (0, 0, 0, 0))
    dh = ImageDraw.Draw(hi)
    x0, y0 = p0[0] * 2.0, p0[1] * 2.0
    x1, y1 = p1[0] * 2.0, p1[1] * 2.0
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    if L < 2.0:
        return img
    ux, uy = dx / L, dy / L
    hl = head_len * 2.0
    hw = hl * 0.42
    bx, by = x1 - ux * hl, y1 - uy * hl
    dh.line([(x0, y0), (bx + ux * 4.0, by + uy * 4.0)], fill=color, width=width * 2)
    dh.polygon(
        [(x1, y1), (bx - uy * hw, by + ux * hw), (bx + uy * hw, by - ux * hw)],
        fill=color,
    )
    lo = hi.resize(img.size, Image.Resampling.LANCZOS)
    img.alpha_composite(lo)
    return img


def _draw_derivation_stack(
    d: ImageDraw.ImageDraw,
    rx: float,
    lines: Sequence[Tuple[float, float, str, int, str]],
    active_i: int,
    highlight_last_gold: bool = False,
) -> None:
    f_note = ck.get_font("sans_med", 22)
    for idx, (prog, ly, expr, fsz, note) in enumerate(lines):
        if prog <= 0.01:
            continue
        is_act = idx == active_i
        dim = 1.0 if is_act else 0.80
        a_i = int(255 * prog * dim)
        _, f_h = ck.measure_math_expr(d, expr, fsz)
        note_y = ly - max(36.0, f_h * 0.54) - 18.0
        if note:
            d.text((rx, note_y), note, font=f_note, fill=(*SOFT_WHITE, int(235 * prog * dim)), anchor="ls")
        w_f, h_f = ck.draw_math_expr(
            d, (rx, ly + (1.0 - prog) * 12.0), expr, size=fsz,
            fill=(*PURE_WHITE, a_i), anchor="lm", color_map=_dim_math_colors(a_i, is_act),
        )
        if idx == len(lines) - 1 and highlight_last_gold:
            ul_y = ly + max(42.0, h_f * 0.56) + 10.0
            d.line([(rx, ul_y), (rx + w_f * prog, ul_y)], fill=(*GOLD, int(235 * prog)), width=3)


def _draw_minimal_subtitle(img: Image.Image, subtitle: str, sub_alpha: float) -> Image.Image:
    sa = clamp(sub_alpha)
    if sa <= 0.01 or not subtitle:
        return img
    w, h = img.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    grad_h = int(h * 0.12)
    grad = np.zeros((grad_h, 1, 4), dtype=np.uint8)
    gy = np.linspace(0.0, 1.0, grad_h)
    grad[:, 0, 3] = np.clip((gy ** 1.4) * 195.0 * sa, 0, 255).astype(np.uint8)
    layer.alpha_composite(Image.fromarray(np.repeat(grad, w, axis=1), mode="RGBA"), dest=(0, h - grad_h))

    d = ImageDraw.Draw(layer)
    f_sub = ck.get_font("sans_med", 31)
    sx, sy = w // 2, h - 54
    for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (0, 4)):
        d.text((sx + ox, sy + oy), subtitle, font=f_sub, fill=(0, 0, 0, int(205 * sa)), anchor="mm")
    d.text((sx, sy), subtitle, font=f_sub, fill=(248, 249, 252, int(252 * sa)), anchor="mm")
    img.alpha_composite(layer)
    return img


def _scene_beats(manifest: Dict, scene_name: str) -> Tuple[float, float, List[Dict]]:
    segs = [s for s in manifest["segments"] if s["scene"] == scene_name]
    return float(segs[0]["start"]), float(segs[-1]["end"]), segs


# ---------------------------------------------------------------------------
# Scene 1: 1919 Rothamsted & Multiple-Comparison Explosion
# ---------------------------------------------------------------------------


def render_s1_rothamsted(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "01_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "01_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "01_03", rise=0.85)
    p4 = ck.beat_progress(t, segs, "01_04", rise=0.85)

    # Left half: Feathered Fisher portrait (fades out cleanly before network graph in p3)
    port_alpha = p1 * (1.0 - ease_in_out_cubic(p3))
    if FISHER_IMG.exists() and port_alpha > 0.01:
        img = ck.draw_feathered_portrait_half(
            img, FISHER_IMG, side="left",
            name="Ronald A. Fisher", years="1890–1962 · Rothamsted 1919",
            progress=clamp(local_t / max(1.0, segs[1]["end"] - s0)),
            alpha=port_alpha * 0.92,
            width_frac=0.45, feather_frac=0.42,
            headroom_pad=0.18, highlight_compress=0.12,
            zoom_start=1.00, zoom_end=1.05,
        )

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Right half during 01_01-01_02: Broadbalk wheat strips (1843–1919)
    wheat_a = p1 * (1.0 - ease_in_out_cubic(p3))
    if wheat_a > 0.01:
        d.text((1310, 148), "洛桑实验站 · 76 年小麦田档案 (1843–1919)", font=ck.get_font("serif_heavy", 32),
               fill=(*GOLD_BRIGHT, int(245 * wheat_a)), anchor="mm")
        strip_x0, strip_y0 = 920, 235
        sw, sh = 148, 340
        for col_i in range(5):
            sx = strip_x0 + col_i * (sw + 14)
            soil_g = 0.2 + 0.16 * col_i
            yield_h = sh * (0.45 + 0.08 * math.sin(local_t * 1.6 + col_i * 1.1) + 0.06 * col_i)
            # Subtle soil gradient strip
            d.rectangle([sx, strip_y0, sx + sw, strip_y0 + sh], outline=(*MUTED_AXIS, int(115 * wheat_a)), width=2)
            # Yield stalks inside plot
            n_stalks = 12
            for st_i in range(n_stalks):
                kx = sx + 12 + st_i * ((sw - 24) / (n_stalks - 1))
                sway = 3.5 * math.sin(local_t * 2.1 + st_i * 0.6 + col_i)
                top_y = strip_y0 + sh - yield_h * (0.78 + 0.22 * math.sin(st_i * 1.7 + col_i))
                col_stalk = GOLD if col_i in (1, 3) else ICE_BLUE
                d.line([(kx, strip_y0 + sh - 6), (kx + sway, top_y)], fill=(*col_stalk, int(205 * wheat_a * max(0.35, p2))), width=3)
                d.ellipse([kx + sway - 3, top_y - 3, kx + sway + 3, top_y + 3], fill=(*GOLD_BRIGHT, int(220 * wheat_a * max(0.35, p2))))
            d.text((sx + sw / 2, strip_y0 + sh + 26), f"肥料 {col_i + 1}", font=ck.get_font("sans_med", 21),
                   fill=(*SOFT_WHITE, int(235 * wheat_a)), anchor="mm")
        if p2 > 0.02:
            d.text((1310, 665), "肥力梯度与随机波动混在一起：如何对比 5 组？", font=ck.get_font("sans_med", 26),
                   fill=(*ICE_BRIGHT, int(245 * wheat_a * p2)), anchor="mm")

    # Phase 2 (01_03 - 01_04): Multiple-Comparison Pairwise Explosion (k=5 -> 10 pairs, k=10 -> 45 pairs)
    if p3 > 0.01:
        k_val = 10 if p4 > 0.28 else 5
        blend_k = smoothstep(0.20, 0.72, p4)
        cx, cy = 465.0, 445.0
        rad = 225.0
        n_nodes = 10
        vis_nodes = 5 if blend_k < 0.05 else 10
        node_pos = []
        for idx in range(vis_nodes):
            ang = -math.pi / 2 + idx * (math.tau / vis_nodes)
            node_pos.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))

        # Draw pairwise edges
        edge_count = 0
        for i in range(vis_nodes):
            for j in range(i + 1, vis_nodes):
                edge_count += 1
                is_false_pos = (edge_count % 3 == 0) or (vis_nodes == 10 and edge_count % 2 == 1)
                pulse = 0.65 + 0.35 * math.sin(local_t * 4.2 + edge_count * 0.5)
                ecol = CORAL_RED if is_false_pos else MUTED_AXIS
                ea = int((185 if is_false_pos else 85) * p3 * pulse)
                d.line([node_pos[i], node_pos[j]], fill=(*ecol, ea), width=2 if vis_nodes == 10 else 3)

        for idx, (nx, ny) in enumerate(node_pos):
            d.ellipse([nx - 18, ny - 18, nx + 18, ny + 18], fill=(12, 16, 24, int(240 * p3)), outline=(*ICE_BLUE, int(240 * p3)), width=3)
            d.text((nx, ny), str(idx + 1), font=ck.get_font("math", 20), fill=(*PURE_WHITE, int(245 * p3)), anchor="mm")

        pairs_n = int(round(lerp(10, 45, blend_k)))
        fwer_pct = lerp(40.1, 90.1, blend_k)
        d.text((cx, 128), f"k = {k_val} 组 → {pairs_n} 对比较", font=ck.get_font("serif_heavy", 31),
               fill=(*CORAL_BRIGHT, int(250 * p3)), anchor="mm")
        d.text((cx, 791), "独立检验示意 · 每次 α = 0.05", font=ck.get_font("sans_med", 26),
               fill=(*SOFT_WHITE, int(242 * p3)), anchor="mm")
        ck.draw_math_expr(
            d, (cx, 735), r"\text{FWER} = 1 - (1 - \alpha)^{\binom{k}{2}} \approx " + f"{fwer_pct:.1f}\\%",
            size=34, fill=(*CORAL_BRIGHT, int(252 * p3)), anchor="mm", color_map=_dim_math_colors(int(252 * p3), True),
        )

        # Right half: FWER curve vs k
        plot_f = ck.PlotArea(940, 215, 1680, 625, 2.0, 11.0, 0.0, 100.0)
        ks = np.linspace(2.0, 10.0, 180)
        fwer_y = 100.0 * (1.0 - (1.0 - 0.05) ** (ks * (ks - 1.0) / 2.0))
        img.alpha_composite(ov)
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        img = _draw_minimal_axes(
            img, plot_f,
            xticks=[(2.0, "2"), (5.0, "5"), (8.0, "8"), (10.0, "10")],
            yticks=[(5.0, "5%"), (40.0, "40%"), (90.0, "90%")],
            xlabel_expr="k", ylabel_text="至少一次假阳性概率", alpha=p3, show_y=True,
        )
        img = _draw_aa_curve(img, plot_f, ks, fwer_y, CORAL_RED, progress=ease_out_cubic(p3), width=4, alpha=p3, soft_glow=True, spark_u=(local_t * 0.25) % 1.0)

        # Highlight k=5 and k=10 points cleanly
        p_k5 = plot_f.to_px(5.0, 40.13)
        d.ellipse([p_k5[0] - 8, p_k5[1] - 8, p_k5[0] + 8, p_k5[1] + 8], fill=(*GOLD_BRIGHT, int(250 * p3)))
        d.text((p_k5[0] + 18, p_k5[1] + 18), "k=5: 40.1%", font=ck.get_font("math", 23), fill=(*GOLD_BRIGHT, int(245 * p3)), anchor="lm")

        if p4 > 0.15:
            p_k10 = plot_f.to_px(10.0, 90.06)
            d.ellipse([p_k10[0] - 9, p_k10[1] - 9, p_k10[0] + 9, p_k10[1] + 9], fill=(*CORAL_BRIGHT, int(255 * p4)))
            d.text((p_k10[0] - 18, p_k10[1] - 24), "k=10: 90.1%", font=ck.get_font("math", 24), fill=(*CORAL_BRIGHT, int(252 * p4)), anchor="rm")
            ck.draw_math_expr(
                d, (1310, 742), r"\text{费雪的破局：用一个全局统计量同时比较所有组}",
                size=28, fill=(*GOLD_BRIGHT, int(248 * p4)), anchor="mm",
            )

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.025))

    p_m = ease_out_cubic(smoothstep(0.25, 0.90, local_t))
    if p_m > 0.01:
        mood = "shocked" if p4 > 0.30 else ("curious" if p3 > 0.20 else "explain")
        pos_m = (1765.0, 862.0) if p3 > 0.2 else (1745.0, 862.0)
        look_m = (465.0, 445.0) if p3 > 0.2 else (1200.0, 420.0)
        img = ck.draw_sigma_creature(
            img, pos=pos_m, scale=0.60, t=t, mood=mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=look_m, talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 2: Algebraic Deviation Split & Cross-Term Cancellation
# ---------------------------------------------------------------------------


def render_s2_decomposition(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "02_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "02_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "02_03", rise=0.85)
    p4 = ck.beat_progress(t, segs, "02_04", rise=0.85)
    p5 = ck.beat_progress(t, segs, "02_05", rise=0.85)

    groups, g_means, grand_m = _anova_groups_data()
    plot_g = ck.PlotArea(125, 195, 815, 735, 0.4, 4.6, 1.8, 7.2)
    img = _draw_minimal_axes(
        img, plot_g,
        xticks=[(1.0, "组 1"), (2.0, "组 2"), (3.0, "组 3"), (4.0, "组 4")],
        yticks=[(2.0, "2"), (4.0, "4"), (6.0, "6"), (7.0, "7")],
        ylabel_text="观测值 X", alpha=p1, show_y=True,
    )

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Grand mean line
    _, y_gm = plot_g.to_px(1.0, grand_m)
    _draw_dashed_h(d, plot_g.x0, plot_g.x1, y_gm, (*PURE_WHITE, int(195 * p1)), width=2)
    ck.draw_math_expr(d, (plot_g.x1 - 10, y_gm - 22), r"\bar{X}_{\cdot\cdot}", size=25, fill=(*PURE_WHITE, int(235 * p1)), anchor="rm")

    # Plot group points & means
    focus_g, focus_j = 2, 1  # Highlight group 3, obs 2 (high positive point)
    target_pt = groups[focus_g][focus_j]
    for gi, pts in enumerate(groups):
        gx = gi + 1.0
        gm = g_means[gi]
        x_m, y_m = plot_g.to_px(gx, gm)
        # Group mean bar
        d.line([(x_m - 36, y_m), (x_m + 36, y_m)], fill=(*GOLD, int(235 * p1)), width=4)
        for ji, yv in enumerate(pts):
            jitter = ((ji - 2.5) * 0.055) + 0.012 * math.sin(local_t * 2.0 + ji + gi)
            px, py = plot_g.to_px(gx + jitter, float(yv))
            is_foc = (gi == focus_g and ji == focus_j)
            r = 8 if is_foc else 5
            col = GOLD_BRIGHT if is_foc else ICE_BLUE
            d.ellipse([px - r, py - r, px + r, py + r], fill=(*col, int(245 * p1)))

    # Visual split of one observation: total -> between (gold) + within (ice blue)
    fx, fy_obs = plot_g.to_px(focus_g + 1.0 - 0.10, float(target_pt))
    _, fy_gm_loc = plot_g.to_px(focus_g + 1.0, g_means[focus_g])
    if p1 > 0.05:
        x_tot = fx - 54
        d.line([(x_tot, y_gm), (x_tot, fy_obs)], fill=(*PURE_WHITE, int(235 * p1)), width=4)
        d.text((x_tot - 12, 0.5 * (y_gm + fy_obs)), "总偏差", font=ck.get_font("sans_bold", 21), fill=(*PURE_WHITE, int(240 * p1)), anchor="rm")

    if p2 > 0.05:
        x_btw = fx + 58
        x_wth = fx + 88
        d.line([(x_btw, y_gm), (x_btw, fy_gm_loc)], fill=(*GOLD, int(248 * p2)), width=5)
        d.text((x_btw + 14, 0.5 * (y_gm + fy_gm_loc)), "组间", font=ck.get_font("sans_bold", 20), fill=(*GOLD_BRIGHT, int(245 * p2)), anchor="lm")
        d.line([(x_wth, fy_gm_loc), (x_wth, fy_obs)], fill=(*ICE_BLUE, int(248 * p2)), width=5)
        d.text((x_wth + 14, 0.5 * (fy_gm_loc + fy_obs)), "组内", font=ck.get_font("sans_bold", 20), fill=(*ICE_BRIGHT, int(245 * p2)), anchor="lm")

    # Right half: Zero-leap algebraic derivation
    rx = 915.0
    lines = [
        (p1, 185.0, r"X_{ij} - \bar{X}_{\cdot\cdot} = (\bar{X}_{i\cdot} - \bar{X}_{\cdot\cdot}) + (X_{ij} - \bar{X}_{i\cdot})", 30, "1. 单点偏差恒等拆分"),
        (p3, 335.0, r"\sum_{i=1}^{k}\sum_{j=1}^{n_i} (X_{ij}-\bar{X}_{\cdot\cdot})^2 = \text{SSB} + \text{SSW} + \text{交叉项}", 30, "2. 两边平方并对所有样本求和"),
        (p4, 515.0, r"2\sum_{i=1}^{k} (\bar{X}_{i\cdot}-\bar{X}_{\cdot\cdot}) \sum_{j=1}^{n_i} (X_{ij}-\bar{X}_{i\cdot}) = 0", 29, "3. 每组内残差之和恒为 0，交叉项消失"),
        (p5, 705.0, r"\text{SST} = \text{SSB} + \text{SSW}", 48, "4. 方差分析核心恒等式"),
    ]
    act = 3 if p5 > 0.25 else (2 if p4 > 0.25 else (1 if p3 > 0.25 else 0))
    _draw_derivation_stack(d, rx, lines, active_i=act, highlight_last_gold=(p5 > 0.35))

    # Cross-out slash exactly across "交叉项" once p4 completes
    if p4 > 0.65:
        slash_a = smoothstep(0.65, 1.0, p4)
        w_line2, _ = ck.measure_math_expr(d, lines[1][2], lines[1][3])
        sx0 = rx + w_line2 - 96.0
        sy0 = 335.0 + 18.0
        sx1 = sx0 + 98.0 * slash_a
        sy1 = sy0 - 36.0 * slash_a
        d.line([(sx0, sy0), (sx1, sy1)], fill=(*CORAL_RED, int(245 * slash_a)), width=4)

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.022))

    p_m = ease_out_cubic(smoothstep(0.15, 0.85, local_t))
    if p_m > 0.01:
        mood = "eureka" if p5 > 0.35 else ("curious" if p4 > 0.20 else "explain")
        img = ck.draw_sigma_creature(
            img, pos=(1765.0, 862.0), scale=0.60, t=t, mood=mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=(1260.0, 520.0 if p4 > 0.2 else 240.0),
            talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 3: High-Dimensional Orthogonal Geometry in R^N
# ---------------------------------------------------------------------------


def render_s3_geometry(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "03_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "03_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "03_03", rise=0.85)
    p4 = ck.beat_progress(t, segs, "03_04", rise=0.85)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Left half: Animated 3D subspace plane + orthogonal right triangle in R^N
    # Gentle orbital sway so the subspace clearly feels 3D geometric
    tilt = 0.08 * math.sin(local_t * 0.9)
    origin = (230.0, 645.0)
    # Tilted group-mean subspace parallelogram
    plane_pts = [
        (140.0, 695.0),
        (785.0, 665.0 + tilt * 80.0),
        (855.0, 480.0 + tilt * 60.0),
        (250.0, 505.0),
    ]
    d.polygon(plane_pts, fill=(26, 38, 56, int(115 * p1)), outline=(*MUTED_AXIS, int(135 * p1)))
    d.line([(720, 686), (720, 646)], fill=(*GOLD, int(145 * p1)), width=2)
    d.text((720, 706), "k−1 维组间子空间", font=ck.get_font("sans_med", 21), fill=(*GOLD_BRIGHT, int(232 * p1)), anchor="mm")

    # Vectors forming right triangle: origin -> x_hat (Gold, in subspace) -> x_obs (White hypotenuse)
    x_hat = (635.0, 608.0 + tilt * 65.0)
    x_obs = (635.0, 235.0 + tilt * 30.0)

    img.alpha_composite(ov)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Total centered vector (hypotenuse)
    x_cur = (lerp(origin[0], x_obs[0], ease_out_cubic(p1)), lerp(origin[1], x_obs[1], ease_out_cubic(p1)))
    img = _draw_arrow_2x(img, origin, x_cur, (*PURE_WHITE, int(248 * p1)), width=5)

    # Projection vectors (Between Gold, Within Ice Blue)
    if p2 > 0.02:
        e2 = ease_out_cubic(p2)
        xh_cur = (lerp(origin[0], x_hat[0], e2), lerp(origin[1], x_hat[1], e2))
        img = _draw_arrow_2x(img, origin, xh_cur, (*GOLD, int(252 * p2)), width=5)
        xo_cur = (lerp(x_hat[0], x_obs[0], e2), lerp(x_hat[1], x_obs[1], e2))
        img = _draw_arrow_2x(img, x_hat, xo_cur, (*ICE_BLUE, int(252 * p2)), width=5)

        # Orthogonal right-angle square at x_hat
        if p2 > 0.35:
            sq_a = smoothstep(0.35, 0.9, p2)
            # unit directions along origin->x_hat and x_hat->x_obs
            vx, vy = origin[0] - x_hat[0], origin[1] - x_hat[1]
            vl = math.hypot(vx, vy)
            ux, uy = (vx / vl) * 26.0, (vy / vl) * 26.0
            wx, wy = x_obs[0] - x_hat[0], x_obs[1] - x_hat[1]
            wl = math.hypot(wx, wy)
            tx, ty = (wx / wl) * 26.0, (wy / wl) * 26.0
            p_a = (x_hat[0] + ux, x_hat[1] + uy)
            p_b = (x_hat[0] + ux + tx, x_hat[1] + uy + ty)
            p_c = (x_hat[0] + tx, x_hat[1] + ty)
            d.line([p_a, p_b, p_c], fill=(*GOLD_BRIGHT, int(245 * sq_a)), width=3)

    # Labels on vectors
    if p1 > 0.25:
        d.text((385, 395), "总偏差向量", font=ck.get_font("sans_bold", 23), fill=(*PURE_WHITE, int(242 * p1)), anchor="rm")
        ck.draw_math_expr(d, (385, 430), r"x - \bar{x}", size=28, fill=(*PURE_WHITE, int(242 * p1)), anchor="rm")
    if p2 > 0.25:
        d.text((430, 646), "组间向量", font=ck.get_font("sans_bold", 22), fill=(*GOLD_BRIGHT, int(245 * p2)), anchor="mt")
        d.text((662, 415), "组内残差", font=ck.get_font("sans_bold", 22), fill=(*ICE_BRIGHT, int(245 * p2)), anchor="lm")
        d.text((662, 448), "（垂直正交）", font=ck.get_font("sans_med", 19), fill=(*ICE_BLUE, int(225 * p2)), anchor="lm")

    # Right half: Pythagoras & Degrees of Freedom
    rx = 940.0
    lines = [
        (p1, 185.0, r"x - \bar{x} \in \mathbb{R}^N \quad (\text{中心化后位于 } N-1 \text{ 维})", 27, "1. 全体观测构成高维向量"),
        (p2, 345.0, r"(\hat{x} - \bar{x}) \text{ ⊥ } (x - \hat{x})", 31, "2. 组间投影与组内残差严格正交"),
        (p3, 515.0, r"‖x-\bar{x}‖^2 = ‖\hat{x}-\bar{x}‖^2 + ‖x-\hat{x}‖^2", 31, "3. 高维空间里的勾股定理"),
        (p4, 695.0, r"N - 1 = (k - 1) + (N - k)", 44, "4. 子空间维度（自由度）同步拆分"),
    ]
    act = 3 if p4 > 0.25 else (2 if p3 > 0.25 else (1 if p2 > 0.25 else 0))
    _draw_derivation_stack(d, rx, lines, active_i=act, highlight_last_gold=(p4 > 0.35))

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.024))

    p_m = ease_out_cubic(smoothstep(0.15, 0.85, local_t))
    if p_m > 0.01:
        mood = "happy" if p4 > 0.35 else ("eureka" if p3 > 0.25 else "thinking")
        img = ck.draw_sigma_creature(
            img, pos=(1765.0, 862.0), scale=0.60, t=t, mood=mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=(635.0, 450.0),
            talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 4: Mean Squares (MSB vs MSW)
# ---------------------------------------------------------------------------


def render_s4_mean_squares(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "04_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "04_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "04_03", rise=0.85)
    p4 = ck.beat_progress(t, segs, "04_04", rise=0.85)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Left half: Animated Expected Mean Square bar meter (MSW stays at sigma^2; MSB rises when signal turns on)
    d.text((470, 138), "平均每份自由度的方差能量（均方）", font=ck.get_font("serif_heavy", 30), fill=(*PURE_WHITE, int(248 * p1)), anchor="mm")

    base_y = 685.0
    sigma_h = 185.0  # pixel height representing sigma^2
    sigma_y = base_y - sigma_h
    x_bar_left, x_bar_right = 175.0, 770.0

    # Baseline dashed line for sigma^2
    _draw_dashed_h(d, x_bar_left, x_bar_right, sigma_y, (*CORAL_BRIGHT, int(215 * max(p2, p3))), width=2)
    if max(p2, p3) > 0.05:
        ck.draw_math_expr(d, (x_bar_right + 14, sigma_y), r"\sigma^2", size=32, fill=(*CORAL_RED, int(245 * max(p2, p3))), anchor="lm")

    # MSW bar (anchored at sigma^2 with small natural sampling jitter)
    w_bar = 140.0
    msw_cx = 320.0
    jitter_w = 10.0 * math.sin(local_t * 2.2)
    msw_h = (sigma_h + jitter_w) * ease_out_cubic(p2)
    if p2 > 0.01:
        d.rectangle([msw_cx - w_bar / 2, base_y - msw_h, msw_cx + w_bar / 2, base_y], fill=(*ICE_BLUE, int(215 * p2)))
        d.text((msw_cx, base_y + 24), "组内均方 MSW", font=ck.get_font("sans_bold", 23), fill=(*ICE_BRIGHT, int(248 * p2)), anchor="mt")
        d.text((msw_cx, base_y - msw_h - 18), "纯噪声基准", font=ck.get_font("sans_med", 20), fill=(*ICE_BRIGHT, int(235 * p2)), anchor="mb")

    # MSB bar (equals sigma^2 under H0 in p3, then climbs dramatically with signal energy in p4)
    msb_cx = 605.0
    sig_boost = 215.0 * ease_in_out_cubic(p4) + 12.0 * math.sin(local_t * 2.6 + 1.0)
    msb_h = (sigma_h + sig_boost) * ease_out_cubic(max(p2 * 0.35, p3))
    if max(p2, p3) > 0.05:
        a_msb = clamp(max(p3, p4))
        # Noise part (bottom) + Signal part (top)
        noise_part = min(msb_h, sigma_h)
        d.rectangle([msb_cx - w_bar / 2, base_y - noise_part, msb_cx + w_bar / 2, base_y], fill=(*GOLD, int(195 * a_msb)))
        if msb_h > sigma_h + 4:
            d.rectangle([msb_cx - w_bar / 2, base_y - msb_h, msb_cx + w_bar / 2, base_y - sigma_h], fill=(*GOLD_BRIGHT, int(245 * a_msb)))
            d.text((msb_cx, base_y - msb_h - 20), "真处理信号！", font=ck.get_font("sans_bold", 22), fill=(*GOLD_BRIGHT, int(252 * p4)), anchor="mb")
        d.text((msb_cx, base_y + 24), "组间均方 MSB", font=ck.get_font("sans_bold", 23), fill=(*GOLD_BRIGHT, int(248 * a_msb)), anchor="mt")

    d.line([(x_bar_left, base_y), (x_bar_right, base_y)], fill=(*MUTED_AXIS, int(210 * p1)), width=2)

    # Right half: Mean Square formulas & expectations
    rx = 910.0
    lines = [
        (p1, 190.0, r"\text{MSW} = \frac{\text{SSW}}{N - k}, \quad\quad \text{MSB} = \frac{\text{SSB}}{k - 1}", 34, "1. 平方和分别除以各自自由度"),
        (p2, 365.0, r"\mathbb{E}[\text{MSW}] = \sigma^2 \quad (\text{无论组均值是否相等})", 30, "2. 组内均方永远估计背景噪声"),
        (p3, 535.0, r"H_0: \mu_1 = \cdots = \mu_k \;\Rightarrow\; \mathbb{E}[\text{MSB}] = \sigma^2", 30, "3. 原假设成立时，组间均方同样等于噪声"),
        (p4, 705.0, r"H_1:\; \mathbb{E}[\text{MSB}] = \sigma^2 + \frac{1}{k-1}\;\sum_{i=1}^{k} n_i(\mu_i - \bar{\mu})^2", 29, "4. 若存在真实效应，MSB 必然抬高"),
    ]
    act = 3 if p4 > 0.25 else (2 if p3 > 0.25 else (1 if p2 > 0.25 else 0))
    _draw_derivation_stack(d, rx, lines, active_i=act, highlight_last_gold=(p4 > 0.35))

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.022))

    p_m = ease_out_cubic(smoothstep(0.15, 0.85, local_t))
    if p_m > 0.01:
        mood = "curious" if p4 > 0.25 else "explain"
        img = ck.draw_sigma_creature(
            img, pos=(1765.0, 862.0), scale=0.60, t=t, mood=mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=(605.0, 380.0),
            talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 5: Chi-square Ratio, sigma^2 Cancellation & Snedecor's F-Distribution
# ---------------------------------------------------------------------------


def render_s5_f_distribution(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "05_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "05_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "05_03", rise=0.85)
    p4 = ck.beat_progress(t, segs, "05_04", rise=0.85)
    p5 = ck.beat_progress(t, segs, "05_05", rise=0.85)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Top derivation strip: ratio cancels unknown sigma^2
    if p1 > 0.01:
        ck.draw_math_expr(
            d, (960.0, 150.0),
            r"F = \frac{\text{MSB}}{\text{MSW}} = \frac{\left(\text{SSB}/\sigma^2\right)/(k-1)}{\left(\text{SSW}/\sigma^2\right)/(N-k)} = \frac{\chi^2_{k-1}/(k-1)}{\chi^2_{N-k}/(N-k)} \text{ ∼ } F_{k-1,\, N-k}",
            size=38, fill=(*PURE_WHITE, int(252 * p1)), anchor="mm", color_map=_dim_math_colors(int(252 * p1), True),
        )
    if p2 > 0.05:
        d.text((960.0, 232.0), "正交独立卡方相除，未知方差 σ² 上下约去 · George W. Snedecor (1934)", font=ck.get_font("sans_med", 24),
               fill=(*GOLD_BRIGHT, int(240 * max(p2, p3))), anchor="mm")

    img.alpha_composite(ov)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Central F-distribution curve plot
    plot_f = ck.PlotArea(220, 305, 1610, 775, 0.0, 5.5, 0.0, 0.85)
    xs = np.linspace(0.0, 5.45, 360)
    # Animate df1=3, df2=20 primary curve + secondary comparison df1=8, df2=40
    ys_main = _f_pdf(xs, 3.0, 20.0)
    ys_alt = _f_pdf(xs, 8.0, 40.0)

    img = _draw_minimal_axes(
        img, plot_f,
        xticks=[(0.0, "0"), (1.0, "1"), (2.0, "2"), (3.10, "3.10 (临界)"), (4.5, "4.5")],
        yticks=[(0.4, "0.4"), (0.8, "0.8")],
        xlabel_expr="F", ylabel_text="概率密度", alpha=max(p2, p3), show_y=True,
    )

    if max(p2, p3) > 0.02:
        prog_c = ease_out_cubic(max(p2 * 0.5, p3))
        img = _draw_aa_curve(img, plot_f, xs, ys_alt, ICE_BLUE, progress=prog_c, width=2, alpha=0.45 * prog_c, soft_glow=False)
        img = _draw_aa_curve(img, plot_f, xs, ys_main, GOLD, progress=prog_c, width=4, alpha=0.95 * prog_c, soft_glow=True, spark_u=(local_t * 0.22) % 1.0)

        # Right-tail rejection region F >= 3.10 (alpha = 0.05 for F(3, 20))
        mask_tail = xs >= 3.10
        if mask_tail.any() and p4 > 0.05:
            xs_t = xs[mask_tail]
            ys_t = ys_main[mask_tail]
            poly_pts = [plot_f.to_px(float(xs_t[0]), 0.0)]
            for xv, yv in zip(xs_t, ys_t):
                poly_pts.append(plot_f.to_px(float(xv), float(yv)))
            poly_pts.append(plot_f.to_px(float(xs_t[-1]), 0.0))
            d.polygon(poly_pts, fill=(*CORAL_RED, int(135 * max(p4, p5))))
            px_crit, py_crit = plot_f.to_px(3.10, float(_f_pdf(np.array([3.10]), 3.0, 20.0)[0]))
            _draw_dashed_v(d, px_crit, py_crit - 35, plot_f.y1, (*CORAL_BRIGHT, int(235 * max(p4, p5))), width=2)
            d.text((px_crit + 18, py_crit - 48), "右尾拒绝域 (α = 0.05)", font=ck.get_font("sans_bold", 22), fill=(*CORAL_BRIGHT, int(248 * max(p4, p5))), anchor="lb")

        # Curve legends cleanly in upper right open space
        d.text((1380, 345), "F(3, 20)", font=ck.get_font("math", 25), fill=(*GOLD_BRIGHT, int(240 * prog_c)), anchor="lm")
        d.text((1380, 385), "F(8, 40)", font=ck.get_font("math", 23), fill=(*ICE_BLUE, int(205 * prog_c)), anchor="lm")

    # Observed F marker: hovers near 1.0 under H0 (p4), then surges to 4.35 in right tail (p5)
    if p4 > 0.05:
        f_h0 = 1.0 + 0.25 * math.sin(local_t * 2.8)
        f_obs = lerp(f_h0, 4.35, ease_in_out_cubic(p5))
        px_obs, _ = plot_f.to_px(f_obs, 0.0)
        col_obs = CORAL_BRIGHT if f_obs > 3.10 else ICE_BRIGHT
        d.line([(px_obs, plot_f.y1 - 190), (px_obs, plot_f.y1)], fill=(*col_obs, int(245 * p4)), width=4)
        d.ellipse([px_obs - 9, plot_f.y1 - 9, px_obs + 9, plot_f.y1 + 9], fill=(*col_obs, 255))
        lbl_expr = (
            r"\text{观测 } F = " + f"{f_obs:.2f}" + r"\text{（拒绝 } H_0\text{）}"
            if f_obs > 3.10
            else r"H_0\text{ 下 } F \approx " + f"{f_obs:.2f}"
        )
        ck.draw_math_expr(
            d, (px_obs, plot_f.y1 - 210), lbl_expr, size=25,
            fill=(*col_obs, int(252 * p4)), anchor="mm",
        )

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.022))

    p_m = ease_out_cubic(smoothstep(0.15, 0.85, local_t))
    if p_m > 0.01:
        mood = "eureka" if p5 > 0.35 else "explain"
        img = ck.draw_sigma_creature(
            img, pos=(1765.0, 862.0), scale=0.60, t=t, mood=mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=(1150.0, 580.0),
            talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 6: Randomized Complete Block Design (RCBD) & 3 Principles
# ---------------------------------------------------------------------------


def render_s6_blocking(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "06_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "06_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "06_03", rise=0.85)
    p4 = ck.beat_progress(t, segs, "06_04", rise=0.85)

    grid = _wheat_block_data()
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Left half: 4x4 wheat field with East-to-West fertility gradient -> RCBD blocks
    d.text((485, 138), "洛桑麦田：随机区组剥离土壤肥力梯度", font=ck.get_font("serif_heavy", 30), fill=(*PURE_WHITE, int(248 * p1)), anchor="mm")
    gx0, gy0 = 155, 225
    cw, ch = 155, 108
    gap = 12
    treat_names = ["A", "B", "C", "D"]
    perm_rows = [[0, 1, 2, 3], [2, 0, 3, 1], [1, 3, 0, 2], [3, 2, 1, 0]]

    for r in range(4):
        # Soil fertility cue per row (East->West / Top->Bottom)
        row_y = gy0 + r * (ch + gap)
        if p2 > 0.05:
            d.text((gx0 - 16, row_y + ch / 2), f"区组 {r + 1}", font=ck.get_font("sans_bold", 21), fill=(*GOLD_BRIGHT, int(240 * p2)), anchor="rm")
        for c in range(4):
            cx = gx0 + c * (cw + gap)
            tr = perm_rows[r][c] if p2 > 0.2 else c
            val = float(grid[r, tr])
            u = clamp((val - 3.2) / 5.0, 0.0, 1.0)
            # When blocking turns on (p3), soil gradient is factored out visually
            grad_factor = (1.0 - 0.72 * ease_in_out_cubic(p3)) * (0.28 * r)
            fill_c = (
                int(lerp(32, 215, clamp(u * 0.65 + grad_factor * 0.45, 0.0, 1.0))),
                int(lerp(62, 175, clamp(u * 0.75, 0.0, 1.0))),
                int(lerp(115, 78, clamp(u * 0.65 + grad_factor * 0.45, 0.0, 1.0))),
            )
            d.rectangle([cx, row_y, cx + cw, row_y + ch], fill=(*fill_c, int(195 * p1)),
                        outline=(*(GOLD if p2 > 0.25 else MUTED_AXIS), int(210 * p1)), width=2)
            d.text((cx + cw / 2, row_y + ch / 2 - 12), f"肥料 {treat_names[tr]}", font=ck.get_font("sans_bold", 22),
                   fill=(*PURE_WHITE, int(248 * p1)), anchor="mm")
            d.text((cx + cw / 2, row_y + ch / 2 + 18), f"{val:.1f}", font=ck.get_font("math", 20),
                   fill=(*SOFT_WHITE, int(220 * p1)), anchor="mm")

    d.text((gx0 + 2 * cw + 1.5 * gap, gy0 + 4 * (ch + gap) + 18), "从上到下土壤肥力递增（同区组内土地肥力接近）",
           font=ck.get_font("sans_med", 21), fill=(*SOFT_WHITE, int(230 * p1)), anchor="mm")

    # Right half: Variance re-partition + Error shrinkage + 3 principles
    rx = 910.0
    if p2 > 0.05:
        ck.draw_math_expr(
            d, (rx, 210.0),
            r"\text{SST} = \text{SS}_{\text{Treat}} + \text{SS}_{\text{Block}} + \text{SSE}",
            size=38, fill=(*PURE_WHITE, int(250 * p2)), anchor="lm", color_map=_dim_math_colors(int(250 * p2), True),
        )

    if p3 > 0.05:
        # Compute exact ANOVA partition from the displayed 1-decimal 4x4 wheat table
        g_disp = np.round(grid, 1)
        gm_w = float(g_disp.mean())
        sst_w = float(np.sum((g_disp - gm_w) ** 2))
        ss_trt_w = float(4.0 * np.sum((g_disp.mean(axis=0) - gm_w) ** 2))
        ss_blk_w = float(4.0 * np.sum((g_disp.mean(axis=1) - gm_w) ** 2))
        sse_w = sst_w - ss_trt_w - ss_blk_w
        f_before = (ss_trt_w / 3.0) / ((sst_w - ss_trt_w) / 12.0)
        f_after = (ss_trt_w / 3.0) / (sse_w / 9.0)

        # Animated stacked bar matching exact table proportions
        bar_y = 335.0
        tot_w = 720.0
        e3 = ease_in_out_cubic(p3)
        w_trt = tot_w * (ss_trt_w / sst_w)
        w_blk = tot_w * (ss_blk_w / sst_w) * e3
        w_err = tot_w - w_trt - w_blk
        d.text((rx, bar_y - 26), "总平方和 SST 拆解（区组化剥离梯度项）：", font=ck.get_font("sans_med", 22), fill=(*SOFT_WHITE, int(235 * p3)), anchor="lm")
        d.rectangle([rx, bar_y, rx + w_trt, bar_y + 44], fill=(*GOLD, int(235 * p3)))
        if w_blk > 4:
            d.rectangle([rx + w_trt, bar_y, rx + w_trt + w_blk, bar_y + 44], fill=(*CORAL_RED, int(215 * p3)))
        d.rectangle([rx + w_trt + w_blk, bar_y, rx + tot_w, bar_y + 44], fill=(*ICE_BLUE, int(220 * p3)))
        d.text((rx + w_trt / 2, bar_y + 68), f"处理 {ss_trt_w / sst_w * 100:.1f}%", font=ck.get_font("sans_bold", 20), fill=(*GOLD_BRIGHT, int(245 * p3)), anchor="mm")
        if w_blk > 140:
            d.text((rx + w_trt + w_blk / 2, bar_y + 68), f"区组梯度 {ss_blk_w / sst_w * 100:.1f}%", font=ck.get_font("sans_bold", 20), fill=(*CORAL_BRIGHT, int(245 * p3)), anchor="mm")
        err_pct = lerp((sst_w - ss_trt_w) / sst_w * 100.0, sse_w / sst_w * 100.0, e3)
        d.text((rx + tot_w, bar_y + 68), f"误差 {err_pct:.1f}%", font=ck.get_font("sans_bold", 20), fill=(*ICE_BRIGHT, int(245 * p3)), anchor="rm")

        f_gain = lerp(f_before, f_after, e3)
        ck.draw_math_expr(
            d, (rx, 475.0),
            r"F = \frac{\text{MS}_{\text{Treat}}}{\text{MSE}} \;\text{↑}\quad (\text{本表 } F: " + f"{f_before:.2f}" + r" \to " + f"{f_gain:.1f}" + ")",
            size=34, fill=(*GOLD_BRIGHT, int(250 * p3)), anchor="lm",
        )

    if p4 > 0.05:
        d.line([(rx, 545), (rx + 720 * ease_out_cubic(p4), 545)], fill=(*MUTED_AXIS, int(130 * p4)), width=2)
        d.text((rx, 592), "费雪实验设计三大原则（1935）", font=ck.get_font("serif_heavy", 28), fill=(*GOLD_BRIGHT, int(248 * p4)), anchor="lm")
        pillars = [
            "1. 重复 (Replication)  — 估计背景噪声方差 σ²",
            "2. 随机化 (Randomization) — 消除未知混杂偏倚",
            "3. 区组化 (Blocking)   — 剥离已知异质性，压低误差",
        ]
        for idx, txt in enumerate(pillars):
            d.text((rx, 650 + idx * 48), txt, font=ck.get_font("sans_med", 24), fill=(*PURE_WHITE, int(242 * p4)), anchor="lm")

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.022))

    p_m = ease_out_cubic(smoothstep(0.15, 0.85, local_t))
    if p_m > 0.01:
        mood = "happy" if p4 > 0.35 else "explain"
        img = ck.draw_sigma_creature(
            img, pos=(1765.0, 862.0), scale=0.60, t=t, mood=mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=(1220.0, 420.0),
            talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 7: Modern AI Ablations & Random-Seed Variance
# ---------------------------------------------------------------------------


def render_s7_ai_ablation(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "07_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "07_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "07_03", rise=0.85)
    p4 = ck.beat_progress(t, segs, "07_04", rise=0.85)

    configs, scores, _ = _ai_ablation_data()
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    d.text((1780, 126), "示意数据", font=ck.get_font("sans_med", 20), fill=(*MUTED_AXIS, int(205 * p1)), anchor="rm")
    d.text((485, 138), "AI 消融实验：配置差距 vs 随机种子波动", font=ck.get_font("serif_heavy", 30), fill=(*PURE_WHITE, int(248 * p1)), anchor="mm")

    plot_ai = ck.PlotArea(140, 215, 845, 735, 0.4, 4.6, 74.5, 81.2)
    img.alpha_composite(ov)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    img = _draw_minimal_axes(
        img, plot_ai,
        xticks=[(1.0, configs[0]), (2.0, configs[1]), (3.0, configs[2]), (4.0, configs[3])],
        yticks=[(75.0, "75%"), (77.0, "77%"), (79.0, "79%"), (81.0, "81%")],
        ylabel_text="评测准确率", alpha=p1, show_y=True,
    )

    grand_m = float(np.concatenate(scores).mean())
    _, y_gm = plot_ai.to_px(1.0, grand_m)
    _draw_dashed_h(d, plot_ai.x0, plot_ai.x1, y_gm, (*MUTED_AXIS, int(175 * p1)), width=2)

    for ci, pts in enumerate(scores):
        cx = ci + 1.0
        cm = float(pts.mean())
        xm, ym = plot_ai.to_px(cx, cm)
        d.line([(xm - 38, ym), (xm + 38, ym)], fill=(*GOLD, int(240 * max(p1, p2))), width=4)
        for si, val in enumerate(pts):
            dx_s = (si - 2.0) * 0.065 + 0.01 * math.sin(local_t * 2.2 + si + ci)
            px, py = plot_ai.to_px(cx + dx_s, float(val))
            d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(*ICE_BLUE, int(235 * p1)))
            if p3 > 0.15:
                d.line([(px, ym), (px, py)], fill=(*ICE_BLUE, int(150 * p3)), width=2)

    if p2 > 0.05:
        p_a = plot_ai.to_px(1.0, float(scores[0].mean()))
        p_b = plot_ai.to_px(2.0, float(scores[1].mean()))
        x_mid = 0.5 * (p_a[0] + p_b[0])
        a_br = int(245 * p2)
        # Dashed horizontal guides from Baseline (76.2%) and +Module A (77.0%) means to midpoint
        _draw_dashed_h(d, p_a[0] + 38.0, x_mid, p_a[1], (*GOLD, int(175 * p2)), width=2, dash=6, gap=5)
        _draw_dashed_h(d, x_mid, p_b[0] - 38.0, p_b[1], (*GOLD, int(175 * p2)), width=2, dash=6, gap=5)
        # Crisp gold vertical bracket spanning the exact +0.8% height difference
        d.line([(x_mid, p_a[1]), (x_mid, p_b[1])], fill=(*GOLD_BRIGHT, a_br), width=4)
        d.line([(x_mid - 10, p_a[1]), (x_mid + 10, p_a[1])], fill=(*GOLD_BRIGHT, a_br), width=3)
        d.line([(x_mid - 10, p_b[1]), (x_mid + 10, p_b[1])], fill=(*GOLD_BRIGHT, a_br), width=3)
        # Clean leader from top of +0.8% bracket up to callout label
        y_lbl = 330.0
        _draw_dashed_v(d, x_mid, y_lbl + 24.0, p_b[1] - 6.0, (*GOLD, int(165 * p2)), width=2, dash=7, gap=6)
        d.text((x_mid, y_lbl), "+0.8% 可信吗？", font=ck.get_font("sans_bold", 24),
               fill=(*GOLD_BRIGHT, int(250 * p2)), anchor="mm")

    # Right half: ANOVA mapping for AI labs
    rx = 925.0
    lines = [
        (p1, 200.0, r"k = 4 \text{ 套配置} \times n = 5 \text{ 颗随机种子}", 32, "1. 小样本消融实验常见结构"),
        (p3, 365.0, r"F = \frac{\text{配置间均方 MSB}}{\text{种子内均方 MSW}}", 38, "2. 用 F 检验判断配置是否真有效"),
        (p4, 545.0, r"\text{SST} = \text{SS}_{\text{Config}} + \text{SS}_{\text{Task}} + \text{SSE}", 34, "3. 把不同测试任务当成区组剥离难度差"),
    ]
    act = 2 if p4 > 0.25 else (1 if p3 > 0.25 else 0)
    _draw_derivation_stack(d, rx, lines, active_i=act, highlight_last_gold=(p4 > 0.35))

    if p3 > 0.35:
        d.text((rx, 705.0), "只有 F 显著大于临界值，才能说改进不是随机种子运气。", font=ck.get_font("sans_med", 24),
               fill=(*ICE_BRIGHT, int(245 * p3)), anchor="lm")

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.022))

    p_m = ease_out_cubic(smoothstep(0.15, 0.85, local_t))
    if p_m > 0.01:
        mood = "explain" if p3 > 0.25 else "thinking"
        img = ck.draw_sigma_creature(
            img, pos=(1765.0, 862.0), scale=0.60, t=t, mood=mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=(520.0, 460.0),
            talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 8: Biostatistics Field — Multi-Dose & Multi-Center RCT
# ---------------------------------------------------------------------------


def render_s8_biostats_clinical(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "08_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "08_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "08_03", rise=0.85)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    d.text((1780, 126), "结构示意", font=ck.get_font("sans_med", 20), fill=(*MUTED_AXIS, int(205 * p1)), anchor="rm")
    d.text((485, 138), "二期临床剂量探索 × 多中心区组设计", font=ck.get_font("serif_heavy", 30), fill=(*PURE_WHITE, int(248 * p1)), anchor="mm")

    # Left half: 4 Dose arms x 3 Clinical Centers matrix (clean minimal visual, zero boxy cards)
    arms = ["安慰剂", "低剂量", "中剂量", "高剂量"]
    centers = ["中心 I", "中心 II", "中心 III"]
    x0, y0 = 195.0, 270.0
    col_step, row_step = 165.0, 135.0

    for ai, arm in enumerate(arms):
        ax = x0 + ai * col_step
        d.text((ax, y0 - 45), arm, font=ck.get_font("sans_bold", 23), fill=(*(GOLD_BRIGHT if ai > 0 else SOFT_WHITE), int(248 * p1)), anchor="mm")

    for ci, cen in enumerate(centers):
        cy = y0 + ci * row_step + 45
        if p3 > 0.05:
            d.text((x0 - 85, cy), cen, font=ck.get_font("sans_bold", 22), fill=(*CORAL_BRIGHT, int(245 * p3)), anchor="rm")
            d.line([(x0 - 65, cy + 48), (x0 + 3 * col_step + 65, cy + 48)], fill=(*MUTED_AXIS, int(65 * p3)), width=1)
        for ai in range(4):
            cx = x0 + ai * col_step
            # Patient cluster dots in each arm x center cell
            for k_pt in range(5):
                ang = k_pt * math.tau / 5.0 + local_t * 0.7 + ci * 0.8 + ai * 0.5
                px = cx + 18.0 * math.cos(ang)
                py = cy + 12.0 * math.sin(ang)
                col_pt = GOLD if ai >= 2 else ICE_BLUE
                d.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(*col_pt, int(220 * p1)))

    if p2 > 0.05:
        d.text((445, 725), "第一步：全局 F 检验判断整体是否存在剂量差异", font=ck.get_font("sans_bold", 24),
               fill=(*GOLD_BRIGHT, int(248 * p2)), anchor="mm")

    # Right half: Multi-center RCBD ANOVA model & defense chain
    rx = 925.0
    lines = [
        (p1, 210.0, r"y_{ijr} = \mu + \tau_i\text{ (剂量)} + \beta_j\text{ (中心)} + \varepsilon_{ijr}", 31, "1. 多中心剂量试验统计模型"),
        (p2, 385.0, r"F_{\text{Dose}} = \frac{\text{MS}_{\text{Dose}}}{\text{MSE}} \;\Rightarrow\; \text{全局守门} \;\Rightarrow\; \text{多重比较}", 30, "2. 全局 F 检验守住假阳性第一关"),
        (p3, 565.0, r"\text{SS}_{\text{Total}} = \text{SS}_{\text{Dose}} + \text{SS}_{\text{Center}} + \text{SSE}", 33, "3. 拆出医院中心差异，提纯药效信号"),
    ]
    act = 2 if p3 > 0.25 else (1 if p2 > 0.25 else 0)
    _draw_derivation_stack(d, rx, lines, active_i=act, highlight_last_gold=(p3 > 0.35))

    if p3 > 0.35:
        d.text((rx, 720.0), "先全局检出信号，再做剂量趋势与多重校正（衔接 S3E02）。", font=ck.get_font("sans_med", 23),
               fill=(*ICE_BRIGHT, int(240 * p3)), anchor="lm")

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.022))

    p_m = ease_out_cubic(smoothstep(0.15, 0.85, local_t))
    if p_m > 0.01:
        mood = "happy" if p3 > 0.45 else "explain"
        img = ck.draw_sigma_creature(
            img, pos=(1765.0, 862.0), scale=0.60, t=t, mood=mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=(485.0, 430.0),
            talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 9: Pitch-Black Finale (Feathered F-curve curtain + thesis quote)
# ---------------------------------------------------------------------------


def render_s9_finale(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    # Feathered F-distribution silhouette curtain melting smoothly into pure black
    plot = ck.PlotArea(240, 95, 1680, 355, 0.05, 5.2, 0.0, 0.88)
    xs = np.linspace(0.0, 5.15, 320)
    shift = 1.6 * (0.5 + 0.5 * math.sin(local_t * 0.85))
    ys_f = _f_pdf(xs, 3.2 + shift, 20.0)
    p_c = ease_in_out_cubic(smoothstep(0.05, 1.3, local_t))
    spark_u = (local_t * 0.24) % 1.0

    img = ck.draw_ambient_particles(img, t=t, color=GOLD_BRIGHT, intensity=0.55, count=34)
    img = _fill_curve_feathered(img, plot, xs, ys_f, GOLD, max_alpha=(0.20 + 0.06 * math.sin(local_t * 2.2)) * p_c)
    img = _draw_aa_curve(img, plot, xs, ys_f, GOLD, progress=p_c, width=3, alpha=0.94, soft_glow=True, spark_u=spark_u if p_c >= 0.90 else None)

    fade_l = np.linspace(0.0, 1.0, 180, dtype=np.float32)
    arr_f = np.asarray(img, dtype=np.float32)
    arr_f[:370, 235:415, :3] *= fade_l[None, :, None]
    arr_f[:370, 1505:1685, :3] *= fade_l[::-1][None, :, None]
    img = Image.fromarray(arr_f.astype(np.uint8), mode="RGBA")

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p_f = ck.beat_progress(t, segs, "09_01", rise=0.90)
    if p_f > 0.01:
        ck.draw_math_expr(
            d, (960.0, 485.0),
            r"\text{SST} = \text{SSB} + \text{SSW}, \quad\quad F = \frac{\text{MSB}}{\text{MSW}} \text{ ∼ } F_{k-1,\, N-k}",
            size=48, fill=(*PURE_WHITE, int(255 * p_f)), anchor="mm", color_map=MATH_COLORS,
        )

    p_q = ck.beat_progress(t, segs, "09_02", rise=1.00)
    if p_q > 0.01:
        hw = 260.0 * ease_in_out_cubic(p_q)
        d.line([(960 - hw, 622), (960 + hw, 622)], fill=(*GOLD, int(195 * p_q)), width=2)
        dy_q = (1.0 - p_q) * 14.0
        f_th = ck.get_font("serif_heavy", 43)
        d.text((960.0, 682.0 + dy_q), "方差分析不轻信均值的差距，", font=f_th, fill=(*PURE_WHITE, int(252 * p_q)), anchor="mm")
        d.text((960.0, 744.0 + dy_q), "而是追问：差异是否大过世界本身的随机涨落。", font=f_th, fill=(*PURE_WHITE, int(252 * p_q)), anchor="mm")

        p_attr = ease_out_cubic(smoothstep(segs[1]["start"] + 0.8, segs[1]["start"] + 2.0, t))
        if p_attr > 0.01:
            d.text((960.0, 834.0), "Ronald A. Fisher (1925)  ·  George W. Snedecor (1934)",
                   font=ck.get_font("math", 24), fill=(*MUTED_AXIS, int(230 * p_attr)), anchor="mm")
            d.text((960.0, 888.0), "钟形之外 · BeyondTheBell",
                   font=ck.get_font("serif_heavy", 24), fill=(*GOLD, int(225 * p_attr)), anchor="mm")

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("push_in", zoom_amount=0.036))

    p_m = ease_out_cubic(smoothstep(0.25, 1.00, local_t))
    if p_m > 0.01:
        is_final_quote = t >= segs[-1]["start"] - 0.1
        img = ck.draw_sigma_creature(
            img, pos=(212.0, 882.0), scale=0.70, t=t,
            mood="happy" if is_final_quote else "explain",
            color=ck.SIGMA_BLUE, facing="right", look_at=(960.0, 495.0),
            talk_level=talk if not is_final_quote else talk * 0.38, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Master Timeline Dispatcher
# ---------------------------------------------------------------------------

ANOVA_EXAMPLE = np.array([[4, 5, 6], [6, 7, 8], [8, 9, 10]])
BLOCK_EXAMPLE = np.array([[7, 8, 9], [10, 10, 13], [13, 15, 14]])


def _example_stage(title: str, context: str, alpha: float = 1.0):
    img = ck.make_pitch_black_bg()
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    a = clamp(alpha)
    d.text((155, 108), title, font=ck.get_font("serif_heavy", 40), fill=(*PURE_WHITE, int(250 * a)), anchor="lm")
    d.text((157, 156), context, font=ck.get_font("sans_med", 22), fill=(*SOFT_WHITE, int(225 * a)), anchor="lm")
    img.alpha_composite(ov)
    return img


def _example_step(t, segs):
    return max((i for i, seg in enumerate(segs) if float(seg["start"]) <= t), default=0)


def _example_sigma(img, t, local_t, talk, look_at, mood: str = "explain"):
    p_m = ease_out_cubic(smoothstep(0.15, 0.85, local_t))
    if p_m <= 0.01:
        return img
    return ck.draw_sigma_creature(
        img, pos=(1765.0, 862.0), scale=0.60, t=t, mood=mood, color=ck.SIGMA_BLUE,
        facing="left", look_at=look_at, talk_level=talk, alpha=p_m,
    )


def render_worked_anova(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    i = _example_step(t, segs)
    p = [ck.beat_progress(t, segs, seg["id"], rise=0.80) for seg in segs]

    groups = ANOVA_EXAMPLE
    means = groups.mean(axis=1)
    total_mean = float(groups.mean())
    ss_between = float(np.sum(groups.shape[1] * (means - total_mean) ** 2))
    ss_within = float(np.sum((groups - means[:, None]) ** 2))
    totals = (ss_between, ss_within, ss_between + ss_within)
    df = (len(groups) - 1, groups.size - len(groups), groups.size - 1)
    ms = (totals[0] / df[0], totals[1] / df[1])

    img = _example_stage("用九个数算完一次 ANOVA", "教学算例 · 三种处理，各三次独立观测", alpha=p[0])
    plot = ck.PlotArea(235, 248, 1020, 765, 0.0, 4.0, 3.5, 10.5)
    img = _draw_minimal_axes(
        img, plot, xticks=[(x, name) for x, name in enumerate(("甲", "乙", "丙"), 1)],
        yticks=[(x, str(x)) for x in (4, 5, 7, 9, 10)], ylabel_text="观测值", alpha=p[0],
    )

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Grand mean line sweeping across on A_02
    if p[1] > 0.01:
        y_total = plot.to_px(0, total_mean)[1]
        x_end = lerp(plot.x0 + 8, plot.x1, ease_out_cubic(p[1]))
        _draw_dashed_h(d, plot.x0 + 8, x_end, y_total, (*SOFT_WHITE, int(225 * p[1])), width=2)
        d.text((plot.x1 - 6, y_total - 24), f"总均值 {total_mean:g}", font=ck.get_font("sans_med", 24),
               fill=(*SOFT_WHITE, int(238 * p[1])), anchor="rm")

    # Gentle beat-responsive pulses so between/within cues stay alive during A_08
    pulse_btw = 0.78 + 0.22 * math.sin(local_t * 3.0) if i == 7 else 1.0
    pulse_wth = 0.78 + 0.22 * math.sin(local_t * 3.0 + math.pi) if i == 7 else 1.0

    for group_index, (group, mean) in enumerate(zip(groups, means), 1):
        x, ym = plot.to_px(group_index, float(mean))

        # Gold between-group deviation bracket (A_03 onward)
        if p[2] > 0.01 and mean != total_mean:
            e2 = ease_out_cubic(p[2])
            y_total = plot.to_px(0, total_mean)[1]
            y_cur = lerp(y_total, ym, e2)
            a_btw = int(248 * p[2] * pulse_btw)
            d.line(((x + 52, y_cur), (x + 52, y_total)), fill=(*GOLD, a_btw), width=5)
            d.line(((x + 41, y_total), (x + 63, y_total)), fill=(*GOLD, a_btw), width=3)
            if e2 > 0.35:
                d.line(((x + 41, y_cur), (x + 63, y_cur)), fill=(*GOLD, a_btw), width=3)

        # Observations & ice-blue within-group residuals (A_04 onward)
        for j, value in enumerate(group):
            sway = 0.008 * math.sin(local_t * 1.9 + group_index * 1.3 + j * 1.7)
            px, py = plot.to_px(group_index + (j - 1) * 0.14 + sway, float(value))
            if p[3] > 0.01:
                e3 = ease_out_cubic(p[3])
                py_res = lerp(ym, py, e3)
                d.line(((px, py_res), (px, ym)), fill=(*ICE_BLUE, int(242 * p[3] * pulse_wth)), width=4)
            r_pt = 8.0 * ease_out_cubic(p[0])
            d.ellipse((px - r_pt, py - r_pt, px + r_pt, py + r_pt), fill=(*ICE_BRIGHT, int(250 * p[0])))
            lbl_a = p[0] * (1.0 - smoothstep(0.0, 0.75, p[2]))
            if lbl_a > 0.02:
                d.text((px + 13, py), str(int(value)), font=ck.get_font("math", 24),
                       fill=(*SOFT_WHITE, int(230 * lbl_a)), anchor="lm")

        # Group mean horizontal bar (A_02 onward)
        if p[1] > 0.01:
            hw_bar = 44.0 * ease_out_cubic(p[1])
            d.line(((x - hw_bar, ym), (x + hw_bar, ym)), fill=(*GOLD, int(248 * p[1])), width=5)
            # Offset group 乙 label above the bar so it never collides with dashed grand mean line
            if abs(float(mean) - total_mean) < 1e-6:
                d.text((x - 52, ym - 24), f"{mean:g}", font=ck.get_font("math", 26),
                       fill=(*GOLD_BRIGHT, int(248 * p[1])), anchor="rm")
            else:
                d.text((x - 52, ym), f"{mean:g}", font=ck.get_font("math", 26),
                       fill=(*GOLD_BRIGHT, int(248 * p[1])), anchor="rm")

    # Right half: Progressive ANOVA table (centered numeric columns under headers)
    cols = (1135, 1385, 1525, 1665)
    for ci, (x_c, label) in enumerate(zip(cols, ("来源", "平方和", "自由度", "均方"))):
        anc = "lm" if ci == 0 else "mm"
        d.text((x_c, 275), label, font=ck.get_font("sans_bold", 26),
               fill=(*SOFT_WHITE, int(235 * p[0])), anchor=anc)
    d.line((1135, 318, lerp(1135, 1745, ease_out_cubic(p[0])), 318), width=2, fill=(*MUTED_AXIS, int(195 * p[0])))

    row_specs = (
        ("组间", GOLD, p[2]),
        ("组内", ICE_BLUE, p[4]),
        ("总计", PURE_WHITE, p[4]),
    )
    for row, (label, color, p_ss) in enumerate(row_specs):
        y = 382 + row * 98
        d.text((cols[0], y), label, font=ck.get_font("sans_bold", 33), fill=(*color, int(245 * p[0])), anchor="lm")
        if p_ss > 0.01:
            dy_in = (1.0 - ease_out_cubic(p_ss)) * 10.0
            d.text((cols[1], y + dy_in), f"{totals[row]:g}", font=ck.get_font("math", 38),
                   fill=(*color, int(250 * p_ss)), anchor="mm")
        if p[5] > 0.01:
            dy_df = (1.0 - ease_out_cubic(p[5])) * 10.0
            d.text((cols[2], y + dy_df), str(df[row]), font=ck.get_font("math", 38),
                   fill=(*color, int(250 * p[5])), anchor="mm")
        if p[6] > 0.01 and row < len(ms):
            dy_ms = (1.0 - ease_out_cubic(p[6])) * 10.0
            d.text((cols[3], y + dy_ms), f"{ms[row]:g}", font=ck.get_font("math", 38),
                   fill=(*color, int(250 * p[6])), anchor="mm")

    # Observed F ratio highlight (A_07 onward)
    if p[6] > 0.01:
        a_f = int(252 * p[6])
        w_f, h_f = ck.draw_math_expr(
            d, (1135, 682 + (1.0 - ease_out_cubic(p[6])) * 12.0),
            r"F = \frac{12}{1} = 12", size=48,
            fill=(*GOLD_BRIGHT, a_f), anchor="lm", color_map=_dim_math_colors(a_f, True),
        )
        ul_y = 682 + h_f * 0.56 + 10.0
        d.line([(1135, ul_y), (1135 + w_f * ease_out_cubic(p[6]), ul_y)], fill=(*GOLD, int(225 * p[6])), width=3)

    # Bottom right concise annotation matching current beat
    notes = (
        ("text", "每列三个独立观测"),
        ("text", "先定组均值 5、7、9 与总均值 7"),
        ("math", r"\text{SSB} = 3\times\left((-2)^2 + 0^2 + 2^2\right) = 24"),
        ("text", "每组残差平方和均为 2"),
        ("math", r"\text{SST} = 30 = 24 + 6"),
        ("math", r"N - 1 = (k - 1) + (N - k)"),
        ("text", "组间均方与组内均方相除，得到 F = 12"),
        ("text", "分子看组间差距，分母看同组波动"),
        ("text", "下一步：用 F 分布给 12 定标"),
    )
    kind, content = notes[i]
    note_a = clamp(p[i])
    if note_a > 0.01:
        if kind == "math":
            ck.draw_math_expr(
                d, (1135, 800), content, size=28,
                fill=(*SOFT_WHITE, int(242 * note_a)), anchor="lm",
                color_map=_dim_math_colors(int(242 * note_a), True),
            )
        else:
            d.text((1135, 800), content, font=ck.get_font("sans_med", 25),
                   fill=(*SOFT_WHITE, int(240 * note_a)), anchor="lm")

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.022))

    mood = "curious" if i >= 8 else ("eureka" if i == 6 else "explain")
    return _example_sigma(img, t, local_t, talk, (760.0, 480.0) if i < 4 else (1430.0, 540.0), mood=mood)


def render_read_f(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    i = _example_step(t, segs)
    p = [ck.beat_progress(t, segs, seg["id"], rise=0.80) for seg in segs]

    critical = 3.0 * (20.0 ** (1.0 / 3.0) - 1.0)
    observed = 12.0
    p_value = (1.0 + observed / 3.0) ** -3.0

    img = _example_stage("F = 12 到底有多大？", "横轴是统计量，曲线下方的面积是概率", alpha=p[0])
    plot = ck.PlotArea(215, 252, 1185, 745, 0.0, 16.0, 0.0, 1.06)
    img = _draw_minimal_axes(
        img, plot, xticks=[(x, str(x)) for x in (0, 2, 4, 8, 12, 16)],
        yticks=[(y, f"{y:g}") for y in (0.25, 0.5, 0.75, 1.0)],
        xlabel_expr="F", ylabel_text="概率密度", alpha=p[0],
    )

    xs = np.linspace(0.0, 16.0, 360)
    ys = (1.0 + xs / 3.0) ** -4.0

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Shaded right tails on main curve (B_02 critical, B_03 observed)
    for value, color_rgb, base_a, prog in (
        (critical, (158, 66, 68), 115, p[1]),
        (observed, CORAL_RED, 215, p[2]),
    ):
        if prog <= 0.01:
            continue
        tail = xs[xs > value]
        pts = [plot.to_px(value, 0.0), plot.to_px(value, (1.0 + value / 3.0) ** -4.0)]
        pts.extend(plot.to_px(float(x), float((1.0 + x / 3.0) ** -4.0)) for x in tail)
        pts.append(plot.to_px(16.0, 0.0))
        d.polygon(pts, fill=(*color_rgb, int(base_a * prog)))
        px = plot.to_px(value, 0.0)[0]
        y_top = lerp(plot.y1, 560.0, ease_out_cubic(prog))
        _draw_dashed_v(d, px, y_top, plot.y1, (*CORAL_BRIGHT, int(235 * prog)), width=2)
        text = f"临界值 {value:.2f}" if value < 10 else f"观测值 {value:g}"
        d.text((px, 536.0), text, font=ck.get_font("sans_bold", 25), fill=(*CORAL_BRIGHT, int(248 * prog)), anchor="mm")

    img.alpha_composite(ov)
    img = _draw_aa_curve(
        img, plot, xs, ys, GOLD, progress=ease_out_cubic(p[0]),
        width=4, alpha=0.95 * p[0], soft_glow=True, spark_u=(local_t * 0.14) % 1.0,
    )

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Inset zoom of right tail [5.14, 16] cleanly above main labels (B_02 onward)
    if p[1] > 0.01:
        a_ins = p[1]
        tail_plot = ck.PlotArea(675, 285, 1145, 445, critical, 16.0, 0.0, 0.021)
        tail_xs = np.linspace(critical, 16.0, 220)
        tail_ys = (1.0 + tail_xs / 3.0) ** -4.0

        # Subtle guide connector line from main critical point up to zoom window
        p_m_l = plot.to_px(critical, (1.0 + critical / 3.0) ** -4.0)
        d.line([p_m_l, (tail_plot.x0, tail_plot.y1)], fill=(*MUTED_AXIS, int(75 * a_ins)), width=1)

        for value, color_rgb, base_a, prog in (
            (critical, (158, 66, 68), 115, p[1]),
            (observed, CORAL_RED, 225, p[2]),
        ):
            if prog <= 0.01:
                continue
            xs_h = [value, *(float(x) for x in tail_xs if x > value)]
            outline = [tail_plot.to_px(x, (1.0 + x / 3.0) ** -4.0) for x in xs_h]
            d.polygon([tail_plot.to_px(value, 0.0), *outline, tail_plot.to_px(16.0, 0.0)],
                      fill=(*color_rgb, int(base_a * prog)))

        d.line((tail_plot.x0, tail_plot.y1, tail_plot.x1, tail_plot.y1), fill=(*MUTED_AXIS, int(190 * a_ins)), width=2)
        d.line((tail_plot.x0, tail_plot.y0, tail_plot.x0, tail_plot.y1), fill=(*MUTED_AXIS, int(190 * a_ins)), width=2)
        d.text((tail_plot.x0, tail_plot.y0 - 12), "右尾放大（F ≥ 5.14）",
               font=ck.get_font("sans_med", 21), fill=(*SOFT_WHITE, int(235 * a_ins)), anchor="lb")

        # Ticks inside zoom window
        for tv, tlbl in ((critical, "5.14"), (observed, "12")):
            tx, _ = tail_plot.to_px(tv, 0.0)
            d.line([(tx, tail_plot.y1), (tx, tail_plot.y1 + 5)], fill=(*MUTED_AXIS, int(190 * a_ins)), width=2)
            d.text((tx, tail_plot.y1 + 10), tlbl, font=ck.get_font("math", 18),
                   fill=(*SOFT_WHITE, int(215 * a_ins)), anchor="mt")

        if p[2] > 0.01:
            x_p, y_p = tail_plot.to_px(observed, (1.0 + observed / 3.0) ** -4.0)
            d.line((x_p, y_p - 52, x_p, tail_plot.y1), fill=(*CORAL_BRIGHT, int(245 * p[2])), width=2)
            d.text((x_p + 10, y_p - 44), f"p = {p_value:.3f}", font=ck.get_font("math", 25),
                   fill=(*CORAL_BRIGHT, int(252 * p[2])), anchor="lm")

        img.alpha_composite(ov)
        img = _draw_aa_curve(img, tail_plot, tail_xs, tail_ys, GOLD, progress=ease_out_cubic(a_ins),
                             width=3, alpha=0.92 * a_ins, soft_glow=False)
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

    # Right column: Interpretation & follow-up progression
    rx = 1245.0
    d.text((rx, 268), "F(2, 6)", font=ck.get_font("math", 52), fill=(*GOLD_BRIGHT, int(250 * p[0])), anchor="lm")
    if p[1] > 0.01:
        d.text((rx, 355), "判定规则 · α = 0.05", font=ck.get_font("sans_bold", 29),
               fill=(*CORAL_BRIGHT, int(248 * p[1])), anchor="lm")
    if p[2] > 0.01:
        d.text((rx, 422), f"观测结果 · p = {p_value:.3f}", font=ck.get_font("sans_bold", 29),
               fill=(*GOLD_BRIGHT, int(248 * p[2])), anchor="lm")

    # Beat B_04: exact p-value definition (fades cleanly when B_05 arrives)
    a_b4 = p[3] * (1.0 - smoothstep(0.0, 0.75, p[4]))
    if a_b4 > 0.02:
        d.text((rx, 534), "给定原假设和模型条件", font=ck.get_font("sans_med", 27),
               fill=(*SOFT_WHITE, int(240 * a_b4)), anchor="lm")
        ck.draw_math_expr(
            d, (rx, 602), r"P(F \geq 12 \mid H_0) = 0.008", size=32,
            fill=(*PURE_WHITE, int(250 * a_b4)), anchor="lm",
            color_map=_dim_math_colors(int(250 * a_b4), True),
        )

    # Beat B_05 onward: global conclusion
    if p[4] > 0.01:
        d.text((rx, 522), "有证据表明", font=ck.get_font("sans_med", 25),
               fill=(*SOFT_WHITE, int(235 * p[4])), anchor="lm")
        d.text((rx, 570), "至少一个总体均值不同", font=ck.get_font("sans_bold", 31),
               fill=(*PURE_WHITE, int(252 * p[4])), anchor="lm")

    # Beat B_06: 3 candidate pairwise comparison questions (uniform neutral ice-blue, not claiming all/wrong pairs significant)
    a_b6 = p[5] * (1.0 - smoothstep(0.0, 0.75, p[6]))
    if a_b6 > 0.02:
        positions = ((1295.0, 668.0), (1565.0, 668.0), (1430.0, 772.0))
        edges = ((0, 1), (1, 2), (2, 0))
        edge_pulse = 0.80 + 0.20 * math.sin(local_t * 2.6)
        for u, v in edges:
            d.line((positions[u], positions[v]), fill=(*ICE_BLUE, int(232 * a_b6 * edge_pulse)), width=3)
        for pos, label in zip(positions, ("甲", "乙", "丙")):
            x_n, y_n = pos
            d.ellipse((x_n - 23, y_n - 23, x_n + 23, y_n + 23),
                      fill=(14, 22, 32, int(245 * a_b6)), outline=(*ICE_BLUE, int(245 * a_b6)), width=2)
            d.text(pos, label, font=ck.get_font("sans_bold", 24), fill=(*PURE_WHITE, int(250 * a_b6)), anchor="mm")
        d.text((1430.0, 828.0), "3 对待检组对 · Tukey 校正均值差与区间", font=ck.get_font("sans_med", 22),
               fill=(*ICE_BRIGHT, int(242 * a_b6)), anchor="mm")

    # Beat B_07: effect size & practical significance
    a_b7 = p[6] * (1.0 - smoothstep(0.0, 0.75, p[7]))
    if a_b7 > 0.02:
        d.text((rx, 668), "• 报告均值差与置信区间", font=ck.get_font("sans_med", 26),
               fill=(*ICE_BRIGHT, int(245 * a_b7)), anchor="lm")
        d.text((rx, 724), "• 结合实际阈值判断重要性", font=ck.get_font("sans_med", 26),
               fill=(*SOFT_WHITE, int(235 * a_b7)), anchor="lm")

    # Beat B_08: checklist
    if p[7] > 0.01:
        for j, line in enumerate(("• 辨认独立实验单位", "• 检查残差分布与方差齐性")):
            d.text((rx, 668 + j * 56), line, font=ck.get_font("sans_med", 26),
                   fill=(*ICE_BRIGHT, int(245 * p[7])), anchor="lm")

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.022))

    mood = "eureka" if i in (2, 3) else ("thinking" if i >= 5 else "explain")
    return _example_sigma(img, t, local_t, talk, (920.0, 560.0) if i < 4 else (1430.0, 580.0), mood=mood)


def render_worked_block(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    i = _example_step(t, segs)
    p = [ck.beat_progress(t, segs, seg["id"], rise=0.80) for seg in segs]

    data = BLOCK_EXAMPLE
    means_row, means_col = data.mean(axis=1), data.mean(axis=0)
    grand = float(data.mean())
    total_ss = float(np.sum((data - grand) ** 2))
    treat_ss = float(np.sum(data.shape[0] * (means_col - grand) ** 2))
    block_ss = float(np.sum(data.shape[1] * (means_row - grand) ** 2))
    residuals = data - means_row[:, None] - means_col + grand
    resid_ss = float(np.sum(residuals ** 2))
    before = (block_ss + resid_ss) / (data.size - data.shape[1])
    after = resid_ss / ((data.shape[0] - 1) * (data.shape[1] - 1))
    ms_treat = treat_ss / (data.shape[1] - 1)

    img = _example_stage("区组把哪部分噪声拿走了？", "教学算例 · 行是肥力区组，列是处理", alpha=p[0])
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    cols, rows = (375, 565, 755), (366, 488, 610)
    for ci, (x, name) in enumerate(zip(cols, ("甲", "乙", "丙"))):
        col_hi = 1.0 if i != 2 else (0.78 + 0.22 * math.sin(local_t * 3.2 + ci * 0.9))
        d.text((x, 274), name, font=ck.get_font("sans_bold", 29),
               fill=(*GOLD_BRIGHT, int(248 * p[0] * col_hi)), anchor="mm")

    for row, (y, name) in enumerate(zip(rows, ("低肥力", "中肥力", "高肥力"))):
        row_hi = 1.0 if i != 3 else (0.78 + 0.22 * math.sin(local_t * 3.2 + row * 0.9))
        d.text((255, y), name, font=ck.get_font("sans_bold", 27),
               fill=(*ICE_BRIGHT, int(246 * p[0] * row_hi)), anchor="rm")
        for col, x in enumerate(cols):
            # Clean fertility-tinted cell without boxy glass card clutter
            fill = (14 + row * 9, 24 + row * 12, 34 + row * 14, int(215 * p[0]))
            out_col = GOLD if i == 2 else (ICE_BLUE if i == 3 else MUTED_AXIS)
            out_a = int((145 if i in (2, 3) else 85) * p[0])
            d.rectangle((x - 72, y - 44, x + 72, y + 44), fill=fill, outline=(*out_col, out_a), width=2)
            d.text((x, y), str(int(data[row, col])), font=ck.get_font("math", 46),
                   fill=(*PURE_WHITE, int(250 * p[0])), anchor="mm")
            if p[4] > 0.01 and residuals[row, col]:
                d.text((x + 34, y - 26), f"{residuals[row, col]:+g}", font=ck.get_font("math", 26),
                       fill=(*CORAL_BRIGHT, int(252 * p[4])), anchor="lm")
        if p[1] > 0.01:
            d.text((898, y), f"{means_row[row]:g}", font=ck.get_font("math", 41),
                   fill=(*ICE_BRIGHT, int(248 * p[1])), anchor="mm")

    if p[1] > 0.01:
        d.text((898, 274), "行均值", font=ck.get_font("sans_med", 23), fill=(*ICE_BRIGHT, int(238 * p[1])), anchor="mm")
        d.text((255, 736), "列均值", font=ck.get_font("sans_med", 23), fill=(*GOLD_BRIGHT, int(238 * p[1])), anchor="rm")
        for x, mean in zip(cols, means_col):
            d.text((x, 736), f"{mean:g}", font=ck.get_font("math", 41), fill=(*GOLD_BRIGHT, int(248 * p[1])), anchor="mm")
        d.text((898, 736), f"总均值 {grand:g}", font=ck.get_font("sans_med", 24),
               fill=(*SOFT_WHITE, int(238 * p[1])), anchor="mm")

    # Right half: Variance partition bar & MSE / F comparison
    labels = (
        ("处理平方和", treat_ss, GOLD, p[2]),
        ("区组平方和", block_ss, ICE_BLUE, p[3]),
        ("误差平方和", resid_ss, CORAL_RED, p[4]),
    )
    left, width = 1090.0, 580.0
    if p[2] > 0.01:
        d.text((left, 272), f"总平方和  {total_ss:g}", font=ck.get_font("sans_bold", 34),
               fill=(*PURE_WHITE, int(250 * p[2])), anchor="lm")
        d.rectangle((left, 314, left + width, 334), fill=(*MUTED_AXIS, int(90 * p[2])))
        start = left
        for row, (label, value, color, prog) in enumerate(labels):
            end = start + width * value / total_ss
            if prog > 0.01:
                cur_end = lerp(start, end, ease_out_cubic(prog))
                d.rectangle((start, 314, cur_end, 334), fill=(*color, int(240 * prog)))
                ry = 394 + 62 * row
                d.text((left, ry), label, font=ck.get_font("sans_med", 28),
                       fill=(*color, int(248 * prog)), anchor="lm")
                d.text((left + 320, ry), f"{value:g}", font=ck.get_font("math", 39),
                       fill=(*color, int(250 * prog)), anchor="rm")
            start = end

    if p[5] > 0.01:
        d.line((left, 578, lerp(left, left + width, ease_out_cubic(p[5])), 578), fill=(*MUTED_AXIS, int(115 * p[5])), width=2)
        d.text((left, 628), f"误差均方   {before:.2f} → {after:g}",
               font=ck.get_font("sans_bold", 30), fill=(*ICE_BRIGHT, int(248 * p[5])), anchor="lm")
    if p[6] > 0.01:
        d.text((left, 694), f"处理 F      {ms_treat / before:.2f} → {ms_treat / after:g}",
               font=ck.get_font("sans_bold", 30), fill=(*GOLD_BRIGHT, int(250 * p[6])), anchor="lm")
    if p[7] > 0.01:
        a_c8 = p[7] * (1.0 - smoothstep(0.0, 0.75, p[8]))
        if a_c8 > 0.02:
            d.text((left, 768), "自由度 6 → 4 · F(2, 4) 的 5% 临界值约 6.94",
                   font=ck.get_font("sans_med", 24), fill=(*SOFT_WHITE, int(242 * a_c8)), anchor="lm")
    if p[8] > 0.01:
        d.text((left, 768), "每格一次观测，交互与误差无法分估",
               font=ck.get_font("sans_med", 25), fill=(*SOFT_WHITE, int(242 * p[8])), anchor="lm")

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.022))

    mood = "thinking" if i >= 7 else ("eureka" if i in (5, 6) else "explain")
    return _example_sigma(img, t, local_t, talk, (660.0, 480.0) if i < 2 else (1380.0, 520.0), mood=mood)


SCENE_ORDER = [
    ("s1_rothamsted", render_s1_rothamsted),
    ("s2_decomposition", render_s2_decomposition),
    ("s3_geometry", render_s3_geometry),
    ("s4_mean_squares", render_s4_mean_squares),
    ("s_worked_anova", render_worked_anova),
    ("s5_f_distribution", render_s5_f_distribution),
    ("s_read_f", render_read_f),
    ("s6_blocking", render_s6_blocking),
    ("s_worked_block", render_worked_block),
    ("s7_ai_ablation", render_s7_ai_ablation),
    ("s8_biostats_clinical", render_s8_biostats_clinical),
    ("s9_finale", render_s9_finale),
]

SCENE_TITLES = {
    "s1_rothamsted": "洛桑麦田与多重比较陷阱",
    "s2_decomposition": "偏差分解：SST = SSB + SSW",
    "s3_geometry": "高维空间中的正交几何",
    "s4_mean_squares": "均方 MSB 与 MSW 的期望",
    "s_worked_anova": "九个数算完 ANOVA",
    "s5_f_distribution": "斯内德克与 F 分布的诞生",
    "s_read_f": "F = 12 的右尾概率与结论",
    "s6_blocking": "随机区组与实验设计三原则",
    "s_worked_block": "三块麦田算清区组与误差",
    "s7_ai_ablation": "AI 消融实验与随机种子",
    "s8_biostats_clinical": "多剂量与多中心临床试验",
    "s9_finale": "结语：信号与随机涨落",
}


def build_scene_spans(manifest: Dict) -> List[Tuple[str, float, float, List[Dict]]]:
    raw = []
    for name, _ in SCENE_ORDER:
        s0, s1, segs = _scene_beats(manifest, name)
        raw.append([name, s0, s1, segs])

    tot = float(manifest["total_duration"])
    spans = []
    for i, (name, s0, s1, segs) in enumerate(raw):
        start_t = 0.0 if i == 0 else 0.5 * (raw[i - 1][2] + s0)
        end_t = tot if i == len(raw) - 1 else 0.5 * (s1 + raw[i + 1][1])
        spans.append((name, start_t, end_t, segs))
    return spans


def render_frame(t: float, ctx: Dict) -> Image.Image:
    manifest = ctx["manifest"]
    spans = ctx.get("_spans")
    if spans is None:
        spans = build_scene_spans(manifest)
        ctx["_spans"] = spans

    active_idx = len(spans) - 1
    for i, (_, st, en, _) in enumerate(spans):
        if st <= t < en:
            active_idx = i
            break

    sc_name, st, en, segs = spans[active_idx]
    fn = dict(SCENE_ORDER)[sc_name]
    talk = ck.speech_level_at(t, manifest["segments"], use_wav_rms=True)
    img = fn(t, st, en, segs, talk=talk)

    dip = 0.0
    fade_in = 0.65 if active_idx == 0 else 0.40
    fade_out = 1.15 if active_idx == len(spans) - 1 else 0.40
    if t - st < fade_in:
        dip = max(dip, 1.0 - smoothstep(st, st + fade_in, t))
    if en - t < fade_out:
        dip = max(dip, smoothstep(en - fade_out, en, t))
    if dip > 0.005:
        img = ck.apply_dip_veil(img, dip, color=(0, 0, 0))

    final_beat_start = spans[-1][3][-1]["start"] - 0.15
    if t >= final_beat_start:
        return img

    sub_txt, sub_a = ck.active_subtitle(t, manifest["segments"])
    return _draw_minimal_subtitle(img, sub_txt, sub_a)
