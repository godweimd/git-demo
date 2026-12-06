"""
6-Act 3Blue1Brown-style frameless pitch-black cinematic scenes for:
"大数定律的推导：伯努利的二十年执念与切比雪夫的三行绝杀"

Round-2 publication polish:
- Pure pitch-black edge-to-edge cinema canvas (zero top progress bar, zero glass cards, zero grid noise)
- Cambria Math lining figures (true zero, U+2212 minus, stacked lim underscript, display-style ∫)
- 2x supersampled anti-aliased curves & 3D cube wireframe edges (zero pixel jaggies)
- Continuous semantic micro-motion across every act (zero static PPT freezes)
- Exact mathematical consistency (ε = σ = 1.0 => σ²/(nε²) = 1/n with zero hidden clamping)
"""
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

import cinekit as ck
from cinekit.easing import ColorRGB, clamp, ease_in_out_cubic, ease_out_cubic, lerp, smoothstep

ASSET_DIR = Path(__file__).resolve().parent / "assets"
BERNOULLI_IMG = ASSET_DIR / "bernoulli.jpg"
CHEBYSHEV_IMG = ASSET_DIR / "chebyshev.jpg"

# Strict 4-color 3Blue1Brown minimal palette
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
    "σ": (*CORAL_RED, 255),
    "ε": (*GOLD, 255),
    "μ": (*GOLD_BRIGHT, 255),
    "n": (*ICE_BLUE, 255),
}


def _dim_math_colors(alpha_i: int, is_active: bool) -> Dict[str, Tuple[int, int, int, int]]:
    """Keep inactive derivation steps high-contrast and legible (lifting muted coral red)."""
    if is_active:
        return {k: (v[0], v[1], v[2], alpha_i) for k, v in MATH_COLORS.items()}
    return {
        "σ": (218, 122, 120, alpha_i),
        "ε": (224, 188, 114, alpha_i),
        "μ": (232, 212, 158, alpha_i),
        "n": (136, 196, 228, alpha_i),
    }


@lru_cache(maxsize=4)
def _urn_particles(count: int = 110, seed: int = 1689):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.82, 0.82, size=(count, 3))
    vel = rng.uniform(-0.20, 0.20, size=(count, 3))
    is_gold = rng.random(count) < 0.40
    return pts, vel, is_gold


@lru_cache(maxsize=4)
def _random_walk_paths(n_paths: int = 16, max_n: int = 1000, p_true: float = 0.5, seed: int = 1713):
    rng = np.random.default_rng(seed)
    flips = (rng.random((n_paths, max_n)) < p_true).astype(np.float64)
    ns = np.arange(1, max_n + 1, dtype=np.float64)
    means = np.cumsum(flips, axis=1) / ns[None, :]
    return ns, means


def _skewed_bimodal_pdf(xs: np.ndarray) -> np.ndarray:
    g1 = 0.62 * np.exp(-0.5 * ((xs + 0.42) / 0.88) ** 2) / (0.88 * math.sqrt(2 * math.pi))
    g2 = 0.38 * np.exp(-0.5 * ((xs - 0.68) / 0.62) ** 2) / (0.62 * math.sqrt(2 * math.pi))
    return g1 + g2


def _draw_minimal_axes(
    img: Image.Image,
    plot: ck.PlotArea,
    xticks: Sequence[Tuple[float, str]] = (),
    xlabel_expr: str = "",
    ylabel_text: str = "",
    ylabel_math: str = "",
    alpha: float = 1.0,
    show_y: bool = False,
) -> Image.Image:
    """Ultra-clean 3Blue1Brown hairline axes with zero tick/label collisions and zero tofu glyphs."""
    alpha = clamp(alpha)
    if alpha <= 0.01:
        return img
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    c_axis = (*MUTED_AXIS, int(205 * alpha))
    c_lbl = (*SOFT_WHITE, int(228 * alpha))

    # Horizontal baseline & crisp arrowhead
    d.line([(plot.x0, plot.y1), (plot.x1 + 14, plot.y1)], fill=c_axis, width=2)
    d.polygon([(plot.x1 + 22, plot.y1), (plot.x1 + 10, plot.y1 - 5), (plot.x1 + 10, plot.y1 + 5)], fill=c_axis)

    if show_y:
        d.line([(plot.x0, plot.y1), (plot.x0, plot.y0 - 14)], fill=c_axis, width=2)
        d.polygon([(plot.x0, plot.y0 - 22), (plot.x0 - 5, plot.y0 - 10), (plot.x0 + 5, plot.y0 - 10)], fill=c_axis)
        cur_x = plot.x0 + 16
        ly = plot.y0 - 20
        if ylabel_text:
            f_y = ck.get_font("sans_med", 23)
            d.text((cur_x, ly), ylabel_text, font=f_y, fill=c_lbl, anchor="lm")
            cur_x += d.textlength(ylabel_text, font=f_y) + 8
        if ylabel_math:
            ck.draw_math_expr(d, (cur_x, ly), ylabel_math, size=27, fill=(*PURE_WHITE, int(245 * alpha)), anchor="lm", color_map=MATH_COLORS)

    for xv, lbl in xticks:
        px, _ = plot.to_px(xv, 0.0)
        d.line([(px, plot.y1 - 4), (px, plot.y1 + 6)], fill=c_axis, width=2)
        col = (*GOLD_BRIGHT, int(248 * alpha)) if ("μ" in lbl or "ε" in lbl) else c_lbl
        ck.draw_math_expr(d, (px, plot.y1 + 28), lbl, size=24, fill=col, anchor="mm", color_map=MATH_COLORS)

    # Place x-axis variable cleanly to the right of the arrowhead (zero collision with final tick!)
    if xlabel_expr:
        ck.draw_math_expr(
            d,
            (plot.x1 + 36, plot.y1),
            xlabel_expr,
            size=28,
            fill=(*ICE_BLUE, int(248 * alpha)),
            anchor="lm",
            color_map=MATH_COLORS,
        )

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
    """
    2x supersampled anti-aliased curve renderer (eliminates Pillow 1x pixel jaggies completely).
    Optionally overlays a delicate traveling photon spark at normalized curve fraction `spark_u`.
    """
    alpha = clamp(alpha)
    progress = clamp(progress)
    if alpha <= 0.01 or progress <= 0.005 or len(xs) < 2:
        return img
    n_pts = max(2, int(len(xs) * progress))
    px, py = plot.to_px_arr(xs[:n_pts], ys[:n_pts])
    pts = [(float(x), float(y)) for x, y in zip(px, py) if -80 <= y <= img.size[1] + 80]
    if len(pts) < 2:
        return img

    xs_p = [p[0] for p in pts]
    ys_p = [p[1] for p in pts]
    pad = 24
    bx0 = max(0, int(math.floor(min(xs_p) - pad)))
    by0 = max(0, int(math.floor(min(ys_p) - pad)))
    bx1 = min(img.size[0], int(math.ceil(max(xs_p) + pad)))
    by1 = min(img.size[1], int(math.ceil(max(ys_p) + pad)))
    cw, ch = max(2, bx1 - bx0), max(2, by1 - by0)

    hi = Image.new("RGBA", (cw * 2, ch * 2), (0, 0, 0, 0))
    dh = ImageDraw.Draw(hi)
    pts_hi = [((p[0] - bx0) * 2.0, (p[1] - by0) * 2.0) for p in pts]
    dh.line(pts_hi, fill=(color[0], color[1], color[2], int(252 * alpha)), width=max(2, width * 2), joint="curve")

    if spark_u is not None and 0.0 <= spark_u <= 1.0:
        si = min(len(pts_hi) - 1, max(0, int(spark_u * (len(pts_hi) - 1))))
        sx, sy = pts_hi[si]
        dh.ellipse([sx - 16, sy - 16, sx + 16, sy + 16], fill=(color[0], color[1], color[2], int(115 * alpha)))
        dh.ellipse([sx - 7, sy - 7, sx + 7, sy + 7], fill=(255, 255, 255, int(250 * alpha)))

    lo = hi.resize((cw, ch), Image.Resampling.LANCZOS)
    if soft_glow:
        full_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        full_layer.paste(lo, (bx0, by0))
        img = ck.composite_glow(img, full_layer, blur_big=7.0, blur_mid=2.0)
    else:
        img.alpha_composite(lo, dest=(bx0, by0))
    return img


def _draw_dashed_v(d: ImageDraw.ImageDraw, x: float, y0: float, y1: float, fill, width: int = 2, dash: int = 10, gap: int = 8):
    y = y0
    while y < y1:
        d.line([(x, y), (x, min(y + dash, y1))], fill=fill, width=width)
        y += dash + gap


def _draw_dashed_h(d: ImageDraw.ImageDraw, x0: float, x1: float, y: float, fill, width: int = 2, dash: int = 10, gap: int = 8):
    x = x0
    while x < x1:
        d.line([(x, y), (min(x + dash, x1), y)], fill=fill, width=width)
        x += dash + gap


def _draw_minimal_subtitle(img: Image.Image, subtitle: str, sub_alpha: float) -> Image.Image:
    """Edge-to-edge cinema subtitle on pure black with zero top progress bar UI noise."""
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
# Scene 1: 1689 Basel — Jacob Bernoulli & the 3D Hidden Urn
# (Mirrors 3B1B ref_maxwell layout: clean formula ABOVE cube, question BELOW cube)
# ---------------------------------------------------------------------------


def render_s1_bernoulli(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p_in = ease_out_cubic(smoothstep(0.0, 0.9, local_t))
    img = ck.draw_feathered_portrait_half(
        img,
        BERNOULLI_IMG,
        side="left",
        name="Jacob Bernoulli",
        years="1654 - 1705",
        progress=clamp(local_t / dur),
        alpha=p_in,
        width_frac=0.54,
        feather_frac=0.38,
        crop_bottom=0.118,
        headroom_pad=0.19,
        warm_sepia=0.08,
        zoom_start=1.00,
        zoom_end=1.06,
        pan_start=(0.50, 0.45),
        pan_end=(0.50, 0.42),
    )

    # Right pure-black stage: formula cleanly ABOVE cube, 2x AA 3D cube centered, serif question BELOW
    p_cube = ease_out_cubic(smoothstep(0.30, 1.30, local_t))
    if p_cube > 0.01:
        pts, vel, is_gold = _urn_particles()
        cur_pts = []
        for i in range(len(pts)):
            px = math.sin(math.asin(clamp(pts[i, 0], -0.95, 0.95)) + local_t * vel[i, 0] * 1.45) * 0.82
            py = math.sin(math.asin(clamp(pts[i, 1], -0.95, 0.95)) + local_t * vel[i, 1] * 1.45) * 0.82
            pz = math.sin(math.asin(clamp(pts[i, 2], -0.95, 0.95)) + local_t * vel[i, 2] * 1.45) * 0.82
            col = GOLD if is_gold[i] else (238, 242, 248)
            cur_pts.append((px, py, pz, col))
        img = ck.draw_wireframe_cube_3d(
            img,
            center=(1415.0, 480.0),
            scale=184.0,
            yaw=0.45 + local_t * 0.17,
            pitch=0.25 + 0.05 * math.sin(local_t * 0.45),
            edge_color=ICE_BLUE,
            particles=cur_pts,
            particle_radius=8.0,
            alpha=p_cube,
        )

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Formula hovers cleanly ABOVE the 3D cube in pure black (zero overlap with blue edges or spheres!)
    p_q1 = ck.beat_progress(t, segs, "01_02", rise=0.8)
    if p_q1 > 0.01:
        ck.draw_math_expr(
            d,
            (1415.0, 148.0),
            r"\frac{k}{n} \to p\text{ ?}",
            size=56,
            fill=(*PURE_WHITE, int(252 * p_q1)),
            anchor="mm",
            color_map={"n": (*ICE_BLUE, 255), "p": (*GOLD, 255)},
        )

    # Minimal serif question cleanly BELOW the lowest cube vertex (>= 55px black breathing clearance)
    p_q2 = ck.beat_progress(t, segs, "01_03", rise=0.85)
    if p_q2 > 0.01:
        ck.draw_wrapped_text(
            d,
            (1415.0, 795.0 + (1.0 - p_q2) * 14),
            "抽样越多，频率就一定等于真相吗？",
            ck.get_font("serif_heavy", 36),
            fill=(*SOFT_WHITE, int(248 * p_q2)),
            max_w=760,
            line_gap=10.0,
            align="center",
        )

    img.alpha_composite(ov)

    # Little Sigma host bottom-right in clean black void, gazing toward Bernoulli & the 3D urn
    p_m = ease_out_cubic(smoothstep(0.25, 1.0, local_t))
    if p_m > 0.01:
        b_idx = ck.current_beat_index(t, segs)
        if b_idx == 0:
            m_mood, m_look = "explain", (520.0, 440.0)
        elif b_idx == 1:
            m_mood, m_look = "curious", (1415.0, 460.0)
        else:
            m_mood, m_look = "skeptical", (1415.0, 155.0)
        img = ck.draw_sigma_creature(
            img,
            pos=(1745.0, 916.0),
            scale=0.68,
            t=t,
            mood=m_mood,
            color=ck.SIGMA_BLUE,
            facing="right",
            look_at=m_look,
            talk_level=talk,
            alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 2: Random Walks Converging Inside ±ε Corridor
# ---------------------------------------------------------------------------


def render_s2_walks(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    plot = ck.PlotArea(190, 300, 1695, 840, 0.0, 1000.0, 0.14, 0.86)
    p_ax = ease_out_cubic(smoothstep(0.05, 0.70, local_t))

    # Top display-style centered limit formula (stacked lim_{n->∞} + lining 0!)
    ov_top = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dt = ImageDraw.Draw(ov_top)
    p_f = ease_out_cubic(smoothstep(0.15, 0.90, local_t))
    if p_f > 0.01:
        ck.draw_math_expr(
            dt,
            (960.0, 136.0),
            r"\lim_{n \to \infty} P(|\bar{X}_n - \mu| \ge \varepsilon) = 0",
            size=56,
            fill=(*PURE_WHITE, int(252 * p_f)),
            anchor="mm",
            color_map=MATH_COLORS,
        )
    img.alpha_composite(ov_top)

    # ±ε translucent amber corridor with subtle living glow breath
    eps = 0.065
    p_band = ck.beat_progress(t, segs, "02_02", rise=0.95)
    ov_band = Image.new("RGBA", img.size, (0, 0, 0, 0))
    db = ImageDraw.Draw(ov_band)
    _, py_hi = plot.to_px(0.0, 0.5 + eps)
    _, py_lo = plot.to_px(0.0, 0.5 - eps)
    _, py_mu = plot.to_px(0.0, 0.5)

    if p_band > 0.01:
        breath = 0.82 + 0.18 * math.sin(local_t * 2.2)
        db.rectangle([plot.x0, py_hi, plot.x1, py_lo], fill=(*GOLD, int(24 * p_band * breath)))
        _draw_dashed_h(db, plot.x0, plot.x1, py_hi, (*GOLD, int(195 * p_band)), width=2)
        _draw_dashed_h(db, plot.x0, plot.x1, py_lo, (*GOLD, int(195 * p_band)), width=2)
        ck.draw_math_expr(db, (plot.x1 + 22, py_hi), r"\mu + \varepsilon", size=24, fill=(*GOLD, int(240 * p_band)), anchor="lm", color_map=MATH_COLORS)
        ck.draw_math_expr(db, (plot.x1 + 22, py_lo), r"\mu - \varepsilon", size=24, fill=(*GOLD, int(240 * p_band)), anchor="lm", color_map=MATH_COLORS)

    _draw_dashed_h(db, plot.x0, plot.x1, py_mu, (*GOLD_BRIGHT, int(165 * p_ax)), width=2, dash=14, gap=10)
    ck.draw_math_expr(db, (plot.x0 - 22, py_mu), r"\mu = 0.5", size=25, fill=(*GOLD_BRIGHT, int(242 * p_ax)), anchor="rm", color_map=MATH_COLORS)
    img.alpha_composite(ov_band)

    # Strictly uniform x-ticks (200, 400, 600, 800, 1000) + zero-tofu Y label + collision-free X label `n`
    img = _draw_minimal_axes(
        img,
        plot,
        xticks=[(200, "200"), (400, "400"), (600, "600"), (800, "800"), (1000, "1000")],
        xlabel_expr="n",
        ylabel_text="样本均值",
        ylabel_math=r"\bar{X}_n",
        alpha=p_ax,
        show_y=True,
    )

    # Continuous trajectory growth across 92% of the scene (prevents static tail freeze!)
    ns, means = _random_walk_paths()
    u_raw = clamp((local_t - 0.30) / max(1.0, dur * 0.90))
    u_grow = u_raw ** 1.18
    cur_n = max(4, int(round(4 + u_grow * (len(ns) - 4))))

    # Subtle 2x anti-aliased multi-walk bundle
    walk_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dw = ImageDraw.Draw(walk_layer)
    px_arr = plot.x0 + (ns[:cur_n] / 1000.0) * (plot.x1 - plot.x0)

    for k in range(2, means.shape[0]):
        # Stagger last 4 background paths softly during beat 02_03 for alive motion
        extra_delay = max(0.0, (k - 10) * 0.08)
        sub_n = max(2, int(cur_n * clamp((u_raw - extra_delay) / max(0.2, 1.0 - extra_delay))))
        if sub_n < 3:
            continue
        ys_k = np.clip(means[k, :sub_n], plot.ymin, plot.ymax)
        py_arr = plot.y1 - (ys_k - plot.ymin) / (plot.ymax - plot.ymin) * (plot.y1 - plot.y0)
        step = max(1, sub_n // 280)
        pts = [(float(px_arr[i]), float(py_arr[i])) for i in range(0, sub_n, step)]
        if pts[-1][0] != float(px_arr[sub_n - 1]):
            pts.append((float(px_arr[sub_n - 1]), float(py_arr[sub_n - 1])))
        if len(pts) >= 2:
            dw.line(pts, fill=(*ICE_BLUE, 78), width=2, joint="curve")
    img.alpha_composite(walk_layer)

    # 2 crisp 2x anti-aliased hero paths with flowing photon pulse along trajectory
    pulse_u = (local_t * 0.24) % 1.0
    for k, col in ((0, ICE_BRIGHT), (1, PURE_WHITE)):
        ys_k = np.clip(means[k, :cur_n], plot.ymin, plot.ymax)
        img = _draw_aa_curve(
            img,
            plot,
            ns[:cur_n],
            ys_k,
            col,
            progress=1.0,
            width=3,
            alpha=0.95,
            soft_glow=True,
            spark_u=pulse_u if k == 0 else 1.0,
        )

    # Clean non-colliding top metadata above plot area (zero overlap with curve spikes!)
    ov_cnt = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dc = ImageDraw.Draw(ov_cnt)
    ck.draw_math_expr(dc, (plot.x1, plot.y0 - 28), f"n = {cur_n}", size=34, fill=(*ICE_BLUE, int(248 * p_ax)), anchor="rm", color_map=MATH_COLORS)
    p_book = ck.beat_progress(t, segs, "02_03", rise=0.8)
    if p_book > 0.01:
        dc.text(
            (960.0, plot.y0 - 28),
            "《猜度术》 Ars Conjectandi · 1713",
            font=ck.get_font("serif", 25),
            fill=(*GOLD_BRIGHT, int(225 * p_book)),
            anchor="mm",
        )
    img.alpha_composite(ov_cnt)

    # Little Sigma perched top-left above plot, dynamically tracking the live moving trajectory tip!
    p_m = ease_out_cubic(smoothstep(0.20, 0.90, local_t))
    if p_m > 0.01:
        tip_x, tip_y = plot.to_px(float(ns[cur_n - 1]), float(clamp(means[0, cur_n - 1], plot.ymin, plot.ymax)))
        b_idx = ck.current_beat_index(t, segs)
        if b_idx == 0:
            m_mood, m_look = ("shocked" if cur_n < 120 else "curious"), (tip_x, tip_y)
        elif b_idx == 1:
            m_mood, m_look = "explain", (tip_x, tip_y)
        else:
            m_mood, m_look = "think", (960.0, 265.0)
        img = ck.draw_sigma_creature(
            img,
            pos=(118.0, 215.0),
            scale=0.60,
            t=t,
            mood=m_mood,
            color=ck.SIGMA_BLUE,
            facing="right",
            look_at=m_look,
            talk_level=talk,
            alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 3: 1867 St. Petersburg — Chebyshev & His Distribution-Free Inequality
# ---------------------------------------------------------------------------


def render_s3_chebyshev(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    # Right half-bleed Chebyshev portrait with gently compressed highlights for warm oil velvet finish
    p_in = ease_out_cubic(smoothstep(0.0, 0.9, local_t))
    img = ck.draw_feathered_portrait_half(
        img,
        CHEBYSHEV_IMG,
        side="right",
        name="Pafnuty Chebyshev",
        years="1821 - 1894",
        progress=clamp(local_t / dur),
        alpha=p_in,
        width_frac=0.53,
        feather_frac=0.38,
        headroom_pad=0.18,
        warm_sepia=0.45,
        highlight_compress=0.38,
        zoom_start=1.00,
        zoom_end=1.06,
        pan_start=(0.50, 0.45),
        pan_end=(0.50, 0.42),
    )

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p_f = ck.beat_progress(t, segs, "03_02", rise=0.9)
    if p_f > 0.01:
        ck.draw_math_expr(
            d,
            (495.0, 225.0),
            r"P(|X - \mu| \ge \varepsilon) \le \frac{\sigma^2}{\varepsilon^2}",
            size=56,
            fill=(*PURE_WHITE, int(255 * p_f)),
            anchor="mm",
            color_map=MATH_COLORS,
        )
    img.alpha_composite(ov)

    plot = ck.PlotArea(88, 395, 905, 810, -3.4, 3.4, 0.0, 0.42)
    xs = np.linspace(-3.4, 3.4, 360)
    ys = _skewed_bimodal_pdf(xs)
    eps = 1.65

    p_curve = ease_in_out_cubic(smoothstep(0.45, 2.2, local_t))
    p_tails = ck.beat_progress(t, segs, "03_03", rise=0.9)

    if p_tails > 0.01:
        pulse = 0.88 + 0.12 * math.sin(local_t * 2.4)
        mask_l = xs <= -eps
        mask_r = xs >= eps
        img = ck.fill_curve_gradient(img, plot, xs[mask_l], ys[mask_l], CORAL_RED, max_alpha=0.62 * p_tails * pulse)
        img = ck.fill_curve_gradient(img, plot, xs[mask_r], ys[mask_r], CORAL_RED, max_alpha=0.62 * p_tails * pulse)

    img = _draw_minimal_axes(
        img,
        plot,
        xticks=[(-eps, r"\mu - \varepsilon"), (0.0, r"\mu"), (eps, r"\mu + \varepsilon")],
        alpha=ease_out_cubic(smoothstep(0.2, 0.9, local_t)),
        show_y=False,
    )
    img = _draw_aa_curve(img, plot, xs, ys, ICE_BLUE, progress=p_curve, width=3, soft_glow=True, spark_u=(local_t * 0.18) % 1.0 if p_curve >= 0.99 else None)

    if p_tails > 0.01:
        ov2 = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d2 = ImageDraw.Draw(ov2)
        xl, _ = plot.to_px(-eps, 0.0)
        xr, _ = plot.to_px(eps, 0.0)
        xmu, _ = plot.to_px(0.0, 0.0)
        _draw_dashed_v(d2, xl, plot.y0 + 38, plot.y1, (*GOLD, int(205 * p_tails)), width=2)
        _draw_dashed_v(d2, xr, plot.y0 + 38, plot.y1, (*GOLD, int(205 * p_tails)), width=2)
        _draw_dashed_v(d2, xmu, plot.y0 + 54, plot.y1, (*MUTED_AXIS, int(130 * p_tails)), width=1)
        # Anchor red tail labels close to the actual shaded red tail areas with delicate pointers
        d2.text((xl - 26, plot.y1 - 92), "跑偏尾部", font=ck.get_font("sans_med", 22), fill=(*CORAL_BRIGHT, int(242 * p_tails)), anchor="rm")
        d2.line([(xl - 24, plot.y1 - 76), (xl - 10, plot.y1 - 44)], fill=(*CORAL_BRIGHT, int(165 * p_tails)), width=2)
        d2.text((xr + 26, plot.y1 - 92), "跑偏尾部", font=ck.get_font("sans_med", 22), fill=(*CORAL_BRIGHT, int(242 * p_tails)), anchor="lm")
        d2.line([(xr + 24, plot.y1 - 76), (xr + 10, plot.y1 - 44)], fill=(*CORAL_BRIGHT, int(165 * p_tails)), width=2)
        img.alpha_composite(ov2)

    # Little Sigma in clean upper-left black void, gazing at Chebyshev, the inequality, and the red tails
    p_m = ease_out_cubic(smoothstep(0.25, 0.95, local_t))
    if p_m > 0.01:
        b_idx = ck.current_beat_index(t, segs)
        if b_idx == 0:
            m_mood, m_look = "eureka", (1420.0, 420.0)
        elif b_idx == 1:
            m_mood, m_look = "explain", (495.0, 225.0)
        else:
            m_mood, m_look = "curious", (280.0, 740.0)
        img = ck.draw_sigma_creature(
            img,
            pos=(116.0, 248.0),
            scale=0.62,
            t=t,
            mood=m_mood,
            color=ck.SIGMA_BLUE,
            facing="right",
            look_at=m_look,
            talk_level=talk,
            alpha=p_m,
        )

    return img


# ---------------------------------------------------------------------------
# Scene 4: Geometric 2-Step Proof of Chebyshev's Inequality
# ---------------------------------------------------------------------------


def render_s4_proof(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "04_01", rise=0.9)
    p2 = ck.beat_progress(t, segs, "04_02", rise=1.1)
    p3 = ck.beat_progress(t, segs, "04_03", rise=1.1)
    p4 = ck.beat_progress(t, segs, "04_04", rise=1.0)

    # Full-height prominent bimodal weighted variance plot (peaks fill ~62% of plot height!)
    plot = ck.PlotArea(95, 290, 915, 815, -3.2, 3.2, 0.0, 0.36)
    xs = np.linspace(-3.2, 3.2, 380)
    pdf = np.exp(-0.5 * xs * xs) / math.sqrt(2.0 * math.pi)
    eps = 1.45
    w_full = (xs ** 2) * pdf  # Peak at x=±sqrt(2) is 2 * exp(-1) / sqrt(2π) ≈ 0.2935 -> fills 82% of ymax=0.36!
    w_floor = np.where(np.abs(xs) >= eps, (eps ** 2) * pdf, 0.0)

    mask_mid = np.abs(xs) <= eps
    mask_l = xs <= -eps
    mask_r = xs >= eps

    # Continuous semantic animation: safe-zone area sinks smoothly as p2 progresses
    mid_sink = 1.0 - 0.85 * ease_in_out_cubic(p2)
    mid_alpha = 0.42 * mid_sink * p1
    if mid_alpha > 0.01:
        img = ck.fill_curve_gradient(img, plot, xs[mask_mid], w_full[mask_mid] * mid_sink, ICE_BLUE, max_alpha=mid_alpha)

    # Coral red tails subtly breathe
    breath = 0.90 + 0.10 * math.sin(local_t * 2.1)
    tail_hi_alpha = lerp(0.52, 0.26, p3) * p1 * breath
    if tail_hi_alpha > 0.01:
        img = ck.fill_curve_gradient(img, plot, xs[mask_l], w_full[mask_l], CORAL_RED, max_alpha=tail_hi_alpha)
        img = ck.fill_curve_gradient(img, plot, xs[mask_r], w_full[mask_r], CORAL_RED, max_alpha=tail_hi_alpha)

    # Golden lower bound ε²p(x) rises smoothly from the baseline in beat 3
    if p3 > 0.01:
        rise = ease_out_cubic(p3)
        img = ck.fill_curve_gradient(img, plot, xs[mask_l], w_floor[mask_l] * rise, GOLD, max_alpha=0.58 * rise * breath)
        img = ck.fill_curve_gradient(img, plot, xs[mask_r], w_floor[mask_r] * rise, GOLD, max_alpha=0.58 * rise * breath)

    img = _draw_minimal_axes(
        img,
        plot,
        xticks=[(-eps, r"\mu - \varepsilon"), (0.0, r"\mu"), (eps, r"\mu + \varepsilon")],
        alpha=p1,
        show_y=False,
    )

    curve_prog = ease_in_out_cubic(smoothstep(0.1, 1.8, local_t))
    spark = (local_t * 0.16) % 1.0
    img = _draw_aa_curve(img, plot, xs, w_full, ICE_BLUE, progress=curve_prog, width=3, alpha=lerp(1.0, 0.48, p2), spark_u=spark if p2 < 0.2 else None)
    if p2 > 0.01:
        img = _draw_aa_curve(img, plot, xs[mask_l], w_full[mask_l], CORAL_BRIGHT, width=3, alpha=p2, spark_u=1.0 - spark)
        img = _draw_aa_curve(img, plot, xs[mask_r], w_full[mask_r], CORAL_BRIGHT, width=3, alpha=p2, spark_u=spark)
    if p3 > 0.01:
        rise = ease_out_cubic(p3)
        img = _draw_aa_curve(img, plot, xs[mask_l], w_floor[mask_l] * rise, GOLD_BRIGHT, width=3, alpha=p3)
        img = _draw_aa_curve(img, plot, xs[mask_r], w_floor[mask_r] * rise, GOLD_BRIGHT, width=3, alpha=p3)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    xl, py_peak = plot.to_px(-eps, 0.31)
    xr, _ = plot.to_px(eps, 0.31)
    # Dashed cutoffs stop cleanly just 36px above the twin peaks (compact & cohesive!)
    dash_top = py_peak - 36
    _draw_dashed_v(d, xl, dash_top, plot.y1, (*GOLD, int(200 * max(p1 * 0.4, p2))), width=2)
    _draw_dashed_v(d, xr, dash_top, plot.y1, (*GOLD, int(200 * max(p1 * 0.4, p2))), width=2)

    ck.draw_math_expr(d, (505.0, dash_top - 48), r"(x - \mu)^2 p(x)", size=38, fill=(*ICE_BRIGHT, int(242 * p1)), anchor="mm", color_map=MATH_COLORS)
    if p2 > 0.01:
        # Place safe-zone label high inside the wide open V-valley between the twin peaks (zero curve intersection)
        vx, vy = plot.to_px(0.0, 0.235)
        d.text((vx, vy), "安全区（舍去）", font=ck.get_font("sans_med", 22), fill=(168, 178, 194, int(230 * p2)), anchor="mm")
    if p3 > 0.01:
        # Anchor callout pointer strictly onto the GOLDEN lower-bound curve ε²p(x) at x = 2.05 (never onto the upper red curve!)
        x_tgt = 2.05
        y_tgt = (eps ** 2) * math.exp(-0.5 * x_tgt * x_tgt) / math.sqrt(2.0 * math.pi)
        tx, ty = plot.to_px(x_tgt, y_tgt * 0.85)
        lx, ly = plot.to_px(2.68, 0.215)
        d.line([(lx - 24, ly + 22), (tx, ty)], fill=(*GOLD_BRIGHT, int(205 * p3)), width=2)
        d.ellipse([tx - 4, ty - 4, tx + 4, ty + 4], fill=(*GOLD_BRIGHT, int(245 * p3)))
        ck.draw_math_expr(d, (lx, ly), r"\varepsilon^2 p(x)", size=32, fill=(*GOLD_BRIGHT, int(252 * p3)), anchor="mm", color_map=MATH_COLORS)

    # Right half: 4-step rigorous derivation with dynamic bbox-top clearance (zero overlap with ∫/+∞!)
    rx = 1000.0
    lines = [
        (p1, 228.0, r"\sigma^2 = \int_{-\infty}^{+\infty} (x - \mu)^2 p(x)\,dx", 40, "方差定义：全空间偏差平方加权", ""),
        (p2, 412.0, r"\ge \int_{|x-\mu|\ge \varepsilon} (x - \mu)^2 p(x)\,dx", 39, "仅留红尾：舍去非负安全区", ""),
        (p3, 588.0, r"\ge \varepsilon^2 \cdot P(|X - \mu| \ge \varepsilon)", 42, "尾部每点满足", r"(x - \mu)^2 \ge \varepsilon^2"),
        (p4, 766.0, r"P(|X - \mu| \ge \varepsilon) \le \frac{\sigma^2}{\varepsilon^2}", 54, "", ""),
    ]

    active_i = 3 if p4 > 0.2 else (2 if p3 > 0.2 else (1 if p2 > 0.2 else 0))
    f_note = ck.get_font("sans_med", 23)
    for idx, (prog, ly, expr, fsz, note, note_math) in enumerate(lines):
        if prog <= 0.01:
            continue
        is_act = idx == active_i
        dim = 1.0 if is_act else 0.74
        a_i = int(255 * prog * dim)
        _, f_h = ck.measure_math_expr(d, expr, fsz)
        # Guarantee >= 20px pure black clearance above tallest symbol (+∞ / ∫ / fraction numerator)
        note_y = ly - max(42.0, f_h * 0.56) - 24.0
        if note:
            d.text((rx, note_y), note, font=f_note, fill=(*SOFT_WHITE, int(238 * prog * dim)), anchor="ls")
            if note_math:
                nw_txt = d.textlength(note, font=f_note)
                ck.draw_math_expr(
                    d,
                    (rx + nw_txt + 10, note_y - 10),
                    note_math,
                    size=24,
                    fill=(*SOFT_WHITE, int(242 * prog * dim)),
                    anchor="lm",
                    color_map=_dim_math_colors(int(242 * prog * dim), is_act),
                )
        w_f, _ = ck.draw_math_expr(
            d,
            (rx, ly + (1.0 - prog) * 14),
            expr,
            size=fsz,
            fill=(*PURE_WHITE, a_i),
            anchor="lm",
            color_map=_dim_math_colors(a_i, is_act),
        )
        if idx == 3:
            d.line([(rx, ly + 66), (rx + w_f * prog, ly + 66)], fill=(*GOLD, int(235 * prog)), width=3)

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("push_in", zoom_amount=0.016))

    # Little Sigma top-left guiding viewer's eyes through each step of the geometric proof
    p_m = ease_out_cubic(smoothstep(0.20, 0.90, local_t))
    if p_m > 0.01:
        if active_i == 0:
            m_mood, m_look = "explain", (1280.0, 228.0)
        elif active_i == 1:
            m_mood, m_look = "curious", (505.0, 560.0)
        elif active_i == 2:
            m_mood, m_look = "think", (760.0, 620.0)
        else:
            m_mood, m_look = "eureka", (1280.0, 766.0)
        img = ck.draw_sigma_creature(
            img,
            pos=(126.0, 208.0),
            scale=0.62,
            t=t,
            mood=m_mood,
            color=ck.SIGMA_BLUE,
            facing="right",
            look_at=m_look,
            talk_level=talk,
            alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 5: Variance Shrinks by 1/n — Exact Math & Smooth Needle Collapse
# ---------------------------------------------------------------------------


def render_s5_shrink(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "05_01", rise=0.8)
    p2 = ck.beat_progress(t, segs, "05_02", rise=0.9)
    p3 = ck.beat_progress(t, segs, "05_03", rise=0.9)
    p4 = ck.beat_progress(t, segs, "05_04", rise=0.9)

    # Exact mathematical consistency: σ = 1.0, ε = 1.0 => σ²/(nε²) = 1/n (NO artificial clamping!)
    sigma0 = 1.0
    eps = 1.0

    # Continuous dynamic progression: gentle preview n=1..4 in beat 2, then relentless surge 4 -> 1000 through end
    t_b2_start = segs[1]["start"]
    t_b3_start = segs[2]["start"]
    t_end = s1
    if t < t_b2_start:
        n_val = 1.0
    elif t < t_b3_start:
        u2 = ease_in_out_cubic(clamp((t - t_b2_start) / max(0.5, t_b3_start - t_b2_start)))
        n_val = 1.0 + 3.0 * u2  # 1 -> 4 during variance-shrink derivation
    else:
        u3 = ease_in_out_cubic(clamp((t - t_b3_start) / max(0.5, t_end - t_b3_start)))
        n_val = 4.0 * (250.0 ** u3)  # 4 -> 1000 continuously until scene end!

    n_int = max(1, int(round(n_val)))
    sigma_n = sigma0 / math.sqrt(n_val)
    # Compute displayed bound strictly from displayed integer `n_int` so paused frames are 100% arithmetically exact!
    bound_val = (sigma0 ** 2) / (float(n_int) * (eps ** 2))

    # Smooth nonlinear visual peak height mapping (strictly preserving exact horizontal width σ/√n, NEVER flat-topped!)
    # At n=1: peak = 0.42 (fills ~38% of plot ymax=1.12); at n=1000: peak = 1.04 (razor-sharp intact rounded Gaussian peak!)
    plot = ck.PlotArea(95, 225, 915, 815, -2.8, 2.8, 0.0, 1.12)
    xs = np.linspace(-2.8, 2.8, 640)
    vis_peak = 0.42 + 0.62 * (math.log10(n_val) / 3.0) ** 0.72 if n_val > 1.0 else 0.42
    ys = vis_peak * np.exp(-0.5 * (xs / sigma_n) ** 2)

    # Ghost reference of n=1 initial bell curve (matches vis_peak at n=1)
    ys_init = 0.42 * np.exp(-0.5 * (xs / sigma0) ** 2)
    img = _draw_aa_curve(img, plot, xs, ys_init, MUTED_AXIS, width=2, alpha=0.45 * p1, soft_glow=False)

    mask_l = xs <= -eps
    mask_r = xs >= eps
    mask_mid = np.abs(xs) <= eps
    img = ck.fill_curve_gradient(img, plot, xs[mask_l], ys[mask_l], CORAL_RED, max_alpha=0.68 * p1)
    img = ck.fill_curve_gradient(img, plot, xs[mask_r], ys[mask_r], CORAL_RED, max_alpha=0.68 * p1)
    img = ck.fill_curve_gradient(img, plot, xs[mask_mid], ys[mask_mid], ICE_BLUE, max_alpha=0.22 * p1)

    img = _draw_minimal_axes(
        img,
        plot,
        xticks=[(-eps, r"\mu - \varepsilon"), (0.0, r"\mu"), (eps, r"\mu + \varepsilon")],
        alpha=p1,
        show_y=False,
    )
    img = _draw_aa_curve(img, plot, xs, ys, ICE_BLUE, width=3, alpha=p1, soft_glow=True)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    xl, _ = plot.to_px(-eps, 0.0)
    xr, _ = plot.to_px(eps, 0.0)
    _draw_dashed_v(d, xl, plot.y0 + 18, plot.y1, (*GOLD, int(205 * p1)), width=2)
    _draw_dashed_v(d, xr, plot.y0 + 18, plot.y1, (*GOLD, int(205 * p1)), width=2)

    # Exact live telemetry readout computed from `n_int` (use `=` when exact like 1/1, 1/2, 1/4, 1/1000, else `≈`)
    bound_str = f"{bound_val:.3f}" if bound_val >= 0.01 else f"{bound_val:.4f}"
    is_exact = abs(float(bound_str) - bound_val) < 1e-9
    rel_op = "=" if is_exact else r"\approx"
    ck.draw_math_expr(d, (260.0, 152.0), f"n = {n_int}", size=46, fill=(*ICE_BLUE, int(252 * p1)), anchor="mm", color_map=MATH_COLORS)
    ck.draw_math_expr(
        d,
        (685.0, 152.0),
        rf"\frac{{\sigma^2}}{{n\varepsilon^2}} {rel_op} {bound_str}",
        size=38,
        fill=(*CORAL_BRIGHT, int(248 * p1)),
        anchor="mm",
        color_map=MATH_COLORS,
    )

    # Right half: 3-step algebraic knockout with dynamic bbox-top clearance above fraction numerators!
    rx = 1005.0
    active_i = 2 if (p3 > 0.2 or p4 > 0.2) else (1 if p2 > 0.2 else 0)
    steps = [
        (p1, 252.0, r"\bar{X}_n = \frac{1}{n}(X_1 + X_2 + \cdots + X_n)", 40, "独立同分布样本均值"),
        (p2, 480.0, r"\text{Var}(\bar{X}_n) = \frac{1}{n^2} \cdot n\sigma^2 = \frac{\sigma^2}{n}", 44, "独立性抵消交叉项，方差除以 n"),
        (max(p3, p4), 716.0, r"P(|\bar{X}_n - \mu| \ge \varepsilon) \le \frac{\sigma^2}{n\varepsilon^2} \to 0", 48, "代入切比雪夫不等式 · 大数定律证毕"),
    ]

    f_note = ck.get_font("sans_med", 23)
    for idx, (prog, ly, expr, fsz, note) in enumerate(steps):
        if prog <= 0.01:
            continue
        is_act = idx == active_i
        dim = 1.0 if is_act else 0.74
        a_i = int(255 * prog * dim)
        _, f_h = ck.measure_math_expr(d, expr, fsz)
        note_y = ly - max(46.0, f_h * 0.56) - 24.0
        d.text((rx, note_y), note, font=f_note, fill=(*SOFT_WHITE, int(238 * prog * dim)), anchor="ls")
        w_f, _ = ck.draw_math_expr(
            d,
            (rx, ly + (1.0 - prog) * 14),
            expr,
            size=fsz,
            fill=(*PURE_WHITE, a_i),
            anchor="lm",
            color_map=_dim_math_colors(a_i, is_act),
        )
        if idx == 2 and p4 > 0.01:
            d.line([(rx, ly + 68), (rx + w_f * p4, ly + 68)], fill=(*GOLD, int(235 * p4)), width=3)

    img.alpha_composite(ov)

    # Signature statistical gag: Little Sigma bottom-right physically squeezes from wide -> needle as n surges!
    p_m = ease_out_cubic(smoothstep(0.20, 0.90, local_t))
    if p_m > 0.01:
        shrink_u = clamp(math.log10(max(1.0, n_val)) / 3.0, 0.0, 1.0)
        sig_phys = lerp(1.24, 0.64, shrink_u)
        if active_i == 0:
            m_mood = "explain"
        elif active_i == 1:
            m_mood = "curious"
        elif shrink_u < 0.78:
            m_mood = "shocked"
        else:
            m_mood = "eureka"
        img = ck.draw_sigma_creature(
            img,
            pos=(1740.0, 916.0),
            scale=0.70,
            t=t,
            mood=m_mood,
            color=ck.SIGMA_BLUE,
            facing="right",
            look_at=(505.0, 480.0),
            talk_level=talk,
            sigma_scale=sig_phys,
            alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 6: Finale — Order Emerging from Chaos (No duplicate subtitle on final quote!)
# ---------------------------------------------------------------------------


def render_s6_finale(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    plot = ck.PlotArea(360, 125, 1560, 445, -4.0, 4.0, 0.0, 0.56)
    xs = np.linspace(-4.0, 4.0, 420)
    sig = lerp(1.22, 0.76, ease_in_out_cubic(clamp(local_t / dur)))
    ys = np.exp(-0.5 * (xs / sig) ** 2) / (sig * math.sqrt(2.0 * math.pi))
    p_c = ease_in_out_cubic(smoothstep(0.05, 1.5, local_t))
    spark = (local_t * 0.14) % 1.0
    img = _draw_aa_curve(img, plot, xs, ys, ICE_BLUE, progress=p_c, width=3, alpha=0.96, soft_glow=True, spark_u=spark if p_c >= 0.98 else None)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p_f = ck.beat_progress(t, segs, "06_01", rise=0.95)
    if p_f > 0.01:
        ck.draw_math_expr(
            d,
            (960.0, 568.0),
            r"P(|\bar{X}_n - \mu| \ge \varepsilon) \le \frac{\sigma^2}{n\varepsilon^2} \to 0",
            size=62,
            fill=(*PURE_WHITE, int(255 * p_f)),
            anchor="mm",
            color_map=MATH_COLORS,
        )

    p_q = ck.beat_progress(t, segs, "06_02", rise=1.05)
    if p_q > 0.01:
        hw = 230 * ease_in_out_cubic(p_q)
        d.line([(960 - hw, 692), (960 + hw, 692)], fill=(*GOLD, int(195 * p_q)), width=2)
        ck.draw_wrapped_text(
            d,
            (960.0, 742.0 + (1.0 - p_q) * 14),
            "单次随机不可预测，无穷重复必将显露秩序。",
            ck.get_font("serif_heavy", 46),
            fill=(*PURE_WHITE, int(252 * p_q)),
            max_w=1420,
            align="center",
        )
        p_attr = ease_out_cubic(smoothstep(segs[1]["start"] + 1.2, segs[1]["start"] + 2.4, t))
        if p_attr > 0.01:
            d.text(
                (960.0, 828.0),
                "Jacob Bernoulli (1713)  ·  Pafnuty Chebyshev (1867)",
                font=ck.get_font("math", 25),
                fill=(*MUTED_AXIS, int(230 * p_attr)),
                anchor="mm",
            )

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("push_in", zoom_amount=0.028))

    # Little Sigma bottom-left smiling warmly as it watches order emerge from chaos
    p_m = ease_out_cubic(smoothstep(0.30, 1.10, local_t))
    if p_m > 0.01:
        is_final_quote = t >= segs[-1]["start"] - 0.1
        img = ck.draw_sigma_creature(
            img,
            pos=(212.0, 882.0),
            scale=0.74,
            t=t,
            mood="happy" if is_final_quote else "explain",
            color=ck.SIGMA_BLUE,
            facing="right",
            look_at=(960.0, 560.0),
            talk_level=talk if not is_final_quote else talk * 0.40,
            alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Master Timeline Frame Dispatcher
# ---------------------------------------------------------------------------

SCENE_ORDER = [
    ("s1_bernoulli", render_s1_bernoulli),
    ("s2_walks", render_s2_walks),
    ("s3_chebyshev", render_s3_chebyshev),
    ("s4_proof", render_s4_proof),
    ("s5_shrink", render_s5_shrink),
    ("s6_finale", render_s6_finale),
]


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
    """Main cinekit render_fn(t, ctx) with pure edge-to-edge black cinema aesthetic."""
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

    # Silky dip-to-black between scenes & gentle opening/ending fade
    dip = 0.0
    fade_in = 0.65 if active_idx == 0 else 0.42
    fade_out = 1.15 if active_idx == len(spans) - 1 else 0.42
    if t - st < fade_in:
        dip = max(dip, 1.0 - smoothstep(st, st + fade_in, t))
    if en - t < fade_out:
        dip = max(dip, smoothstep(en - fade_out, en, t))
    if dip > 0.005:
        img = ck.apply_dip_veil(img, dip, color=(0, 0, 0))

    # Suppress redundant bottom subtitle on final poetic full-screen thesis beat (06_02)
    final_beat_start = spans[-1][3][-1]["start"] - 0.15
    if t >= final_beat_start:
        return img

    sub_txt, sub_a = ck.active_subtitle(t, manifest["segments"])
    return _draw_minimal_subtitle(img, sub_txt, sub_a)
