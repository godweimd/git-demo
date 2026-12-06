r"""
9-Scene 3Blue1Brown-style frameless pitch-black hardcore mathematical cinema for:
S1E02 "过拟合的数学起源：一致大数定律" (钟形之外 · BeyondTheBell)

Round-2 publication polish:
- Zero tofu / zero raw commands: `\gg` -> ≫, `\ll` -> ≪, pure CJK/MathTex badges, zero combining accents
- Auto-sizing `\left( ... \right)` / `\left[ ... \right]` tall brackets + generous `\sqrt` top clearance
- Clean `_UNDERSCRIPT_OPS` spacing (`argmin`, `sup`, `lim`) with zero descender collisions
- Zero flat-clipped curves (domain solved analytically against `y_max`), zero curve/label intersections
- Smooth feathered horizontal window on Scene 9 finale glow (zero hard rectangular edges)
- Continuous meaningful mathematical motion across every scene (eliminating all freeze-frame warnings)
"""
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

import cinekit as ck
from cinekit.easing import ColorRGB, clamp, ease_in_out_cubic, ease_out_cubic, lerp, smoothstep

ROOT = Path(__file__).resolve().parents[2]  # repo root (episodes/<ep>/file.py)
LLN_ASSETS = ROOT / "episodes" / "S1E01_law_of_large_numbers" / "assets"
BERNOULLI_IMG = LLN_ASSETS / "bernoulli.jpg"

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
    "M": (*CORAL_RED, 255),
    "d": (*CORAL_RED, 255),
    "σ": (*CORAL_RED, 255),
    "Π": (*CORAL_RED, 255),
    "ε": (*GOLD, 255),
    "δ": (*GOLD_BRIGHT, 255),
    "μ": (*GOLD_BRIGHT, 255),
    "s": (*GOLD, 255),
    "n": (*ICE_BLUE, 255),
}


def _dim_math_colors(alpha_i: int, is_active: bool) -> Dict[str, Tuple[int, int, int, int]]:
    if is_active:
        return {k: (v[0], v[1], v[2], alpha_i) for k, v in MATH_COLORS.items()}
    return {
        "M": (218, 122, 120, alpha_i),
        "d": (218, 122, 120, alpha_i),
        "σ": (218, 122, 120, alpha_i),
        "Π": (218, 122, 120, alpha_i),
        "ε": (224, 188, 114, alpha_i),
        "δ": (232, 212, 158, alpha_i),
        "μ": (232, 212, 158, alpha_i),
        "s": (224, 188, 114, alpha_i),
        "n": (136, 196, 228, alpha_i),
    }


# ---------------------------------------------------------------------------
# Deterministic Mathematical Simulation Caches
# ---------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _coin_matrix_data(rows: int = 25, cols: int = 40, flips: int = 10, seed: int = 1971):
    rng = np.random.default_rng(seed)
    n_coins = rows * cols
    outcomes = (rng.random((n_coins, flips)) < 0.5).astype(np.int32)
    hero_idx = 8 * cols + 28
    totals = outcomes.sum(axis=1)
    for idx in np.where(totals == flips)[0]:
        outcomes[idx, -1] = 0
    outcomes[hero_idx, :] = 1
    cum_heads = np.cumsum(outcomes, axis=1)
    phases = rng.uniform(0.0, math.tau, size=n_coins)
    return cum_heads, phases, hero_idx, rows, cols


@lru_cache(maxsize=2)
def _single_walk_data(max_n: int = 400, seed: int = 1689):
    rng = np.random.default_rng(seed)
    flips = (rng.random((6, max_n)) < 0.5).astype(np.float64)
    ns = np.arange(1, max_n + 1, dtype=np.float64)
    means = np.cumsum(flips, axis=1) / ns[None, :]
    return ns, means


@lru_cache(maxsize=2)
def _ghost_points(n_pts: int = 10, seed: int = 1968):
    rng = np.random.default_rng(seed)
    pts_s = rng.uniform(-0.82, 0.82, size=(n_pts, 2))
    pts_sp = rng.uniform(-0.82, 0.82, size=(n_pts, 2))
    return pts_s, pts_sp


@lru_cache(maxsize=2)
def _gene_noise_matrix(n_genes: int = 140, n_patients: int = 20, seed: int = 2003):
    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 1.0, size=(n_genes, n_patients))
    lucky_rows = [18, 43, 76, 109]
    for r in lucky_rows:
        mat[r, :10] = rng.normal(-1.45, 0.35, size=10)
        mat[r, 10:] = rng.normal(+1.45, 0.35, size=10)
    return mat, set(lucky_rows)


# ---------------------------------------------------------------------------
# Shared 3B1B Anti-Aliased Drawing Primitives
# ---------------------------------------------------------------------------


def _draw_minimal_axes(
    img: Image.Image,
    plot: ck.PlotArea,
    xticks: Sequence[Tuple[float, str]] = (),
    yticks: Sequence[Tuple[float, str]] = (),
    xlabel_expr: str = "",
    xlabel_below: bool = False,
    ylabel_text: str = "",
    ylabel_math: str = "",
    alpha: float = 1.0,
    show_y: bool = True,
) -> Image.Image:
    alpha = clamp(alpha)
    if alpha <= 0.01:
        return img
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    c_axis = (*MUTED_AXIS, int(205 * alpha))
    c_lbl = (*SOFT_WHITE, int(228 * alpha))

    # X axis
    d.line([(plot.x0, plot.y1), (plot.x1 + 14, plot.y1)], fill=c_axis, width=2)
    d.polygon([(plot.x1 + 22, plot.y1), (plot.x1 + 10, plot.y1 - 5), (plot.x1 + 10, plot.y1 + 5)], fill=c_axis)

    if show_y:
        d.line([(plot.x0, plot.y1), (plot.x0, plot.y0 - 14)], fill=c_axis, width=2)
        d.polygon([(plot.x0, plot.y0 - 22), (plot.x0 - 5, plot.y0 - 10), (plot.x0 + 5, plot.y0 - 10)], fill=c_axis)
        cur_x = plot.x0 + 16
        ly = plot.y0 - 22
        if ylabel_text:
            f_y = ck.get_font("sans_med", 22)
            d.text((cur_x, ly), ylabel_text, font=f_y, fill=c_lbl, anchor="lm")
            cur_x += d.textlength(ylabel_text, font=f_y) + 8
        if ylabel_math:
            ck.draw_math_expr(d, (cur_x, ly), ylabel_math, size=26, fill=(*PURE_WHITE, int(245 * alpha)), anchor="lm", color_map=MATH_COLORS)

    for xv, lbl in xticks:
        px, _ = plot.to_px(xv, plot.ymin)
        d.line([(px, plot.y1 - 4), (px, plot.y1 + 6)], fill=c_axis, width=2)
        col = (*GOLD_BRIGHT, int(248 * alpha)) if any(k in lbl for k in ("ε", "s", "μ")) else c_lbl
        dy_tick = 38 if r"\frac" in lbl else 26
        ck.draw_math_expr(d, (px, plot.y1 + dy_tick), lbl, size=22, fill=col, anchor="mm", color_map=MATH_COLORS)

    for yv, lbl in yticks:
        _, py = plot.to_px(plot.xmin, yv)
        d.line([(plot.x0 - 6, py), (plot.x0 + 4, py)], fill=c_axis, width=2)
        ck.draw_math_expr(d, (plot.x0 - 16, py), lbl, size=21, fill=c_lbl, anchor="rm", color_map=MATH_COLORS)

    if xlabel_expr:
        if xlabel_below:
            ck.draw_math_expr(
                d, (plot.x1 + 10, plot.y1 + 32), xlabel_expr,
                size=25, fill=(*ICE_BLUE, int(248 * alpha)), anchor="rm", color_map=MATH_COLORS,
            )
        else:
            ck.draw_math_expr(
                d, (plot.x1 + 30, plot.y1), xlabel_expr,
                size=26, fill=(*ICE_BLUE, int(248 * alpha)), anchor="lm", color_map=MATH_COLORS,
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
    dashed: bool = False,
) -> Image.Image:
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
    col_a = (color[0], color[1], color[2], int(252 * alpha))
    lw = max(2, width * 2)
    if dashed:
        step = max(2, len(pts_hi) // 28)
        for k in range(0, len(pts_hi) - 1, step * 2):
            seg_pts = pts_hi[k : min(len(pts_hi), k + step + 1)]
            if len(seg_pts) >= 2:
                dh.line(seg_pts, fill=col_a, width=lw, joint="curve")
    else:
        dh.line(pts_hi, fill=col_a, width=lw, joint="curve")

    if spark_u is not None and 0.0 <= spark_u <= 1.0:
        si = min(len(pts_hi) - 1, max(0, int(spark_u * (len(pts_hi) - 1))))
        sx, sy = pts_hi[si]
        dh.ellipse([sx - 18, sy - 18, sx + 18, sy + 18], fill=(color[0], color[1], color[2], int(125 * alpha)))
        dh.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], fill=(255, 255, 255, int(252 * alpha)))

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
    """Vertical gradient fill under curve with smooth horizontal edge feathering (zero rectangular edges)."""
    if max_alpha <= 0.005 or len(xs) < 2:
        return img
    tmp = ck.fill_curve_gradient(Image.new("RGBA", img.size, (0, 0, 0, 0)), plot, xs, ys, color, max_alpha=max_alpha)
    arr = np.asarray(tmp, dtype=np.float32)
    x0_i = max(0, int(plot.x0))
    x1_i = min(img.size[0], int(plot.x1))
    span = max(1, x1_i - x0_i)
    u = np.linspace(0.0, 1.0, span, dtype=np.float32)
    # Smooth cosine-bell fade on left/right 22% so curtain melts invisibly into pitch black
    fade = np.clip(np.minimum(u / 0.22, (1.0 - u) / 0.22), 0.0, 1.0)
    fade = (fade * fade * (3.0 - 2.0 * fade))[None, :]
    arr[:, x0_i:x1_i, 3] *= fade
    arr[:, :x0_i, 3] = 0.0
    arr[:, x1_i:, 3] = 0.0
    img.alpha_composite(Image.fromarray(arr.astype(np.uint8), mode="RGBA"))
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


def _draw_derivation_stack(
    d: ImageDraw.ImageDraw,
    rx: float,
    lines: Sequence[Tuple[float, float, str, int, str, str]],
    active_i: int,
    highlight_last_gold: bool = False,
    highlight_last_coral: bool = False,
) -> None:
    """Render a vertical step-by-step Cambria Math proof stack with dynamic bbox clearance."""
    f_note = ck.get_font("sans_med", 22)
    for idx, (prog, ly, expr, fsz, note, note_math) in enumerate(lines):
        if prog <= 0.01:
            continue
        is_act = idx == active_i
        dim = 1.0 if is_act else 0.72
        a_i = int(255 * prog * dim)
        _, f_h = ck.measure_math_expr(d, expr, fsz)
        note_y = ly - max(38.0, f_h * 0.54) - 20.0
        if note:
            d.text((rx, note_y), note, font=f_note, fill=(*SOFT_WHITE, int(235 * prog * dim)), anchor="ls")
            if note_math:
                nw_txt = d.textlength(note, font=f_note)
                ck.draw_math_expr(
                    d,
                    (rx + nw_txt + 8, note_y - 10),
                    note_math,
                    size=23,
                    fill=(*SOFT_WHITE, int(242 * prog * dim)),
                    anchor="lm",
                    color_map=_dim_math_colors(int(242 * prog * dim), is_act),
                )
        w_f, h_f = ck.draw_math_expr(
            d,
            (rx, ly + (1.0 - prog) * 12),
            expr,
            size=fsz,
            fill=(*PURE_WHITE, a_i),
            anchor="lm",
            color_map=_dim_math_colors(a_i, is_act),
        )
        if idx == len(lines) - 1 and (highlight_last_gold or highlight_last_coral):
            ul_col = GOLD if highlight_last_gold else CORAL_RED
            ul_y = ly + max(46.0, h_f * 0.58) + 12.0
            d.line([(rx, ul_y), (rx + w_f * prog, ul_y)], fill=(*ul_col, int(235 * prog)), width=3)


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
# Scene 1: 1,000 Fair Coins Paradox & ERM Crisis
# ---------------------------------------------------------------------------


def render_s1_paradox(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "01_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "01_02", rise=0.85)
    p3 = ck.beat_progress(t, segs, "01_03", rise=0.85)
    p4 = ck.beat_progress(t, segs, "01_04", rise=0.85)

    # Phase 1 (01_01): brief sequel callback — classic single-coin LLN convergence curve
    recap_a = p1 * (1.0 - ease_in_out_cubic(p2))
    if recap_a > 0.01:
        if BERNOULLI_IMG.exists():
            img = ck.draw_feathered_portrait_half(
                img, BERNOULLI_IMG, side="left", name="S1E01 回顾", years="大数定律",
                progress=clamp(local_t / 6.0), alpha=recap_a * 0.48,
                width_frac=0.38, feather_frac=0.45, crop_bottom=0.118, headroom_pad=0.22,
            )
        plot_recap = ck.PlotArea(520, 210, 1460, 740, 0.0, 400.0, 0.0, 1.0)
        ns, means = _single_walk_data()
        img = _draw_minimal_axes(
            img, plot_recap,
            xticks=[(100, "100"), (250, "250"), (400, "400")],
            yticks=[(0.5, "0.5")],
            xlabel_expr="n", ylabel_math=r"\bar{X}_n", alpha=recap_a, show_y=True,
        )
        ov_r = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov_r)
        _, y_mu = plot_recap.to_px(0, 0.5)
        _draw_dashed_h(dr, plot_recap.x0, plot_recap.x1, y_mu, (*GOLD, int(190 * recap_a)), width=2)
        ck.draw_math_expr(
            dr, (990, 138), r"P(|\bar{X}_n - \mu| \ge \varepsilon) \le \frac{\sigma^2}{n\varepsilon^2} \to 0",
            size=42, fill=(*PURE_WHITE, int(245 * recap_a)), anchor="mm", color_map=MATH_COLORS,
        )
        img.alpha_composite(ov_r)
        prog_w = clamp(local_t / max(1.5, segs[0]["end"] - s0))
        for k in range(6):
            col = ICE_BRIGHT if k == 0 else ICE_BLUE
            img = _draw_aa_curve(img, plot_recap, ns, means[k], col, progress=0.2 + 0.8 * prog_w, width=2 if k else 3, alpha=recap_a * (0.95 if k == 0 else 0.42), soft_glow=(k == 0), spark_u=((local_t * 0.35 + k * 0.17) % 1.0) if k == 0 else None)

    # Phase 2 (01_02 - 01_04): 1,000 Fair Coins Matrix (40 x 25) with live probability wave shimmer
    hero_screen = (880.0, 420.0)
    if p2 > 0.01:
        cum_heads, phases, hero_idx, rows, cols = _coin_matrix_data()
        t_flip_start = segs[1]["start"]
        t_flip_end = segs[2]["start"] + 1.4
        flip_u = clamp((t - t_flip_start) / max(0.5, t_flip_end - t_flip_start))
        step_idx = min(9, int(flip_u * 9.99))

        gx0, gy0 = 128.0, 178.0
        dx, dy = 26.2, 26.8
        ov_c = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dc = ImageDraw.Draw(ov_c)

        dc.text((gx0, 118.0), f"1,000 枚公平硬币阵列  ·  第 {step_idx + 1} / 10 次抛掷", font=ck.get_font("sans_bold", 26), fill=(*SOFT_WHITE, int(238 * p2)), anchor="lm")

        # Continuous diagonal probability scan wave so coin grid always breathes organically
        scan_x = ((local_t * 11.0) % (cols + 14)) - 7.0
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                cx = gx0 + c * dx
                cy = gy0 + r * dy
                frac = cum_heads[idx, step_idx] / float(step_idx + 1)
                if idx == hero_idx:
                    hero_screen = (cx, cy)
                    if p3 > 0.01:
                        pulse = 0.5 + 0.5 * math.sin(local_t * 4.8)
                        rr1 = (24.0 + 12.0 * pulse) * p3
                        rr2 = (14.0 + 5.0 * pulse) * p3
                        dc.ellipse([cx - rr1, cy - rr1, cx + rr1, cy + rr1], outline=(*GOLD, int(145 * p3)), width=2)
                        dc.ellipse([cx - rr2, cy - rr2, cx + rr2, cy + rr2], fill=(*GOLD, int(82 * p3)), outline=(*GOLD_BRIGHT, int(245 * p3)), width=2)
                        rad = 8.4
                        dc.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(*GOLD_BRIGHT, int(255 * p2)))
                    else:
                        rad = 6.2
                        dc.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(*ICE_BRIGHT, int(235 * p2)))
                else:
                    dim_bg = lerp(1.0, 0.52, p3)
                    wave = math.exp(-0.5 * ((c - scan_x) / 3.2) ** 2) * 0.42
                    shimmer = 0.16 * math.sin(local_t * 2.6 + phases[idx])
                    boost = clamp(dim_bg + wave + shimmer, 0.30, 1.0)
                    rad = 4.6 + 1.8 * frac + 0.7 * wave
                    col_r = int(lerp(66, 146, clamp(frac + wave * 0.5)))
                    col_g = int(lerp(98, 214, clamp(frac + wave * 0.5)))
                    col_b = int(lerp(136, 250, clamp(frac + wave * 0.5)))
                    dc.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(col_r, col_g, col_b, int(218 * p2 * boost)))

        rx = 1235.0
        if p3 > 0.01:
            dc.line([(hero_screen[0] + 26, hero_screen[1]), (rx - 28, 300.0)], fill=(*GOLD, int(215 * p3)), width=2)
            dc.ellipse([rx - 32, 296.0, rx - 24, 304.0], fill=(*GOLD_BRIGHT, int(245 * p3)))

            dc.text((rx, 242.0), "角落里的“幸运儿”", font=ck.get_font("sans_bold", 28), fill=(*GOLD_BRIGHT, int(250 * p3)), anchor="lm")
            ck.draw_math_expr(
                dc, (rx, 312.0), r"10 / 10\text{ 正面} \;\Rightarrow\; \hat{R}_n = 0",
                size=40, fill=(*PURE_WHITE, int(252 * p3)), anchor="lm", color_map=MATH_COLORS,
            )
            ck.draw_math_expr(
                dc, (rx, 384.0), r"\text{真实错误率 } R = 0.50",
                size=34, fill=(*CORAL_BRIGHT, int(242 * p3)), anchor="lm", color_map=MATH_COLORS,
            )

        if p4 > 0.01:
            dc.line([(rx, 462.0), (rx + 510.0 * p4, 462.0)], fill=(*MUTED_AXIS, int(145 * p4)), width=2)
            dc.text((rx, 514.0), "经验风险最小化（ERM）专挑最低谷：", font=ck.get_font("sans_med", 24), fill=(*SOFT_WHITE, int(240 * p4)), anchor="lm")
            w_erm, _ = ck.draw_math_expr(
                dc, (rx, 608.0 + (1.0 - p4) * 12), r"\hat{f} = \argmin_{f \in \mathcal{F}} \hat{R}_n(f)",
                size=52, fill=(*PURE_WHITE, int(255 * p4)), anchor="lm", color_map=MATH_COLORS,
            )
            dc.line([(rx, 704.0), (rx + w_erm * p4, 704.0)], fill=(*CORAL_RED, int(235 * p4)), width=3)
            dc.text((rx, 746.0), "被挑中的模型已依赖样本，单点大数定律失效！", font=ck.get_font("sans_med", 22), fill=(*CORAL_BRIGHT, int(240 * p4)), anchor="lm")

        img.alpha_composite(ov_c)

    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("pull_out", zoom_amount=0.036))

    p_m = ease_out_cubic(smoothstep(0.20, 0.90, local_t))
    if p_m > 0.01:
        if p3 > 0.25:
            m_mood, m_look = "shocked", hero_screen
        elif p2 > 0.25:
            m_mood, m_look = "curious", (640.0, 480.0)
        else:
            m_mood, m_look = "happy", (960.0, 460.0)
        img = ck.draw_sigma_creature(
            img, pos=(1792.0, 885.0), scale=0.56, t=t, mood=m_mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=m_look, talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 2: Why Chebyshev Fails Machine Learning (Popoviciu 1/4 -> sqrt(M/4nδ))
# ---------------------------------------------------------------------------


def render_s2_chebyshev_fails(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "02_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "02_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "02_03", rise=0.80)
    p4 = ck.beat_progress(t, segs, "02_04", rise=0.85)

    # Left half Phase A (02_01 - 02_02): Live breathing Popoviciu [0, 1] Variance Cage
    cage_a = p1 * (1.0 - ease_in_out_cubic(p3))
    if cage_a > 0.01:
        plot_c = ck.PlotArea(135, 250, 825, 680, -0.15, 1.15, 0.0, 1.35)
        xs = np.linspace(0.0, 1.0, 260)
        # Continuous lively oscillation right from beat 02_01 (eliminates 37.1s-44.6s freeze!)
        osc = 0.5 + 0.5 * math.sin(local_t * 1.95 - 0.6)
        spread = clamp(lerp(0.14 + 0.46 * osc, 0.72 + 0.28 * osc, ease_in_out_cubic(p2)))
        s_w = lerp(0.18, 0.068, spread)
        y_mid = np.exp(-0.5 * ((xs - 0.5) / 0.17) ** 2) * (1.0 - spread * 0.88)
        y_end = 0.65 * (np.exp(-0.5 * ((xs - 0.05) / s_w) ** 2) + np.exp(-0.5 * ((xs - 0.95) / s_w) ** 2)) * (0.12 + 0.88 * spread)
        ys = y_mid + y_end
        img = ck.fill_curve_gradient(img, plot_c, xs, ys, ICE_BLUE, max_alpha=(0.32 + 0.22 * osc) * cage_a)
        img = _draw_minimal_axes(
            img, plot_c,
            xticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            xlabel_expr="Z", alpha=cage_a, show_y=False,
        )
        img = _draw_aa_curve(img, plot_c, xs, ys, ICE_BRIGHT, width=3, alpha=cage_a, soft_glow=True, spark_u=(local_t * 0.24) % 1.0)

        ov_c = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dc = ImageDraw.Draw(ov_c)
        x0_p, _ = plot_c.to_px(0.0, 0.0)
        xm_p, _ = plot_c.to_px(0.5, 0.0)
        x1_p, _ = plot_c.to_px(1.0, 0.0)
        dc.line([(x0_p, plot_c.y0), (x0_p, plot_c.y1)], fill=(*PURE_WHITE, int(215 * cage_a)), width=3)
        dc.line([(x1_p, plot_c.y0), (x1_p, plot_c.y1)], fill=(*PURE_WHITE, int(215 * cage_a)), width=3)
        _draw_dashed_v(dc, xm_p, plot_c.y0 + 20, plot_c.y1, (*GOLD, int(195 * cage_a)), width=2)
        by = plot_c.y0 + 38
        dc.line([(xm_p, by), (x1_p, by)], fill=(*GOLD_BRIGHT, int(235 * cage_a)), width=2)
        dc.line([(xm_p, by - 8), (xm_p, by + 8)], fill=(*GOLD_BRIGHT, int(235 * cage_a)), width=2)
        dc.line([(x1_p, by - 8), (x1_p, by + 8)], fill=(*GOLD_BRIGHT, int(235 * cage_a)), width=2)
        ck.draw_math_expr(dc, ((xm_p + x1_p) * 0.5, by - 36), r"|Z - \frac{1}{2}| \le \frac{1}{2}", size=28, fill=(*GOLD_BRIGHT, int(245 * cage_a)), anchor="mm")
        dc.text((480, 174), "有界损失笼子：Z ∈ [0, 1]", font=ck.get_font("sans_bold", 26), fill=(*SOFT_WHITE, int(235 * cage_a)), anchor="mm")
        img.alpha_composite(ov_c)

    # Left half Phase B (02_03 - 02_04): Linear Explosion Plot n ∝ M with live animated cursor + breathing area
    if p3 > 0.01:
        exp_a = ease_in_out_cubic(p3)
        plot_e = ck.PlotArea(160, 235, 810, 760, 0.0, 10.0, 0.0, 10.0)
        xs_m = np.linspace(0.0, 9.4, 200)
        ys_lin = xs_m * 1.02
        # Continuous animated scan cursor tracing the linear cost explosion
        cur_u = (local_t * 0.18) % 1.0
        cur_m = lerp(1.2, 9.1, cur_u)
        cur_n = cur_m * 1.02
        mask_cur = xs_m <= cur_m
        if mask_cur.sum() >= 2:
            img = ck.fill_curve_gradient(img, plot_e, xs_m[mask_cur], ys_lin[mask_cur], CORAL_RED, max_alpha=0.30 * exp_a)

        img = _draw_minimal_axes(
            img, plot_e,
            xticks=[(2.5, "10^2"), (5.0, "10^4"), (8.5, "10^6")],
            yticks=[(5.0, "10^4"), (9.0, "10^6")],
            xlabel_expr="M", ylabel_text="所需样本", ylabel_math="n", alpha=exp_a, show_y=True,
        )
        img = _draw_aa_curve(img, plot_e, xs_m, ys_lin, CORAL_RED, progress=0.25 + 0.75 * ease_out_cubic(max(p3, p4)), width=4, alpha=exp_a, soft_glow=True, spark_u=None)
        ov_e = Image.new("RGBA", img.size, (0, 0, 0, 0))
        de = ImageDraw.Draw(ov_e)
        cx_p, cy_p = plot_e.to_px(cur_m, cur_n)
        _draw_dashed_v(de, cx_p, cy_p, plot_e.y1, (*CORAL_BRIGHT, int(155 * exp_a)), width=2)
        _draw_dashed_h(de, plot_e.x0, cx_p, cy_p, (*CORAL_BRIGHT, int(155 * exp_a)), width=2)
        de.ellipse([cx_p - 12, cy_p - 12, cx_p + 12, cy_p + 12], fill=(*CORAL_RED, int(95 * exp_a)))
        de.ellipse([cx_p - 6, cy_p - 6, cx_p + 6, cy_p + 6], fill=(255, 255, 255, int(252 * exp_a)))
        ck.draw_math_expr(de, (485, 165), r"\text{切比雪夫样本代价：} n \propto M", size=34, fill=(*CORAL_BRIGHT, int(250 * exp_a)), anchor="mm", color_map=MATH_COLORS)
        if p4 > 0.01:
            de.text((445, 360), "百万模型 ⇒ 百万倍样本！", font=ck.get_font("sans_bold", 25), fill=(*CORAL_BRIGHT, int(248 * p4)), anchor="mm")
        img.alpha_composite(ov_e)

    # Right half: 4-step rigorous Chebyshev breakdown derivation (tall auto-sized brackets!)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    rx = 945.0
    lines = [
        (p2, 210.0, r"\text{Var}(Z) \le \mathbb{E}\left[\left(Z - \frac{1}{2}\right)^2\right] \le \frac{1}{4}", 37, "Popoviciu 方差上界（Z ∈ [0, 1]）", ""),
        (p2, 392.0, r"P(|\hat{R}_n(f) - R(f)| \ge \varepsilon) \le \frac{\sigma^2}{n\varepsilon^2} \le \frac{1}{4n\varepsilon^2}", 37, "代入上集的切比雪夫不等式", ""),
        (p3, 578.0, r"P(\sup_{f \in \mathcal{F}} |\hat{R}_n - R| \ge \varepsilon) \le \frac{M}{4n\varepsilon^2} = \delta", 38, "对 M 个模型直接求和并令其等于 δ", ""),
        (p4, 765.0, r"\varepsilon = \sqrt{\frac{M}{4n\delta}}", 52, "反解误差门槛 —— 线性 M 彻底失控！", ""),
    ]
    active_i = 3 if p4 > 0.2 else (2 if p3 > 0.2 else (1 if p2 > 0.45 else 0))
    _draw_derivation_stack(d, rx, lines, active_i, highlight_last_coral=True)
    img.alpha_composite(ov)

    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("push_in", zoom_amount=0.032))

    p_m = ease_out_cubic(smoothstep(0.18, 0.85, local_t))
    if p_m > 0.01:
        m_mood = "skeptical" if p4 > 0.25 else ("think" if p3 > 0.25 else "explain")
        m_look = (1180.0, 765.0) if p4 > 0.25 else ((480.0, 450.0) if p3 < 0.25 else (580.0, 360.0))
        img = ck.draw_sigma_creature(
            img, pos=(128.0, 145.0), scale=0.56, t=t, mood=m_mood,
            color=ck.SIGMA_BLUE, facing="right", look_at=m_look, talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 3: Chernoff Exponential Tilting + i.i.d. Sum-to-Product
# ---------------------------------------------------------------------------


def render_s3_chernoff(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "03_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "03_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "03_03", rise=0.80)
    p4 = ck.beat_progress(t, segs, "03_04", rise=0.85)

    # Left half: Quadratic (x^2) vs Exponential (e^{sx}) penalty wall — ZERO flat ceiling clip!
    plot = ck.PlotArea(145, 225, 825, 770, -1.2, 2.4, 0.0, 8.5)
    xs_sq = np.linspace(-1.2, 2.35, 300)
    ys_sq = xs_sq * xs_sq

    # Continuous dynamic tilting parameter s(t) flexing the exponential wall smoothly
    s_base = lerp(0.85, 1.32, ease_in_out_cubic(clamp((t - segs[1]["start"]) / max(1.0, dur * 0.45))))
    s_param = s_base + 0.18 * math.sin(local_t * 1.55)
    x_top_exp = min(2.35, math.log(8.42) / max(0.25, s_param))
    xs_exp = np.linspace(-1.2, x_top_exp, 320)
    ys_exp = np.exp(s_param * xs_exp)

    eps_x = 1.25
    # Active sweeping quadratic tail & moving threshold scan during 03_01 (eliminates 79.2s-83.2s freeze!)
    sq_tail_a = p1 * (1.0 - ease_in_out_cubic(p2))
    x_scan = lerp(0.10, 2.30, 0.5 + 0.5 * math.sin(local_t * 2.25 - 0.5))
    if sq_tail_a > 0.01:
        mask_sq_t = xs_sq >= x_scan
        if mask_sq_t.sum() >= 2:
            img = ck.fill_curve_gradient(img, plot, xs_sq[mask_sq_t], ys_sq[mask_sq_t], CORAL_RED, max_alpha=0.58 * sq_tail_a)
        mask_sq_l = (xs_sq >= -1.0) & (xs_sq <= x_scan)
        if mask_sq_l.sum() >= 2:
            img = ck.fill_curve_gradient(img, plot, xs_sq[mask_sq_l], ys_sq[mask_sq_l], ICE_BLUE, max_alpha=0.28 * sq_tail_a)

    mask_t = xs_exp >= eps_x
    if p3 > 0.01 and mask_t.sum() >= 2:
        breath_g = 0.34 + 0.14 * math.sin(local_t * 2.1)
        img = ck.fill_curve_gradient(img, plot, xs_exp[mask_t], ys_exp[mask_t], GOLD, max_alpha=breath_g * p3)

    img = _draw_minimal_axes(
        img, plot,
        xticks=[(0.0, "0"), (eps_x, r"n\varepsilon")],
        xlabel_expr=r"\Delta", ylabel_text="尾部惩罚", alpha=p1, show_y=True,
    )
    img = _draw_aa_curve(img, plot, xs_sq, ys_sq, MUTED_AXIS, progress=p1, width=3, alpha=0.85 * p1, soft_glow=False, spark_u=((local_t * 0.32) % 1.0) if p2 < 0.35 else None, dashed=True)
    if p2 > 0.01:
        spark = (local_t * 0.26) % 1.0
        img = _draw_aa_curve(img, plot, xs_exp, ys_exp, ICE_BLUE, progress=ease_out_cubic(p2), width=4, alpha=p2, soft_glow=True, spark_u=spark)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    y_at_eps = min(8.2, math.exp(s_param * eps_x))
    xe, ye = plot.to_px(eps_x, y_at_eps)
    _draw_dashed_v(d, xe, ye, plot.y1, (*GOLD, int(215 * max(p2, p3))), width=2)
    if p2 > 0.01:
        d.ellipse([xe - 6, ye - 6, xe + 6, ye + 6], fill=(*GOLD_BRIGHT, int(250 * p2)))
        ck.draw_math_expr(d, (xe - 92, ye - 22), r"e^{sn\varepsilon}", size=30, fill=(*GOLD_BRIGHT, int(248 * p2)), anchor="mm", color_map=MATH_COLORS)
    # Place x^2 label cleanly BELOW the dashed parabola (zero curve intersection!)
    ck.draw_math_expr(d, plot.to_px(1.88, 1.35), r"x^2 \text{ (切比雪夫)}", size=24, fill=(*MUTED_AXIS, int(232 * p1)), anchor="mm")
    if p2 > 0.01:
        ck.draw_math_expr(d, (465, 162), r"\text{切尔诺夫指数升维：} e^{s x} \gg x^2", size=34, fill=(*ICE_BRIGHT, int(248 * p2)), anchor="mm", color_map=MATH_COLORS)

    # Right half: 4-step Chernoff derivation
    rx = 940.0
    lines = [
        (p1, 205.0, r"P(\hat{R}_n - R \ge \varepsilon) = P(\sum_{i=1}^n (Z_i - \mu) \ge n\varepsilon)", 34, "展开样本均值偏差", ""),
        (p2, 392.0, r"= P(e^{s\sum (Z_i - \mu)} \ge e^{sn\varepsilon}) \quad (s > 0)", 36, "两边同套严格递增的指数函数", ""),
        (p3, 578.0, r"\le e^{-sn\varepsilon} \cdot \mathbb{E}[e^{s\sum (Z_i - \mu)}]", 40, "对非负变量直接套用马尔可夫不等式", ""),
        (p4, 765.0, r"= e^{-sn\varepsilon} \cdot (\mathbb{E}[e^{s(Z - \mu)}])^n", 44, "独立同分布：指数求和拆成期望连乘！", ""),
    ]
    active_i = 3 if p4 > 0.2 else (2 if p3 > 0.2 else (1 if p2 > 0.2 else 0))
    _draw_derivation_stack(d, rx, lines, active_i, highlight_last_gold=True)
    img.alpha_composite(ov)

    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("drift_right", zoom_amount=0.032))

    p_m = ease_out_cubic(smoothstep(0.18, 0.85, local_t))
    if p_m > 0.01:
        m_mood = "eureka" if p4 > 0.35 else ("think" if p3 > 0.2 else ("curious" if p2 > 0.2 else "explain"))
        m_look = (1280.0, lines[active_i][1])
        img = ck.draw_sigma_creature(
            img, pos=(1775.0, 868.0), scale=0.60, t=t, mood=m_mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=m_look, talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 4: Complete Calculus Proof of Hoeffding's Lemma + Parabola Minimization
# ---------------------------------------------------------------------------


def render_s4_hoeffding_proof(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "04_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "04_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "04_03", rise=0.80)
    p4 = ck.beat_progress(t, segs, "04_04", rise=0.85)
    p5 = ck.beat_progress(t, segs, "04_05", rise=0.85)
    p6 = ck.beat_progress(t, segs, "04_06", rise=0.85)

    # Top-Left: Live Continuously Sweeping Tilted Distribution Q_s Trapped Inside [0, 1]
    plot_q = ck.PlotArea(135, 185, 830, 455, -0.10, 1.10, 0.0, 3.3)
    zs = np.linspace(0.0, 1.0, 240)
    base_p = 0.55 * np.exp(-0.5 * ((zs - 0.28) / 0.14) ** 2) + 0.45 * np.exp(-0.5 * ((zs - 0.72) / 0.14) ** 2)
    base_p /= np.trapezoid(base_p, zs)

    # Continuously sweep tilting strength s(t) so Q_s sloshes dynamically inside [0, 1] cage
    tilt_gate = ease_in_out_cubic(clamp((t - segs[0]["start"]) / 3.5))
    s_tilt = tilt_gate * (1.85 + 1.75 * math.sin(local_t * 1.15 - 0.9))
    q_s = base_p * np.exp(s_tilt * zs)
    q_s /= np.trapezoid(q_s, zs)
    mean_q = float(np.trapezoid(zs * q_s, zs))
    var_q = float(np.trapezoid(((zs - mean_q) ** 2) * q_s, zs))

    img = ck.fill_curve_gradient(img, plot_q, zs, q_s, GOLD if s_tilt > 0.6 else ICE_BLUE, max_alpha=0.45 * p1)
    img = _draw_minimal_axes(img, plot_q, xticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")], alpha=p1, show_y=False)
    img = _draw_aa_curve(img, plot_q, zs, base_p, MUTED_AXIS, width=2, alpha=0.65 * p1, soft_glow=False, dashed=True)
    img = _draw_aa_curve(img, plot_q, zs, q_s, GOLD_BRIGHT if s_tilt > 0.6 else ICE_BRIGHT, width=3, alpha=p1, soft_glow=True, spark_u=(local_t * 0.22) % 1.0)

    ov_q = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dq = ImageDraw.Draw(ov_q)
    x0_c, _ = plot_q.to_px(0.0, 0.0)
    x1_c, _ = plot_q.to_px(1.0, 0.0)
    dq.line([(x0_c, plot_q.y0), (x0_c, plot_q.y1)], fill=(*PURE_WHITE, int(220 * p1)), width=3)
    dq.line([(x1_c, plot_q.y0), (x1_c, plot_q.y1)], fill=(*PURE_WHITE, int(220 * p1)), width=3)
    # Proper math subscript Q_s (zero raw underscore!)
    ck.draw_math_expr(dq, (135, 130), r"\text{Wassily Hoeffding (1963) · 倾斜分布 } Q_s", size=26, fill=(*SOFT_WHITE, int(240 * p1)), anchor="lm", color_map=MATH_COLORS)
    ck.draw_math_expr(
        dq, (485, 206), rf"\text{{Var}}_{{Q_s}}(Z) = {var_q:.2f} \le 0.25",
        size=28, fill=(*(GOLD_BRIGHT if p4 > 0.2 else ICE_BRIGHT), int(245 * max(p3, p1 * 0.65))), anchor="mm", color_map=MATH_COLORS,
    )
    img.alpha_composite(ov_q)

    # Bottom-Left: Parabola Minimization g(s) = s²/8 − sε (clean non-overlapping g'(s*)=0!)
    if p5 > 0.01:
        plot_p = ck.PlotArea(145, 575, 830, 845, 0.0, 4.4, -0.75, 0.35)
        eps_demo = 0.50
        ss = np.linspace(0.0, 4.2, 240)
        gs = (ss * ss) / 8.0 - ss * eps_demo
        img = _draw_minimal_axes(
            img, plot_p,
            xticks=[(2.0, r"4\varepsilon"), (4.0, r"8\varepsilon")],
            yticks=[(-0.5, r"-2\varepsilon^2")],
            xlabel_expr="s", ylabel_math="g(s)", alpha=p5, show_y=True,
        )
        img = _draw_aa_curve(img, plot_p, ss, gs, ICE_BLUE, progress=ease_out_cubic(p5), width=3, alpha=p5, soft_glow=True, spark_u=None)

        ov_p = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dp = ImageDraw.Draw(ov_p)
        _, y_zero = plot_p.to_px(0.0, 0.0)
        _draw_dashed_h(dp, plot_p.x0, plot_p.x1, y_zero, (*MUTED_AXIS, int(130 * p5)), width=1)
        # Smooth slide to minimum s* = 4ε with tiny gentle breathing rock before settling
        rock = 0.14 * math.sin(local_t * 3.0) * (1.0 - ease_in_out_cubic(p6))
        s_cur = lerp(0.55, 2.0, ease_in_out_cubic(p6)) + rock
        g_cur = (s_cur * s_cur) / 8.0 - s_cur * eps_demo
        slope = s_cur / 4.0 - eps_demo
        bx, by = plot_p.to_px(s_cur, g_cur)
        tx0, ty0 = plot_p.to_px(s_cur - 0.85, g_cur - 0.85 * slope)
        tx1, ty1 = plot_p.to_px(s_cur + 0.85, g_cur + 0.85 * slope)
        dp.line([(tx0, ty0), (tx1, ty1)], fill=(*GOLD, int(230 * p5)), width=3)
        pulse_r = 8.0 + 2.2 * math.sin(local_t * 4.5)
        dp.ellipse([bx - pulse_r * 1.8, by - pulse_r * 1.8, bx + pulse_r * 1.8, by + pulse_r * 1.8], fill=(*GOLD, int(55 * p5)))
        dp.ellipse([bx - 8, by - 8, bx + 8, by + 8], fill=(*GOLD_BRIGHT, int(255 * p5)))
        if p6 > 0.35:
            _draw_dashed_v(dp, bx, by, plot_p.y1, (*GOLD, int(195 * p6)), width=2)
            # Cleanly centered ABOVE the minimum dot in open pure-black interior of the parabola bowl!
            ck.draw_math_expr(dp, (bx, by - 48), r"g'(s^*) = 0", size=25, fill=(*GOLD_BRIGHT, int(248 * p6)), anchor="mm", color_map=MATH_COLORS)
        ck.draw_math_expr(dp, (495, 550), r"g(s) = \frac{s^2}{8} - s\varepsilon", size=30, fill=(*ICE_BRIGHT, int(245 * p5)), anchor="mm", color_map=MATH_COLORS)
        img.alpha_composite(ov_p)

    # Right half: Two-phase zero-leap calculus derivation with tall auto-sized parens & crisp subscripts
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    rx = 925.0
    phase_b = ease_in_out_cubic(p5)
    phase_a_fade = 1.0 - phase_b

    if phase_a_fade > 0.01:
        lines_a = [
            (p1 * phase_a_fade, 210.0, r"\psi(s) = \ln \mathbb{E}[e^{s(Z - \mu)}]", 40, "① 定义对数矩生成函数", ""),
            (p2 * phase_a_fade, 392.0, r"\psi(0) = 0, \quad \psi'(0) = \mathbb{E}[Z - \mu] = 0", 36, "② 零点函数值与一阶导数均为零", ""),
            (p3 * phase_a_fade, 575.0, r"\psi''(s) = \text{Var}_{Q_s}(Z)", 44, "③ 求二阶导：恰好等于倾斜分布", r"Q_s\text{ 的方差}"),
            (p4 * phase_a_fade, 755.0, r"Z \in [0, 1] \Rightarrow \psi''(s) \le \frac{1}{4}", 44, "④ 倾斜逃不出 [0, 1] 笼子，方差恒 ≤ 1/4", ""),
        ]
        act_a = 3 if p4 > 0.2 else (2 if p3 > 0.2 else (1 if p2 > 0.2 else 0))
        _draw_derivation_stack(d, rx, lines_a, act_a, highlight_last_gold=(p4 > 0.2))

    if phase_b > 0.01:
        lines_b = [
            (phase_b, 192.0, r"\psi(0) = \psi'(0) = 0, \quad \psi''(s) \le \frac{1}{4}", 32, "已证结论回顾", ""),
            (phase_b, 368.0, r"\psi(s) = \frac{1}{2}\psi''(\xi)s^2 \le \frac{s^2}{8} \Rightarrow \mathbb{E}[e^{s(Z-\mu)}] \le e^{s^2/8}", 34, "⑤ 二阶泰勒展开 · 霍夫丁引理证毕！", ""),
            (phase_b, 560.0, r"P(\hat{R}_n - R \ge \varepsilon) \le \exp\left(n\left(\frac{s^2}{8} - s\varepsilon\right)\right)", 37, "⑥ 代入切尔诺夫连乘，化作抛物线", ""),
            (p6 * phase_b, 762.0, r"P(|\hat{R}_n(f) - R(f)| \ge \varepsilon) \le 2 e^{-2n\varepsilon^2}", 44, "⑦ 令", r"s^* = 4\varepsilon\text{ 触底砸出 }-2\varepsilon^2\text{（合并下尾）}"),
        ]
        act_b = 3 if p6 > 0.2 else 2
        _draw_derivation_stack(d, rx, lines_b, act_b, highlight_last_gold=(p6 > 0.2))

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("push_in", zoom_amount=0.032))

    p_m = ease_out_cubic(smoothstep(0.18, 0.85, local_t))
    if p_m > 0.01:
        if p6 > 0.30:
            m_mood, m_look = "eureka", (1280.0, 762.0)
        elif p5 > 0.25:
            m_mood, m_look = "think", (480.0, 720.0)
        elif p3 > 0.25:
            m_mood, m_look = "curious", (480.0, 320.0)
        else:
            m_mood, m_look = "explain", (1240.0, 260.0)
        img = ck.draw_sigma_creature(
            img, pos=(1782.0, 872.0), scale=0.58, t=t, mood=m_mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=m_look, talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 5: Uniform LLN (Union Bound) + M -> ln M + ERM 3-Line Sandwich Proof
# ---------------------------------------------------------------------------


def render_s5_uniform_erm(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "05_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "05_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "05_03", rise=0.85)
    p4 = ck.beat_progress(t, segs, "05_04", rise=0.85)
    p5 = ck.beat_progress(t, segs, "05_05", rise=0.85)

    phase_erm = ease_in_out_cubic(p4)
    phase_ub = 1.0 - phase_erm

    # Left half Phase A (05_01 - 05_03): M stacked red tails with live scanning wave + M vs ln M (ZERO flat clip!)
    if phase_ub > 0.01:
        xs = np.linspace(-3.4, 3.4, 240)
        eps_u = 1.42
        mask_l, mask_r = xs <= -eps_u, xs >= eps_u
        for k in range(4):
            y_top = 180 + k * 90
            sub_plot = ck.PlotArea(145, y_top, 815, y_top + 74, -3.4, 3.4, 0.0, 1.15)
            ka = clamp((p1 * 1.4 - k * 0.14)) * phase_ub
            if ka <= 0.01:
                continue
            # Continuous lively shift & tail pulse showing independent error fluctuations across M models
            shift_k = 0.24 * math.sin(local_t * 1.9 + k * 1.45)
            ys_bell = np.exp(-0.5 * ((xs - shift_k) / 0.85) ** 2)
            tail_pulse = 0.62 + 0.26 * (0.5 + 0.5 * math.sin(local_t * 3.1 - k * 1.1))
            img = ck.fill_curve_gradient(img, sub_plot, xs[mask_l], ys_bell[mask_l], CORAL_RED, max_alpha=tail_pulse * ka)
            img = ck.fill_curve_gradient(img, sub_plot, xs[mask_r], ys_bell[mask_r], CORAL_RED, max_alpha=tail_pulse * ka)
            img = _draw_aa_curve(img, sub_plot, xs, ys_bell, ICE_BLUE, width=2, alpha=0.85 * ka, soft_glow=False)
            ov_k = Image.new("RGBA", img.size, (0, 0, 0, 0))
            dk = ImageDraw.Draw(ov_k)
            lbl_k = f"f_{k + 1}" if k < 3 else "f_M"
            ck.draw_math_expr(dk, (118, y_top + 52), lbl_k, size=24, fill=(*SOFT_WHITE, int(230 * ka)), anchor="rm", color_map=MATH_COLORS)
            img.alpha_composite(ov_k)

        # Bottom comparison curve: M vs ln M (domain trimmed cleanly at y_max -> ZERO flat plateau!)
        if p3 > 0.01:
            cmp_a = p3 * phase_ub
            plot_cmp = ck.PlotArea(160, 595, 815, 845, 1.0, 50.0, 0.0, 20.0)
            xm_cheb = np.linspace(1.0, 19.6 / 0.55, 160)
            y_cheb = xm_cheb * 0.55
            xm_hoef = np.linspace(1.0, 48.0, 200)
            y_hoef = 2.6 * np.log(xm_hoef + 1.0)

            img = _draw_minimal_axes(img, plot_cmp, xticks=[(10, "10"), (30, "10^4"), (46, "10^6")], xlabel_expr="M", alpha=cmp_a, show_y=True)
            img = _draw_aa_curve(img, plot_cmp, xm_cheb, y_cheb, CORAL_RED, progress=p3, width=3, alpha=0.82 * cmp_a, soft_glow=False, dashed=True)
            img = _draw_aa_curve(img, plot_cmp, xm_hoef, y_hoef, ICE_BRIGHT, progress=p3, width=4, alpha=cmp_a, soft_glow=True, spark_u=(local_t * 0.25) % 1.0)
            ov_cm = Image.new("RGBA", img.size, (0, 0, 0, 0))
            dcm = ImageDraw.Draw(ov_cm)
            # Labels cleanly offset into open black space (zero line collision!)
            ck.draw_math_expr(dcm, plot_cmp.to_px(13.5, 16.5), r"\text{切比雪夫 } \propto M", size=24, fill=(*CORAL_BRIGHT, int(242 * cmp_a)), anchor="mm", color_map=MATH_COLORS)
            ck.draw_math_expr(dcm, plot_cmp.to_px(34.0, 5.2), r"\text{霍夫丁 } \propto \ln M", size=26, fill=(*ICE_BRIGHT, int(250 * cmp_a)), anchor="mm", color_map=MATH_COLORS)
            img.alpha_composite(ov_cm)

    # Left half Phase B (05_04 - 05_05): Uniform ±ε Tube & ERM Sandwich Geometry
    # Wide separation between f* (~3.5) and f̂ (~6.8), x1=770 + xlabel_below -> 160px gutter before right column!
    if phase_erm > 0.01:
        plot_t = ck.PlotArea(145, 225, 770, 775, 0.0, 10.0, 0.0, 1.0)
        xf = np.linspace(0.4, 9.6, 260)
        r_true = 0.34 + 0.014 * ((xf - 3.6) ** 2)
        eps_band = 0.145
        r_hi = r_true + eps_band
        r_lo = r_true - eps_band
        # Live gentle resampling ripple inside the uniform ±ε tube while keeping global min near f̂ ≈ 6.7
        ripple = 0.025 * np.sin(xf * 1.9 + local_t * 2.2)
        r_emp = (
            r_true
            + 0.115 * np.exp(-0.5 * ((xf - 3.6) / 1.15) ** 2)
            - 0.128 * np.exp(-0.5 * ((xf - 6.7) / 1.10) ** 2)
            + 0.055 * np.sin((xf - 0.8) * 1.45)
            + ripple
        )
        r_emp = np.clip(r_emp, r_lo + 0.010, r_hi - 0.010)

        ov_tube = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dt = ImageDraw.Draw(ov_tube)
        px_hi, py_hi = plot_t.to_px_arr(xf, r_hi)
        px_lo, py_lo = plot_t.to_px_arr(xf, r_lo)
        poly = [(float(x), float(y)) for x, y in zip(px_hi, py_hi)] + [(float(x), float(y)) for x, y in zip(px_lo[::-1], py_lo[::-1])]
        dt.polygon(poly, fill=(ICE_BLUE[0], ICE_BLUE[1], ICE_BLUE[2], int((44 + 12 * math.sin(local_t * 2.4)) * phase_erm)))
        img.alpha_composite(ov_tube)

        img = _draw_minimal_axes(img, plot_t, xlabel_expr=r"f \in \mathcal{F}", xlabel_below=True, ylabel_text="风险", alpha=phase_erm, show_y=True)
        img = _draw_aa_curve(img, plot_t, xf, r_hi, ICE_BLUE, width=2, alpha=0.58 * phase_erm, soft_glow=False, dashed=True)
        img = _draw_aa_curve(img, plot_t, xf, r_lo, ICE_BLUE, width=2, alpha=0.58 * phase_erm, soft_glow=False, dashed=True)
        img = _draw_aa_curve(img, plot_t, xf, r_true, PURE_WHITE, width=3, alpha=phase_erm, soft_glow=True)
        img = _draw_aa_curve(img, plot_t, xf, r_emp, GOLD, width=3, alpha=phase_erm, soft_glow=True, spark_u=None)

        i_star = int(np.argmin(r_true))
        i_hat = int(np.argmin(r_emp))
        x_st, y_st_true, y_st_emp = float(xf[i_star]), float(r_true[i_star]), float(r_emp[i_star])
        x_ht, y_ht_true, y_ht_emp = float(xf[i_hat]), float(r_true[i_hat]), float(r_emp[i_hat])

        ov_pts = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dp = ImageDraw.Draw(ov_pts)
        p_st_t = plot_t.to_px(x_st, y_st_true)
        p_st_e = plot_t.to_px(x_st, y_st_emp)
        p_ht_t = plot_t.to_px(x_ht, y_ht_true)
        p_ht_e = plot_t.to_px(x_ht, y_ht_emp)

        _draw_dashed_v(dp, p_st_t[0], min(p_st_e[1], p_st_t[1]), plot_t.y1, (*ICE_BLUE, int(175 * phase_erm)), width=2)
        _draw_dashed_v(dp, p_ht_t[0], min(p_ht_t[1], p_ht_e[1]), plot_t.y1, (*GOLD, int(175 * phase_erm)), width=2)
        ck.draw_math_expr(dp, (p_st_t[0], plot_t.y1 + 30), "f^*", size=26, fill=(*PURE_WHITE, int(248 * phase_erm)), anchor="mm")
        ck.draw_math_expr(dp, (p_ht_t[0], plot_t.y1 + 30), r"\hat{f}", size=26, fill=(*GOLD_BRIGHT, int(248 * phase_erm)), anchor="mm")

        for pt, col in ((p_st_t, PURE_WHITE), (p_ht_e, GOLD_BRIGHT), (p_ht_t, CORAL_BRIGHT), (p_st_e, ICE_BRIGHT)):
            dp.ellipse([pt[0] - 6, pt[1] - 6, pt[0] + 6, pt[1] + 6], fill=(*col, int(252 * phase_erm)))

        if p5 > 0.15:
            # Draw vertical red bracket strictly ON f̂ connecting pink R(f̂) and gold R̂_n(f̂),
            # with a clean leader up into the wide-open upper tube space (zero curve overlap!)
            dp.line([(p_ht_t[0], p_ht_t[1] + 6), (p_ht_t[0], p_ht_e[1] - 6)], fill=(*CORAL_BRIGHT, int(248 * p5)), width=3)
            lx_e, ly_e = p_ht_t[0] - 26.0, p_ht_t[1] - 46.0
            dp.line([(p_ht_t[0], p_ht_t[1] - 6), (lx_e + 12.0, ly_e + 14.0)], fill=(*CORAL_BRIGHT, int(185 * p5)), width=2)
            ck.draw_math_expr(dp, (lx_e, ly_e), r"\le \varepsilon", size=25, fill=(*CORAL_BRIGHT, int(252 * p5)), anchor="mm", color_map=MATH_COLORS)

        ck.draw_math_expr(dp, (465, 165), r"\text{一致置信管道：} |R(f) - \hat{R}_n(f)| \le \varepsilon", size=31, fill=(*ICE_BRIGHT, int(248 * phase_erm)), anchor="mm", color_map=MATH_COLORS)
        ck.draw_math_expr(dp, plot_t.to_px(1.5, 0.72), r"R(f)", size=26, fill=(*PURE_WHITE, int(242 * phase_erm)), anchor="mm")
        ck.draw_math_expr(dp, plot_t.to_px(8.5, 0.85), r"\hat{R}_n(f)", size=26, fill=(*GOLD_BRIGHT, int(242 * phase_erm)), anchor="mm")
        img.alpha_composite(ov_pts)

    # Right half: Two-phase derivation (zero tofu f̂, generous gutter x=940!)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    rx = 940.0
    if phase_ub > 0.01:
        lines_u = [
            (p1 * phase_ub, 215.0, r"P(\sup_{f \in \mathcal{F}} |\hat{R}_n(f) - R(f)| \ge \varepsilon) = P(\bigcup_{j=1}^M E_j)", 34, "① 最大偏差超标 ⇔ 至少一个模型掉进红尾", ""),
            (p2 * phase_ub, 435.0, r"\le \sum_{j=1}^M P(E_j) \le 2 M e^{-2n\varepsilon^2} = \delta", 40, "② 布尔不等式求和 + 代入霍夫丁指数界", ""),
            (p3 * phase_ub, 685.0, r"\varepsilon = \sqrt{\frac{\ln M + \ln(2/\delta)}{2n}}", 50, "③ 取对数反解：线性 M 压成温和 ln M！", ""),
        ]
        act_u = 2 if p3 > 0.2 else (1 if p2 > 0.2 else 0)
        _draw_derivation_stack(d, rx, lines_u, act_u, highlight_last_gold=(p3 > 0.2))
        if p3 > 0.35:
            # Anchored "切比雪夫旧界" side comparison (clean caption + crisp strikethrough)
            cx_g, cy_g = 1605.0, 685.0
            ga = p3 * phase_ub * 0.85
            d.text((cx_g, cy_g - 74), "切比雪夫旧界", font=ck.get_font("sans_med", 20), fill=(*CORAL_BRIGHT, int(210 * ga)), anchor="mm")
            gw, _ = ck.draw_math_expr(d, (cx_g, cy_g), r"\sqrt{\frac{M}{4n\delta}}", size=38, fill=(*SOFT_WHITE, int(195 * ga)), anchor="mm", color_map=_dim_math_colors(int(195 * ga), False))
            d.line([(cx_g - gw * 0.56, cy_g + 26), (cx_g + gw * 0.56, cy_g - 26)], fill=(*CORAL_RED, int(240 * ga)), width=4)

    if phase_erm > 0.01:
        lines_e = [
            (phase_erm, 205.0, r"\forall f \in \mathcal{F}, \quad |R(f) - \hat{R}_n(f)| \le \varepsilon", 34, "在一致收敛成立（≥ 1 − δ）的条件下：", ""),
            (phase_erm, 385.0, r"R(\hat{f}) \le \hat{R}_n(\hat{f}) + \varepsilon", 44, "① 经验风险兜住真实风险", ""),
            (p5 * phase_erm, 560.0, r"\le \hat{R}_n(f^*) + \varepsilon", 44, "② 经验最优性：", r"\hat{f}\text{ 是训练集误差最低点}"),
            (p5 * phase_erm, 745.0, r"\le R(f^*) + 2\varepsilon", 52, "③ 再次放缩 · 离上帝视角最优不超 2ε！", ""),
        ]
        act_e = 3 if p5 > 0.45 else (2 if p5 > 0.12 else 1)
        _draw_derivation_stack(d, rx, lines_e, act_e, highlight_last_gold=(p5 > 0.35))

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("push_in", zoom_amount=0.032))

    p_m = ease_out_cubic(smoothstep(0.18, 0.85, local_t))
    if p_m > 0.01:
        m_mood = "happy" if p5 > 0.45 else ("eureka" if p3 > 0.35 and phase_erm < 0.3 else ("curious" if p4 > 0.1 else "explain"))
        m_look = (1260.0, 685.0) if phase_ub > 0.5 else (465.0, 510.0)
        img = ck.draw_sigma_creature(
            img, pos=(128.0, 126.0), scale=0.52, t=t, mood=m_mood,
            color=ck.SIGMA_BLUE, facing="right", look_at=m_look, talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 6: M = infinity — Ghost-Sample Symmetrization + 3-pt/4-pt XOR + Sauer-Shelah + VC Bound
# ---------------------------------------------------------------------------


def _draw_linear_shatter_panel(
    img: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    t: float,
    is_four_xor: bool,
    alpha: float,
) -> Image.Image:
    if alpha <= 0.01:
        return img
    box = int(radius * 2.5)
    hi = Image.new("RGBA", (box * 2, box * 2), (0, 0, 0, 0))
    dh = ImageDraw.Draw(hi)
    mcx, mcy = float(box), float(box)
    r2 = radius * 2.0

    if not is_four_xor:
        angles = [-math.pi / 2, math.pi / 6, 5 * math.pi / 6]
        pts = [(mcx + math.cos(a) * r2 * 0.62, mcy + math.sin(a) * r2 * 0.62) for a in angles]
        pattern_idx = int((t * 1.15) % 8)
        labels = [(pattern_idx >> i) & 1 for i in range(3)]
        ones = [pts[i] for i in range(3) if labels[i] == 1]
        zeros = [pts[i] for i in range(3) if labels[i] == 0]
        if len(ones) == 0 or len(zeros) == 0:
            mx, my = mcx, mcy - r2 * 0.88
            ang = 0.08 * math.sin(t * 2.2)
        else:
            c1 = (sum(p[0] for p in ones) / len(ones), sum(p[1] for p in ones) / len(ones))
            c0 = (sum(p[0] for p in zeros) / len(zeros), sum(p[1] for p in zeros) / len(zeros))
            mx, my = 0.5 * (c1[0] + c0[0]), 0.5 * (c1[1] + c0[1])
            ang = math.atan2(c1[1] - c0[1], c1[0] - c0[0]) + math.pi / 2.0
        L = r2 * 0.96
        lx0, ly0 = mx - math.cos(ang) * L, my - math.sin(ang) * L
        lx1, ly1 = mx + math.cos(ang) * L, my + math.sin(ang) * L
        dh.line([(lx0, ly0), (lx1, ly1)], fill=(*ICE_BRIGHT, int(245 * alpha)), width=6)
        for (px, py), lab in zip(pts, labels):
            col = ICE_BLUE if lab == 1 else CORAL_RED
            dh.ellipse([px - 20, py - 20, px + 20, py + 20], fill=(*col, int(252 * alpha)), outline=(255, 255, 255, int(230 * alpha)), width=4)
    else:
        off = r2 * 0.52
        pts = [(mcx - off, mcy - off), (mcx + off, mcy - off), (mcx + off, mcy + off), (mcx - off, mcy + off)]
        labels = [1, 0, 1, 0]
        ang = t * 1.25 + 0.20 * math.sin(t * 7.2)
        L = r2 * 0.98
        lx0, ly0 = mcx - math.cos(ang) * L, mcy - math.sin(ang) * L
        lx1, ly1 = mcx + math.cos(ang) * L, mcy + math.sin(ang) * L
        dh.line([(lx0, ly0), (lx1, ly1)], fill=(*CORAL_RED, int(238 * alpha)), width=6)
        for (px, py), lab in zip(pts, labels):
            col = ICE_BLUE if lab == 1 else CORAL_RED
            dh.ellipse([px - 20, py - 20, px + 20, py + 20], fill=(*col, int(252 * alpha)), outline=(255, 255, 255, int(230 * alpha)), width=4)

    lo = hi.resize((box, box), Image.Resampling.LANCZOS)
    img.alpha_composite(lo, dest=(int(cx - box * 0.5), int(cy - box * 0.5)))
    return img


def render_s6_vc_symmetrization(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "06_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "06_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "06_03", rise=0.80)
    p4 = ck.beat_progress(t, segs, "06_04", rise=0.80)
    p5 = ck.beat_progress(t, segs, "06_05", rise=0.85)
    p6 = ck.beat_progress(t, segs, "06_06", rise=0.85)

    phase_vc = ease_in_out_cubic(p5)
    phase_sym = 1.0 - phase_vc

    # Left half Phase A (06_01 - 06_04): Infinite lines -> Ghost Sample S & S' (2n points)
    if phase_sym > 0.01:
        pts_s, pts_sp = _ghost_points()
        cx0, cy0, scale_p = 475.0, 500.0, 265.0
        ov_g = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dg = ImageDraw.Draw(ov_g)

        if p2 > 0.01:
            dg.text((475, 130), "V. N. Vapnik & A. Y. Chervonenkis · Moscow 1971", font=ck.get_font("serif_heavy", 26), fill=(*GOLD_BRIGHT, int(235 * p2 * phase_sym)), anchor="mm")
        else:
            ck.draw_math_expr(dg, (475, 136), r"M = \infty \;\Rightarrow\; \ln M = \infty \text{ ?}", size=38, fill=(*CORAL_BRIGHT, int(245 * p1 * phase_sym)), anchor="mm", color_map=MATH_COLORS)

        n_fan = 14 if p4 < 0.2 else 6
        for k in range(n_fan):
            ang = k * (math.pi / n_fan) + local_t * 0.34
            L = 305.0
            a_l = int((95 if p4 < 0.2 else 55) * p1 * phase_sym)
            dg.line([(cx0 - math.cos(ang) * L, cy0 - math.sin(ang) * L), (cx0 + math.cos(ang) * L, cy0 + math.sin(ang) * L)], fill=(*MUTED_AXIS, a_l), width=2)

        ang_act = 0.55 + local_t * 0.58
        nx, ny = -math.sin(ang_act), math.cos(ang_act)
        L = 315.0
        dg.line([(cx0 - math.cos(ang_act) * L, cy0 - math.sin(ang_act) * L), (cx0 + math.cos(ang_act) * L, cy0 + math.sin(ang_act) * L)], fill=(*ICE_BRIGHT, int(248 * p1 * phase_sym)), width=4)

        for px_n, py_n in pts_s:
            px, py = cx0 + px_n * scale_p, cy0 + py_n * scale_p
            side = (px_n * nx + py_n * ny) >= 0
            col = ICE_BLUE if side else CORAL_RED
            dg.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(*col, int(245 * p1 * phase_sym)), outline=(255, 255, 255, int(205 * p1 * phase_sym)), width=2)

        if p3 > 0.01:
            ga = p3 * phase_sym
            for px_n, py_n in pts_sp:
                px, py = cx0 + px_n * scale_p, cy0 + py_n * scale_p
                side_g = (px_n * nx + py_n * ny) >= 0
                fill_g = GOLD if side_g else CORAL_BRIGHT
                dg.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(*fill_g, int(72 * ga)), outline=(*GOLD_BRIGHT, int(242 * ga)), width=2)
            dg.text((275, 818), "● 真实样本 S (n 点)", font=ck.get_font("sans_med", 22), fill=(*ICE_BRIGHT, int(235 * ga)), anchor="mm")
            dg.text((665, 818), "○ 幽灵样本 S' (n 点)", font=ck.get_font("sans_med", 22), fill=(*GOLD_BRIGHT, int(235 * ga)), anchor="mm")

        img.alpha_composite(ov_g)

    # Left half Phase B (06_05 - 06_06): 3-pt Shatter vs 4-pt XOR (ZERO tofu!) + Sauer-Shelah curve
    if phase_vc > 0.01:
        img = _draw_linear_shatter_panel(img, 295.0, 295.0, 118.0, local_t, is_four_xor=False, alpha=phase_vc)
        img = _draw_linear_shatter_panel(img, 675.0, 295.0, 118.0, local_t, is_four_xor=True, alpha=phase_vc)
        ov_sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dsh = ImageDraw.Draw(ov_sh)
        dsh.text((295, 142), "3 点全打散 · 8/8 全部可分", font=ck.get_font("sans_bold", 23), fill=(*ICE_BRIGHT, int(248 * phase_vc)), anchor="mm")
        dsh.text((675, 142), "4 点异或死局 · 14 < 16 无解", font=ck.get_font("sans_bold", 23), fill=(*CORAL_BRIGHT, int(248 * phase_vc)), anchor="mm")
        ck.draw_math_expr(dsh, (485, 456), r"\text{2D 直线 } d_{\text{VC}} = 3", size=28, fill=(*GOLD_BRIGHT, int(245 * phase_vc)), anchor="mm", color_map=MATH_COLORS)
        img.alpha_composite(ov_sh)

        if p6 > 0.01:
            plot_ss = ck.PlotArea(160, 560, 815, 845, 1.0, 8.6, 0.0, 165.0)
            xn_poly = np.linspace(1.0, 8.2, 160)
            y_poly = 1.0 + xn_poly + 0.5 * xn_poly * (xn_poly - 1.0) + (xn_poly * (xn_poly - 1.0) * (xn_poly - 2.0)) / 6.0
            # Trim 2^n cleanly at y=160 (ZERO flat ceiling clip!)
            xn_exp = np.linspace(1.0, math.log2(160.0), 140)
            y_exp2 = np.power(2.0, xn_exp)

            breath_s = 0.24 + 0.08 * math.sin(local_t * 2.3)
            img = ck.fill_curve_gradient(img, plot_ss, xn_poly, y_poly, ICE_BLUE, max_alpha=breath_s * p6)
            img = _draw_minimal_axes(img, plot_ss, xticks=[(3.0, "d=3"), (6.0, "6"), (8.0, "8")], xlabel_expr="n", ylabel_math=r"\Pi_{\mathcal{F}}(n)", alpha=p6, show_y=True)
            img = _draw_aa_curve(img, plot_ss, xn_exp, y_exp2, CORAL_RED, progress=p6, width=3, alpha=0.84 * p6, soft_glow=False, dashed=True)
            img = _draw_aa_curve(img, plot_ss, xn_poly, y_poly, ICE_BRIGHT, progress=p6, width=4, alpha=p6, soft_glow=True, spark_u=(local_t * 0.24) % 1.0)
            ov_ss = Image.new("RGBA", img.size, (0, 0, 0, 0))
            dss = ImageDraw.Draw(ov_ss)
            xd, _ = plot_ss.to_px(3.0, 0.0)
            _draw_dashed_v(dss, xd, plot_ss.y0 + 20, plot_ss.y1, (*GOLD, int(175 * p6)), width=2)
            # Verified pixel-clear placements: 2^n in upper-left open air; ≤ (en/d)^d cleanly inside wide bottom-right triangle (>= 40px below cyan curve!)
            ck.draw_math_expr(dss, plot_ss.to_px(5.1, 134.0), r"2^n", size=28, fill=(*CORAL_BRIGHT, int(245 * p6)), anchor="mm")
            ck.draw_math_expr(dss, plot_ss.to_px(7.55, 25.0), r"\le \left(\frac{en}{d}\right)^d", size=24, fill=(*ICE_BRIGHT, int(250 * p6)), anchor="mm", color_map=MATH_COLORS)
            img.alpha_composite(ov_ss)

    # Right half: Two-phase rigorous VC proof (tall parens + clean math note + thin spaces!)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    rx = 925.0
    if phase_sym > 0.01:
        lines_s = [
            (p1 * phase_sym, 215.0, r"|\mathcal{F}| = \infty \;\Rightarrow\; \ln M = \infty", 40, "困境：平面直线有无穷多条", ""),
            (p3 * phase_sym, 430.0, r"P(\sup_{f} |\hat{R}_n - R| \ge \varepsilon) \le 2 P(\sup_{f} |\hat{R}_n - \hat{R}'_n| \ge \frac{\varepsilon}{2})", 33, "第一杀 · 幽灵样本对称化引理（S 与 S'）", ""),
            (p4 * phase_sym, 675.0, r"\le 4 \Pi_{\mathcal{F}}(2n) \, e^{-n\varepsilon^2/8}", 46, "固定 2n 个点：无穷直线坍缩为有限等价类", r"\Pi_{\mathcal{F}}(2n)"),
        ]
        act_s = 2 if p4 > 0.2 else (1 if p3 > 0.2 else 0)
        _draw_derivation_stack(d, rx, lines_s, act_s, highlight_last_gold=(p4 > 0.2))

    if phase_vc > 0.01:
        lines_v = [
            (phase_vc, 212.0, r"\Pi_{\mathcal{F}}(2n) \le \sum_{i=0}^{d} \binom{2n}{i} \le \left(\frac{2en}{d}\right)^d", 39, "第二杀 · Sauer-Shelah 引理（指数坍缩为多项式）", ""),
            (p6 * phase_vc, 492.0, r"R(\hat{f}) \le \hat{R}_n(\hat{f}) + \sqrt{\frac{8\left(d\,\ln\frac{2en}{d} + \ln\frac{4}{\delta}\right)}{n}}", 40, "反解", r"4\Pi_{\mathcal{F}}(2n)e^{-n\varepsilon^2/8}=\delta\text{ · VC 泛化界诞生！}"),
            (p6 * phase_vc, 762.0, r"\lim_{n \to \infty} \frac{d\,\ln n}{n} = 0", 48, "只要 VC 维有限，无穷模型族的大数定律彻底得救", ""),
        ]
        act_v = 2 if p6 > 0.55 else (1 if p6 > 0.12 else 0)
        _draw_derivation_stack(d, rx, lines_v, act_v, highlight_last_gold=(p6 > 0.3))

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("push_in", zoom_amount=0.032))

    p_m = ease_out_cubic(smoothstep(0.18, 0.85, local_t))
    if p_m > 0.01:
        m_mood = "eureka" if p6 > 0.35 else ("curious" if p5 > 0.15 else ("think" if p3 > 0.15 else "explain"))
        m_look = (675.0, 295.0) if (p5 > 0.15 and p6 < 0.35) else (1280.0, 500.0)
        img = ck.draw_sigma_creature(
            img, pos=(1782.0, 872.0), scale=0.58, t=t, mood=m_mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=m_look, talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 7: Modern AI & LLMs — Hold-out Test Set (M=1) vs Benchmark Overfitting
# ---------------------------------------------------------------------------


def render_s7_ai_llm(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "07_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "07_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "07_03", rise=0.85)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Left half: Hold-out Test Set Gate collapsing M -> 1 with live flowing data sparks
    d.text((485, 138), "独立测试集的数学本质", font=ck.get_font("serif_heavy", 34), fill=(*ICE_BRIGHT, int(250 * p1)), anchor="mm")
    gate_x = 535.0
    for k in range(11):
        y_start = 265 + k * 34
        col = GOLD_BRIGHT if k == 5 else MUTED_AXIS
        a_tr = int((235 if k == 5 else 118) * p1)
        pts = []
        for s_i in range(25):
            u = s_i / 24.0
            px = lerp(155.0, gate_x, u)
            py = lerp(y_start, 435.0, ease_in_out_cubic(u)) + (0 if k == 5 else math.sin(u * math.pi * 2 + k + local_t * 2.6) * 9.0)
            pts.append((px, py))
        d.line(pts, fill=(*col, a_tr), width=3 if k == 5 else 2)
        # Animated photon bead streaming along each training trajectory
        su = (local_t * 0.42 + k * 0.13) % 1.0
        bi = min(24, int(su * 24))
        bx, by = pts[bi]
        br = 5.0 if k == 5 else 3.2
        d.ellipse([bx - br, by - br, bx + br, by + br], fill=(*(GOLD_BRIGHT if k == 5 else ICE_BLUE), int(235 * p1)))

    # Pulsing Ice-Blue Hold-out Gate
    gate_w = 5 + int(2 * (0.5 + 0.5 * math.sin(local_t * 3.8)))
    d.line([(gate_x, 235), (gate_x, 635)], fill=(*ICE_BLUE, int(242 * p1)), width=gate_w)
    d.text((gate_x, 206), "独立测试集闸门", font=ck.get_font("sans_bold", 22), fill=(*ICE_BRIGHT, int(242 * p1)), anchor="mm")
    d.text((295, 224), "训练阶段：M 个模型狂搜", font=ck.get_font("sans_med", 22), fill=(*SOFT_WHITE, int(220 * p1)), anchor="mm")

    if p2 > 0.01:
        ex1 = lerp(gate_x, 865.0, ease_out_cubic(p2))
        d.line([(gate_x, 435), (ex1, 435)], fill=(*GOLD_BRIGHT, int(252 * p2)), width=4)
        # Traveling signal pulse along locked test trajectory
        px_sig = lerp(gate_x + 12, ex1, (local_t * 0.55) % 1.0)
        d.ellipse([px_sig - 9, 426, px_sig + 9, 444], fill=(*GOLD, int(110 * p2)))
        d.ellipse([ex1 - 7, 428, ex1 + 7, 442], fill=(*GOLD_BRIGHT, int(255 * p2)))
        ck.draw_math_expr(d, (710, 385), r"\hat{f}\text{ (锁死)}", size=28, fill=(*GOLD_BRIGHT, int(248 * p2)), anchor="mm")
        ck.draw_math_expr(
            d, (485, 705), r"M = 1 \;\Rightarrow\; \ln M = 0",
            size=42, fill=(*ICE_BRIGHT, int(252 * p2)), anchor="mm", color_map=MATH_COLORS,
        )
        ck.draw_math_expr(
            d, (485, 782), r"P(|\hat{R}_{\text{test}} - R| \ge \varepsilon) \le 2 e^{-2n\varepsilon^2}",
            size=34, fill=(*PURE_WHITE, int(245 * p2)), anchor="mm", color_map=MATH_COLORS,
        )

    d.line([(960, 155), (960, 825)], fill=(*MUTED_AXIS, int(75 * p3)), width=2)

    # Right half (07_03): Public Benchmark Overfitting / Data Contamination (clean label clearance!)
    if p3 > 0.01:
        d.text((1415, 138), "反复刷榜 / 数据污染：测试集失效", font=ck.get_font("serif_heavy", 32), fill=(*CORAL_BRIGHT, int(250 * p3)), anchor="mm")
        img.alpha_composite(ov)
        plot_b = ck.PlotArea(1060, 255, 1745, 705, 0.0, 10.0, 50.0, 102.0)
        xt = np.linspace(0.0, 9.8, 220)
        y_bench = 64.0 + 32.0 * (1.0 - np.exp(-xt * 0.42))
        y_real = 64.0 + 13.0 * (1.0 - np.exp(-xt * 0.65)) - 0.55 * np.maximum(0.0, xt - 3.5)

        img = _draw_minimal_axes(
            img, plot_b,
            xticks=[(2.0, "10"), (5.5, "10^3"), (9.0, "10^5")],
            yticks=[(60.0, "60%"), (80.0, "80%"), (98.0, "98%")],
            xlabel_expr="M", ylabel_text="准确率", alpha=p3, show_y=True,
        )
        prog_b = ease_out_cubic(p3)
        img = _draw_aa_curve(img, plot_b, xt, y_bench, GOLD, progress=prog_b, width=4, alpha=p3, soft_glow=True, spark_u=(local_t * 0.28) % 1.0)
        img = _draw_aa_curve(img, plot_b, xt, y_real, CORAL_RED, progress=prog_b, width=4, alpha=p3, soft_glow=True, spark_u=((local_t * 0.28) + 0.5) % 1.0)

        ov2 = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d2 = ImageDraw.Draw(ov2)
        p_top = plot_b.to_px(8.2, float(y_bench[182]))
        p_bot = plot_b.to_px(8.2, float(y_real[182]))
        _draw_dashed_v(d2, p_top[0], p_top[1] + 8, p_bot[1] - 8, (*CORAL_BRIGHT, int(220 * p3)), width=2)
        d2.text((p_top[0] - 110, 0.5 * (p_top[1] + p_bot[1])), "过拟合假高分", font=ck.get_font("sans_bold", 24), fill=(*CORAL_BRIGHT, int(248 * p3)), anchor="mm")
        # Cleanly positioned ABOVE the gold curve (y=102.5 -> open pure black space!)
        d2.text(plot_b.to_px(5.2, 102.5), "公开榜单分（已被 M 污染）", font=ck.get_font("sans_med", 22), fill=(*GOLD_BRIGHT, int(245 * p3)), anchor="mm")
        d2.text(plot_b.to_px(6.0, 64.5), "真实未见题泛化能力", font=ck.get_font("sans_med", 22), fill=(*CORAL_BRIGHT, int(245 * p3)), anchor="mm")
        ck.draw_math_expr(d2, (1415, 792), r"\text{测试集退化为 } \sup_{f \in \mathcal{F}} |\hat{R}_n - R|", size=32, fill=(*CORAL_BRIGHT, int(245 * p3)), anchor="mm", color_map=MATH_COLORS)
        img.alpha_composite(ov2)
    else:
        img.alpha_composite(ov)

    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("breathe", zoom_amount=0.028))

    p_m = ease_out_cubic(smoothstep(0.18, 0.85, local_t))
    if p_m > 0.01:
        m_mood = "skeptical" if p3 > 0.30 else ("happy" if p2 > 0.30 else "explain")
        m_look = (1420.0, 450.0) if p3 > 0.30 else (535.0, 435.0)
        img = ck.draw_sigma_creature(
            img, pos=(960.0, 868.0), scale=0.58, t=t, mood=m_mood,
            color=ck.SIGMA_BLUE, facing="right" if p3 > 0.30 else "left", look_at=m_look, talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 8: Biostatistics Home Turf — Simon et al. (2003, JNCI) 20 x 6,000 Noise Genes
# ---------------------------------------------------------------------------


def render_s8_biostats(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    p1 = ck.beat_progress(t, segs, "08_01", rise=0.75)
    p2 = ck.beat_progress(t, segs, "08_02", rise=0.80)
    p3 = ck.beat_progress(t, segs, "08_03", rise=0.85)
    p4 = ck.beat_progress(t, segs, "08_04", rise=0.85)

    mat, lucky_rows = _gene_noise_matrix()
    n_genes_buf, n_pat = mat.shape
    mx0, my0 = 155, 215
    cell_w, cell_h = 30, 14
    vis_rows = 42
    scroll_row = int((local_t * 6.5) % n_genes_buf)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    d.text((mx0 + 150, 145), "阴性 10 例", font=ck.get_font("sans_bold", 22), fill=(*ICE_BRIGHT, int(240 * p1)), anchor="mm")
    d.text((mx0 + 450, 145), "阳性 10 例", font=ck.get_font("sans_bold", 22), fill=(*CORAL_BRIGHT, int(240 * p1)), anchor="mm")
    ck.draw_math_expr(d, (mx0 + 300, 182), r"n = 20 \text{ 例病人} \;\ll\; p = 6000 \text{ 噪声基因}", size=27, fill=(*PURE_WHITE, int(245 * p1)), anchor="mm", color_map=MATH_COLORS)

    for vr in range(vis_rows):
        gr = (scroll_row + vr) % n_genes_buf
        is_lucky = gr in lucky_rows and p3 > 0.15
        ry0 = my0 + vr * cell_h
        for c in range(n_pat):
            val = float(mat[gr, c])
            cx0 = mx0 + c * cell_w
            u = clamp((val + 2.2) / 4.4, 0.0, 1.0)
            if is_lucky:
                col = CORAL_RED if u > 0.5 else ICE_BLUE
                a_cell = int(245 * p1)
            else:
                r_c = int(lerp(28, 138, u))
                g_c = int(lerp(56, 72, u))
                b_c = int(lerp(92, 82, u))
                col = (r_c, g_c, b_c)
                a_cell = int(lerp(205, 115, p3) * p1)
            d.rectangle([cx0 + 1, ry0 + 1, cx0 + cell_w - 2, ry0 + cell_h - 2], fill=(*col, a_cell))
        if is_lucky:
            d.rectangle([mx0 - 3, ry0, mx0 + n_pat * cell_w + 3, ry0 + cell_h], outline=(*GOLD_BRIGHT, int(240 * p3)), width=2)

    mid_x = mx0 + 10 * cell_w
    d.line([(mid_x, my0 - 6), (mid_x, my0 + vis_rows * cell_h + 6)], fill=(*PURE_WHITE, int(215 * p1)), width=2)
    d.text((mx0 + 300, my0 + vis_rows * cell_h + 28), "随机高斯纯噪声（两组病人无任何真实差异）", font=ck.get_font("sans_med", 22), fill=(*MUTED_AXIS, int(230 * p1)), anchor="mm")

    rx = 935.0
    if p2 > 0.01:
        d.text((rx, 162), "Simon et al., JNCI (2003) · 美国国家癌症研究所", font=ck.get_font("serif_heavy", 28), fill=(*GOLD_BRIGHT, int(245 * p2)), anchor="lm")
        d.text((rx, 206), "Pitfalls in DNA Microarray Diagnostic Classification", font=ck.get_font("math_it", 23), fill=(*MUTED_AXIS, int(225 * p2)), anchor="lm")

    if p3 > 0.01:
        val_pct = 98.2 * ease_out_cubic(p3)
        d.text((rx, 278), "在原数据挑最优基因并回代评估：", font=ck.get_font("sans_med", 25), fill=(*SOFT_WHITE, int(240 * p3)), anchor="lm")
        d.text((rx, 378), f"{val_pct:.1f}%", font=ck.get_font("sans_bold", 104), fill=(*CORAL_RED, int(255 * p3)), anchor="lm")
        d.text((rx + 365, 354), "的纯噪声模拟实验", font=ck.get_font("sans_bold", 28), fill=(*PURE_WHITE, int(248 * p3)), anchor="lm")
        d.text((rx + 365, 404), "竟跑出 0 误判（100% 假完美）！", font=ck.get_font("sans_bold", 28), fill=(*GOLD_BRIGHT, int(252 * p3)), anchor="lm")

    if p4 > 0.01:
        d.line([(rx, 476), (rx + 780 * p4, 476)], fill=(*MUTED_AXIS, int(130 * p4)), width=2)
        bar_x0, bar_w = rx, 620.0
        d.text((bar_x0, 526), "回代法准确率（挑拣过拟合）", font=ck.get_font("sans_med", 23), fill=(*CORAL_BRIGHT, int(240 * p4)), anchor="lm")
        d.rectangle([bar_x0, 550, bar_x0 + bar_w * p4, 582], fill=(*CORAL_RED, int(210 * p4)))
        d.text((bar_x0 + bar_w + 18, 566), "100%", font=ck.get_font("math", 30), fill=(*CORAL_BRIGHT, int(248 * p4)), anchor="lm")

        d.text((bar_x0, 628), "全新独立病人队列验证", font=ck.get_font("sans_med", 23), fill=(*ICE_BRIGHT, int(245 * p4)), anchor="lm")
        d.rectangle([bar_x0, 652, bar_x0 + bar_w * 0.50 * p4, 684], fill=(*ICE_BLUE, int(225 * p4)))
        d.text((bar_x0 + bar_w * 0.50 + 18, 668), "50%（抛硬币）", font=ck.get_font("sans_bold", 26), fill=(*ICE_BRIGHT, int(252 * p4)), anchor="lm")

        ck.draw_math_expr(
            d, (rx, 766), r"\text{嵌套交叉验证 (Nested CV)} + \text{独立外部队列} \;\Rightarrow\; M = 1",
            size=29, fill=(*GOLD_BRIGHT, int(252 * p4)), anchor="lm", color_map=MATH_COLORS,
        )

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("drift_left", zoom_amount=0.024))

    p_m = ease_out_cubic(smoothstep(0.18, 0.85, local_t))
    if p_m > 0.01:
        m_mood = "explain" if p4 > 0.55 else ("skeptical" if p4 > 0.10 else ("shocked" if p3 > 0.25 else "curious"))
        m_look = (1200.0, 380.0) if p3 > 0.25 and p4 < 0.2 else ((1250.0, 665.0) if p4 >= 0.2 else (455.0, 480.0))
        img = ck.draw_sigma_creature(
            img, pos=(1765.0, 862.0), scale=0.60, t=t, mood=m_mood,
            color=ck.SIGMA_BLUE, facing="left", look_at=m_look, talk_level=talk, alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Scene 9: Pitch-Black Finale (Feathered glow curtain, tall parens, zero duplicate subtitle)
# ---------------------------------------------------------------------------


def render_s9_finale(t: float, s0: float, s1: float, segs: List[Dict], talk: float = 0.0) -> Image.Image:
    local_t = t - s0
    dur = max(0.5, s1 - s0)
    img = ck.make_pitch_black_bg()

    # Full-width edge-feathered generalization envelope melting seamlessly into pure black!
    plot = ck.PlotArea(220, 95, 1700, 365, 1.0, 12.0, 0.0, 1.0)
    xn = np.linspace(1.0, 11.8, 320)
    wave = 0.018 * np.sin(xn * 0.75 - local_t * 1.45)
    y_emp = 0.25 + 0.10 * np.exp(-0.35 * xn) + wave * 0.5
    gap = 0.60 * np.sqrt(np.log(2.5 * xn) / xn)
    y_bound = np.minimum(0.95, y_emp + gap + wave)
    p_c = ease_in_out_cubic(smoothstep(0.05, 1.4, local_t))
    spark1 = (local_t * 0.19) % 1.0
    spark2 = (local_t * 0.19 + 0.45) % 1.0

    img = _fill_curve_feathered(img, plot, xn, y_bound, ICE_BLUE, max_alpha=(0.16 + 0.05 * math.sin(local_t * 2.0)) * p_c)
    img = _draw_aa_curve(img, plot, xn, y_bound, ICE_BLUE, progress=p_c, width=3, alpha=0.96, soft_glow=True, spark_u=spark1 if p_c >= 0.94 else None)
    img = _draw_aa_curve(img, plot, xn, y_emp, GOLD, progress=p_c, width=3, alpha=0.88, soft_glow=True, spark_u=spark2 if p_c >= 0.94 else None)
    # Feather both left/right ends of the curve band into pure black so zero sharp start/end stubs
    fade_l = np.linspace(0.0, 1.0, 180, dtype=np.float32)
    arr_f = np.asarray(img, dtype=np.float32)
    arr_f[:380, 215:395, :3] *= fade_l[None, :, None]
    arr_f[:380, 1525:1705, :3] *= fade_l[::-1][None, :, None]
    img = Image.fromarray(arr_f.astype(np.uint8), mode="RGBA")

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p_f = ck.beat_progress(t, segs, "09_01", rise=0.95)
    if p_f > 0.01:
        ck.draw_math_expr(
            d,
            (960.0, 496.0),
            r"R(\hat{f}) \le \hat{R}_n(\hat{f}) + \sqrt{\frac{8\left(d\,\ln\frac{2en}{d} + \ln\frac{4}{\delta}\right)}{n}}",
            size=52,
            fill=(*PURE_WHITE, int(255 * p_f)),
            anchor="mm",
            color_map=MATH_COLORS,
        )

    p_q = ck.beat_progress(t, segs, "09_02", rise=1.05)
    if p_q > 0.01:
        hw = 260 * ease_in_out_cubic(p_q)
        d.line([(960 - hw, 636), (960 + hw, 636)], fill=(*GOLD, int(195 * p_q)), width=2)
        dy_q = (1.0 - p_q) * 14
        f_th = ck.get_font("serif_heavy", 44)
        d.text((960.0, 694.0 + dy_q), "大数定律能验证一个猜想，", font=f_th, fill=(*PURE_WHITE, int(252 * p_q)), anchor="mm")
        d.text((960.0, 756.0 + dy_q), "却防不住你在百万次巧合里挑选答案。", font=f_th, fill=(*PURE_WHITE, int(252 * p_q)), anchor="mm")

        p_attr = ease_out_cubic(smoothstep(segs[1]["start"] + 1.0, segs[1]["start"] + 2.2, t))
        if p_attr > 0.01:
            d.text(
                (960.0, 838.0),
                "Wassily Hoeffding (1963)  ·  Vladimir Vapnik & Alexey Chervonenkis (1971)",
                font=ck.get_font("math", 24),
                fill=(*MUTED_AXIS, int(232 * p_attr)),
                anchor="mm",
            )
            d.text(
                (960.0, 892.0),
                "钟形之外 · BeyondTheBell",
                font=ck.get_font("serif_heavy", 24),
                fill=(*GOLD, int(225 * p_attr)),
                anchor="mm",
            )

    img.alpha_composite(ov)
    img = ck.apply_camera_rig(img, local_t, dur, rig=ck.CameraRig("push_in", zoom_amount=0.038))

    p_m = ease_out_cubic(smoothstep(0.28, 1.05, local_t))
    if p_m > 0.01:
        is_final_quote = t >= segs[-1]["start"] - 0.1
        img = ck.draw_sigma_creature(
            img,
            pos=(212.0, 882.0),
            scale=0.72,
            t=t,
            mood="happy" if is_final_quote else "explain",
            color=ck.SIGMA_BLUE,
            facing="right",
            look_at=(960.0, 505.0),
            talk_level=talk if not is_final_quote else talk * 0.38,
            alpha=p_m,
        )
    return img


# ---------------------------------------------------------------------------
# Master Timeline Frame Dispatcher
# ---------------------------------------------------------------------------

SCENE_ORDER = [
    ("s1_paradox", render_s1_paradox),
    ("s2_chebyshev_fails", render_s2_chebyshev_fails),
    ("s3_chernoff", render_s3_chernoff),
    ("s4_hoeffding_proof", render_s4_hoeffding_proof),
    ("s5_uniform_erm", render_s5_uniform_erm),
    ("s6_vc_symmetrization", render_s6_vc_symmetrization),
    ("s7_ai_llm", render_s7_ai_llm),
    ("s8_biostats", render_s8_biostats),
    ("s9_finale", render_s9_finale),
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
