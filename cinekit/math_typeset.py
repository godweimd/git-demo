"""
Publication-grade mathematical typesetting primitives for Pillow:
- True horizontal fractions
- Vector square-root radicals
- Vector X-bar / overbar symbols
- Inline superscript (^x) and subscript (_x) parser with stacked script support (e.g., χ^2_1)
- Rich math pill badges (zero missing-glyph boxes)
"""
from functools import lru_cache
import math
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from .easing import ColorRGB, ColorRGBA, clamp
from .fonts import get_font, verify_glyphs


def draw_fraction(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    num_fn: Callable[[float, float], None],
    den_fn: Callable[[float, float], None],
    bar_half_w: float,
    bar_color: ColorRGBA,
    num_dy: float = -26.0,
    den_dy: float = 28.0,
    bar_width: int = 3,
) -> None:
    """Draw a clean horizontal fraction centered at (cx, cy)."""
    draw.line([(cx - bar_half_w, cy), (cx + bar_half_w, cy)], fill=bar_color, width=bar_width)
    num_fn(cx, cy + num_dy)
    den_fn(cx, cy + den_dy)


def draw_radical_sign(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y_top: float,
    x1: float,
    y_bot: float,
    color: ColorRGBA,
    width: int = 3,
) -> None:
    """Draw a crisp vector square-root radical spanning horizontally from x0 to x1."""
    mid_y = y_top + (y_bot - y_top) * 0.58
    pts = [
        (x0 - 20, mid_y),
        (x0 - 13, mid_y - 3),
        (x0 - 6, y_bot - 2),
        (x0 + 4, y_top),
        (x1, y_top),
    ]
    draw.line(pts, fill=color, width=width, joint="miter")


def draw_overbar_symbol(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    symbol: str,
    size: int,
    color: ColorRGBA,
    suffix: str = "",
    font_role: str = "math_it",
) -> None:
    """Draw a symbol with a crisp vector overbar (e.g., X-bar) plus optional suffix, centered at (cx, cy)."""
    f = get_font(font_role, size)
    w_sym = draw.textlength(symbol, font=f)
    w_suf = draw.textlength(suffix, font=f) if suffix else 0.0
    x0 = cx - (w_sym + w_suf) * 0.5
    draw.text((x0, cy), symbol, font=f, fill=color, anchor="lm")
    bar_y = cy - size * 0.44
    draw.line([(x0 + 4, bar_y), (x0 + w_sym + 2, bar_y)], fill=color, width=max(2, size // 14))
    if suffix:
        draw.text((x0 + w_sym, cy), suffix, font=f, fill=color, anchor="lm")


def draw_chi2_symbol(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    size: int,
    color: ColorRGBA,
    sub: str = "",
) -> float:
    """Draw χ² with optional subscript (e.g., χ²₁), returning right edge x."""
    f_main = get_font("math_it", size)
    f_sup = get_font("math", int(size * 0.56))
    draw.text((x, y), "χ", font=f_main, fill=color, anchor="lm")
    bb = draw.textbbox((x, y), "χ", font=f_main, anchor="lm")
    rx = bb[2] + 1
    draw.text((rx, y - size * 0.28), "2", font=f_sup, fill=color, anchor="lm")
    bb2 = draw.textbbox((rx, y - size * 0.28), "2", font=f_sup, fill=color, anchor="lm")
    end_x = bb2[2]
    if sub:
        draw.text((rx, y + size * 0.28), sub, font=f_sup, fill=color, anchor="lm")
        bbs = draw.textbbox((rx, y + size * 0.28), sub, font=f_sup, anchor="lm")
        end_x = max(end_x, bbs[2])
    return end_x


def _parse_rich_tokens(expr: str) -> List[Tuple[str, str]]:
    """
    Parse inline script syntax:
      _x or _{abc} -> subscript
      ^x or ^{abc} -> superscript
    """
    tokens: List[Tuple[str, str]] = []
    i = 0
    buf: List[str] = []
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch in ("_", "^") and i + 1 < n:
            if buf:
                tokens.append(("norm", "".join(buf)))
                buf = []
            kind = "sub" if ch == "_" else "sup"
            if expr[i + 1] == "{":
                close = expr.find("}", i + 2)
                if close != -1:
                    tokens.append((kind, expr[i + 2 : close]))
                    i = close + 1
                    continue
            tokens.append((kind, expr[i + 1]))
            i += 2
        else:
            buf.append(ch)
            i += 1
    if buf:
        tokens.append(("norm", "".join(buf)))
    return tokens


@lru_cache(maxsize=512)
def _math_font_has_char(ch: str) -> bool:
    return len(verify_glyphs("math", ch, size=36)) == 0


def _split_smart_math_runs(txt: str) -> List[Tuple[str, str]]:
    """
    Split plain math text into `(font_role, substring)` runs following LaTeX/ISO math typography:
    - Single ASCII letters (variables like S, w, s, k, x, n) -> italic (`math_it`)
    - Multi-letter identifiers (min, total, PASS, HardGate), digits (8.5), standard operators -> upright (`math`)
    - Any Unicode math/CJK glyphs missing from `math` (e.g., ∧, ∩, →, Chinese) -> seamless fallback to `sans_med`
    """
    runs: List[Tuple[str, str]] = []
    i = 0
    n = len(txt)
    while i < n:
        ch = txt[i]
        if ch.isascii() and ch.isalpha():
            j = i
            while j < n and txt[j].isascii() and txt[j].isalpha():
                j += 1
            word = txt[i:j]
            role = "math_it" if len(word) == 1 else "math"
            runs.append((role, word))
            i = j
        else:
            role = "math" if _math_font_has_char(ch) else "sans_med"
            if runs and runs[-1][0] == role:
                runs[-1] = (role, runs[-1][1] + ch)
            else:
                runs.append((role, ch))
            i += 1
    return runs


def _measure_run(draw: ImageDraw.ImageDraw, txt: str, font_role: str, size: int, smart_math: bool) -> float:
    if not smart_math:
        return draw.textlength(txt, font=get_font(font_role, size))
    return sum(draw.textlength(sub, font=get_font(role, size)) for role, sub in _split_smart_math_runs(txt))


def _draw_run(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    txt: str,
    font_role: str,
    size: int,
    fill: ColorRGBA,
    smart_math: bool,
) -> float:
    if not smart_math:
        f = get_font(font_role, size)
        draw.text((x, y), txt, font=f, fill=fill, anchor="lm")
        return x + draw.textlength(txt, font=f)
    cur_x = x
    for role, sub in _split_smart_math_runs(txt):
        f = get_font(role, size)
        draw.text((cur_x, y), sub, font=f, fill=fill, anchor="lm")
        cur_x += draw.textlength(sub, font=f)
    return cur_x


def measure_rich_text(
    draw: ImageDraw.ImageDraw,
    expr: str,
    font_role: str,
    size: int,
    smart_math: bool = False,
) -> float:
    sm_sz = max(12, int(size * 0.65))
    tokens = _parse_rich_tokens(expr)
    w = 0.0
    last_script_w = 0.0
    prev_script = False
    for kind, txt in tokens:
        if kind == "norm":
            w += _measure_run(draw, txt, font_role, size, smart_math)
            prev_script = False
            last_script_w = 0.0
        else:
            tw = _measure_run(draw, txt, font_role, sm_sz, smart_math)
            if not prev_script:
                w += tw + 1.0
                last_script_w = tw
                prev_script = True
            else:
                if tw > last_script_w:
                    w += tw - last_script_w
                prev_script = False
                last_script_w = 0.0
    return w


def draw_rich_text(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[float, float],
    expr: str,
    font_role: str,
    size: int,
    fill: ColorRGBA,
    anchor: str = "mm",
    smart_math: bool = False,
) -> float:
    """Render inline math & CJK text with real subscripts (_x / _{ab}) and superscripts (^x / ^{ab})."""
    sm_sz = max(12, int(size * 0.65))
    tot_w = measure_rich_text(draw, expr, font_role, size, smart_math=smart_math)
    x, y = pos
    if anchor.startswith("m") or anchor.startswith("c"):
        cur_x = x - tot_w * 0.5
    elif anchor.startswith("r"):
        cur_x = x - tot_w
    else:
        cur_x = x

    tokens = _parse_rich_tokens(expr)
    last_script_x = None
    last_script_w = 0.0
    for kind, txt in tokens:
        if kind == "norm":
            cur_x = _draw_run(draw, cur_x, y, txt, font_role, size, fill, smart_math)
            last_script_x = None
        else:
            tw = _measure_run(draw, txt, font_role, sm_sz, smart_math)
            dy = -size * 0.28 if kind == "sup" else size * 0.30
            if last_script_x is not None:
                _draw_run(draw, last_script_x, y + dy, txt, font_role, sm_sz, fill, smart_math)
                cur_x = last_script_x + max(last_script_w, tw) + 1.0
                last_script_x = None
            else:
                _draw_run(draw, cur_x, y + dy, txt, font_role, sm_sz, fill, smart_math)
                last_script_x = cur_x
                last_script_w = tw
                cur_x += tw + 1.0
    return cur_x


def draw_badge_rich(
    img: Image.Image,
    cx: float,
    cy: float,
    expr: str,
    color: ColorRGB,
    font_size: int = 21,
    alpha: float = 1.0,
    pad_x: int = 20,
    pad_y: int = 10,
    font_role: str = "sans_bold",
) -> Image.Image:
    """Draw a localized glowing pill badge supporting inline _sub and ^sup math notation."""
    alpha = clamp(alpha)
    if alpha <= 0.01:
        return img
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    tw = measure_rich_text(tmp, expr, font_role, font_size)
    th = font_size * 1.15
    bw = int(math.ceil(tw + pad_x * 2 + 8))
    bh = int(math.ceil(th + pad_y * 2 + 8))
    lx0 = int(round(cx - bw / 2))
    ly0 = int(round(cy - bh / 2))

    layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    r = max(4, (bh - 8) // 2)
    d.rounded_rectangle(
        [4, 4, bw - 4, bh - 4],
        radius=r,
        fill=(color[0] // 5, color[1] // 5, color[2] // 5, int(218 * alpha)),
        outline=(color[0], color[1], color[2], int(225 * alpha)),
        width=2,
    )
    draw_rich_text(d, (bw / 2, bh / 2), expr, font_role, font_size, (248, 250, 252, int(255 * alpha)), anchor="mm")
    img.alpha_composite(layer, dest=(lx0, ly0))
    return img


# ---------------------------------------------------------------------------
# Recursive-descent mini-LaTeX publisher (3Blue1Brown-grade fractions,
# radicals, nested scripts, and semantic color-coded symbols)
# ---------------------------------------------------------------------------

_LATEX_SYMBOLS: Dict[str, str] = {
    "pi": "π",
    "sigma": "σ",
    "Sigma": "Σ",
    "mu": "μ",
    "nu": "ν",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "Delta": "Δ",
    "theta": "θ",
    "lambda": "λ",
    "omega": "ω",
    "Omega": "Ω",
    "phi": "φ",
    "Phi": "Φ",
    "psi": "ψ",
    "xi": "ξ",
    "Pi": "Π",
    "chi": "χ",
    "tau": "τ",
    "rho": "ρ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "infty": "∞",
    "sum": "Σ",
    "prod": "∏",
    "bigcup": "⋃",
    "cup": "∪",
    "in": "∈",
    "forall": "∀",
    "exists": "∃",
    "propto": "∝",
    "int": "∫",
    "cdot": "·",
    "cdots": "⋯",
    "dots": "…",
    "times": "×",
    "pm": "±",
    "le": "≤",
    "ge": "≥",
    "ll": "≪",
    "gg": "≫",
    "neq": "≠",
    "approx": "≈",
    "sim": "∼",
    "simeq": "≃",
    "equiv": "≡",
    "mid": "|",
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "Rightarrow": "⇒",
    "implies": "⇒",
    "Leftarrow": "⇐",
    "Leftrightarrow": "⇔",
    "iff": "⇔",
    "land": "∧",
    "lor": "∨",
    "partial": "∂",
    "nabla": "∇",
}

_MATHBB_MAP: Dict[str, str] = {"E": "𝔼", "P": "ℙ", "R": "ℝ", "N": "ℕ", "Z": "ℤ"}
_MATHCAL_MAP: Dict[str, str] = {"F": "ℱ", "H": "ℋ", "L": "ℒ"}
_UNDERSCRIPT_OPS = ("lim", "sup", "inf", "min", "max", "argmin", "argmax")
_BIG_DISPLAY_OPS = ("∫", "Σ", "∏", "⋃")


def _read_group(s: str, idx: int) -> Tuple[str, int]:
    """Read `{...}` balanced brace group or a single token/command starting at `idx`."""
    n = len(s)
    while idx < n and s[idx] == " ":
        idx += 1
    if idx >= n:
        return "", idx
    if s[idx] == "{":
        depth = 0
        start = idx + 1
        j = idx
        while j < n:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    return s[start:j], j + 1
            j += 1
        return s[start:], n
    if s[idx] == "\\":
        j = idx + 1
        while j < n and s[j].isalpha():
            j += 1
        if j == idx + 1 and j < n:
            j += 1
        return s[idx:j], j
    return s[idx], idx + 1


def _parse_math_ast(expr: str) -> List[Tuple]:
    """
    Parse mini-LaTeX into AST nodes:
      ("sym", text, is_italic)
      ("frac", num_nodes, den_nodes)
      ("sqrt", inner_nodes)
      ("script", base_node, sup_nodes_or_None, sub_nodes_or_None)
      ("space", em_ratio)
    """
    nodes: List[Tuple] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == " ":
            if nodes and nodes[-1][0] != "space":
                nodes.append(("space", 0.22))
            i += 1
        elif ch == "\\":
            j = i + 1
            if j < n and not expr[j].isalpha():
                cmd = expr[j]
                i = j + 1
                if cmd in (",", ";"):
                    nodes.append(("space", 0.18 if cmd == "," else 0.30))
                else:
                    nodes.append(("sym", cmd, False))
                continue
            while j < n and expr[j].isalpha():
                j += 1
            cmd = expr[i + 1 : j]
            i = j
            if cmd == "frac":
                num_s, i = _read_group(expr, i)
                den_s, i = _read_group(expr, i)
                nodes.append(("frac", _parse_math_ast(num_s), _parse_math_ast(den_s)))
            elif cmd == "sqrt":
                inner_s, i = _read_group(expr, i)
                nodes.append(("sqrt", _parse_math_ast(inner_s)))
            elif cmd == "bar":
                inner_s, i = _read_group(expr, i)
                nodes.append(("bar", _parse_math_ast(inner_s)))
            elif cmd == "hat":
                inner_s, i = _read_group(expr, i)
                nodes.append(("hat", _parse_math_ast(inner_s)))
            elif cmd == "binom":
                top_s, i = _read_group(expr, i)
                bot_s, i = _read_group(expr, i)
                nodes.append(("binom", _parse_math_ast(top_s), _parse_math_ast(bot_s)))
            elif cmd == "left":
                # Auto-sizing vector tall delimiter pair \left( ... \right) or \left[ ... \right]
                while i < n and expr[i] == " ":
                    i += 1
                open_ch = expr[i] if i < n else "("
                i = min(n, i + 1)
                depth = 1
                start_in = i
                close_ch = ")" if open_ch == "(" else ("]" if open_ch == "[" else open_ch)
                j2 = i
                while j2 < n:
                    if expr.startswith(r"\left", j2) and (j2 + 5 >= n or not expr[j2 + 5].isalpha()):
                        depth += 1
                        j2 += 5
                        continue
                    if expr.startswith(r"\right", j2) and (j2 + 6 >= n or not expr[j2 + 6].isalpha()):
                        depth -= 1
                        if depth == 0:
                            inner_str = expr[start_in:j2]
                            k2 = j2 + 6
                            while k2 < n and expr[k2] == " ":
                                k2 += 1
                            if k2 < n:
                                close_ch = expr[k2]
                                k2 += 1
                            i = k2
                            nodes.append(("delim", open_ch, close_ch, _parse_math_ast(inner_str)))
                            break
                        j2 += 6
                        continue
                    j2 += 1
                else:
                    nodes.append(("sym", open_ch, False))
            elif cmd == "mathbb":
                inner_s, i = _read_group(expr, i)
                mapped = "".join(_MATHBB_MAP.get(c, c) for c in inner_s)
                nodes.append(("sym", mapped, False))
            elif cmd == "mathcal":
                inner_s, i = _read_group(expr, i)
                mapped = "".join(_MATHCAL_MAP.get(c, c) for c in inner_s)
                nodes.append(("sym", mapped, False))
            elif cmd in ("lim", "sup", "inf", "min", "max", "argmin", "argmax", "ln", "log", "exp"):
                nodes.append(("sym", cmd, False))
            elif cmd == "text":
                txt_s, i = _read_group(expr, i)
                nodes.append(("sym", txt_s, False))
            elif cmd == "quad":
                nodes.append(("space", 0.85))
            elif cmd in _LATEX_SYMBOLS:
                sym = _LATEX_SYMBOLS[cmd]
                # Lowercase Greek variables look crisp in italic math font if supported
                is_it = cmd in ("sigma", "mu", "alpha", "beta", "gamma", "theta", "lambda", "omega", "phi", "psi", "xi", "chi", "tau", "rho")
                nodes.append(("sym", sym, is_it))
            elif cmd:
                nodes.append(("sym", cmd, False))
        elif ch in ("^", "_"):
            base = nodes.pop() if nodes else ("sym", "", False)
            sup_n = base[2] if base[0] == "script" else None
            sub_n = base[3] if base[0] == "script" else None
            core = base[1] if base[0] == "script" else base
            grp, i = _read_group(expr, i + 1)
            parsed = _parse_math_ast(grp)
            if ch == "^":
                sup_n = parsed
            else:
                sub_n = parsed
            nodes.append(("script", core, sup_n, sub_n))
        elif ch == "{":
            grp, i = _read_group(expr, i)
            nodes.extend(_parse_math_ast(grp))
        elif ch.isascii() and ch.isalpha():
            j = i
            while j < n and expr[j].isascii() and expr[j].isalpha():
                j += 1
            word = expr[i:j]
            i = j
            # Multi-letter known math words stay upright; consecutive single variables split nicely
            if word in ("sin", "cos", "tan", "exp", "log", "ln", "lim", "sup", "inf", "min", "max", "argmin", "argmax", "var", "Var", "Cov", "PASS", "FAIL", "HardGate", "total", "and"):
                nodes.append(("sym", word, False))
            else:
                for letter in word:
                    nodes.append(("sym", letter, True))
        elif ch.isdigit() or ch == ".":
            j = i
            while j < n and (expr[j].isdigit() or expr[j] == "."):
                j += 1
            nodes.append(("sym", expr[i:j], False))
            i = j
        else:
            # Render ASCII hyphen as true mathematical minus sign (U+2212) inside formulas
            sym_ch = "−" if ch == "-" else ch
            nodes.append(("sym", sym_ch, False))
            i += 1
    return nodes


def _pick_sym_font(txt: str, is_it: bool, size: int):
    # Check glyph coverage in math / math_it first; fallback to sans_med for missing Unicode/CJK
    role = "math_it" if is_it else "math"
    if all(_math_font_has_char(c) for c in txt if c not in " \t"):
        return get_font(role, size)
    return get_font("sans_med", size)


_BIN_OPS = ("=", "+", "-", "−", "±", "≥", "≤", "≪", "≫", "≈", "≠", "→", "⇒", "∈", "∧", "·", "×", "∝")
_UNARY_PREV = ("[", "(", "{", ",", "=", "≈", "→", "⇒", "≤", "≥", "<", ">", "+", "-", "−", "±", "|")
_ITALIC_CORR_CHARS = set("YKXVWTZPf")


def _is_unary_sign(node: Tuple, prev_node: Optional[Tuple]) -> bool:
    if node[0] != "sym" or node[1] not in ("-", "−", "±"):
        return False
    if prev_node is None or prev_node[0] == "space":
        return True
    return prev_node[0] == "sym" and prev_node[1] in _UNARY_PREV


def _draw_tall_paren(
    draw: ImageDraw.ImageDraw,
    x_tip: float,
    x_belly: float,
    top_y: float,
    bot_y: float,
    lw: int,
    fill: ColorRGBA,
) -> None:
    """Draw a smooth, symmetric, tapered calligraphic parenthesis polygon (avoids PIL joint='curve' kinks)."""
    steps = 28
    sign = 1.0 if x_tip > x_belly else -1.0  # +1 for '(', -1 for ')'
    depth = abs(x_tip - x_belly)
    outer: List[Tuple[float, float]] = []
    inner: List[Tuple[float, float]] = []
    for k in range(steps + 1):
        u = k / float(steps)
        py = top_y + (bot_y - top_y) * u
        bow = math.sin(math.pi * u)
        curve = bow ** 0.78
        thick = max(1.15, lw * (0.58 + 0.62 * bow))
        xo = x_tip - sign * depth * curve
        xi = xo + sign * thick
        outer.append((xo, py))
        inner.append((xi, py))
    draw.polygon(outer + inner[::-1], fill=fill)


def _has_sqrt_node(nodes: List[Tuple]) -> bool:
    return any(n[0] == "sqrt" for n in nodes)


def _measure_nodes(draw: ImageDraw.ImageDraw, nodes: List[Tuple], size: int) -> Tuple[float, float, float]:
    """Return `(width, ascent_above_mid, descent_below_mid)` for an AST node sequence."""
    total_w = 0.0
    max_asc = size * 0.48
    max_desc = size * 0.48
    prev_n: Optional[Tuple] = None
    for node in nodes:
        nw, na, nd = _measure_node(draw, node, size, prev_n)
        total_w += nw
        max_asc = max(max_asc, na)
        max_desc = max(max_desc, nd)
        prev_n = node
    return total_w, max_asc, max_desc


def _measure_node(
    draw: ImageDraw.ImageDraw,
    node: Tuple,
    size: int,
    prev_node: Optional[Tuple] = None,
) -> Tuple[float, float, float]:
    kind = node[0]
    if kind == "space":
        return size * float(node[1]), size * 0.35, size * 0.35
    if kind == "sym":
        _, txt, is_it = node
        if not txt:
            return 0.0, size * 0.4, size * 0.4
        if txt in _BIG_DISPLAY_OPS and size >= 24:
            scale_op = 1.52 if txt == "∫" else 1.26
            op_sz = int(round(size * scale_op))
            f = _pick_sym_font(txt, False, op_sz)
            return draw.textlength(txt, font=f) + size * 0.08, op_sz * 0.54, op_sz * 0.52
        f = _pick_sym_font(txt, is_it, size)
        w = draw.textlength(txt, font=f)
        pad = 0.0 if _is_unary_sign(node, prev_node) else (size * 0.14 if txt in _BIN_OPS else 0.0)
        ic = size * 0.06 if (is_it and len(txt) == 1 and txt in _ITALIC_CORR_CHARS) else 0.0
        return w + pad * 2 + ic, size * 0.50, size * 0.46
    if kind == "frac":
        _, num_n, den_n = node
        sub_sz = max(14, int(round(size * 0.86)))
        nw, na, nd = _measure_nodes(draw, num_n, sub_sz)
        dw, da, dd = _measure_nodes(draw, den_n, sub_sz)
        pad_x = max(8.0, size * 0.20)
        gap_y = max(6.0, size * 0.15)
        den_extra = max(4.0, size * 0.09) if _has_sqrt_node(den_n) else 0.0
        w = max(nw, dw) + pad_x * 2
        asc = gap_y + nd + na
        desc = gap_y + den_extra + da + dd
        return w, asc, desc
    if kind == "binom":
        _, top_n, bot_n = node
        sub_sz = max(14, int(round(size * 0.82)))
        nw, na, nd = _measure_nodes(draw, top_n, sub_sz)
        dw, da, dd = _measure_nodes(draw, bot_n, sub_sz)
        paren_w = max(12.0, size * 0.34)
        gap_y = max(4.0, size * 0.11)
        w = max(nw, dw) + paren_w * 2 + size * 0.14
        asc = gap_y + nd + na + size * 0.06
        desc = gap_y + da + dd + size * 0.06
        return w, asc, desc
    if kind == "delim":
        _, open_ch, close_ch, inner_n = node
        iw, ia, id_ = _measure_nodes(draw, inner_n, size)
        dw = max(13.0, size * 0.36)
        return iw + dw * 2 + size * 0.10, ia + size * 0.08, id_ + size * 0.08
    if kind == "sqrt":
        _, inner_n = node
        iw, ia, id_ = _measure_nodes(draw, inner_n, size)
        hook_w = max(16.0, size * 0.52)
        pad_r = max(6.0, size * 0.14)
        top_pad = max(10.0, size * 0.25)
        return hook_w + iw + pad_r, ia + top_pad, id_ + 4.0
    if kind in ("bar", "hat"):
        _, inner_n = node
        iw, ia, id_ = _measure_nodes(draw, inner_n, size)
        extra_h = max(8.0, size * 0.25) if kind == "hat" else max(5.0, size * 0.14)
        return iw + 2.0, ia + extra_h, id_
    if kind == "script":
        _, core, sup_n, sub_n = node
        cw, ca, cd = _measure_node(draw, core, size)
        sc_sz = max(12, int(round(size * 0.58)))
        # Display-style stacked underscript for `lim`, `sup`, `argmin`, etc.
        if core[0] == "sym" and core[1] in _UNDERSCRIPT_OPS and sub_n is not None and sup_n is None:
            w2, a2, d2 = _measure_nodes(draw, sub_n, sc_sz)
            return max(cw, w2) + size * 0.14, ca, max(cd, size * 0.64 + a2 + d2)
        # Tighter limits placement for large display operators ∫, Σ, ∏, ⋃
        is_big = core[0] == "sym" and core[1] in _BIG_DISPLAY_OPS and size >= 24
        sw = 0.0
        asc, desc = ca, cd
        if sup_n is not None:
            w1, a1, d1 = _measure_nodes(draw, sup_n, sc_sz)
            sw = max(sw, w1 + 1.0)
            asc = max(asc, size * (0.58 if is_big else 0.34) + a1)
        if sub_n is not None:
            w2, a2, d2 = _measure_nodes(draw, sub_n, sc_sz)
            sw = max(sw, w2 + 1.0)
            desc = max(desc, size * (0.56 if is_big else 0.34) + d2)
        return cw + sw, asc, desc
    return 0.0, size * 0.45, size * 0.45


def _resolve_sym_color(txt: str, default_fill: ColorRGBA, color_map: Optional[Dict[str, ColorRGBA]]) -> ColorRGBA:
    if not color_map:
        return default_fill
    if txt in color_map:
        c = color_map[txt]
        if len(c) == 3:
            return (c[0], c[1], c[2], default_fill[3])
        return (c[0], c[1], c[2], int(c[3] * (default_fill[3] / 255.0)))
    return default_fill


def _draw_nodes(
    draw: ImageDraw.ImageDraw,
    x: float,
    mid_y: float,
    nodes: List[Tuple],
    size: int,
    fill: ColorRGBA,
    color_map: Optional[Dict[str, ColorRGBA]],
) -> float:
    cur_x = x
    prev_n: Optional[Tuple] = None
    for node in nodes:
        cur_x = _draw_node(draw, cur_x, mid_y, node, size, fill, color_map, prev_n)
        prev_n = node
    return cur_x


def _draw_node(
    draw: ImageDraw.ImageDraw,
    x: float,
    mid_y: float,
    node: Tuple,
    size: int,
    fill: ColorRGBA,
    color_map: Optional[Dict[str, ColorRGBA]],
    prev_node: Optional[Tuple] = None,
) -> float:
    kind = node[0]
    if kind == "space":
        return x + size * float(node[1])
    if kind == "sym":
        _, txt, is_it = node
        if not txt:
            return x
        if txt in _BIG_DISPLAY_OPS and size >= 24:
            scale_op = 1.52 if txt == "∫" else 1.26
            op_sz = int(round(size * scale_op))
            f = _pick_sym_font(txt, False, op_sz)
            col = _resolve_sym_color(txt, fill, color_map)
            draw.text((x, mid_y), txt, font=f, fill=col, anchor="lm")
            return x + draw.textlength(txt, font=f) + size * 0.08
        f = _pick_sym_font(txt, is_it, size)
        pad = 0.0 if _is_unary_sign(node, prev_node) else (size * 0.14 if txt in _BIN_OPS else 0.0)
        ic = size * 0.06 if (is_it and len(txt) == 1 and txt in _ITALIC_CORR_CHARS) else 0.0
        col = _resolve_sym_color(txt, fill, color_map)
        draw.text((x + pad, mid_y), txt, font=f, fill=col, anchor="lm")
        return x + pad * 2 + ic + draw.textlength(txt, font=f)
    if kind == "frac":
        _, num_n, den_n = node
        sub_sz = max(14, int(round(size * 0.86)))
        nw, na, nd = _measure_nodes(draw, num_n, sub_sz)
        dw, da, dd = _measure_nodes(draw, den_n, sub_sz)
        pad_x = max(8.0, size * 0.22)
        gap_y = max(6.0, size * 0.16)
        den_extra = max(4.0, size * 0.09) if _has_sqrt_node(den_n) else 0.0
        tot_w = max(nw, dw) + pad_x * 2
        bar_w = max(2, int(round(size * 0.055)))
        draw.line([(x + 3, mid_y), (x + tot_w - 3, mid_y)], fill=fill, width=bar_w)
        num_y = mid_y - gap_y - nd
        den_y = mid_y + gap_y + den_extra + da
        _draw_nodes(draw, x + (tot_w - nw) * 0.5, num_y, num_n, sub_sz, fill, color_map)
        _draw_nodes(draw, x + (tot_w - dw) * 0.5, den_y, den_n, sub_sz, fill, color_map)
        return x + tot_w
    if kind == "binom":
        _, top_n, bot_n = node
        sub_sz = max(14, int(round(size * 0.82)))
        nw, na, nd = _measure_nodes(draw, top_n, sub_sz)
        dw, da, dd = _measure_nodes(draw, bot_n, sub_sz)
        paren_w = max(12.0, size * 0.34)
        gap_y = max(4.0, size * 0.11)
        inner_w = max(nw, dw) + size * 0.14
        tot_w = inner_w + paren_w * 2
        half_h = max(gap_y + nd + na, gap_y + da + dd) + size * 0.04
        lw = max(2, int(round(size * 0.055)))
        _draw_tall_paren(draw, x + paren_w * 0.86, x + paren_w * 0.22, mid_y - half_h, mid_y + half_h, lw, fill)
        _draw_tall_paren(draw, x + tot_w - paren_w * 0.86, x + tot_w - paren_w * 0.22, mid_y - half_h, mid_y + half_h, lw, fill)
        cx = x + tot_w * 0.5
        _draw_nodes(draw, cx - nw * 0.5, mid_y - gap_y - nd, top_n, sub_sz, fill, color_map)
        _draw_nodes(draw, cx - dw * 0.5, mid_y + gap_y + da, bot_n, sub_sz, fill, color_map)
        return x + tot_w
    if kind == "delim":
        _, open_ch, close_ch, inner_n = node
        iw, ia, id_ = _measure_nodes(draw, inner_n, size)
        dw = max(13.0, size * 0.36)
        tot_w = iw + dw * 2 + size * 0.10
        top_y = mid_y - ia - size * 0.04
        bot_y = mid_y + id_ + size * 0.04
        lw = max(2, int(round(size * 0.055)))

        # Left delimiter
        if open_ch == "[":
            bx0, bx1 = x + dw * 0.28, x + dw * 0.86
            draw.line([(bx1, top_y), (bx0, top_y), (bx0, bot_y), (bx1, bot_y)], fill=fill, width=lw, joint="miter")
        elif open_ch == "|":
            bx = x + dw * 0.56
            draw.line([(bx, top_y), (bx, bot_y)], fill=fill, width=lw)
        else:
            _draw_tall_paren(draw, x + dw * 0.88, x + dw * 0.20, top_y, bot_y, lw, fill)

        _draw_nodes(draw, x + dw + size * 0.05, mid_y, inner_n, size, fill, color_map)

        # Right delimiter
        if close_ch == "]":
            bx0, bx1 = x + tot_w - dw * 0.86, x + tot_w - dw * 0.28
            draw.line([(bx0, top_y), (bx1, top_y), (bx1, bot_y), (bx0, bot_y)], fill=fill, width=lw, joint="miter")
        elif close_ch == "|":
            bx = x + tot_w - dw * 0.56
            draw.line([(bx, top_y), (bx, bot_y)], fill=fill, width=lw)
        else:
            _draw_tall_paren(draw, x + tot_w - dw * 0.88, x + tot_w - dw * 0.20, top_y, bot_y, lw, fill)
        return x + tot_w
    if kind == "sqrt":
        _, inner_n = node
        iw, ia, id_ = _measure_nodes(draw, inner_n, size)
        hook_w = max(16.0, size * 0.52)
        pad_r = max(6.0, size * 0.14)
        top_y = mid_y - ia - max(9.0, size * 0.22)
        bot_y = mid_y + id_ * 0.85
        mid_hook_y = top_y + (bot_y - top_y) * 0.58
        rx0 = x + hook_w
        rx1 = rx0 + iw + pad_r
        lw = max(2, int(round(size * 0.055)))
        pts = [
            (x + 2, mid_hook_y + 2),
            (x + hook_w * 0.34, mid_hook_y - 2),
            (x + hook_w * 0.62, bot_y),
            (rx0 - 2, top_y),
            (rx1, top_y),
        ]
        draw.line(pts, fill=fill, width=lw, joint="miter")
        _draw_nodes(draw, rx0 + 2, mid_y + 2, inner_n, size, fill, color_map)
        return rx1 + 2
    if kind in ("bar", "hat"):
        _, inner_n = node
        iw, ia, _ = _measure_nodes(draw, inner_n, size)
        end_x = _draw_nodes(draw, x + 1.0, mid_y, inner_n, size, fill, color_map)
        lw = max(2, int(round(size * 0.055)))
        col = fill
        is_italic_f = len(inner_n) == 1 and inner_n[0][0] == "sym" and inner_n[0][1] == "f"
        if len(inner_n) == 1 and inner_n[0][0] == "sym":
            col = _resolve_sym_color(inner_n[0][1], fill, color_map)
        if kind == "bar":
            bar_y = mid_y - size * 0.44
            draw.line([(x + 3.0, bar_y), (end_x - 1.0, bar_y)], fill=col, width=lw)
        else:
            cx_hat = 0.5 * (x + 2.0 + end_x) + (size * 0.07 if is_italic_f else 0.0)
            hw_hat = max(5.5, min(iw * 0.40, size * 0.26))
            base_y = mid_y - size * 0.48
            peak_y = base_y - max(5.5, size * 0.16)
            draw.line([(cx_hat - hw_hat, base_y), (cx_hat, peak_y), (cx_hat + hw_hat, base_y)], fill=col, width=lw, joint="miter")
        return end_x + 1.0
    if kind == "script":
        _, core, sup_n, sub_n = node
        sc_sz = max(12, int(round(size * 0.58)))
        # Display-style centered underscript cleanly below `lim`, `sup`, `argmin`, etc.
        if core[0] == "sym" and core[1] in _UNDERSCRIPT_OPS and sub_n is not None and sup_n is None:
            cw, _, _ = _measure_node(draw, core, size)
            w2, _, _ = _measure_nodes(draw, sub_n, sc_sz)
            box_w = max(cw, w2)
            _draw_node(draw, x + (box_w - cw) * 0.5, mid_y, core, size, fill, color_map)
            _draw_nodes(draw, x + (box_w - w2) * 0.5, mid_y + size * 0.72, sub_n, sc_sz, fill, color_map)
            return x + box_w + size * 0.14

        is_big = core[0] == "sym" and core[1] in _BIG_DISPLAY_OPS and size >= 24
        after_core = _draw_node(draw, x, mid_y, core, size, fill, color_map)
        end_x = after_core
        x_gap = -size * 0.04 if is_big else 0.5
        if sup_n is not None:
            dy_sup = -size * (0.58 if is_big else 0.34)
            ex1 = _draw_nodes(draw, after_core + x_gap, mid_y + dy_sup, sup_n, sc_sz, fill, color_map)
            end_x = max(end_x, ex1)
        if sub_n is not None:
            dy_sub = size * (0.56 if is_big else 0.34)
            ex2 = _draw_nodes(draw, after_core + x_gap, mid_y + dy_sub, sub_n, sc_sz, fill, color_map)
            end_x = max(end_x, ex2)
        return end_x + 1.0
    return x


def measure_math_expr(draw: ImageDraw.ImageDraw, latex_expr: str, size: int) -> Tuple[float, float]:
    """Measure `(width, height)` of a mini-LaTeX formula (`\\frac`, `\\sqrt`, nested `^`/`_`, Greek symbols)."""
    nodes = _parse_math_ast(latex_expr)
    w, asc, desc = _measure_nodes(draw, nodes, size)
    return w, asc + desc


def draw_math_expr(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[float, float],
    latex_expr: str,
    size: int = 56,
    fill: ColorRGBA = (248, 250, 252, 255),
    anchor: str = "mm",
    color_map: Optional[Dict[str, ColorRGBA]] = None,
) -> Tuple[float, float]:
    """
    Render a publication-grade 3Blue1Brown-style formula supporting `\\frac{a}{b}`, `\\sqrt{x}`,
    nested superscripts/subscripts (`e^{-(x^2+y^2+z^2)/2\\sigma^2}`), Greek commands (`\\pi`, `\\sigma`),
    and per-symbol semantic highlighting via `color_map` (e.g. `{"σ": (235, 86, 86, 255)}`).
    Returns `(width, height)`.
    """
    nodes = _parse_math_ast(latex_expr)
    w, asc, desc = _measure_nodes(draw, nodes, size)
    x, y = pos
    if anchor.startswith("m") or anchor.startswith("c"):
        x0 = x - w * 0.5
    elif anchor.startswith("r"):
        x0 = x - w
    else:
        x0 = x
    mid_y = y + (asc - desc) * 0.5 if anchor.endswith("m") else (y + asc if anchor.endswith("a") or anchor.endswith("t") else y - desc)
    _draw_nodes(draw, x0, mid_y, nodes, size, fill, color_map)
    return w, asc + desc
