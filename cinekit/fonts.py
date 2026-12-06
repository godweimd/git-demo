"""Font discovery, variable-font weight loading, and missing-glyph verification."""
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PIL import ImageFont

_SEARCH_DIRS = [
    Path("C:/Windows/Fonts"),
    Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
    Path("/System/Library/Fonts"),
    Path("/Library/Fonts"),
    Path("/usr/share/fonts"),
]

_CANDIDATES: Dict[str, Sequence[str]] = {
    "serif_heavy": (
        "NotoSerifSC-VF.ttf",
        "STSONG.TTF",
        "simsun.ttc",
        "georgia.ttf",
    ),
    "serif": (
        "NotoSerifSC-VF.ttf",
        "STSONG.TTF",
        "simsun.ttc",
        "georgia.ttf",
    ),
    "sans_bold": (
        "Noto Sans SC Bold (TrueType).otf",
        "NotoSansSC-VF.ttf",
        "msyhbd.ttc",
        "simhei.ttf",
        "arialbd.ttf",
    ),
    "sans_med": (
        "Noto Sans SC Medium (TrueType).otf",
        "NotoSansSC-VF.ttf",
        "msyh.ttc",
        "simhei.ttf",
        "arial.ttf",
    ),
    "sans": (
        "Noto Sans SC (TrueType).otf",
        "NotoSansSC-VF.ttf",
        "msyh.ttc",
        "arial.ttf",
    ),
    "math_it": ("cambriai.ttf", "georgiai.ttf", "ariali.ttf"),
    "math_bold": ("cambriab.ttf", "georgiab.ttf", "arialbd.ttf"),
    "math": ("cambria.ttc", "georgia.ttf", "arial.ttf"),
}

_DEFAULT_WEIGHTS: Dict[str, Optional[int]] = {
    "serif_heavy": 820,
    "serif": 500,
    "sans_bold": 700,
    "sans_med": 500,
    "sans": 400,
}


@lru_cache(maxsize=32)
def resolve_font_path(role: str) -> str:
    """Resolve a semantic font role (or direct file path) to an installed font file."""
    p = Path(role)
    if p.exists():
        return str(p)
    names = _CANDIDATES.get(role, _CANDIDATES["sans"])
    for fname in names:
        for base in _SEARCH_DIRS:
            cand = base / fname
            if cand.exists():
                return str(cand)
    # Fallback to Windows Microsoft YaHei or Pillow default
    yahei = Path("C:/Windows/Fonts/msyh.ttc")
    if yahei.exists():
        return str(yahei)
    return ""


@lru_cache(maxsize=256)
def get_font(role_or_path: str, size: int, weight: Optional[int] = None) -> ImageFont.FreeTypeFont:
    """Load a cached FreeType font with optional variable-font weight axis (Cambria Math index=1 for `math`)."""
    path = resolve_font_path(role_or_path)
    if not path:
        return ImageFont.load_default()
    # In Windows cambria.ttc, index=0 is Cambria Regular and index=1 is Cambria Math (lining figures + full math glyphs)
    ttc_index = 1 if (role_or_path == "math" and path.lower().endswith("cambria.ttc")) else 0
    try:
        f = ImageFont.truetype(path, size, index=ttc_index)
    except Exception:
        f = ImageFont.truetype(path, size)
    w = weight if weight is not None else _DEFAULT_WEIGHTS.get(role_or_path)
    if w is not None and path.lower().endswith("-vf.ttf"):
        try:
            f.set_variation_by_axes([w])
        except Exception:
            pass
    return f


def verify_glyphs(role_or_path: str, text: str, size: int = 36, weight: Optional[int] = None) -> List[str]:
    """Return any characters in `text` that would render as missing-glyph tofu boxes."""
    f = get_font(role_or_path, size, weight=weight)
    missing_mask = bytes(f.getmask("\uffff"))
    missing = []
    for ch in sorted(set(text)):
        if ch in (" ", "\n", "\t"):
            continue
        if bytes(f.getmask(ch)) == missing_mask:
            missing.append(ch)
    return missing
