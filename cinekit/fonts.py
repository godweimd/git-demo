"""Font discovery, variable-font weight loading, missing-glyph verification, and drawn-text capture."""
import unicodedata
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from PIL import ImageDraw, ImageFont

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
    missing_mask = f.getmask("\uffff")
    missing_sig = (missing_mask.size, bytes(missing_mask))
    missing = []
    for ch in sorted(set(text)):
        if unicodedata.category(ch) in _SKIP_CATEGORIES:
            continue
        m = f.getmask(ch)
        if (m.size, bytes(m)) == missing_sig:
            missing.append(ch)
    return missing


# ---------------------------------------------------------------------------
# Drawn-text capture: record every string actually painted via ImageDraw.text,
# together with the exact font object used, so glyph QA does not depend on
# hand-maintained text lists.
# ---------------------------------------------------------------------------

# Whitespace / control / format characters have no visible glyph and are never tofu.
_SKIP_CATEGORIES = ("Zs", "Zl", "Zp", "Cc", "Cf")


def _font_key(font: Any) -> Tuple[str, int]:
    path = getattr(font, "path", None)
    if isinstance(path, (str, Path)):
        return (str(Path(path)), int(getattr(font, "index", 0) or 0))
    getname = getattr(font, "getname", None)
    if callable(getname):
        try:
            return ("<memory:" + " ".join(str(x) for x in getname()) + ">", 0)
        except Exception:
            pass
    return (f"<{type(font).__name__}>", 0)


class TextCapture:
    """Accumulates drawn strings per font. Set `.tag` (e.g. a timestamp) to locate first appearances."""

    def __init__(self) -> None:
        self.tag: Optional[str] = None
        self.strings: set = set()
        self.fonts: Dict[Tuple[str, int], Any] = {}
        # font_key -> {char: (first_tag, sample_string)}
        self.chars: Dict[Tuple[str, int], Dict[str, Tuple[Optional[str], str]]] = {}

    def record(self, text: Any, font: Any) -> None:
        if isinstance(text, bytes):
            text = text.decode("utf-8", "replace")
        if not isinstance(text, str) or not text.strip() or font is None:
            return
        key = _font_key(font)
        self.fonts.setdefault(key, font)
        seen = self.chars.setdefault(key, {})
        for ch in set(text):
            if ch not in seen:
                seen[ch] = (self.tag, text)
        self.strings.add(text)

    def find_missing(self) -> Dict[Tuple[str, int], List[str]]:
        """Return `{font_key: [missing chars]}` by comparing each glyph mask with the font's .notdef box."""
        result: Dict[Tuple[str, int], List[str]] = {}
        for key, chars in self.chars.items():
            path, index = key
            font = self.fonts[key]
            # Use a standard 36px face when backed by a file so tiny drawn sizes cannot collide with .notdef.
            if not path.startswith("<") and Path(path).exists():
                try:
                    font = ImageFont.truetype(path, 36, index=index)
                except Exception:
                    pass
            try:
                notdef = font.getmask("\uffff")
                notdef_sig = (notdef.size, bytes(notdef))
            except Exception:
                notdef_sig = None
            missing = []
            for ch in sorted(chars):
                if unicodedata.category(ch) in _SKIP_CATEGORIES:
                    continue
                try:
                    m = font.getmask(ch)
                    if notdef_sig is not None and (m.size, bytes(m)) == notdef_sig:
                        missing.append(ch)
                except Exception:
                    missing.append(ch)  # e.g. Latin-1 bitmap fonts cannot encode the character at all
            if missing:
                result[key] = missing
        return result


_ACTIVE_CAPTURES: List[TextCapture] = []
_ORIGINAL_TEXT = None


def _set_active_capture_tag(tag: Optional[str]) -> List[Optional[str]]:
    prev = [cap.tag for cap in _ACTIVE_CAPTURES]
    for cap in _ACTIVE_CAPTURES:
        cap.tag = tag
    return prev


def _restore_active_capture_tags(prev: Sequence[Optional[str]]) -> None:
    for cap, tag in zip(_ACTIVE_CAPTURES, prev):
        cap.tag = tag


def _capturing_text(self, xy, text, *args, **kwargs):
    try:
        font = kwargs.get("font", args[1] if len(args) > 1 else None)
        content = text
        inner = getattr(text, "text", None)  # Pillow 11+ ImageText.Text objects carry their own font
        if inner is not None and not isinstance(text, (str, bytes)):
            font = font or getattr(text, "font", None)
            content = inner
        if font is None:
            getter = getattr(self, "_getfont", None)
            font = getter(kwargs.get("font_size")) if callable(getter) else self.getfont()
        for cap in _ACTIVE_CAPTURES:
            cap.record(content, font)
    except Exception:
        pass  # capture must never break rendering
    return _ORIGINAL_TEXT(self, xy, text, *args, **kwargs)


@contextmanager
def capture_drawn_text() -> Iterator[TextCapture]:
    """
    Context manager that records every `ImageDraw.text` call (strings + exact font objects).

        with ck.capture_drawn_text() as cap:
            render_fn(t, ctx)
        print(cap.find_missing())
    """
    global _ORIGINAL_TEXT
    cap = TextCapture()
    if not _ACTIVE_CAPTURES:
        _ORIGINAL_TEXT = ImageDraw.ImageDraw.text
        ImageDraw.ImageDraw.text = _capturing_text
    _ACTIVE_CAPTURES.append(cap)
    try:
        yield cap
    finally:
        _ACTIVE_CAPTURES.remove(cap)
        if not _ACTIVE_CAPTURES and _ORIGINAL_TEXT is not None:
            ImageDraw.ImageDraw.text = _ORIGINAL_TEXT
            _ORIGINAL_TEXT = None
