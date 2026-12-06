"""
Zero-IPC multi-process sharded video renderer & rapid keyframe preview generator.
- Splits timeline into balanced shards; each worker pipes raw RGB24 straight to its own FFmpeg H.264 process.
- Smart resume: reuses intact completed shards only when the render fingerprint (frame-function source,
  context, render settings, library versions) matches `render_manifest.json`, then verifies exact packet count.
- Losslessly concatenates shards (`-c:v copy`) and muxes stereo AAC audio with `+faststart`.
"""
import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image

from .fonts import _restore_active_capture_tags, _set_active_capture_tag

MANIFEST_NAME = "render_manifest.json"
_MANIFEST_VERSION = 1
_SKIP_DIRS = {"__pycache__", "work", ".git"}


def _hash_file(h: "hashlib._Hash", path: Path, label: str) -> None:
    h.update(label.encode("utf-8") + b"\0")
    data = path.read_bytes()
    if path.suffix.lower() in {".py", ".json", ".txt", ".md", ".toml"}:
        # Normalize line endings so a git checkout (autocrlf) does not invalidate finished shards.
        data = data.replace(b"\r\n", b"\n")
    h.update(hashlib.sha256(data).digest())


def _hash_paths(paths: Sequence[Path]) -> str:
    """Stable digest over files; directories are walked recursively (skipping caches and work dirs)."""
    h = hashlib.sha256()
    seen = set()
    for root in paths:
        root = Path(root).resolve()
        if root.is_file():
            files = [root]
        elif root.is_dir():
            files = sorted(
                p for p in root.rglob("*")
                if p.is_file() and not (_SKIP_DIRS & set(p.relative_to(root).parts[:-1]))
            )
        else:
            h.update(f"missing:{root.as_posix()}".encode("utf-8"))
            continue
        for f in files:
            if f in seen:
                continue
            seen.add(f)
            _hash_file(h, f, f.name if root.is_file() else f.relative_to(root).as_posix())
    return h.hexdigest()


def _module_file(fn_or_spec: Union[Callable, str]) -> Optional[Path]:
    mod_name = fn_or_spec.__module__ if callable(fn_or_spec) else str(fn_or_spec).split(":", 1)[0]
    mod = sys.modules.get(mod_name)
    if mod is not None and getattr(mod, "__file__", None):
        return Path(mod.__file__).resolve()
    try:
        spec = importlib.util.find_spec(mod_name)
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin and spec.origin not in ("built-in", "frozen"):
        return Path(spec.origin).resolve()
    return None


def compute_render_fingerprint(
    render_fn: Union[Callable, str],
    context: Optional[Dict[str, Any]],
    settings: Dict[str, Any],
    fingerprint_paths: Sequence[Union[str, Path]] = (),
) -> Dict[str, Any]:
    """
    Fingerprint everything that determines the pixels of rendered shards:
    - `*.py` files next to the frame function's module, plus its `assets/` folder if present
    - the whole `cinekit` package source
    - any extra `fingerprint_paths` (files or folders, e.g. shared assets or voice WAVs)
    - the JSON-serialized `context`, render `settings`, and numpy/Pillow versions
    """
    import numpy
    import PIL

    fn_spec = render_fn if isinstance(render_fn, str) else f"{render_fn.__module__}:{render_fn.__qualname__}"
    mod_file = _module_file(render_fn)
    code_paths: List[Path] = [Path(__file__).resolve().parent]
    if mod_file is not None:
        code_paths += sorted(mod_file.parent.glob("*.py"))
        if (mod_file.parent / "assets").is_dir():
            code_paths.append(mod_file.parent / "assets")
    else:
        print(f"[cinekit] Warning: cannot locate source of {fn_spec!r}; resume fingerprint excludes episode code", flush=True)

    ctx_json = json.dumps(context or {}, sort_keys=True, ensure_ascii=False, default=repr)
    parts = {
        "fn_spec": str(fn_spec).replace("__main__:", ""),
        "code": _hash_paths(code_paths),
        "extra": _hash_paths([Path(p) for p in fingerprint_paths]) if fingerprint_paths else "",
        "context": hashlib.sha256(ctx_json.encode("utf-8")).hexdigest(),
        "settings": settings,
        "libs": {"numpy": numpy.__version__, "pillow": PIL.__version__},
    }
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()
    return {"version": _MANIFEST_VERSION, "fingerprint": digest, "components": parts}


def _manifest_mismatch(old: Dict[str, Any], new: Dict[str, Any]) -> List[str]:
    if old.get("version") != new["version"]:
        return ["manifest version"]
    oc, nc = old.get("components", {}), new["components"]
    return [k for k in nc if oc.get(k) != nc[k]] or (["fingerprint"] if old.get("fingerprint") != new["fingerprint"] else [])


def _resolve_callable(fn_or_spec: Union[Callable, str], search_dirs: Sequence[str]) -> Callable:
    for d in search_dirs:
        if d and d not in sys.path:
            sys.path.insert(0, d)
    if callable(fn_or_spec):
        return fn_or_spec
    if ":" not in fn_or_spec:
        raise ValueError(f"Expected callable or 'module:func_name', got {fn_or_spec!r}")
    mod_name, attr_name = fn_or_spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)


def _render_shard_worker(args) -> Tuple[int, int, float, str]:
    (
        shard_idx,
        start_frame,
        end_frame,
        fps,
        width,
        height,
        crf,
        preset,
        parts_dir_str,
        fn_spec,
        search_dirs,
        context,
    ) = args

    render_fn = _resolve_callable(fn_spec, search_dirs)
    parts_dir = Path(parts_dir_str)
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_path = parts_dir / f"part_{shard_idx:02d}.mp4"

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-threads", "2",
        "-pix_fmt", "yuv420p",
        str(part_path),
    ]
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    count = end_frame - start_frame
    try:
        for frame_idx in range(start_frame, end_frame):
            t = frame_idx / float(fps)
            img = render_fn(t, context)
            if img.mode != "RGB":
                img = img.convert("RGB")
            if img.size != (width, height):
                img = img.resize((width, height), Image.Resampling.LANCZOS)
            proc.stdin.write(img.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"Shard {shard_idx} FFmpeg exited with code {ret}")
    return shard_idx, count, time.time() - t0, str(part_path)


def render_previews(
    render_fn: Callable[[float, Dict[str, Any]], Image.Image],
    beats: Sequence[Tuple[str, float]],
    out_dir: Union[str, Path],
    context: Optional[Dict[str, Any]] = None,
    thumb_size: Tuple[int, int] = (640, 360),
    make_contact_sheet: bool = True,
) -> Path:
    """
    Rapidly render keyframe previews for visual inspection before committing to a full render.
    `beats`: sequence of `(label, timestamp_seconds)`.
    Returns path to the contact sheet (or preview directory if contact sheet is disabled).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = context or {}
    thumbs: List[Image.Image] = []
    t0 = time.time()

    for name, ts in beats:
        prev_tags = _set_active_capture_tag(f"{name}@{float(ts):.1f}s")
        try:
            img = render_fn(float(ts), ctx)
        finally:
            _restore_active_capture_tags(prev_tags)
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(out_dir / f"{name}.jpg", quality=92)
        if make_contact_sheet:
            thumbs.append(img.resize(thumb_size, Image.Resampling.LANCZOS))

    elapsed = time.time() - t0
    print(f"[cinekit] Rendered {len(beats)} previews in {elapsed:.2f}s ({len(beats)/max(0.01, elapsed):.2f} fps)")

    if make_contact_sheet and thumbs:
        cols = math.ceil(math.sqrt(len(thumbs)))
        rows = math.ceil(len(thumbs) / cols)
        tw, th = thumb_size
        sheet = Image.new("RGB", (tw * cols, th * rows), (6, 8, 14))
        for i, im in enumerate(thumbs):
            r, c = divmod(i, cols)
            sheet.paste(im, (c * tw, r * th))
        sheet_path = out_dir / "contact_sheet.jpg"
        sheet.save(sheet_path, quality=92)
        return sheet_path
    return out_dir


def render_video(
    render_fn: Union[Callable[[float, Dict[str, Any]], Image.Image], str],
    duration: float,
    out_mp4: Union[str, Path],
    work_dir: Union[str, Path],
    audio_path: Optional[Union[str, Path]] = None,
    context: Optional[Dict[str, Any]] = None,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    crf: int = 17,
    preset: str = "fast",
    audio_codec: str = "copy",
    workers: Optional[int] = None,
    shards: Optional[int] = None,
    resume: bool = True,
    cleanup_parts: bool = True,
    search_dirs: Optional[Sequence[Union[str, Path]]] = None,
    fingerprint_paths: Sequence[Union[str, Path]] = (),
) -> Path:
    """
    Render a Full HD video across multiple processes with zero frame-IPC overhead and lossless concat.
    `render_fn` may be a top-level importable function or `'module_name:func_name'` string taking `(t, context)`.
    `audio_codec`: `"copy"` (default, keeps input AAC/MP3), `"mp3"` (VS Code preview-friendly 256k MP3),
    or `"aac"` (universal 256k AAC).
    `resume`: reuse finished shards from an interrupted run, but only if `parts/render_manifest.json`
    matches the current fingerprint (see `compute_render_fingerprint`); otherwise stale shards are discarded.
    `fingerprint_paths`: extra files/folders whose changes must invalidate finished shards.
    """
    out_mp4 = Path(out_mp4)
    work_dir = Path(work_dir)
    parts_dir = work_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    cpu_n = os.cpu_count() or 8
    n_workers = workers if workers is not None else min(10, max(2, cpu_n - 2))
    total_frames = int(math.ceil(duration * fps))
    n_shards = shards if shards is not None else min(total_frames, max(1, n_workers * 2))
    # Avoid tiny shards for short clips
    if total_frames < 120:
        n_shards = min(n_shards, max(1, total_frames // 30))

    s_dirs = [str(Path(d).resolve()) for d in (search_dirs or ())]
    if callable(render_fn):
        fn_spec: Union[Callable, str] = f"{render_fn.__module__}:{render_fn.__qualname__}"
        mod = sys.modules.get(render_fn.__module__)
        if mod is not None and getattr(mod, "__file__", None):
            mod_dir = str(Path(mod.__file__).resolve().parent)
            if mod_dir not in s_dirs:
                s_dirs.append(mod_dir)
    else:
        fn_spec = render_fn

    for d in s_dirs:
        if d not in sys.path:
            sys.path.insert(0, d)
    manifest = compute_render_fingerprint(
        render_fn,
        context,
        {"fps": fps, "width": width, "height": height, "crf": crf, "preset": preset,
         "total_frames": total_frames, "n_shards": n_shards},
        fingerprint_paths,
    )
    manifest_path = parts_dir / MANIFEST_NAME
    old_parts = sorted(parts_dir.glob("part_*.mp4"))
    if old_parts:
        reason = ""
        if not resume:
            reason = "resume disabled"
        elif not manifest_path.exists():
            reason = "no render_manifest.json (legacy or foreign shards)"
        else:
            try:
                changed = _manifest_mismatch(json.loads(manifest_path.read_text(encoding="utf-8")), manifest)
            except (OSError, ValueError):
                changed = ["unreadable manifest"]
            if changed:
                reason = "changed: " + ", ".join(changed)
        if reason:
            print(f"  [resume] Discarding {len(old_parts)} stale shard(s) ({reason})", flush=True)
            for p in old_parts:
                p.unlink()
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    base, rem = divmod(total_frames, n_shards)
    tasks = []
    cur = 0
    for i in range(n_shards):
        sz = base + (1 if i < rem else 0)
        tasks.append((i, cur, cur + sz, fps, width, height, crf, preset, str(parts_dir), fn_spec, s_dirs, context or {}))
        cur += sz

    print(
        f"[cinekit] Rendering {total_frames}f ({duration:.2f}s @ {fps}fps, {width}x{height}) "
        f"with {n_workers} workers across {n_shards} shards -> {out_mp4}",
        flush=True,
    )
    t0 = time.time()
    shard_files: Dict[int, str] = {}
    pending = []
    done_frames = 0

    for task in tasks:
        idx, sf, ef = task[0], task[1], task[2]
        exp_cnt = ef - sf
        part_p = parts_dir / f"part_{idx:02d}.mp4"
        reused = False
        if resume and part_p.exists() and part_p.stat().st_size > 0:
            try:
                out = subprocess.check_output(
                    [
                        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(part_p),
                    ],
                    text=True,
                ).strip()
                if out and int(out) == exp_cnt:
                    shard_files[idx] = str(part_p)
                    done_frames += exp_cnt
                    reused = True
                    print(f"  [resume] Shard {idx:02d} verified ({exp_cnt}f)", flush=True)
            except Exception:
                pass
        if not reused:
            pending.append(task)

    if pending:
        if len(pending) == 1 or n_workers <= 1:
            for task in pending:
                idx, cnt, dt, ppath = _render_shard_worker(task)
                shard_files[idx] = ppath
                done_frames += cnt
                print(f"  Shard {idx:02d}/{n_shards-1:02d} done ({cnt}f in {dt:.1f}s) | {100*done_frames/total_frames:5.1f}%", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=min(n_workers, len(pending))) as ex:
                futs = [ex.submit(_render_shard_worker, task) for task in pending]
                for fut in as_completed(futs):
                    idx, cnt, dt, ppath = fut.result()
                    shard_files[idx] = ppath
                    done_frames += cnt
                    print(f"  Shard {idx:02d}/{n_shards-1:02d} done ({cnt}f in {dt:.1f}s) | {100*done_frames/total_frames:5.1f}%", flush=True)

    concat_txt = parts_dir / "concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{Path(shard_files[i]).resolve().as_posix()}'" for i in range(n_shards)),
        encoding="utf-8",
    )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "warning", "-f", "concat", "-safe", "0", "-i", str(concat_txt)]
    if audio_path is not None:
        ac = (audio_codec or "copy").lower()
        if ac == "mp3":
            a_flags = ["-c:a", "libmp3lame", "-b:a", "256k"]
        elif ac == "aac":
            a_flags = ["-c:a", "aac", "-b:a", "256k"]
        else:
            a_flags = ["-c:a", "copy"]
        cmd += ["-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", *a_flags, "-shortest"]
    else:
        cmd += ["-c:v", "copy"]
    cmd += ["-movflags", "+faststart", str(out_mp4)]
    subprocess.run(cmd, check=True)

    if cleanup_parts and out_mp4.exists() and out_mp4.stat().st_size > 1024:
        import shutil
        shutil.rmtree(parts_dir, ignore_errors=True)

    print(f"[cinekit] Done! {out_mp4} finished in {time.time() - t0:.1f}s", flush=True)
    return out_mp4
