"""
Preview, reference-anchored QA review packet builder, and sharded 1080p MP4 renderer for:
"大数定律的推导：伯努利的二十年执念与切比雪夫的三行绝杀"
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root (episodes/<ep>/file.py)
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cinekit as ck
from scenes import build_scene_spans, render_frame

WORK_DIR = HERE / "work"
OUT_MP4 = HERE / "大数定律的推导_小sigma主讲版.mp4"
ANCHOR_DIR = ROOT / "out" / "minimal_cinema" / "anchors"


def _representative_beats(manifest: dict):
    """Pick 9 high-information beats spanning all 6 acts (including key derivation transitions)."""
    segs = {s["id"]: s for s in manifest["segments"]}
    mid = lambda sid, f=0.62: round(segs[sid]["start"] + (segs[sid]["end"] - segs[sid]["start"]) * f, 3)
    return [
        ("01_bernoulli_urn", mid("01_03", 0.55)),
        ("02_walks_mid", mid("02_02", 0.55)),
        ("03_walks_book", mid("02_03", 0.65)),
        ("04_chebyshev", mid("03_03", 0.65)),
        ("05_proof_tails", mid("04_02", 0.65)),
        ("06_proof_done", mid("04_04", 0.70)),
        ("07_shrink_mid", mid("05_02", 0.75)),
        ("08_shrink_needle", mid("05_04", 0.72)),
        ("09_finale", mid("06_02", 0.55)),
    ]


def run_previews_and_qa(round_idx: int = 1):
    manifest = json.loads((WORK_DIR / "audio_manifest.json").read_text(encoding="utf-8"))
    ctx = {"manifest": manifest}
    beats = _representative_beats(manifest)
    preview_dir = WORK_DIR / "previews"
    sheet = ck.render_previews(render_frame, beats, preview_dir, context=ctx)
    print(f"[lln] Contact sheet -> {sheet}")

    all_texts = [s["subtitle"] for s in manifest["segments"]] + [
        "Jacob Bernoulli 1654 - 1705",
        "Pafnuty Chebyshev 1821 - 1894",
        "抽样越多，频率就一定等于真相吗？",
        "《猜度术》 Ars Conjectandi · 1713",
        "跑偏尾部 安全区（舍去）",
        "方差定义：全空间偏差平方加权 仅留红尾：舍去非负安全区",
        "独立同分布样本均值 独立性抵消交叉项，方差除以 n 代入切比雪夫不等式 · 大数定律证毕",
        "单次随机不可预测，无穷重复必将显露秩序。",
    ]

    hard = ck.run_hard_audit(
        stage="preview",
        texts=all_texts,
        segments=manifest["segments"],
        preview_dir=preview_dir,
        render_fn=render_frame,
        duration=float(manifest["total_duration"]),
        context=ctx,
        has_subtitle=True,
    )
    print(hard.to_markdown())

    refs = sorted(ANCHOR_DIR.glob("*.jpg")) if ANCHOR_DIR.exists() else []
    media_paths = [sheet] + sorted(p for p in preview_dir.glob("*.jpg") if p.stem != "contact_sheet")
    packet = ck.build_review_packet(
        stage="preview",
        media_paths=media_paths,
        hard_audit=hard,
        out_dir=WORK_DIR / "review",
        round_idx=round_idx,
        target_score=8.5,
        min_dim_score=7.8,
        reference_images=refs,
        style_rules=[
            "必须严格遵循 3Blue1Brown 极简无框纯黑舞台美学：零玻璃卡片、零网格噪底、零多余顶部 HUD 标题栏。",
            "历史人物油画肖像必须无边框、无圆角、以超宽丝滑渐变羽化融进纯黑舞台，且顶部衬线人名与生卒年份清晰居中不压头。",
            "所有数学公式必须为出版级真分式/正斜体/语义着色（σ红、ε金、n冰蓝），严禁公式压线、压坐标轴、出框或出现豆腐块。",
            "画面留白克制、信息层级主次分明，字幕严格稳居底部安全带且不与公式/坐标轴碰撞。",
        ],
        context_notes="《大数定律的推导：伯努利的二十年执念与切比雪夫的三行绝杀》（3Blue1Brown 无框纯黑电影风，6 幕 9 关键帧预览）。",
    )
    print(f"[lln] Anchored critic review packet (Round {round_idx}) -> {packet['critic_prompt']}")


def run_final_render(workers: int = 8, resume: bool = True):
    manifest = json.loads((WORK_DIR / "audio_manifest.json").read_text(encoding="utf-8"))
    dur = float(manifest["total_duration"])
    audio_path = WORK_DIR / "soundtrack.m4a"
    if not audio_path.exists():
        raise FileNotFoundError(f"Soundtrack missing: {audio_path}. Run generate_audio.py first.")

    out_mp4 = ck.render_video(
        "scenes:render_frame",
        duration=dur,
        out_mp4=OUT_MP4,
        work_dir=WORK_DIR,
        audio_path=audio_path,
        context={"manifest": manifest},
        width=1920,
        height=1080,
        fps=30,
        crf=17,
        preset="fast",
        workers=workers,
        resume=resume,
        search_dirs=[ROOT, HERE],
    )
    hard_final = ck.run_hard_audit(
        stage="final",
        mp4_path=out_mp4,
        duration=dur,
        expected_size=(1920, 1080),
        expected_fps=30,
    )
    print(hard_final.to_markdown())
    assert hard_final.passed, f"Final MP4 hard audit failed: {hard_final.to_dict()}"
    print(f"[lln] Final video verified & ready -> {out_mp4}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previews", action="store_true", help="Render 9 keyframe previews + contact sheet + anchored QA packet")
    parser.add_argument("--round", type=int, default=1, help="Review round index")
    parser.add_argument("--render", action="store_true", help="Render final 1080p MP4 with audio")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.previews:
        run_previews_and_qa(round_idx=args.round)
    if args.render:
        run_final_render(workers=args.workers, resume=not args.no_resume)
    if not args.previews and not args.render:
        run_previews_and_qa(round_idx=args.round)


if __name__ == "__main__":
    main()
