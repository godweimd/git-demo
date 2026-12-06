"""
Preview, reference-anchored QA review packet builder, and sharded 1080p MP4 renderer for:
S1E02 "过拟合的数学起源：一致大数定律" (钟形之外 · BeyondTheBell)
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
from scenes import render_frame

WORK_DIR = HERE / "work"
OUT_MP4 = HERE / "一致大数定律与过拟合_S1E02_钟形之外.mp4"
ANCHOR_DIR = ROOT / "out" / "minimal_cinema" / "anchors"


def _representative_beats(manifest: dict):
    """Pick 12 high-information beats spanning all 9 scenes (every major derivation climax)."""
    segs = {s["id"]: s for s in manifest["segments"]}
    mid = lambda sid, f=0.65: round(segs[sid]["start"] + (segs[sid]["end"] - segs[sid]["start"]) * f, 3)
    return [
        ("01_coins_paradox", mid("01_04", 0.65)),
        ("02_chebyshev_fail", mid("02_04", 0.70)),
        ("03_chernoff_tilt", mid("03_04", 0.70)),
        ("04_hoeffding_lemma", mid("04_04", 0.70)),
        ("05_hoeffding_parabola", mid("04_06", 0.72)),
        ("06_union_bound", mid("05_03", 0.72)),
        ("07_erm_sandwich", mid("05_05", 0.72)),
        ("08_vc_symmetrize", mid("06_04", 0.70)),
        ("09_vc_shatter_bound", mid("06_06", 0.75)),
        ("10_ai_benchmark", mid("07_03", 0.72)),
        ("11_biostats_simon", mid("08_04", 0.72)),
        ("12_finale", mid("09_02", 0.60)),
    ]


def run_previews_and_qa(round_idx: int = 1):
    manifest = json.loads((WORK_DIR / "audio_manifest.json").read_text(encoding="utf-8"))
    ctx = {"manifest": manifest}
    beats = _representative_beats(manifest)
    preview_dir = WORK_DIR / "previews"
    sheet = ck.render_previews(render_frame, beats, preview_dir, context=ctx)
    print(f"[ulln] Contact sheet -> {sheet}")

    all_texts = [s["subtitle"] for s in manifest["segments"]] + [
        "1,000 枚公平硬币阵列 · 角落里的幸运儿 经验风险最小化",
        "有界损失笼子 Popoviciu 方差上界 切比雪夫样本代价 线性 M 彻底失控",
        "切尔诺夫指数升维 两边同套严格递增的指数函数 马尔可夫不等式 独立同分布",
        "Wassily Hoeffding (1963) 倾斜分布 定义对数矩生成函数 二阶泰勒展开 霍夫丁引理证毕",
        "一致置信管道 布尔不等式求和 经验最优性 离上帝视角最优不超",
        "V. N. Vapnik & A. Y. Chervonenkis Moscow 1971 真实样本 幽灵样本 3 点全打散 4 点异或死局",
        "独立测试集的数学本质 公开榜单分 过拟合假高分 反复刷榜 数据污染",
        "Simon et al., JNCI (2003) 美国国家癌症研究所 阴性 阳性 回代法准确率 全新独立病人队列验证 嵌套交叉验证",
        "大数定律能验证一个猜想，却防不住你在百万次巧合里挑选答案。钟形之外 · BeyondTheBell",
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
        target_score=8.8,
        min_dim_score=8.0,
        reference_images=refs,
        style_rules=[
            "必须严格遵循 3Blue1Brown 极简无框纯黑舞台美学：零玻璃卡片、零网格噪底、零多余顶部 HUD 标题栏。",
            "所有硬核公式必须清晰无重叠、无出框、无豆腐块（真分式、根号、hat、binom、sup、argmin 排版严谨），语义色清晰（复杂度红、误差/参数金、样本量冰蓝）。",
            "左右视觉图与右侧公式推导之间必须有明确呼吸留白，严禁文字压线、公式压图、标注撞坐标轴或小 σ 遮挡关键公式/数字。",
            "字幕稳居底部安全带且绝不与图表或公式碰撞；终章金句屏无重复底部字幕。",
        ],
        context_notes="《过拟合的数学起源：一致大数定律》（钟形之外 BeyondTheBell S1E02 硬核推导版，9 幕 12 关键帧预览）。",
    )
    print(f"[ulln] Anchored critic review packet (Round {round_idx}) -> {packet['critic_prompt']}")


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
    print(f"[ulln] Final AAC release MP4 verified & ready -> {out_mp4}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previews", action="store_true", help="Render 12 keyframe previews + contact sheet + QA packet")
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
