"""
Preview, reference-anchored QA review packet builder, and sharded 1080p AAC MP4 renderer
with embedded FFmpeg chapter metadata for:
S1E05 "费雪、方差分析与 F 分布" (钟形之外 · BeyondTheBell)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cinekit as ck
from scenes import SCENE_TITLES, build_scene_spans, render_frame

WORK_DIR = HERE / "work" / "expanded"
OUT_MP4 = HERE / "费雪方差分析与F分布_S1E05_完整推导版.mp4"
ANCHOR_DIR = ROOT / "out" / "minimal_cinema" / "anchors"


def _representative_beats(manifest: dict):
    """Pick 12 key beats covering every scene and major mathematical climax."""
    segs = {s["id"]: s for s in manifest["segments"]}
    mid = lambda sid, f=0.68: round(segs[sid]["start"] + (segs[sid]["end"] - segs[sid]["start"]) * f, 3)
    return [
        ("01_fisher_rothamsted", mid("01_02", 0.60)),
        ("02_fwer_explosion", mid("01_04", 0.72)),
        ("03_ss_decomposition", mid("02_04", 0.78)),
        ("04_ss_identity", mid("02_05", 0.72)),
        ("05_orthogonal_geom", mid("03_04", 0.72)),
        ("06_mean_squares", mid("04_04", 0.75)),
        ("13_anova_example", mid("A_07")),
        ("07_f_distribution", mid("05_05", 0.75)),
        ("14_f_p_value", mid("B_03")),
        ("15_f_conclusion", mid("B_06")),
        ("08_rcbd_blocking", mid("06_03", 0.75)),
        ("09_fisher_principles", mid("06_04", 0.72)),
        ("16_block_example", mid("C_07")),
        ("10_ai_ablation", mid("07_03", 0.72)),
        ("11_biostats_rct", mid("08_03", 0.75)),
        ("12_finale", mid("09_02", 0.60)),
    ]


def _write_chapters_ffmeta(manifest: dict) -> Path:
    spans = build_scene_spans(manifest)
    entries = []
    for name, st, en, _ in spans:
        start_ms = round(st * 1000.0)
        end_ms = round(en * 1000.0)
        title = SCENE_TITLES[name]
        entries.append(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={start_ms}\nEND={end_ms}\ntitle={title}\n")
    ffmeta = WORK_DIR / "chapters.ffmeta"
    ffmeta.write_text(";FFMETADATA1\n" + "".join(entries), encoding="utf-8")
    return ffmeta


def run_previews_and_qa(round_idx: int = 1):
    manifest = json.loads((WORK_DIR / "audio_manifest.json").read_text(encoding="utf-8"))
    ctx = {"manifest": manifest}
    beats = _representative_beats(manifest)
    preview_dir = WORK_DIR / "previews"
    sheet = ck.render_previews(render_frame, beats, preview_dir, context=ctx)
    print(f"[anova] Contact sheet -> {sheet}")

    all_texts = [s["subtitle"] for s in manifest["segments"]] + [
        "Ronald A. Fisher 1890–1962 Rothamsted 1919 洛桑实验站",
        "两两 t 检验 假阳性概率 费雪的破局 全局统计量",
        "观测值 X 总偏差 组间 组内 方差分析核心恒等式",
        "高维向量 组间子空间 严格正交 高维勾股定理 自由度",
        "平均每份自由度的方差能量 组内均方 MSW 组间均方 MSB 真处理信号",
        "George W. Snedecor (1934) 右尾拒绝域 观测 F 拒绝 H0",
        "洛桑麦田 随机区组 剥离土壤肥力梯度 重复 随机化 区组化",
        "AI 消融实验 配置差距 随机种子波动 评测准确率",
        "二期临床剂量探索 多中心区组设计 安慰剂 低剂量 中剂量 高剂量",
        "用九个数算完一次 ANOVA 教学算例 甲 乙 丙 总均值 平方和 自由度 均方",
        "右尾放大 F ≥ 5.14 临界值 观测值 判定规则 独立实验单位 残差分布 方差齐性 Tukey 3 对待检组对",
        "区组把哪部分噪声拿走了 低肥力 中肥力 高肥力 行均值 列均值 处理平方和 区组平方和 误差平方和",
        "方差分析不轻信均值的差距 钟形之外 BeyondTheBell",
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
            "所有数学公式必须清晰无重叠、无出框、无豆腐块（真分式、hat、bar、上标下标排版严谨），语义色清晰。",
            "左右视觉图与右侧公式推导之间必须有明确呼吸留白，严禁文字压线、公式压图、标注撞坐标轴或小 σ 遮挡关键内容。",
            "字幕稳居底部安全带且绝不与图表或公式碰撞；终章金句屏无重复底部字幕。",
        ],
        context_notes="《费雪、方差分析与 F 分布》（钟形之外 BeyondTheBell S1E05，12 幕完整推导版）。",
    )
    print(f"[anova] Anchored critic review packet (Round {round_idx}) -> {packet['critic_prompt']}")


def run_final_render(workers: int = 8, resume: bool = True):
    manifest = json.loads((WORK_DIR / "audio_manifest.json").read_text(encoding="utf-8"))
    dur = float(manifest["total_duration"])
    if not 600 <= dur <= 720:
        raise ValueError(f"S1E05 完整推导版旁白时长 {dur:.2f}s，应为 600–720s。")
    audio_path = WORK_DIR / "soundtrack.m4a"
    if not audio_path.exists():
        raise FileNotFoundError(f"Soundtrack missing: {audio_path}. Run generate_audio.py first.")

    raw_mp4 = WORK_DIR / "episode_raw.mp4"
    ck.render_video(
        "scenes:render_frame",
        duration=dur,
        out_mp4=raw_mp4,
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
    ffmeta = _write_chapters_ffmeta(manifest)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(raw_mp4), "-i", str(ffmeta),
            "-map", "0:v", "-map", "0:a", "-map_metadata", "1", "-map_chapters", "1",
            "-c", "copy", "-movflags", "+faststart", str(OUT_MP4),
        ],
        check=True,
    )
    hard_final = ck.run_hard_audit(
        stage="final",
        mp4_path=OUT_MP4,
        duration=dur,
        expected_size=(1920, 1080),
        expected_fps=30,
    )
    print(hard_final.to_markdown())
    assert hard_final.passed, f"Final MP4 hard audit failed: {hard_final.to_dict()}"
    print(f"[anova] Final AAC release MP4 with chapters verified -> {OUT_MP4}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previews", action="store_true", help="Render 12 keyframe previews + contact sheet + QA packet")
    parser.add_argument("--round", type=int, default=1, help="Review round index")
    parser.add_argument("--render", action="store_true", help="Render final 1080p AAC MP4 with chapters")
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
