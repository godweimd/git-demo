"""Animate, audit, generate cover, and export the full CineKit S3E07 episode.

Usage (from repository root):
    python -m episodes.S3E07_adaptive_trials_bandits.episode_audio
    python -m episodes.S3E07_adaptive_trials_bandits.render_episode --stills
    python -m episodes.S3E07_adaptive_trials_bandits.render_episode --cover
    python -m episodes.S3E07_adaptive_trials_bandits.render_episode --audit-preview
    python -m episodes.S3E07_adaptive_trials_bandits.render_episode
    python -m episodes.S3E07_adaptive_trials_bandits.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import ImageDraw

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_bandit_arena_sim,
    draw_explore_exploit,
    draw_lai_robbins_limit,
    draw_thompson_1933,
    draw_thompson_sampling,
    draw_ucb_derivation,
    draw_ucb_regret_proof,
)
from .scenes_act3_4 import (
    draw_ai_llm_routing,
    draw_clinical_ethics_ecmo,
    draw_ispy2_platform,
    draw_outro,
    draw_season3_finale_takeaway,
)
from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    HEIGHT,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    WIDTH,
    aa_overlay,
    beta_pdf_grid,
    draw_dashed_line,
    draw_glow_polyline_hi,
    formula,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S3E07_自适应临床试验与多臂老虎机_钟形之外.mp4"

TITLES = {
    "thompson_1933": "1933 沉睡八十年的论文",
    "explore_exploit": "多臂老虎机与累积遗憾",
    "lai_robbins_limit": "Lai–Robbins 对数下界",
    "ucb_derivation": "面对不确定保持乐观：UCB1",
    "ucb_regret_proof": "UCB1 有限时间遗憾证明",
    "thompson_sampling": "汤普森采样与 Beta 共轭",
    "bandit_arena_sim": "五千轮竞技场实测对决",
    "ai_llm_routing": "AI 推荐、大模型路由与树搜索",
    "clinical_ethics_ecmo": "救人与求真：ECMO 警示",
    "ispy2_platform": "篮式、伞式与 I-SPY 2 平台",
    "season3_finale_takeaway": "第三季终章：一张蓝图",
    "outro": "结语",
}

DRAWERS = {
    "thompson_1933": draw_thompson_1933,
    "explore_exploit": draw_explore_exploit,
    "lai_robbins_limit": draw_lai_robbins_limit,
    "ucb_derivation": draw_ucb_derivation,
    "ucb_regret_proof": draw_ucb_regret_proof,
    "thompson_sampling": draw_thompson_sampling,
    "bandit_arena_sim": draw_bandit_arena_sim,
    "ai_llm_routing": draw_ai_llm_routing,
    "clinical_ethics_ecmo": draw_clinical_ethics_ecmo,
    "ispy2_platform": draw_ispy2_platform,
    "season3_finale_takeaway": draw_season3_finale_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S3E07
STILL_BEATS = [
    ("01_thompson_alloc", "thompson_1933", 2),
    ("02_bandit_timeline", "thompson_1933", 3),
    ("03_explore_exploit", "explore_exploit", 3),
    ("04_lai_robbins", "lai_robbins_limit", 2),
    ("05_ucb_derivation", "ucb_derivation", 3),
    ("06_ucb_proof", "ucb_regret_proof", 3),
    ("07_thompson_beta", "thompson_sampling", 3),
    ("08_bandit_arena", "bandit_arena_sim", 2),
    ("09_ai_llm_routing", "ai_llm_routing", 3),
    ("10_clinical_ecmo", "clinical_ethics_ecmo", 2),
    ("11_ispy2_platform", "ispy2_platform", 3),
    ("12_s3_finale", "season3_finale_takeaway", 1),
    ("13_outro", "outro", 1),
]


def render_frame(t, context):
    return render_scene_frame(t, context, TITLES, DRAWERS)


def render_cover():
    """Render a clean 1280x720 3B1B dark-stage Season 3 Finale cover (cover.jpg)."""
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image

    # Top branding
    label(draw, (84, 58), "钟形之外", 26, WHITE, "serif_heavy")
    label(draw, (220, 62), "S3E07 · 第三季终章 · 自适应临床试验与多臂老虎机", 20, BLUE, "sans_bold")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 152), "明知新药更有效，", 56, WHITE, "serif_heavy")
    label(draw, (84, 228), "还要平分病人吗？", 56, GOLD, "serif_heavy")
    label(draw, (84, 320), "从 1933 汤普森采样、UCB1 遗憾界到大模型路由与 I-SPY 2", 22, MUTED, "sans")

    # Signature glowing UCB1 formula
    formula(draw, (84, 412), r"UCB_a(t) = \hat{\mu}_a + \sqrt{\frac{2\ln t}{N_a}}", 30, MINT, anchor="lm")

    # Bottom tags
    label(draw, (84, 514), "多臂老虎机   ·   汤普森采样   ·   UCB1 证明   ·   LLM 在线路由   ·   I-SPY 2 抗癌", 18, BLUE, "sans_bold")

    # Right hero visual: Glowing 3-Arm Beta Posterior Evolution Curves
    bx0, by0, bx1, by1 = 758, 166, 1172, 444
    xs = np.linspace(0.02, 0.98, 220)
    p1 = beta_pdf_grid(32, 15, xs)
    p2 = beta_pdf_grid(6, 10, xs)
    p3 = beta_pdf_grid(4, 11, xs)
    ymax = float(np.max(p1)) * 1.12

    def _paint_hero_betas(d, m, s):
        d.line((*m(bx0, by1), *m(bx1, by1)), fill=(*FAINT, 220), width=max(2, int(2.2 * s)))
        for pdf, col_rgb, w_l in ((p3, CORAL, 2.4), (p2, BLUE, 2.6), (p1, MINT, 3.8)):
            pts = [m(bx0 + (bx1 - bx0) * float(xv), by1 - (by1 - by0) * float(yv / ymax)) for xv, yv in zip(xs, pdf)]
            d.polygon(pts + [m(bx1, by1), m(bx0, by1)], fill=(*col_rgb, 40 if col_rgb == MINT else 22))
            draw_glow_polyline_hi(d, pts, col_rgb, s, width=w_l, alpha=250, glow=(col_rgb == MINT))
        # Sampling pin at winning arm peak
        sx = bx0 + (bx1 - bx0) * 0.68
        draw_dashed_line(d, m(sx, by1), m(sx, by0 + 18), (*GOLD, 220), width=max(2, int(2.2 * s)), dash=int(8 * s), gap=int(6 * s))
        d.ellipse((*m(sx - 7, by1 - 7), *m(sx + 7, by1 + 7)), fill=(*GOLD, 255))

    aa_overlay(draw, (746, 154, 1184, 460), _paint_hero_betas)
    label(draw, (1040, 158), "最优臂后验尖峰", 18, MINT, role="sans_bold", anchor="mm")
    label(draw, (965, 470), "Beta(1+S, 1+F) 后验实时动态分配", 18, GOLD, role="sans_bold", anchor="mm")

    # Little Sigma mascot in bottom right corner
    image = ck.draw_sigma_creature(
        image,
        (1162, 626),
        scale=0.62,
        t=1.2,
        mood="eureka",
        look_at=(965, 300),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)
    return out


def export_with_chapters(video, segments, duration):
    starts = [(cue["scene"], round(cue["start"] * 1000)) for cue in segments if cue["step"] == 0]
    starts[0] = (starts[0][0], 0)
    ends = [ms for _, ms in starts[1:]] + [round(duration * 1000)]
    metadata = WORK / "chapters.ffmeta"
    entries = [
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={start}\nEND={end}\ntitle={TITLES[scene]}\n"
        for (scene, start), end in zip(starts, ends)
    ]
    metadata.write_text(";FFMETADATA1\n" + "".join(entries), encoding="utf-8")
    out = HERE / FINAL_MP4_NAME
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video),
            "-i", str(metadata),
            "-map", "0:v", "-map", "0:a",
            "-map_metadata", "1", "-map_chapters", "1",
            "-c", "copy", "-movflags", "+faststart",
            str(out),
        ],
        check=True,
    )
    return out


def collect_visible_texts(segments):
    texts = list(TITLES.values())
    texts.extend(cue["subtitle"] for cue in segments)
    texts.extend([
        "钟形之外", "S3E07",
        "1933 沉睡八十年的论文",
        "多臂老虎机与累积遗憾",
        "信息论天花板：Lai–Robbins 下界",
        "面对不确定保持乐观：UCB1 推导",
        "三行绝杀：UCB1 对数遗憾证明",
        "汤普森采样：Beta 后验的优雅之舞",
        "五千轮竞技场：五大策略实测",
        "AI 与大模型里的多臂老虎机",
        "救人与求真：自适应试验的双刃剑",
        "抗癌临床革命：篮式、伞式与 I-SPY 2",
        "一张蓝图，三个世界 · 第三季终章",
        "“探索是为了不放过更好的可能，",
        "利用是为了不辜负已知的真理。”",
    ])
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cover", action="store_true", help="Render 1280x720 episode cover.jpg")
    parser.add_argument("--stills", action="store_true", help="Render keyframe previews + contact sheet")
    parser.add_argument("--audit-preview", action="store_true", help="Run preview hard audit + build critic packet")
    parser.add_argument("--round", type=int, default=1, help="Critic review round index")
    parser.add_argument("--audit-final", action="store_true", help="Run final MP4 hard audit + build final critic packet")
    args = parser.parse_args()

    if args.cover:
        render_cover()
        if not (args.stills or args.audit_preview or args.audit_final):
            return

    manifest = json.loads((WORK / "audio_manifest.json").read_text(encoding="utf-8"))
    duration = manifest["total_duration"]
    segments = manifest["segments"]
    context = {"segments": segments, "starts": [s["start"] for s in segments], "duration": duration}

    if args.stills or args.audit_preview:
        by_key = {(cue["scene"], cue["step"]): cue for cue in segments}
        beats = []
        for name, sc, st in STILL_BEATS:
            cue = by_key[(sc, st)]
            ts = cue["start"] + min(cue["duration"] * 0.78, max(2.0, cue["duration"] - 0.35))
            beats.append((name, ts))
        stills_dir = WORK / "stills"
        sheet = ck.render_previews(render_frame, beats, stills_dir, context=context, thumb_size=(480, 270))
        print(f"Contact sheet: {sheet}", flush=True)

        if args.audit_preview:
            hard = ck.run_hard_audit(
                stage="preview",
                texts=collect_visible_texts(segments),
                segments=segments,
                preview_dir=stills_dir,
                render_fn=render_frame,
                duration=duration,
                context=context,
            )
            print(hard.to_markdown(), flush=True)
            media_paths = [sheet] + sorted(p for p in stills_dir.glob("*.jpg") if p.stem != "contact_sheet")
            s3e04_stills = HERE.parent / "S3E04_survival_analysis" / "work" / "episode" / "stills"
            s3e06_stills = HERE.parent / "S3E06_causal_inference_simpson_paradox" / "work" / "episode" / "stills"
            refs = []
            for cand_dir, names in (
                (s3e06_stills, ("contact_sheet.jpg",)),
                (s3e04_stills, ("contact_sheet.jpg",)),
            ):
                if cand_dir.is_dir():
                    for ref_name in names:
                        rp = cand_dir / ref_name
                        if rp.is_file() and rp not in refs:
                            refs.append(rp)
            packet = ck.build_review_packet(
                stage="preview",
                media_paths=media_paths,
                hard_audit=hard,
                out_dir=WORK / "review",
                round_idx=args.round,
                target_score=8.8,
                min_dim_score=8.0,
                reference_images=refs[:2],
                style_rules=[
                    "纯黑极简舞台（3Blue1Brown 风格），绝不出现廉价卡片盒或杂乱背景。",
                    "所有数学公式、图注、坐标轴刻度必须无重叠、无截断、无缺字豆腐块，符号语义着色统一。",
                    "右下角小 σ 周围保持绝对净空，不得与任何公式、刻度或图注相撞。",
                    "底部字幕单行 ≤ 24 字，清晰可读，与正文元素保持充分垂直留白。",
                ],
                context_notes=(
                    "S3E07《自适应临床试验与多臂老虎机》（第三季终章）：包含 1933 Thompson Biometrika 论文与动态分配流、"
                    "百年复兴时间轴；三臂老虎机探索-利用与累积遗憾 R(T) 恒等式；1985 Lai-Robbins KL 散度对数遗憾下界；"
                    "Hoeffding → UCB1 零跳步推导与三臂乐观屋顶图；三行绝杀证明 N_a(T) ≤ 8 ln T / Δ² 与红线锁死图；"
                    "汤普森采样 Beta 共轭四阶段真实演化（t=0→15→60→200）；150 场 T=5,000 轮五策略竞技场实测"
                    "（固定 916.5 / 纯贪心 170.4 / ε-贪心 100.9 / UCB1 85.6 / 汤普森 17.5, 最优臂 98.6%）；"
                    "AI 推荐、大模型在线路由（省 75.5% 算力，质量稳守 92.0%）与 MCTS/UCT；"
                    "300 例抗癌仿真对比（固定效能 91.8% vs 无约束 TS 效能腰斩 55.0% vs 约束 RAR 效能 86.5% 且多救 +13.4 人）"
                    "与 1985 Bartlett ECMO 11:1 警示；篮式/伞式/平台试验拓扑与 I-SPY 2 真实数据（帕博利珠单抗 TNBC pCR 60% vs 22%，"
                    "奈拉替尼 HER2+/HR- 56% vs 33%）；第三季七集星图收官与第四季预告。"
                ),
            )
            print(f"Review packet ready: {packet['critic_prompt']}", flush=True)
        return

    if args.audit_final:
        final_mp4 = HERE / FINAL_MP4_NAME
        hard_final = ck.run_hard_audit(
            stage="final",
            texts=collect_visible_texts(segments),
            segments=segments,
            mp4_path=final_mp4,
            duration=duration,
            expected_size=(WIDTH, HEIGHT),
            expected_fps=24,
        )
        print(hard_final.to_markdown(), flush=True)
        proxy_mp4 = WORK / "review_proxy.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(final_mp4),
                "-c:v", "libx264", "-crf", "26", "-preset", "veryfast",
                "-c:a", "copy", "-movflags", "+faststart",
                str(proxy_mp4),
            ],
            check=True,
        )
        packet = ck.build_review_packet(
            stage="final",
            media_paths=[proxy_mp4, WORK / "stills" / "contact_sheet.jpg"],
            hard_audit=hard_final,
            out_dir=WORK / "review_final",
            round_idx=args.round,
            target_score=8.8,
            min_dim_score=8.0,
        )
        print(f"Final review packet ready: {packet['critic_prompt']} (proxy: {proxy_mp4.stat().st_size / 1e6:.1f} MB)", flush=True)
        return

    video = ck.render_video(
        f"episodes.{HERE.name}.render_episode:render_frame",
        duration,
        WORK / "episode.mp4",
        work_dir=WORK / "video",
        audio_path=WORK / "soundtrack.m4a",
        audio_codec="copy",
        context=context,
        width=WIDTH,
        height=HEIGHT,
        fps=24,
        crf=17,
        preset="veryfast",
        workers=8,
        resume=True,
        search_dirs=[HERE.parents[1]],
    )
    out = export_with_chapters(video, segments, duration)
    print(f"Exported final episode: {out}", flush=True)


if __name__ == "__main__":
    main()
