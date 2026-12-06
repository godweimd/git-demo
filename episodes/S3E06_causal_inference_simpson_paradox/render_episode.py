"""Animate, audit, generate cover, and export the full CineKit S3E06 episode.

Usage (from repository root):
    python -m episodes.S3E06_causal_inference_simpson_paradox.episode_audio
    python -m episodes.S3E06_causal_inference_simpson_paradox.render_episode --stills
    python -m episodes.S3E06_causal_inference_simpson_paradox.render_episode --cover
    python -m episodes.S3E06_causal_inference_simpson_paradox.render_episode --audit-preview
    python -m episodes.S3E06_causal_inference_simpson_paradox.render_episode
    python -m episodes.S3E06_causal_inference_simpson_paradox.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_backdoor_derivation,
    draw_causal_ladder,
    draw_cornfield_sensitivity,
    draw_dag_structures,
    draw_potential_outcomes,
    draw_simpson_kidney,
    draw_smoking_debate,
)
from .scenes_act3_4 import (
    draw_ai_spurious_ood,
    draw_outro,
    draw_propensity_score_theory,
    draw_rwd_rhc_clinical,
    draw_takeaway,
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
    draw_dag_edge_hi,
    draw_dag_node_hi,
    formula,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S3E06_因果推断与辛普森悖论_钟形之外.mp4"

TITLES = {
    "smoking_debate": "吸烟与肺癌：费雪的世纪质疑",
    "simpson_kidney": "辛普森悖论：肾结石反转之谜",
    "causal_ladder": "朱迪亚·珀尔的因果三阶梯",
    "dag_structures": "因果图三结构：链、叉与碰撞",
    "backdoor_derivation": "图手术与后门调整公式",
    "cornfield_sensitivity": "康菲尔德不等式与未知混杂",
    "potential_outcomes": "潜在结果框架与随机化",
    "ai_spurious_ood": "AI 与大模型的因果盲区",
    "propensity_score_theory": "真实世界数据与倾向性评分",
    "rwd_rhc_clinical": "临床实战：5,735 例右心导管",
    "takeaway": "一张蓝图，三个世界",
    "outro": "结语",
}

DRAWERS = {
    "smoking_debate": draw_smoking_debate,
    "simpson_kidney": draw_simpson_kidney,
    "causal_ladder": draw_causal_ladder,
    "dag_structures": draw_dag_structures,
    "backdoor_derivation": draw_backdoor_derivation,
    "cornfield_sensitivity": draw_cornfield_sensitivity,
    "potential_outcomes": draw_potential_outcomes,
    "ai_spurious_ood": draw_ai_spurious_ood,
    "propensity_score_theory": draw_propensity_score_theory,
    "rwd_rhc_clinical": draw_rwd_rhc_clinical,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S3E06
STILL_BEATS = [
    ("01_smoking_debate", "smoking_debate", 2),
    ("02_history_timeline", "smoking_debate", 3),
    ("03_simpson_kidney", "simpson_kidney", 3),
    ("04_causal_ladder", "causal_ladder", 3),
    ("05_dag_structures", "dag_structures", 3),
    ("06_backdoor_deriv", "backdoor_derivation", 3),
    ("07_cornfield_sens", "cornfield_sensitivity", 2),
    ("08_potential_out", "potential_outcomes", 3),
    ("09_ai_spurious_ood", "ai_spurious_ood", 3),
    ("10_propensity_score", "propensity_score_theory", 3),
    ("11_rwd_rhc_clinical", "rwd_rhc_clinical", 2),
    ("12_takeaway", "takeaway", 1),
    ("13_outro", "outro", 1),
]


def render_frame(t, context):
    return render_scene_frame(t, context, TITLES, DRAWERS)


def render_cover():
    """Render a clean 1280x720 3B1B dark-stage episode cover (cover.jpg)."""
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image

    # Subtle top branding
    label(draw, (84, 58), "钟形之外", 26, WHITE, "serif_heavy")
    label(draw, (220, 62), "S3E06 · 因果推断与辛普森悖论", 20, BLUE, "sans_bold")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 154), "两个分组全赢，", 58, WHITE, "serif_heavy")
    label(draw, (84, 232), "合并后却输了？", 58, GOLD, "serif_heavy")
    label(draw, (84, 326), "相关绝非因果：从费雪质疑、珀尔图手术到倾向性评分", 24, MUTED, "sans")

    # Key glowing equation pill-free
    formula(draw, (84, 418), "P(Y | do(X)) = Σ_z P(Y | X, Z) P(Z)", 30, MINT, anchor="lm")

    # Concise tags along bottom left
    label(draw, (84, 512), "辛普森悖论   ·   因果三阶梯   ·   后门准则   ·   大模型 OOD   ·   RWD 临床匹配", 19, BLUE, "sans_bold")

    # Right hero visual: Graph Surgery glowing DAG (Z -> X CUT!)
    p_z = (955, 198)
    p_x = (812, 392)
    p_y = (1098, 392)
    r_n = 44

    def _paint_hero_dag(d, m, s):
        draw_dag_edge_hi(d, p_z, p_x, r_n, r_n, m, s, CORAL, alpha=240, width=3.4, cut_prog=1.0)
        draw_dag_edge_hi(d, p_z, p_y, r_n, r_n, m, s, CORAL, alpha=225, width=3.0)
        draw_dag_edge_hi(d, p_x, p_y, r_n, r_n, m, s, MINT, alpha=250, width=4.0)
        draw_dag_node_hi(d, p_z[0], p_z[1], r_n, m, s, CORAL, alpha=250)
        draw_dag_node_hi(d, p_x[0], p_x[1], r_n, m, s, GOLD, alpha=255)
        draw_dag_node_hi(d, p_y[0], p_y[1], r_n, m, s, WHITE, alpha=250)

    aa_overlay(draw, (740, 130, 1170, 466), _paint_hero_dag)
    label(draw, p_z, "Z", 34, CORAL, role="math_bold", anchor="mm")
    label(draw, (p_z[0], p_z[1] - 58), "混杂因素", 19, CORAL, role="sans_bold", anchor="mb")
    label(draw, p_x, "X", 34, GOLD, role="math_bold", anchor="mm")
    label(draw, (p_x[0], p_x[1] + 58), "do(X)", 22, GOLD, role="math_bold", anchor="mt")
    label(draw, p_y, "Y", 34, WHITE, role="math_bold", anchor="mm")
    label(draw, (p_y[0], p_y[1] + 58), "结果", 19, WHITE, role="sans_bold", anchor="mt")
    label(draw, (842, 282), "剪断后门", 18, GOLD, role="sans_bold", anchor="rm")

    # Little Sigma mascot in bottom right corner (generous clearance from DAG labels)
    image = ck.draw_sigma_creature(
        image,
        (1162, 626),
        scale=0.62,
        t=1.2,
        mood="eureka",
        look_at=(955, 310),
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
        "钟形之外", "S3E06",
        "吸烟与肺癌：费雪的世纪质疑",
        "辛普森悖论：两组全赢，合并反输？",
        "朱迪亚 · 珀尔的因果三阶梯",
        "因果图三大原子结构：链、叉与碰撞",
        "图手术与后门准则：把 do(X) 化成可算概率",
        "康菲尔德不等式：用代数反击“未知混杂”",
        "潜在结果框架与随机化的魔力",
        "AI 与大模型的盲区：虚假相关与 OOD 翻车",
        "真实世界数据与倾向性评分匹配（PSM）",
        "临床实战：5,735 例重症监护与右心导管",
        "一张蓝图，三个世界",
        "“数据只会忠实记录世界发生了什么；",
        "只有因果，才能告诉我们改变它之后会发生什么。”",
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
            s3e02_stills = HERE.parent / "S3E02_multiple_testing_fdr" / "work" / "episode" / "stills"
            refs = []
            for cand_dir, names in (
                (s3e04_stills, ("contact_sheet.jpg", "01_wald_bomber.jpg")),
                (s3e02_stills, ("contact_sheet.jpg",)),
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
                reference_images=refs[:3],
                style_rules=[
                    "纯黑极简舞台（3Blue1Brown 风格），绝不出现廉价卡片盒或杂乱背景。",
                    "所有数学公式与 DAG 节点标签必须无重叠、无截断、无缺字豆腐块，符号语义着色统一。",
                    "右下角小 σ 周围保持绝对净空，不得与任何公式、坐标轴刻度或图注相撞。",
                    "底部字幕单行 ≤ 24 字，清晰可读，与正文元素保持充分垂直留白。",
                ],
                context_notes=(
                    "S3E06《因果推断与辛普森悖论：相关绝非因果》：包含 1950 Doll & Hill 吸烟致肺癌与 1957 费雪基因混杂质疑、"
                    "1959 Cornfield 不等式与 1923 奈曼 / 1957 费雪 / 1995-2000 珀尔三大里程碑肖像时间轴；"
                    "Charig (1986, BMJ) 700 例肾结石辛普森悖论（汇总开放 78.0% < 微创 82.6%，但小结石 93.1%>86.7%、大结石 73.0%>68.8%）及权重杠杆图；"
                    "珀尔因果三阶梯（关联 P(Y|X)、干预 P(Y|do(X))、反事实）；DAG 三原子结构（链、叉、碰撞与控制对撞因子制造假相关）；"
                    "图手术剪断 Z->X 与后门调整公式零跳步推导（回算肾结石开放 83.3% > 微创 77.9%，+5.4 百分点）；"
                    "Cornfield 不等式与 E-value 双曲线禁区（RR=9 对应 E=17.49 vs RR=2 对应 E=3.41）；"
                    "奈曼-鲁宾潜在结果平行宇宙表与观察组差 = ATT + 选择偏误（RCT 随机化斜杠划零）；"
                    "AI/LLM 虚假相关与 OOD 翻车（Beery 2018 海滩上的牛，2,000 样本仿真 ERM 95.9%→50.8% vs 因果不变 89.0%→91.6%）；"
                    "真实世界数据（RWD）Rosenbaum-Rubin 倾向性评分平衡定理、2,000 例仿真（粗比 +5.53 翻转 → PSM 564 对还原 -5.72，Love Plot SMD<0.1）；"
                    "Connors (1996, JAMA) 5,735 例重症监护右心导管研究（匹配 1,008 对，30 天死亡率 OR=1.24, 95% CI 1.03–1.49）。"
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
