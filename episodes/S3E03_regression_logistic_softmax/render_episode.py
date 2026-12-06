"""Animate, audit, and export the full CineKit S3E03 episode.

Usage (from repository root):
    python -m episodes.S3E03_regression_logistic_softmax.episode_audio
    python -m episodes.S3E03_regression_logistic_softmax.render_episode --stills
    python -m episodes.S3E03_regression_logistic_softmax.render_episode --audit-preview
    python -m episodes.S3E03_regression_logistic_softmax.render_episode
    python -m episodes.S3E03_regression_logistic_softmax.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_galton_hook,
    draw_galton_paradox,
    draw_glm_unification,
    draw_logit_sigmoid_or,
    draw_mle_irls_proof,
    draw_ols_projection,
)
from .scenes_act3_4 import (
    draw_ai_linear_probe,
    draw_ai_softmax,
    draw_case_control_or,
    draw_framingham_risk,
    draw_outro,
    draw_takeaway,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S3E03_回归与逻辑回归_从高尔顿到Softmax_钟形之外.mp4"

TITLES = {
    "galton_hook": "高尔顿的“向平庸回归”",
    "galton_paradox": "身高回归与方差守恒",
    "ols_projection": "最小二乘的几何灵魂：正交投影",
    "logit_sigmoid_or": "Logit、Sigmoid 与比值比",
    "mle_irls_proof": "得分方程、凹海森与 IRLS",
    "glm_unification": "1972 广义线性模型大统一",
    "ai_softmax": "大模型输出层：Softmax 即逻辑回归",
    "ai_linear_probe": "线性探针：透视深度网络黑箱",
    "case_control_or": "病例对照研究的 OR 不变性",
    "framingham_risk": "Framingham 心脏研究与临床风险",
    "takeaway": "一张蓝图，三个世界",
    "outro": "结语",
}

DRAWERS = {
    "galton_hook": draw_galton_hook,
    "galton_paradox": draw_galton_paradox,
    "ols_projection": draw_ols_projection,
    "logit_sigmoid_or": draw_logit_sigmoid_or,
    "mle_irls_proof": draw_mle_irls_proof,
    "glm_unification": draw_glm_unification,
    "ai_softmax": draw_ai_softmax,
    "ai_linear_probe": draw_ai_linear_probe,
    "case_control_or": draw_case_control_or,
    "framingham_risk": draw_framingham_risk,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

STILL_BEATS = [
    ("01_galton_hook", "galton_hook", 3),
    ("02_galton_paradox", "galton_paradox", 2),
    ("03_ols_projection", "ols_projection", 3),
    ("04_ols_fail", "logit_sigmoid_or", 0),
    ("05_logit_sigmoid_or", "logit_sigmoid_or", 4),
    ("06_mle_irls_proof", "mle_irls_proof", 4),
    ("07_glm_unification", "glm_unification", 2),
    ("08_ai_softmax", "ai_softmax", 3),
    ("09_ai_linear_probe", "ai_linear_probe", 2),
    ("10_case_control_or", "case_control_or", 3),
    ("11_framingham_risk", "framingham_risk", 3),
    ("12_takeaway", "takeaway", 1),
    ("13_outro", "outro", 1),
]


def render_frame(t, context):
    return render_scene_frame(t, context, TITLES, DRAWERS)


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
        "钟形之外", "S3E03",
        "高尔顿的“向平庸回归”", "身高回归与方差守恒",
        "最小二乘的几何灵魂：正交投影", "Logit、Sigmoid 与比值比",
        "得分方程、凹海森与 IRLS", "1972 广义线性模型大统一",
        "大模型输出层：Softmax 即逻辑回归", "线性探针：透视深度网络黑箱",
        "病例对照研究的 OR 不变性", "Framingham 心脏研究与临床风险",
        "一张蓝图，三个世界",
        "从一把直尺投影复杂世界，到一条 S 曲线度量生命风险；",
        "最朴素的线性结构，往往藏在最深邃智能的最后一公里。",
    ])
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", action="store_true", help="Render keyframe previews + contact sheet")
    parser.add_argument("--audit-preview", action="store_true", help="Run preview hard audit + build critic packet")
    parser.add_argument("--round", type=int, default=1, help="Critic review round index")
    parser.add_argument("--audit-final", action="store_true", help="Run final MP4 hard audit + build final critic packet")
    args = parser.parse_args()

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
            s3e02_stills = HERE.parent / "S3E02_multiple_testing_fdr" / "work" / "episode" / "stills"
            s2e06_stills = HERE.parent / "S2E06_markov_chain_mcmc" / "work" / "episode" / "stills"
            refs = []
            for cand_dir, names in (
                (s3e02_stills, ("contact_sheet.jpg", "01_salmon_hook.jpg")),
                (s2e06_stills, ("contact_sheet.jpg",)),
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
                    "所有数学公式必须无重叠、无截断、无缺字豆腐块，符号语义着色统一。",
                    "右下角小 σ 周围保持绝对净空，不得与任何公式、坐标轴刻度或图注相撞。",
                    "底部字幕单行 ≤ 24 字，清晰可读，与正文元素保持充分垂直留白。",
                ],
                context_notes=(
                    "S3E03《回归与逻辑回归：从高尔顿的身高到 softmax》：包含 1809 高斯最小二乘、1886 高尔顿 205 对父母/928 名子女身高向平庸回归与 1958 考克斯/1972 GLM 时间轴；"
                    "928 名子女散点图斜率 0.676 (~2/3) 与方差守恒 r^2=24.8% + (1-r^2)=75.2%；"
                    "3B1B 立体列空间 Col(X) 正交投影与正规方程 (X^T X)^-1 X^T y（验证 10^-15）；"
                    "OLS 二分类越界 [-0.23, 1.05] 对比 Logit→Sigmoid 与比值比 OR=e^β=4.90；"
                    "零跳步推导得分方程 X^T(y-p)=0、负定海森 H=-X^T WX 与 IRLS 6 步二次收敛至 10^-11；"
                    "1972 Nelder & Wedderburn GLM 大统一架构（高斯/伯努利/泊松共享 IRLS）；"
                    "LLM 输出层 Softmax 多分类逻辑回归（K=2 退回 Sigmoid + 温度 τ 演示）与 4 层 MLP 双螺旋线性探针（59.8%→83.3%→99.2%）；"
                    "10 万人总体 1:1 病例对照 OR 不变性（截距偏 +3.91，OR 稳在 2.94 vs 2.92）与 Framingham 4,000 例森林图（糖尿病 2.53、吸烟 1.98 等，低危 3.2% vs 高危 69.3%，AUC=0.756）。"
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
        packet = ck.build_review_packet(
            stage="final",
            media_paths=[final_mp4, WORK / "stills" / "contact_sheet.jpg"],
            hard_audit=hard_final,
            out_dir=WORK / "review_final",
            round_idx=args.round,
            target_score=8.8,
            min_dim_score=8.0,
        )
        print(f"Final review packet ready: {packet['critic_prompt']}", flush=True)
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
