"""Animate, audit, and export the full CineKit S2E07 (Season 2 Finale) episode.

Usage (from repository root):
    python -m episodes.S2E07_diffusion_models_score_sde.episode_audio
    python -m episodes.S2E07_diffusion_models_score_sde.render_episode --stills
    python -m episodes.S2E07_diffusion_models_score_sde.render_episode --audit-preview
    python -m episodes.S2E07_diffusion_models_score_sde.render_episode
    python -m episodes.S2E07_diffusion_models_score_sde.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_brownian_einstein,
    draw_dsm_derivation,
    draw_forward_sde,
    draw_history,
    draw_prob_flow_ode,
    draw_reverse_sde,
    draw_score_field,
)
from .scenes_act3_4 import (
    draw_ai_denoising_multiscale,
    draw_alphafold3_allatom,
    draw_cfg_guidance,
    draw_outro,
    draw_rfdiffusion_design,
    draw_season2_finale,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S2E07_扩散模型的统计起源_钟形之外.mp4"

TITLES = {
    "history": "永不停歇的微粒",
    "brownian_einstein": "布朗运动与扩散方程",
    "forward_sde": "前向加噪：融化为高斯",
    "reverse_sde": "时间倒流：反向 SDE",
    "score_field": "亲眼看见分数场",
    "dsm_derivation": "去噪即学分数",
    "prob_flow_ode": "随机 SDE 与概率流 ODE",
    "ai_denoising_multiscale": "从粗到细：多尺度生成",
    "cfg_guidance": "听懂人类指令：CFG 引导",
    "rfdiffusion_design": "RFdiffusion：从噪声造新蛋白",
    "alphafold3_allatom": "AlphaFold 3：全原子扩散",
    "season2_finale": "第二季全景：七块拼图合龙",
    "outro": "结语",
}

DRAWERS = {
    "history": draw_history,
    "brownian_einstein": draw_brownian_einstein,
    "forward_sde": draw_forward_sde,
    "reverse_sde": draw_reverse_sde,
    "score_field": draw_score_field,
    "dsm_derivation": draw_dsm_derivation,
    "prob_flow_ode": draw_prob_flow_ode,
    "ai_denoising_multiscale": draw_ai_denoising_multiscale,
    "cfg_guidance": draw_cfg_guidance,
    "rfdiffusion_design": draw_rfdiffusion_design,
    "alphafold3_allatom": draw_alphafold3_allatom,
    "season2_finale": draw_season2_finale,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S2E07
STILL_BEATS = [
    ("01_history_timeline", "history", 3),
    ("02_brownian_einstein", "brownian_einstein", 3),
    ("03_forward_sde", "forward_sde", 3),
    ("04_reverse_sde", "reverse_sde", 3),
    ("05_score_field_high", "score_field", 1),
    ("06_score_field_low", "score_field", 3),
    ("07_dsm_derivation", "dsm_derivation", 4),
    ("08_prob_flow_ode", "prob_flow_ode", 3),
    ("09_ai_multiscale", "ai_denoising_multiscale", 3),
    ("10_cfg_guidance", "cfg_guidance", 3),
    ("11_rfdiffusion_design", "rfdiffusion_design", 3),
    ("12_alphafold3_allatom", "alphafold3_allatom", 3),
    ("13_season2_finale", "season2_finale", 1),
    ("14_outro", "outro", 1),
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
        "钟形之外", "S2E07", "永不停歇的微粒", "布朗运动与扩散方程",
        "前向加噪：融化为高斯", "时间倒流：1982 反向 SDE",
        "亲眼看见分数场", "去噪即学分数：零跳步证明",
        "随机 SDE 与概率流 ODE", "从粗到细：多尺度生成",
        "听懂人类指令：CFG 引导", "RFdiffusion：从噪声造新蛋白",
        "AlphaFold 3：全原子扩散", "第二季全景：七块拼图合龙",
        "熵增抹平了万物，", "而对数密度的梯度，替时间留下了回家的路标。",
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
            s2e06_stills = HERE.parent / "S2E06_markov_chain_mcmc" / "work" / "episode" / "stills"
            s2e04_stills = HERE.parent / "S2E04_shannon_entropy_kl_divergence" / "work" / "episode" / "stills"
            refs = []
            for cand_dir, names in (
                (s2e06_stills, ("contact_sheet.jpg", "01_history_timeline.jpg")),
                (s2e04_stills, ("contact_sheet.jpg",)),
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
                    "S2E07（第二季终章）《扩散模型的统计起源：从布朗运动到 AI 造药》：包含 1827 布朗 / 1905 爱因斯坦 / "
                    "1908 朗之万三联真迹肖像史料、400 颗布朗粒子仿真与均方位移 <Δx²>=2Dt (R²=0.990)、"
                    "前向 VP-SDE 闭式加噪与四时刻双峰坍缩（熵 0.859→1.419 nats，KL 0.544→0.000）、"
                    "1982 Anderson 反向 SDE 与 Score Function 消去配分函数 Z、2D 精确分数向量场与 2,000 粒子反向去噪、"
                    "Hyvärinen-Vincent-DDPM 零跳步四步证明（ESM→DSM→噪声预测，数值核验常数差 1.011）、"
                    "Song et al. (2021) 反向 SDE (100 步) vs 概率流 ODE (20 步) 真实轨迹对照、"
                    "多尺度从粗到细程序化图腾去噪与频谱解锁 + VAE 潜空间、"
                    "贝叶斯拆解与 Classifier-Free Guidance (w=0/1/3.5) 2D 仿真、"
                    "RFdiffusion 3D SE(3) 刚体螺旋去噪与 Nature 2023 湿实验数据（19% 命中率 ~100×，0.63 Å）、"
                    "AlphaFold 3 全原子统一去噪与 PoseBusters 盲对接（76.4% vs Vina 52.3% vs RFAA 42.0%）、"
                    "以及第二季 S2E01–S2E07 七块拼图大一统终章蓝图与结语。"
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
