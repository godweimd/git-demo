"""
Comprehensive test suite for cinekit.shots (all 7 shot recipes + CameraRig + Shotbook)
and cinekit.qa (all 4 QA tiers + blind critic review packet & convergence decision).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cinekit as ck


def _make_synthetic_figure(path: Path) -> Path:
    """Create a self-contained publication-style scientific bar chart PNG with Y-axis ticks, legend, and value labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 980, 640
    im = Image.new("RGB", (w, h), (252, 253, 255))
    d = ImageDraw.Draw(im)

    # Title with generous headroom & clean top-left legend
    d.text((w // 2, 22), "Model Benchmark Accuracy (Higher is Better)", font=ck.get_font("sans_bold", 24), fill=(20, 30, 48), anchor="mt")

    # Legend placed cleanly right of Y-axis title (zero overlap with 'Accuracy')
    f_leg = ck.get_font("sans_bold", 17)
    d.rectangle([260, 66, 282, 84], fill=(148, 163, 184))
    d.text((290, 75), "Baseline", font=f_leg, fill=(52, 66, 86), anchor="lm")
    d.rectangle([398, 66, 420, 84], fill=(37, 99, 235))
    d.text((428, 75), "Ours (v0.3)", font=f_leg, fill=(24, 52, 118), anchor="lm")

    x0, y0, x1, y1 = 118, 116, 932, 548
    plot_h = y1 - y0
    f_tick = ck.get_font("sans_med", 17)
    for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gy = int(round(y1 - frac * plot_h))
        if frac > 0:
            d.line([(x0, gy), (x1, gy)], fill=(222, 230, 240), width=1)
        d.line([(x0 - 6, gy), (x0, gy)], fill=(40, 52, 72), width=2)
        d.text((x0 - 14, gy), f"{frac:.1f}", font=f_tick, fill=(55, 68, 88), anchor="rm")

    # Y-axis title above Y axis
    d.text((x0 - 6, y0 - 20), "Accuracy", font=ck.get_font("sans_bold", 18), fill=(36, 48, 68), anchor="ls")
    # Axes lines
    d.line([(x0, y1), (x1, y1)], fill=(30, 42, 60), width=3)
    d.line([(x0, y1), (x0, y0 - 8)], fill=(30, 42, 60), width=3)

    bars = [
        ("Exp-A", 0.56, 0.82),
        ("Exp-B", 0.61, 0.88),
        ("Exp-C", 0.49, 0.79),
        ("Exp-D", 0.65, 0.92),
    ]
    f_lbl = ck.get_font("sans_bold", 20)
    f_val = ck.get_font("sans_bold", 16)
    for i, (name, b_val, m_val) in enumerate(bars):
        bx = 166 + i * 190
        bh1 = int(round(b_val * plot_h))
        bh2 = int(round(m_val * plot_h))
        d.rectangle([bx, y1 - bh1, bx + 54, y1], fill=(148, 163, 184))
        d.rectangle([bx + 62, y1 - bh2, bx + 116, y1], fill=(37, 99, 235))
        d.text((bx + 27, y1 - bh1 - 8), f"{b_val:.2f}", font=f_val, fill=(92, 106, 126), anchor="mb")
        d.text((bx + 89, y1 - bh2 - 8), f"{m_val:.2f}", font=f_val, fill=(24, 68, 178), anchor="mb")
        d.text((bx + 58, y1 + 18), name, font=f_lbl, fill=(30, 42, 60), anchor="mt")

    im.save(path)
    return path


def build_demo_shotbook(fig_path: Path) -> ck.Shotbook:
    segments = [
        {"id": "s1", "start": 0.25, "end": 3.05, "subtitle": "用参数化镜头配方卡，告别逐像素手调版式。"},
        {"id": "s2", "start": 3.45, "end": 6.25, "subtitle": "核心指标卡片支持数字滚动动效与重点突出。"},
        {"id": "s3", "start": 6.65, "end": 9.45, "subtitle": "左右双栏对比，让旧方法与新方案一目了然。"},
        {"id": "s4", "start": 9.85, "end": 12.65, "subtitle": "论文原图放进洁白画板，配合脉动金框聚焦解读。"},
        {"id": "s5", "start": 13.05, "end": 15.85, "subtitle": "步骤流用发光贝塞尔回环串联完整算法闭环。"},
        {"id": "s6", "start": 16.25, "end": 19.05, "subtitle": "公式舞台自带正斜体排版与符号含义解码。"},
        {"id": "s7", "start": 19.45, "end": 22.25, "subtitle": "最后以电影级金句收束，完成硬质检与独立盲审。"},
    ]
    return ck.Shotbook(
        [
            ck.ShotSpec(
                shot_id="hero",
                shot_type="hero_title",
                duration=3.2,
                accent=ck.palette.AMBER,
                show_header=False,
                camera=ck.CameraRig("push_in", zoom_amount=0.03),
                params={
                    "eyebrow": "CINEKIT v0.3 · SHOTBOOK",
                    "title": "镜头配方卡与独立审片闭环",
                    "subtitle": "安全区排版 · 防 PPT 微动相机 · 四级自动化硬质检",
                    "tags": ["7 套配方卡", "CameraRig 微动", "零缺字拦截", "独立子 Agent 盲审"],
                },
            ),
            ck.ShotSpec(
                shot_id="kpi",
                shot_type="kpi_metrics",
                duration=3.2,
                chapter_tag="01 · METRICS",
                chapter_title="核心工程指标",
                accent=ck.palette.CERULEAN,
                camera="breathe",
                params={
                    "heading": "把实战视觉经验沉淀成可复用积木",
                    "metrics": [
                        {"label": "镜头配方卡", "target_num": 7, "num_fmt": "{:.0f}", "unit": " 套", "delta": "安全区保障", "desc": "覆盖开场、数据、对比、图解、步骤、公式与金句", "highlight": True},
                        {"label": "硬质检闸门", "target_num": 4, "num_fmt": "{:.0f}", "unit": " 级", "delta": "零成本拦截", "desc": "字体缺字、字幕语速、静帧冻结、音画响度全覆盖"},
                        {"label": "审片放行门槛", "target_num": 8.5, "num_fmt": "{:.1f}", "unit": " 分", "delta": "独立盲审", "desc": "加权总分与单项下限双约束，不达标自动打回"},
                    ],
                    "takeaway": "配方卡兜住版式下限 · 自由画布保留创意上限",
                },
            ),
            ck.ShotSpec(
                shot_id="compare",
                shot_type="split_compare",
                duration=3.2,
                chapter_tag="02 · COMPARE",
                chapter_title="传统手写 vs 配方卡闭环",
                accent=ck.palette.EMERALD,
                camera="drift_right",
                params={
                    "left": {
                        "title": "裸写坐标脚本",
                        "subtitle": "每次从零手算像素",
                        "color": ck.palette.CORAL,
                        "points": [
                            ("排版易碰撞", "文字一长就顶破卡片或压到字幕区"),
                            ("静帧 PPT 感", "长讲解段画面完全静止显得呆板"),
                            ("自评有偏误", "写代码和审片在同上下文容易给高分"),
                        ],
                    },
                    "right": {
                        "title": "cinekit 配方卡 + 盲审闭环",
                        "subtitle": "安全区 + 微动 + 独立只读子 Agent",
                        "color": ck.palette.EMERALD,
                        "points": [
                            ("参数化选卡", "自动换行、自适应字号与安全区约束"),
                            ("CameraRig 呼吸", "前景丝滑推拉微动，HUD 字幕稳如磐石"),
                            ("四级硬闸 + 盲审", "脚本先拦硬伤，独立审片官逐帧打分迭代"),
                        ],
                    },
                    "takeaway": "把重复调坐标的时间省出来打磨故事本身",
                },
            ),
            ck.ShotSpec(
                shot_id="figure",
                shot_type="figure_spotlight",
                duration=3.2,
                chapter_tag="03 · SPOTLIGHT",
                chapter_title="论文图表聚焦解读",
                accent=ck.palette.AMBER,
                camera="push_in",
                params={
                    "image_path": str(fig_path),
                    "figure_title": "Synthetic Benchmark Comparison",
                    "figure_tag": "FIG 1",
                    "sidebar_heading": "三步看懂实验图",
                    "points": [
                        ("基线与新法对照", "灰柱代表基线模型，蓝柱代表引入新机制后的准确率。"),
                        ("四组实验全面领先", "在 Exp-A 至 Exp-D 四组基准上均提升 26+ 个百分点。"),
                        ("最高突破 92%", "Exp-D 达到 0.92，验证核心模块具备稳定泛化收益。"),
                    ],
                    "summary": "四组平均 +27.5pp · Exp-D 峰值 0.92",
                    "focus_boxes": [
                        {"rel_box": (0.15, 0.20, 0.49, 0.85), "label": "前两组稳定领先", "label_pos": "top"},
                        {"rel_box": (0.73, 0.18, 0.89, 0.85), "label": "Exp-D 峰值 0.92", "label_pos": "top"},
                    ],
                },
            ),
            ck.ShotSpec(
                shot_id="pipeline",
                shot_type="step_pipeline",
                duration=3.2,
                chapter_tag="04 · PIPELINE",
                chapter_title="独立子 Agent 审片闭环",
                accent=ck.palette.EMERALD,
                camera="breathe",
                params={
                    "heading": "两级审片迭代流程",
                    "metaphor": "秒级预览修版式，成片音画再终审",
                    "loop_label": "未达 8.5 分自动打回重改",
                    "steps": [
                        ("选卡编排", "主 Agent 用 Shotbook 声明分镜与微动预设"),
                        ("硬闸拦截", "自动检测缺字、超长字幕、撞边与静帧"),
                        ("盲审打分", "只读子 Agent 亲自看图看片，输出结构化 JSON 评分"),
                        ("收敛交付", "加权 ≥ 8.5 且无硬伤放行，否则按清单重改"),
                    ],
                },
            ),
            ck.ShotSpec(
                shot_id="formula",
                shot_type="formula_explainer",
                duration=3.2,
                chapter_tag="05 · FORMULA",
                chapter_title="加权审片收敛判据",
                accent=ck.palette.VIOLET,
                camera="pull_out",
                params={
                    "heading": "多维质量得分与硬闸门联合判定",
                    "formula_expr": "S_{total} = Σ_k w_k · s_k ≥ 8.5   ∧   min_k s_k ≥ 7.5   ∧   HardGate = PASS",
                    "symbols": [
                        ("w_k", "当前阶段有效维度的归一化权重（预览期自动忽略音轨）"),
                        ("s_k", "独立只读审片子 Agent 给出的第 k 项 0–10 分评分"),
                        ("HardGate", "缺字、黑帧、编码异常等硬指标，任何 FAIL 一票否决"),
                    ],
                    "takeaway": "用可量化的工程门槛取代主观“差不多就行”",
                },
            ),
            ck.ShotSpec(
                shot_id="quote",
                shot_type="quote_takeaway",
                duration=3.2,
                chapter_tag="06 · TAKEAWAY",
                chapter_title="核心总结",
                accent=ck.palette.AMBER,
                camera="push_in",
                params={
                    "eyebrow": "CINEKIT PHILOSOPHY",
                    "quote": "好的视频引擎不是把创作者关进模板牢笼，\n而是把安全区、光影、微动和质检变成触手可及的积木。",
                    "attribution": "cinekit v0.3 · Shots & QA Architecture",
                    "bullets": ["7 套配方卡开箱即用", "CameraRig 告别 PPT 僵硬", "独立子 Agent 闭环验收"],
                },
            ),
        ],
        segments=segments,
    )


def _render_book_frame(t: float, ctx: dict) -> Image.Image:
    # Rebuild deterministically inside worker subprocess from fig_path
    book = ctx.get("_book")
    if book is None:
        book = build_demo_shotbook(Path(ctx["fig_path"]))
        ctx["_book"] = book
    return book.render_frame(t, ctx)


def test_camera_rig_and_registry():
    catalog = ck.list_shots()
    names = {c["name"] for c in catalog}
    expected = {
        "hero_title", "kpi_metrics", "split_compare", "figure_spotlight",
        "step_pipeline", "formula_explainer", "quote_takeaway",
    }
    assert expected.issubset(names), f"Missing shot recipes: {expected - names}"

    # Verify CameraRig actually introduces subtle pixel motion on a static frame
    base = ck.make_cinematic_bg(0.0, ck.palette.CERULEAN, show_grid=True)
    f0 = ck.apply_camera_rig(base, 0.2, 4.0, rig="push_in")
    f1 = ck.apply_camera_rig(base, 3.5, 4.0, rig="push_in")
    diff = float(np.abs(np.asarray(f0, dtype=np.float32) - np.asarray(f1, dtype=np.float32)).mean())
    assert diff > 0.2, f"Expected CameraRig motion diff > 0.2, got {diff}"
    print(f"[OK] Registry ({len(catalog)} shots) & CameraRig motion diff={diff:.2f}")


def test_hard_qa_catches_bad_inputs():
    # 1. Black frame detection
    black = Image.new("RGB", (640, 360), (0, 0, 0))
    issues, _ = ck.check_frame_quality(black, label="black_frame")
    assert any(i.gate == "frame_blank_or_black" and i.severity == "fail" for i in issues)

    # 2. Subtitle overlap & length warning
    bad_segs = [
        {"id": "a", "start": 1.0, "end": 3.0, "subtitle": "这是一段故意写得超级无敌特别长长长长长长长长长长长长的测试字幕用于触发长度告警"},
        {"id": "b", "start": 2.5, "end": 4.0, "subtitle": "重叠字幕"},
    ]
    s_issues = ck.check_subtitle_readability(bad_segs, max_chars=25)
    assert any(i.gate == "subtitle_length" for i in s_issues)
    assert any(i.gate == "subtitle_overlap" and i.severity == "fail" for i in s_issues)

    # 3. Freeze-frame detection catches totally static render_fn
    static_img = ck.make_cinematic_bg(0.0, ck.palette.AMBER, show_grid=False)
    f_issues, f_metrics = ck.check_motion_liveness(lambda t, ctx: static_img, duration=4.5, sample_interval=0.5, max_freeze_sec=2.0)
    assert any(i.gate == "freeze_frame" for i in f_issues), f"Expected freeze_frame issue, got {f_metrics}"

    # 4. Review scoring & pass/fail gate logic
    fake_low = json.dumps({
        "round": 1,
        "stage": "preview",
        "scores": {
            "composition_layout": 6.5,
            "legibility_typography": 8.8,
            "visual_polish": 8.9,
            "motion_pacing": 8.5,
            "content_accuracy": 9.0,
        },
        "issues": [
            {
                "dimension": "composition_layout",
                "severity": "major",
                "location": "02_kpi.jpg",
                "region": "右侧卡片",
                "problem": "文字靠近底边",
                "fix_suggestion": "减小字号 2px",
            }
        ],
        "summary": "构图未达单项门槛",
    })
    d_fail = ck.parse_and_evaluate_review(fake_low, stage="preview", target_score=8.5, min_dim_score=7.5)
    assert not d_fail.passed and "ITERATE" in d_fail.next_action

    fake_high = """```json
    {
      "round": 2,
      "stage": "preview",
      "scores": {
        "composition_layout": 8.8,
        "legibility_typography": 9.0,
        "visual_polish": 8.7,
        "motion_pacing": 8.6,
        "content_accuracy": 9.1
      },
      "issues": [],
      "summary": "全部维度达标"
    }
    ```"""
    d_pass = ck.parse_and_evaluate_review(fake_high, stage="preview", target_score=8.5, min_dim_score=7.5)
    assert d_pass.passed and d_pass.weighted_score >= 8.5
    print("[OK] Negative & positive QA gate assertions passed")


def test_end_to_end_shotbook_and_mp4():
    work_dir = ROOT / "out" / "test_shots_qa"
    work_dir.mkdir(parents=True, exist_ok=True)
    fig_path = _make_synthetic_figure(work_dir / "synthetic_fig.png")
    book = build_demo_shotbook(fig_path)

    # 1. Previews (1 representative peak frame per shot for fast inspection)
    beats = book.sample_beats(fractions=(0.68,))
    sheet = ck.render_previews(book.render_frame, beats, work_dir / "previews")
    assert sheet.exists()

    # 2. Tier 1 + Tier 2 Hard Audit
    hard_preview = ck.run_hard_audit(
        stage="preview",
        texts=book.collect_texts(),
        segments=book.segments,
        preview_dir=work_dir / "previews",
        render_fn=book.render_frame,
        duration=book.total_duration,
        has_subtitle=True,
    )
    print(hard_preview.to_markdown())
    assert hard_preview.passed, f"Preview hard audit failed: {hard_preview.to_dict()}"
    assert not hard_preview.metrics["motion_liveness"]["freeze_spans"], (
        f"Unexpected freeze spans on CameraRig-enabled Shotbook: {hard_preview.metrics['motion_liveness']}"
    )

    # 3. Build blind critic review packet
    media_files = [sheet] + sorted(
        p for p in (work_dir / "previews").glob("*.jpg") if p.stem != "contact_sheet"
    )
    packet = ck.build_review_packet(
        stage="preview",
        media_paths=media_files,
        hard_audit=hard_preview,
        out_dir=work_dir / "review",
        round_idx=1,
        context_notes="cinekit v0.3 全部 7 套镜头配方卡回归验收预览",
    )
    for k, p in packet.items():
        assert p.exists(), f"Review packet artifact missing: {k} -> {p}"
    print(f"[OK] Critic review packet generated -> {packet['critic_prompt']}")

    # 4. Short 4.8s 2-shot MP4 + soundtrack render & Tier 3 FFprobe/FFmpeg video audit
    short_dur = 4.8
    audio_m4a = ck.mix_soundtrack({"total_duration": short_dur, "segments": []}, work_dir / "demo_audio.m4a", mood="uplifting")
    out_mp4 = ck.render_video(
        _render_book_frame,
        duration=short_dur,
        out_mp4=work_dir / "shotbook_demo.mp4",
        work_dir=work_dir,
        audio_path=audio_m4a,
        context={"fig_path": str(fig_path)},
        workers=2,
        shards=2,
        resume=False,
        search_dirs=[ROOT, Path(__file__).resolve().parent],
    )
    hard_final = ck.run_hard_audit(
        stage="final",
        mp4_path=out_mp4,
        duration=short_dur,
        expected_size=(1920, 1080),
        expected_fps=30,
    )
    print(hard_final.to_markdown())
    assert hard_final.passed, f"Final video hard audit failed: {hard_final.to_dict()}"
    print(f"[OK] End-to-end Shotbook MP4 + Final QA Audit passed -> {out_mp4}")


def main():
    test_camera_rig_and_registry()
    test_hard_qa_catches_bad_inputs()
    test_end_to_end_shotbook_and_mp4()
    print("\nALL SHOTS + QA TESTS PASSED!")


if __name__ == "__main__":
    main()
