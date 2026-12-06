"""Act 3 & Act 4 animated scenes for S3E07 (AI LLM Routing, Clinical RAR/ECMO, I-SPY 2, Finale & Outro)."""

import math

from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    INK,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    draw_glow_polyline_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 8: ai_llm_routing (Contextual Bandits, LLM Online Routing & MCTS/UCT)
# ---------------------------------------------------------------------------


def draw_ai_llm_routing(draw, step, elapsed, t):
    heading(draw, "AI 与大模型里的多臂老虎机")
    subheading(draw, "从推荐系统、大模型在线路由省算力，到 AlphaGo 与推理树搜索", "第三幕 · AI 映射")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.50) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    llm = sim_data()["llm_routing"]

    # Left-top: Contextual Bandit LLM Router Schematic (y = 216..372)
    def _paint_router(d, m, s):
        q_pos = (140, 294)
        r_pos = (284, 294)
        targets = [
            ((466, 238), MINT, 0.525),
            ((466, 294), BLUE, 0.342),
            ((466, 350), VIOLET, 0.133),
        ]
        # Query node
        d.rounded_rectangle((*m(q_pos[0] - 48, q_pos[1] - 24), *m(q_pos[0] + 48, q_pos[1] + 24)), radius=int(8 * s), fill=(*GOLD, int(26 * a0)), outline=(*GOLD, int(225 * a0)), width=max(2, int(2.2 * s)))
        # Arrow Query -> Router
        draw_arrow_hi(d, m(q_pos[0] + 50, q_pos[1]), m(r_pos[0] - 54, r_pos[1]), (*WHITE, int(210 * a0)), width=max(2, int(2.2 * s)), head_len=10 * s)
        # Router node
        d.rounded_rectangle((*m(r_pos[0] - 52, r_pos[1] - 32), *m(r_pos[0] + 52, r_pos[1] + 32)), radius=int(10 * s), fill=(*BLUE, int(34 * a0)), outline=(*BLUE, int(240 * a0)), width=max(2, int(2.6 * s)))

        for idx, (dst, col_rgb, share) in enumerate(targets):
            bw = 1.8 + 4.0 * share
            draw_arrow_hi(d, m(r_pos[0] + 54, r_pos[1]), m(dst[0] - 54, dst[1]), (*col_rgb, int(225 * a0)), width=max(2, int(bw * s)), head_len=10 * s)
            # Animated request token along branch
            ph = (t * 0.65 + idx * 0.33) % 1.0
            px = (r_pos[0] + 56) + (dst[0] - 60 - (r_pos[0] + 56)) * ph
            py = r_pos[1] + (dst[1] - r_pos[1]) * ph
            d.ellipse((*m(px - 4.5, py - 4.5), *m(px + 4.5, py + 4.5)), fill=(*col_rgb, 250))

            d.rounded_rectangle((*m(dst[0] - 52, dst[1] - 19), *m(dst[0] + 64, dst[1] + 19)), radius=int(7 * s), fill=(*col_rgb, int(28 * a0)), outline=(*col_rgb, int(235 * a0)), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (84, 210, 542, 378), _paint_router)
    label(draw, (140, 294), "用户请求", 15, color(GOLD, a0), role="sans_bold", anchor="mm")
    label(draw, (284, 285), "上下文", 15, color(BLUE, a0), role="sans_bold", anchor="mm")
    label(draw, (284, 305), "路由器", 15, color(WHITE, a0), role="sans_bold", anchor="mm")
    label(draw, (472, 238), "8B 小模型 52.5%", 14, color(MINT, a0), role="sans_bold", anchor="mm")
    label(draw, (472, 294), "70B 中型 34.2%", 14, color(BLUE, a0), role="sans_bold", anchor="mm")
    label(draw, (472, 350), "旗舰模型 13.3%", 14, color(VIOLET, a0), role="sans_bold", anchor="mm")

    # Left-bottom: 2,000-query Cost vs Quality bar comparison (y = 384..580)
    label(draw, (88, 384), "2,000 条请求在线路由实测（质量 vs 推理成本）", 17, color(WHITE, max(a2, a0 * 0.7)), role="sans_bold")
    strat_rows = [
        ("全走旗舰", llm["flagship"]["quality_pct"], llm["flagship"]["cost_pct"], CORAL),
        ("全走 8B", llm["small_8b"]["quality_pct"], llm["small_8b"]["cost_pct"], MUTED),
        ("汤普森路由", llm["bandit_router"]["quality_pct"], llm["bandit_router"]["cost_pct"], MINT),
    ]

    def _paint_llm_bars(d, m, s):
        reveal = a3 if step >= 3 else (0.55 if step >= 2 else 0.25)
        for idx, (_, qual, cost, col_rgb) in enumerate(strat_rows):
            ry = 442 + idx * 46
            # Quality bar (left half)
            qx0, qx1 = 198, 354
            qw = (qx1 - qx0) * (qual / 100.0) * reveal
            d.rounded_rectangle((*m(qx0, ry), *m(qx1, ry + 16)), radius=int(3 * s), fill=(26, 36, 54, 180))
            d.rounded_rectangle((*m(qx0, ry), *m(qx0 + max(4, qw), ry + 16)), radius=int(3 * s), fill=(*col_rgb, 235))
            # Cost bar (right half)
            cx0, cx1 = 414, 536
            cw = (cx1 - cx0) * (cost / 100.0) * reveal
            d.rounded_rectangle((*m(cx0, ry), *m(cx1, ry + 16)), radius=int(3 * s), fill=(26, 36, 54, 180))
            d.rounded_rectangle((*m(cx0, ry), *m(cx0 + max(4, cw), ry + 16)), radius=int(3 * s), fill=(*(GOLD if idx == 2 else CORAL), 220))

    aa_overlay(draw, (84, 434, 550, 586), _paint_llm_bars)
    label(draw, (276, 432), "回答质量", 14, MUTED, role="sans", anchor="mb")
    label(draw, (475, 432), "相对成本", 14, MUTED, role="sans", anchor="mb")
    for idx, (nm, qual, cost, col_rgb) in enumerate(strat_rows):
        ry = 450 + idx * 46
        label(draw, (88, ry), nm, 16, col_rgb, role="sans_bold", anchor="lm")
        label(draw, (360, ry), f"{qual:.1f}%", 14, WHITE if idx < 2 else MINT, role="math_bold", anchor="lm")
        label(draw, (542, ry), f"{cost:.1f}%", 14, MUTED if idx < 2 else GOLD, role="math_bold", anchor="lm")

    # Right stage: Three major modern AI pillars
    rx = 612
    label(draw, (rx, 220), "多臂老虎机驱动的三大现代 AI 引擎", 19, GOLD, role="sans_bold")
    draw.line((rx, 250, 1154, 250), fill=FAINT, width=1)

    # Pillar 1: 2011 Contextual Recommendation
    label(draw, (rx, 268), "① 上下文推荐与在线广告（2011 Chapelle & Li）", 18, color(BLUE, max(a0, a1)), role="sans_bold")
    label(draw, (rx, 298), "把用户画像特征引入后验，沉睡八十年的汤普森采样一战封神", 16, color(WHITE, max(a0, a1)), role="sans")

    if step >= 2:
        draw.line((rx, 336, 1154, 336), fill=FAINT, width=1)
        label(draw, (rx, 354), "② 大模型在线路由（RouteLLM + Bandit 在线层）", 18, color(MINT, a2), role="sans_bold")
        formula(
            draw,
            (rx + 4, 398),
            r"r_t = \text{Quality}(x_t, m) - \lambda \cdot \text{Cost}(m)",
            20,
            color(MINT, a2),
            anchor="lm",
            color_map={"λ": VIOLET, "r": GOLD},
        )
        label(draw, (rx, 430), "质量稳守 92.0%，推理算力成本直省 75.5%！", 16, color(GOLD, a2), role="sans_bold")

    if step >= 3:
        draw.line((rx, 464, 1154, 464), fill=FAINT, width=1)
        label(draw, (rx, 478), "③ AlphaGo 与大模型推理树搜索（MCTS / UCT）", 18, color(VIOLET, a3), role="sans_bold")
        formula(
            draw,
            (rx + 4, 544),
            r"\text{UCT}(s,a) = Q(s,a) + c\;\sqrt{\frac{\ln N(s)}{N(s,a)}}",
            21,
            color(VIOLET, a3),
            anchor="lm",
            color_map={"N": BLUE, "Q": MINT},
        )


# ---------------------------------------------------------------------------
# Scene 9: clinical_ethics_ecmo (300-Patient Clinical RAR Tradeoff + 1985 ECMO)
# ---------------------------------------------------------------------------


def draw_clinical_ethics_ecmo(draw, step, elapsed, t):
    heading(draw, "救人与求真：自适应试验的双刃剑")
    subheading(draw, "300 例三臂抗癌试验 400 次模拟 · 与 1985 新生儿 ECMO 11:1 警示", "第四幕 · 临床伦理与红线")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else progress(elapsed, 0.55)

    clin = sim_data()["clinical_rar"]
    modes = [
        ("固定 1:1:1 RCT", clin["fixed_rct"], BLUE, step >= 0, a0),
        ("无约束纯汤普森", clin["unconstrained_ts"], CORAL, step >= 1, a1),
        ("约束贝叶斯 RAR", clin["constrained_rar"], MINT, step >= 2, a2),
    ]

    # Left stage: 3-strategy dual-metric comparison (Best-Arm Patients + Responders vs Statistical Power!)
    lx = 86
    label(draw, (lx, 222), "300 例三臂仿真（对照 25% / 药A 30% / 药B 50%）", 17, MUTED, role="sans")
    draw.line((lx, 250, 624, 250), fill=FAINT, width=1)

    def _paint_clin(d, m, s):
        for idx, (_, row, col_rgb, show, al) in enumerate(modes):
            if not show or al <= 0.02:
                continue
            y_top = 270 + idx * 104
            # Sub-bar 1: Best-arm patients out of 300
            bx0, bx1 = 238, 534
            bw1 = (bx1 - bx0) * (row["mean_best_arm_n"] / 300.0) * al
            d.rounded_rectangle((*m(bx0, y_top + 22), *m(bx1, y_top + 38)), radius=int(4 * s), fill=(26, 36, 54, int(190 * al)))
            d.rounded_rectangle((*m(bx0, y_top + 22), *m(bx0 + max(4, bw1), y_top + 38)), radius=int(4 * s), fill=(*col_rgb, int(235 * al)))

            # Sub-bar 2: Statistical Power (out of 100%) with 80% gold target tick
            pw = (bx1 - bx0) * (row["power_pct"] / 100.0) * al
            p_col = CORAL if row["power_pct"] < 80.0 else (MINT if idx == 2 else BLUE)
            d.rounded_rectangle((*m(bx0, y_top + 52), *m(bx1, y_top + 68)), radius=int(4 * s), fill=(26, 36, 54, int(190 * al)))
            d.rounded_rectangle((*m(bx0, y_top + 52), *m(bx0 + max(4, pw), y_top + 68)), radius=int(4 * s), fill=(*p_col, int(235 * al)))
            # 80% power benchmark tick
            x80 = bx0 + (bx1 - bx0) * 0.80
            d.line((*m(x80, y_top + 48), *m(x80, y_top + 72)), fill=(*GOLD, int(225 * al)), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (80, 260, 628, 586), _paint_clin)

    for idx, (nm, row, col_rgb, show, al) in enumerate(modes):
        if not show or al <= 0.04:
            continue
        y_top = 270 + idx * 104
        label(draw, (lx, y_top), nm, 18, color(col_rgb, al), role="sans_bold")
        label(draw, (390, y_top + 2), f"总有效 {row['mean_responders']:.1f} 人 · 对照 {row['mean_ctrl_n']:.0f} 人", 14, color(MUTED, al), role="sans")
        label(draw, (lx + 10, y_top + 30), "最优臂入组", 15, color(WHITE, al), role="sans", anchor="lm")
        label(draw, (544, y_top + 30), f"{row['mean_best_arm_n']:.0f}/300", 15, color(col_rgb, al), role="math_bold", anchor="lm")
        label(draw, (lx + 10, y_top + 60), "检验效能 Power", 15, color(WHITE, al), role="sans", anchor="lm")
        p_col = CORAL if row["power_pct"] < 80.0 else (MINT if idx == 2 else GOLD)
        label(draw, (544, y_top + 60), f"{row['power_pct']:.1f}%", 16, color(p_col, al), role="math_bold", anchor="lm")
    # Label the 80% gold power threshold line cleanly below the last row's Power bar (zero track overlap)
    label(draw, (475, 558), "↑ 80% 达标线", 13, color(GOLD, max(a0, a2)), role="sans_bold", anchor="mt")

    # Right stage: 1985 Bartlett ECMO 11:1 Cautionary Tale + 3 Biostatistical Guardrails
    rx = 668
    label(draw, (rx, 222), "医学史著名警示 · 1985 Bartlett ECMO 试验", 19, color(CORAL, max(a0, a1)), role="sans_bold")
    draw.line((rx, 252, 1152, 252), fill=FAINT, width=1)

    # Visual 12-neonate dot array (11 green ECMO survived vs 1 red control died!)
    def _paint_ecmo(d, m, s):
        al = max(a1, a0 * 0.6)
        for i in range(11):
            cx = rx + 20 + i * 34
            cy = 294
            pulse = 1.0 + 0.08 * math.sin(t * 3.0 + i * 0.4)
            rr = 11 * pulse
            d.ellipse((*m(cx - rr, cy - rr), *m(cx + rr, cy + rr)), fill=(*MINT, int(210 * al)), outline=(*WHITE, int(120 * al)), width=max(1, int(1.4 * s)))
        # Lone control neonate
        cx_c = rx + 20 + 11 * 34 + 26
        cy_c = 294
        d.ellipse((*m(cx_c - 12, cy_c - 12), *m(cx_c + 12, cy_c + 12)), fill=(*CORAL, int(225 * al)), outline=(*GOLD, int(230 * al)), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (rx - 4, 268, 1156, 326), _paint_ecmo)
    label(draw, (rx, 328), "11 例 ECMO 全部存活", 15, color(MINT, max(a1, a0 * 0.7)), role="sans_bold")
    label(draw, (rx + 360, 328), "仅 1 例对照 (亡)", 15, color(CORAL, max(a1, a0 * 0.7)), role="sans_bold")
    label(draw, (rx, 356), "Play-the-Winner 过于激进，对照组跌至 1 人引发统计可信度争议", 15, color(MUTED, max(a1, a0 * 0.7)), role="sans")

    if step >= 2:
        draw.line((rx, 394, 1152, 394), fill=FAINT, width=1)
        label(draw, (rx, 410), "现代生物统计三道铁护栏（约束 RAR）", 19, color(GOLD, a2), role="sans_bold")
        label(draw, (rx, 444), "1. 30 例热身 + 对照组 ≥ 20% 保底（防对照枯竭）", 16, color(WHITE, a2), role="sans")
        label(draw, (rx, 474), "2. 温和幂次缓释 + 校正入组时间漂移（Time Drift）", 16, color(WHITE, a2), role="sans")
        label(draw, (rx, 504), "3. 严守 α 与效能：多救 +13.4 人，效能仍稳守 86.5%！", 16, color(MINT, a2), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 10: ispy2_platform (Basket/Umbrella/Platform Topologies + I-SPY 2 Data)
# ---------------------------------------------------------------------------


def draw_ispy2_platform(draw, step, elapsed, t):
    heading(draw, "抗癌临床革命：篮式、伞式与 I-SPY 2")
    subheading(draw, "精准肿瘤学三大主方案，与贝叶斯自适应乳腺癌平台试验", "第四幕 · 真实顶刊落地")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    # Top-left: Minimal vector schematics for Basket / Umbrella / Platform trials (y = 212..362)
    def _paint_master_protocols(d, m, s):
        al = max(a0, a1)
        # 1. Basket: 3 cancers -> 1 shared mutation/drug basket
        bx = 164
        for dy, col_c in ((-32, CORAL), (0, GOLD), (32, BLUE)):
            d.ellipse((*m(bx - 64, 286 + dy - 7), *m(bx - 50, 286 + dy + 7)), fill=(*col_c, int(225 * al)))
            draw_arrow_hi(d, m(bx - 46, 286 + dy), m(bx - 4, 286), (*col_c, int(190 * al)), width=max(1, int(1.8 * s)), head_len=8 * s)
        d.rounded_rectangle((*m(bx, 266), *m(bx + 54, 306)), radius=int(8 * s), fill=(*MINT, int(36 * al)), outline=(*MINT, int(235 * al)), width=max(2, int(2.2 * s)))

        # 2. Umbrella: 1 cancer -> 3 biomarker sub-arms
        ux = 342
        d.rounded_rectangle((*m(ux - 56, 266), *m(ux - 4, 306)), radius=int(8 * s), fill=(*BLUE, int(36 * al)), outline=(*BLUE, int(235 * al)), width=max(2, int(2.2 * s)))
        for dy, col_c in ((-32, MINT), (0, GOLD), (32, VIOLET)):
            draw_arrow_hi(d, m(ux, 286), m(ux + 46, 286 + dy), (*col_c, int(205 * al)), width=max(1, int(1.8 * s)), head_len=8 * s)
            d.ellipse((*m(ux + 50, 286 + dy - 7), *m(ux + 64, 286 + dy + 7)), fill=(*col_c, int(225 * al)))

        # 3. Platform: Shared control spine with dynamic arms graduating / dropping
        px = 528
        d.line((*m(px - 60, 286), *m(px + 66, 286)), fill=(*GOLD, int(235 * al)), width=max(2, int(2.8 * s)))
        # Animated graduating green pulse moving along top branch
        ph = (t * 0.55) % 1.0
        draw_arrow_hi(d, m(px - 28, 286), m(px + 34, 250), (*MINT, int(235 * al)), width=max(2, int(2.4 * s)), head_len=9 * s)
        gx = (px - 28) + 62 * ph
        gy = 286 - 36 * ph
        d.ellipse((*m(gx - 4.5, gy - 4.5), *m(gx + 4.5, gy + 4.5)), fill=(*MINT, int(250 * al)))
        # Dropped futile arm (dashed coral)
        draw_dashed_line(d, m(px - 24, 286), m(px + 30, 322), (*CORAL, int(180 * al)), width=max(1, int(2.0 * s)), dash=int(6 * s), gap=int(5 * s))

    aa_overlay(draw, (86, 224, 616, 356), _paint_master_protocols)
    label(draw, (164, 228), "篮式 Basket", 16, color(MINT, max(a0, a1)), role="sans_bold", anchor="mm")
    label(draw, (164, 344), "同突变 · 跨癌种", 14, color(MUTED, max(a0, a1)), role="sans", anchor="mm")
    label(draw, (342, 228), "伞式 Umbrella", 16, color(BLUE, max(a0, a1)), role="sans_bold", anchor="mm")
    label(draw, (342, 344), "同癌种 · 分亚型", 14, color(MUTED, max(a0, a1)), role="sans", anchor="mm")
    label(draw, (528, 228), "平台 Platform", 16, color(GOLD, max(a0, a1)), role="sans_bold", anchor="mm")
    label(draw, (528, 344), "共享对照 · 优胜劣汰", 14, color(MUTED, max(a0, a1)), role="sans", anchor="mm")

    # Bottom-left: Real published I-SPY 2 pCR Results (Nanda 2020 JAMA Oncol & Park 2016 NEJM)
    label(draw, (88, 382), "I-SPY 2 真实毕业数据：病理完全缓解率（pCR）对比", 17, color(WHITE, max(a2, a3)), role="sans_bold")
    ispy_rows = [
        ("帕博利珠 · TNBC", 60, 22, "Nanda 2020 · 总臂 69 vs 181 例", MINT),
        ("帕博利珠 · HR+/HER2-", 30, 13, "JAMA Oncol · 双亚型提前毕业", BLUE),
        ("奈拉替尼 · HER2+/HR-", 56, 33, "Park 2016 NEJM · 总臂 115 vs 78 例", GOLD),
    ]

    def _paint_ispy_bars(d, m, s):
        rev = a3 if step >= 3 else (0.35 * a2 if step == 2 else 0.0)
        if rev <= 0.02:
            return
        bx0, bx1 = 278, 536
        for idx, (_, p_arm, p_ctrl, _, col_rgb) in enumerate(ispy_rows):
            ry = 418 + idx * 54
            # Treatment bar
            w_arm = (bx1 - bx0) * (p_arm / 75.0) * rev
            w_ctl = (bx1 - bx0) * (p_ctrl / 75.0) * rev
            d.rounded_rectangle((*m(bx0, ry), *m(bx0 + max(4, w_arm), ry + 15)), radius=int(3 * s), fill=(*col_rgb, 240))
            d.rounded_rectangle((*m(bx0, ry + 19), *m(bx0 + max(4, w_ctl), ry + 32)), radius=int(3 * s), fill=(110, 126, 152, 205))

    aa_overlay(draw, (84, 410, 616, 586), _paint_ispy_bars)
    if step >= 2:
        rev_a = a3 if step >= 3 else a2
        for idx, (nm, p_arm, p_ctrl, note, col_rgb) in enumerate(ispy_rows):
            ry = 426 + idx * 54
            label(draw, (88, ry), nm, 15, color(col_rgb, rev_a), role="sans_bold", anchor="lm")
            label(draw, (88, ry + 20), note, 13, color(MUTED, rev_a), role="sans", anchor="lm")
            if step >= 3:
                label(draw, (544, ry - 2), f"{p_arm}%", 16, color(col_rgb, a3), role="math_bold", anchor="lm")
                label(draw, (544, ry + 18), f"对照 {p_ctrl}%", 13, color(MUTED, a3), role="sans", anchor="lm")

    # Right stage: I-SPY 2 Bayesian Adaptive Architecture
    rx = 656
    label(draw, (rx, 222), "I-SPY 2 乳腺癌自适应平台架构", 20, color(GOLD, max(a0, a2)), role="sans_bold")
    draw.line((rx, 254, 1152, 254), fill=FAINT, width=1)

    label(draw, (rx, 274), "架构核心（Barker · Esserman · Donald Berry）", 17, color(BLUE, max(a0, a2)), role="sans_bold")
    label(draw, (rx, 304), "• 按 HR / HER2 / 70 基因构建 10 种分子特征", 16, color(WHITE, max(a0, a2)), role="sans")
    label(draw, (rx, 334), "• 贝叶斯 RAR：在各亚型内动态倾斜给优势新药", 16, color(WHITE, max(a0, a2)), role="sans")
    label(draw, (rx, 364), "• 共享同期对照组，低效药物提前淘汰不浪费样本", 16, color(WHITE, max(a0, a2)), role="sans")

    if step >= 3:
        draw.line((rx, 404, 1152, 404), fill=FAINT, width=1)
        label(draw, (rx, 422), "提前“毕业”统计红线（Graduation Rule）", 18, color(MINT, a3), role="sans_bold")
        formula(draw, (rx + 4, 466), r"P(\text{300 例三期 RCT 胜出} \mid \mathcal{D}) \ge 85\%", 20, color(MINT, a3), anchor="lm")
        label(draw, (rx, 506), "1933 汤普森的火种，九十年后点亮抗癌前线。", 16, color(GOLD, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 11: season3_finale_takeaway (One Blueprint + Season 3 7-Episode Arc -> S4)
# ---------------------------------------------------------------------------


def draw_season3_finale_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图，三个世界 · 第三季终章")
    subheading(draw, "从 1933 汤普森的多臂老虎机，到《检验、因果与生命科学》全季收官", "第四幕 · 季终总览")

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else progress(elapsed, 0.60)

    # Top 3 minimalist columns for S3E07 synthesis
    cols = [
        (
            88,
            GOLD,
            "数理基石",
            [
                "累积遗憾 R(T) = Σ Δ · E[N]",
                "1985 Lai–Robbins KL 对数下界",
                "2002 UCB1 三行证明 8 ln T / Δ²",
                "1933 汤普森 Beta 共轭后验采样",
            ],
        ),
        (
            458,
            VIOLET,
            "AI 与大模型",
            [
                "2011 上下文老虎机复活推荐广告",
                "大模型在线路由：直省 75.5% 算力",
                "离线 RouteLLM + 在线 Bandit 抗漂移",
                "AlphaGo / 推理 MCTS (UCT 同源)",
            ],
        ),
        (
            828,
            MINT,
            "生物医药主场",
            [
                "1985 ECMO 11:1 对照枯竭警示",
                "约束 RAR：保底对照 + 防漂移",
                "篮式 / 伞式 / 共享对照平台试验",
                "I-SPY 2：pCR 60% vs 22% 毕业",
            ],
        ),
    ]

    for cx, col_rgb, title, items in cols:
        label(draw, (cx, 218), title, 22, color(col_rgb, a0), role="sans_bold")
        draw.line((cx, 250, cx + 318, 250), fill=color(col_rgb, a0 * 0.75), width=2)
        for j, item in enumerate(items):
            label(draw, (cx, 268 + j * 34), f"· {item}", 16, color(WHITE, a0), role="sans")

    # Step 1: Season 3 7-Episode Constellation Strip + Season 4 Teaser
    if step >= 1:
        draw.line((88, 424, 1140, 424), fill=FAINT, width=1)
        label(draw, (88, 438), "第三季《检验、因果与生命科学》七集完结", 18, color(GOLD, a1), role="sans_bold")

        eps = [
            ("E01", "女士品茶"),
            ("E02", "多重检验 FDR"),
            ("E03", "回归 Softmax"),
            ("E04", "生存分析"),
            ("E05", "Bootstrap"),
            ("E06", "因果推断"),
            ("E07", "自适应试验"),
        ]
        xs = [128 + i * 150 for i in range(7)]
        y_node = 492

        def _paint_s3_arc(d, m, s):
            d.line((*m(xs[0], y_node), *m(xs[-1], y_node)), fill=(*BLUE, int(165 * a1)), width=max(2, int(2.2 * s)))
            for i, x_n in enumerate(xs):
                is_last = (i == 6)
                c_rgb = MINT if is_last else BLUE
                rr = (10.5 + 1.5 * math.sin(t * 3.5)) if is_last else 7.5
                d.ellipse((*m(x_n - rr, y_node - rr), *m(x_n + rr, y_node + rr)), fill=(*c_rgb, int(245 * a1)))

        aa_overlay(draw, (92, 466, 1084, 520), _paint_s3_arc)
        for i, (code, nm) in enumerate(eps):
            c_rgb = MINT if i == 6 else WHITE
            label(draw, (xs[i], y_node - 24), code, 14, color(GOLD if i == 6 else MUTED, a1), role="math_bold", anchor="mm")
            label(draw, (xs[i], y_node + 22), nm, 14, color(c_rgb, a1), role="sans_bold" if i == 6 else "sans", anchor="mm")

        label(
            draw,
            (88, 558),
            "第四季预告 ·《高维宇宙与基础模型》：S4E01 高维空间的反直觉几何",
            18,
            color(BLUE, a1),
            role="sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 12: outro (Minimal Pure-Black Fullscreen Quote)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.70) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else progress(elapsed, 0.70)

    label(draw, (640, 290), "“探索是为了不放过更好的可能，", 38, color(WHITE, a0), role="serif_heavy", anchor="mm")
    label(draw, (640, 356), "利用是为了不辜负已知的真理。”", 38, color(GOLD, a0), role="serif_heavy", anchor="mm")

    if step >= 1:
        draw.line((420, 428, 860, 428), fill=color(FAINT, a1), width=1)
        label(draw, (640, 468), "钟形之外 · BeyondTheBell · S3E07 · 第三季终章", 20, color(BLUE, a1), role="sans_bold", anchor="mm")
