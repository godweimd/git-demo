"""Act 3 & Act 4 animated scenes for S3E01 (A/B Testing, Peeking, Sequential Bounds, Phase III RCT)."""

import math

import numpy as np

import cinekit as ck

from .sim_check import ab_test_proportions, clinical_fda_stats, norm_cdf, norm_ppf, peeking_simulation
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
    WIDTH,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    formula,
    heading,
    label,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 8: ab_testing (Online A/B Testing Architecture + Power Curve & Underpowered Trap)
# ---------------------------------------------------------------------------


def draw_ab_testing(draw, step, elapsed, t):
    heading(draw, "AI 上线前的在线 A/B 测试")
    subheading(draw, "大模型提示词与推荐排序全量前，奈曼-皮尔逊框架的工程落地", "第三幕 · AI 映射")

    ab = ab_test_proportions()
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0

    # Top minimalist flow diagram (y = 212..306)
    def _paint_flow(d, m, s):
        # Traffic split node -> Arm A (top) & Arm B (bottom) -> Z test node
        draw_arrow_hi(d, m(252, 260), m(348, 260), (*MUTED, int(210 * a0)), width=2 * s, head_len=10 * s)
        # Split arms
        draw_arrow_hi(d, m(476, 250), m(574, 232), (*BLUE, int(235 * a0)), width=2 * s, head_len=10 * s)
        draw_arrow_hi(d, m(476, 270), m(574, 288), (*GOLD, int(235 * a0)), width=2 * s, head_len=10 * s)
        # Merge into test
        draw_arrow_hi(d, m(836, 232), m(916, 252), (*BLUE, int(210 * a0)), width=2 * s, head_len=10 * s)
        draw_arrow_hi(d, m(836, 288), m(916, 268), (*GOLD, int(210 * a0)), width=2 * s, head_len=10 * s)
        # Subtle underlines (no bulky boxes)
        d.line((*m(96, 282), *m(246, 282)), fill=(*FAINT, int(220 * a0)), width=2 * s)
        d.line((*m(354, 282), *m(470, 282)), fill=(*WHITE, int(180 * a0)), width=2 * s)
        d.line((*m(582, 246), *m(828, 246)), fill=(*BLUE, int(210 * a0)), width=2 * s)
        d.line((*m(582, 302), *m(828, 302)), fill=(*GOLD, int(210 * a0)), width=2 * s)
        d.line((*m(924, 282), *m(1136, 282)), fill=(*MINT, int(210 * a0)), width=2 * s)

    aa_overlay(draw, (86, 206, 1150, 314), _paint_flow)
    label(draw, (171, 256), "线上实时用户流", 18, color(WHITE, a0), role="sans_bold", anchor="mm")
    label(draw, (412, 256), "随机 50 / 50", 17, color(WHITE, a0), role="sans_bold", anchor="mm")
    label(draw, (705, 226), "A 组：基线模型  p0 = 5.0%", 17, color(BLUE, a0), role="sans_bold", anchor="mm")
    label(draw, (705, 282), "B 组：新版策略  p1 = 5.2%", 17, color(GOLD, a0), role="sans_bold", anchor="mm")
    label(draw, (1030, 256), "双侧 Z 检验 (α=0.05)", 17, color(MINT, a0), role="sans_bold", anchor="mm")

    # Lower-left: Concrete calculation readout
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        lx = 96
        label(draw, (lx, 344), "真实业务参数设定", 19, color(BLUE, a1), role="sans_bold")
        label(draw, (lx, 378), "基线点击 / 转化率：p0 = 5.0%", 18, color(WHITE, a1), role="sans")
        label(draw, (lx, 408), "相对提升 +4%  →  p1 = 5.2%（绝对差 δ = 0.2%）", 18, color(GOLD, a1), role="sans_bold")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        lx = 96
        draw.line((lx, 444, 548, 444), fill=FAINT, width=1)
        label(draw, (lx, 460), "双侧 α = 0.05，要求 80% 检验效能：", 17, color(MUTED, a2), role="sans")
        label(draw, (lx, 494), "每组需 189,938 用户", 26, color(MINT, a2), role="sans_bold")
        label(draw, (lx, 532), "两组总计 379,876（约 38 万流量）", 18, color(WHITE, a2), role="sans")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (96, 572), "若仅跑 10,000 人/组：效能暴跌至 9.9%（90.1% 好模型被漏杀）", 17, color(CORAL, a3), role="sans_bold")

    # Lower-right: Power vs per-arm sample size curve (n = 0 .. 220,000)
    if step >= 2:
        ac = progress(elapsed, 0.65) if step == 2 else 1.0
        box = (624, 348, 1052, 536)
        draw_axis(
            draw,
            box,
            x_ticks=[(0.0, "0"), (0.5, "11万"), (1.0, "22万")],
            y_ticks=[(0.0, "0%"), (0.5, "50%"), (0.8, "80%"), (1.0, "100%")],
            x_label="每组样本量 n",
            y_label="检验效能 Power",
        )
        x0, y0, x1, y1 = box
        n_max = 220000.0
        z_a = norm_ppf(0.975)
        p0, p1 = 0.05, 0.052
        p_bar = 0.5 * (p0 + p1)
        se0_u = math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        se1_u = math.sqrt(p0 * (1.0 - p0) + p1 * (1.0 - p1))
        delta = p1 - p0

        def power_at(n_val):
            n_val = max(500.0, float(n_val))
            crit = z_a * se0_u / math.sqrt(n_val)
            se1 = se1_u / math.sqrt(n_val)
            return 1.0 - norm_cdf((crit - delta) / se1) + norm_cdf((-crit - delta) / se1)

        def _paint_pwr(d, m, s):
            ns = np.linspace(1000.0, n_max, 140)
            pts = []
            for nv in ns:
                px = x0 + (nv / n_max) * (x1 - x0)
                py = y1 - power_at(nv) * (y1 - y0)
                pts.append(m(px, py))
            d.line(pts, fill=(*MINT, int(245 * ac)), width=int(3.0 * s), joint="curve")

            # 80% power reference line & target point (189,938, 0.80)
            nx_opt = x0 + (ab["n_per_arm"] / n_max) * (x1 - x0)
            ny_opt = y1 - 0.80 * (y1 - y0)
            draw_dashed_line(d, m(x0, ny_opt), m(nx_opt, ny_opt), (*MINT, int(170 * ac)), width=1 * s, dash=6 * s, gap=5 * s)
            draw_dashed_line(d, m(nx_opt, ny_opt), m(nx_opt, y1), (*MINT, int(170 * ac)), width=1 * s, dash=6 * s, gap=5 * s)
            d.ellipse((*m(nx_opt - 6, ny_opt - 6), *m(nx_opt + 6, ny_opt + 6)), fill=(*MINT, int(255 * ac)))

            # Step 3: Underpowered point (10,000, 9.9%) with label cleanly below the curve
            if step >= 3:
                a3 = progress(elapsed, 0.55)
                nx_s = x0 + (10000.0 / n_max) * (x1 - x0)
                ny_s = y1 - ab["power_underpowered"] * (y1 - y0)
                d.ellipse((*m(nx_s - 7, ny_s - 7), *m(nx_s + 7, ny_s + 7)), fill=(*CORAL, int(255 * a3)))
                draw_arrow_hi(d, m(nx_s + 98, ny_s - 10), m(nx_s + 12, ny_s - 2), (*CORAL, int(235 * a3)), width=2 * s, head_len=10 * s)

        aa_overlay(draw, (x0 - 10, y0 - 10, x1 + 10, y1 + 10), _paint_pwr)
        nx_opt_px = x0 + (ab["n_per_arm"] / n_max) * (x1 - x0)
        ny_opt_px = y1 - 0.80 * (y1 - y0)
        label(draw, (nx_opt_px - 10, ny_opt_px - 14), "19.0 万/组 → 80%", 15, color(MINT, ac), role="sans_bold", anchor="rb")
        if step >= 3:
            a3 = progress(elapsed, 0.55)
            nx_s_px = x0 + (10000.0 / n_max) * (x1 - x0)
            ny_s_px = y1 - ab["power_underpowered"] * (y1 - y0)
            label(draw, (nx_s_px + 104, ny_s_px - 10), "1 万/组 仅 9.9%", 16, color(CORAL, a3), role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 9: peeking_disaster (10,000 Null Trials Monte Carlo Peeking Inflation)
# ---------------------------------------------------------------------------


def draw_peeking_disaster(draw, step, elapsed, t):
    heading(draw, "偷看数据（Peeking）的假阳性灾难")
    subheading(draw, "10,000 次 H0 零提升蒙特卡洛模拟：一显著就停表会让 5% 防线彻底崩盘", "第三幕 · 统计陷阱")

    pk = peeking_simulation()
    ks = pk["ks"]
    z_crit = pk["z_crit"]

    # Left chart: Real random-walk Z_k trajectories under H0 (true lift = 0)
    box_l = (96, 250, 598, 530)
    draw_axis(
        draw,
        box_l,
        x_ticks=[(0.0, "1"), (0.5, "50"), (1.0, "100")],
        y_ticks=[(0.0, "-3.2"), (0.5, "0"), (1.0, "+3.2")],
        x_label="中途偷看次数 k",
        y_label="实时 Z 统计量",
    )
    lx0, ly0, lx1, ly1 = box_l
    z_lim = 3.2

    def map_z(k_val, z_val):
        px = lx0 + ((k_val - 1.0) / 99.0) * (lx1 - lx0)
        py = ly1 - ((ck.clamp(z_val, -z_lim, z_lim) + z_lim) / (2.0 * z_lim)) * (ly1 - ly0)
        return px, py

    rev_u = progress(elapsed, 1.35) if step == 1 else (0.35 if step == 0 else 1.0)
    n_show = max(2, int(round(rev_u * len(ks))))

    def _paint_paths(d, m, s):
        # Zero baseline & +-1.96 fixed red thresholds
        _, y_zero = map_z(1, 0.0)
        _, y_hi = map_z(1, z_crit)
        _, y_lo = map_z(1, -z_crit)
        d.line((*m(lx0, y_zero), *m(lx1, y_zero)), fill=(*FAINT, 150), width=1 * s)
        draw_dashed_line(d, m(lx0, y_hi), m(lx1, y_hi), (*CORAL, 215), width=2 * s, dash=8 * s, gap=6 * s)
        draw_dashed_line(d, m(lx0, y_lo), m(lx1, y_lo), (*CORAL, 215), width=2 * s, dash=8 * s, gap=6 * s)

        # Two clean blue paths
        for arr in (pk["sample_ok_1"], pk["sample_ok_2"]):
            pts = [m(*map_z(ks[i], arr[i])) for i in range(n_show)]
            d.line(pts, fill=(*BLUE, 130), width=int(1.8 * s), joint="curve")

        # Two false-positive paths stopping when crossing +-1.96
        if step >= 1:
            for arr in (pk["sample_fp_pos"], pk["sample_fp_neg"]):
                hit = int(np.argmax(np.abs(arr) >= z_crit))
                end_i = min(n_show, hit + 1)
                pts = [m(*map_z(ks[i], arr[i])) for i in range(end_i)]
                if len(pts) >= 2:
                    d.line(pts, fill=(*CORAL, 240), width=int(2.6 * s), joint="curve")
                if n_show > hit:
                    hx, hy = map_z(ks[hit], arr[hit])
                    d.ellipse((*m(hx - 6, hy - 6), *m(hx + 6, hy + 6)), fill=(*CORAL, 255), outline=(*WHITE, 230), width=int(1.5 * s))

    aa_overlay(draw, (lx0 - 8, ly0 - 8, lx1 + 8, ly1 + 8), _paint_paths)
    _, y_hi_px = map_z(1, z_crit)
    _, y_lo_px = map_z(1, -z_crit)
    label(draw, (lx1 - 4, y_hi_px - 10), "+1.96 (p<0.05)", 14, CORAL, role="math_bold", anchor="rb")
    label(draw, (lx1 - 4, y_lo_px + 18), "-1.96 (p<0.05)", 14, CORAL, role="math_bold", anchor="rt")
    label(draw, (lx0 + 10, ly0 + 8), "真实提升 = 0（纯噪声游走）", 15, BLUE, role="sans_bold", anchor="lt")
    if step >= 1:
        label(draw, (lx0, ly1 + 46), "红点：中途越界停表 → 假阳性", 15, CORAL, role="sans_bold", anchor="lt")

    # Right chart: Empirical False Positive Rate vs Number of Peeks K
    box_r = (674, 250, 1062, 530)
    peeks = [1, 5, 10, 20, 50, 100]
    fprs = [pk["fpr_table"][k] for k in peeks]
    draw_axis(
        draw,
        box_r,
        x_ticks=[((i + 0.5) / len(peeks), f"{k}次") for i, k in enumerate(peeks)],
        y_ticks=[(0.0, "0%"), (0.5, "22%"), (1.0, "44%")],
        x_label="偷看次数 K",
        y_label="实测假阳性率",
    )
    rx0, ry0, rx1, ry1 = box_r
    y_cap = 0.44

    # Nominal 5% baseline (label placed cleanly on left clear area above 1st bar)
    y_5 = ry1 - (0.05 / y_cap) * (ry1 - ry0)

    def _paint_5line(d, m, s):
        draw_dashed_line(d, m(rx0, y_5), m(rx1, y_5), (*MINT, 200), width=2 * s, dash=6 * s, gap=5 * s)
        # Clean legend swatch in upper-left empty space of right bar chart
        draw_dashed_line(d, m(rx0 + 6, ry0 + 44), m(rx0 + 42, ry0 + 44), (*MINT, 220), width=2 * s, dash=6 * s, gap=4 * s)

    aa_overlay(draw, (rx0 - 4, ry0 + 30, rx1 + 4, int(y_5) + 6), _paint_5line)
    label(draw, (rx0 + 50, ry0 + 44), "名义 5% 阈值", 14, MINT, role="sans_bold", anchor="lm")

    show_bars = 1 if step <= 1 else (4 if step == 2 else 6)
    bar_w = 42
    for i in range(show_bars):
        k_cnt = peeks[i]
        rate = fprs[i]
        if step == 2 and i in (1, 2, 3):
            ab = progress(elapsed, 0.55)
        elif step == 3 and i in (4, 5):
            ab = progress(elapsed, 0.55)
        else:
            ab = 1.0
        cx = rx0 + ((i + 0.5) / len(peeks)) * (rx1 - rx0)
        bh = (rate / y_cap) * (ry1 - ry0) * ab
        col = MINT if k_cnt == 1 else (GOLD if k_cnt <= 20 else CORAL)
        draw.rectangle((cx - bar_w / 2, ry1 - bh, cx + bar_w / 2, ry1), fill=(*col, 230))
        label(draw, (cx, ry1 - bh - 10), f"{rate * 100:.1f}%", 15, color(col, ab), role="math_bold", anchor="ms")

    if step == 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (rx0 + 6, ry0 + 10), "100 次偷看 → 37.8% 假阳性！", 18, color(CORAL, a3), role="sans_bold", anchor="lt")


# ---------------------------------------------------------------------------
# Scene 10: sequential_fix (Fixed +-1.96 vs O'Brien-Fleming vs mSPRT Always-Valid)
# ---------------------------------------------------------------------------


def draw_sequential_fix(draw, step, elapsed, t):
    heading(draw, "合法“边看边停”：动态序贯边界")
    subheading(draw, "把平直的 1.96 换成随样本量收口的边界，锁死全过程总假阳性率", "第三幕 · 序贯破局")

    pk = peeking_simulation()
    ks = pk["ks"]

    # Main plot on left-center (x = 104..800, y = 242..546) showing |Z_k| vs k
    box = (104, 242, 800, 546)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "1"), (0.2, "20"), (0.4, "40"), (0.6, "60"), (0.8, "80"), (1.0, "100")],
        y_ticks=[(0.0, "0"), (1.96 / 6.0, "1.96"), (0.5, "3.0"), (5.0 / 6.0, "5.0")],
        x_label="累计检查步数 k（信息分数）",
        y_label="",
    )
    formula(draw, (104, 224), "|Z_k|", 18, MUTED, anchor="lm")
    label(draw, (148, 224), "统计量与停止边界", 17, MUTED, role="sans", anchor="lm")
    x0, y0, x1, y1 = box
    z_max = 6.0

    def map_abs(k_val, zv):
        px = x0 + ((k_val - 1.0) / 99.0) * (x1 - x0)
        py = y1 - (ck.clamp(zv, 0.0, z_max) / z_max) * (y1 - y0)
        return px, py

    a_of = progress(elapsed, 0.70) if step == 1 else (1.0 if step > 1 else 0.0)
    a_ms = progress(elapsed, 0.70) if step == 2 else 0.0

    def _paint_bounds(d, m, s):
        # The same 2 null trajectories (in |Z|) that tripped fixed 1.96
        for arr in (pk["sample_fp_pos"], pk["sample_fp_neg"]):
            pts = [m(*map_abs(ks[i], abs(arr[i]))) for i in range(len(ks))]
            d.line(pts, fill=(*BLUE, 155), width=int(2.0 * s), joint="curve")

        # Fixed 1.96 red dashed line
        _, y196 = map_abs(1, 1.96)
        draw_dashed_line(d, m(x0, y196), m(x1, y196), (*CORAL, 220), width=2 * s, dash=8 * s, gap=6 * s)

        # Step >= 1: O'Brien-Fleming 5-look boundary (GOLD)
        if step >= 1:
            of_pts = [m(*map_abs(k_v, b_v)) for k_v, b_v in zip(pk["of_looks"], pk["of_bounds"])]
            d.line(of_pts, fill=(*GOLD, int(240 * a_of)), width=int(3.0 * s), joint="curve")
            for k_v, b_v in zip(pk["of_looks"], pk["of_bounds"]):
                px, py = map_abs(k_v, b_v)
                d.ellipse((*m(px - 6, py - 6), *m(px + 6, py + 6)), fill=(*GOLD, int(255 * a_of)))

        # Step >= 2: mSPRT Always-Valid continuous funnel envelope (MINT)
        if step >= 2:
            ms_pts = [m(*map_abs(ks[i], pk["msprt_bound"][i])) for i in range(len(ks)) if pk["msprt_bound"][i] <= z_max]
            if len(ms_pts) >= 2:
                d.line(ms_pts, fill=(*MINT, int(245 * a_ms)), width=int(3.2 * s), joint="curve")

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_bounds)

    # Annotate O'Brien-Fleming first & final points
    if step >= 1:
        p_first = map_abs(pk["of_looks"][0], pk["of_bounds"][0])
        p_last = map_abs(pk["of_looks"][-1], pk["of_bounds"][-1])
        label(draw, (p_first[0] + 10, p_first[1] - 12), "4.56", 15, color(GOLD, a_of), role="math_bold", anchor="lb")
        label(draw, (p_last[0] - 8, p_last[1] - 20), "2.04", 15, color(GOLD, a_of), role="math_bold", anchor="rb")

    # Right summary column (x = 842..1156, y <= 476 to keep mascot zone 100% clear)
    rx = 842
    label(draw, (rx, 224), "固定门槛 ±1.96", 20, CORAL, role="sans_bold")
    label(draw, (rx, 252), "百次偷看实测 FWER：37.8%", 16, WHITE, role="sans")
    label(draw, (rx, 276), "早停立即击穿 5% 防线", 15, MUTED, role="sans")

    if step >= 1:
        draw.line((rx, 308, 1140, 308), fill=FAINT, width=1)
        label(draw, (rx, 320), "O'Brien-Fleming 组序贯", 20, color(GOLD, a_of), role="sans_bold")
        label(draw, (rx, 348), "5 次期中实测 FWER：4.87%", 16, color(WHITE, a_of), role="sans")
        label(draw, (rx, 372), "前期极严、预算留终点（临床标配）", 15, color(MUTED, a_of), role="sans")

    if step >= 2:
        draw.line((rx, 404, 1140, 404), fill=FAINT, width=1)
        label(draw, (rx, 416), "mSPRT 始终有效（KDD 2017）", 20, color(MINT, a_ms), role="sans_bold")
        label(draw, (rx, 444), "百次偷看实测 FWER：2.15%", 16, color(WHITE, a_ms), role="sans")
        label(draw, (rx, 468), "随时看表皆合法 ≤ 5%（A/B 平台）", 15, color(MUTED, a_ms), role="sans")


# ---------------------------------------------------------------------------
# Scene 11: phase3_rct (STEP 1 NEJM 2021 + FDA Two-Trial 0.025^2 = 0.000625)
# ---------------------------------------------------------------------------


def draw_phase3_rct(draw, step, elapsed, t):
    heading(draw, "新药 III 期双盲 RCT 与 FDA 红线")
    subheading(draw, "生物统计最庄严的战场：揭盲前锁死方案，守住患者安全底线", "第四幕 · 生物医药")

    fda = clinical_fda_stats()

    # Left half: STEP 1 (Wilding et al., NEJM 2021) exact clinical outcome
    lx = 96
    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step > 1 else 0.45)
    label(draw, (lx, 224), "STEP 1 III 期随机双盲对照试验", 22, color(WHITE, a1), role="sans_bold")
    label(draw, (lx, 256), "Wilding et al., NEJM 2021 · N = 1,961（2:1 随机入组）", 16, color(MUTED, a1), role="sans")

    if step >= 1:
        # Clean horizontal bar comparison of 68-week mean weight change
        bar_x0 = lx
        bar_max_w = 410.0
        scale_pct = 18.0  # -18% maps to full bar width
        w_drug = (abs(fda["step1_drug_pct"]) / scale_pct) * bar_max_w * a1
        w_plac = (abs(fda["step1_placebo_pct"]) / scale_pct) * bar_max_w * a1

        # Semaglutide bar
        label(draw, (bar_x0, 298), "司美格鲁肽 2.4 mg（n = 1,306）", 17, color(MINT, a1), role="sans_bold")
        draw.rectangle((bar_x0, 326, bar_x0 + w_drug, 358), fill=(*MINT, 225))
        label(draw, (bar_x0 + w_drug + 12, 342), "-14.9%", 22, color(MINT, a1), role="math_bold", anchor="lm")

        # Placebo bar
        label(draw, (bar_x0, 380), "安慰剂对照（n = 655）", 17, color(BLUE, a1), role="sans_bold")
        draw.rectangle((bar_x0, 408, bar_x0 + w_plac, 440), fill=(*BLUE, 195))
        label(draw, (bar_x0 + w_plac + 12, 424), "-2.4%", 22, color(BLUE, a1), role="math_bold", anchor="lm")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((lx, 466, 578, 466), fill=FAINT, width=1)
        label(draw, (lx, 482), "净疗效差：-12.4 百分点   (95% CI: -13.4 至 -11.5)", 18, color(GOLD, a2), role="sans_bold")
        label(draw, (lx, 514), "双侧 P < 0.001 · 统计分析计划（SAP）揭盲前锁定", 16, color(WHITE, a2), role="sans")
        label(draw, (lx, 544), "独立数据监查委员会（DSMB）按序贯边界实时守门", 16, color(MUTED, a2), role="sans")

    # Vertical divider
    draw.line((616, 220, 616, 566), fill=FAINT, width=2)

    # Right half: FDA Two-Trial Evidentiary Standard (0.025 x 0.025 = 0.000625)
    rx = 652
    a3 = progress(elapsed, 0.65) if step == 3 else (0.35 if step < 3 else 1.0)
    label(draw, (rx, 224), "FDA 确证性审批红线", 22, color(CORAL if step == 3 else WHITE, a3), role="sans_bold")
    label(draw, (rx, 256), "传统“两项独立充分对照试验”标准", 16, color(MUTED, a3), role="sans")

    if step >= 3:
        # Minimalist underline-style serial gates (consistent with scene 8 aesthetic)
        def _paint_gates(d, m, s):
            d.line((*m(656, 372), *m(828, 372)), fill=(*BLUE, int(230 * a3)), width=2 * s)
            d.line((*m(656, 304), *m(828, 304)), fill=(*BLUE, int(90 * a3)), width=1 * s)
            draw_arrow_hi(d, m(836, 338), m(884, 338), (*WHITE, int(220 * a3)), width=2 * s, head_len=10 * s)
            d.line((*m(892, 372), *m(1064, 372)), fill=(*GOLD, int(230 * a3)), width=2 * s)
            d.line((*m(892, 304), *m(1064, 304)), fill=(*GOLD, int(90 * a3)), width=1 * s)

        aa_overlay(draw, (648, 294, 1080, 384), _paint_gates)
        label(draw, (742, 324), "独立试验 I", 18, color(BLUE, a3), role="sans_bold", anchor="mm")
        label(draw, (742, 354), "单侧 α ≤ 0.025", 16, color(WHITE, a3), role="math_bold", anchor="mm")
        label(draw, (978, 324), "独立试验 II", 18, color(GOLD, a3), role="sans_bold", anchor="mm")
        label(draw, (978, 354), "单侧 α ≤ 0.025", 16, color(WHITE, a3), role="math_bold", anchor="mm")

        formula(draw, (rx, 434), "α_{联合} = 0.025 × 0.025 = 0.000625", 25, color(CORAL, a3), anchor="lm")
        label(draw, (rx, 474), "无效新药侥幸获批概率 ≈ 1 / 1,600", 20, color(MINT, a3), role="sans_bold")
        label(draw, (rx, 508), "单试验特批需配确证证据或同等严格 α 阈值", 15, color(MUTED, a3), role="sans")


# ---------------------------------------------------------------------------
# Scene 12: takeaway (Unified Blueprint + Teaser for S3E02 FDR)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图，三个世界")
    subheading(draw, "从罗桑斯特德午茶到 AI 分流与新药审批：守住犯错的数学底线", "第四幕 · 融会贯通")

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    cols = [
        (
            96,
            "历史原点 · 1920s–1935",
            "八杯奶茶与精确 p 值",
            BLUE,
            [
                "先立零假设 H0 排布基准",
                "C(8,4)=70，全对 p=1.43%",
                "p = P(极端数据 | H0)",
                "绝不可颠倒为 P(H0 | 数据)",
            ],
        ),
        (
            452,
            "数学引擎 · 1933",
            "奈曼-皮尔逊最优框架",
            GOLD,
            [
                "引入 H1，划分 α、β 与效能",
                "似然比 f1/f0 > k 效能最高",
                "__FORMULA_SAMPLE_SIZE__",
                "效应减半 → 样本量翻四倍",
            ],
        ),
        (
            808,
            "现代双战场 · 当代",
            "AI 实验与新药红线",
            MINT,
            [
                "A/B 测试：偷看百次假阳性 37.8%",
                "O'Brien-Fleming / mSPRT 护航",
                "STEP 1：1,961 例双盲锁方案",
                "FDA 双试验：0.025² = 1/1600",
            ],
        ),
    ]

    for idx, (cx, tag, title, col, items) in enumerate(cols):
        if idx > 0:
            draw.line((cx - 22, 224, cx - 22, 466), fill=FAINT, width=1)
        label(draw, (cx, 226), tag, 16, color(col, a0), role="sans_bold")
        label(draw, (cx, 256), title, 23, color(WHITE, a0), role="sans_bold")
        draw.line((cx, 294, cx + 286, 294), fill=color(col, a0 * 0.65), width=2)
        for j, line in enumerate(items):
            if line == "__FORMULA_SAMPLE_SIZE__":
                label(draw, (cx, 323 + j * 38), "·", 16, color(WHITE, a0), role="sans", anchor="lm")
                formula(draw, (cx + 18, 323 + j * 38), r"n = 2(z_{\alpha/2}+z_\beta)^2\,\sigma^2/\delta^2", 16, color(WHITE, a0), anchor="lm")
            else:
                label(draw, (cx, 314 + j * 38), "·  " + line, 16, color(MUTED if j % 2 else WHITE, a0), role="sans")

    # Step 1: Teaser for S3E02 (Multiple Testing & FDR)
    if step >= 1:
        a1 = progress(elapsed, 0.55)
        draw.line((96, 492, 1086, 492), fill=FAINT, width=1)
        label(draw, (96, 514), "下集预告 · S3E02", 18, color(CORAL, a1), role="sans_bold")
        label(
            draw,
            (96, 546),
            "今天只检验了 1 个假设；若同时检验 20,000 个基因或给死三文鱼扫脑，5% 防线如何瞬间崩塌？",
            19,
            color(WHITE, a1),
            role="sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 13: outro (Minimalist Pure-Black Closing Aphorism)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.75) if step == 0 else 1.0
    label(
        draw,
        (WIDTH / 2, 304),
        "显著性检验不是真理的印章，",
        42,
        color(WHITE, a0),
        role="serif_heavy",
        anchor="mm",
    )
    label(
        draw,
        (WIDTH / 2, 368),
        "而是我们在不确定性里给自己定下的犯错上限。",
        42,
        color(BLUE, a0),
        role="serif_heavy",
        anchor="mm",
    )

    if step >= 1:
        a1 = progress(elapsed, 0.65)
        draw.line((WIDTH / 2 - 140, 434, WIDTH / 2 + 140, 434), fill=color(FAINT, a1), width=2)
        label(
            draw,
            (WIDTH / 2, 472),
            "钟形之外  ·  BeyondTheBell  ·  S3E01",
            22,
            color(MUTED, a1),
            role="sans",
            anchor="mm",
        )
        label(
            draw,
            (WIDTH / 2 - 18, 536),
            "Ref: Fisher (1925, 1935) · Neyman & Pearson (1933) · O'Brien & Fleming (1979) · ASA (2016) · Johari et al. (2017) · Wilding et al. (NEJM 2021)",
            14,
            color((130, 140, 158), a1),
            role="sans",
            anchor="mm",
        )
