"""Act 1 & Act 2 visual scenes (scenes 1–6) for S5E08: Experimental Design & Orthogonal Arrays."""

import math

from cinekit.easing import clamp, smoothstep

from .styles import (
    BLUE,
    COLOR_MAP,
    CORAL,
    CUBE_VERTS,
    FAINT,
    GOLD,
    INK,
    L4_VERT_INDICES,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_check_badge,
    draw_cross_badge,
    draw_dashed_line,
    draw_dot_hi,
    draw_factorial_cube_hi,
    draw_glow_polyline_hi,
    draw_l4_table,
    formula,
    heading,
    label,
    paste_portrait,
    portrait_fisher,
    progress,
    project_3d,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: hook_block_and_cube (6 steps: 0..5)
# ---------------------------------------------------------------------------


def draw_hook_block_and_cube(draw, step, elapsed, t):
    if step < 5:
        heading(draw, "从三中心区组，到八个组合的难题", size=42)
    else:
        heading(draw, "三个因素有八种搭配，做四种能看出什么？", size=40)
    subheading(draw, "数理统计专题《从样本到结论》第 8 集（收官） · 第 12 章 试验设计", right_text="§12.1–12.4")

    # Left stage (x=88..670): 54-participant 3-center randomized block layout (steps 0..3)
    # transitioning smoothly to 3D 2^3 factorial cube in steps 4..5
    if step <= 3:
        is_bad = (step == 2)
        p_bad = progress(elapsed, 0.65) if is_bad else 0.0

        label(
            draw,
            (92, 212),
            "反面教材：若按中心整组分配 → 剂量与中心完全混杂！" if is_bad else "贯穿全专题的 54 人三中心随机试验（每格 6 人）",
            20,
            CORAL if is_bad else MUTED,
            role="sans_bold" if is_bad else "sans",
        )

        # 3 Centers (rows) x 3 Arms (columns) dot matrix
        col_xs = (255.0, 415.0, 575.0)
        row_ys = (292.0, 396.0, 500.0)
        arm_names = ("对照组", "低剂量", "高剂量")
        arm_cols = (BLUE, GOLD, MINT)
        center_names = ("中心 1", "中心 2", "中心 3")

        for j, (aname, acol) in enumerate(zip(arm_names, arm_cols)):
            label(draw, (col_xs[j], 250), aname, 19, acol, role="sans_bold", anchor="mm")
        for i, cname in enumerate(center_names):
            label(draw, (112, row_ys[i]), cname, 19, VIOLET if step >= 1 else WHITE, role="sans_bold", anchor="lm")

        def _paint_trial_grid(d, m, s):
            # Subtle horizontal row guides
            for ry in row_ys:
                d.line((*m(188, ry + 36), *m(645, ry + 36)), fill=(*FAINT, 110), width=max(1, s))

            for r in range(3):
                for c in range(3):
                    # In bad design (step == 2), only diagonal cells (r == c) get all 18 dots
                    if not is_bad:
                        cx_cell, cy_cell = col_xs[c], row_ys[r]
                        col = arm_cols[c]
                        # 6 participants in a neat 3x2 cluster
                        for k in range(6):
                            dx = ((k % 3) - 1.0) * 22.0
                            dy = ((k // 3) - 0.5) * 22.0
                            pulse = 1.0 + 0.08 * math.sin(t * 2.4 + r * 1.1 + c * 0.7 + k * 0.5)
                            draw_dot_hi(d, m(cx_cell + dx, cy_cell + dy), 5.8 * pulse, col, s, alpha=0.95, glow=True)
                    else:
                        if r == c:
                            cx_cell, cy_cell = col_xs[c], row_ys[r]
                            col = arm_cols[c]
                            # All 18 participants crammed into one center!
                            for k in range(18):
                                dx = ((k % 6) - 2.5) * 16.0
                                dy = ((k // 6) - 1.0) * 16.0
                                draw_dot_hi(d, m(cx_cell + dx, cy_cell + dy), 4.6, col, s, alpha=0.95, glow=False)
                        else:
                            # Cross out empty cells
                            cx_cell, cy_cell = col_xs[c], row_ys[r]
                            draw_dashed_line(
                                d, m(cx_cell - 38, cy_cell), m(cx_cell + 38, cy_cell),
                                (*CORAL, int(125 * p_bad)), width=max(1, int(1.6 * s)), dash=6 * s, gap=5 * s,
                            )

        aa_overlay(draw, (175, 260, 665, 560), _paint_trial_grid)

        if is_bad:
            label(draw, (415, 564), "高剂量全在中心 3：药效 与 医院差异 彻底绑死", 19, color(CORAL, p_bad), role="sans_bold", anchor="mm")
        else:
            label(draw, (415, 564), "3 中心 × 3 剂量组 × 每格 6 人 = 54 人均衡区组", 18, MUTED, anchor="mm")

        # Right side (x=710..1180)
        draw.line((690, 218, 690, 540), fill=FAINT, width=1)
        if step <= 2:
            rx = 720
            label(draw, (rx, 224), "为什么收数据前就要讲设计？", 22, GOLD, role="sans_bold")
            items = [
                ("01", "前七集都在“拿到数据后怎么算”", WHITE, step >= 0),
                ("02", "可数据排列失衡，再强的公式也救不回", GOLD, step >= 1),
                ("03", "分组若与中心绑定，真实药效无法拆解", CORAL, step >= 2),
            ]
            for idx, (tag, txt, col, show) in enumerate(items):
                if show:
                    a = progress(elapsed, 0.55) if (idx == step) else 1.0
                    yy = 282 + idx * 72
                    label(draw, (rx, yy), tag, 20, color(col, a), role="math_bold")
                    label(draw, (rx + 42, yy), txt, 19, color(WHITE if idx < 2 else CORAL, a), role="sans")
        else:
            # Step 3: R. A. Fisher archival portrait + 1935 quote
            a3 = progress(elapsed, 0.65)
            paste_portrait(draw, portrait_fisher(154, 184), 818, 336, alpha=a3, ring_color=GOLD, ring_alpha=165)
            label(draw, (818, 456), "Ronald A. Fisher", 20, color(WHITE, a3), role="math_bold", anchor="mm")
            label(draw, (818, 484), "1935《试验设计》", 18, color(GOLD, a3), role="sans_bold", anchor="mm")
            label(draw, (934, 272), "数据怎么采集，", 22, color(WHITE, a3), role="serif_heavy")
            label(draw, (934, 312), "早已决定了结论", 22, color(GOLD, a3), role="serif_heavy")
            label(draw, (934, 352), "能不能立得住。", 22, color(WHITE, a3), role="serif_heavy")
            label(draw, (934, 412), "洛桑农业试验站", 17, color(MUTED, a3))
            label(draw, (934, 438), "现代试验设计奠基", 17, color(MUTED, a3))
    else:
        # Steps 4..5: Left 3D 2^3 cube (all 8 points -> 4 L4 points preview), Right problem statement
        a_cube = progress(elapsed, 0.65) if step == 4 else 1.0
        p_l4 = progress(elapsed, 0.75) if step == 5 else 0.0
        yaw = 0.56 + 0.16 * math.sin(t * 0.65)

        def _paint_cube(d, m, s):
            draw_factorial_cube_hi(
                d, m, s, 358.0, 396.0, 108.0,
                yaw=yaw, pitch=0.35,
                highlight_l4=p_l4,
                show_tetra=p_l4 * 0.85,
                show_axes=True,
                dim_non_l4=(step == 5),
            )

        aa_overlay(draw, (120, 210, 610, 585), _paint_cube)

        # Axis tip legends
        p_a = project_3d(1.34, -1.12, -1.12, 358.0, 396.0, 108.0, yaw=yaw, pitch=0.35)
        p_b = project_3d(-1.12, 1.34, -1.12, 358.0, 396.0, 108.0, yaw=yaw, pitch=0.35)
        p_c = project_3d(-1.12, -1.12, 1.34, 358.0, 396.0, 108.0, yaw=yaw, pitch=0.35)
        label(draw, (p_a[0], p_a[1]), "A", 20, GOLD, role="math_bold", anchor="mm")
        label(draw, (p_b[0], p_b[1]), "B", 20, BLUE, role="math_bold", anchor="mm")
        label(draw, (p_c[0], p_c[1]), "C", 20, MINT, role="math_bold", anchor="mm")

        draw.line((652, 224, 652, 540), fill=FAINT, width=1)
        rx = 690
        label(draw, (rx, 232), "多因素试验的核心矛盾", 22, color(GOLD, a_cube), role="sans_bold")
        formula(draw, (rx, 294), r"3\text{ 个二水平因素} \;\Rightarrow\; 2^3 = 8\text{ 种搭配}", 26, color(WHITE, a_cube), anchor="lm", color_map=COLOR_MAP)
        label(draw, (rx, 356), "• 全部做完：信息最全，但成本与周期翻倍", 19, color(MUTED, a_cube))
        if step >= 5:
            a5 = progress(elapsed, 0.65)
            formula(draw, (rx, 418), r"L_4(2^3)\text{：只选 } 4\text{ 个对称顶点}", 26, color(GOLD, a5), anchor="lm", color_map=COLOR_MAP)
            label(draw, (rx, 474), "① 能看出哪些主因素？", 19, color(MINT, a5), role="sans_bold")
            label(draw, (rx, 508), "② 省掉一半试验，会付出什么代价？", 19, color(CORAL, a5), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 2: three_principles (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_three_principles(draw, step, elapsed, t):
    heading(draw, "§12.1 试验设计三原则：重复、随机、区组", size=41)
    subheading(draw, "以 54 人三中心试验拆解费雪三条铁律", right_text="教材第 12 章 §12.1（344）")

    # Three crisp vertical lanes on the pure dark stage (no heavy cards, only thin vertical dividers)
    lanes = [
        (88, 418, "01", "重复 Replication", GOLD, step >= 1),
        (456, 786, "02", "随机化 Randomization", BLUE, step >= 3),
        (824, 1154, "03", "局部控制 Blocking", MINT, step >= 5),
    ]
    draw.line((437, 224, 437, 560), fill=FAINT, width=1)
    draw.line((805, 224, 805, 560), fill=FAINT, width=1)

    for idx, (x0, x1, num, title, col, active) in enumerate(lanes):
        cx = 0.5 * (x0 + x1)
        is_current = (
            (idx == 0 and step in (1, 2))
            or (idx == 1 and step in (3, 4))
            or (idx == 2 and step in (5, 6))
        )
        alp = 1.0 if active else 0.25
        if idx == 0 and step == 1:
            alp = progress(elapsed, 0.55)
        elif idx == 1 and step == 3:
            alp = progress(elapsed, 0.55)
        elif idx == 2 and step == 5:
            alp = progress(elapsed, 0.55)

        label(draw, (x0 + 8, 224), num, 22, color(col, alp), role="math_bold")
        label(draw, (x0 + 48, 224), title, 21, color(WHITE if is_current else col, alp), role="sans_bold")
        draw.line((x0 + 8, 258, x1 - 8, 258), fill=color(col if is_current else FAINT, alp), width=2 if is_current else 1)

    # Lane 1 Visual: Replication (n=1 vs n=6 dots + SE = sigma / sqrt(n))
    a1 = 1.0 if step >= 2 else (progress(elapsed, 0.55) if step == 1 else 0.22)
    def _paint_rep(d, m, s):
        # Top row: n=1 single dot (no spread!)
        d.line((*m(116, 312), *m(394, 312)), fill=(*FAINT, int(180 * a1)), width=max(1, int(1.6 * s)))
        draw_dot_hi(d, m(255, 312), 6.2, CORAL, s, alpha=a1, glow=(step >= 1))
        # Bottom row: n=6 dots showing spread + mean
        d.line((*m(116, 386), *m(394, 386)), fill=(*FAINT, int(180 * a1)), width=max(1, int(1.6 * s)))
        pts_6 = (-3, -1, 1, 3, 5, 7)
        for idx_p, val in enumerate(pts_6):
            px = 255 + (val - 2.0) * 19.0
            bob = 2.0 * math.sin(t * 2.5 + idx_p) if step in (1, 2) else 0.0
            draw_dot_hi(d, m(px, 386 + bob), 5.6, GOLD, s, alpha=a1, glow=(step >= 1))
        # Mean tick
        d.line((*m(255, 366), *m(255, 406)), fill=(*MINT, int(210 * a1)), width=max(2, int(2.0 * s)))
    aa_overlay(draw, (100, 280, 410, 425), _paint_rep)
    label(draw, (112, 276), "仅 n = 1：看不出随机波动", 16, color(CORAL, a1))
    label(draw, (112, 344), "独立重复 n = 6：暴露纯误差", 16, color(GOLD, a1), role="sans_bold")
    if step >= 2:
        a1b = progress(elapsed, 0.55) if step == 2 else 1.0
        formula(draw, (112, 460), r"\text{SE} = \frac{\sigma}{\sqrt{n}}", 25, color(WHITE, a1b), anchor="lm", color_map=COLOR_MAP)
        label(draw, (112, 512), "• 给出误差方差估计", 17, color(MUTED, a1b))
        label(draw, (112, 540), "• 同步压低均值标准误", 17, color(MUTED, a1b))

    # Lane 2 Visual: Randomization (18 patients shuffled into 3 arms)
    a2 = 1.0 if step >= 4 else (progress(elapsed, 0.55) if step == 3 else 0.22)
    def _paint_rand(d, m, s):
        arm_cols = (BLUE, GOLD, MINT)
        for i in range(18):
            lx = 486 + (i % 3) * 18.0
            ly = 304 + (i // 3) * 19.0
            draw_dot_hi(d, m(lx, ly), 4.4, MUTED, s, alpha=a2 * 0.85, glow=False)
        for col_id in range(3):
            cy_arm = 312.0 + col_id * 42.0
            draw_arrow_hi(
                d, m(546, 354), m(626, cy_arm),
                (*arm_cols[col_id], int(185 * a2)), width=max(1, int(1.8 * s)), head_len=9 * s,
            )
            for k in range(6):
                rx = 650.0 + (k % 3) * 22.0
                ry = cy_arm + ((k // 3) - 0.5) * 14.0
                draw_dot_hi(d, m(rx, ry), 4.8, arm_cols[col_id], s, alpha=a2, glow=(step in (3, 4)))
    aa_overlay(draw, (465, 290, 775, 434), _paint_rand)
    label(draw, (478, 272), "同中心 18 人", 16, color(MUTED, a2))
    label(draw, (644, 272), "随机分入三组", 16, color(BLUE, a2), role="sans_bold")
    if step >= 4:
        a2b = progress(elapsed, 0.55) if step == 4 else 1.0
        label(draw, (478, 456), "未知混杂（作息、隐性病程）", 17, color(WHITE, a2b), role="sans_bold")
        label(draw, (478, 488), "→ 均摊进三组，期望偏倚归零", 17, color(BLUE, a2b))
        label(draw, (478, 526), "• 因果推断的统计底气", 17, color(MUTED, a2b))

    # Lane 3 Visual: Local Control / Blocking (3 Centers each hold Blue/Gold/Mint)
    a3 = 1.0 if step >= 6 else (progress(elapsed, 0.55) if step == 5 else 0.22)
    def _paint_block(d, m, s):
        arm_cols = (BLUE, GOLD, MINT)
        for r in range(3):
            by = 302 + r * 42.0
            d.rounded_rectangle((*m(844, by - 14), *m(1136, by + 14)), radius=6 * s, outline=(*VIOLET, int(160 * a3)), width=max(1, int(1.6 * s)))
            for c in range(3):
                bx = 934 + c * 68.0
                for k in range(3):
                    draw_dot_hi(d, m(bx + (k - 1) * 13.0, by), 4.0, arm_cols[c], s, alpha=a3, glow=(step in (5, 6)))
    aa_overlay(draw, (830, 280, 1155, 425), _paint_block)
    for r in range(3):
        label(draw, (854, 302 + r * 42), f"中心 {r+1}", 15, color(VIOLET, a3), role="sans_bold", anchor="lm")
    if step >= 6:
        a3b = progress(elapsed, 0.55) if step == 6 else 1.0
        formula(draw, (844, 460), r"SS_T = SS_{\text{处理}} + SS_{\text{中心}} + SS_e", 21, color(WHITE, a3b), anchor="lm", color_map=COLOR_MAP)
        label(draw, (844, 506), "• 剥离中心差异，压小纯误差", 17, color(MINT, a3b), role="sans_bold")
        label(draw, (844, 536), "• 衔接 S1E05 与 S5E06", 17, color(MUTED, a3b))


# ---------------------------------------------------------------------------
# Scene 3: full_factorial_vs_l4 (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_full_factorial_vs_l4(draw, step, elapsed, t):
    heading(draw, "§12.2 从 8 点全因子到正交表 L4(2³)", size=41)
    subheading(draw, "立方体中的内接正四面体：整齐可比与均衡分散", right_text="教材第 12 章 §12.2（349）")

    # Left stage: 3D factorial cube (x=100..590)
    yaw = 0.54 + 0.18 * math.sin(t * 0.62)
    p_l4 = 0.0 if step < 4 else (progress(elapsed, 0.75) if step == 4 else 1.0)
    p_tetra = 0.0 if step < 5 else (progress(elapsed, 0.75) if step == 5 else 1.0)

    def _paint_cube(d, m, s):
        proj = draw_factorial_cube_hi(
            d, m, s, 342.0, 398.0, 110.0,
            yaw=yaw, pitch=0.35,
            highlight_l4=p_l4,
            show_tetra=p_tetra,
            show_axes=True,
            dim_non_l4=(step >= 4),
        )
        # Step 2: Highlight OFAT (One-Factor-At-a-Time) L-shaped corner path from vertex 0 -> 4, 2, 1
        if step == 2:
            p2 = progress(elapsed, 0.6)
            for nb in (1, 2, 4):
                draw_glow_polyline_hi(d, [m(proj[0][0], proj[0][1]), m(proj[nb][0], proj[nb][1])], CORAL, s, width=2.8, alpha=0.9 * p2)
                draw_dot_hi(d, m(proj[nb][0], proj[nb][1]), 7.4, CORAL, s, alpha=p2, glow=True)
            draw_dot_hi(d, m(proj[0][0], proj[0][1]), 7.8, CORAL, s, alpha=p2, glow=True)

    aa_overlay(draw, (110, 210, 580, 588), _paint_cube)

    # Coordinate labels & vertex tags for the 4 L4 points
    p_a = project_3d(1.34, -1.12, -1.12, 342.0, 398.0, 110.0, yaw=yaw, pitch=0.35)
    p_b = project_3d(-1.12, 1.34, -1.12, 342.0, 398.0, 110.0, yaw=yaw, pitch=0.35)
    p_c = project_3d(-1.12, -1.12, 1.34, 342.0, 398.0, 110.0, yaw=yaw, pitch=0.35)
    label(draw, (p_a[0], p_a[1]), "A", 20, GOLD, role="math_bold", anchor="mm")
    label(draw, (p_b[0], p_b[1]), "B", 20, BLUE, role="math_bold", anchor="mm")
    label(draw, (p_c[0], p_c[1]), "C", 20, MINT, role="math_bold", anchor="mm")

    if step >= 4:
        a_tag = progress(elapsed, 0.55) if step == 4 else 1.0
        l4_tags = [
            (0, "#1 (1,1,1)", (-30, 22)),
            (3, "#2 (1,2,2)", (10, -24)),
            (5, "#3 (2,1,2)", (32, -20)),
            (6, "#4 (2,2,1)", (30, 22)),
        ]
        for v_idx, txt, (ox, oy) in l4_tags:
            vx, vy, vz = CUBE_VERTS[v_idx]
            sx, sy, _ = project_3d(vx, vy, vz, 342.0, 398.0, 110.0, yaw=yaw, pitch=0.35)
            label(draw, (sx + ox, sy + oy), txt, 15, color(GOLD, a_tag), role="math_bold", anchor="mm")

    # Right stage (x=620..1180)
    draw.line((602, 220, 602, 560), fill=FAINT, width=1)
    rx = 636

    if step <= 3:
        label(draw, (rx, 224), "全因子与单因素轮换的困境", 22, WHITE, role="sans_bold")
        formula(draw, (rx, 282), r"2^3 = 8 \quad\longrightarrow\quad 2^7 = 128", 27, GOLD if step == 3 else WHITE, anchor="lm", color_map=COLOR_MAP)
        if step >= 1:
            a1 = progress(elapsed, 0.5) if step == 1 else 1.0
            label(draw, (rx, 340), "• 全因子试验：8 个顶点无遗漏，成本呈指数暴涨", 18, color(BLUE if step == 1 else MUTED, a1))
        if step >= 2:
            a2 = progress(elapsed, 0.5) if step == 2 else 1.0
            label(draw, (rx, 388), "• 单因素轮换（红线）：只缩在一角，既失衡又漏交互", 18, color(CORAL if step == 2 else MUTED, a2), role="sans_bold" if step == 2 else "sans")
        if step >= 3:
            a3 = progress(elapsed, 0.55)
            # Clean exponential bar comparison: k=3 (8), k=5 (32), k=7 (128)
            bars = [("k=3", 8, BLUE), ("k=5", 32, GOLD), ("k=7", 128, CORAL)]
            for idx, (lbl, val, bcol) in enumerate(bars):
                by = 446 + idx * 36
                bw = 360.0 * (val / 128.0) * a3
                label(draw, (rx, by), lbl, 17, color(MUTED, a3), role="math")
                def _bar(d, m, s, _by=by, _bw=bw, _c=bcol):
                    d.rounded_rectangle((*m(rx + 56, _by - 4), *m(rx + 56 + max(8, _bw), _by + 18)), radius=4 * s, fill=(*_c, 220))
                aa_overlay(draw, (rx + 50, by - 8, rx + 430, by + 24), _bar, scale=2)
                label(draw, (rx + 68 + max(8, bw), by + 7), f"{val} 次", 17, color(bcol, a3), role="sans_bold", anchor="lm")
    else:
        # Steps 4..7: Crisp L4(2^3) table + orthogonality properties
        a4 = progress(elapsed, 0.55) if step == 4 else 1.0
        label(draw, (rx, 218), "正交表 L4(2³) · 4 次均衡试验", 22, color(GOLD, a4), role="sans_bold")

        headers = ["试验号", "因素 A", "因素 B", "因素 C"]
        rows = [
            ["1", "1", "1", "1"],
            ["2", "1", "2", "2"],
            ["3", "2", "1", "2"],
            ["4", "2", "2", "1"],
        ]
        ccols = {}
        for r_i, row in enumerate(rows):
            ccols[(r_i, 0)] = MUTED
            ccols[(r_i, 1)] = GOLD if (step >= 6 or row[1] == "2") else WHITE
            ccols[(r_i, 2)] = BLUE if (step >= 7 or row[2] == "2") else WHITE
            ccols[(r_i, 3)] = MINT if (step >= 7 or row[3] == "2") else WHITE

        draw_l4_table(
            draw, rx, 260, [96, 126, 126, 126], 42,
            headers, rows,
            header_colors=[MUTED, GOLD, BLUE, MINT],
            cell_colors=ccols,
            alpha=a4,
            font_size=20,
        )

        if step >= 6:
            a6 = progress(elapsed, 0.55) if step == 6 else 1.0
            label(draw, (rx, 486), "① 整齐可比：每列 1 与 2 各出现 2 次", 18, color(GOLD if step == 6 else WHITE, a6), role="sans_bold")
        if step >= 7:
            a7 = progress(elapsed, 0.55)
            label(draw, (rx, 520), "② 均衡分散：任两列含 (1,1)(1,2)(2,1)(2,2)", 18, color(MINT, a7), role="sans_bold")
            formula(draw, (rx, 560), r"A\cdot B = A\cdot C = B\cdot C = 0\;\;(\pm 1\text{ 编码})", 21, color(WHITE, a7), anchor="lm", color_map=COLOR_MAP)


# ---------------------------------------------------------------------------
# Scene 4: range_analysis_worked (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_range_analysis_worked(draw, step, elapsed, t):
    heading(draw, "§12.3 直观极差分析：手算 10、6、2", size=41)
    subheading(draw, "L4(2³) 响应 y = (10, 14, 18, 26)，总均值 17", right_text="教材第 12 章 §12.3（351）")

    # Left stage (x=88..592): L4 table + K1/K2/mean1/mean2/R summary rows
    headers = ["号", "A", "B", "C", "响应 y"]
    rows = [
        ["1", "1", "1", "1", "10"],
        ["2", "1", "2", "2", "14"],
        ["3", "2", "1", "2", "18"],
        ["4", "2", "2", "1", "26"],
    ]

    # Highlight rows being grouped at current step
    row_hl = {}
    if step == 2:
        row_hl = {0: GOLD, 1: GOLD}
    elif step == 3:
        row_hl = {2: GOLD, 3: GOLD}
    elif step == 4:
        row_hl = {0: GOLD, 1: GOLD, 2: BLUE, 3: BLUE}
    elif step == 5:
        row_hl = {0: BLUE, 2: BLUE}
    elif step == 6:
        row_hl = {0: MINT, 3: MINT}
    elif step == 7:
        row_hl = {3: GOLD}

    ccols = {}
    for r_i in range(4):
        ccols[(r_i, 0)] = MUTED
        ccols[(r_i, 1)] = GOLD if step in (2, 3, 4, 7) else WHITE
        ccols[(r_i, 2)] = BLUE if step in (5, 7) else WHITE
        ccols[(r_i, 3)] = MINT if step in (6, 7) else WHITE
        ccols[(r_i, 4)] = GOLD if step >= 1 else MUTED

    draw_l4_table(
        draw, 88, 214, [62, 92, 92, 92, 128], 40,
        headers, rows,
        header_colors=[MUTED, GOLD, BLUE, MINT, WHITE],
        row_highlights=row_hl,
        cell_colors=ccols,
        font_size=19,
    )

    # Summary rows underneath table (K1, K2, mean1, mean2, R)
    sum_y0 = 424
    col_cx = (119, 196, 288, 380)
    sum_rows = [
        ("K1", "24" if step >= 2 else "", "28" if step >= 5 else "", "36" if step >= 6 else "", MUTED),
        ("K2", "44" if step >= 3 else "", "40" if step >= 5 else "", "32" if step >= 6 else "", MUTED),
        ("均值1", "12" if step >= 2 else "", "14" if step >= 5 else "", "18" if step >= 6 else "", WHITE),
        ("均值2", "22" if step >= 3 else "", "20" if step >= 5 else "", "16" if step >= 6 else "", WHITE),
        ("极差 R", "10" if step >= 4 else "", "6" if step >= 5 else "", "2" if step >= 6 else "", GOLD),
    ]
    for r_idx, (rname, va, vb, vc, base_col) in enumerate(sum_rows):
        ry = sum_y0 + r_idx * 32
        if r_idx == 4:
            draw.line((88, ry - 14, 554, ry - 14), fill=FAINT, width=1)
        label(draw, (88, ry), rname, 17, base_col, role="sans_bold" if r_idx == 4 else "sans", anchor="lm")
        for c_idx, (val, col_f) in enumerate(((va, GOLD), (vb, BLUE), (vc, MINT))):
            if val:
                is_r = (r_idx == 4)
                label(draw, (col_cx[c_idx + 1], ry), val, 21 if is_r else 18, col_f if is_r else base_col, role="math_bold" if is_r else "math", anchor="mm")

    # Right stage (x=612..1180): Three main-effect slope plots side by side!
    draw.line((586, 214, 586, 575), fill=FAINT, width=1)
    label(draw, (620, 216), "三因素主效应折线图（虚线为总均值 17）", 20, WHITE, role="sans_bold")

    # Plot area: y in [10, 24] mapped to py in [455, 265]
    py_top, py_bot = 266.0, 464.0
    vmin, vmax = 10.0, 24.0

    def y_to_py(v: float) -> float:
        return py_bot - (v - vmin) / (vmax - vmin) * (py_bot - py_top)

    panels = [
        ("因素 A", 638.0, 748.0, 12.0, 22.0, 10.0, GOLD, step >= 2, step >= 4),
        ("因素 B", 804.0, 914.0, 14.0, 20.0, 6.0, BLUE, step >= 5, step >= 5),
        ("因素 C", 970.0, 1080.0, 18.0, 16.0, 2.0, MINT, step >= 6, step >= 6),
    ]

    def _paint_slopes(d, m, s):
        # Grand mean reference line y = 17 across all three panels
        y17 = y_to_py(17.0)
        draw_dashed_line(d, m(618, y17), m(1110, y17), (*MUTED, 150), width=max(1, int(1.6 * s)), dash=8 * s, gap=6 * s)
        for _, x1, x2, m1, m2, r_val, col, show_pts, show_line in panels:
            # Panel baseline
            d.line((*m(x1 - 16, py_bot), *m(x2 + 16, py_bot)), fill=(*FAINT, 190), width=max(1, int(1.6 * s)))
            if not show_pts:
                continue
            p_cur = progress(elapsed, 0.55) if (
                (col == GOLD and step in (2, 3, 4))
                or (col == BLUE and step == 5)
                or (col == MINT and step == 6)
            ) else 1.0
            pt1 = m(x1, y_to_py(m1))
            pt2 = m(x2, y_to_py(m2))
            if show_line:
                draw_glow_polyline_hi(d, [pt1, pt2], col, s, width=3.0, alpha=p_cur)
                # Vertical range bracket on right side
                bx = x2 + 18
                d.line((*m(bx, y_to_py(m1)), *m(bx, y_to_py(m2))), fill=(*col, int(185 * p_cur)), width=max(1, int(1.8 * s)))
            draw_dot_hi(d, pt1, 6.5, col, s, alpha=p_cur, glow=True)
            if show_line or (col == GOLD and step >= 3):
                draw_dot_hi(d, pt2, 6.5, col, s, alpha=p_cur, glow=True)

    aa_overlay(draw, (615, 250, 1185, 480), _paint_slopes)

    # Panel labels & numeric readouts
    label(draw, (612, y_to_py(17.0)), "17", 15, MUTED, role="math", anchor="rm")
    for pname, x1, x2, m1, m2, r_val, col, show_pts, show_line in panels:
        cx_p = 0.5 * (x1 + x2)
        label(draw, (cx_p, 492), pname, 18, col, role="sans_bold", anchor="mm")
        label(draw, (x1, 474), "1", 15, MUTED, role="math", anchor="mm")
        label(draw, (x2, 474), "2", 15, MUTED, role="math", anchor="mm")
        if show_pts:
            dy1 = -18 if m1 >= m2 else -18
            ox1 = -10 if m1 < m2 else 0
            label(draw, (x1 + ox1, y_to_py(m1) + dy1), f"{int(m1)}", 17, col, role="math_bold", anchor="mm")
        if show_line or (col == GOLD and step >= 3):
            dy2 = -18 if m2 >= m1 else 20
            label(draw, (x2, y_to_py(m2) + dy2), f"{int(m2)}", 17, col, role="math_bold", anchor="mm")
        if show_line:
            label(draw, (cx_p, 518), f"R = {int(r_val)}", 19, col, role="math_bold", anchor="mm")

    if step >= 7:
        a7 = progress(elapsed, 0.6)
        label(draw, (620, 560), "主次：A (10) > B (6) > C (2)   |   最优：A2 B2 C1", 18, color(GOLD, a7), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 5: confounding_c_and_ab (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_confounding_c_and_ab(draw, step, elapsed, t):
    heading(draw, "省掉一半试验的代价：C 与 A×B 混杂", size=41)
    subheading(draw, "把水平编成 -1 / +1，看看交互列与 C 列发生了什么", right_text="别名混杂（Aliasing）")

    # Left stage (x=88..618): Coded table showing A, B, A*B, and C sliding to overlap!
    headers = ["号", "A", "B", "A×B", "C"] if step >= 1 else ["号", "A", "B", "C", "y"]
    if step == 0:
        rows = [
            ["1", "1", "1", "1", "10"],
            ["2", "1", "2", "2", "14"],
            ["3", "2", "1", "2", "18"],
            ["4", "2", "2", "1", "26"],
        ]
        draw_l4_table(draw, 88, 224, [66, 98, 98, 98, 120], 44, headers, rows, header_colors=[MUTED, GOLD, BLUE, MINT, WHITE], font_size=20)
        label(draw, (88, 472), "只做 4 次就排完三个因素的主次——", 20, WHITE)
        label(draw, (88, 508), "省掉另外 4 个顶点，信息去哪了？", 20, GOLD, role="sans_bold")
    else:
        rows = [
            ["1", "-1", "-1", "+1" if step >= 2 else "", "-1"],
            ["2", "-1", "+1", "-1" if step >= 2 else "", "+1"],
            ["3", "+1", "-1", "-1" if step >= 2 else "", "+1"],
            ["4", "+1", "+1", "+1" if step >= 2 else "", "-1"],
        ]
        row_hl = {0: CORAL, 3: CORAL} if step >= 3 else None
        ccols = {}
        for r_i in range(4):
            ccols[(r_i, 0)] = MUTED
            ccols[(r_i, 1)] = GOLD
            ccols[(r_i, 2)] = BLUE
            ccols[(r_i, 3)] = CORAL
            ccols[(r_i, 4)] = MINT

        draw_l4_table(
            draw, 88, 218, [64, 90, 90, 120, 100], 42,
            headers, rows,
            header_colors=[MUTED, GOLD, BLUE, CORAL, MINT],
            row_highlights=row_hl,
            cell_colors=ccols,
            font_size=20,
        )

        # Overlap equivalence badge under columns A*B and C
        if step >= 3:
            a3 = progress(elapsed, 0.55) if step == 3 else 1.0
            formula(draw, (88, 464), r"C \equiv -A \times B", 30, color(CORAL, a3), anchor="lm", color_map=COLOR_MAP)
            label(draw, (88, 508), "红底 {1, 4} 与灰底 {2, 3} 划分完全一致！", 18, color(CORAL, a3), role="sans_bold")
        if step >= 5:
            a5 = progress(elapsed, 0.55) if step == 5 else 1.0
            formula(draw, (88, 558), r"\bar{y}_{C2}-\bar{y}_{C1} = (\text{主效应 }C) - (\text{交互 }AB)", 21, color(WHITE, a5), anchor="lm", color_map=COLOR_MAP)

    # Right stage (x=612..1180)
    draw.line((586, 218, 586, 574), fill=FAINT, width=1)

    if step <= 5:
        # 3D Cube showing the exact same split {1,4} (CORAL/MINT ring) vs {2,3} (GOLD/BLUE)
        yaw = 0.58 + 0.16 * math.sin(t * 0.65)
        vcols = None
        if step >= 4:
            # Pair {0 (#1), 6 (#4)} in CORAL (C=1, AB=+1), Pair {3 (#2), 5 (#3)} in MINT (C=2, AB=-1)
            vcols = {0: CORAL, 6: CORAL, 3: MINT, 5: MINT}

        def _paint_alias_cube(d, m, s):
            proj = draw_factorial_cube_hi(
                d, m, s, 868.0, 392.0, 96.0,
                yaw=yaw, pitch=0.36,
                highlight_l4=1.0,
                show_tetra=0.45,
                show_axes=True,
                vertex_colors=vcols,
                dim_non_l4=True,
            )
            if step >= 4:
                a4 = progress(elapsed, 0.6) if step == 4 else 1.0
                # Connect the two aliased pairs with thick glowing chords
                draw_glow_polyline_hi(d, [m(proj[0][0], proj[0][1]), m(proj[6][0], proj[6][1])], CORAL, s, width=3.0, alpha=0.92 * a4)
                draw_glow_polyline_hi(d, [m(proj[3][0], proj[3][1]), m(proj[5][0], proj[5][1])], MINT, s, width=3.0, alpha=0.92 * a4)

        aa_overlay(draw, (625, 228, 1125, 550), _paint_alias_cube)
        label(draw, (868, 218), "几何真相：C 切片 ≡ A×B 鞍面切片", 20, CORAL if step >= 4 else MUTED, role="sans_bold", anchor="mm")
        if step >= 4:
            label(draw, (620, 554), "红线 {#1,#4}: C=-1, AB=+1", 16, CORAL, role="sans_bold")
            label(draw, (844, 554), "绿线 {#2,#3}: C=+1, AB=-1", 16, MINT, role="sans_bold")
    else:
        # Steps 6..7: Two Indistinguishable Worlds Side-by-Side!
        a6 = progress(elapsed, 0.55) if step == 6 else 1.0
        a7 = progress(elapsed, 0.6) if step == 7 else 0.0
        rx = 616
        label(draw, (rx, 218), "两个完全不同的真实世界，却产出同一组数据", 20, color(GOLD, a6), role="sans_bold")

        # World 1
        label(draw, (rx, 266), "世界一 · 纯主效应（无交互）", 19, color(MINT, a6), role="sans_bold")
        formula(draw, (rx, 308), r"y = 17 + 5A + 3B - 1C", 24, color(WHITE, a6), anchor="lm", color_map=COLOR_MAP)
        label(draw, (rx, 344), "L4 四点输出：10 , 14 , 18 , 26", 18, color(MINT, a6), role="math_bold")

        draw.line((rx, 378, 1160, 378), fill=FAINT, width=1)

        # World 2
        label(draw, (rx, 398), "世界二 · C 完全无效，纯 AB 协同", 19, color(CORAL, a6), role="sans_bold")
        formula(draw, (rx, 440), r"y = 17 + 5A + 3B + 1AB", 24, color(WHITE, a6), anchor="lm", color_map=COLOR_MAP)
        label(draw, (rx, 476), "L4 四点输出：10 , 14 , 18 , 26", 18, color(CORAL, a6), role="math_bold")

        if step >= 7:
            label(draw, (rx, 526), "在 L4(2³) 上二者 100% 不可区分！", 20, color(GOLD, a7), role="sans_bold")
            label(draw, (rx, 558), "结论前提：交互作用可忽略，或后续补验证试验", 17, color(MUTED, a7))


# ---------------------------------------------------------------------------
# Scene 6: anova_saturated_trap (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_anova_saturated_trap(draw, step, elapsed, t):
    heading(draw, "§12.4 为什么饱和正交表算不出 F 值？", size=41)
    subheading(draw, "三个因素占满全部 3 个自由度：误差自由度归零的饱和陷阱", right_text="教材第 12 章 §12.4（357）")

    # Left stage (x=88..640): Orthogonal SS decomposition bars + equations
    label(draw, (92, 218), "单次重复 L4(2³)：y = (10, 14, 18, 26)，均值 17", 19, MUTED)

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        formula(draw, (92, 266), r"SS_T = \sum (y_i - 17)^2 = 49 + 9 + 1 + 81 = 140", 22, color(WHITE, a1), anchor="lm", color_map=COLOR_MAP)
        formula(draw, (92, 312), r"\text{总自由度 }\; df_T = N - 1 = 4 - 1 = 3", 20, color(VIOLET, a1), anchor="lm", color_map=COLOR_MAP)

    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        formula(draw, (92, 356), r"SS_j = R_j^2 \;\;(\text{单次重复 } L_4\text{ 恒等式})", 22, color(GOLD, a3), anchor="lm", color_map=COLOR_MAP)

    # Stacked proportional bar showing 100 + 36 + 4 = 140 leaving 0 for SS_e!
    if step >= 4:
        a4 = progress(elapsed, 0.65) if step == 4 else 1.0
        bx0, bx1, by0, by1 = 92.0, 622.0, 414.0, 466.0
        bw = bx1 - bx0
        w_a = bw * (100.0 / 140.0) * a4
        w_b = bw * (36.0 / 140.0) * a4
        w_c = bw * (4.0 / 140.0) * a4

        def _paint_ss_bar(d, m, s):
            d.rounded_rectangle((*m(bx0, by0), *m(bx0 + w_a, by1)), radius=5 * s, fill=(*GOLD, 225))
            d.rectangle((*m(bx0 + w_a, by0), *m(bx0 + w_a + w_b, by1)), fill=(*BLUE, 225))
            d.rounded_rectangle((*m(bx0 + w_a + w_b, by0), *m(bx0 + w_a + w_b + max(4, w_c), by1)), radius=4 * s, fill=(*MINT, 230))
            d.rounded_rectangle((*m(bx0, by0), *m(bx1, by1)), radius=5 * s, outline=(*WHITE, 120), width=max(1, s))

        aa_overlay(draw, (84, 406, 636, 476), _paint_ss_bar, scale=2)
        formula(draw, (bx0 + w_a * 0.5, 440), r"SS_A = 100", 20, color(INK, a4), anchor="mm")
        label(draw, (bx0 + w_a + w_b * 0.5, 440), "36", 19, color(INK, a4), role="math_bold", anchor="mm")
        label(draw, (bx0 + w_a + w_b + w_c * 0.5, 398), "C=4", 16, color(MINT, a4), role="math_bold", anchor="mm")
        formula(draw, (92, 514), r"100 + 36 + 4 = 140 = SS_T \;\;\Rightarrow\;\; SS_e = 0", 22, color(CORAL if step >= 5 else WHITE, a4), anchor="lm", color_map=COLOR_MAP)

    # Right stage (x=666..1180): Saturated ANOVA Table with 0/0 trap!
    draw.line((650, 218, 650, 560), fill=FAINT, width=1)
    rx = 678
    label(draw, (rx, 218), "饱和正交方差分析表（单次重复）", 21, WHITE, role="sans_bold")

    headers = ["来源", "平方和 SS", "自由度 df", "均方 MS", "F 值"]
    rows = [
        ["因素 A", "100" if step >= 4 else "—", "1" if step >= 5 else "—", "100" if step >= 5 else "—", "?" if step >= 6 else "—"],
        ["因素 B", "36" if step >= 4 else "—", "1" if step >= 5 else "—", "36" if step >= 5 else "—", "?" if step >= 6 else "—"],
        ["因素 C", "4" if step >= 4 else "—", "1" if step >= 5 else "—", "4" if step >= 5 else "—", "?" if step >= 6 else "—"],
        ["误差 e", "0" if step >= 5 else "—", "0" if step >= 5 else "—", "0 / 0 !" if step >= 6 else "—", "无法算" if step >= 6 else "—"],
        ["总计 T", "140" if step >= 2 else "—", "3" if step >= 2 else "—", "", ""],
    ]
    row_hl = {3: CORAL} if step >= 5 else None
    ccols = {
        (0, 0): GOLD, (1, 0): BLUE, (2, 0): MINT, (3, 0): CORAL, (4, 0): VIOLET,
        (3, 1): CORAL, (3, 2): CORAL, (3, 3): CORAL, (3, 4): CORAL,
    }
    draw_l4_table(
        draw, rx, 258, [96, 108, 104, 104, 92], 42,
        headers, rows,
        header_colors=[MUTED, WHITE, VIOLET, WHITE, GOLD],
        row_highlights=row_hl,
        cell_colors=ccols,
        font_size=18,
        header_size=17,
    )

    if step >= 6:
        a6 = progress(elapsed, 0.6)
        draw_cross_badge(draw, rx + 12, 534, CORAL, alpha=a6, r=8.0)
        label(draw, (rx + 32, 522), "饱和设计无纯误差项：能排序，不能检验显著性", 18, color(CORAL, a6), role="sans_bold")
        formula(draw, (rx + 32, 558), r"R_C = 2\;\text{ 到底是真信号，还是随机波动？}", 18, color(MUTED, a6), anchor="lm", color_map=COLOR_MAP)
