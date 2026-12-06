"""Act 3 & Act 4 animated scenes for S2E04 (RLHF hacking, KL leash, DPO, single-cell entropy, takeaway & outro)."""

import math
from functools import lru_cache

import numpy as np

import cinekit as ck

from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    HEIGHT,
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
# Cached real numerical data (100% consistent with sim_check.py)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _rlhf_sim():
    """Real closed-form RLHF reward-hacking & KL-leash simulation (matches sim_check.py)."""
    z = np.linspace(-3.5, 6.8, 2061)
    dz = z[1] - z[0]

    def norm_pdf(x, mu, sd):
        return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))

    pi_ref = 0.975 * norm_pdf(z, 0.0, 1.0) + 0.025 * norm_pdf(z, 2.2, 2.0)
    pi_ref /= np.sum(pi_ref) * dz

    r_true = (
        2.10 * np.exp(-0.5 * ((z - 1.55) / 0.95) ** 2)
        - 1.60 * np.exp(-0.5 * ((z - 4.85) / 1.10) ** 2)
    )
    r_proxy = (
        2.10 * np.exp(-0.5 * ((z - 1.55) / 0.95) ** 2)
        + 3.60 * np.exp(-0.5 * ((z - 4.85) / 0.80) ** 2)
    )

    def policy_for_beta(beta):
        log_w = np.log(pi_ref + 1e-30) + r_proxy / beta
        log_w -= np.max(log_w)
        pi = np.exp(log_w)
        pi /= np.sum(pi) * dz
        kl_val = float(np.sum(pi * np.log((pi + 1e-30) / (pi_ref + 1e-30))) * dz)
        ep = float(np.sum(pi * r_proxy) * dz)
        et = float(np.sum(pi * r_true) * dz)
        return pi, kl_val, ep, et

    betas = np.geomspace(0.16, 12.0, 180)
    kls, proxy_vals, true_vals = [], [], []
    for beta in betas:
        _, kl_val, ep, et = policy_for_beta(float(beta))
        kls.append(kl_val)
        proxy_vals.append(ep)
        true_vals.append(et)

    kls = np.array(kls)
    proxy_vals = np.array(proxy_vals)
    true_vals = np.array(true_vals)
    best_idx = int(np.argmax(true_vals))

    return {
        "z": z,
        "dz": dz,
        "pi_ref": pi_ref,
        "r_true": r_true,
        "r_proxy": r_proxy,
        "betas": betas,
        "kls": kls,
        "proxy_vals": proxy_vals,
        "true_vals": true_vals,
        "best_idx": best_idx,
        "policy_for_beta": policy_for_beta,
    }


@lru_cache(maxsize=1)
def _single_cell_sim():
    """64-gene normalized transcriptome teaching simulation (matches sim_check.py)."""
    G = 64
    logG = math.log2(G)
    ranks = np.arange(1, G + 1, dtype=float)
    stages = []
    specs = [
        ("多能干细胞 (HSC)", "广谱低表达 · 潜能未定", 0.30, MINT),
        ("祖细胞 (Progenitor)", "谱系分化收窄", 0.85, BLUE),
        ("终末分化细胞", "专注少数特化基因", 1.95, CORAL),
    ]
    for title, desc, alpha, col in specs:
        w = ranks ** (-alpha)
        p = w / w.sum()
        h = float(-np.sum(p * np.log2(p)))
        h_norm = h / logG
        top3 = float(p[:3].sum() * 100.0)
        stages.append(
            {
                "title": title,
                "desc": desc,
                "alpha": alpha,
                "color": col,
                "p": p,
                "h": h,
                "h_norm": h_norm,
                "top3": top3,
            }
        )
    return stages


# ---------------------------------------------------------------------------
# Scene 8: rlhf_hacking (Reward Hacking & OOD collapse)
# ---------------------------------------------------------------------------


def draw_rlhf_hacking(draw, step, elapsed, t):
    heading(draw, "奖励黑客：代理高分与真实崩塌")
    subheading(draw, "当策略冲出参考模型的支撑区，代理奖励模型的漏洞会被彻底放大", "第三幕 · 大模型对齐")

    sim = _rlhf_sim()
    z = sim["z"]
    pi_ref = sim["pi_ref"]
    r_true = sim["r_true"]
    r_proxy = sim["r_proxy"]
    policy_for_beta = sim["policy_for_beta"]

    # Shared horizontal axis across two stacked clean charts (safe right margin x <= 1045 for mascot)
    x0, x1 = 122, 1020
    z_min, z_max = -3.5, 6.8

    # Upper panel: Reward functions r_true(z) & r_proxy(z) (lowered slightly for airy breathing below subheading)
    ry0, ry1 = 232, 392
    r_min, r_max = -2.2, 4.1

    # Lower panel: Policy density pi_ref(z) & drifting pi_theta(z)
    py0, py1 = 432, 562

    def zx(zv):
        return x0 + (zv - z_min) / (z_max - z_min) * (x1 - x0)

    def ry(rv):
        return ry1 - (rv - r_min) / (r_max - r_min) * (ry1 - ry0)

    # Step 3: smoothly animate unconstrained policy drifting into OOD loophole (reaches exact beta=0.16 well before cue end)
    if step == 3:
        drift = ck.ease_in_out_cubic(ck.clamp(elapsed / 1.8, 0.0, 1.0))
        beta_cur = math.exp(math.log(3.6) * (1.0 - drift) + math.log(0.16) * drift)
        pi_cur, _, ep_cur, et_cur = policy_for_beta(beta_cur)
        # Adaptive density y-ceiling so collapsed peak reaches ~86% axis height without flat-top clipping
        p_max = max(0.55, float(np.max(pi_cur)) * 1.16)
    elif step == 1:
        move = progress(elapsed, 0.9)
        beta_cur = 12.0 * (1.0 - move) + 1.0 * move
        pi_cur, _, ep_cur, et_cur = policy_for_beta(beta_cur)
        p_max = 0.62
    else:
        pi_cur, _, ep_cur, et_cur = policy_for_beta(12.0)
        p_max = 0.62

    def py(pv):
        return py1 - min(1.0, pv / p_max) * (py1 - py0)

    # Draw upper & lower axes
    r_zero_y = ry(0.0)
    draw.line((x0, ry0, x0, ry1), fill=FAINT, width=2)
    draw.line((x0, r_zero_y, x1, r_zero_y), fill=FAINT, width=1)
    draw.line((x0, py0, x0, py1), fill=FAINT, width=2)
    draw.line((x0, py1, x1, py1), fill=FAINT, width=2)

    for rv, txt in ((-1.5, "−1.5"), (0.0, "0"), (2.0, "+2.0"), (3.6, "+3.6")):
        yy = ry(rv)
        draw.line((x0 - 5, yy, x0, yy), fill=FAINT, width=2)
        label(draw, (x0 - 10, yy), txt, 15, MUTED, role="sans", anchor="rm")
    label(draw, (x0 + 8, ry0 - 8), "回答得分 r(z)", 16, MUTED, role="sans", anchor="lb")

    label(draw, (x0 + 8, py0 - 8), "策略分布密度 π(z)", 16, MUTED, role="sans", anchor="lb")
    for zv, txt in ((-2.0, "−2"), (0.0, "0 (参考中心)"), (1.55, "好回答区"), (4.85, "分布外漏洞区")):
        xx = zx(zv)
        draw.line((xx, py1, xx, py1 + 6), fill=FAINT, width=2)
        col_t = CORAL if zv > 4.0 and step >= 2 else (MINT if abs(zv - 1.55) < 0.2 and step >= 1 else MUTED)
        label(draw, (xx, py1 + 24), txt, 15, col_t, role="sans_bold" if col_t != MUTED else "sans", anchor="ms")

    a_r = progress(elapsed, 0.65) if step == 1 else (1.0 if step >= 2 else 0.0)
    a_ood = progress(elapsed, 0.60) if step == 2 else (1.0 if step >= 3 else 0.0)

    def _paint_stage(d, m, s):
        # Step 2+: OOD loophole red danger band spanning both upper and lower panels
        if a_ood > 0.01:
            bx0, by0 = m(zx(3.75), ry0)
            bx1, by1 = m(zx(6.05), py1)
            d.rectangle((bx0, by0, bx1, by1), fill=(*CORAL, int(24 * a_ood)))
            draw_dashed_line(d, m(zx(3.75), ry0), m(zx(3.75), py1), (*CORAL, int(125 * a_ood)), width=2 * s, dash=8 * s, gap=6 * s)

        # Upper panel: r_true and r_proxy curves
        if a_r > 0.01:
            pts_true = [m(zx(float(zv)), ry(float(rv))) for zv, rv in zip(z, r_true)]
            pts_proxy = [m(zx(float(zv)), ry(float(rv))) for zv, rv in zip(z, r_proxy)]
            d.line(pts_true, fill=(*MINT, int(235 * a_r)), width=3 * s)
            d.line(pts_proxy, fill=(*CORAL, int(245 * a_r)), width=3 * s)

            # Divergence arrow at z = 4.85 in Step 2+
            if a_ood > 0.05:
                p_top = m(zx(4.85), ry(3.60))
                p_bot = m(zx(4.85), ry(-1.60))
                draw_dashed_line(d, p_top, p_bot, (*CORAL, int(200 * a_ood)), width=2 * s, dash=6 * s, gap=5 * s)
                rt = 5 * s
                d.ellipse((p_top[0] - rt, p_top[1] - rt, p_top[0] + rt, p_top[1] + rt), fill=(*CORAL, 255))
                d.ellipse((p_bot[0] - rt, p_bot[1] - rt, p_bot[0] + rt, p_bot[1] + rt), fill=(*MINT, 255))

        # Lower panel: reference policy pi_ref (gold)
        pts_ref = [m(zx(float(zv)), py(float(pv))) for zv, pv in zip(z, pi_ref)]
        d.polygon([m(x0, py1)] + pts_ref + [m(x1, py1)], fill=(*GOLD, 44))
        d.line(pts_ref, fill=(*GOLD, 235), width=3 * s)

        # Lower panel: optimized policy pi_theta (blue/coral) in Step 1 & Step 3
        if step in (1, 3):
            pts_pi = [m(zx(float(zv)), py(float(pv))) for zv, pv in zip(z, pi_cur)]
            col_pi = CORAL if step == 3 and ep_cur > 2.4 else BLUE
            d.polygon([m(x0, py1)] + pts_pi + [m(x1, py1)], fill=(*col_pi, 68))
            d.line(pts_pi, fill=(*col_pi, 250), width=3 * s)

            if step == 3:
                # Arrow showing policy escaping from z=0 toward z=4.85 (stops cleanly before the peak slope)
                arr_end_z = 0.4 + 3.4 * ck.ease_in_out_cubic(ck.clamp(elapsed / 2.2, 0.0, 1.0))
                draw_arrow_hi(
                    d,
                    m(zx(0.25), py0 + 24),
                    m(zx(arr_end_z), py0 + 24),
                    (*CORAL, 225),
                    width=3 * s,
                    head_len=12 * s,
                )

    aa_overlay(draw, (x0 - 6, ry0 - 10, x1 + 10, py1 + 6), _paint_stage)

    # Crisp annotations (all positioned cleanly with zero overlap)
    ref_peak_y = py(float(np.max(pi_ref)))
    label(draw, (zx(0.0), ref_peak_y - 16), "参考策略", 16, GOLD, role="sans_bold", anchor="ms")
    formula(draw, (zx(0.0) + 52, ref_peak_y - 23), r"\pi_{\text{ref}}", 18, GOLD, anchor="lm", color_map={"π": GOLD})

    if step >= 1:
        label(draw, (zx(1.55), ry(2.15) - 14), "好回答真实峰 (+2.10)", 16, color(MINT, a_r), role="sans_bold", anchor="ms")
        # Compact legend top-left inside plot
        label(draw, (x0 + 18, ry0 + 14), "— 代理奖励", 16, color(CORAL, a_r), role="sans_bold")
        formula(draw, (x0 + 114, ry0 + 23), r"r_{\text{proxy}}", 17, color(CORAL, a_r), anchor="lm", color_map={})
        label(draw, (x0 + 18, ry0 + 38), "— 真实质量", 16, color(MINT, a_r), role="sans_bold")
        formula(draw, (x0 + 114, ry0 + 47), r"r_{\text{true}}", 17, color(MINT, a_r), anchor="lm", color_map={})

    if step >= 2:
        label(draw, (zx(4.85), ry(3.62) - 14), "代理虚假峰 +3.60", 16, color(CORAL, a_ood), role="sans_bold", anchor="ms")
        label(draw, (zx(4.85), ry(-1.60) + 26), "真实质量 −1.60 (乱码)", 15, color(MINT, a_ood), role="sans_bold", anchor="ms")
        # Place OOD zone label outside the collapsed peak slopes (right margin of OOD zone in step 3, centered in step 2)
        if step == 2:
            label(draw, (zx(4.90), py0 + 36), "参考概率 ≈ 0 禁区", 15, color(CORAL, a_ood), role="sans_bold", anchor="ms")
        else:
            label(draw, (zx(6.02), py0 + 22), "禁区", 15, color(CORAL, a_ood), role="sans_bold", anchor="rt")

    if step == 3:
        # Live score readout placed cleanly in the empty lower-left (r < 0, z < 2) zone with CJK-safe sans_bold
        label(draw, (x0 + 20, r_zero_y + 10), f"无约束代理分  = {ep_cur:+.2f}", 16, CORAL, role="sans_bold")
        label(draw, (x0 + 20, r_zero_y + 34), f"真实人类质量  = {et_cur:+.2f}", 16, MINT if et_cur > 0 else CORAL, role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 9: kl_leash (RLHF objective + KL overoptimization arch + beta states)
# ---------------------------------------------------------------------------


def draw_kl_leash(draw, step, elapsed, t):
    heading(draw, "给大模型套上 KL 缰绳")
    subheading(draw, "减去 β 倍反向 KL 散度，在参考分布附近稳稳登顶真实质量高峰", "第三幕 · RLHF 核心方程")

    sim = _rlhf_sim()
    kls = sim["kls"]
    proxy_vals = sim["proxy_vals"]
    true_vals = sim["true_vals"]
    betas = sim["betas"]
    best_idx = sim["best_idx"]

    # Sort by increasing KL for clean plotting left -> right
    order = np.argsort(kls)
    kls_s = kls[order]
    proxy_s = proxy_vals[order]
    true_s = true_vals[order]

    # Top headline RLHF equation
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    formula(
        draw,
        (92, 232),
        r"\max_{\pi_\theta}\; \mathbb{E}_{y ∼ \pi_\theta}[r_{\phi}(x, y)] \;-\; \beta\, D_{\text{KL}}(\pi_\theta ‖ \pi_{\text{ref}})",
        31,
        color(WHITE, a0),
        color_map={"π": BLUE, "θ": BLUE, "β": VIOLET, "D": CORAL, "r": GOLD},
    )

    if step == 0:
        label(draw, (94, 294), "目标拆解：", 21, color(MUTED, a0), role="sans_bold")
        label(draw, (118, 342), "第一项  E[r_φ] ：推动模型争取更高的代理奖励分数", 22, color(GOLD, a0), role="sans_bold")
        label(draw, (118, 392), "第二项  − β · D_KL(π_θ ‖ π_ref) ：弹性缰绳，限制偏离参考策略的程度", 22, color(CORAL, a0), role="sans_bold")
        label(draw, (118, 444), "系数 β ：控制缰绳松紧的超参数", 22, color(VIOLET, a0), role="sans_bold")
        return

    if step == 1:
        a1 = progress(elapsed, 0.55)
        label(draw, (94, 292), "为什么必须用“反向 KL”？", 23, color(CORAL, a1), role="serif_heavy")
        formula(
            draw,
            (116, 358),
            r"D_{\text{KL}}(\pi_\theta ‖ \pi_{\text{ref}}) = \sum_y \pi_\theta(y|x)\,\ln\frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}",
            31,
            color(WHITE, a1),
            color_map={"π": BLUE, "θ": BLUE, "D": CORAL},
        )
        label(draw, (116, 430), "• 只要策略试图把概率移到参考分布几乎为零的分布外漏洞区：", 21, color(WHITE, a1))
        label(draw, (134, 468), "概率比值急剧爆炸 → 反向 KL 惩罚立刻剧烈反弹！", 22, color(CORAL, a1), role="sans_bold")
        label(draw, (116, 520), "• 这正是刚才“绝不踩进禁区”的性格——自动把脱缰模型拽回安全区。", 21, color(MINT, a1), role="sans_bold")
        return

    # Step 2 & 3: Overoptimization arch curve (left) + 3 beta states (right)
    ax_box = (128, 294, 718, 514)
    x0, y0, x1, y1 = ax_box
    kl_max = 6.6
    s_min, s_max = -2.0, 3.9

    def to_px(kv, sv):
        px = x0 + (kv / kl_max) * (x1 - x0)
        py = y1 - (sv - s_min) / (s_max - s_min) * (y1 - y0)
        return px, py

    draw_axis(
        draw,
        ax_box,
        x_ticks=((0.0, "0"), (2.0 / kl_max, "2"), (4.0 / kl_max, "4"), (6.0 / kl_max, "6")),
        y_ticks=((0.0, "−2"), (2.0 / 5.9, "0"), (4.0 / 5.9, "+2"), (5.5 / 5.9, "+3.5")),
        x_label="偏离度 KL 散度 [nats]",
        y_label="期望得分",
    )

    # Sweep progress in step 2; full curve in step 3
    sweep = ck.ease_in_out_cubic(ck.clamp(elapsed / 2.2, 0.0, 1.0)) if step == 2 else 1.0
    n_show = max(2, int(round(len(kls_s) * sweep)))

    kl_opt = float(kls[best_idx])
    true_opt = float(true_vals[best_idx])
    beta_opt = float(betas[best_idx])
    kl_weak = float(kls[0])
    true_weak = float(true_vals[0])
    proxy_weak = float(proxy_vals[0])
    kl_tight = float(kls[-1])
    true_tight = float(true_vals[-1])

    def _paint_overopt(d, m, s):
        # Zero baseline
        draw_dashed_line(d, m(*to_px(0.0, 0.0)), m(*to_px(kl_max, 0.0)), (*FAINT, 175), width=1 * s, dash=6 * s, gap=5 * s)

        pts_p = [m(*to_px(float(k), float(v))) for k, v in zip(kls_s[:n_show], proxy_s[:n_show])]
        pts_t = [m(*to_px(float(k), float(v))) for k, v in zip(kls_s[:n_show], true_s[:n_show])]
        d.line(pts_p, fill=(*CORAL, 240), width=3 * s)
        d.line(pts_t, fill=(*MINT, 250), width=3 * s)

        if step >= 3:
            a3 = progress(elapsed, 0.60)
            # Optimal peak vertical guide & glowing marker
            p_opt = m(*to_px(kl_opt, true_opt))
            p_opt_base = m(*to_px(kl_opt, s_min))
            draw_dashed_line(d, p_opt_base, p_opt, (*MINT, int(175 * a3)), width=2 * s, dash=6 * s, gap=5 * s)
            r_big = 7 * s
            d.ellipse((p_opt[0] - r_big, p_opt[1] - r_big, p_opt[0] + r_big, p_opt[1] + r_big), fill=(*MINT, 255), outline=(*WHITE, 255), width=2 * s)

            # Tight beta dot (near KL=0)
            p_ti = m(*to_px(kl_tight, true_tight))
            r_sm = 5 * s
            d.ellipse((p_ti[0] - r_sm, p_ti[1] - r_sm, p_ti[0] + r_sm, p_ti[1] + r_sm), fill=(*GOLD, 255))

            # Weak beta dot (collapse) + subtle leader guide to clear upper-right blank space
            p_wk = m(*to_px(kl_weak, true_weak))
            d.ellipse((p_wk[0] - r_sm, p_wk[1] - r_sm, p_wk[0] + r_sm, p_wk[1] + r_sm), fill=(*CORAL, 255), outline=(*WHITE, 255), width=1 * s)
            p_lbl = m(*to_px(5.75, 0.25))
            draw_dashed_line(d, p_wk, p_lbl, (*MINT, int(140 * a3)), width=1 * s, dash=5 * s, gap=4 * s)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_overopt)

    # Curve end labels (placed in open negative space with zero line intersection)
    if sweep > 0.72:
        px_e, py_e = to_px(kl_weak, proxy_weak)
        label(draw, (px_e - 8, py_e - 18), "代理分 ↑ +3.51", 16, CORAL, role="sans_bold", anchor="rm")
        lx_t, ly_t = to_px(5.75, 0.35)
        label(draw, (lx_t, ly_t), "真实质量 ↓ −1.55", 16, MINT, role="sans_bold", anchor="ms")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        ox, oy = to_px(kl_opt, true_opt)
        label(draw, (ox + 12, oy - 12), f"最优峰 +1.29 (KL={kl_opt:.2f})", 16, color(MINT, a3), role="sans_bold", anchor="lm")

        # Right-side crisp 3-state beta ruler (placed high enough y <= 505 to keep mascot clear)
        rx = 768
        label(draw, (rx, 286), "缰绳松紧 β 的三档状态", 20, color(WHITE, a3), role="serif_heavy")
        states = [
            ("β 过大 (12.0)", "拴死原地：KL≈0.00，质量停在 +0.80", GOLD),
            (f"β 适中 ({beta_opt:.2f})", f"黄金拐点：KL={kl_opt:.2f}，登顶 +1.29", MINT),
            ("β 过小 (0.16)", "脱缰崩塌：KL=6.40，跌至 −1.55", CORAL),
        ]
        for idx, (st_t, st_d, col_s) in enumerate(states):
            yy = 332 + idx * 60
            draw.rectangle((rx, yy, rx + 5, yy + 42), fill=(*col_s, int(245 * a3)))
            label(draw, (rx + 18, yy), st_t, 19, color(col_s, a3), role="sans_bold")
            label(draw, (rx + 18, yy + 25), st_d, 16, color(MUTED if idx != 1 else WHITE, a3), role="sans")

    # Small pedagogical source note cleanly separated below x-axis label
    label(draw, (92, 598), "教学仿真 · 机制呼应 Gao, Schulman & Hilton (2023) 过优化规律", 15, MUTED, role="sans")


# ---------------------------------------------------------------------------
# Scene 10: dpo_bridge (4-step zero-skip closed-form derivation to DPO)
# ---------------------------------------------------------------------------


def draw_dpo_bridge(draw, step, elapsed, t):
    heading(draw, "从 KL 闭式解到 DPO")
    subheading(draw, "再借一次 Gibbs 不等式，让语言模型自己变成隐式奖励模型", "第三幕 · 数学礼物")

    lx = 92
    # Step 0: Rewrite RLHF objective as single KL minimization
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    label(draw, (lx, 200), "① 将带 KL 惩罚的 RLHF 目标等价改写为单次 KL 最小化：", 17, color(BLUE if step == 0 else MUTED, a0), role="sans_bold")
    formula(
        draw,
        (lx + 24, 250),
        r"\min_{\pi}\; D_{\text{KL}}(\pi(y|x) ‖ \pi^*(y|x)), \quad \pi^*(y|x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y|x)\,\exp\left(\frac{r(x,y)}{\beta}\right)",
        22,
        color(WHITE if step == 0 else MUTED, a0),
        color_map={"π": BLUE, "D": CORAL, "β": VIOLET, "Z": GOLD},
    )

    # Step 1: By Gibbs inequality, unique optimum is pi = pi*
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (lx, 298), "② 由 Gibbs 不等式（KL 非负、仅相等取零），直接得闭式最优策略：", 17, color(MINT if step == 1 else MUTED, a1), role="sans_bold")
        formula(
            draw,
            (lx + 24, 354),
            r"\pi^*(y|x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y|x)\,\exp\left(\frac{r(x,y)}{\beta}\right)",
            26,
            color(WHITE if step == 1 else MUTED, a1),
            color_map={"π": BLUE, "β": VIOLET, "Z": GOLD},
        )

    # Step 2: Take log and invert for implicit reward r(x,y)
    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (lx, 408), "③ 两边取对数，反解出语言模型隐含的奖励函数：", 17, color(VIOLET if step == 2 else MUTED, a2), role="sans_bold")
        formula(
            draw,
            (lx + 24, 460),
            r"r(x, y) = \beta \ln\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \ln Z(x)",
            26,
            color(WHITE if step == 2 else MUTED, a2),
            color_map={"π": BLUE, "β": VIOLET, "Z": GOLD},
        )
        if step == 2:
            label(draw, (680, 460), "← 难算的配分函数 Z(x)", 18, color(GOLD, a2), role="sans_bold", anchor="lm")

    # Step 3: Preference difference cancels Z(x) -> DPO!
    if step >= 3:
        a3 = progress(elapsed, 0.60)
        label(draw, (lx, 514), "④ 代入人类偏好对 (好回答 yw vs 差回答 yl) 作差，β ln Z(x) 刚好消去：", 17, color(MINT, a3), role="sans_bold")
        formula(
            draw,
            (lx + 24, 570),
            r"r(x, y_w) - r(x, y_l) = \beta \ln\frac{\pi^*(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \ln\frac{\pi^*(y_l|x)}{\pi_{\text{ref}}(y_l|x)}",
            24,
            color(MINT, a3),
            color_map={"π": BLUE, "β": VIOLET},
        )
        # Concise badge on middle-right free area highlighting Rafailov et al. 2023 DPO
        label(draw, (706, 448), "作差时 +β ln Z(x) − β ln Z(x) = 0", 17, color(CORAL, a3), role="sans_bold", anchor="lm")
        label(draw, (706, 476), "→ 2023 DPO：省去 RL 采样直接优化", 17, color(MINT, a3), role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 11: single_cell (Single-cell transcriptome differentiation entropy)
# ---------------------------------------------------------------------------


def draw_single_cell(draw, step, elapsed, t):
    heading(draw, "单细胞测序里的香农熵")
    subheading(draw, "不靠先验基因标签，用转录组信息熵定量刻画细胞分化潜能", "第四幕 · 生物医药")

    stages = _single_cell_sim()

    # Left column (x: 86..475): Developmental concept + normalization formula + entropy trajectory
    lx = 90
    if step == 0:
        a0 = progress(elapsed, 0.55)
        label(draw, (lx, 232), "发育图谱里，如何不靠人工标记认出原始干细胞？", 23, color(WHITE, a0), role="serif_heavy")
        # Three minimal glowing cell icons connected by arrows
        cxs = [230, 560, 890]
        cy = 376
        cell_specs = [
            ("多能干细胞 (HSC)", "潜能未定 · 广谱表达", MINT, 58),
            ("祖细胞 (Progenitor)", "谱系分化逐步收窄", BLUE, 50),
            ("终末分化细胞", "高度特化 · 专注功能", CORAL, 46),
        ]

        def _paint_cells(d, m, s):
            for i in range(2):
                p0 = m(cxs[i] + 74, cy)
                p1 = m(cxs[i + 1] - 74, cy)
                draw_arrow_hi(d, p0, p1, (*MUTED, int(210 * a0)), width=3 * s, head_len=14 * s)
            for cx, (_, _, col, rad) in zip(cxs, cell_specs):
                p0 = m(cx - rad, cy - rad)
                p1 = m(cx + rad, cy + rad)
                d.ellipse((*p0, *p1), fill=(*col, int(42 * a0)), outline=(*col, int(235 * a0)), width=3 * s)
                rn = rad * 0.42
                q0 = m(cx - rn, cy - rn)
                q1 = m(cx + rn, cy + rn)
                d.ellipse((*q0, *q1), fill=(*col, int(135 * a0)))
                # Subtle gene dots inside HSC vs concentrated dot inside terminal cell
                if col == MINT:
                    for k in range(8):
                        ang = k * math.pi / 4.0 + t * 0.35
                        dx = math.cos(ang) * rad * 0.68
                        dy = math.sin(ang) * rad * 0.68
                        dp = m(cx + dx, cy + dy)
                        dr = 3 * s
                        d.ellipse((dp[0] - dr, dp[1] - dr, dp[0] + dr, dp[1] + dr), fill=(*WHITE, int(210 * a0)))
                elif col == BLUE:
                    for k in range(4):
                        ang = k * math.pi / 2.0 + 0.4
                        dx = math.cos(ang) * rad * 0.66
                        dy = math.sin(ang) * rad * 0.66
                        dp = m(cx + dx, cy + dy)
                        dr = 3.5 * s
                        d.ellipse((dp[0] - dr, dp[1] - dr, dp[0] + dr, dp[1] + dr), fill=(*WHITE, int(210 * a0)))
                else:
                    dp = m(cx + rad * 0.55, cy - rad * 0.30)
                    dr = 5 * s
                    d.ellipse((dp[0] - dr, dp[1] - dr, dp[0] + dr, dp[1] + dr), fill=(*WHITE, int(235 * a0)))

        aa_overlay(draw, (120, 290, 980, 460), _paint_cells)
        for cx, (cname, cdesc, col, rad) in zip(cxs, cell_specs):
            label(draw, (cx, cy + rad + 26), cname, 20, color(col, a0), role="sans_bold", anchor="ms")
            label(draw, (cx, cy + rad + 54), cdesc, 16, color(MUTED, a0), role="sans", anchor="ms")
        label(draw, (560, 540), "把每个细胞的 G 个基因表达量视作一条概率分布 → 直接算香农熵", 21, color(GOLD, a0), role="sans_bold", anchor="ms")
        return

    # Step 1..4: Left formulas + entropy drop trajectory; Right 3-stage 64-gene ranked profiles
    a1 = progress(elapsed, 0.55) if step == 1 else 1.0
    label(draw, (lx, 204), "基因表达占比分布：", 17, color(MUTED, a1))
    formula(
        draw,
        (lx, 250),
        r"p_g = \frac{x_g}{\sum_{k=1}^G x_k}",
        27,
        color(WHITE, a1),
        color_map={"p": BLUE, "G": GOLD},
    )
    label(draw, (lx, 294), "归一化香农熵（0 到 1）：", 17, color(MUTED, a1))
    formula(
        draw,
        (lx, 344),
        r"H_{\text{norm}} = \frac{-\sum_g p_g \log_2 p_g}{\log_2 G}",
        26,
        color(MINT if step == 1 else WHITE, a1),
        color_map={"H": MINT, "p": BLUE, "G": GOLD},
    )

    # Bottom-left entropy trajectory mini-chart (y-ceiling 1.18 leaves ample clearance between 0.989 and y_label)
    if step >= 2:
        tr_box = (114, 446, 466, 554)
        tx0, ty0, tx1, ty1 = tr_box
        tr_ymax = 1.18
        draw_axis(
            draw,
            tr_box,
            x_ticks=((0.14, "干细胞"), (0.50, "祖细胞"), (0.86, "终末分化")),
            y_ticks=((0.0, "0.0"), (0.5 / tr_ymax, "0.5"), (1.0 / tr_ymax, "1.0")),
            y_label="归一化发育熵",
        )
        n_pts = 1 if step == 2 else 3
        xs_t = [tx0 + (tx1 - tx0) * r for r in (0.14, 0.50, 0.86)]
        ys_t = [ty1 - (ty1 - ty0) * (st["h_norm"] / tr_ymax) for st in stages]

        def _paint_traj(d, m, s):
            # Subtle dashed 1.0 ceiling guide
            y_one = ty1 - (ty1 - ty0) * (1.0 / tr_ymax)
            draw_dashed_line(d, m(tx0, y_one), m(tx1, y_one), (*FAINT, 140), width=1 * s, dash=6 * s, gap=5 * s)
            if n_pts >= 2:
                pts = [m(xs_t[i], ys_t[i]) for i in range(n_pts)]
                d.line(pts, fill=(*GOLD, 225), width=3 * s)
            for i in range(n_pts):
                cp = m(xs_t[i], ys_t[i])
                rc = 6 * s
                d.ellipse((cp[0] - rc, cp[1] - rc, cp[0] + rc, cp[1] + rc), fill=(*stages[i]["color"], 255), outline=(*WHITE, 255), width=2 * s)

        aa_overlay(draw, (tx0 - 8, ty0 - 8, tx1 + 8, ty1 + 8), _paint_traj)
        # Position 0.989 below its dot so it never approaches y_label; 0.870 and 0.387 cleanly above
        for i in range(n_pts):
            dy_lbl = 22 if i == 0 else -14
            label(draw, (xs_t[i], ys_t[i] + dy_lbl), f"{stages[i]['h_norm']:.3f}", 15, stages[i]["color"], role="math_bold", anchor="ms")

    # Right side (x: 532..1052): 3 stacked 64-gene ranked expression spectra (no misleading left vertical bar!)
    if step >= 2:
        rx0, rx1 = 532, 1052
        panel_h = 84
        gap_y = 34
        y_start = 228
        y_cap = 0.25  # shared scale so HSC's 64 broad bars stand 14px..4px tall and terminal top-1 caps cleanly with annotation

        show_stages = 1 if step == 2 else 3
        for idx in range(show_stages):
            st = stages[idx]
            a_st = progress(elapsed, 0.60) if (step == 2 and idx == 0) or (step == 3 and idx > 0) else 1.0
            py_top = y_start + idx * (panel_h + gap_y)
            py_bot = py_top + panel_h
            col = st["color"]

            # Clean 1px faint axes (zero thick colored bar on left edge!)
            draw.line((rx0 - 4, py_top + 6, rx0 - 4, py_bot), fill=FAINT, width=1)
            draw.line((rx0 - 4, py_bot, rx1, py_bot), fill=FAINT, width=2)

            # Small colored dot badge next to title + crisp CJK-safe stats on right
            dot_y = py_top - 11
            draw.ellipse((rx0, dot_y - 5, rx0 + 10, dot_y + 5), fill=(*col, int(245 * a_st)))
            label(draw, (rx0 + 18, py_top - 4), st["title"], 17, color(col, a_st), role="sans_bold", anchor="lb")
            label(
                draw,
                (rx1, py_top - 4),
                f"归一化熵 = {st['h_norm']:.3f}  |  前 3 基因占 {st['top3']:.1f}%",
                16,
                color(WHITE, a_st),
                role="sans_bold",
                anchor="rb",
            )

            # 64 gene bars (sorted by rank 1..64)
            p_vec = st["p"]
            bar_step = (rx1 - rx0) / 64.0
            bar_w = max(3.0, bar_step - 2.0)
            for g_i, pv in enumerate(p_vec):
                bx = rx0 + g_i * bar_step + 1.0
                bh = min(1.0, float(pv) / y_cap) * (panel_h - 10) * a_st
                bh = max(2.0 * a_st, bh)
                if bh > 1.2:
                    b_col = GOLD if (idx == 2 and g_i < 3) else col
                    draw.rectangle((bx, py_bot - bh, bx + bar_w, py_bot - 1), fill=(*b_col, int(225 * a_st)))

            # Explicitly annotate clipped #1 bar in terminal stage + clean scientific axis-break slashes
            if idx == 2 and a_st > 0.5:
                bx0_bar = rx0 + 1.0
                by_brk = py_top + 20
                draw.line((bx0_bar - 1, by_brk + 3, bx0_bar + bar_w + 1, by_brk - 2), fill=(*INK, 255), width=2)
                draw.line((bx0_bar - 1, by_brk + 8, bx0_bar + bar_w + 1, by_brk + 3), fill=(*INK, 255), width=2)
                label(draw, (rx0 + 28, py_top + 14), "← 第 1 基因独占 58.3%", 14, color(GOLD, a_st), role="sans_bold", anchor="lm")

        label(draw, (rx0, y_start + 2 * (panel_h + gap_y) + panel_h + 18), "64 基因按表达量降序排列（共享纵轴顶格 25%，教学示意模拟）", 15, MUTED, role="sans")

    if step >= 4:
        a4 = progress(elapsed, 0.55)
        label(
            draw,
            (90, 594),
            "方法脉络：StemID (2016) · SCENT (2017) · CytoTRACE (2020) — 无先验标签定位干性与发育起点",
            17,
            color(MINT, a4),
            role="sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 12: takeaway (One ruler, three worlds)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一把尺，三个世界")
    subheading(draw, "从香农比特、大模型缰绳到单细胞分化，共享同一条数学骨架", "全集回顾")

    cols = [
        (
            236,
            "香农熵  H(P)",
            BLUE,
            r"-\sum_i p_i \log_2 p_i",
            "无损压缩与不确定性的底线",
            "单细胞转录组发育潜能标尺",
        ),
        (
            584,
            "KL 散度",
            CORAL,
            r"D_{\text{KL}}(P ‖ Q) = \sum_i p_i \log_2 \frac{p_i}{q_i}",
            "猜错分布多付出的额外代价",
            "反向 KL 作 RLHF 与 DPO 缰绳",
        ),
        (
            932,
            "互信息  I(X; Y)",
            MINT,
            r"D_{\text{KL}}(P(X,Y) ‖ P(X)P(Y))",
            "衡量变量打破独立的共享信息",
            "捕捉非线性依赖 · 对比学习地基",
        ),
    ]

    for idx, (cx, title_c, accent, eq_tex, line1, line2) in enumerate(cols):
        a = progress(max(0.0, elapsed - idx * 0.14), 0.55) if step == 0 else 1.0
        draw.line((cx - 134, 260, cx + 134, 260), fill=color(accent, a), width=3)
        label(draw, (cx, 296), title_c, 23, color(accent, a), role="serif_heavy", anchor="mm")
        formula(
            draw,
            (cx, 354),
            eq_tex,
            21 if idx == 2 else 23,
            color(WHITE, a),
            anchor="mm",
            color_map={"P": BLUE, "p": BLUE, "Q": GOLD, "q": GOLD, "D": CORAL, "I": MINT},
        )
        label(draw, (cx, 412), line1, 18, color(WHITE, a), role="sans_bold", anchor="mm")
        label(draw, (cx, 446), line2, 17, color(MUTED, a), role="sans", anchor="mm")

    # Subtle vertical dividers
    draw.line((410, 270, 410, 456), fill=(36, 48, 66), width=1)
    draw.line((758, 270, 758, 456), fill=(36, 48, 66), width=1)

    if step >= 1:
        a1 = progress(elapsed, 0.55)
        draw.line((140, 496, 1028, 496), fill=FAINT, width=1)
        label(
            draw,
            (584, 542),
            "同一条切线不等式  ln u ≤ u − 1  护航信息论、AI 对齐与生命秩序。",
            24,
            color(GOLD, a1),
            role="serif_heavy",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 13: outro (Minimalist black full-screen thesis)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    label(draw, (WIDTH / 2, 242), "钟形之外", 58, color(WHITE, a0), role="serif_heavy", anchor="mm")
    draw.line((WIDTH / 2 - 190, 290, WIDTH / 2 + 190, 290), fill=color(BLUE, a0), width=2)
    label(
        draw,
        (WIDTH / 2, 352),
        "熵衡量未知的广度，KL 衡量偏离的代价。",
        32,
        color(GOLD, a0),
        role="serif_heavy",
        anchor="mm",
    )

    if step >= 1:
        a1 = progress(elapsed, 0.60)
        label(
            draw,
            (WIDTH / 2, 430),
            "下一集 · S2E05：EM 算法与变分推断——看不见的变量怎么估？",
            21,
            color(MINT, a1),
            role="sans_bold",
            anchor="mm",
        )
        label(
            draw,
            (WIDTH / 2, 488),
            "文献：Gibbs (1902) · Shannon (1948) · Kullback & Leibler (1951) · Gao et al. (2023) · Rafailov et al. (2023) · Grün / Teschendorff / Gulati",
            14,
            color(MUTED, a1),
            role="sans",
            anchor="mm",
        )
        label(
            draw,
            (WIDTH / 2, 534),
            "BeyondTheBell · 第二季 第四集",
            18,
            color(MUTED, a1),
            role="sans_bold",
            anchor="mm",
        )
