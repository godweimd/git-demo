"""Timed narration and soundtrack mixing for S3E02: Multiple Testing & FDR.

Usage (from repository root):
    python -m episodes.S3E02_multiple_testing_fdr.episode_audio --check-only
    python -m episodes.S3E02_multiple_testing_fdr.episode_audio
"""

import argparse
import json
from pathlib import Path

import cinekit as ck

HERE = Path(__file__).resolve().parent
WORK = HERE / "work" / "episode"

# Each tuple is (tts_spoken_text, on_screen_subtitle <= 24 chars)
SCENES = {
    "salmon_hook": [
        (
            "二零零九年，神经科学家克雷格·本内特团队从超市买来一条早已死去的大西洋三文鱼，推进核磁共振仪，一本正经地给它看人类社交情绪照片。",
            "2009 搞笑诺奖：给死三文鱼做脑部核磁共振",
        ),
        (
            "扫描软件在死鱼的八千零六十四个体素上逐一跑完检验，在未校正的 p 小于千分之一标准下，竟然在死鱼大脑和脊柱里测出了十六个显著活跃体素！",
            "8,064 体素未校正：死鱼测出 16 个亮点",
        ),
        (
            "这当然不是三文鱼死后产生了共情——只要加上多重检验校正，这十六个亮点瞬间全部归零。这个荒诞实验后来一举斩获二零一二年搞笑诺贝尔神经科学奖。",
            "加上多重检验校正，16 个亮点瞬间归零",
        ),
        (
            "从一九三六年邦弗朗尼的严格防线，到一九九五年本杰明尼与霍赫伯格的假发现率革命，今天我们零跳步拆解多重检验的数学真相。",
            "从邦弗朗尼到 BH-FDR：拆解多重检验",
        ),
    ],
    "fwer_explosion": [
        (
            "为什么死三文鱼会“产生情绪”？根源在于，上集我们每次只检验一个假设，守住百分之五的假阳性红线；可现实科研里，我们往往一口气检验成千上万次。",
            "单次检验 α = 5%，检成千上万次会怎样？",
        ),
        (
            "假设所有 m 个检验其实都是纯噪声，每次彼此独立、假阳性率都是阿尔法。那所有检验全都不犯错的概率是一减阿尔法的 m 次方，至少犯一次错的概率，叫做族错误率 F W E R。",
            "族错误率 FWER：至少犯一次错的概率",
        ),
        (
            "把阿尔法等于零点零五代进去，数字立刻失控：同时检二十次，至少撞出一个假阳性的概率飙到百分之六十四点二；检五十次高达九十二点三；检一百次就冲到百分之九十九点四。",
            "20次64%，50次92%，百次99.4%",
        ),
        (
            "如果一次转录组测序同时扫描两万个纯噪声基因，哪怕没有任何生物学差异，光靠 p 小于零点零五，期望也会平白蹦出一千个“显著差异基因”！",
            "两万纯噪声基因：期望蹦出 1,000 假发现",
        ),
    ],
    "bonferroni_proof": [
        (
            "要拦住这场假阳性雪崩，最经典的武器是一九三六年邦弗朗尼提出、一九六一年由奥利芙·邓恩建立成检验框架的邦弗朗尼校正。",
            "1936 邦弗朗尼与 1961 邓恩：经典校正",
        ),
        (
            "它的证明只需一行并集界：至少一个真零假设越界的总概率，恒小于等于把每个真零假设的越界概率直接相加，也就是 m 零乘以新门槛阿尔法撇，至多不超过 m 乘阿尔法撇。",
            "并集界证明：FWER ≤ m0α' ≤ mα'",
        ),
        (
            "所以只要把单个检验的门槛直接除以检验总数 m，也就是阿尔法撇等于阿尔法除以 m，就能把族错误率死死锁在阿尔法以内——而且完全不需要各个检验彼此独立！",
            "令 α' = α/m：无需独立性锁死 FWER",
        ),
        (
            "但这份绝对安全的代价极其惨烈：面对两万个基因，门槛被压缩到百万分之二点五。对于一个真实信号强度三点五的基因，检验效能从九成四断崖跌到百分之十一点三；百万位点更跌至百分之二点六！",
            "两万基因效能跌至 11.3%，漏检惨重",
        ),
    ],
    "fwer_vs_fdr": [
        (
            "邦弗朗尼太像一位极度严苛的守门员：为了确保整批名单里连一个假货都不能混进来，它宁可把九成真正有价值的发现一并拒之门外。",
            "Bonferroni 宁错杀九成，绝不放过一错",
        ),
        (
            "一九九五年，以色列统计学家本杰明尼与霍赫伯格完成了一次载入史册的范式切换。先看这张二乘二结果表：总宣布发现数是 R，里面混进的假发现叫 V，真发现叫 S。",
            "1995 BH 视角：总发现 R = V + S",
        ),
        (
            "传统的 F W E R 控制的是“至少犯一次错的概率” P V 大于等于一；而他们提出全新目标，假发现率 F D R：控制你宣布的发现名单里，假货所占比例的期望值 V 除以 R 不超过 q。",
            "新目标 FDR：控制假发现占比 V/R 的期望",
        ),
    ],
    "bh_stepup": [
        (
            "怎么用算法精准锁住假发现率？本杰明尼-霍赫伯格方法简单到令人惊叹。假设我们测了十个假设、设定容忍上限 q 等于百分之十，先把十个 p 值从小到大排成一排。",
            "BH 第一步：将 m 个 p 值从小到大排序",
        ),
        (
            "如果用邦弗朗尼，所有人共享一条零点零一零的死板水平线，只有前两个点能过关。而 B H 从原点拉出一条斜线：第 k 个点的门槛，是 k 除以 m 再乘以 q。",
            "Bonferroni 画横线，BH 拉斜线",
        ),
        (
            "现在顺着斜线逐个对照：前三号都在斜线下方，四号零点零四二稍微探出零点零四零一点点；但千万别在这里停手！看第五号零点零四八，它又重新落回了零点零五零的斜线下面。",
            "第 4 个略超别停手，第 5 个又落回线下",
        ),
        (
            "B H 的核心规则是找到落在斜线下方的最大下标 k 星等于五，然后把从一到五全部一起宣布显著！发现数从两个跃升到五个，对应的单调校正值就是常用的 q value。",
            "找最大 k* = 5 全部拒绝，倒推算 q 值",
        ),
    ],
    "bh_intuition": [
        (
            "先别急着背规则，为什么偏偏是这条过原点的直线 k 除以 m 乘 q？看一眼所有 p 值的分布直方图，秘密立刻浮出水面。",
            "几何直觉：为何恰好是斜线 (k/m)·q？",
        ),
        (
            "真零假设的 p 值服从零到一均匀分布，像一片平整的蓝色底噪；而真实信号会扎堆挤在最左边靠近零的尖峰里。任意划一条门槛线 t，左侧期望混进来的假阳性约等于 m 零乘以 t，不超过 m 乘 t。",
            "门槛 t 左侧期望假阳性约 m0·t ≤ mt",
        ),
        (
            "用这批期望假阳性 m 乘 t，除以你实际圈出来的总发现数 R t，就得到假发现比例的估计。要求它不超过 q，把分母乘到右边，刚好就是 t 小于等于 R 除以 m 乘 q——落到第 k 个排序点，正是 B H 斜线！",
            "令 mt/R(t) ≤ q，移项即得 BH 斜线",
        ),
    ],
    "bh_proof": [
        (
            "直觉已经很美，但最让人拍案叫绝的是它严密到零跳步的留一法证明。在各检验独立时，我们只要四行代数，就能精确证明 B H 的假发现率恰好等于 m 零除以 m 再乘以 q。",
            "留一法四行证明：FDR = (m0/m)·q",
        ),
        (
            "第一步，把假发现数 V 写成所有真零假设的示性函数之和，于是 F D R 拆成每个真零假设 i 贡献的期望之和：如果 p i 被拒绝，就贡献一除以总发现数 R。",
            "第一步：将 FDR 拆成各真零假设期望之和",
        ),
        (
            "第二步，挑出第 i 个真零假设，把其余 m 减一个 p 值全冻住不动。定义一个留一量 R 负 i：假如我们把 p i 强行改成零，B H 总共会拒绝多少个？注意，R 负 i 完全独立于真正的 p i！",
            "第二步：冻住其余 p，定义留一量 R(-i)",
        ),
        (
            "第三步，观察阶梯单调性可以立刻确认一个关键等价：真正的 p i 会被 B H 拒绝，当且仅当它小于等于 R 负 i 除以 m 乘 q——而且一旦它被拒绝，最终的总拒绝数 R 必然恰好等于 R 负 i！",
            "第三步：被拒等价低于斜线且 R = R(-i)",
        ),
        (
            "第四步，绝杀时刻！在给定其余 p 值下，把 R 换成 R 负 i，再对零到一均匀分布的 p i 取条件期望，分子和分母上的 R 负 i 竟然严丝合缝消掉了，只剩干净的 q 除以 m！对 m 零个真零假设求和，即得 m 零比 m 乘 q 小于等于 q。",
            "第四步：条件期望消去 R(-i)，求和 ≤ q",
        ),
        (
            "我们跑了五千次蒙特卡洛仿真验算：理论 F D R 百分之四点零，实测精准落在三点九七，真发现召回率是邦弗朗尼的近两倍！而二零零一年本杰明尼与耶库蒂利更证明，基因共表达这类正相关下 B H 依然稳健有效。",
            "5千次验算：实测 3.97% 贴合 4.00%",
        ),
    ],
    "ai_benchmarks": [
        (
            "穿越百年来到今天的 A I 与大模型现场。很多论文或技术报告会在几十个公开榜单上评测新模型，然后把表现最亮眼的那几个加粗标红，宣称刷新 S O T A。",
            "AI 多榜单刷 SOTA：隐藏的多重检验重灾区",
        ),
        (
            "我们用代码跑了一万次完全零真实提升的五十榜单空模拟：新模型和基线本质一模一样，但至少在一个榜单上碰出 p 小于零点零五的概率，竟然高达百分之九十二点三，平均每次白捡二点五个“假 S O T A”！",
            "50 榜单空模拟：92.3% 碰出假 SOTA",
        ),
        (
            "同样的陷阱叫做超参数海选里的胜者诅咒：在零增益的一百组超参数里硬挑验证集最高分，能虚高出正二点五二个百分点，可一放上独立测试集立刻被打回正零点零五。",
            "百组超参海选：验证集 +2.52%，测试归零",
        ),
        (
            "在现代 A I 评测与大厂多指标平台上，只要对这五十个榜单施加 q 等于零点零五的 B H 校正，假 S O T A 误报率就会从九成二骤降回百分之五点二，让幻觉榜单瞬间现形。",
            "BH 校正：假 SOTA 压回 5.2%",
        ),
    ],
    "rnaseq_volcano": [
        (
            "走进生物统计最硬核的主场：高通量转录组差异表达分析。一次 R N A 测序实验往往同时检验两万个基因，我们用一万九千五百个纯噪声基因和五百个真实差异基因，画出这张火山图。",
            "两万基因火山图：19500 噪声 + 500 真",
        ),
        (
            "如果只画最底下的原始 p 小于零点零五红线，虽然捞出了四百八十一个真基因，却同时卷进了一千零一十二个纯噪声——名单里三分之二都是假货，湿实验验证经费直接打水漂！",
            "p<0.05 混入千个噪声，假货 67.8%",
        ),
        (
            "如果拉到最顶上的邦弗朗尼红线，确实做到了零假货，可一共只捞出两百一十一个基因，漏掉了近六成真实生物信号，把关键通路全一刀砍没了。",
            "Bonferroni 零假货，漏掉 57.8%",
        ),
        (
            "换成中间的 B H 假发现率零点零五绿线：一举捞出三百八十五个真差异基因，召回率跃升到百分之七十七，几乎是邦弗朗尼的两倍，而实测假货比例精准锁在百分之四点九！",
            "BH 召回 77.0%，实测假货仅 4.9%",
        ),
    ],
    "gwas_manhattan": [
        (
            "那邦弗朗尼是不是彻底过时了？绝对不是！翻开任何一篇人类全基因组关联研究 G W A S 顶刊，曼哈顿图上永远横着一条雷打不动的红线：p 等于五乘十的负八次方。",
            "GWAS 曼哈顿图：为何红线 5×10^-8？",
        ),
        (
            "二零零八年皮尔团队估算，人类基因组虽有数百万个单核苷酸多态性位点，但在连锁不平衡下大约等价于一百万次独立检验。零点零五除以一百万，恰好就是五乘十的负八次方，对应纵轴七点三零。",
            "百万等效检验：0.05/10^6 = 5e-8",
        ),
        (
            "这就是生物统计的黄金双轨法则：探索性高通量筛选，比如转录组和基因富集，用 F D R 控制假货比例、保住发现力；而确证性位点认定和临床主终点，必须用 F W E R 死守零容忍底线。",
            "黄金双轨：探索发现用 FDR，确证用 FWER",
        ),
    ],
    "takeaway": [
        (
            "回望这一集，从搞笑诺贝尔奖的死三文鱼，到并集界与留一法消元，再到 A I 五十榜单防假 S O T A、两万基因火山图与百万位点曼哈顿图，多重检验校正守住了海量探索时代的科学底线。",
            "一脉相承：在海量检验时代精确区分信号与噪声",
        ),
        (
            "解决了成千上万个变量怎么筛之后，下一个核心问题来了：如何给变量之间的定量关系建模？从高尔顿的身高回归到现代大模型输出层的 softmax，那是下一集的故事。",
            "下集预告：回归与逻辑回归到 softmax",
        ),
    ],
    "outro": [
        (
            "把望远镜扫过整片星空，总会有几颗噪点恰好闪烁；多重检验校正，是分辨星辰与幻觉的滤光片。",
            "多重检验校正，是分辨星辰与幻觉的滤光片",
        ),
        (
            "这里是钟形之外，和小西格玛一起，我们下一集见。",
            "这里是钟形之外，和小 σ 一起，下集见",
        ),
    ],
}


def validate_subtitles():
    """Verify every on-screen subtitle obeys the <= 24 character hard rule."""
    too_long = [
        (f"{scene}_{step:02d}", len(subtitle), subtitle)
        for scene, cues in SCENES.items()
        for step, (_, subtitle) in enumerate(cues)
        if len(subtitle) > 24
    ]
    if too_long:
        raise ValueError(f"Subtitles exceeding 24 chars: {too_long}")
    return sum(len(cues) for cues in SCENES.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice-only", action="store_true")
    parser.add_argument("--mix-only", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate cues without TTS")
    args = parser.parse_args()

    total_cues = validate_subtitles()
    if args.check_only:
        print(f"Validated {total_cues} cues across {len(SCENES)} scenes (all <= 24 chars).")
        return

    segments = [
        {
            "id": f"{scene}_{step:02d}",
            "scene": scene,
            "step": step,
            "text": text,
            "subtitle": subtitle,
            "pause_after": 0.60 if step + 1 == len(cues) else 0.34,
        }
        for scene, cues in SCENES.items()
        for step, (text, subtitle) in enumerate(cues)
    ]
    segments[-1]["pause_after"] = 2.40

    voice, rate = "zh-CN-YunyangNeural", "-3%"
    takes = {}
    for path in (WORK / "audio_manifest.json", WORK / "voice" / "audio_manifest.json"):
        if path.is_file():
            archive = json.loads(path.read_text(encoding="utf-8"))
            if (archive.get("voice"), archive.get("rate")) == (voice, rate):
                takes.update(
                    {cue["text"]: cue for cue in archive["segments"] if Path(cue["file"]).is_file()}
                )

    if not args.mix_only:
        new = [cue for cue in segments if cue["text"] not in takes]
        if new:
            print(f"Synthesizing {len(new)} cues via edge-tts...", flush=True)
            recorded = ck.generate_voiceover(new, WORK / "voice", voice=voice, rate=rate)
            takes.update({cue["text"]: cue for cue in recorded["segments"]})

    cursor = 0.85
    for cue in segments:
        take = takes[cue["text"]]
        cue.update(
            file=take["file"],
            duration=take["duration"],
            start=round(cursor, 3),
            end=round(cursor + take["duration"], 3),
        )
        cursor += take["duration"] + cue["pause_after"]

    manifest = {
        "voice": voice,
        "rate": rate,
        "total_duration": round(cursor, 3),
        "segments": segments,
    }
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "audio_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Recorded {len(segments)} cues. Duration: {manifest['total_duration']:.2f}s.", flush=True)
    if not args.voice_only:
        ck.mix_soundtrack(manifest, WORK / "soundtrack.m4a", bgm_idle_gain=0.28, bgm_ducked_gain=0.085)
        print(f"Mixed soundtrack: {WORK / 'soundtrack.m4a'}", flush=True)


if __name__ == "__main__":
    main()
