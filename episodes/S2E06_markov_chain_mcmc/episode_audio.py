"""Timed narration and soundtrack mixing for S2E06: Markov Chains & MCMC.

Usage (from repository root):
    python -m episodes.S2E06_markov_chain_mcmc.episode_audio --check-only
    python -m episodes.S2E06_markov_chain_mcmc.episode_audio
"""

import argparse
import json
from pathlib import Path

import cinekit as ck

HERE = Path(__file__).resolve().parent
WORK = HERE / "work" / "episode"

# Each tuple is (tts_spoken_text, on_screen_subtitle <= 24 chars)
SCENES = {
    "history": [
        (
            "一九一三年，俄国数学家马尔可夫干了一件看起来近乎偏执的事：他亲手数了普希金长诗《叶甫盖尼·奥涅金》里前两万个字母的元音和辅音。",
            "1913 年，马尔可夫手数普希金长诗两万字母",
        ),
        (
            "他不是在搞文学研究，而是为了正面反击当时学界的一条教条：大数定律，并不要求每次抽样彼此独立。",
            "为反击教条：相依序列同样满足大数定律",
        ),
        (
            "三十六年后，乌拉姆在洛斯阿拉莫斯发明了蒙特卡洛方法；一九五三年，梅特罗波利斯与罗森布鲁斯夫妇、泰勒夫妇在计算机上把它和马尔可夫链拼在一起。",
            "1949 乌拉姆与 1953 梅特罗波利斯接力",
        ),
        (
            "一九七零年黑斯廷斯完成推广，这就是现代科学里无处不在的 M C M C。今天，我们看它如何在天文数字的空间里精准寻宝。",
            "1970 黑斯廷斯推广，成就现代 MCMC 引擎",
        ),
    ],
    "pushkin_chain": [
        (
            "在《叶甫盖尼·奥涅金》前两万个字母里，元音占百分之四十三点二，一共八千六百三十八个；其余一万一千三百六十二个是辅音。",
            "两万字母统计：元音 43.2%，辅音 56.8%",
        ),
        (
            "如果字母像抛硬币一样彼此独立，连续出现两个元音的期望次数应该是三千七百三十一次。",
            "若彼此独立：双元音 VV 应出现 3,731 次",
        ),
        (
            "但马尔可夫一格一格数完，双元音竟然只出现了一千一百零四次，连独立预测的三分之一都不到。",
            "真实手数仅 1,104 次，远低于独立假设",
        ),
        (
            "元音后面有百分之八十七点二会接辅音，辅音后面又有百分之六十六点三跳回元音。把这四个概率写进二乘二表格，就是历史上第一个转移矩阵。",
            "四组条件概率组成历史上首个转移矩阵 P",
        ),
    ],
    "stationary_ergodic": [
        (
            "马尔可夫链的核心规矩只有一句：下一步去哪，只取决于此刻站在哪，与之前走过什么路无关。",
            "马尔可夫性：未来只看现在，不问来路",
        ),
        (
            "拿刚才那张普希金转移矩阵做个实验：不管你从纯元音、纯辅音还是五五开出发，每走一步就把分布右乘一次矩阵 P。",
            "三种不同起点，每步右乘同一转移矩阵 P",
        ),
        (
            "短短六步之内，三条轨迹以第二特征值零点五三五的幂次迅速收敛，全部锁死在零点四三二这个平稳分布上，彻底忘掉了起点。",
            "按 0.535 幂次收敛至平稳分布 0.432",
        ),
        (
            "只要链条不可约、能从任意状态互通，又非周期、不会死板来回卡死，它就一定会收敛到满足派 P 等于派的唯一平稳分布。",
            "不可约且非周期：必收敛于 πP = π",
        ),
    ],
    "intractable_z": [
        (
            "现实科研里常遇到反过来的难题：我们知道每个状态的能量或未归一化权重派星，却算不出分母上的归一化常数 Z。",
            "单点能量好算，归一化常数 Z 却算不出",
        ),
        (
            "因为状态空间会随维度呈指数爆炸：十根可旋转化学键就有六百多亿种组合，一百个氨基酸的蛋白更是高达三的一百次方，约五乘十的四十七次方。",
            "十键六百亿构象，百残基蛋白达 5e47",
        ),
        (
            "把全空间加起来算配分函数 Z，全人类所有超算算到宇宙毁灭也算不完。传统直接抽样在这里彻底撞墙。",
            "全空间求和算 Z 在物理上彻底不可能",
        ),
        (
            "但注意一个妙处：只要我们只比较两个状态的概率比值，分子分母里那个天文数字 Z 就会干脆利落地直接约掉。",
            "只取比值 π(y)/π(x)：分母 Z 直接约掉",
        ),
    ],
    "detailed_balance": [
        (
            "于是 M C M C 把问题整个倒转过来：既然手头有目标分布派，我们反过来专门设计一张转移规则 P，让它的平稳分布恰好就是派。",
            "MCMC 逆向思维：为目标 π 量身设计转移 P",
        ),
        (
            "怎么保证设计出来的链条一定收敛到派？物理学家借用了一把更强、也更好检查的钥匙：细致平衡条件。",
            "核心钥匙：任意两点流量互抵的细致平衡",
        ),
        (
            "它要求任意两个状态 x 和 y 之间，从 x 流向 y 的概率通量，严格等于从 y 流回 x 的通量。就像一对水池，每时每刻一进一出恰好打平。",
            "细致平衡：x 到 y 与 y 到 x 流量打平",
        ),
        (
            "证明它保证平稳只需三行：把等式两边对所有起点 x 求和，右边提出派 y，剩下的转移概率之和恒等于一，立刻得到派 P 等于派。",
            "两边对 x 求和：三行严格证得 πP = π",
        ),
    ],
    "mh_derivation": [
        (
            "现在来亲手造这张转移规则。先随便挑一个好抽样的提议分布 q，比如在当前点周围加一点高斯随机扰动，但它自己几乎肯定打破细致平衡。",
            "先挑易抽样的提议 q(y|x)，但它不满足平衡",
        ),
        (
            "办法很妙：在提议后面装一个接受率阀门阿尔法。走到新点 y 的真实概率，等于提议概率乘以接受概率。",
            "加装接受率阀门 α：P = q · α",
        ),
        (
            "代回细致平衡移个项，两个方向接受率的比值，恰好等于目标密度与提议密度的交叉比，分母上那个天文数字 Z 彻底消失。",
            "代入细致平衡移项：天文数字 Z 彻底消去",
        ),
        (
            "为了让链条尽量少原地卡顿，把较大那边的接受率直接拉满到一，就推出大名鼎鼎的梅特罗波利斯黑斯廷斯公式：一和交叉比值取较小者。",
            "较大方向取满 1：即得 M-H 接受率",
        ),
        (
            "提议对称时它就退化成一九五三年的经典规则：往高处跳必接受，往低处跳按比值掷骰子。切记，被拒绝时必须把当前点再记一遍，否则分布会严重走偏。",
            "往高必收、往低掷骰；拒绝须原地再记一次",
        ),
    ],
    "mh_visual_sim": [
        (
            "把公式跑在真实的双峰目标分布上。即便粒子从极远的负六出发，前几十步也会迅速爬进高密度区，这段抛弃不用的起步叫预热期。",
            "从远处起步爬入主区：丢弃前段叫预热期",
        ),
        (
            "跳过预热期跑四千多步，采样直方图严丝合缝贴合了双峰真实曲线，右峰实测占比百分之六十二点二，紧贴真值百分之六十三点八。",
            "4,500 步采样直方图精准复原双峰目标分布",
        ),
        (
            "但在实战里，提议步长选不好就会翻车：步长零点一五时接受率高达九成三，却像蜗牛困死在左峰，一千三百多步才第一次翻过低谷。",
            "步长太小：接受率 93.4% 却困死单峰",
        ),
        (
            "步长十二时又频频跳进荒漠被拒，接受率跌到百分之十七，轨迹卡成台阶。只有步长适中、接受率落到合理区间，链条才能高效混合。",
            "步长太大卡成台阶；步长适中才能高效混合",
        ),
    ],
    "ebm_langevin": [
        (
            "到了现代深度学习，配分函数 Z 同样是能量模型绕不开的高墙：模型给每个输入打一个能量分，把真实样本的能量往下压，再靠 M C M C 抽出的负样本把幻觉低谷往上顶。",
            "能量模型训练：压低真样本，靠 MCMC 抬高幻觉",
        ),
        (
            "不过在高维空间里，蒙眼乱撞的随机游走效率骤降，绝大多数提议都会一脚踩空、直接被拒绝。",
            "高维下蒙眼随机游走频频踩空被拒",
        ),
        (
            "解法是给采样器装上眼睛：对数密度的梯度，也就是负的能量梯度，在任何一点都能指明高概率山峰的方向，完全不需要配分函数 Z。",
            "引入对数密度梯度：无需 Z 指明上山方向",
        ),
        (
            "顺着梯度加一点噪声走，就是朗之万动力学；再给粒子配上传说中的物理动量，就是哈密顿蒙特卡洛。这个梯度，正是下一集扩散模型的灵魂。",
            "朗之万与 HMC 借梯度提速，直通下集扩散模型",
        ),
    ],
    "llm_decoding": [
        (
            "你每天和大语言模型聊天调的温度参数 T，背后也是同一套统计物理。模型输出的对数几率就是负能量，经过带温度的 Softmax 变成下一个词的概率。",
            "logits 即负能量，温度 T 调分布胖瘦",
        ),
        (
            "看八个候选词的真实计算：温度降到零点二，第一名独占百分之九十三点四，回答稳妥却容易陷入机械复读。",
            "T=0.2 时首词占 93.4%：极稳却易复读",
        ),
        (
            "把温度拉高到一点八，分布大幅摊平，连末尾八竿子打不着的词都分到了不小概率，模型开始胡言乱语。",
            "T=1.8 时分布拉平，长尾垃圾词混入输出",
        ),
        (
            "所以现代大模型常配合 Top p 核采样：把词按概率从高到低排好，只留累积刚过百分之九十的核心词核，一刀切掉长尾噪声再重归一化。",
            "Top-p 核采样：截断累积 90% 后长尾噪声",
        ),
    ],
    "protein_landscape": [
        (
            "最后来到生物医药的硬核现场。一九六九年分子生物学家莱文塔尔算过一笔账：一条仅一百个氨基酸的蛋白链，主链构象就有约三的一百次方种。",
            "莱文塔尔悖论：百残基约 3^100 种构象",
        ),
        (
            "就算每皮秒尝试十万亿种折叠，穷举一遍也要花一点六乘十的二十七次方年，远远超过宇宙的年龄。但真实蛋白在毫秒间就折进了天然态。",
            "穷举需 1.6e27 年，蛋白却毫秒内折叠",
        ),
        (
            "药物小分子和靶点蛋白结合时，每个构象的出现概率都服从玻尔兹曼分布：自由能越低，权重越高。计算化学要做的，就是在崎岖的能量地形里找到这些低能谷。",
            "构象服从玻尔兹曼分布：低能态决定药效",
        ),
        (
            "然而普通低温采样有个致命弱点：一旦分子掉进某个错误的亚稳态深坑，面前高耸的能量势垒会让它被困到天荒地老。",
            "低温采样一旦落入局部深坑，极难翻越能垒",
        ),
    ],
    "replica_exchange": [
        (
            "看这段双阱势能的真实模拟：左边是亚稳态陷阱，右边才是深邃的天然低能态，中间隔着将近五个能量单位的高墙。低温下真值有九成一都该落在右谷。",
            "双阱能垒模拟：天然态真实玻尔兹曼占比 91.1%",
        ),
        (
            "但如果只跑一条零点四五度的低温链，三千步下来跨垒次数是零，天然态命中率也是零，被死死锁在错误陷阱里。",
            "单条低温链：0 次跨垒，天然态命中 0.0%",
        ),
        (
            "计算生物物理的绝招叫副本交换：同时跑四条不同温度的链，高温链轻松翻山越岭，每隔几步再按精确的梅特罗波利斯交换公式和低温链互换位置。",
            "副本交换：高温链探路，按精确准则互换构象",
        ),
        (
            "奇迹发生了：低温链在严格守住玻尔兹曼细致平衡的前提下，完成了四十六次跨垒，天然态比例恰好落回百分之九十一点一。这正是现代药物构象采样与结合自由能计算的核心利器。",
            "REMC 严格保平衡：命中 91.1% 严丝合缝",
        ),
    ],
    "takeaway": [
        (
            "把整集收拢到一张蓝图里。马尔可夫用相依链条打开了非独立世界，梅特罗波利斯和黑斯廷斯用细致平衡和比值技巧，绕开了天文数字配分函数。",
            "细致平衡加比值技巧：绕开天文数字配分函数",
        ),
        (
            "同一套随机游走哲学，一边走进了能量模型与大语言模型的温度解码，另一边在药物分子和蛋白质的崎岖地形里翻山越岭。",
            "一套随机游走法则，贯通统计、AI 与分子寻宝",
        ),
    ],
    "outro": [
        (
            "算不出全宇宙的总和，也能靠局部比较走出真相。",
            "算不出全宇宙的总和，也能靠局部比较走出真相",
        ),
        (
            "下一集第二季终章，我们把今天的朗之万梯度游走接上布朗运动与反向时间方程，揭开扩散模型与 AI 从头造药的秘密。这里是钟形之外，我是小西格。",
            "钟形之外 · 第二季第六集",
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
