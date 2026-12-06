"""Timed narration and soundtrack mixing for S3E07: Adaptive Clinical Trials & Multi-Armed Bandits.

Usage (from repository root):
    python -m episodes.S3E07_adaptive_trials_bandits.episode_audio --check-only
    python -m episodes.S3E07_adaptive_trials_bandits.episode_audio
"""

import argparse
import json
from pathlib import Path

import cinekit as ck

HERE = Path(__file__).resolve().parent
WORK = HERE / "work" / "episode"

# Each tuple is (tts_spoken_text, on_screen_subtitle <= 24 chars)
SCENES = {
    "thompson_1933": [
        (
            "想象一场抗癌新药临床试验：进行到一半，新药的肿瘤缓解率已经明显甩开旧方案，可按照传统一比一随机规则，你仍然必须把下一半危重患者分进较差的对照组！",
            "临床伦理困局：明知新药更好，还要平分吗？",
        ),
        (
            "能不能边做试验边学习，把更多后来入组的患者，动态倾斜给表现更好的疗法？早在 一九三三年，耶鲁大学的威廉·汤普森就在《生物统计学》杂志发表了一篇十页奇文。",
            "1933 威廉·汤普森：按后验概率动态分病人",
        ),
        (
            "他提出一个天才原则：不要死守固定比例，而是实时算出每种疗法是最佳方案的后验概率，然后严格按这个概率去分配下一位患者！只可惜当年没有计算机算积分，这篇论文沉睡了近八十年。",
            "当年算不动积分，天才构想沉睡近八十年",
        ),
        (
            "直到一九五二年赫伯特·罗宾斯抽象出多臂老虎机，一九八五年赖子良和罗宾斯刻画出理论天花板，二零零二年奥尔提出 U C B 一，二零一一年它终于在互联网与抗癌临床双双复活！",
            "从 1933 到今天：多臂老虎机百年复兴史",
        ),
    ],
    "explore_exploit": [
        (
            "把临床选药抽象成赌场里并排的三台老虎机：三台机器的真实中奖率分别是百分之六十五、四十五和三十，但对你来说，三个数字全被黑布蒙住，只有拉动拉杆才能看见输赢。",
            "三台未知中奖率的老虎机：每拉一次都是试错",
        ),
        (
            "如果你太心急，每台只试三次就彻底锁死当前最高的那台，叫做纯贪心。只要最优机器前三次运气稍差，你就会一辈子被困在次优机器上，白白亏掉惊人的收益！",
            "纯贪心陷阱：前几把运气差，一辈子锁死次优",
        ),
        (
            "反过来，如果你为了绝对公平，永远一比一比一平均轮流拉杆，就像传统固定随机试验一样，那你永远有三分之二的患者和机会，浪费在更差的方案上。",
            "固定均匀分配：永远把三分之二浪费在劣药上",
        ),
        (
            "统计学把这种损失精确定义为累积遗憾 R T：假如上帝提前告诉你最优臂收益，你总共本该赚 T 乘以 mu 星，减去你的实际总收益，正好等于每条次优臂的差距 Delta a，乘以它被错选的期望次数！",
            "累积遗憾：次优差距乘以错选次数之和",
        ),
    ],
    "lai_robbins_limit": [
        (
            "于是整个探索与利用的权衡，化成了一个冷酷的数学问题：有没有绝世神算法，能让总遗憾停在一个常数，永远不再增长？",
            "追问极限：累积遗憾能不能压成常数？",
        ),
        (
            "一九八五年，赖子良和赫伯特·罗宾斯给出了信息论天花板：任何对所有环境都靠谱的策略，累积遗憾除以对数 T 的下极限，必然大于等于次优差距除以 K L 散度的总和！",
            "1985 赖-罗宾斯下界：对数增长是自然铁律",
        ),
        (
            "背后直觉和我们第二季学过的 K L 散度严丝合缝：看左图，百分之四十五和六十五的 K L 距离只有零点零八三，极其难辨；想防止把假冠军误当成真冠军，至少得抽对数 T 除以 K L 散度那么多次！对数级，就是大自然允许的最高速度。",
            "分布越接近 KL 越小，辨别代价越大",
        ),
    ],
    "ucb_derivation": [
        (
            "既然对数遗憾是理论巅峰，怎么亲手造出一个能碰到这座巅峰的算法？二零零二年，奥尔等人祭出一招极其漂亮的策略：面对不确定性，保持乐观！",
            "2002 UCB1 核心哲学：面对不确定保持乐观",
        ),
        (
            "回忆第一季第二集推过的霍夫丁不等式：把一条臂拉了 N 次后，真实均值高过经验均值超过 epsilon 的概率，会按指数负二 N epsilon 平方急速衰减。",
            "从霍夫丁不等式出发：均值偏差指数衰减",
        ),
        (
            "现在令这个翻车概率等于轮次 t 的负四次方，两边取对数反解出置信半径，立刻得到著名的 U C B 一打分公式：经验均值加上根号下二倍对数 t 除以被拉次数 N a！",
            "反解置信半径，零跳步推出 UCB1 公式",
        ),
        (
            "看右侧三根柱子头顶的发光屋顶：前一项代表利用已知的高均值，后一项代表探索未知的不确定奖励。哪条臂拉得少，它的冰蓝屋顶就高高鼓起，自动把算法吸引过去试探！",
            "经验均值做利用，置信宽帽驱动自动探索",
        ),
    ],
    "ucb_regret_proof": [
        (
            "最震撼的来了：只要三行不等式，就能零跳步证明 U C B 一的遗憾绝不会线性爆炸，严格锁死在对数级！",
            "三行绝杀：零跳步证明 UCB1 对数遗憾界",
        ),
        (
            "假设这一轮算法错选了次优臂 a，说明次优臂的乐观屋顶盖过了最优臂。只要两边真实均值都乖乖待在各自的置信区间里，立刻夹逼出：次优臂真值加上两倍置信半径，大于等于最优臂真值！",
            "若置信区间未失守：真值加两倍半径反超最优",
        ),
        (
            "把真值移到右边就是次优差距 Delta a，两边平方瞬间锁死：次优臂被拉动的次数，绝对不可能超过八倍对数 T 除以 Delta a 平方！看右图，一旦置信宽帽跌破红线，次优臂彻底出局。",
            "置信半径跌破次优红线，次优臂彻底封印",
        ),
        (
            "哪怕把置信区间偶然失守的极小概率全加起来，巴塞尔级数求和也不过三分之派平方这个小常数。这就完整证出了奥尔的有限时间对数遗憾界！",
            "补上极小越界尾项，有限时间对数界证毕",
        ),
    ],
    "thompson_sampling": [
        (
            "看完了频率派乐观大师 U C B 一，我们请回一九三三年的贝叶斯鼻祖：汤普森采样。它连置信公式都不需要硬算，优雅得像一场概率之舞！",
            "请回 1933 鼻祖：汤普森采样的贝叶斯之舞",
        ),
        (
            "给每台机器的未知胜率套上最朴素的均匀先验 Beta 一一。每拉一次，赢了给 alpha 加一，输了给 beta 加一，由第二季的共轭定理，后验瞬间闭合更新为 Beta 一加胜次、一加败次。",
            "Beta 共轭更新：胜加 α，败加 β",
        ),
        (
            "下一轮选谁？只需极其轻巧的两步：从每条臂当前的 Beta 后验分布里各自随机抽一个数，谁抽出的数字最大，就拉谁！这短短两行代码，竟精确等价于按“它是冠军的后验概率”抽签。",
            "各抽一个后验样本选最大，精确等价最优概率",
        ),
        (
            "看右图真实演化的四幕轨迹：初期曲线矮胖重叠，抽签天然自带探索；到了第二百轮，真正冠军的薄荷绿山峰高耸收紧，稳稳吸走一百七十一次尝试，两条次优臂被温柔遗忘！二零一二年学界也严格证明了它的对数最优性。",
            "宽峰自带探索，尖峰自然收敛，渐近最优",
        ),
    ],
    "bandit_arena_sim": [
        (
            "纸上推完，直接上五千轮真实竞技场！我们用三台真实有效率百分之六十五、四十五和三十的老虎机，独立重复一百五十场，让五大策略同台对决。",
            "五千轮竞技场：五大策略 150 场同台实测",
        ),
        (
            "红线是传统固定一比一比一分配，累积遗憾直线飙到九百一十六点五！纯贪心冲到一百七十点四，百分之十的 epsilon 贪心依然带着线性斜坡升到一百点九；而 U C B 一弯成优雅对数弧线，以八十五点六稳稳反超！",
            "线性对决对数：UCB1 以 85.6 反超",
        ),
        (
            "但全场最耀眼的还是最底部的薄荷绿线——汤普森采样五千轮总遗憾竟然只有十七点五，把百分之九十八点六的机会精准送给了最优臂！难怪二零一一年雅虎实测一出，整个互联网瞬间沸腾。",
            "汤普森遗憾仅 17.5，最优臂 98.6%",
        ),
    ],
    "ai_llm_routing": [
        (
            "穿越近百年，这套诞生在生物统计论文里的数学，如今正默默运转在互联网与大模型的心脏里。",
            "穿越百年：多臂老虎机驱动现代 AI 心脏",
        ),
        (
            "二零一一年，沙佩尔和李黎鸿在顶级会议发表实证，把用户特征塞进模型升级为上下文老虎机，让沉睡八十年的汤普森采样在新闻推荐和在线广告上一战封神。",
            "2011 上下文老虎机：推荐与广告一战封神",
        ),
        (
            "到了大模型时代，它化身最省钱的在线路由大脑！面对每天海量的简单闲聊和极少数硬核推理，把轻快便宜的八 B 小模型、七十 B 中型模型和昂贵旗舰当成三条手臂，用回答质量减去算力成本做奖励。",
            "大模型在线路由：质量与推理成本实时权衡",
        ),
        (
            "看左图两千条请求的仿真：全走旗舰质量九十四点二但烧光全部算力；上下文汤普森路由器把五成简单题交给八 B、难题精准送进旗舰，质量稳守九十二点零，硬生生省下百分之七十五点五的推理开销！甚至驱动 AlphaGo 和大模型推理树搜索的 U C T 公式，骨子里也是 U C B 一。",
            "省 75.5% 算力，UCT 搜索同源 UCB1",
        ),
    ],
    "clinical_ethics_ecmo": [
        (
            "现在回到生物统计最沉重也最动人的主场：医院病床。把老虎机搬进临床试验，能不能既多救病人，又守住统计学严谨？答案是：它是一把必须精雕细琢的双刃剑！",
            "重返医院病床：自适应试验是把双刃剑",
        ),
        (
            "看左图三百例三臂抗癌试验四百次模拟：传统一比一比一试验检验效能高达九十一点八，但只有一百人用到最优药；如果直接照搬无约束纯汤普森采样，虽然能多救三十多人，对照组却暴跌到只剩二十一人，检验效能直接腰斩到百分之五十五！",
            "无约束汤普森虽多救人，检验效能却腰斩",
        ),
        (
            "一九八五年轰动医学界的新生儿 E C M O 试验就是惨痛教训：采用激进的赢家继续规则，结果十一名婴儿全进新疗法活下来，对照组却只有一人且不幸离世，因对照太少遭到学界激烈质疑。所以现代临床必须加装三道护栏——给对照组留百分之二十保底、严防时间漂移，我们仿真里的约束贝叶斯设计，就能在效能稳守八十六点五的前提下，多让六十一位患者用上最优新药！",
            "ECMO 11:1 警示：加护栏兼顾救人与效能",
        ),
    ],
    "ispy2_platform": [
        (
            "把这套带护栏的贝叶斯自适应引擎，再叠加上精准肿瘤学的分子分型，就诞生了改写抗癌药物研发史的三大主方案设计。",
            "精准肿瘤学新范式：篮式、伞式与平台试验",
        ),
        (
            "同一基因突变、把多种癌症装进一只篮子测同一靶向药，叫篮式试验；同一种癌症、按基因标志物撑开多把伞匹配不同药物，叫伞式试验；而永久运转、共享同一个对照组的流水线，叫自适应平台试验。",
            "篮式跨癌种、伞式分亚型、平台共享对照",
        ),
        (
            "最具代表性的里程碑，就是美国高危乳腺癌的 I SPY 二平台试验。它把患者细分成十种分子亚型，以手术时的病理完全缓解率 p C R 为终点，用贝叶斯响应自适应随机化，实时把新入组患者倾斜给对应亚型里疗效最强的候选新药！",
            "I-SPY 2 乳腺癌平台：十种亚型动态倾斜",
        ),
        (
            "只要某个新药在特定亚型里预测三期成功率跨过百分之八十五红线，立刻提前毕业！二零二零年《美国医学会肿瘤学》报告，帕博利珠单抗仅入组六十九例，就把三阴性乳腺癌缓解率从百分之二十二推高到百分之六十；二零一六年《新英格兰医学杂志》的奈拉替尼，也在对应亚型从三十三飙升到五十六！一九三三年汤普森的火种，跨越近一个世纪，终于点亮了生命前线。",
            "帕博利珠 60% 对比 22%：火种点亮临床",
        ),
    ],
    "season3_finale_takeaway": [
        (
            "回望本集，从一九三三年汤普森的伦理直觉出发，我们推导了累积遗憾、赖与罗宾斯的 K L 下界、霍夫丁催生的 U C B 一对数证明与 Beta 共轭汤普森采样，一路穿越大模型在线路由、推理树搜索，最终落脚在兼顾救人与求真的 I SPY 二抗癌平台。",
            "一张蓝图：从多臂老虎机到抗癌自适应平台",
        ),
        (
            "到这里，第三季《检验、因果与生命科学》七集全部收官！从女士品茶、多重检验、回归、生存分析、自举法、因果推断到今天的自适应试验，我们搭起了生物统计学的完整大厦。下一季，我们将一头扎进《高维宇宙与基础模型》，第一集先去拆解高维空间的反直觉几何！",
            "第三季七集收官，第四季驶向高维基础模型",
        ),
    ],
    "outro": [
        (
            "探索是为了不放过更好的可能，利用是为了不辜负已知的真理。",
            "探索不放过可能，利用不辜负已知的真理",
        ),
        (
            "这里是钟形之外，和小西格玛一起，我们第四季见。",
            "这里是钟形之外，和小 σ 一起，第四季见",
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
            "pause_after": 0.62 if step + 1 == len(cues) else 0.34,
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
