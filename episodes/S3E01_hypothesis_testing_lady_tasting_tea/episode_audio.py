"""Timed narration and soundtrack mixing for S3E01: Lady Tasting Tea & Hypothesis Testing.

Usage (from repository root):
    python -m episodes.S3E01_hypothesis_testing_lady_tasting_tea.episode_audio --check-only
    python -m episodes.S3E01_hypothesis_testing_lady_tasting_tea.episode_audio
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
            "一九二零年代初，英国罗桑斯特德实验站的午茶桌上，藻类学家缪丽尔·布里斯托尔拒绝了一杯先倒奶的奶茶，坚持自己能尝出是先倒奶还是先倒茶。",
            "1920s 罗桑斯特德午茶：先倒奶还是先倒茶？",
        ),
        (
            "旁边的年轻统计学家罗纳德·费雪觉得荒谬，在场的化学家罗奇笑着提议：不如现在就测一测。一场改写现代科学规则的实验就此诞生。",
            "费雪当场设计盲测，现代假设检验由此启程",
        ),
        (
            "但仅仅几年后，波兰数学家耶日·奈曼与埃贡·皮尔逊提出了一套针锋相对的决策理论，与费雪展开了持续半个世纪的激烈论战。",
            "1933 年奈曼-皮尔逊提出决策论，百年论战爆发",
        ),
        (
            "今天，我们从这八杯奶茶出发，零跳步推导假设检验的核心公式，再看它如何守住 A I 在线 A B 测试与新药临床试验的生死红线。",
            "从八杯奶茶到 AI 实验与 FDA 新药红线",
        ),
    ],
    "tea_combinatorics": [
        (
            "费雪在一九三五年《实验设计》中写下标准方案：准备八杯奶茶，四杯先倒奶、四杯先倒茶，随机打乱顺序，请女士挑出其中四杯。",
            "8 杯茶：4 杯先倒奶、4 杯先倒茶，随机排布",
        ),
        (
            "先立一条最严苛的基准线，叫做零假设 H 零：假定女士其实完全尝不出来，只是在闭着眼睛瞎猜。",
            "零假设 H0：女士没有分辨力，纯属随机瞎猜",
        ),
        (
            "从八杯里任选四杯，共有八选四等于七十种等可能组合。如果只猜对三杯，纯靠运气碰上三杯或以上的概率高达七十分之十七，约百分之二十四点三。",
            "70 种组合：猜对 3 杯及以上占 24.3%",
        ),
        (
            "唯有八杯全部猜对，纯属瞎蒙的概率才会降到七十分之一，约百分之一点四三，低于百分之五的显著性门槛。这就是费雪精确检验的原型。",
            "唯有全对 p = 1.43% < 5%，拒绝瞎猜",
        ),
    ],
    "pvalue_trap": [
        (
            "一九二五年，费雪把这套逻辑推广成著名的 p 值：先假定零假设 H 零成立，再去算出现当前样本、甚至更极端样本的尾部面积。",
            "p 值定义：若 H0 为真，出现更极端数据的概率",
        ),
        (
            "但它也是整个科学界被误解最深的数字。无数论文把它念成“零假设为真的概率”，甚至念成“实验结果纯属运气的概率”。",
            "致命误解：把 p 值当成“H0 为真的概率”",
        ),
        (
            "条件概率绝不能随便颠倒：p 值是已知 H 零为真时数据有多极端，而 H 零为真的概率是反过来的后验概率，还取决于先验有多靠谱。",
            "P(数据|H0) ≠ P(H0|数据)，不可颠倒",
        ),
        (
            "更关键的是，在费雪心里，零点零五只是随手划的参考刻度，p 值是一把连续的证据标尺，而不是非黑即白的真理断头台。",
            "费雪眼里 p 值是连续证据，而非真理断头台",
        ),
    ],
    "two_errors": [
        (
            "一九二八到一九三三年，耶日·奈曼与埃贡·皮尔逊提出尖锐反问：如果只盯着零假设 H 零，连要抓什么真实效应都没写出来，怎么判断检验好不好用？",
            "奈曼-皮尔逊反问：没有备择假设 H1 如何评优？",
        ),
        (
            "他们引入明确的备择假设 H 一，把决策失误一分为二：第一类错误阿尔法是误把噪声当发现的假阳性；第二类错误贝塔是放跑真效应的假阴性。",
            "两类错误：α 是假阳性误报，β 是假阴性漏检",
        ),
        (
            "在双钟形分布图上，右侧竖线是拒绝门槛 c。蓝色 H 零越过门槛的红尾巴是阿尔法，金色 H 一落在门槛左边的暗面积是贝塔，右边绿面积就是检验效能一减贝塔。",
            "门槛 c 切出三块面积：α、β 与效能",
        ),
        (
            "样本量固定时，阿尔法和贝塔就像跷跷板两头：你把门槛往右推以压低假阳性，漏检率贝塔就会立刻飙升，检验效能随之缩水。",
            "样本量固定时，门槛移动引发 α 与 β 跷跷板",
        ),
    ],
    "np_lemma": [
        (
            "既然两类错误无法同时归零，奈曼和皮尔逊定下黄金准则：先锁死第一类错误上限阿尔法，再在所有合法拒绝域 R 里，挑出检验效能最大的那一个。",
            "黄金准则：锁死 α 上限，最大化效能 1 - β",
        ),
        (
            "一九三三年，他们证明了统计学最硬核的基石之一，奈曼-皮尔逊引理：最优拒绝域 R 星，必须由似然比 f 一除以 f 零大于 k 来划定。",
            "1933 奈曼-皮尔逊引理：似然比检验效能最高",
        ),
        (
            "证明只需四行，一步不跳。任取另一个合法拒绝域 R，对比 R 星和 R 的效能差，先消掉两者重叠的交集，只剩独属 R 星与独属 R 两块差集。",
            "效能差拆解：消去交集，仅留两块对称差集",
        ),
        (
            "在 R 星独有区域里 f 一大于 k 倍 f 零，在 R 独有区域里 f 一小于等于 k 倍 f 零；代入不等号再补回交集，右侧恰好化为 k 乘以两者的假阳性之差。",
            "代入似然比不等式，化为 k(α* - α)",
        ),
        (
            "因为 R 星用满了预算阿尔法而 R 不超过阿尔法，括号非负，效能差恒大于等于零。就像装背包：每花一分假阳性预算，全挑性价比 f 一比 f 零最高的点。",
            "似然比即最优性价比：给定 α，无人能超越 R*",
        ),
    ],
    "sample_size": [
        (
            "怎么打破阿尔法和贝塔的跷跷板，让假阳性和假阴性同时变小？唯一正道就是增大样本量 n，让样本均值分布的标准误按根号 n 迅速收窄。",
            "增大样本量 n：标准误缩窄，α 与 β 同步下降",
        ),
        (
            "推导两组均值的样本量只需两步：两座峰的中心间距德尔塔，必须恰好容得下左侧的 z 阿尔法半倍标准误，加上右侧的 z 贝塔倍标准误。",
            "间距条件：δ = (z_α/2+z_β)·SE",
        ),
        (
            "移项平方立刻得到每组所需样本量：n 等于两倍括号平方乘以方差，再除以效应量德尔塔的平方。注意，分母上是德尔塔的平方！",
            "样本量 n ∝ σ²/δ²，与效应平方反比",
        ),
        (
            "代入双侧百分之五与八成效能，分子系数约等于十五点七、口算取十六。想检测小一半的效应，样本量立刻翻四倍，从每组六十三人暴涨到二百五十二人。",
            "n ≈ 16/d²：效应减半，样本量翻四倍",
        ),
    ],
    "century_debate": [
        (
            "理解了这套推导，就看懂了百年论战的实质：费雪做的是探索性科学推断，只用 p 值衡量单次实验里反对零假设的证据强弱。",
            "费雪学派：重在用连续 p 值评估单次科学证据",
        ),
        (
            "而奈曼和皮尔逊做的是长期行为决策：开测前锁死阿尔法、贝塔与样本量，只保证重复做一万次实验时，长期犯错频率不超标。",
            "奈曼-皮尔逊学派：事前定规则，控长期错误率",
        ),
        (
            "费雪曾嘲讽这套机械判别像工厂质检员，可后来大多数教科书却把两家强行缝在一起：先抄奈曼的零点零五红线，又拿费雪的 p 值到处事后解读。",
            "教科书强行缝合两派，埋下无数误用隐患",
        ),
        (
            "二零一六年，美国统计学会郑重发布声明：绝不要仅凭 p 小于零点零五就宣称发现真理，必须同时报告效应量、置信区间与事前检验效能。",
            "ASA 声明：效应量、置信区间与效能缺一不可",
        ),
    ],
    "ab_testing": [
        (
            "穿越一百年来到今天，大模型提示词改版、推荐排序升级，每次全量上线前都绕不开在线 A B 测试，它的底层正是奈曼-皮尔逊框架。",
            "大模型与推荐上线前的 A/B 测试源自这套框架",
        ),
        (
            "算一笔真实账：假设旧模型点击率百分之五，新模型其实能相对提升百分之四，也就是涨到百分之五点二，绝对提升只有零点二个百分点。",
            "实算：5.0% 升至 5.2%（仅+0.2%）",
        ),
        (
            "代入两比例样本量公式，要在百分之五显著性下保持八成把握抓住它，每组需要十八万九千九百三十八名用户，合计近三十八万人。",
            "80%效能需 189,938/组，共 38 万",
        ),
        (
            "如果急着只跑每组一万用户，检验效能会断崖跌到百分之九点九——超过九成真正更好的 A I 模型，都会因为流量太小而被误判无效直接枪毙。",
            "仅 1 万/组效能跌至 9.9%，九成被杀",
        ),
    ],
    "peeking_disaster": [
        (
            "比样本不足更隐蔽、也更致命的坑，叫做偷看数据 Peeking：实验还没跑满预设流量，团队每天盯仪表盘，一看到 p 小于零点零五就立刻停表宣布胜利。",
            "A/B 测试致命陷阱：边跑边看，一显著就停表",
        ),
        (
            "我们用代码跑了一万次完全没有真实提升的空对照实验，也就是说 A 和 B 其实是同一个模型，任何“显著”都是纯粹的假阳性。",
            "10,000 次空模拟：A 与 B 毫无真实差异",
        ),
        (
            "只在终点看一次，实测假阳性率四点九个百分点，精准贴近百分之五；可只要中途偷看五次，它就飙到百分之十四点三；偷看二十次，冲破四分之一。",
            "偷看 5 次 14.3%，20 次达 25.1%",
        ),
        (
            "如果连续偷看一百次，实测假阳性率竟暴涨到百分之三十七点八！每三个所谓“显著上线”的新策略里，就有一个纯属随机游走碰瓷。",
            "偷看 100 次达 37.8%：5% 防线崩盘",
        ),
    ],
    "sequential_fix": [
        (
            "那工程和临床里确实需要提前止损或早点放量，怎么合法地边看边停？答案是把固定的正负一点九六门槛，换成随样本量动态收口的序贯边界。",
            "合法早停之道：将固定门槛换为动态序贯边界",
        ),
        (
            "临床试验最常用奥布莱恩-弗莱明组序贯边界：早期门槛极严，五次检查首关高达四点五六，把犯错预算留给终点，总假阳性率死锁在百分之四点八七。",
            "组序贯边界早期极严，假阳性锁在 4.87%",
        ),
        (
            "而互联网大厂广泛采用二零一七年 K D D 提出的始终有效检验 m S P R T：用喇叭形包络线包住随机游走，哪怕偷看一百次，实测假阳性也仅百分之二点一五。",
            "mSPRT 边界：百次偷看假阳性仅 2.15%",
        ),
    ],
    "phase3_rct": [
        (
            "回到生物统计最庄严的主场：新药三期随机双盲安慰剂对照试验。一旦放过一颗无效甚至有毒的假药，代价就是成千上万患者的生命。",
            "新药 III 期双盲 RCT：统计红线关乎生命",
        ),
        (
            "以二零二一年发表于《新英格兰医学杂志》的司美格鲁肽 STEP 1 试验为例：一千九百六十一名成人二比一随机双盲分组，六十八周减重负十四点九个百分点，对比安慰剂负二点四。",
            "STEP 1 减重：-14.9% 对 -2.4%",
        ),
        (
            "净效应差负十二点四个百分点，九成五置信区间远离零点且 p 小于千分之一，统计方案全部在揭盲前写死，由独立数据监查委员会按序贯边界守门。",
            "净差 -12.4 百分点，方案在揭盲前严格锁定",
        ),
        (
            "而 F D A 历史上经典的“两项独立确证性试验”铁律更把防线推到极致：两项试验各自守住单侧零点零二五，无效药侥幸过关的联合概率被压到万分之六点二五，约一千六百分之一。",
            "FDA 双试验：0.025²=0.000625",
        ),
    ],
    "takeaway": [
        (
            "回头望去，从罗桑斯特德的八杯奶茶，到似然比最优证明，再到 A I 线上分流与新药三期临床，百年统计学始终在回答同一个问题：如何在随机噪声里守住犯错的底线。",
            "百年一脉：在随机噪声里精确量化并锁死犯错率",
        ),
        (
            "不过，今天我们只检验了一个假设；如果一次同时检验两万个基因、或者给死三文鱼做脑扫描，百分之五的红线又会瞬间崩溃——那是下一集 F D R 的故事。",
            "若同时检验两万基因？下集揭秘多重检验与 FDR",
        ),
    ],
    "outro": [
        (
            "显著性检验不是真理的印章，而是我们在不确定性里给自己定下的犯错上限。",
            "显著性检验不是真理印章，而是犯错上限",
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
