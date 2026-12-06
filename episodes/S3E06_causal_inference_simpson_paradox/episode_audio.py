"""Timed narration and soundtrack mixing for S3E06: Causal Inference & Simpson's Paradox.

Usage (from repository root):
    python -m episodes.S3E06_causal_inference_simpson_paradox.episode_audio --check-only
    python -m episodes.S3E06_causal_inference_simpson_paradox.episode_audio
"""

import argparse
import json
from pathlib import Path

import cinekit as ck

HERE = Path(__file__).resolve().parent
WORK = HERE / "work" / "episode"

# Each tuple is (tts_spoken_text, on_screen_subtitle <= 24 chars)
SCENES = {
    "smoking_debate": [
        (
            "一九五零年，英国流行病学家多尔和希尔在《英国医学杂志》发表重磅研究，随后又追踪数万名英国医生：重度吸烟者的肺癌风险，竟是不吸烟者的九倍以上！",
            "1950 多尔与希尔：吸烟者肺癌风险高 9 倍",
        ),
        (
            "可就在医学界准备一锤定音时，现代统计学教父罗纳德·费雪却泼了一盆冷水：相关绝不等于因果！他反问，会不会存在某种共同基因，既让人嗜烟如命，又让人更容易得肺癌？",
            "1957 费雪质疑：会不会是共同基因混杂？",
        ),
        (
            "一九五九年，统计学家康菲尔德等人用一条简洁的不等式给出绝杀回应：想靠一个未知基因解释九倍的肺癌风险，这个基因在吸烟者里的比例，以及它本身的致癌倍数，必须同时超过九倍！",
            "1959 康菲尔德不等式：混杂强度须超 9 倍",
        ),
        (
            "从一九二三年奈曼的潜在结果，到一九五七年费雪的混杂之辩，再到朱迪亚·珀尔的因果图与干预演算，今天我们零跳步推完因果推断的核心数学。",
            "奈曼、费雪与珀尔：百年因果推断三座里程碑",
        ),
    ],
    "simpson_kidney": [
        (
            "在动手推导前，先看一个让无数人直觉崩塌的真实医学悖论。一九八六年《英国医学杂志》报道了七百例肾结石手术数据，对比传统开放手术和微创经皮取石术。",
            "1986 BMJ 肾结石数据：700 例真实手术",
        ),
        (
            "把所有患者合在一起算总账：传统开放手术成功率百分之七十八点零，微创取石术高达百分之八十二点六——微创看起来稳赢四点六个百分点！",
            "合并总账：微创 82.6% 胜过开放 78.0%",
        ),
        (
            "可一旦按结石大小拆成两组，诡异的事情发生了：小结石里开放手术九十三点一赢过八十六点七；大结石里开放手术七十三点零还是赢过六十八点八！两组全赢，合并反而输了！",
            "辛普森反转：大小结石开放全赢，合并却反输",
        ),
        (
            "秘密藏在右侧的权重杠杆里：医生把七成五的重病大结石交给开放手术，却把七成七的轻病小结石交给微创。究竟该信合并还是信分层？只看数据分布本身，永远给不出答案！",
            "重病全给了开放手术：单靠数据解不开悖论",
        ),
    ],
    "causal_ladder": [
        (
            "为什么单靠数据算不出谁更有效？图灵奖得主朱迪亚·珀尔把人类对世界的认知画成三层阶梯，叫做因果阶梯。",
            "朱迪亚·珀尔因果三阶梯：关联、干预、反事实",
        ),
        (
            "第一层叫做关联，写作条件概率 P Y 给定 X。它回答的是“看到什么会联想到什么”——比如看到气压计指针下跌就预感暴风雨，经典统计学和绝大多数预测模型都住在这一层。",
            "第一层关联 P(Y|X)：纯粹的“看到”与预测",
        ),
        (
            "第二层叫做干预，写作 P Y 给定 do X。它回答“如果我强行动手改掉 X 会怎样”——强行用手拨动气压计指针，绝不会召来暴风雨！看到 X 和动手干预 X，是截然不同的分布。",
            "第二层干预 P(Y|do(X))：动手改变世界",
        ),
        (
            "最高层叫做反事实，追问“已经吃完药病好了，假如当初没吃药还会好吗”。珀尔指出一条冷酷铁律：第一层数据再大，不引入因果结构假设，也永远跨不上第二层！",
            "第三层反事实：无因果假设，永远跨不上二楼",
        ),
    ],
    "dag_structures": [
        (
            "那怎么用数学语言写下因果结构？答案是有向无环图 D A G。无论现实网络多庞大，拆到最底层，全由三种三节点原子结构拼成。",
            "因果图 DAG 拆解：链、叉、碰撞三大原子结构",
        ),
        (
            "第一种是链结构，X 指向中介 M 再指向 Y。不控制 M 时因果信号畅通无阻；一旦错误地把中介变量 M 放进回归控制，就会把 X 传给 Y 的真实因果效应活活掐断！",
            "链结构（中介）：控住 M 会掐断真实因果链",
        ),
        (
            "第二种是叉结构，混杂因子 Z 同时指向 X 和 Y，比如结石大小同时决定手术方式和成功率。不控制 Z 时后门大开，制造虚假相关；按 Z 分层控制，才能把后门彻底堵死。",
            "叉结构（混杂）：控住 Z 才能堵死后门路径",
        ),
        (
            "第三种最反直觉，叫碰撞结构：X 和 Y 共同指向结果 C。它天生是堵死的，可一旦你在数据里控制了 C，反而会凭空打开虚假相关！所以把所有变量统统丢进回归，错得离谱！",
            "碰撞结构：控住碰撞因子 C 反而造出假相关",
        ),
    ],
    "backdoor_derivation": [
        (
            "现在到了本集第一个数学高潮：我们手头只有观察数据，怎样把看不见的干预分布 P Y 给定 do X，严密算成可以查表的普通概率？",
            "核心推导：如何从观察数据算出干预分布？",
        ),
        (
            "在因果图里，施加干预 do X 等于 x，等价于做一场干净的图手术：拿起一把金色剪刀，把所有指向 X 的入边全部剪断！这样医生就不再按结石大小挑手术，所有混杂后门瞬间断开。",
            "图手术：do(X) 就是剪断所有指向 X 的箭头",
        ),
        (
            "在剪断后的新图里按 Z 做全概率展开。因为剪刀没动 Z 的生成机制，Z 的分布保持不变；给定 Z 和 X 后 Y 的响应机制也不变，立刻得到著名的后门调整公式：按全人群的 Z 比例重新加权！",
            "后门调整公式：按全人群 Z 分布重新加权",
        ),
        (
            "把肾结石数据直接代进去：全人群小结石占百分之五十一，大结石占百分之四十九。调整后开放手术真实胜率百分之八十三点三，微创百分之七十七点九——开放手术净赢五点四个百分点，悖论瞬间化解！",
            "回算肾结石：开放 83.3% > 77.9%",
        ),
    ],
    "cornfield_sensitivity": [
        (
            "等等，后门调整有一个前提：混杂因子 Z 必须被我们观测到。如果像费雪质疑吸烟那样，怀疑存在一个压根没测到的未知基因 U，后门堵不上怎么办？",
            "如果混杂因子 U 根本没测到，后门堵不上？",
        ),
        (
            "这就是一九五九年康菲尔德不等式的神来之笔。假设吸烟本身完全不致癌，纯粹靠未知基因 U 造出观测相对风险 R R。把分子分母按 U 展开，两行不等式立刻锁死：混杂与吸烟的关联倍数，以及混杂自身的致癌倍数，都必须大于等于观测到的 R R！",
            "康菲尔德两行证明：两个关联倍数都须超 RR",
        ),
        (
            "画成右图的灵敏度禁区曲线一目了然：面对高达九倍的肺癌相对风险，未知基因必须在两个方向同时跨过九倍高墙，现代的 E 值联合下界更是高达十七点四九。反观只有两倍的微弱关联，它的 E 值仅三点四一，才最容易被隐秘混杂击穿。",
            "RR=9 需 E 值 17.49，击碎基因混杂说",
        ),
    ],
    "potential_outcomes": [
        (
            "除了珀尔的因果图，统计学里还有另一套并驾齐驱的语言：一九二三年奈曼提出、一九七四年鲁宾系统化的潜在结果框架。",
            "第二套语言：奈曼与鲁宾的潜在结果框架",
        ),
        (
            "它设想每位患者都有两个平行宇宙：吃药时的结果 Y 一，和不吃药时的结果 Y 零，两者的差才是他的个体因果效应。可现实宇宙里，你永远只能看见其中一列，另一列永久打上问号——这就是因果推断的基本难题。",
            "反事实基本难题：每人永远只能观测一个宇宙",
        ),
        (
            "如果强行把吃药组和未吃药组的观察均值相减，做一次加减同一项的恒等拆解，真相立刻现形：观察差值等于真实处理效应，再加上一项选择偏误——也就是两组人哪怕都不吃药时原本就存在的健康鸿沟！",
            "观察组差 = 真实处理效应 + 选择偏误",
        ),
        (
            "这正是随机对照试验成为医学金标准的终极原因：抛硬币随机分组，强行让潜在结果独立于分组分配，选择偏误项精准归零！两组的观察均值差，瞬间无偏锁定平均因果效应 A T E。",
            "随机化让选择偏误精确归零，直取真实 ATE",
        ),
    ],
    "ai_spurious_ood": [
        (
            "穿越百年，为什么今天最顶尖的深度学习和大语言模型，依然会在因果推理和分布外场景里频频翻车？",
            "穿越百年：AI 与大模型为何会在因果上翻车？",
        ),
        (
            "看二零一八年计算机视觉顶会 E C C V 的经典实验：训练集里牛几乎都在绿草地上，骆驼几乎都在黄沙漠里。模型走捷径死记背景颜色，在我们两千样本仿真里，域内准确率飙到百分之九十五点九，可一旦把牛搬到海滩上，准确率直接断崖暴跌到百分之五十点八！",
            "海滩上的牛：ERM 域外跌至 50.8%",
        ),
        (
            "大语言模型面对的是同一个根源：海量文本上的下一个词预测，本质上仍停留在因果阶梯第一层的统计关联。只要把经典物理或逻辑题改写成反事实设定，模型常常嘴上推理、心里却滑回语料里的共现捷径。",
            "LLM 预训练停在关联层，反事实改写易露馅",
        ),
        (
            "如何破局？左图绿色柱子已经给出答案：只依赖不变因果特征的分类器，域外依然稳守百分之九十一点六！前沿研究正用不变风险最小化和工具代码仿真器，给大模型装上真正能做 do X 干预的外部引擎。",
            "破局之路：因果不变表征与工具干预引擎",
        ),
    ],
    "propensity_score_theory": [
        (
            "回到生物统计最硬核的真实世界医疗数据现场。很多时候伦理不允许我们随机分组——你不能随机逼人吸烟，也不能随机剥夺危重病人的抢救措施。面对成百上千个混杂变量，分层早就维度爆炸了，怎么办？",
            "真实世界医疗数据 RWD：高维混杂怎么对齐？",
        ),
        (
            "一九八三年，罗森鲍姆和鲁宾证明了一项里程碑式的平衡定理：把患者年龄、血压、合并症等几十个协变量 Z，用逻辑回归压缩成一个零到一之间的标量——接受治疗的条件概率，叫做倾向性评分 e Z。",
            "1983 倾向性评分 e(Z)：高维混杂压成一维",
        ),
        (
            "奇迹在于，只要在全部高维协变量 Z 下没有未观测混杂，那么仅仅对齐一维的倾向性评分 e Z，用药组和对照组的全部基线分布就会自动拉平！就像在一堆真实病历里，亲手重构出一场伪随机对照试验。",
            "平衡定理：对齐一维 e(Z) 即可拉平高维基线",
        ),
        (
            "看我们两千例真实世界仿真：新药真实能把风险降六分，可因越危重越给药，直接对比错算出正五点五三分，把好药看成毒药！通过倾向性评分精准匹配出五百六十四对后，四项基线差异全线压进零点一安全带，一举还原负五点七二分，逆概率加权同样稳稳命中。",
            "粗比 +5.53 翻转，PSM 还原 -5.72",
        ),
    ],
    "rwd_rhc_clinical": [
        (
            "来看真实医学史上最著名的倾向性评分实战之一。一九九六年《美国医学会杂志》发表的重症监护研究，追踪美国五大教学医院五千七百三十五名危重患者，检验临床用了二十年的右心导管插入术到底能不能救命。",
            "1996 JAMA：5735 例右心导管研究",
        ),
        (
            "重症科医生通常专挑最危重的病人插管，存在极强的适应症混杂。研究团队构建多变量倾向性评分，硬是从五千多人里精准配出了一千零八对病情基线几乎完全一致的危重患者。",
            "倾向性评分精准匹配 1,008 对同病情危重患者",
        ),
        (
            "结果震惊了整个重症医学界：即便严格对齐基线病情，插管组三十天死亡风险依然显著升高，比值比一点二四，置信区间一点零三到一点四九，直接推动后续多中心随机对照试验重审临床指南！但务必牢记底线：倾向性评分只能平衡已观测变量，永远要配合灵敏度分析防备隐秘混杂。",
            "死亡率 OR 1.24：仍须灵敏度分析防隐秘混杂",
        ),
    ],
    "takeaway": [
        (
            "回望这一集，从费雪的吸烟混杂质疑和肾结石辛普森反转，到珀尔的因果三阶梯、图手术后门调整、康菲尔德不等式与奈曼-鲁宾潜在结果，一路穿越大模型分布外翻车与五千例重症监护倾向性评分实战，因果推断让我们第一次分清了“看到”与“改变”。",
            "因果推断：用数学分清“看到”与“动手改变”",
        ),
        (
            "可如果在抗癌新药临床试验进行到一半时，某个疗法已经显出明显优势，怎样在守住统计严谨的同时，动态把更多危重患者分到更有效的组里？第三季终章，自适应临床试验与多臂老虎机，我们下集见！",
            "季终预告：自适应临床试验与多臂老虎机",
        ),
    ],
    "outro": [
        (
            "数据只会忠实记录世界发生了什么；只有因果，才能告诉我们改变它之后会发生什么。",
            "数据记录已发生，因果告诉我们改变后的世界",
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
