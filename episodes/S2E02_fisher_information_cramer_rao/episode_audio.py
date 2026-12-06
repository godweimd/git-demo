"""Timed narration and soundtrack mixing for S2E02: Fisher Information & Cramér-Rao Bound.

Draft skeleton synced to STORYBOARD.md; run only after storyboard approval:
    python -m episodes.S2E02_fisher_information_cramer_rao.episode_audio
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
            "一九二五年，罗纳德·费雪在剑桥的学报上发表《统计估计理论》，提出了一个当时很新的想法：数据里的信息，也可以用一个数字来量。",
            "1925 年，费雪定义数据中的“信息量”",
        ),
        (
            "二十年后，在加尔各答的印度统计研究所，二十出头的拉奥写了一篇只有十页的论文，证明只要估计是无偏的，它的方差就有一个压不下去的底线。",
            "1945 年，拉奥 10 页论文给出方差下界",
        ),
        (
            "第二年，瑞典的哈拉尔德·克拉默在他的教科书里，用另一条路得到了同样的结论。法国的弗雷歇和达尔穆瓦，也更早摸到过类似的边。",
            "1946 年，克拉默独立得到同一结论",
        ),
        (
            "今天它被叫做克拉默拉奥下界。这一集，我们把这个下界从头推出来。",
            "今天从头推导：Cramér-Rao 下界",
        ),
    ],
    "puzzle": [
        (
            "先看一个小实验。同一个目标：估计分布的中心位置西塔，每次抽五十个样本。",
            "实验：每次抽 50 个样本估计中心 θ",
        ),
        (
            "如果数据是高斯分布，样本均值又准又稳，谁都愿意用。",
            "高斯分布：样本均值又准又稳",
        ),
        (
            "可换成柯西分布，样本均值就失灵了：五十个样本的平均，散得和一个样本没区别。改用中位数，立刻好很多。",
            "柯西分布：均值失灵，中位数稳得多",
        ),
        (
            "那么问题来了：中位数已经是最好的了吗？有没有一个办法，不用把所有估计量一个个试过去，就知道天花板在哪？",
            "不用逐个尝试，如何知道精度天花板？",
        ),
    ],
    "score": [
        (
            "先认识一个主角：得分函数。把对数似然对参数求导，得到的就是它：在参数西塔处，数据在推着西塔往哪个方向走。",
            "得分函数：对数似然对参数 θ 求导",
        ),
        (
            "它有一个干净的性质：在真值处，得分的期望恰好是零。",
            "在参数真值处，得分函数的期望为零",
        ),
        (
            "证明只要三行。得分乘以密度，等于密度本身对西塔求导；积分和求导互换；密度积分永远是一，常数的导数是零。",
            "三行证明：密度积分恒为 1，求导归零",
        ),
        (
            "也就是说，数据平均来看不偏不倚，推向两边的力量刚好抵消。重要的是推力有多大，也就是得分的方差。",
            "平均推力抵消，关键看得分的方差",
        ),
    ],
    "fisher_info": [
        (
            "得分的方差，就是费雪信息，记作艾西塔。",
            "得分的方差，就是 Fisher 信息 I(θ)",
        ),
        (
            "它还有第二种写法。对刚才那个期望为零的等式再求一次导，就会得到：得分平方的期望，等于对数似然二阶导数期望的相反数。",
            "等价写法：负对数似然的期望二阶导",
        ),
        (
            "二阶导数是曲率。对数似然曲线在真值处越尖，数据越能分清相邻的两个参数；曲线越平，参数就越难分辨。",
            "曲线越尖，信息越大，参数越易分辨",
        ),
        (
            "高斯分布的均值，信息是方差分之一：噪声越小，曲线越尖。伯努利的成功概率，信息是 p 乘一减 p 分之一，概率在零一附近时最容易看清。",
            "高斯：1/σ²；伯努利：1/[p(1-p)]",
        ),
        (
            "样本之间独立，对数似然相加，信息也相加。所以恩个样本，信息就是恩乘以艾西塔。",
            "n 个独立样本，Fisher 信息直接相加",
        ),
    ],
    "cr_proof": [
        (
            "现在可以推下界了。设提是任意一个无偏估计量，大爱斯是恩个样本的总得分。",
            "设 T 为无偏估计，S 为总得分函数",
        ),
        (
            "第一步，无偏性说的是提的期望恒等于西塔。两边对西塔求导，右边是一，左边就是提乘以大爱斯的期望。",
            "第一步：无偏性两边求导，得 E[TS] = 1",
        ),
        (
            "第二步，大爱斯的均值是零，所以提和大爱斯的协方差，恰好是一。",
            "第二步：E[S]=0，故 Cov(T,S)=1",
        ),
        (
            "第三步，柯西施瓦茨：协方差的平方，不超过两个方差的乘积。大爱斯的方差是恩乘以艾，于是提的方差，至少是恩艾分之一。",
            "第三步：柯西-施瓦茨得 Var ≥ 1/(nI)",
        ),
        (
            "几何上看，提减西塔和大爱斯是两个向量，内积被无偏性钉在一的位置。两个向量越对齐，提的长度能压得越短，但无论怎样都压不到下界以下。",
            "几何直觉：两向量内积为 1，长度有下限",
        ),
    ],
    "sharp_or_not": [
        (
            "下界够不够紧？看柯西施瓦茨什么时候取等号：当提减西塔正好是得分的倍数。",
            "取等条件：T - θ 是得分函数的线性倍",
        ),
        (
            "高斯分布的样本均值、伯努利的样本比例都是这样。模拟一次，方差和下界几乎一模一样。",
            "高斯均值与伯努利比例：刚好压在下界上",
        ),
        (
            "再回到柯西分布。它的信息是二伽马平方分之一，五十个样本的下界是零点零四。中位数跑出零点零五二，大约是下界的七成七；最大似然估计跑出零点零四三，已经逼近天花板。",
            "柯西下界 0.04，MLE 达 0.043",
        ),
        (
            "不过别把下界当成万能的。它的证明用到了积分和求导可以互换，这要求样本的取值范围不随参数变化。",
            "注意前提：支撑集不能随参数 θ 变化",
        ),
        (
            "反例就在零到西塔的均匀分布：一个无偏估计的方差只有西塔平方除以恩乘恩加二，比公式给出的下界小了一个数量级。公式没有错，是前提不成立。",
            "反例 Uniform(0,θ)：前提不成立",
        ),
    ],
    "multi_geometry": [
        (
            "真实模型往往不止一个参数。这时费雪信息变成一个矩阵，下界也变成矩阵不等式：协方差矩阵至少是信息矩阵的逆再除以恩。",
            "多参数：协方差下界为信息矩阵逆除以 n",
        ),
        (
            "以高斯分布的均值和标准差为例，信息矩阵是对角的，两个参数的估计误差画成一个椭圆，信息大的方向椭圆窄，信息小的方向椭圆长。",
            "置信椭圆：信息越大，误差方向越窄",
        ),
        (
            "更进一步，把参数挪动一小步德尔塔，两个分布之间的 KL 散度，可以写成对数密度之差的期望。",
            "参数微移 δ：KL 散度是对数密度差的期望",
        ),
        (
            "做二阶泰勒展开：一阶项正好是得分函数的期望，前面证明过等于零；二阶项里负的期望海森矩阵，正好就是费雪信息矩阵。",
            "二阶泰勒展开：一阶归零，二阶正是 I(θ)",
        ),
        (
            "于是 KL 散度局部就等于二分之一德尔塔转置乘以信息矩阵再乘以德尔塔。参数空间里的每一步并不一样长，真正的尺子是信息矩阵。",
            "KL 局部二次型由信息矩阵 I(θ) 度量",
        ),
        (
            "记住这把尺，下面它要出现在大模型的训练里。",
            "记住这把尺，接下来看大模型训练",
        ),
    ],
    "natural_gradient": [
        (
            "先看大模型的训练。普通梯度下降默认参数空间是平的，每个方向的一步都一样长。可我们刚才看到，参数空间的真实尺子是费雪信息。",
            "普通梯度下降把参数空间当成平的",
        ),
        (
            "拿高斯拟合举例：标准差越小，对均值的梯度越陡，同一个学习率就容易来回震荡。",
            "标准差变小时，普通梯度容易来回震荡",
        ),
        (
            "一九九八年，日本的甘利俊一提出自然梯度：把梯度先乘上费雪信息矩阵的逆。含义是，在分布变化量固定的小球里，找下降最快的方向。",
            "1998 年自然梯度：用 I 的逆校准方向",
        ),
        (
            "对均值而言，这一乘刚好把西格玛平方消掉，步子和标准差无关。同样的目标，换一把尺，路就直了。",
            "乘上信息矩阵的逆消去 σ²，步子校准",
        ),
        (
            "他还证明：在线自然梯度学习是费雪有效的，也就是它渐近地达到我们刚推出的克拉默拉奥下界。",
            "在线自然梯度渐近达到 Cramér-Rao 下界",
        ),
    ],
    "kfac_ewc": [
        (
            "想直接用自然梯度训练大模型，有个现实障碍：信息矩阵的边长是参数个数，几十亿参数的矩阵，既放不下，也求不了逆。",
            "难点：参数量太大，信息矩阵难以求逆",
        ),
        (
            "二零一五年，马滕斯和格罗斯提出 K-FAC：把每一层的信息矩阵，近似成两个小矩阵的克罗内克积。大矩阵拆成小矩阵，求逆就变得可行。",
            "2015 K-FAC：克罗内克积拆解层内信息矩阵",
        ),
        (
            "费雪信息的另一个用法，是对付灾难性遗忘。模型学完任务 A 再学任务 B，容易把 A 忘光。",
            "持续学习难题：学新任务忘掉旧任务",
        ),
        (
            "二零一七年，DeepMind 团队提出弹性权重巩固。做法很直接：学完 A 以后，用费雪信息衡量每个权重对 A 有多重要，信息大的，就像被弹簧拴住，学习 B 时几乎不动；信息小的，可以放心改。",
            "2017 EWC：用信息给关键权重加弹簧",
        ),
        (
            "同一个费雪信息：一边告诉我们该怎么走，一边告诉我们该保护谁。",
            "同一个 I(θ)：决定怎么走，也决定保护谁",
        ),
    ],
    "pk_design": [
        (
            "最后回到药物研发。新药进入人体以后，浓度怎么随时间衰减，决定了剂量怎么定。我们要从几次抽血里，估出两个数：分布容积和消除速率。",
            "药代动力学：从几次抽血估分布容积与消除率",
        ),
        (
            "每抽一次血，就给费雪信息矩阵加一块。问题变成：时间点怎么选，才能让这个矩阵最大？",
            "每次抽血累加信息：何时抽血信息最大？",
        ),
        (
            "取行列式作为目标，叫 D 最优设计。用最简单的单室模型，两次采血，这个行列式只和两个时间点有关。推到最后，答案很干净：一次抽在刚给药，另一次抽在一个特征时间 k 分之一，大约是一点四四个半衰期。",
            "D-最优：0 时与 1/k（1.44 半衰期）",
        ),
        (
            "看模拟结果。同样只抽两次血，两点放在零和八点六六小时，消除速率的误差最小；换成两小时和四小时，误差大约是三倍；放在零点五和一小时，大约是九倍；放在二十四和四十八小时，大约是三十二倍。",
            "同抽两针：选错时刻，误差放大 3 到 32 倍",
        ),
        (
            "同样的病人，同样的两针，差别只是挑了哪两个时刻。真实药物模型更复杂，要先用先验参数再逐步修正，但思路没变：先算信息，再去采样。",
            "先算 Fisher 信息，再定临床采样时刻",
        ),
    ],
    "takeaway": [
        (
            "把这一集放在一起看。同一个费雪信息，回答了三个问题：估计最多能多准；训练时该怎么走；做实验时该把样本放在哪里。",
            "一个 I(θ)：精度上限、优化尺度、实验设计",
        ),
        (
            "它也提醒我们条件的重要：下界只对无偏估计成立，要求支撑集不随参数变化。知道天花板在哪，也要知道这个天花板在哪些房间里存在。",
            "知其天花板，更要看清前提条件",
        ),
    ],
    "outro": [
        (
            "信息决定精度的上限，也决定下一步该往哪里走。",
            "信息决定精度上限，也决定下一步往哪走",
        ),
        (
            "下一集，我们换一个角度，从贝叶斯定理出发，看先验怎样变成正则化。这里是钟形之外，我是小西格。",
            "钟形之外 · 第二季第二集",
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
