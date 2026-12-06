"""Timed narration and soundtrack mixing for S2E03: Bayes' Theorem, Priors & Regularization.

Run from repository root:
    python -m episodes.S2E03_bayes_prior_regularization.episode_audio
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
            "一七六一年，英国牧师托马斯·贝叶斯去世，在书桌里留下一篇生前没有发表的手稿。历史上并没有确凿的贝叶斯肖像流传下来。",
            "1761 年贝叶斯留遗稿，无确凿存世肖像",
        ),
        (
            "两年后，他的好友理查德·普莱斯整理了这份遗稿，补充了引言与算例，在一七六三年代读给英国皇家学会。",
            "1763 年普莱斯整理遗稿，代读皇家学会",
        ),
        (
            "一七七四年，法国数学家拉普拉斯独立写出了今天通用的贝叶斯公式。一八一四年，他在《概率的哲学随笔》里算了一道名题：人类有记录五千年，约一百八十二万六千二百一十三天太阳照常升起，明天太阳还会升起吗？",
            "1774/1814 拉普拉斯：明天太阳升起吗？",
        ),
        (
            "按相继律公式，赔率是一百八十二万六千二百一十四比一。拉普拉斯立刻补了一句：这只对完全不懂物理的人成立；但背后的数学机制，今天无处不在。",
            "相继律赔率 1,826,214:1，机制沿用至今",
        ),
    ],
    "puzzle": [
        (
            "先看一个直觉冲突。拿一枚普通硬币，连抛三次，结果三次全是正面。",
            "实验：普通硬币连抛三次，全是正面",
        ),
        (
            "如果只按最大似然估计，正面概率应该估成百分之百，意思是反面永远不可能出现。",
            "最大似然估出 100%，断定反面概率为零",
        ),
        (
            "你显然不会这么想。因为在你动手抛之前，脑子里就已经带着硬币大概率接近均匀的先验判断。",
            "直觉自带先验：硬币大概率接近均匀",
        ),
        (
            "换成有几百万参数的神经网络，只要样本有限，单靠最大似然一样会把偶然当成必然。怎么把克制的直觉写进数学？答案就是贝叶斯定理。",
            "如何把克制的先验写进数学？看贝叶斯定理",
        ),
    ],
    "bayes_rule": [
        (
            "贝叶斯定理的推导其实只要一行。把参数西塔和数据 D 的联合概率拆成两种写法，两边除以数据的边际概率，就得到后验公式。",
            "一行联合概率乘法，推出贝叶斯定理",
        ),
        (
            "去掉和参数无关的分母，最核心的关系只有一句：后验正比于似然乘以先验。",
            "核心关系：后验正比于似然乘以先验",
        ),
        (
            "回到刚才的硬币。如果先验是一条从零到一的均匀直线，连看三次正面后，后验均值是五分之四，也就是零点八，而不是盲目的百分百，这正是拉普拉斯相继律。",
            "均匀先验看 3 次正面：后验均值 0.80",
        ),
        (
            "当样本量从三次涨到十次、五十次、两百次，后验曲线越来越窄、越来越稳，先验慢慢退居幕后，让数据接管主角。",
            "样本增多：后验收窄，数据接管主角",
        ),
    ],
    "map_bridge": [
        (
            "如果我们想从整个后验分布里挑出一个最可能的点，这就是最大后验估计，简称 MAP。",
            "取后验分布最高点：最大后验估计 MAP",
        ),
        (
            "因为分母和权重无关，最大化后验等价于最大化似然乘以先验。两边取负对数，乘法变成加法，求最大变成求最小。",
            "两边取负对数：乘法变加法，最大变最小",
        ),
        (
            "仔细看得到的两项：前一项负对数似然，就是机器学习里的拟合损失；后一项负对数先验，长成了正则化惩罚项。",
            "负对数似然是损失，负对数先验是正则项",
        ),
        (
            "这就是那座最关键的桥：给损失函数加正则项，本质上是在给模型权重设定一个先验分布。",
            "加正则化项，等价于给权重设定先验分布",
        ),
    ],
    "l2_gaussian": [
        (
            "先放一个高斯先验：我们相信大多数权重都离零不远，服从均值为零、方差为陶平方的正态分布。",
            "给权重放高斯先验：w ~ N(0, τ²)",
        ),
        (
            "把高斯似然和高斯先验一起代进负对数公式，指数掉下来，立刻得到两项平方和。",
            "代入负对数后验，指数落成两项平方和",
        ),
        (
            "两边同乘两倍噪声方差，这就是岭回归和深度学习里最常见的 L2 正则化，也叫权重衰减。",
            "同乘 2σ²：正是岭回归与 L2 权重衰减",
        ),
        (
            "正则系数拉姆达恰好等于噪声方差除以先验方差：数据越吵，或者你越坚信权重该小，拉向原点的力量就越强。从几何上看，椭圆和圆球相切，权重会被整体收小，但很少直接归零。",
            "λ = σ²/τ²：圆球相切，整体收缩难归零",
        ),
    ],
    "l1_laplace": [
        (
            "如果把先验换成拉普拉斯分布，它在零点处有一个尖峰，两边尾巴更厚。",
            "换成拉普拉斯先验：零点尖峰、双尾更厚",
        ),
        (
            "取负对数以后，平方立刻变成绝对值，得到的就是 L1 正则化，也就是统计学里的 Lasso，系数拉姆达等于两倍噪声方差除以尺度参数 b。",
            "取负对数变绝对值：Lasso 与 L1 正则化",
        ),
        (
            "为什么 L1 能自动筛选特征？看几何形状：L2 的边界是光滑的圆，L1 的边界是带尖角的菱形。损失等高线往外扩张时，很容易先撞在坐标轴的尖角上，直接把多余权重压成精确的零。",
            "几何对决：菱形尖角落在坐标轴，权重归零",
        ),
        (
            "用二十个特征、其中只有三个真信号的真实模拟来检验：岭回归虽然把误差从一点八一压到一点三六，但二十个权重全非零；Lasso 把十七个噪声里的十五个直接归零，误差降到零点六八。",
            "真实模拟：Lasso 将 15/17 噪声归零",
        ),
    ],
    "bnn_lora": [
        (
            "不过，最大后验估计还有一个遗憾：它只挑了一个最高点，把后验分布到底有多宽给丢掉了。",
            "MAP 的遗憾：只取峰值，丢掉分布宽度",
        ),
        (
            "面对没见过的新样本，普通点估计网络依然会给出盲目自信的答案。贝叶斯神经网络的做法是：不再给每个权重学一个死数字，而是学一整个概率分布。",
            "贝叶斯神经网络：为权重学习概率分布",
        ),
        (
            "看这组真实计算的一维贝叶斯回归：有训练数据的地方，采出的曲线紧紧抱在一起，标准差只有零点一七；到了中间缺口和两侧陌生区域，不确定带立刻张开到零点六三，模型会诚实告诉你这里没把握。",
            "离开数据区，不确定带立刻张开近四倍",
        ),
        (
            "到了百亿级大模型，全参数做贝叶斯算不动。二零二四年 ICLR 提出的拉普拉斯 LoRA 给出了轻量化思路：只对微调时的低秩适配器做拉普拉斯高斯近似，几乎不改训练流程，就能明显压低大模型的过度自信。",
            "Laplace-LoRA：低秩近似压低过度自信",
        ),
    ],
    "icl_bayes": [
        (
            "贝叶斯甚至还藏在大模型最神奇的现象里：少样本上下文学习。在提示词里只放几个例子，模型权重一丁点没更新，却能立刻学会一个新任务。",
            "上下文学习：不改权重，看几例就会新任务",
        ),
        (
            "二零二二年，谢桑迈克等人在 ICLR 提出了一个优雅的解释：大语言模型在长文档预训练中，学会了把一段话背后隐藏的主题或规律看作潜在概念西塔。",
            "Xie (2022)：预训练学会推断潜在概念 θ",
        ),
        (
            "当你在提示词里连续给出示例时，模型每读一条，都在暗中更新潜在概念的后验概率：零个例子时四个候选平分秋色，给到三个例子，目标规律的后验就冲上九成四，五个例子几乎完全锁定。",
            "每看一例更新后验：3 例达 94%，5 例锁定",
        ),
        (
            "也就是说，即使不改一个权重，前向推理本身也在悄悄执行隐式的贝叶斯更新。",
            "前向推理本身，即隐式贝叶斯推断",
        ),
    ],
    "cancer_screening": [
        (
            "最后回到生物医药现场。假设某项癌症早筛试剂，灵敏度百分之九十九，特异度也达到百分之九十九。你去体检，结果亮了阳性，你真的得病了吗？",
            "双 99% 癌症早筛阳性，真的患病了吗？",
        ),
        (
            "别急着恐慌，先看先验。如果无症状人群里的基础患病率只有千分之一，我们按一万人展开自然频率树。",
            "先看基率：设人群患病率 0.1%，展开万人树",
        ),
        (
            "真正患病的十个人里，试剂能揪出九点九个真阳性；可剩下九千九百九十名健康人里，百分之一的误报率，会刷出九十九点九个假阳性。",
            "万人树：真阳性 9.9 人，假阳性 99.9 人",
        ),
        (
            "汇总一看，一百一十个阳性里，真患病的只有大约百分之九，超过九成都是虚惊一场。这就是忽略先验的基率谬误。",
            "初筛阳性真患病仅 9.0%，九成是虚惊",
        ),
        (
            "那临床怎么破局？答案是序贯贝叶斯更新。把第一次阳性后的百分之九当成新的先验，再做一次条件独立的影像或活检复核，如果还是阳性，患病概率就会立刻跳到百分之九十点八。精准诊断，从来不是一锤定音，而是让证据一步步更新先验。",
            "独立二检复核：后验由 9.0% 升至 90.8%",
        ),
    ],
    "takeaway": [
        (
            "把整集收束到同一条公式。后验正比于似然乘以先验，它在不同世界里长出了三种模样。",
            "同一条贝叶斯公式，长出三种模样",
        ),
        (
            "取负对数求峰值，它变成机器学习里的 L2 与 L1 正则化；保留整条后验分布，它给神经网络和微调大模型装上了不确定性的仪表盘；放进医院体检科，它提醒我们在低患病率筛查里必须先看基率、再做序贯复核。",
            "正则化、不确定性、临床序贯诊断三位一体",
        ),
        (
            "数据少时先验托底，数据多时证据说话。",
            "数据少时先验托底，数据多时证据说话",
        ),
    ],
    "outro": [
        (
            "先验不是偏见，而是把不确定性写进方程的起点。",
            "先验不是偏见，是把不确定性写进方程",
        ),
        (
            "下一集，我们走进香农熵与 KL 散度，看看信息论怎样给大模型套上对齐的缰绳。这里是钟形之外，我是小西格。",
            "钟形之外 · 第二季第三集",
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
