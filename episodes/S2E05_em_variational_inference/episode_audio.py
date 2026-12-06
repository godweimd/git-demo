"""Timed narration and soundtrack mixing for S2E05: EM Algorithm & Variational Inference.

Usage (from repository root):
    python -m episodes.S2E05_em_variational_inference.episode_audio --check-only
    python -m episodes.S2E05_em_variational_inference.episode_audio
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
            "一八九四年，卡尔·皮尔逊拿到一千只那不勒斯岸蟹的测量数据，怀疑里面混着两个不同物种，却因为不知道每只蟹属于哪一群，被迫手解一个九次方程。",
            "1894 年，皮尔逊拆双峰螃蟹，手解九次方程",
        ),
        (
            "十二年后，丹麦电话公司总工程师约汉·詹森写下一条凸函数不等式，当时没人想到，它会成为解开隐变量死结的万能钥匙。",
            "1906 年，詹森写下凸函数不等式埋下钥匙",
        ),
        (
            "直到一九七七年，哈佛的登普斯特、莱尔德和鲁宾把散落在基因、医学与信号处理里的迭代技巧统一命名为 E M 算法，并严格证明它步步上升。",
            "1977 年，三人组统一提出 EM 算法",
        ),
        (
            "从拆解混合群体，到变分自编码器、扩散模型，再到单细胞测序去批次，背后全都是同一个下界方程。今天我们从头把它推出来。",
            "从 EM 到 VAE、扩散与 scVI，从头推导",
        ),
    ],
    "hidden_puzzle": [
        (
            "为什么看不见的变量这么棘手？想象桌上有六十个一维观测点，它们来自两个不同族群，但记录员把每个点的分组标签 z 全抹掉了。",
            "六十个点来自两群，但分组标签 z 全抹掉了",
        ),
        (
            "如果先告诉你每个点是蓝群还是金群，按第二季第一集的最大似然，分别求个样本均值和方差，一秒就能搞定。",
            "若已知标签 z，最大似然一步算出均值方差",
        ),
        (
            "反过来，如果先告诉你两座钟形曲线的位置参数西塔，用贝叶斯定理也能立刻算出每个点属于哪一群的概率。",
            "若已知参数 θ，贝叶斯公式立刻给出归属概率",
        ),
        (
            "麻烦的是，z 和西塔你全都不知道！直接把隐变量求和消掉，会得到对数里面套着求和号，求导后所有参数死死缠在一起，完全没有解析解。",
            "两头未知：log 里面套着求和号，彻底锁死",
        ),
    ],
    "jensen_key": [
        (
            "怎样把对数搬进求和号里面，把锁死的表达式拆开？这就轮到一九零六年的詹森不等式出场了。",
            "怎么把 log 搬进求和号里？请出詹森不等式",
        ),
        (
            "看右边这条自然对数曲线，它永远向上拱起。在曲线上任取两点零点六和三点四，连一条直线弦，整条弦一定稳稳压在曲线下方。",
            "ln u 向上拱起：任意两点连弦都在曲线下方",
        ),
        (
            "按零点四和零点六加权平均，横坐标落在二点二八。曲线上的高是零点八二四，弦上的高只有零点五三零，先平均再取对数，永远不小于先取对数再平均。",
            "先平均取对数 0.824 ≥ 0.530",
        ),
        (
            "推广到任意概率分布 q z，只要把求和写成关于 q 的期望，詹森不等式就允许我们把对数推进求和号里，换来一条永远贴在下方、极好求导的下界。",
            "引入分布 q 写期望，就把 log 推进了求和号",
        ),
    ],
    "elbo_derivation": [
        (
            "现在正式零跳步推导。在边缘似然的求和号里，随便引入一个关于隐变量的辅助分布 q z，分子分母同乘同除，原式一丝未改。",
            "求和号里同乘同除辅助分布 q(z)，原式不变",
        ),
        (
            "套上刚才的詹森不等式，把对数推进求和号，立刻得到边缘似然的一条下界，叫作证据下界，简称 ELBO。",
            "套用詹森不等式，立得证据下界 ELBO(q,θ)",
        ),
        (
            "光知道有下界还不够，它们到底差了多少？把联合概率拆成后验乘以边缘似然，拿原式减去 ELBO，差值刚好化成一个 K L 散度。",
            "联合概率展开作差，精确间隙正是 KL 散度",
        ),
        (
            "于是得到整集最核心的恒等式：对数似然等于 ELBO，加上 q 到真实后验的反向 K L 散度。由上一集的吉布斯不等式，K L 永远大于等于零。",
            "恒等式：log p(x) = ELBO + KL",
        ),
        (
            "看右边柱条：当参数西塔固定，总高锁死。只要把 q 调成真实后验，珊瑚红的 K L 间隙归零，ELBO 就严丝合缝顶上了真实的对数似然。",
            "当 q 等于真实后验，KL 归零，下界紧贴真值",
        ),
    ],
    "em_ascent": [
        (
            "手握这条恒等式，E M 算法的两步走就像爬山一样自然。蓝线是很难直接优化的真实对数似然，我们从初始参数西塔零出发。",
            "蓝线是真实似然，我们从初始参数 θ0 出发",
        ),
        (
            "第一步叫 E 步，固定西塔零，把辅助分布 q 设成当前参数下的真实后验。刚才见过，这会把 K L 间隙清零，让绿色下界在西塔零处紧紧贴住蓝线。",
            "E 步：令 q 等于当前后验，绿色下界紧贴蓝线",
        ),
        (
            "第二步叫 M 步，锁住刚刚算好的 q，只优化参数西塔。因为对数已经在求和号里面，求导变得极简，直接一步跳到绿色下界的最高点西塔一。",
            "M 步：固定 q 优化 θ，一步跳到下界最高点",
        ),
        (
            "看右侧三连不等式：新点上的真实似然不低于下界，下界又高于旧点，而旧点处下界恰好等于真实似然。每走一轮，似然绝不倒退。",
            "三连不等式保证：每一轮迭代，似然绝不倒退",
        ),
        (
            "在新位置上，蓝线与绿线又拉开了新的 K L 间隙。于是再来一轮 E 步贴合、M 步登顶，像垫脚石一样交替把参数推上山峰。",
            "反复 E 步贴合、M 步登顶，交替攀上似然峰顶",
        ),
    ],
    "gmm_em_live": [
        (
            "回到开头的六十个无标签数据点，亲眼看 E M 算法怎么自动破案。第零轮随便猜两个挤在中间的高斯，均值是负零点三五和正零点四五。",
            "回到 60 个无标签点：初始双峰挤在中间",
        ),
        (
            "第一轮 E 步给每个点算软归属概率，右边偏金、左边偏蓝；M 步按这些软权重重新算均值，两座钟形山峰立刻被拉开了。",
            "E 步算软归属、M 步重算中心，双峰立刻分开",
        ),
        (
            "继续迭代到第五轮，归属概率越来越笃定，方差迅速收紧，右边曲线里的对数似然一路单调攀升，从未回落。",
            "迭代至第 5 轮，方差收紧，似然单调攀升",
        ),
        (
            "到第十轮，算法稳稳收敛到负一点八二和正二点零二，对数似然从负一百三十七点九涨到负九十九点七，没解一次九次方程，就把两个隐族群拆得清清楚楚。",
            "第 10 轮收敛：-137.9 → -99.7",
        ),
    ],
    "vi_bridge": [
        (
            "高斯混合的隐变量只有几个离散类别，E 步的精确后验口算就行。但如果隐变量是几百维连续向量，分母上的高维积分根本算不出来怎么办？",
            "高维连续隐变量下，精确后验积分彻底算不出",
        ),
        (
            "九十年代末，尼尔、辛顿和乔丹等人把视角再推进一步：既然算不出精确后验，干脆放弃清零 K L，进入变分推断。",
            "变分推断：放弃精确后验，改用简单分布逼近",
        ),
        (
            "我们在容易计算的函数族里，比如对角高斯族 Q 中，找一个带参数法伊的分布 q 法伊，去最大化同一条 ELBO，这等价于把 q 沿着反向 K L 投影到最接近真实后验的位置。",
            "简单族内最大化 ELBO，等价最小化反向 KL",
        ),
        (
            "再把联合概率拆成似然乘先验，ELBO 立刻露出深度学习里最著名的两项面孔：左边是重构贴合项，右边减去 q 到先验的 K L 正则项。",
            "ELBO 拆成两项：重构贴合减去先验 KL",
        ),
        (
            "一个负责把数据还原得尽量逼真，一个负责把隐空间拉得规整平滑。记住这两项拔河，现代生成模型的大门就此推开。",
            "重构与正则两项拔河，推开现代生成模型大门",
        ),
    ],
    "vae_arch": [
        (
            "二零一三年，金玛和韦林提出变分自编码器 V A E，给变分推断装上了神经网络引擎。",
            "2013 年 VAE：用神经网络做摊销变分推断",
        ),
        (
            "传统变分推断要给每条数据单独优化一个 q，太慢了。V A E 直接训练一个编码器网络，把样本 x 喂进去，一步吐出近似后验的均值 μ 和标准差 σ。",
            "编码器输入 x，直接输出均值 μ 与标准差 σ",
        ),
        (
            "再从这个高斯分布里采出隐向量 z，交给解码器网络还原回样本。整套网络端到端优化的目标函数，一字不差，正是刚才那条两项 ELBO。",
            "解码器由 z 还原 x，目标正是两项 ELBO",
        ),
        (
            "看下方隐空间：若只顾重构，样本会挤成互不相干的孤岛；加上 K L 先验惩罚，所有点云被柔和地揉进标准正态圆盘，在空白处随便采样也能生成新样本。",
            "KL 惩罚把隐空间揉成连续正态云，支持新生成",
        ),
    ],
    "reparam_trick": [
        (
            "不过 V A E 训练时卡住了一步关键工程难题：从高斯分布里随机采出 z，这个抽签动作本身没法求导，反向传播的梯度在这里彻底断了。",
            "训练卡点：随机采样节点不可导，梯度彻底断路",
        ),
        (
            "金玛和韦林想出一个极巧的改写，叫重参数化技巧：与其从带参数的高斯里抽签，不如先从标准正态抽一份纯噪声 ε。",
            "重参数化技巧：先从标准正态抽纯噪声 ε",
        ),
        (
            "再把 z 写成确定性算式：μ 加上 σ 乘以 ε。随机性被彻底请到了计算图旁路，主干路上只剩加法和乘法，梯度瞬间顺畅流回编码器。",
            "令 z = μ + σ·ε，梯度沿加乘主路回传",
        ),
        (
            "在简单二次目标上做两万次蒙特卡洛验算：相比传统得分函数估计，重参数化把梯度方差从八十三点一直接压到三点九，整整降了二十一倍。",
            "梯度方差 83.1 → 3.9（降 21 倍）",
        ),
    ],
    "diffusion_elbo": [
        (
            "把 V A E 的单步隐变量拉长成一千步，就推开了今天最火的扩散模型大门。这正是本季终章要深挖的主角。",
            "把单步 VAE 拉长成 T 步链，就是扩散模型",
        ),
        (
            "前向过程 q 不需要训练，只是按固定日程往图像里一点点加高斯噪声，直到彻底变成纯雪花；反向过程则由神经网络一步步往回擦噪声。",
            "前向固定加噪成雪花，反向网络一步步去噪",
        ),
        (
            "二零二零年的 D D P M 论文把整条去噪链写进同一条证据下界，展开后刚好拆成 T 个相邻时间步之间的高斯 K L 散度之和。",
            "DDPM 多步 ELBO 化为 T 个高斯 KL",
        ),
        (
            "而两个同方差高斯的 K L 散度，化简到最后就是预测噪声与真实噪声的平方误差。看似玄妙的扩散训练，骨子里依然是在最大化 ELBO。",
            "高斯 KL 化简为预测噪声误差，仍是 ELBO",
        ),
    ],
    "scvi_single_cell": [
        (
            "最后回到生物统计主场。当我们把两家医院测出的单细胞转录组拼在一起，常常会撞上一个噩梦：批次效应。",
            "单细胞跨医院合并测序，常撞上“批次效应”",
        ),
        (
            "看左边的教学模拟：明明只有三种真实细胞，但因为两批实验的试剂和测序深度不同，同一种细胞被硬生生撕成两半，按医院而不是按生物学聚群。",
            "原始空间里，细胞按批次撕裂而非按类型聚群",
        ),
        (
            "二零一八年发表在《自然·方法》的 s c V I 模型，用变分推断给出了漂亮解法。它把每个细胞拆成两个隐变量：纯净的生物状态 z，以及技术测序深度 l。",
            "scVI：把生物状态 z 与测序深度 l 解耦",
        ),
        (
            "解码器重构基因计数时，专门把已知的批次标签 s 喂进去解释技术偏移，再通过最大化 ELBO 端到端训练，迫使隐空间 z 只保留跨批次一致的生物真相。",
            "解码器吸收批次标签 s，逼迫 z 只留生物真相",
        ),
        (
            "看右边校正后的隐空间：两批数据在每个亚群里彻底混匀，生物轮廓系数从零点三五跃升到零点八一，三种细胞亚群清晰浮现。",
            "校正后批次混匀，生物轮廓系数升至 0.81",
        ),
    ],
    "takeaway": [
        (
            "收束整条脉络。隐变量让似然被锁死，詹森不等式和 K L 非负性撬出了证据下界：后验算得出，就用 E M 精确贴合；算不出，就用变分推断和重参数化去逼近。",
            "后验可算用 EM 贴合，难算用变分推断逼近",
        ),
        (
            "从皮尔逊拆解螃蟹，到 V A E、扩散模型与单细胞 s c V I，一百年来改变的是算力与网络，不变的始终是那条步步抬升的 ELBO。",
            "百年演变，不变的始终是步步抬升的 ELBO",
        ),
    ],
    "outro": [
        (
            "看不见隐变量时，抬高下界，就是逼近真相。",
            "看不见隐变量时，抬高下界，就是逼近真相",
        ),
        (
            "下一集，我们从优化下界转向随机采样：走进马尔可夫链与 M C M C，看如何在天文数字的空间里寻宝。这里是钟形之外，我是小西格。",
            "钟形之外 · 第二季第五集",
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
