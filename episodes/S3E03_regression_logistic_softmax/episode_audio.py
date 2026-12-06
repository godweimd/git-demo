"""Timed narration and soundtrack mixing for S3E03: Linear & Logistic Regression to Softmax.

Usage (from repository root):
    python -m episodes.S3E03_regression_logistic_softmax.episode_audio --check-only
    python -m episodes.S3E03_regression_logistic_softmax.episode_audio
"""

import argparse
import json
from pathlib import Path

import cinekit as ck

HERE = Path(__file__).resolve().parent
WORK = HERE / "work" / "episode"

# Each tuple is (tts_spoken_text, on_screen_subtitle <= 24 chars)
SCENES = {
    "galton_hook": [
        (
            "一八八六年，维多利亚时代的英国学者弗朗西斯·高尔顿量了两百零五对父母和他们九百二十八名成年子女的身高，撞上了一个令人困惑的现象。",
            "1886 高尔顿量 928 名子女身高，发现怪事",
        ),
        (
            "个子极高的父母，孩子平均确实偏高，却往往没有父母那么高；极矮父母的孩子，平均反而比父母更高。高尔顿把这称作“向平庸回归”，统计学里“回归”一词就此诞生。",
            "高父母的孩子偏矮一点：“向平庸回归”诞生",
        ),
        (
            "往前看，一八零九年高斯用最小二乘法奠定了线性回归；往后看，一九五八年大卫·考克斯建立现代逻辑回归，一九七二年内尔德与韦德伯恩把它们统一成广义线性模型。",
            "从高斯最小二乘，到考克斯逻辑回归与 GLM",
        ),
        (
            "更神奇的是，今天千亿参数大语言模型预测下一个词的最后一层 softmax，本质上就是多分类逻辑回归。今天我们零跳步打通这条跨越两百年的数学主线。",
            "大模型输出层 softmax：就是多分类逻辑回归",
        ),
    ],
    "galton_paradox": [
        (
            "先把高尔顿的九百二十八个身高数据画成散点图：横轴是父母平均身高，纵轴是子女成年身高。如果身高百分百遗传，所有点应该紧贴四十五度虚线。",
            "高尔顿身高散点：为何偏离 45 度完全遗传线？",
        ),
        (
            "但拟合出的金色回归线明显平缓，斜率大约只有三分之二。父母比人群平均高出四英寸，子女平均只高出二点七一英寸——很多人曾误以为，照这样下去人类岂不是越来越平庸？",
            "回归斜率约 2/3：父母+4，子女+2.7",
        ),
        (
            "其实这根本不是生物退化，而是纯数学现象：回归斜率等于相关系数 r 乘标准差之比，只要相关不等于一，斜率就小于一；可子女的随机波动恰好补回另外七成五的方差，整个人群身高分布稳稳守恒！",
            "斜率小于 1 但残差补回方差，人群分布恒定",
        ),
    ],
    "ols_projection": [
        (
            "既然回归线如此重要，如何找到最好的一条？回到线性代数的高维视角，最小二乘法根本不是枯燥的求导，而是一次极简的几何正交投影。",
            "最小二乘的几何真相：高维空间的正交投影",
        ),
        (
            "设设计矩阵 X 的各列张成一个低维平面，叫做列空间。无论怎么调参数贝塔，模型预测值 y 帽永远只能落在这个平面上，而真实观测向量 y 往往悬在平面之外。",
            "预测值落在列空间内，观测 y 悬在平面外",
        ),
        (
            "要让误差平方和也就是距离平方最小，垂线段最短！残差向量 e 等于 y 减 y 帽，必须垂直于列空间里的每一列，也就是 X 转置乘残差严格等于零。",
            "垂线段最短：残差向量 e 垂直于列空间",
        ),
        (
            "把 y 帽等于 X 贝塔帽代进去展开，一步就得到统计学最著名的正规方程：贝塔帽等于 X 转置 X 的逆乘 X 转置 y。我们用代码验算，正交内积和勾股误差都精准落到十的负十五次方。",
            "正规方程：(X^T X)^-1 X^T y",
        ),
    ],
    "logit_sigmoid_or": [
        (
            "最小二乘处理身高、血压这类连续变量如鱼得水，可如果结果是“生病还是没生病”的零一二分类呢？直接套直线立刻翻车：在这组仿真数据里，直线两端竟预测出负零点二三和正一点零五的荒诞概率！",
            "二分类套直线：预测出 -0.23 与 1.05",
        ),
        (
            "为了把任意实数优雅锁进零到一之间，一九四四年伯克森提出 logit 变换，搭起三步桥：先算赔率 p 除以一减 p，把零到一撑成零到正无穷；再取自然对数，正好铺满整条实数轴。",
            "三步桥：概率 → 赔率 → 对数赔率",
        ),
        (
            "现在就可以放心地让对数赔率等于线性组合贝塔转置 x，这就是逻辑回归的核心方程！把方程反解出概率 p，立刻蹦出深度学习里家喻户晓的 S 型函数：Sigmoid。",
            "对数赔率线性化，反解得 Sigmoid",
        ),
        (
            "回头看这套 S 曲线：无论输入跑多远，输出概率永远平滑贴合在零和一之间，绝不越界。而它的斜率系数贝塔 j，在医学与流行病学里拥有无与伦比的解释力。",
            "Sigmoid 锁在 (0,1)，系数具医学语义",
        ),
        (
            "只要特征 x j 增加一个单位，对数赔率就加上贝塔 j，取指数后，发病赔率精准乘以 e 的贝塔 j 次方——这就是鼎鼎大名的比值比 O R！在本例中斜率一点五九，每加一单位，赔率放大四点九零倍。",
            "特征增 1 单位，赔率乘比值比 OR=e^β",
        ),
    ],
    "mle_irls_proof": [
        (
            "直线有闭式解，那逻辑回归的参数贝塔怎么求？回到第二季第一集的极大似然：写出 n 个样本的伯努利对数似然，给它加个负号，正是深度学习天天在用的二元交叉熵。",
            "逻辑回归求 MLE：负对数似然即二元交叉熵",
        ),
        (
            "对贝塔求一阶导数，奇迹发生了：Sigmoid 导数恰好等于 p 乘一减 p，和分母严丝合缝消掉，得分方程只剩下 X 转置乘 y 减 p 等于零——与最小二乘的残差正交方程长得一模一样！",
            "一阶导奇迹：X^T(y-p)=0 同构正交",
        ),
        (
            "再求二阶导得到海森矩阵，等于负的 X 转置 W X，其中对角权矩阵 W 的每个元素都是 p i 乘一减 p i 恒大于零。海森严格负定，说明对数似然是一座完美的凹山峰，全局唯一极大值，永不陷入局部最优！",
            "海森 H=-X^T WX 负定：全局唯一最优",
        ),
        (
            "虽然没有一步到位的闭式解，但牛顿-拉夫逊法可以瞬间化简成迭代重加权最小二乘，简称 I R L S：每一轮把当前残差折算成工作响应 z，做一次加权最小二乘更新即可。",
            "牛顿法一步化为 IRLS：迭代重加权最小二乘",
        ),
        (
            "看右侧真实代码运行轨迹：从原点出发，I R L S 呈现惊人的二次收敛，仅仅六轮迭代，参数误差就从一点七九断崖砸到十的负十一次方，七轮直达机器精度，比普通梯度下降快出几个量级！",
            "IRLS 二次收敛：6 步砸到 10^-11",
        ),
    ],
    "glm_unification": [
        (
            "看到线性回归和逻辑回归竟然共享同一个正交得分方程和加权最小二乘引擎，一九七二年英国统计学家内尔德与韦德伯恩彻底打通了任督二脉，提出广义线性模型 G L M。",
            "1972 内尔德与韦德伯恩：大统一 GLM",
        ),
        (
            "他们发现只需三块积木：用线性预测子伊塔等于 X 贝塔汇总所有特征，用联结函数 g 桥接均值与实数轴，再给响应变量配上一个指数族分布。",
            "GLM 三积木：线性预测 + 联结 + 指数族",
        ),
        (
            "高斯分布配恒等联结，就是最小二乘线性回归；伯努利配 logit，就是逻辑回归；泊松配对数联结，就是计数与发病率回归。三大支柱殊途同归，全由同一套 I R L S 引擎求解！",
            "线性、逻辑与泊松回归，同归一套 IRLS 引擎",
        ),
    ],
    "ai_softmax": [
        (
            "现在快进五十年，走进今天的大语言模型内部。无论一个模型有一百亿还是上万亿参数，经过几十层 Transformer 算完之后，最终都要面对一个问题：从十多万个词表里挑出下一个词。",
            "大模型最后一步：从十万词表预测下一个词",
        ),
        (
            "它把最后的隐藏向量 h 乘上词表权重矩阵，吐出一串原始打分 logits，再套上一个指数归一化公式：e 的 z k 次方除以所有词的指数之和。这就是大名鼎鼎的 softmax。",
            "LM Head + Softmax：打分变概率",
        ),
        (
            "本质上，softmax 就是 K 分类逻辑回归！检验一下 K 等于二的特例：把分子分母同时除以 e 的 z 一，一秒精准退回熟悉的 Sigmoid 函数。现代大模型训练的交叉熵，正是百年逻辑回归极大似然的十万维版本。",
            "K=2 退回 Sigmoid：同根同源",
        ),
        (
            "解码时我们常调的温度系数陶，其实就是把 logits 除以陶：低温放大分差，让榜首词“概率”独揽江山；高温压平分布，释放更多随机创意。底层骨架依然是逻辑回归的对数线性模型。",
            "温度系数 τ 缩放 logits，调节生成确定性",
        ),
    ],
    "ai_linear_probe": [
        (
            "逻辑回归在现代 A I 里还有一项极酷的“X 光透视术”：二零一六年阿兰与本吉奥提出的线性探针，用来检查深度神经网络每一层到底学到了什么。",
            "2016 线性探针：用逻辑回归透视深度网络",
        ),
        (
            "我们在代码里构造了一组互相缠死的非线性双螺旋数据。在原始输入层直接上逻辑回归，一条直线根本切不开，测试准确率只有惨淡的百分之五十九点八。",
            "原始双螺旋纠缠难分：逻辑回归仅 59.8%",
        ),
        (
            "现在冻结一个四层神经网络的权重，在每一层隐藏输出上单独接一个极简逻辑回归探针：准确率一路从五成九跃升到第一层八成三，再到深层九十九点二！深度网络的全部魔力，就是逐层把纠缠流形揉直，好让最后的逻辑回归一刀切开。",
            "探针跃升至 99.2%：深层把流形揉直给线性切",
        ),
    ],
    "case_control_or": [
        (
            "回到生物统计的主场，逻辑回归在流行病学里藏着一个近乎魔法的性质：病例对照研究的比值比不变性，由康菲尔德一九五一与普伦蒂斯-派克一九七九年严密奠基。",
            "流行病学奇迹：病例对照研究的 OR 不变性",
        ),
        (
            "假设一种罕见病真实患病率只有百分之二，想靠自然人群随访攒够五百个病人，得追踪两万五千人，耗时耗钱。于是流行病学家直接去医院找五百个病人，再配五百个健康对照，把患病比例强行拉到百分之五十！",
            "1:1 抽样：2% 患病率强行拉到 50%",
        ),
        (
            "拿这种严重偏采样的数据直接跑逻辑回归，结果还能信吗？用三行贝叶斯公式化简，奇迹出现：病例和对照的抽样率之比，竟然完全被吸进了截距项里，变成截距加上对数抽样比，而特征斜率贝塔纹丝不动！",
            "贝叶斯三行证：偏采样只改截距，斜率不变",
        ),
        (
            "我们在十万人模拟总体里实测：截距确实从负四点三五剧烈平移了正三点九一，与理论值严丝合缝；但斜率算出的比值比全队列是二点九四，病例对照样本是二点九二，几乎一分不差！这就是医学界挚爱逻辑回归的深层密码。",
            "十万人实测：截距 +3.91，OR 稳 2.92",
        ),
    ],
    "framingham_risk": [
        (
            "这份数学力量，直接改写了现代心血管医学史。一九四八年美国启动弗雷明汉心脏研究，一九六七年特鲁埃特、康菲尔德与坎内尔率先把多元逻辑回归搬上临床队列，定量预测冠心病发病风险。",
            "1948 弗雷明汉：1967 首用逻辑回归",
        ),
        (
            "我们构建了一个四千例中年随访教学队列，用 I R L S 拟合多元逻辑回归并画出顶刊常见的森林图：控制其余变量后，糖尿病比值比二点五三，吸烟一点九八，年龄每增十岁一点八六，收缩压与胆固醇也都显著推高风险。",
            "森林图：糖尿病 OR 2.53，吸烟 1.98",
        ),
        (
            "把一位患者的各项指标代入线性预测子，再经过 Sigmoid 曲线，就得到直观的十年冠心病绝对概率：四十五岁无高危因素的个体风险仅百分之三点二；而六十五岁合并糖尿病、吸烟与高血压的个体，风险骤飙至百分之六十九点三。",
            "十年风险：低危 3.2% vs 高危 69.3%",
        ),
        (
            "整套模型在队列上的判别力 C 统计量也就是 A U C 达到零点七五六。今天全球诊室里每天都在用的心血管风险评分，底层运转的正是这套优雅的逻辑回归方程。",
            "模型 AUC 达 0.756：从公式走进全球诊室",
        ),
    ],
    "takeaway": [
        (
            "回望这一集，从一八八六年高尔顿的身高散点，到列空间正交投影、Sigmoid、I R L S 与广义线性模型大统一，再到今天大模型输出层的 softmax、线性探针与弗雷明汉心脏评分，一条清晰主线贯穿两百年。",
            "两百年主线：投影 → Softmax → 临床",
        ),
        (
            "但临床随访里常遇到一个棘手难题：如果病人中途失访或研究结束时依然健在，直接把他们删掉会酿成怎样的偏差？下一集，我们走进生存分析与 Cox 比例风险模型。",
            "下集预告：生存分析与失访删失之谜",
        ),
    ],
    "outro": [
        (
            "从一把直尺投影复杂世界，到一条 S 曲线度量生命风险；最朴素的线性结构，往往藏在最深邃智能的最后一公里。",
            "最朴素的线性结构，藏在深邃智能最后一公里",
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
