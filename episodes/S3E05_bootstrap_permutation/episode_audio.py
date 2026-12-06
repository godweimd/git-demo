"""Timed narration and soundtrack mixing for S3E05: Bootstrap & Permutation Tests.

Usage (from repository root):
    python -m episodes.S3E05_bootstrap_permutation.episode_audio --check-only
    python -m episodes.S3E05_bootstrap_permutation.episode_audio
"""

import argparse
import json
from pathlib import Path

import cinekit as ck

HERE = Path(__file__).resolve().parent
WORK = HERE / "work" / "episode"

# Each tuple is (tts_spoken_text, on_screen_subtitle <= 24 chars)
SCENES = {
    "bootstrap_paradox": [
        (
            "做统计推断时，最让人头疼的往往不是算出一个估计值，而是回答：如果重做一千次实验，这个估计值会抖多大？样本均值还好，有标准差除以根号 n 的现成公式。",
            "样本均值有公式，复杂统计量怎么估误差？",
        ),
        (
            "可一旦换成偏态数据的中位数、大模型的 F1 分数、肿瘤早筛的 A U C，甚至一棵生物进化树，经典教科书里根本找不到干净的解析方差公式，那我们岂不是束手无策了？",
            "中位数、F1、AUC、进化树：解析公式失效",
        ),
        (
            "一九七九年，斯坦福统计学家布拉德利·埃弗隆提出了一个近乎科幻的想法：既然抽不到更多新样本，那就让手头这份数据有放回地反复重抽自己！他借用男爵扯着靴带把自己拔出泥潭的寓言，把它命名为 Bootstrap 自助法。",
            "1979 埃弗隆提出 Bootstrap 自助法",
        ),
        (
            "从一九三五年费雪用达尔文玉米开创置换检验，到一九七九年埃弗隆奠基自助法，再到一九八五年费尔森斯坦把它写进进化生物学顶刊，今天我们零跳步讲透用算力替代公式的重抽样革命。",
            "费雪、埃弗隆与费尔森斯坦：百年重抽样革命",
        ),
    ],
    "fisher_darwin_perm": [
        (
            "故事先回到一九三五年。费雪在《实验设计》里翻出查尔斯·达尔文一八七六年记录的十五对玉米实验：同一花盆里杂交玉米与自交玉米的株高差。十五对里有十三对为正，但混着负六十七和负四十八两个极端负值，平均差正二十点九三。",
            "达尔文15对玉米：均差+20.93含异常负值",
        ),
        (
            "面对明显带离群值的十五个小样本，直接硬套正态分布和 t 检验难免心里打鼓。费雪反手一问：假设杂交和自交根本没差别，那么每一对玉米谁高谁低纯属随机，给这十五个差值任意翻转正负号，应该完全等可能！",
            "费雪破局：若无差异，15 对正负号完全可交换",
        ),
        (
            "十五个正负号共有二的十五次方，也就是三万二千七百六十八种组合。把每一种组合的均值画成直方图，就凭空造出了原假设下的精确零分布！绝对值不小于二十点九三的共一千七百二十六种，精确双侧 p 值等于零点零五二七，而经典配对 t 检验却擦边给出了零点零四九七。",
            "穷举32768种翻转：精确双侧p=0.0527",
        ),
        (
            "这就是完全不依赖正态假设的置换检验。样本再大、穷举不动时，只需随机打乱 B 次，记住分子分母各加一：把观测本身也算进可能结果，才能保证蒙特卡洛置换 p 值永远严谨、绝不误报成零。",
            "随机置换加一法：p=(1+极端数)/(B+1)",
        ),
    ],
    "plug_in_ecdf": [
        (
            "置换检验解决了原假设检验，但如果我们想知道某个估计量自己的误差和置信区间，手头却只有一份样本，埃弗隆凭什么敢用数据自己抽自己？秘密全在经验分布插件原理。",
            "核心原理：用经验分布 Fn 替代未知总体 F",
        ),
        (
            "现实中，生成数据的真实总体分布 F 是看不见的。但我们手头有 n 个独立样本点，给每个样本赋予 n 分之一的概率质量，拼成一条每过一个点就抬高 n 分之一的阶梯曲线，这就是经验累积分布函数 F hat n。",
            "经验分布 Fn：每个样本点赋予 1/n 阶梯跃升",
        ),
        (
            "大数定律的升级版——格里文科-坎泰利定理保证了：只要样本足够代表总体，阶梯曲线 F hat n 就会一致贴近真实分布 F。于是埃弗隆建立了一个平行宇宙：把未知的 F 替换成已知的 F hat n，从中独立抽取 n 个新样本。",
            "平行宇宙：从 Fn 抽样 ≡ 原样本有放回重抽",
        ),
        (
            "奇迹发生了：从每个点概率都是 n 分之一的经验分布里独立抽 n 次，在算法上严格等价于对原始样本做有放回重抽样！重复 B 次算出 B 个副本统计量，它们的标准差就是 Bootstrap 标准误，一行解析求导都不用写。",
            "重复 B 次有放回重抽，直接估出自助标准误",
        ),
    ],
    "magic_368_proof": [
        (
            "等等，有放回地从 n 个样本里抽 n 次，必然有些样本被抽中两三次，另一些样本一次都没抽中。看左边十个样本格子的实际抽样：二号格子被抽中四次，而有四个格子颗粒无收——这些落选者叫做袋外样本，O O B。",
            "有放回抽 n 次：有人重复入选，有人全程落选",
        ),
        (
            "落选的袋外样本到底占多大比例？我们来零跳步推出一个贯穿机器学习的黄金常数。任意盯住某一个样本 x i，单次抽样恰好避开它、抽到其余 n 减一个样本的概率，显然等于一减 n 分之一。",
            "单次抽样避开样本 xi 的概率为 1 - 1/n",
        ),
        (
            "因为每次抽样彼此独立且有放回，连抽 n 次全部避开它的概率，就是一减 n 分之一的 n 次方。两边取自然对数，把 ln 一减 n 分之一做一阶泰勒展开，乘上 n 之后主项刚好化简成负一，余项随 n 增大趋近于零。",
            "对数泰勒展开：n ln(1-1/n) → -1",
        ),
        (
            "再取回指数，绝杀常数赫然现身：当 n 增大时，单个样本全程未被抽中的概率精准收敛到 e 的负一次方，约等于百分之三十六点八！也就是说，每次 Bootstrap 平均覆盖百分之六十三点二的独特样本，天然剩下百分之三十六点八免费留作袋外验证！",
            "极限收敛到 e^-1 ≈ 36.8%：天然袋外集",
        ),
    ],
    "percentile_ci": [
        (
            "看一个真实的偏态场景：四十位患者的炎症生物标志物表达量严重右偏，样本均值被几个高值拽到了九点一二，而稳健的样本中位数是五点八七，幕后真实中位数是七点三九。怎么给中位数算百分之九十五置信区间？",
            "右偏40例：中位数5.87，均值偏至9.12",
        ),
        (
            "对这四十个数字做两千次有放回重抽样，每次算出一个副本中位数，立刻铺出一条略微右偏的 Bootstrap 分布直方图，标准误零点七四。",
            "B=2000 次重抽样，直接铺出中位数抽样分布",
        ),
        (
            "最直观的百分位法，直接砍掉直方图左右两端各百分之二点五的尾巴，切出区间四点八六到七点九三——精准包住了真值七点三九！反观硬套对称正态公式算出的四点四二到七点三二，左边偏低、右边居然错失了真值！",
            "百分位4.86–7.93盖真值，正态却失手",
        ),
        (
            "百分位法不用正态对称假设，还自动遵守数据天然边界。如果在极端偏态下抽样分布本身出现明显偏倚或方差随均值剧烈变化，统计学家会进一步升级到 B C a 偏倚校正加速区间，让覆盖率更稳健。",
            "明显偏倚或异方差时，升级 BCa 偏倚校正加速法",
        ),
    ],
    "compare_and_limits": [
        (
            "很多同学容易把置换检验和 Bootstrap 混为一谈，其实二者只有一字之差，目标却截然不同。置换检验做的是无放回打乱标签，强行切断特征与结果之间的联系，用来模拟原假设成立的世界，回答：差异是不是纯随机？核心产出是 p 值。",
            "置换检验：无放回打乱标签，构造 H0 算 p 值",
        ),
        (
            "而 Bootstrap 做的是有放回重抽样本，忠实保留观测数据里的关联与分布形态，用来模拟从真实总体反复抽样的波动，回答：我的估计值有多准？核心产出是标准误与置信区间。",
            "自助法：有放回重抽样本，保留结构估SE与CI",
        ),
        (
            "但是，千万别把 Bootstrap 当成万能神药！看这个经典的数学翻车现场：从零到十的均匀分布抽三十个数，用样本最大值九点七零一去估计上界十。做四千次 Bootstrap，居然有百分之六十四点三的副本直接卡死在九点七零一，永远抽不出比样本更大的值！",
            "失效反例：均匀分布最大值卡死 64.3% 尖刺",
        ),
        (
            "牢记三条失效红线：第一，最大值最小值等边界极端统计量会彻底失效；第二，极小样本装不下总体尾部信息，泥潭里连靴带都没有；第三，时间序列或医院聚类等非独立数据，绝不能打散单点，必须改用分块或整群 Bootstrap！",
            "三大红线：边界极值、极小样本与非独立序列",
        ),
    ],
    "bagging_rf_oob": [
        (
            "穿越百年来到现代机器学习。单棵未剪枝的深度决策树就像一个记性太好却极其神经质的学霸：偏差很低，可只要训练数据换几个点，预测曲线就剧烈锯齿震荡，测试集均方误差高达零点五六一。",
            "单棵深决策树：低偏差但高方差，锯齿剧烈震荡",
        ),
        (
            "一九九六年，统计大师布莱曼把 Bootstrap 搬进机器学习，发明了 Bagging，也就是自助聚合：用有放回重抽样造出八十份略有不同的训练集，分别训练八十棵深树再取平均，高频噪声彼此抵消，测试误差一口气暴降到零点四一八！",
            "Bagging：80棵树平均，误差降至0.418",
        ),
        (
            "还记得刚才推导的百分之三十六点八吗？每棵树训练时天然留出的约三成六点八袋外样本，它根本没见过！直接拿这些袋外样本来测每棵树并汇总，就得到了零额外数据成本的袋外误差 O O B：看右上角曲线，它和独立测试误差几乎严丝合缝贴合下降！",
            "免费验证：36.8%袋外OOB紧贴测试误差",
        ),
        (
            "从方差公式一眼看穿本质：集成方差等于树间相关性乘单树方差，加上随树数递减的第二项。二零零一年布莱曼再进一步，每次分裂随机只挑一小撮特征，强行拉低树与树的相关性肉，这正是称霸表格数据二十余年的随机森林！",
            "2001 随机森林：随机特征压低树间相关性 ρ",
        ),
    ],
    "llm_eval_resampling": [
        (
            "再看今天的大模型榜单评测。第一季第三集我们用中心极限定理检验过简单平均准确率，可现代评测常看 F1 分数、翻译蓝分、代码通过率 Pass at k，全是高度非线性的复杂指标，根本没有解析方差公式。",
            "大模型 F1、BLEU、Pass@k 无解析公式",
        ),
        (
            "看这组五百道信息抽取题的对比：模型 A 的 F1 是百分之八十二点六零，模型 B 是八十三点七五，榜单上看似领先一点一五个百分点。但如果按题号成对重抽两千次，配对 Bootstrap 置信区间从负二点零四横跨到正四点一三，配对置换 p 值高达零点五一二——这根本就是抽样噪音！",
            "500题+1.15%：CI跨0，p=0.512",
        ),
        (
            "这里藏着一个极关键的工程细节：必须按题号成对重抽或成对翻转，而不能把两个模型拆开独立重抽！因为两模型都在同一批难题和简单题上作答，成对分析消去了题目难度波动，把标准误从二点六九直接压低到一点五九，让榜单评测既诚实又敏锐。",
            "按题号配对重抽消去题难方差，SE 降四成",
        ),
    ],
    "biomarker_roc_auc": [
        (
            "走进生物统计与生命科学主场。在肿瘤早筛试剂盒研发中，检验一款新血液生物标志物准不准，金标准是画 R O C 曲线、算曲线下面积 A U C。这里有二百四十例队列：一百例确诊阳性与一百四十例健康对照，实测 A U C 等于零点八七零。",
            "肿瘤早筛240例：标志物AUC=0.870",
        ),
        (
            "临床监管审评绝不会只看零点八七零这一个点估计，他们要追问：换一批医院病人，这条曲线会晃多大？由于 A U C 是依赖全体排序的非线性统计量，我们采用分层 Bootstrap：分别在阳性组和阴性组内有放回重抽，锁住患病比例结构。",
            "分层自助法：组内有放回重抽，锁住患病比例",
        ),
        (
            "重复两千次，不仅立刻在 R O C 图上铺出一条优雅的百分之九十五置信阴影带，还能直接切出 A U C 的百分之九十五百分位区间：零点八二二到零点九一五，标准误零点零二四，与经典的德龙解析法结果几乎吻合到小数点后三位！",
            "AUC区间0.822–0.915吻合DeLong",
        ),
        (
            "更棒的是，临床若要对比新标志物加上影像组学后的增量 A U C，或者评估特定高特异度下的灵敏度置信区间，德龙解析法鞭长莫及，而分层配对 Bootstrap 依然只需要短短几行代码就能一网打尽。",
            "特定阈值灵敏度与增量 AUC：自助法一网打尽",
        ),
    ],
    "felsenstein_phylo": [
        (
            "最后来看一个几乎每位生物与医学研究者每天都见、却未必知道它源自统计学的奇迹。翻开《自然》或《科学》里的物种进化树、肿瘤克隆演化树或病毒毒株溯源图，分支节点旁总标着九十八、九十、五十五这样的数字——它们究竟是什么？",
            "顶刊进化树分支上的 98、90、55 是什么？",
        ),
        (
            "一九八五年，进化生物学家约瑟夫·费尔森斯坦读完埃弗隆的论文灵光一闪，发表了生命科学史上最高引的统计学名篇之一：把物种多序列比对里的每一个 D N A 碱基位点列，当成独立抽样的观测单位！",
            "1985 费尔森斯坦：把碱基位点列当作独立样本",
        ),
        (
            "假设五个物种对齐了二百个碱基位点。每次有放回地随机抽取二百列，拼出一份新比对矩阵并重新建树；这样一口气建出一千棵 Bootstrap 进化树，最后统计原始树里的每一个演化分支，在这一千棵树里重现了多少次！",
            "有放回重抽 200 位点建千棵树统计分支重现率",
        ),
        (
            "看右图这棵实算结果：A 与 B 聚成一支的支持率高达百分之百，A 到 D 共享主干也有百分之九十，说明演化关系铁板钉钉；而 C 与 D 之间快速分歧的短枝支持率只有百分之五十五——提醒科学家，这一分叉证据尚弱，绝不可草率下结论！",
            "100%稳健 vs 55%弱枝：量化演化可信度",
        ),
    ],
    "takeaway": [
        (
            "回望这一集，从一九三五年费雪翻转达尔文玉米符号的精确置换，到一九七九年埃弗隆用经验分布重抽自己、推出百分之三十六点八袋外常数，再到 Bagging 随机森林、大模型配对评测、肿瘤 R O C 置信带与费尔森斯坦进化树，重抽样让计算机替我们听见了数据的内在波动。",
            "置换检验与自助法：用算力听见数据的内在波动",
        ),
        (
            "可哪怕手头数据算出了极其显著的关联和极窄的置信区间，相关就等于因果吗？当混杂因素悄悄逆转全局结论，二十世纪“吸烟是否致肺癌”的世纪辩论与辛普森悖论，那是下一集的故事。",
            "下集预告：因果推断与辛普森悖论",
        ),
    ],
    "outro": [
        (
            "不必幻想无限次重来，只要诚实对待手头的数据，它自己就会告诉你结论有多稳固。",
            "诚实对待手头数据，它自己会告诉你结论有多稳固",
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
