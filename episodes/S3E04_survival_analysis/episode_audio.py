"""Timed narration and soundtrack mixing for S3E04: Survival Analysis.

Usage (from repository root):
    python -m episodes.S3E04_survival_analysis.episode_audio --check-only
    python -m episodes.S3E04_survival_analysis.episode_audio
"""

import argparse
import json
from pathlib import Path

import cinekit as ck

HERE = Path(__file__).resolve().parent
WORK = HERE / "work" / "episode"

# Each tuple is (tts_spoken_text, on_screen_subtitle <= 24 chars)
SCENES = {
    "wald_bomber": [
        (
            "一九四三年，二战正酣。哥伦比亚大学统计研究组的数学家亚伯拉罕·沃德，收到一份盟军轰炸机返航弹孔图：机翼和机身被打得密密麻麻，引擎和驾驶舱却几乎干干净净。",
            "1943 沃德看返航弹孔图：引擎却几乎无伤",
        ),
        (
            "军方本想给弹孔最多的机翼加装装甲，沃德却一口拦下：引擎没有弹孔，不是因为它刀枪不入，而是被打中引擎的飞机根本没能飞回来！你看到的，只是幸存者。",
            "沃德洞察：中弹没飞回来的，才是最致命处",
        ),
        (
            "把视角拉回今天的抗癌新药临床试验，我们天天都在面对一个镜像难题：随访到一半搬家失联、或者试验截止时依然健在的患者，叫做右删失。他们没走完终点，却绝不能被当成无效数据直接删掉。",
            "临床随访镜像难题：失访与截止即右删失",
        ),
        (
            "从一九四三年沃德识破不完整观测，到一九五八年卡普兰与迈耶的乘积限估计，再到一九七二年大卫·考克斯的比例风险模型，今天我们零跳步拆解生存分析的底层数学。",
            "沃德、卡普兰-迈耶与考克斯：百年生存分析",
        ),
    ],
    "censoring_trap": [
        (
            "先看十位抗癌患者的二十四个月随访泳道图。红色实心圆点代表发生终点事件，金色加号代表右删失：他可能中途失访，也可能熬到了两年试验截止依然健在——我们只确切知道，他在加号那一刻之前都活着。",
            "右删失 +：只知道他至少活过了删失时刻",
        ),
        (
            "如果不懂生存分析，最常见的错误是把失访和截止的人直接删掉。我们用两千人随访队列，来仿真验证：真实中位生存期十八个月，可一旦删掉全部右删失者，剩下的全是早期出事的人，算出的中位期暴跌到七点九个月！",
            "直接删失访者：中位期 18 月暴跌至 7.9 月",
        ),
        (
            "那反过来，把失访者当成全程存活行不行？同样翻车！这等于默认他们失访后永远不会出事，二十四个月生存率从真实的百分之三十九点七，被凭空虚高到百分之五十一点零。",
            "当成全程存活：24月生存率虚高至 51.0%",
        ),
        (
            "真正诚实的统计原则叫做非信息性右删失：在他失访之前，他实打实活着，必须留在分母的在风险人群里；过了失访那一刻，他悄然退出，我们既不抹杀他的过去，也不强行编造他的未来。",
            "诚实原则：失访前计入分母，失访后悄然退出",
        ),
    ],
    "survival_hazard": [
        (
            "要把这套原则写成严密数学，先认识两个核心函数。生存函数 S t，是寿命大 T 大于时刻 t 的概率，从 t 等于零时的百分之百出发，随着时间推移单调下降。",
            "生存函数 S(t) = P(T>t)：单调递减",
        ),
        (
            "但生存分析真正的主角，并不是普通概率密度 f t，而是瞬时风险率 h t：在已经平安活到 t 的条件下，下一瞬间出事的条件速率，等于密度 f t 除以生存概率 S t。",
            "风险率 h(t) = f(t)/S(t)",
        ),
        (
            "注意，风险率 h t 是速率而不是概率，它可以大于一。因为密度恰好等于生存函数的负导数，把 f t 换成负 S 撇 t，立刻得到一个极简微积分关系：h t 就是负的 ln S t 的导数！",
            "微积分直连：h(t) = -d/dt ln S",
        ),
        (
            "两边从零积分到 t，记总累积风险为大写 H t，立刻解出贯穿全集的黄金恒等式：S t 等于 e 的负 H t 次方！恒定风险对应指数衰减，老化上升风险对应威布尔下坠，术后早期高危则会先急降后平缓。",
            "黄金恒等式：S(t) = exp(-H(t))",
        ),
    ],
    "km_derivation": [
        (
            "有了理论骨架，真实临床数据里我们并不知道寿命服从什么分布，还夹杂着大量右删失，怎么估计生存曲线？一九五八年，原本素不相识的卡普兰和迈耶在图基撮合下合写了一篇传奇论文。",
            "1958 卡普兰-迈耶：不假设分布估 S(t)",
        ),
        (
            "他们的思路极其优雅，叫做条件概率链式法则。把时间按真实发生事件的时刻切成一个个关卡：能活过第 k 关，等价于先闯过第一关，再在活过第一关的前提下闯过第二关，一路连乘下去。",
            "闯关链式法则：活过第 k 关需连闯每一关",
        ),
        (
            "在任意一个事件时刻前的一瞬间，仍在观察中的在风险人数是 n j，当场出事 d j 人，所以这一关的存活比例就是一减 d j 除以 n j。至于两关之间中途删失的人，只从下一关的 n j 里减掉，绝不让阶梯往下掉！",
            "每关存活 1-dj/nj，删失只退分母",
        ),
        (
            "把所有不大于 t 的关卡连乘起来，就是大名鼎鼎的卡普兰-迈耶乘积限估计量。更重要的是，写出含右删失的完整似然函数求导一秒就能验证，它正是完全非参数的极大似然估计！",
            "KM 乘积极限估计量正是完整似然的 NPMLE",
        ),
    ],
    "km_walkthrough": [
        (
            "我们回到前面十位患者的小队列，亲手算一遍。第三个月十人里出事一人，曲线从一跌到零点九零；第五个月有一人失访，曲线稳稳保持水平，只打一个金色加号，在风险人数降至八人；第七个月八人出事一人，零点九乘八分之七得零点七八八。",
            "手算演练：t=5+ 失访不掉阶梯，分母减一",
        ),
        (
            "继续推进：第九个月又失访一人，分母变六；第十二个月同时发生两起事件，乘六分之四落到零点五二五；第十五个月删失一人后只剩三人，第十八个月出事一人，乘三分之二跌至零点三五零，跨过零点五中位线，中位生存期恰好十八个月！",
            "t=18 跨过 0.50：中位期 18 个月",
        ),
        (
            "怎么刻画曲线的抽样误差？经典格林伍德公式把每一关的相对方差叠加起来，套上正负一点九六倍的标准误差，就画出置信阴影带。注意看曲线最右侧：在风险人数 n j 越少，阴影带越宽，所以读医学论文千万别盯着尾部几个人大惊小怪。",
            "Greenwood 置信带：尾部人数越少误差越宽",
        ),
        (
            "把刚才“直接删掉失访者”的红色假曲线叠上去对比，差距一目了然：红线把中位期错压到十二个月，第十八个月直接砸到百分之零；而绿色卡普兰-迈耶阶梯，忠实留住了每一位失访者活过的岁月。",
            "KM 忠实保留在风险时间，避免生存率断崖低估",
        ),
    ],
    "cox_model": [
        (
            "卡普兰-迈耶曲线非常直观，可它一次只能对比两三个分组。如果医生同时拿到了年龄、肿瘤分期、基因突变和用药方案等十几个连续和离散变量，怎么一起放进回归模型？",
            "多协变量挑战：KM 难同时处理年龄与基因",
        ),
        (
            "一九七二年，英国统计大师大卫·考克斯写出统计学史上最高引的方程之一：个体的瞬时风险率，等于一个只随时间任意波动的基准风险 h 零 t，乘以只由特征决定的指数倍率 e 的贝塔转置 x 次方。",
            "Cox：h(t|x)=h0(t)e^βx",
        ),
        (
            "这叫做半参数建模的巅峰智慧。任取两位特征分别为 x 一和 x 二的患者求风险比，分子分母里完全未知的时间函数 h 零 t 竟然直接约掉了！剩下的风险比只取决于特征差，不随时间改变，这就是比例风险假设。",
            "两个体相除消去 h0(t)：风险比 HR 恒定",
        ),
        (
            "在生存曲线上，它等价于 S t 等于基准曲线的风险比次方。风险比等于零点五，曲线整体抬高；风险比等于二，曲线迅速下沉。但务必避开一个高频误区：风险比等于零点五是瞬时风险减半，并不总意味着中位生存期翻倍！",
            "HR=0.5 是瞬时风险减半，非寿命翻倍",
        ),
    ],
    "cox_partial_likelihood": [
        (
            "听完考克斯方程，任何学过数学的人都会追问一句：基准风险 h 零 t 连函数形式都不知道，你怎么能在完全不估计 h 零 t 的情况下，把回归系数贝塔精准解出来？",
            "灵魂拷问：h0(t) 未知，如何精准估计 β？",
        ),
        (
            "考克斯的回答堪称二十世纪统计学最惊艳的魔术。别去管出事之间漫长的空档，只盯住每一个真实发生事件的时刻 t j：已知在风险集合里此刻恰好有一个人出事，偏偏轮到患者 i 的条件概率，等于他的风险除以全集合总风险。",
            "盯住事件时刻：轮到患者 i 的条件概率",
        ),
        (
            "把考克斯公式代进分子和分母——全场绝杀时刻来了！分子和分母里的基准风险 h 零 t j 严丝合缝全被消掉，连影子都不剩，只留下指数打分之比！",
            "高潮消元：分子分母的 h0(tj) 严丝合缝约去",
        ),
        (
            "把所有真实事件时刻相乘，就得到考克斯偏似然。仔细看它的长相：每个事件时刻，不就是在风险集合上做一次 Softmax 交叉熵吗！右图一千人仿真用牛顿法登顶，还原风险比零点四七二，置信区间精准包住真值零点五零。",
            "偏似然即风险集 Softmax，精准还原 HR",
        ),
    ],
    "ai_survival": [
        (
            "穿越百年来到今天的互联网与人工智能现场。只要你研究的是“某件事什么时候发生”，而且截至今天还有大量样本没发生，本质全都是右删失生存数据。",
            "只要关心何时发生且未完结，都是生存分析",
        ),
        (
            "比如互联网产品的用户留存，或者大模型万卡训练集群里的 G P U 硬件故障寿命：今天仍在健康运转的机器全是右删失样本。直接剔除它们只算坏卡，会严重低估硬件寿命；必须用生存分析才能在故障前精准预警。",
            "用户留存与万卡 GPU 寿命：健康机器即右删失",
        ),
        (
            "再看大语言模型自回归解码：每生成一个词元时，输出结束符 E O S 的条件概率，在数学上严格等价于离散时间的风险函数 h t！句子总长度超过 t 的概率，正好就是一减 h s 的连乘，简答模式和深度推理的差别就藏在风险曲线里。",
            "LLM 输出 <EOS> 概率即风险 h(t)",
        ),
        (
            "而在深度学习前沿，像深度生存网络 Deep Surv，以及多模态肿瘤病理大模型，直接把考克斯里的线性打分替换成神经网络输出的风险分，端到端最小化负对数偏似然，让一张全视野病理切片直接预测患者的长期生存轨迹。",
            "DeepSurv：神经网络优化 Cox 损失",
        ),
    ],
    "keynote024_clinical": [
        (
            "走进生物统计最硬核的主场：抗癌新药三期随机对照临床试验。二零一六年《新英格兰医学杂志》发表改写肺癌治疗史的凯诺特零二四研究，三百零五位高表达晚期非小细胞肺癌患者，随机分入帕博利珠单抗免疫治疗或含铂化疗。",
            "KEYNOTE-024：305例免疫 vs 化疗",
        ),
        (
            "临床最核心的两个终点一目了然：无进展生存期 P F S 看肿瘤多久不恶化，中位期从六点零个月拉长到十点三个月，风险比零点五零，瞬时进展或死亡风险直接砍半；而金标准总生存期，更是一举从十三点四个月翻倍级跃升至二十六点三个月。",
            "PFS 10.3 vs 6.0月，HR 0.5",
        ),
        (
            "二零二一年《临床肿瘤学杂志》公布的五年随访结果更加震撼：哪怕化疗组有高达百分之六十六的患者后续交叉用上了免疫药，免疫组五年总生存率仍达到百分之三十一点九，几乎是化疗组百分之十六点三的两倍，总生存风险比零点六二。",
            "5年OS 31.9% vs 16.3%",
        ),
        (
            "但请把目光移向免疫曲线右端的长尾平台。免疫疗法常常起效偏慢、一旦起效却能长期维持，这在真实临床里经常带来一个棘手的统计挑战：比例风险假设可能不再成立！",
            "免疫疗法延迟起效与长尾，挑战比例风险假设",
        ),
    ],
    "ph_check_rmst": [
        (
            "看这组典型的临床教学仿真：新疗法早期手术或免疫相关风险偏高，头一年曲线落在下方，可熬过初期后风险大幅下降，在第二十个月反超并拉出长尾。此时风险比早期大于一、后期小于一，拿一个恒定的风险比去总结整条曲线就会彻底失真。",
            "曲线交叉时 HR 先大后小，单一值失真",
        ),
        (
            "怎么在动笔写结论前揪出违背比例风险的隐患？生物统计学家会画双对数生存诊断图，或者检验舍恩菲尔德残差：如果比例风险成立，两条曲线应当大致平行；一旦在图上公然交叉，传统单一的风险比结论就必须亮起红灯。",
            "双对数生存图与残差检验：不平行即亮红灯",
        ),
        (
            "这时候的破局利器叫做限制性平均生存时间 R M S T：根本无需比例风险假设，直接积分算出五年内生存曲线下方的面积！这里两组五年平均生存二十六点五个月对比三十一点二个月，一眼读出净获益正四点七个月，与 K M 和考克斯组成现代临床分析铁三角。",
            "RMST 曲线下面积：免比例假设，+4.7 月",
        ),
    ],
    "takeaway": [
        (
            "回望这一集，从二战沃德看穿弹孔里的幸存者偏差，到卡普兰-迈耶守住右删失分母，再到考克斯偏似然消去基准风险的 Softmax 魔术，一路延伸至大模型的结束符风险与抗癌五年总生存平台，生存分析让时间成为可计算的语言。",
            "生存分析：在不完整的时间里提取最诚实的信号",
        ),
        (
            "可如果面对没有解析公式的复杂统计量，连标准误差和置信区间都算不出来，我们还能怎么办？一九七九年埃弗隆用数据自己给自己拔靴带抽样的 Bootstrap 与置换检验，那是下一集的故事。",
            "下集预告：Bootstrap 自助法与置换检验",
        ),
    ],
    "outro": [
        (
            "没有走完的故事，不是无效的数据；生存分析教会我们，在时间尚未落幕时，依然诚实地丈量生命。",
            "没有走完的故事，不是无效的数据",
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
