"""Timed narration and soundtrack mixing for S2E07 (Season 2 Finale): Diffusion Models & Score SDE.

Usage (from repository root):
    python -m episodes.S2E07_diffusion_models_score_sde.episode_audio --check-only
    python -m episodes.S2E07_diffusion_models_score_sde.episode_audio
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
            "一八二七年六月，苏格兰植物学家罗伯特布朗在显微镜下观察北美野花的花粉，发现水里从花粉散出的微粒永不停歇地疯狂颤动。",
            "1827 年，布朗在显微镜下发现微粒永不停歇颤动",
        ),
        (
            "他起初怀疑这是生命力，结果换成枯死百年的植物、磨碎的玻璃，甚至狮身人面像的石粉，微粒照样抖个不停。",
            "换死花粉、玻璃甚至石粉，随机抖动依旧不止",
        ),
        (
            "七十八年后，爱因斯坦在奇迹年用随机游走推出宏观扩散方程，证明了水分子的真实存在；一九零八年，法国物理学家朗之万又为单个粒子写下历史上第一条随机微分方程。",
            "1905 爱因斯坦与 1908 朗之万奠基扩散",
        ),
        (
            "滴进清水的一滴墨水会散成一片混沌，这是铁打的熵增。可今天的扩散模型，竟然能把纯白噪声倒放时间，凭空雕出高清图像甚至自然界从未存在过的新药蛋白。它凭什么逆转时间？",
            "扩散模型竟能倒放时间，从纯噪声雕出新药蛋白",
        ),
    ],
    "brownian_einstein": [
        (
            "把四百颗微观粒子放在原点同时释放，每时每刻都被看不见的水分子从四面八方随机撞击，轨迹走得毫无规律。",
            "四百颗布朗粒子受水分子随机撞击四散游走",
        ),
        (
            "虽然每一颗粒子的下一次跳跃都无法预测，但把整群粒子的位移平方取平均，奇迹发生了。",
            "单颗粒子不可预测，群体平方位移却现规律",
        ),
        (
            "爱因斯坦证明，均方位移严格随时间呈线性增长，等于二倍扩散系数乘以时间。四百颗粒子的实测曲线紧贴理论直线，拟合度接近零点九九。",
            "爱因斯坦定律：均方位移随时间线性增长",
        ),
        (
            "把这种微观随机游走汇总成宏观概率密度，就得到经典热扩散方程：密度高的地方不断流向低洼，直到一切结构被彻底抹平。",
            "宏观密度满足热扩散方程：尖峰不断被抹平",
        ),
    ],
    "forward_sde": [
        (
            "现代扩散模型的第一步，就是故意把清晰世界推入布朗运动。从一个复杂的双峰数据分布出发，我们一步步往里掺入微小高斯噪声。",
            "第一步前向加噪：主动把数据推进布朗扩散",
        ),
        (
            "利用高斯分布叠加的封闭性，任意时刻 t 的加噪样本都能一步直接写出：信号乘上根号阿尔法拔，再加上配套的高斯白噪声。",
            "任意时刻闭式写出：信号缩放加高斯白噪声",
        ),
        (
            "把时间切成无穷细的连续过程，它就是一条标准的前向随机微分方程，由向原点收缩的漂移项和布朗运动扩散项共同驱动。",
            "连续极限下即前向 SDE：漂移项加布朗噪声",
        ),
        (
            "看四张时间切片的真实演化：从零时刻到一时刻，双峰结构被彻底抹平，微分熵一路涨到标准高斯的极限一点四一九，到标准高斯的 K L 散度精准归零。",
            "熵升至高斯极限 1.419，KL 散度精准归零",
        ),
    ],
    "reverse_sde": [
        (
            "问题来了：把一幅画毁成纯噪声轻而易举，怎么把纯高斯白噪声精确倒放回清晰的世界？",
            "把数据毁成噪声容易，如何精确倒放时间？",
        ),
        (
            "一九八二年，控制论学者安德森证明了一个极其震撼的定理：任何前向扩散随机微分方程，倒着播放时间，依然是一条精确的反向随机微分方程。",
            "1982 安德森定理：扩散逆过程仍是精确 SDE",
        ),
        (
            "反向方程和前向长得几乎一模一样，只多出最关键的一项：负的扩散系数平方，乘上当前时刻对数概率密度的梯度，这就是大名鼎鼎的分数函数。",
            "时间倒流的钥匙：对数密度梯度分数函数",
        ),
        (
            "还记得上一集的朗之万动力学吗？对数密度求梯度时，分子分母里那个算不出的天文数字配分函数 Z，求导后直接变成零彻底消失。",
            "求梯度直接消去配分函数 Z，无缝承接上集",
        ),
    ],
    "score_field": [
        (
            "让我们亲眼看看分数函数长什么样。在二维空间里，分数场就是铺满全屏的金色指南针，每个箭头都坚定指向概率密度上升最快的山峰。",
            "分数场是铺满空间的指南针，直指高密度山峰",
        ),
        (
            "从标准高斯白噪声里撒下两千颗杂乱粒子，让它们顺着分数场逆向流动。在高噪声时刻，分数场大尺度平滑，负责把远方迷路的粒子全部拉回主区。",
            "高噪声时大尺度平滑，治愈低密度区分数失明",
        ),
        (
            "这就是为什么必须加多尺度噪声：如果没有早期大噪声铺路，粒子在荒漠低密度区根本找不到回家的方向。",
            "多尺度噪声铺路，让荒漠粒子也能找到归途",
        ),
        (
            "随着时间逼近零，噪声逐渐退去，分数场露出陡峭精细的双峰峭壁，两千颗噪声粒子稳稳聚拢，精准复原了百分之五十五的真实双峰分布。",
            "低噪声精雕细琢：纯噪声精确复原双峰分布",
        ),
    ],
    "dsm_derivation": [
        (
            "可最棘手的障碍紧接着就来了：训练时我们手里只有样本，根本不知道真实的边缘密度 p t，连真分数都算不出来，神经网络拿什么当标准答案去学？",
            "训练难题：未知真实 p_t，神经网络拿什么学？",
        ),
        (
            "二零一一年文森特接过希瓦里宁的分数匹配，给出了一个载入史册的等价定理：把交叉项用全期望公式展开，未知的边缘真分数，可以无损替换成已知的条件高斯分数，只差一个与参数无关的常数。",
            "去噪分数匹配定理：边缘分数等价条件分数",
        ),
        (
            "而在前向加噪里，给定原图 x 零，加噪后的条件分布就是精确高斯，求导一步算出它的条件分数，恰好等于负的真实噪声除以标准差。",
            "条件高斯精确求导：条件分数正比于负噪声",
        ),
        (
            "把神经网络改写成预测噪声的形式，复杂的分数匹配损失瞬间坍缩成极其简洁的均方误差：猜出刚刚加进去的那团高斯噪声。两项损失之差跨参数恒为一点零一，梯度完全一致。",
            "重参数化绝杀：学预测噪声严格等价于学分数场",
        ),
        (
            "换句话说，D D P M 看似只是在教神经网络把脏图擦干净，背后其实是在用最优雅的方式优化第五集的变分下界，同时精准拟合整张分数场。",
            "擦除噪声即优化变分下界并拟合真实分数场",
        ),
    ],
    "prob_flow_ode": [
        (
            "二零二一年，宋飏团队进一步把分数模型和扩散模型彻底统一，还顺手挖出了一枚硬币的另一面。",
            "2021 统一框架：随机扩散藏着确定性孪生方程",
        ),
        (
            "把反向随机微分方程里的随机噪声彻底拿掉，同时把分数项的系数减半，就得到一条完全确定性的常微分方程，叫做概率流 O D E。",
            "去噪声、分数项减半，即得确定性概率流 ODE",
        ),
        (
            "看同屏真实仿真：左边反向 S D E 走了整整一百步，粒子一边震荡一边纠错；右边概率流 O D E 光滑无抖动，短短二十步就精准还原了五十五点八的右峰比例。",
            "左 SDE 百步震荡，右 ODE 二十步光滑复原",
        ),
        (
            "因为它们每时每刻共享完全相同的边缘概率分布，这套确定性流线让现代加速采样器把出图步数从上千步压到十几步，还能像可逆流模型一样算出精确似然。",
            "共享边缘分布：支撑十步极速出图与精确似然",
        ),
    ],
    "ai_denoising_multiscale": [
        (
            "把这套数学搬进现代图像和视频生成大模型，会看到一种极具美感的自发分工：从粗到细的多尺度雕刻。",
            "AI 生成的底层节奏：从粗到细多尺度雕刻",
        ),
        (
            "高噪声阶段，高频细节早已被淹没，模型先从混沌里捞出全局构图、主体轮廓和低频光影骨架。",
            "高噪声先定低频：确立全局构图与主体骨架",
        ),
        (
            "随着时间走向零，噪声方差持续收缩，分数场逐级解锁中频部件与高频纹理，最后精修出清晰的边缘和质感。",
            "低噪声逐级解锁中高频，精修纹理与清晰边缘",
        ),
        (
            "为了不让百万像素直接算爆显存，Stable Diffusion 和视频生成架构借用第五集的变分自编码器，先压缩进紧凑的潜空间，再在潜空间里运行同一条扩散方程。",
            "借 VAE 压缩至潜空间，让高清图文视频高效扩散",
        ),
    ],
    "cfg_guidance": [
        (
            "但如果只跑无条件去噪，模型只会漫无目的地乱画。怎么让它乖乖听懂你的文字提示词 c 呢？",
            "无条件去噪只会盲画，如何听懂提示词 c？",
        ),
        (
            "掏出第三集的贝叶斯定理，两边取对数再对 x 求梯度：条件分数，刚好等于无条件分数，加上分类器给出的条件梯度。",
            "贝叶斯定理两行拆解：条件分数可分解叠加",
        ),
        (
            "二零二二年，霍和萨利曼斯提出了巧妙的无分类器引导 C F G：不用外挂分类器，只需在训练时偶尔丢掉文字标签，推理时用引导权重 w 放大条件与无条件分数的差值。",
            "CFG 绝招：用权重 w 放大条件与无条件分数差",
        ),
        (
            "看二维真实仿真：权重为零时随机落向双峰各占一半；权重为一精准命中目标峰；权重拉到三点五，分布标准差从零点五四收紧到零点四三，画面更锐利贴题，但也牺牲了一部分多样性。",
            "提高权重 w：保真度锐化收紧，多样性相应收敛",
        ),
    ],
    "rfdiffusion_design": [
        (
            "最后，来到生物医药最震撼的前沿现场：用扩散模型从零设计自然界从未存在过的新药蛋白。",
            "生物医药前沿：从纯噪声从头设计全新蛋白",
        ),
        (
            "过去想设计一个能死死咬住病灶靶点的新蛋白，要靠传统物理能量函数盲筛上万条序列，实验成功率常常连百分之一都不到。",
            "传统物理法盲筛上万序列，命中率常不足 1%",
        ),
        (
            "二零二三年，大卫贝克团队在《自然》发表 R F diffusion：把扩散过程搬进三维刚体空间，对氨基酸坐标加高斯噪声、对朝向加旋转噪声，再从纯噪声云一步步去噪长出贴合靶点的全新骨架。",
            "RFdiffusion：三维刚体空间去噪雕出骨架",
        ),
        (
            "真实湿实验数据令人惊叹：五个治疗靶点每个只测九十五条设计就全部命中，整体实验成功率跃升至百分之十九，比传统方法暴涨近百倍；冷冻电镜实测骨架误差仅零点六三埃，达到原子级精度。",
            "命中率 19% 升百倍，电镜误差 0.63 埃",
        ),
    ],
    "alphafold3_allatom": [
        (
            "紧接着二零二四年，DeepMind 与 Isomorphic Labs 在《自然》推出 AlphaFold 3，做了一个大胆到极点的架构重构。",
            "AlphaFold 3：全面引入全原子扩散模块",
        ),
        (
            "它彻底拆掉了 AlphaFold 2 专为氨基酸定制的刚体结构模块，直接让扩散模型在三维原子坐标的纯噪声云里联合去噪。",
            "抛弃刚体特化框架，直接对全部原子坐标去噪",
        ),
        (
            "因为布朗运动和分数场不在乎原子属于谁，蛋白质、D N A、R N A、金属离子和小分子化学药，第一次被放进同一个概率宇宙里统一建模。",
            "蛋白、核酸与小分子药首次在统一扩散框架合体",
        ),
        (
            "在严苛的 PoseBusters 蛋白配体盲对接基准上，以两埃误差为标准，AlphaFold 3 拿下百分之七十六点四的成功率，大幅甩开传统物理对接软件和上一代深度模型。",
            "盲对接成功率 76.4%，大幅领先传统对接",
        ),
    ],
    "season2_finale": [
        (
            "到这里，第二季《信息、似然与推断》七块拼图全部合龙。似然定下目标，费雪信息划出精度极限，贝叶斯注入先验，香农熵与 K L 散度丈量分布距离。",
            "似然、费雪、贝叶斯与信息熵奠定推断基石",
        ),
        (
            "E M 与变分推断架起隐变量的桥梁，马尔可夫链与朗之万动力学绕开配分函数，最终全部汇入今天的扩散模型：用变分下界训练分数场，用贝叶斯指引方向，把纯噪声逆转成图像与生命分子。",
            "七集思想汇入扩散模型：从纯噪声创造新世界",
        ),
    ],
    "outro": [
        (
            "熵增抹平了万物，而对数密度的梯度，替时间留下了回家的路标。",
            "熵增抹平了万物，对数密度梯度留下回家的路标",
        ),
        (
            "第二季到此圆满收官。下一季我们将踏入生物统计的核心主场：检验、因果与生命科学，从一九二零年代剑桥的一杯下午茶重新出发。这里是钟形之外，我是小西格，第三季见。",
            "钟形之外 · 第二季终章（S2E07）",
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
