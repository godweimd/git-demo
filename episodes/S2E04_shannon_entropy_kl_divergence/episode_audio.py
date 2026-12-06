"""Timed narration and soundtrack mixing for S2E04: Shannon Entropy & KL Divergence.

Usage (from repository root):
    python -m episodes.S2E04_shannon_entropy_kl_divergence.episode_audio --check-only
    python -m episodes.S2E04_shannon_entropy_kl_divergence.episode_audio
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
            "一九零二年，美国物理学家吉布斯在统计力学里，写下了一个关于熵的不等式。",
            "1902 年，吉布斯在统计力学写下熵不等式",
        ),
        (
            "四十六年后，一九四八年，三十二岁的克劳德·香农在贝尔实验室发表《通信的数学理论》，第一次把信息变成了一个可以用比特来算的数。",
            "1948 年，香农用比特严格定义信息熵",
        ),
        (
            "仅仅三年后，库尔贝克和莱布勒用同一把尺子，量出了两个概率分布之间究竟差了多少，这就是今天无处不在的 K L 散度。",
            "1951 年，库尔贝克与莱布勒提出 KL 散度",
        ),
        (
            "从电报电缆，到给大模型套上对齐的缰绳，再到给单细胞测干性，背后都是同一个方程。今天我们从头把它推出来。",
            "从电报到 LLM 与单细胞：今天从头推导",
        ),
    ],
    "coding_puzzle": [
        (
            "先看一个传信的小问题。假如有四个符号 A、B、C、D，最省事的做法是每个都用两位二进制，平均每传一个符号花两个比特。",
            "四个符号等长编码：平均每个花 2.00 bit",
        ),
        (
            "但如果 A 一半时间都出现，B 占四分之一，C 和 D 各占八分之一呢？给高频的 A 只分配一位零，其余依次加长，平均码长立刻降到一点七五比特。",
            "按频率 P 编码：平均码长降到 1.75 bit",
        ),
        (
            "现在反过来：如果真实分布还是 P，你却错当成相反的分布 Q 来设计编码，把最长的三位给了最常出现的 A，平均码长会暴涨到二点六二五比特。",
            "用错分布 Q 编码：码长飙到 2.625 bit",
        ),
        (
            "比起最优的一点七五，每传一个符号白白多花了零点八七五比特。这笔因为猜错分布多付的学费，就是 K L 散度。",
            "白白多花的 0.875 bit，正是 KL 散度",
        ),
    ],
    "shannon_entropy": [
        (
            "为什么最优码长正好是负对数概率？因为信息量要满足两条直觉：越稀罕的事越意外；两件独立的事同时发生，概率相乘，但信息量必须相加。",
            "两条公理：越稀罕越意外，独立则相加",
        ),
        (
            "把乘法变成加法的连续函数只有对数。所以单个事件的自信息，就是负的以二为底的对数概率，单位叫比特。",
            "乘法变加法：自信息只能是 -log2 p",
        ),
        (
            "把所有可能结果的自信息，按各自的概率求平均，就得到香农熵 H P。它衡量一个随机源平均有多不确定，也是无损压缩压不破的下限。",
            "求期望得香农熵 H(P)：无损压缩的底线",
        ),
        (
            "看抛硬币的二元熵曲线：如果硬币必定朝上，概率是一，完全没有悬念，熵是零；五五开时最难猜，熵达到最高点，恰好一比特。",
            "二元熵凹曲线：五五开最难猜，峰值 1 bit",
        ),
    ],
    "cross_entropy_kl": [
        (
            "现在正式写出交叉熵。真实世界按分布 P 出牌，但你按自己猜测的分布 Q 分配码长，算出的平均码长就是交叉熵 H P Q。",
            "交叉熵 H(P,Q)：按分布 Q 编码的平均长度",
        ),
        (
            "把它减去真实熵 H P，整理进同一个对数里，得到的就是 K L 散度：p i 乘以 log p i 除以 q i 的求和。",
            "减去真实熵 H(P)，即得 KL 散度定义",
        ),
        (
            "回到刚才四个符号：二点六二五的交叉熵，严丝合缝拆成两段：一点七五是数据本身的不确定性，零点八七五是你用错模型的额外代价。",
            "2.625 = 1.750(熵) + 0.875",
        ),
        (
            "这也就彻底接上了第二季第一集：真实分布 P 固定时，H P 是常数。训练大模型最小化交叉熵，本质上就是在把模型拉向真实分布的 K L 散度。",
            "P 固定时，最小化交叉熵等价于最小化 KL",
        ),
    ],
    "gibbs_proof": [
        (
            "凭什么用错分布，平均码长就一定不会比最优的更短？这需要一个零跳步的证明，叫吉布斯不等式。",
            "如何严格证明用错分布绝不会更省？",
        ),
        (
            "全部秘诀藏在右边这条切线里：自然对数曲线严格向上凸，永远压在点一零处的切线 u 减一下方，只有 u 等于一时刚好相切。",
            "切线几何：ln u ≤ u-1，u=1 相切",
        ),
        (
            "把负的 K L 散度写成 p i 乘以自然对数 q i 比 p i，把 q i 比 p i 当作 u 代入切线不等式，展开后 p i 刚好约掉。",
            "令 u=q/p 代入切线不等式，展开约去 p",
        ),
        (
            "剩下的就是 q i 之和减去 p i 之和，两个概率分布各自加起来都是一，一减一等于零。两边变号，K L 散度永远大于等于零。",
            "求和得 1-1=0，故 D_KL ≥ 0",
        ),
        (
            "等号成立当且仅当每一项的比值都是一，也就是 P 和 Q 完全一致。顺手还能推一个大结论：拿 Q 当均匀分布，立刻得到均匀分布的熵最大。",
            "仅 P=Q 取等；顺推：均匀分布熵最大",
        ),
    ],
    "kl_asymmetry": [
        (
            "注意一个关键细节：K L 叫散度，不叫距离，因为它不对称。拿零点八和零点五这两个简单分布一算，正着算是零点二七八，反着算是零点三二二。",
            "KL 不对称：0.278 ≠ 0.322",
        ),
        (
            "把 P 和 Q 的顺序换一换，优化出来的模型性格会截然相反。来看用一条单峰高斯 Q 去逼近双峰分布 P。",
            "调换 P 与 Q 顺序，拟合性格截然相反",
        ),
        (
            "最小化前向 K L 时，只要真实 P 有概率而 Q 给零，惩罚就爆到无穷大。所以 Q 不敢漏掉任何一块，只好拉宽自己，把两个峰勉强盖住。",
            "前向 KL：不敢漏掉任一峰，被迫拉宽覆盖",
        ),
        (
            "最小化反向 K L 时，轮到 Q 自己当权重：只要 Q 敢把概率放到 P 几乎为零的谷底，就会挨重罚。于是 Q 宁可放弃另一边，精准锁定一个峰。",
            "反向 KL：绝不踩进禁区，精准锁定单峰",
        ),
        (
            "记住这个不敢踩进禁区的性格，一会儿给大模型套缰绳，用的正是反向 K L。",
            "记住“不踩禁区”：大模型对齐正是反向 KL",
        ),
    ],
    "mutual_info": [
        (
            "K L 散度还能干另一件大事：衡量两个变量有多相关。把联合分布和独立乘积放进 K L 散度里，得到的就是互信息 I X Y。",
            "联合分布与独立乘积的 KL，就是互信息",
        ),
        (
            "在信息论的韦恩图里，左边圆是 X 的熵，右边圆是 Y 的熵，中间重叠的那一块就是互信息：知道 Y 以后，X 的不确定性减少了多少。",
            "信息论韦恩图：重叠区域即互信息 I(X;Y)",
        ),
        (
            "因为互信息本质上是个 K L 散度，用刚才的吉布斯不等式立刻知道它永远非负，而且等于零当且仅当 X 和 Y 完全独立。",
            "由 Gibbs 不等式：I(X;Y) ≥ 0",
        ),
        (
            "比起线性相关系数，互信息能捕捉任意非线性依赖，也是第四季对比学习里 InfoNCE 损失的理论地基。",
            "捕捉任意非线性依赖，为对比学习奠基",
        ),
    ],
    "rlhf_hacking": [
        (
            "七十多年后，香农和库尔贝克的公式，跑进了大语言模型的对齐现场。预训练完的模型先做指令微调，得到参考策略派 ref。",
            "大模型对齐起点：微调后的参考策略 π_ref",
        ),
        (
            "为了让模型更符合人类偏好，R L H F 会先训一个代理奖励模型给回答打分，再用强化学习把策略往高分方向推。",
            "RLHF 用代理奖励模型打分，推动策略更新",
        ),
        (
            "问题在于，代理模型并不完美。在参考模型很少踏足的分布外区域，往往藏着能骗出超高分的漏洞，这就是奖励黑客。",
            "分布外藏着虚假高分漏洞：奖励黑客",
        ),
        (
            "如果只顾着最大化代理分数，不加任何约束，策略就会一头冲进漏洞区：代理分一路狂飙，真实回答却退化成胡言乱语甚至乱码复读。",
            "若无约束：代理分飙升，真实质量崩塌",
        ),
    ],
    "kl_leash": [
        (
            "解法简单又克制：在目标函数里减去贝塔倍的反向 K L 散度，这就是给大模型套上的缰绳。",
            "目标减去 β·KL(π_θ‖π_ref) 缰绳",
        ),
        (
            "刚才讲过，反向 K L 最怕踩进参考分布几乎为零的禁区。策略只要想钻进分布外漏洞，K L 惩罚立刻剧烈反弹，把它拽回来。",
            "反向 KL 严防踩进禁区，拽回偏离策略",
        ),
        (
            "看这条过优化仿真曲线，横轴是策略偏离的 K L 散度。代理分一直在涨，但真实质量是一条先升后崩的拱形。",
            "横轴为 KL：代理分猛涨，真实分先升后崩",
        ),
        (
            "贝塔太大，缰绳拴死，模型原地踏步；贝塔太小，脱缰冲进乱码区；只有在恰当的贝塔下，策略稳稳停在真实质量的最高峰。",
            "选对 β：在参考分布附近稳稳登顶真实峰",
        ),
    ],
    "dpo_bridge": [
        (
            "这根 K L 缰绳还带来一个意外的数学礼物。把带 K L 惩罚的 R L H F 目标整理一下，竟然可以化成最小化策略到某个目标分布的 K L 散度。",
            "带 KL 的 RLHF 可化为单次 KL 最小化",
        ),
        (
            "再用一次吉布斯不等式，K L 为零就是唯一最优解：最优策略等于参考策略乘以奖励除以贝塔的指数，再除以归一化常数 Z。",
            "再由 Gibbs 不等式，直接写出闭式最优策略",
        ),
        (
            "把式子倒过来解出奖励 r，会发现最优策略和对参考策略的对数比值，本身就藏着奖励函数。",
            "反解式子：语言模型自己就隐含着奖励函数",
        ),
        (
            "放到人类偏好的好坏回答差值里，最难算的归一化常数 Z 刚好一加一减消掉。这就是二零二三年 D P O 的核心：省去强化学习采样，直接优化策略。",
            "偏好作差消去 Z(x)：一步直达 DPO 算法",
        ),
    ],
    "single_cell": [
        (
            "最后回到生命科学现场。在一张单细胞转录组测序图谱里，怎么不靠人工标记，一眼认出谁是最原始的干细胞？",
            "单细胞测序里，怎么定量认出原始干细胞？",
        ),
        (
            "把一个细胞里几千个基因的表达量归一化，让它们加起来等于一，这个细胞本身就是一条概率分布，可以算出它的香农熵。",
            "把细胞基因表达归一化，算出转录组香农熵",
        ),
        (
            "在示意模拟里看发育轨迹：原始干细胞保留着多种分化可能，许多基因广谱低表达，分布平缓，归一化熵接近一点零。",
            "干细胞广谱表达、潜能未定：信息熵最高",
        ),
        (
            "随着细胞走向祖细胞、最终分化成成熟功能细胞，绝大部分转录资源集中到少数特化基因，前三个基因就占去八成以上，信息熵一路骤降。",
            "终末分化专注少数特化基因：信息熵骤降",
        ),
        (
            "从 Stem I D、SCENT 到 CytoTRACE，信息熵与转录多样性正在帮助生信学者无需先验标签，直接定位发育起点与肿瘤干性细胞。",
            "信息熵正用于无标签定位干细胞与发育起点",
        ),
    ],
    "takeaway": [
        (
            "把整集收拢到一张图里。香农熵量的是未知的底线，K L 散度量的是偏离的代价，互信息量的是变量之间打破独立的联系。",
            "熵量未知底线，KL 量偏离代价，互信息量依赖",
        ),
        (
            "同一个由切线不等式护航的公式，串起了通信编码、大语言模型对齐，也串起了单细胞从混沌走向分化的生命秩序。",
            "同一条数学骨架，贯通通信、AI 与生命发育",
        ),
    ],
    "outro": [
        (
            "熵衡量未知的广度，K L 衡量偏离的代价。",
            "熵衡量未知的广度，KL 衡量偏离的代价",
        ),
        (
            "下一集，我们把今天刚推出来的 K L 非负性拿去拆解似然函数，推导出 E M 算法与变分推断的 ELBO。这里是钟形之外，我是小西格。",
            "钟形之外 · 第二季第四集",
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
