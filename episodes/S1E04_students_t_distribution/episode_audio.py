"""Timed narration & studio soundtrack pipeline for S1E04 (Student's t-Distribution)."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cinekit as ck

WORK = HERE / "work"

SCENE_TITLES = {
    "guinness": "1908 · 都柏林酒厂",
    "seeds_hook": "4 颗随机种子的诱惑",
    "wobble": "波动的分母",
    "orthogonal": "高维正交分解",
    "cochran": "旋转不变与 Cochran 定理",
    "chi2_t": "卡方分布与 σ 相消",
    "t_density": "t 分布密度推导",
    "heavy_tails": "幂律肥尾与回归钟形",
    "ai_seeds": "回到 AI 4 种子评测",
    "cushny_1908": "第一例临床 t 检验",
    "phase2_dmd": "9 例罕见病 II 期临床",
    "finale": "结语",
}

# Every tuple: (spoken_text_for_TTS, crisp_subtitle <= 24 chars, optional pause_after)
SCENES = {
    "guinness": [
        ("上一集，我们靠一千道题和中心极限定理，放心地用一点九六画出了置信区间。", "上集用 1,000 题和 1.96 画出区间"),
        ("可如果样本量小到只有四个，这套大样本规则还能站得住脚吗？", "如果样本只有 4 个，1.96 还可靠吗？"),
        ("一九零八年，都柏林的吉尼斯黑啤厂。化学家威廉·西利·戈塞特正为大麦和酵母的质检发愁。受限于酿造周期与成本，每批实验往往只能测出四组数据。", "1908 年都柏林，酒厂每批只测 4 组"),
        ("当时的统计学默认大样本：拿样本标准差替换总体标准差，再直接套正态曲线。戈塞特发现，样本只有四个时，这套做法频频错判。", "小样本硬套正态曲线，在酒厂频频错判"),
        ("一九零六到零七年，酒厂特批他前往伦敦，在卡尔·皮尔逊的实验室进修。皮尔逊刚在一九零零年提出了著名的卡方分布。", "1906 年他师从提出卡方分布的皮尔逊"),
        ("戈塞特先凭直觉推算了小样本比率的分布，又不放心，亲手把三千名罪犯的左手中指长度抄在卡片上，洗牌分成七百五十组，每组四个，逐组核算验证。", "3,000 张卡片洗牌成 750 组验证"),
        ("因为酒厂严禁员工透露商业机密，一九零八年三月，他化名学生，在《生物统计》杂志发表了《均值的可能误差》。这就是今天席卷科学界的学生提分布。", "1908 年化名 Student 发表 t 分布"),
    ],
    "seeds_hook": [
        ("回到今天的大模型与强化学习实验。训练一次模型动辄耗费巨额算力，论文里往往只跑三到五个随机种子。", "现代 AI 算力昂贵，常只跑 3–5 颗种子"),
        ("看这组四颗种子的配对示意数据：改进方案分别比基线高出零点二、零点九、一点一和二点二个百分点。", "4 颗种子配对提升：+0.2 至 +2.2"),
        ("平均提升一点一零，样本标准差零点八三，算出的标准误是零点四一。如果照搬上一集的一点九六，九十五置信区间是正零点二九到正一点九一。", "套用 1.96：[+0.29, +1.91]"),
        ("区间完全没有跨过零，看起来稳赢了。可只有四颗种子时，这个一点九六，真的还能保证百分之九十五的置信度吗？", "区间没跨零，但这把尺子够宽吗？"),
    ],
    "wobble": [
        ("我们做一次两万轮的模拟实验：每轮只从正态总体里抽四个数。", "20,000 轮正态抽样，每轮 n = 4"),
        ("如果上帝把真实的总体标准差西格玛交给我们，标准化后的 Z 统计量会严丝合缝贴在钟形曲线上。", "已知真实 σ 时，Z 严格贴合正态钟形"),
        ("现在遮住西格玛，换回我们自己从四个数里算出的样本标准差 S。直方图立刻变了形：中间矮了一截，两边长出了厚重的尾巴。", "换成样本标准差 S，两侧长出肥尾"),
        ("原因很直观：大样本下，S 几乎锚死在西格玛附近；可样本只有四个时，四个点偶尔会碰巧挤在一小团里，让 S 严重低估真实的波动。", "4 个点偶发聚团，让分母 S 严重偏小"),
        ("分子原本并不夸张，却被一个偏小的分母猛然放大。在两万轮抽样里，T 超过正负四的机会接近百分之三，而在标准正态下，这几乎是万分之零点六的奇迹。", "|T|>4 出现近 3%，正态下仅 0.006%"),
        ("要精确算出这两条尾巴有多厚，我们必须同时看清分子的均值和分母的方差，究竟满足什么联合规律。", "要算肥尾，先看清均值与方差的关系"),
    ],
    "orthogonal": [
        ("接下来这一步，是整个数理统计里最优雅的几何画面。把恩个独立的正态观测，看作恩维空间里的一个向量。", "把 n 个正态样本看作 n 维空间向量"),
        ("先看三维的情形。空间里有一条特殊的对角线，所有坐标都相等，方向就是全一向量。把中心化后的样本向量，向这条对角线作正交投影，落点正好对应样本均值。", "向全 1 对角线投影，落点正是样本均值"),
        ("剩下的残差向量，是每个样本减去样本均值。把残差的所有分量加起来，总和恒等于零，也就是说，残差向量永远严格垂直于全一对角线。", "残差之和恒为零，严格垂直于对角线"),
        ("既然两条边构成直角，勾股定理立刻把总平方和劈成两段：一段沿着对角线，长度平方是恩乘以均值误差的平方；另一段躺在垂直的超平面里，正是计算样本方差的残差平方和。", "勾股定理把总平方和劈成正交两段"),
    ],
    "cochran": [
        ("为什么这里必须要求样本服从正态分布？把每个坐标标准化，得到标准正态向量 Z。它的联合密度只取决于到原点的距离平方，在所有方向上完全球对称。", "标准正态联合密度只看半径：球对称"),
        ("球对称意味着旋转不变。我们构造一个正交矩阵 Q，把第一条坐标轴直接转到全一对角线上，其余恩减一条轴张成那个垂直的残差超平面。", "用正交矩阵 Q 将第一轴转到对角线"),
        ("正交变换不改变向量长度，雅可比行列式绝对值等于一。所以旋转后的新坐标 U1 到 U 恩，依然彼此独立，并且全部服从标准正态。", "旋转后 U1…Un 仍独立同分布于正态"),
        ("奇迹发生了：第一个坐标 U1，展开恰好是标准化的样本均值；其余恩减一个坐标的平方和，由长度守恒恰好等于恩减一乘以样本方差，再除以西格玛平方。", "U1 是均值，其余 n−1 项平方和是方差"),
        ("因为不同坐标 U1 与后面的 U2 到 U 恩相互独立，我们一步证出了两大核心结论：第一，正态样本的均值和样本方差严格相互独立。", "正态样本下，均值与样本方差严格独立"),
        ("第二，残差落在恩减一维超平面里，标准化残差平方和服从自由度为恩减一的卡方分布。这就是科克伦定理最经典的几何本质。", "残差平方和服从自由度 n−1 的卡方分布"),
    ],
    "chi2_t": [
        ("自由度为纽的卡方分布，正是纽个独立标准正态平方之和的分布，由卡尔·皮尔逊在一九零零年引入统计学。", "皮尔逊 1900 年提出卡方分布 χ²"),
        ("现在，把刚刚得到的两个独立构件拼成一个比值：分子是标准正态 Z，分母是卡方除以自由度纽再开根号。", "拼装比值：Z 除以根号下 V 除以 ν"),
        ("把样本均值和样本方差代进去。看分子和分母里那个恼人的未知总体标准差西格玛：它上下精准约掉了！", "未知总体标准差 σ 上下精准约掉"),
        ("剩下的正是我们手里能直接算出的 T 统计量。不管真实总体方差有多大，只要样本来自正态分布，T 的精确分布就只由自由度纽等于恩减一唯一决定。", "T 的分布只由自由度 ν = n−1 决定"),
        ("顺便一提，戈塞特在一九零八年最初用的是小写的 z；后来罗纳德·费雪用刚才的高维几何补全了严格证明，并在一九二五年改写成了今天通用的 t 统计量和自由度恩减一。", "1908 戈塞特提出，1925 费雪定型为 t"),
    ],
    "t_density": [
        ("有了独立的 Z 和 V，我们来完整推出提分布的密度公式，不跳一步。", "由独立的 Z 与 V 零跳步推导 t 密度"),
        ("因为两者独立，联合密度就是正态密度乘以卡方密度。固定 V，把变量 Z 换成 t 乘以根号下 V 除以纽，对应的雅可比因子正好是根号下 V 除以纽。", "作替换 z = t√(v/ν)，补上雅可比因子"),
        ("接着对所有大于零的 V 积分。把两个指数合并起来，括号里自然凑出一加 t 平方除以纽。", "对 v > 0 积分，指数凑出 1 + t²/ν"),
        ("做一个伽马换元：令 U 等于二分之 V 乘以这一整块括号。反解出 V 和微分 dV 代回去，常数项里二的幂次上下精准抵消。", "伽马换元 u = (v/2)(1 + t²/ν)"),
        ("剩下对 U 的积分，恰好是二分之纽加一的伽马函数。整理系数，自由度为纽的提分布密度正式诞生。", "积分化为 Γ((ν+1)/2)，t 密度证毕"),
        ("看它最核心的骨架：一加 t 平方除以纽，再取负的二分之纽加一次方。", "核心骨架：幂律衰减的 t 分布密度"),
    ],
    "heavy_tails": [
        ("把它和标准正态放在同一张图上对比。自由度越低，山峰越矮，两侧的尾巴就翘得越高。", "自由度越低，峰越矮、两侧尾巴越厚"),
        ("把纵轴换成对数刻度，本质差别一览无余：正态尾巴是指数平方级断崖跌落，而提分布是多项式幂律衰减。自由度等于一时，它退化成柯西分布，尾巴肥到连期望都不存在。", "对数轴下：正态指数断崖 vs t 幂律肥尾"),
        ("肥尾直接改变了百分之九十五置信区间的乘数。自由度为三时，临界值从一点九六暴涨到三点一八二，区间整整拉宽了一点六二倍。", "ν=3 临界值 3.182，区间宽 1.62 倍"),
        ("随着样本量增大，自由度趋向无穷，括号的一加 t 平方除以纽的负二分之纽次方，恰好收敛回 e 的负二分之 t 平方。提分布重新融回钟形，无缝接回上一集的大样本世界。", "ν 趋于无穷，t 分布收敛回标准正态"),
    ],
    "ai_seeds": [
        ("现在带着三点一八二，回到开场那组四颗随机种子的模型对比。", "把 3.182 带回开场的 4 颗随机种子"),
        ("平均提升还是一点一零，标准误还是零点四一。刚才误套一点九六，区间停在零点二九到一点九一，看似稳赢；换成自由度为三的提分位数三点一八二，区间立刻撑宽到负零点二二到正二点四二。", "换用 t 临界值：−0.22 到 +2.42"),
        ("零被包进来了。四颗种子里的数据波动，还不足以断言改进方案真正更强。", "区间跨过零，尚不足以断言模型更强"),
        ("在四样本正态抽样下，硬套一点九六的理论覆盖率其实只有百分之八十五点五，假阳性率飙升到百分之十四点五，几乎是名义水平的整整三倍；换回提分布，覆盖率才精准回到百分之九十五。", "n=4 误套 1.96 覆盖率跌至 85.5%"),
        ("二零一八年，亨德森与科拉斯等学者相继指出，深度强化学习论文普遍只跑三到五颗随机种子，极易把随机波动误读成算法突破。样本越少，就越不能偷懒借用大样本的尺子。", "仅跑 3–5 颗种子，极易误判随机波动"),
    ],
    "cushny_1908": [
        ("事实上，提分布诞生那天，第一个实战舞台就在医学临床。", "t 分布的首个实战舞台就在临床医学"),
        ("一九零八年论文里，戈塞特直接分析了库什尼和皮布尔斯在一九零五年发表的安眠药配对实验：一共只有十位患者，分别记录两种药物带来的额外睡眠时长。", "1908 原论文：10 位患者安眠药配对"),
        ("每位患者算一次配对差值，十个人的平均增幅是一点五八小时，无偏标准差一点二三，标准误零点三八九，算出提值高达四点零六。", "平均多睡 1.58 小时，t = 4.06"),
        ("自由度为九，查表得临界值二点二六二。九十五置信区间是正零点七零到正二点四六小时，比正态算出的更诚实，却依然稳稳落在零的右侧。这是人类历史上第一例临床配对提检验。", "95% 区间：[+0.70, +2.46] 小时"),
    ],
    "phase2_dmd": [
        ("一百一十六年后，这个困境在现代新药研发里依然无处不在。", "116 年后，小样本依然是新药研发常态"),
        ("上一集的肺康复研究回顾了八百一十五位患者；但到了罕见病的一期或二期早期临床，受限于患者稀少与伦理安全，全组往往只有十几甚至个位数受试者。", "罕见病 I/II 期常只有个位数受试者"),
        ("比如二零二四年发表于《公共科学图书馆·综合》的一项二期开放标签临床试验，评估反义寡核苷酸新药 ATL1102 治疗杜氏肌营养不良，全组仅入组九名不能行走的患儿。", "2024 DMD II 期试验：仅 9 名患儿"),
        ("九位患者只有八个自由度，提临界值升至二点三零六，把不确定区间拉宽了将近一成八。论文报告，停药四周后，靶向免疫细胞平均反弹零点四零，百分之九十五置信区间为零点零五到零点七四，提示了预期的药效学信号。", "均值 +0.40，区间 0.05–0.74"),
        ("但生物统计还要多问两句：第一，提分布依赖差值近似正态，样本这么小时必须逐个检查离群值和偏态，必要时换成非参数秩检验或置换检验；第二，早期单臂试验只为判断值不值得往前推进，最终疗效依然要交给随机对照三期临床来裁决。", "小样本须核查正态性，并靠 III 期确证"),
    ],
    "finale": [
        ("从都柏林的四杯黑啤，到高维空间的球对称旋转，再到今天的几颗随机种子与九位罕见病患儿。", "从四组酒厂质检，到 AI 与罕见病临床"),
        ("样本越少，越要对未知留出宽容的尾巴。这里是钟形之外，我是小西格，我们下集见。", ""),
    ],
}


def build_raw_segments():
    segments = []
    for scene, cues in SCENES.items():
        for step, (text, subtitle) in enumerate(cues):
            is_last_in_scene = step + 1 == len(cues)
            segments.append(
                {
                    "id": f"{scene}_{step:02d}",
                    "scene": scene,
                    "step": step,
                    "text": text,
                    "subtitle": subtitle,
                    "pause_after": 0.62 if is_last_in_scene else 0.34,
                }
            )
    segments[-1]["pause_after"] = 2.60
    return segments


def synthesize_voice():
    segments = build_raw_segments()
    # Pre-flight glyph check on every subtitle and chapter title before calling TTS
    texts_to_check = [s["subtitle"] for s in segments if s["subtitle"]] + list(SCENE_TITLES.values())
    glyph_issues = ck.check_text_glyphs(texts_to_check)
    if glyph_issues:
        for iss in glyph_issues:
            print("GLYPH FAIL:", iss)
        raise SystemExit(1)

    voice, rate = "zh-CN-YunyangNeural", "-3%"
    voice_dir = WORK / "voice"
    voice_manifest = voice_dir / "audio_manifest.json"
    takes = {}
    if voice_manifest.is_file():
        archive = json.loads(voice_manifest.read_text(encoding="utf-8"))
        if (archive.get("voice"), archive.get("rate")) == (voice, rate):
            for cue in archive.get("segments", []):
                if Path(cue["file"]).is_file():
                    takes[cue["text"]] = cue

    new_cues = [cue for cue in segments if cue["text"] not in takes]
    if new_cues:
        print(f"[S1E04] Synthesizing {len(new_cues)} narration cues via Edge-TTS ({voice}, {rate})...", flush=True)
        recorded = ck.generate_voiceover(new_cues, voice_dir, voice=voice, rate=rate)
        for cue in recorded["segments"]:
            takes[cue["text"]] = cue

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
    print(f"[S1E04] Voiceover manifest ready: {len(segments)} cues, total {manifest['total_duration']:.2f}s.", flush=True)
    return manifest


def mix_audio():
    manifest_path = WORK / "audio_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_m4a = WORK / "soundtrack.m4a"
    print(f"[S1E04] Synthesizing studio BGM & sidechain mastering -> {out_m4a}", flush=True)
    ck.mix_soundtrack(manifest, out_m4a, bgm_idle_gain=0.26, bgm_ducked_gain=0.082)
    print(f"[S1E04] Soundtrack complete -> {out_m4a}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice-only", action="store_true")
    parser.add_argument("--mix-only", action="store_true")
    parser.add_argument("--check-glyphs", action="store_true")
    args = parser.parse_args()

    if args.check_glyphs:
        segs = build_raw_segments()
        texts = [s["subtitle"] for s in segs if s["subtitle"]] + list(SCENE_TITLES.values())
        issues = ck.check_text_glyphs(texts)
        print("Glyph issues:", len(issues))
        for i in issues:
            print(i)
        max_len = max(len(s["subtitle"]) for s in segs)
        print(f"Total cues: {len(segs)}, max subtitle len: {max_len}")
        for s in segs:
            if len(s["subtitle"]) > 24:
                print("LONG SUB:", s["id"], len(s["subtitle"]), s["subtitle"])
        return

    if args.mix_only:
        mix_audio()
        return

    synthesize_voice()
    if not args.voice_only:
        mix_audio()


if __name__ == "__main__":
    main()
