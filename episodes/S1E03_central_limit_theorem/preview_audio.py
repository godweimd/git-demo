"""Produce the S1E03 preview's timed narration and soundtrack."""

from pathlib import Path

import cinekit as ck

WORK = Path(__file__).resolve().parent / "work" / "preview"

# The number is the visual step within its scene.
CUES = [
    ("score", 0, "同样一千道题，模型 A 答对了百分之八十。", "同样一千道题，模型 A 答对 80%"),
    ("score", 1, "模型 B 答对百分之八十点六。", "模型 B 答对 80.6%"),
    ("score", 2, "只差零点六个百分点。再抽一千道题，还会是 B 赢吗？", "换一批题，B 还会领先吗？"),
    ("coins", 0, "先换成硬币。每轮掷十次。如果出了六次正面，这轮就记百分之六十。", "每轮只记一个数：正面比例"),
    ("coins", 1, "重复很多轮，画出直方图。现在把每轮增加到一百次。", "重复抽样，画出每轮的结果"),
    ("coins", 2, "再增加到一千次。横轴没动，结果越来越挤向百分之五十。", "每轮次数增加，波动变小"),
    ("variance", 0, "这团点到底有多宽？先把每一次观测减去总体均值。", "先把每一次观测减去总体均值"),
    ("variance", 1, "平均误差，是这些误差加起来，再除以样本数。平方后，分母就是样本数的平方。", "取平均再平方，分母得到 n²"),
    ("variance", 2, "展开分子，可以画成一个方格。对角线是每次误差自己的平方。", "对角线是每次误差自己的平方"),
    ("variance", 3, "其他格子是两次不同误差的乘积。因为独立，乘积的期望等于两个期望相乘。", "两次独立误差，乘积期望可以拆开"),
    ("variance", 4, "每次误差的期望都是零。其他格子就全消掉了，只剩下对角线。", "交叉项归零，只剩对角线"),
    ("variance", 5, "对角线有恩个方差，除以恩的平方，得到均值的方差。", "n 个方差除以 n²"),
    ("variance", 6, "再开平方，均值的标准差，就是西格玛除以根号恩。", "均值的标准差是 σ 除以根号 n"),
    ("zoom", 0, "比如每轮一百次，均值的标准差就是五个百分点。", "每轮 100 次，标准差是 5 个百分点"),
    ("zoom", 1, "把百分之五十移到零，用五个百分点做一格，百分之五十五就移到一。", "55% 距离中心恰好一个标准差"),
    ("zoom", 2, "对每一档都这样换刻度。三张图慢慢靠近同一条钟形曲线。", "按各自的标准差拉伸横轴"),
    ("function", 0, "为什么偏偏是这条钟形？先把硬币的正反面标准化成正一和负一。", "正反面标准化成 +1 和 −1"),
    ("function", 1, "让两根箭头分别转过正负同一个角度，再取平均。竖直分量抵消，留下余弦。", "两根箭头取平均，留下余弦"),
    ("function", 2, "独立样本相加，特征函数能拆成乘积。每项分到的是原角度除以根号恩。", "独立性把和的特征函数拆成乘积"),
    ("function", 3, "把余弦展开。二阶项是负的角度平方，除以二恩。", "余弦展开后，二阶项缩到 1/n"),
    ("function", 4, "取对数，把外面的恩拉下来，再取回指数。这就是标准正态的特征函数。", "取对数，把外面的 n 拉下来"),
    ("result", 0, "回到开场。每道题先做配对差，就能估计平均分差的抽样波动。", "同一道题，先做配对差"),
    ("result", 1, "这组示意数据的区间从负一点四二，到正二点六二个百分点。", "近似 95% 置信区间"),
    ("result", 2, "它跨过了零。这点领先，还不足以判断谁在这类任务上得分更高。", "区间跨过零，结果还有不确定性"),
]


def main():
    segments = [
        {
            "id": f"{scene}_{step}",
            "scene": scene,
            "step": step,
            "text": text,
            "subtitle": subtitle,
            "pause_after": 2.6 if index == len(CUES) - 1 else 0.35,
        }
        for index, (scene, step, text, subtitle) in enumerate(CUES)
    ]
    manifest = ck.generate_voiceover(
        segments, WORK, voice="zh-CN-YunyangNeural", rate="-3%", opening_silence=0.8
    )
    ck.mix_soundtrack(
        manifest, WORK / "soundtrack.m4a", bgm_idle_gain=0.30, bgm_ducked_gain=0.09
    )
    print(f"Preview narration: {manifest['total_duration']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
