# 视频简介与发布文案 · S5E08

- **对应成片**：`S5E08_三个因素八种搭配做四种能看出什么_试验设计_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 13:04 / 783.58s · 158.0 MB · 内嵌 10 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：三个因素有八种搭配，做四种能看出什么？从费雪三原则到正交表 L4(2³) 的混杂与独立重复
- **备选标题 1**：试验做一半就能排主次，代价是什么？手算极差 10、6、2，看懂正交表混杂与饱和方差分析
- **备选标题 2**：好统计始于收数据之前：重复、随机、区组与正交试验设计全推导（数理统计专题第 8 集收官）
- **副标题**：钟形之外 S5E08 · 试验设计与正交表（数理统计专题第 8 集收官）
- **抖音标题**：三个因素八种搭配，只做四种能看出什么？

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

贯穿前七集的 54 人三中心随机试验，为什么一开始就要在三家中心里为每组均衡安排 6 人？当面对三个二水平因素共 8 种全因子搭配时，只做正交表 $L_4(2^3)$ 的 4 种组合，究竟能看出什么、又会丢掉什么？这一集是《钟形之外》数理统计专题《从样本到结论》第 8 集收官篇（对应教材第 12 章 §12.1–§12.4）：和小 σ 一起从 1935 年费雪《试验设计》的三原则出发，走进三维立方体里的内接正四面体，手算极差 `10, 6, 2`，拆穿 $C \equiv -A \times B$ 混杂与饱和设计 $df_e = 0$ 陷阱，再通过独立重复解锁纯误差与 $F$ 检验，并落地到大模型 RAG 配置筛选与荧光成像细胞计数校准，最后串联全部八集专题地图。

**本集内容**
- **历史与三原则（§12.1）**：回看 54 人三中心试验的反面混杂案例，借 1935 年费雪《试验设计》拆解重复、随机化与局部控制（区组化）三条铁律。
- **正交表与极差分析（§12.2–§12.3）**：在 $2^3 = 8$ 全因子立方体中点亮 $L_4(2^3)$ 内接正四面体，验证整齐可比与均衡分散（$\pm 1$ 编码下任意两列内积为 0）；对响应 `(10, 14, 18, 26)` 手算水平均值与极差 `R = (10, 6, 2)`，排序 $A > B > C$ 并给出候选最优 `A2B2C1`。
- **混杂与饱和陷阱（§12.4）**：将水平编码为 $-1/+1$，展示 $C$ 列与 $-A\times B$ 列完全等价，并用两个截然不同却在 4 点上同产 `(10, 14, 18, 26)` 的世界揭示主效应与交互混杂；推演单次重复正交分解 $100 + 36 + 4 = 140$ 占满全部 3 个自由度（$df_e = 0$，误差均方 $0/0$），随后加入 $r = 2$ 次独立重复（$N = 8$）拆出纯误差 $MS_e = 5.0$（$df_e = 4$），在 $F_{1,4}$ 分布（临界值 `7.709`）上得出 $F_A = 40.0$、$F_B = 14.4$ 显著而 $F_C = 1.6$ 不显著，并说明留空列估误差需假设无交互的前提。
- **AI 映射**：用 $L_4(2^3)$ 筛选大模型 RAG 流水线三项二水平开关（检索重排、上下文长度、提示词模板），4 套得分 `68%, 71%, 77%, 84%`（效应差 `+11.0%, +5.0%, -2.0%`）；对未测组合 `(开, 16k, 结构化)` 补做验证试验，实测 `86%` 高于加性预测 `82%`，演示正交筛选配验证试验破解混杂。
- **生统落地与专题收官**：在 54 人试验入组前用 $L_4(2^3)\times 2$ 独立重复校准荧光成像计数流程（曝光、平滑、阈值），方差分析（$MS_e = 5.0$）得 $F_A = 40.0$、$F_B = 14.4$、$F_C = 6.4$，对未测最优组合 `A2B1C1` 补做 2 次验证实测 `[89, 91]`（均值 `90.0`）；结尾串联 S5E01–S5E08 八集路线图。

关键公式：
$$C \equiv -A \times B, \qquad F_j = \frac{MS_j}{MS_e} \sim F(1,\, df_e)$$

**章节时间戳**
00:00 从三中心区组，到八个组合的难题
01:00 §12.1 试验设计三原则：重复、随机、区组
02:08 §12.2 从 8 点全因子到正交表 L4(2³)
03:33 §12.3 直观极差分析：手算 10、6、2
04:55 省掉一半试验的代价：C 与 A×B 混杂
06:24 §12.4 为什么饱和正交表算不出 F 值？
07:36 加入独立重复：拆出纯误差与 F 检验
09:08 AI 对照：三项二水平配置的快速筛选
10:27 生统落地：曝光、平滑与阈值的正交校准
12:03 全集收束与《从样本到结论》完结地图

**参考资料**
- 高祖新、言方荣 主编，《概率论与数理统计》（第 2 版），南京大学出版社，2020 年，ISBN 9787305236167，第 12 章 §12.1–§12.4。[教材备案](https://fgxk.cpu.edu.cn/_upload/article/files/08/a7/712c75d643648d651520af0f10cb/567b9122-3f6e-4d9f-bfcf-40a02feac0cd.pdf#page=14) · [同 ISBN 电子书试读](https://www.sanmin.com.tw/product/eXrossPreview/2222221196821)
- R. A. Fisher (1935), *The Design of Experiments*, Oliver and Boyd, Edinburgh.
- C. R. Rao (1947), *Factorial experiments derivable from combinatorial arrangements of arrays*, *Supplement to the Journal of the Royal Statistical Society*, 9(1), 128–139. https://doi.org/10.2307/2983576
- G. E. P. Box, J. S. Hunter & W. G. Hunter (2005), *Statistics for Experimenters* (2nd ed.), Wiley.

**数据与素材声明**
- 教学虚构算例与模拟：贯穿本专题的 54 人三中心随机试验结构、$L_4(2^3)$ 核心响应 `(10, 14, 18, 26)` 与独立重复 `(9,11), (12,16), (17,19), (24,28)`、AI RAG 三配置筛选得分（`68%, 71%, 77%, 84%` 及验证 `86%`）以及荧光成像细胞计数校准仿真数据（`[79,81], [68,72], [85,87], [82,86]` 及验证 `[89,91]`）均为教学示意算例，全部极差、平方和、$F$ 值与精确 $p$ 值经 `sim_check.py` 数值核验。
- 历史肖像（经裁切与统一暖银单色调羽化处理）：
  - Ronald A. Fisher（1913 年，作者佚名，Wikimedia Commons [File:Youngronaldfisher2.JPG](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)，Public Domain 公有领域），复用 S5E01 资产。
- 其余纯黑舞台动态图形、3D 立方体投影、数学公式与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 数理统计专题《从样本到结论》第 8 集收官篇（S5E08）
- 上一集：S5E07 · 相关有多强，回归线又能预测多准？（相关分析与回归分析）
- 关联旧集：S1E05（费雪、方差分析与 F 分布）、S3E01（女士品茶与假设检验）、S5E06（方差分析与多重比较）
- 真正严谨的结论，从来不是事后算出来的，而是从设计第一个试验开始就埋下了秩序——小 σ 感谢一路同行，我们下个专题见。

---

## B 站投稿简介

为什么 54 人三中心试验要在每家中心每组均衡排 6 人？三个二水平因素共 8 种搭配，只做正交表 L4(2³) 的 4 种能看出什么，又会付出什么代价？本集是《钟形之外》数理统计专题《从样本到结论》第 8 集收官（对应教材第 12 章 §12.1–§12.4）：从 1935 年费雪三原则出发，在 3D 立方体里点亮内接正四面体 L4(2³)，手算极差 10、6、2，拆解 C 与 -A×B 混杂和饱和表 df=0 陷阱，用独立重复解锁纯误差均方 5.0 与 F 检验，并落地到大模型配置筛选与荧光成像测量校准，最后串联八集完整路线图。

章节时间戳

参考：高祖新、言方荣《概率论与数理统计》第 2 版（南京大学出版社，2020）第 12 章；R. A. Fisher (1935)；C. R. Rao (1947)；Box, Hunter & Hunter (2005)。
声明：54 人三中心试验、L4(2³) 核心数据 (10,14,18,26)、AI 配置筛选与成像校准均为教学示意/仿真算例并经 sim_check.py 核验；R. A. Fisher 1913 年肖像（作者佚名，公有领域）引自 Wikimedia Commons；动画由 cinekit 纯 Python 渲染。

---

## 三、英文简介（YouTube）

Throughout our *From Samples to Conclusions* series, a 54-participant three-center randomized trial carried us across sampling, estimation, hypothesis testing, ANOVA, and regression. For Episode 8—the series finale—Little σ and I step back to the very beginning: why balance 6 participants per arm inside every center, and when facing three two-level factors ($2^3 = 8$ runs), what can an $L_4(2^3)$ orthogonal array reveal in just 4 runs—and what does cutting the experiment in half cost you? Starting from R. A. Fisher's 1935 principles of experimental design, we visualize $L_4(2^3)$ as an inscribed regular tetrahedron inside the factorial cube, work through the range calculation `(10, 6, 2)`, uncover the exact aliasing $C \equiv -A \times B$ with two indistinguishable worlds, explain why a saturated 4-run table hits a $0/0$ error mean square, and show how independent replication unlocks pure error and valid $F$-tests—followed by an LLM RAG config-screening example, a biostatistics imaging calibration workflow, and our full 8-episode series map.

**What We Cover**
- **Three Principles (§12.1)**: Contrasting a confounded center-by-arm layout against Fisher's replication, randomization, and blocking (local control).
- **Orthogonal Array & Range Analysis (§12.2–§12.3)**: Selecting 4 symmetric vertices of the $2^3$ cube to form $L_4(2^3)$ (balanced levels and zero inner products under $\pm 1$ coding); computing level means and ranges $R = (10, 6, 2)$ from `(10, 14, 18, 26)` to rank $A > B > C$ and propose candidate `A2B2C1`.
- **Aliasing & Saturated ANOVA (§12.4)**: Showing $C \equiv -AB$ and two distinct models—pure main effects vs. pure $AB$ synergy—producing identical outputs `(10, 14, 18, 26)`; breaking down $SS_T = 100 + 36 + 4 = 140$ ($df_e = 0$); adding $r = 2$ independent replicates ($N = 8$) to isolate pure error $MS_e = 5.0$ ($df_e = 4$) and evaluate $F_A = 40.0$, $F_B = 14.4$, $F_C = 1.6$ against $F_{0.05}(1, 4) = 7.709$, plus the no-interaction assumption behind empty-column error estimates in larger arrays such as $L_8(2^7)$.
- **AI Screening Application**: Screening 3 binary RAG knobs (reranker, context length, prompt template) in 4 runs (`68%, 71%, 77%, 84%`; effects `+11.0%, +5.0%, -2.0%`) and running a confirmation test on the untested `(On, 16k, Structured)` combo—scoring `86%` vs. additive prediction `82%` to catch $C \times AB$ aliasing.
- **Biostatistics Calibration & Series Map**: Calibrating fluorescence cell-counting exposure, smoothing, and threshold with $L_4(2^3) \times 2$ replicates ($F_A = 40.0$, $F_B = 14.4$, $F_C = 6.4$; confirmation run on untested `A2B1C1` yields `[89, 91]`, mean `90.0`), closing with the complete S5E01–S5E08 roadmap.

Key formulas:
$$C \equiv -A \times B, \qquad F_j = \frac{MS_j}{MS_e} \sim F(1,\, df_e)$$

**Chapters**
00:00 From 3-Center Blocking to the 8-Combination Puzzle
01:00 §12.1 Three Principles: Replication, Randomization, Blocking
02:08 §12.2 From the 8-Point Full Factorial Cube to L4(2³)
03:33 §12.3 Range Analysis by Hand: Computing 10, 6, and 2
04:55 The Cost of Halving Runs: Confounding C with A×B
06:24 §12.4 Why a Saturated Orthogonal Array Cannot Compute F
07:36 Independent Replicates: Unlocking Pure Error & F-Tests
09:08 AI Screening: Three Binary Config Knobs + Confirmation Run
10:27 Biostatistics Workflow: Calibrating Exposure, Smoothing & Threshold
12:03 Series Finale Map: From Samples to Conclusions (S5E01–S5E08)

**References**
- Gao Zuxin & Yan Fangrong (Eds.), *Probability Theory and Mathematical Statistics* (2nd ed.), Nanjing University Press, 2020, ISBN 9787305236167, Ch. 12 §12.1–§12.4.
- R. A. Fisher (1935), *The Design of Experiments*, Oliver and Boyd, Edinburgh.
- C. R. Rao (1947), *Factorial experiments derivable from combinatorial arrangements of arrays*, *Supplement to the Journal of the Royal Statistical Society*, 9(1), 128–139. https://doi.org/10.2307/2983576
- G. E. P. Box, J. S. Hunter & W. G. Hunter (2005), *Statistics for Experimenters* (2nd ed.), Wiley.

**Data & Media Credits**
- Pedagogical examples & simulations: The 54-participant three-center trial layout, core $L_4(2^3)$ responses `(10, 14, 18, 26)` and replicates `(9,11), (12,16), (17,19), (24,28)`, AI RAG screening scores (`68%, 71%, 77%, 84%` and `86%` confirmation), and fluorescence imaging calibration runs (`[79,81], [68,72], [85,87], [82,86]` and `[89,91]` confirmation) are illustrative teaching datasets verified in `sim_check.py`.
- Archival portrait via Wikimedia Commons (cropped and warm-silver graded for the dark stage):
  - Ronald A. Fisher (1913, unknown author, Public Domain): https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG
- All 3D cube projections, vector graphics, math typesetting, and Little σ animations are procedurally rendered with `cinekit`.

**Series**
- Mathematical Statistics Series (*From Samples to Conclusions*), Episode 8 — Finale (S5E08).
- Previous: S5E07 — Correlation & Linear Regression.
- Related Episodes: S1E05 (Fisher, ANOVA & F Distribution), S3E01 (Lady Tasting Tea & Hypothesis Testing), S5E06 (One-Way ANOVA & Multiple Comparisons).

---

## 四、标签（10 个）

`试验设计` `正交表` `数理统计` `方差分析` `费雪` `生物统计学` `消融实验` `概率论与数理统计` `数学可视化` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `04:55–06:24`（省掉一半试验的代价：C 与 A×B 混杂）
- **标题**：8 种搭配只做 4 种就能排主次，天下真有免费午餐吗？
- **说明**：把 L4(2³) 正交表的水平写成 -1 和 +1，逐行把 A、B 相乘得到交互列 A×B，再把 C 列叠上去，两列竟只差一个负号！两个截然不同的世界——纯主效应与纯 AB 协同——在 4 个正交点上会吐出完全相同的 10、14、18、26。正交省次数的隐藏前提与破解法见主页 S5E08。

### 切片 2 · `06:24–08:30`（为什么饱和正交表算不出 F 值？）
- **标题**：单次重复的 L4 正交表，为什么连方差分析的 F 值都算不出来？
- **说明**：4 次试验总自由度只有 3，A、B、C 三个因素各占 1 个，平方和 100 + 36 + 4 恰好拼满总平方和 140，误差自由度与误差平方和双双归零，误差均方变成 0/0。把每组独立随机重复 2 次，组内读数差立刻拆出纯误差均方 5.0，一眼分清 A、B 显著而 C 只是噪声——完整推导见主页 S5E08。

### 切片 3 · `09:08–10:27`（大模型配置消融：正交筛选 + 验证试验）
- **标题**：大模型 8 套配置只跑 4 套就敢删模块？小心交互作用混杂！
- **说明**：用 L4(2³) 筛选重排、上下文和提示词模板，算力直接减半并算出模板效应为 -2%。但因为模板列和重排×上下文混杂，盲目删掉结构化模板反而会错失最优解；对未测组合补跑一次验证试验，实测 86% 反超原最高 84%。完整工程闭环见主页 S5E08。
