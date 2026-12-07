# S5E05 视频简介与发布文案

- **对应定稿成片**：`S5E05_数频数排个名_非参数假设检验_钟形之外.mp4`（1280×720 · 24fps · AAC 单音轨 · 时长 13:32）
- **时间戳来源**：定稿成片内嵌章节及 `work/episode/chapters.ffmeta`（四舍五入至整秒）

---

## 标题方案

- **主标题**：数频数、排个名，分别能检验什么？非参数假设检验
- **备选标题 1**：脱离正态假设怎么检验？一集讲透卡方拟合优度、秩和检验与精确置换
- **备选标题 2**：一颗异常值打崩 Welch t 检验？手算拟合优度 X²=3 与 924 种标签交换
- **副标题**：钟形之外 S5E05 · 非参数假设检验
- **抖音标题**：数频数、排个名，脱离正态分布还能怎么假设检验？

---

## 中文简介

二十四位参与者按预先划定的三档变化等级计数，模型预期是 `(6, 12, 6)`，实际观察却是 `(3, 12, 9)`；把独立两组的一颗观测拖成极端异常值后，Welch t 检验的显著性瞬间消失，为什么秩和检验却能稳在 `p = 0.0238`？这一集进入数理统计第 9 章，只靠数频数和排个名，搭起不依赖正态分布的假设检验尺子。

**本集内容**
- **历史脉络**：从 1900 年卡尔·皮尔逊提出卡方拟合优度检验，到 1945 年弗兰克·威尔科克森的秩和检验与 1947 年曼–惠特尼的等价统计量 $U$，看清统计推断如何摆脱钟形曲线假设。
- **核心推导**：在预先划定的三档变化等级与固定概率 `(0.25, 0.50, 0.25)` 下手算 Pearson 统计量 $X^2=\sum (O_i-E_i)^2/E_i=3$，用两类恒等式解释为何分母除以 $E_i$，并在 $\chi^2_2$ 右尾读出 `p = 0.2231`（精确多项分布 `p = 0.2493`）；随后把中心 1 独立两组 12 人合并排平均秩，从 $\binom{12}{6}=924$ 种标签交换构造精确零分布，求得 `W_L = 53`、`U_L = 32/36` 与精确双侧 `p = 22/924 ≈ 0.0238`（平秩校正正态近似 `z = 2.254, p = 0.0242`），并演示 `+7 → +37` 极端值压测。
- **配对数据提示（§9.3）**：回到低剂量组 6 位参与者自身前后变化 `(-3, -1, 1, 3, 5, 7)`，说明配对数据绝不能拆成两独立组混排，必须先形成个人差值，再示范符号检验（`4` 正 `2` 负，`p = 0.6875`）与 Wilcoxon 符号秩检验（`W+ = 16, W− = 5`，`2^6 = 64` 种翻号精确双侧 `p = 0.3438`）。
- **AI 对照**：用两条虚构评测案例呼应两种方法——100 条独立测试样本的输出类别（直接回答 / 追问澄清 / 拒答）拟合优度检验捕获提示词更新后的分布漂移（`X² = 10.034, df = 2, p = 0.0066`）；两组独立各 8 条回答的 1–5 分人工有序评级演示秩和检验（`W_A = 88, U_A = 52/64 = 81.2%`，精确双侧 `p = 0.0452`）及其单调打分不变性。

**章节时间戳**
00:00 观察频数对不上模型
00:59 手算 Pearson 拟合优度
02:23 自由度 2 与卡方右尾
04:00 两组混排与平均秩
05:46 标签交换生成零分布
07:21 极端值压测与检验目标
08:55 配对数据：先做差再排秩
10:38 AI 评测：输出频数与评分秩
12:23 选尺子的路线图与预告

**参考资料**
- 高祖新、言方荣 主编，《概率论与数理统计》（第 2 版），南京大学出版社，2020 年，ISBN 9787305236167，第 9 章 §9.1–§9.3。https://www.sanmin.com.tw/product/eXrossPreview/2222221196821
- Karl Pearson (1900), "On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling", *Philosophical Magazine*, Series 5, 50(302), 157–175. https://doi.org/10.1080/14786440009463897
- Frank Wilcoxon (1945), "Individual Comparisons by Ranking Methods", *Biometrics Bulletin*, 1(6), 80–83. https://doi.org/10.2307/3001968
- H. B. Mann & D. R. Whitney (1947), "On a Test of Whether one of Two Random Variables is Stochastically Larger than the Other", *Annals of Mathematical Statistics*, 18(1), 50–60. https://doi.org/10.1214/aoms/1177730491

**数据与素材声明**
- 教学数据说明：本集拟合优度算例（`n = 24`，期望 `(6, 12, 6)` 对观察 `(3, 12, 9)`）、极端值压测（将 `C1-L06` 由 `+7` 调为 `+37` 的反事实示意）及两条 AI 评测算例（输出类别频数 `n = 100` 与人工 1–5 分评级各 8 条）均为虚构教学算例；两独立样本与配对变化数据沿用贯穿 S5E01–S5E08 的 54 人虚构三中心随机试验中心 1 的 12 位参与者（低剂量 `(-3,-1,1,3,5,7)`、对照 `(-6,-4,-4,-3,-1,0)`）。
- 历史肖像：卡尔·皮尔逊肖像（1910 年影印版，作者未注明，Wikimedia Commons 公有领域，https://commons.wikimedia.org/wiki/File:Karl_Pearson,_1910.jpg ，复用 S5E02 资产）。其余动画均由纯 Python 引擎 `cinekit` 渲染。

**系列导航**
- 上一集：S5E04 参数假设检验——试验组变了，怎么判断它和对照组有差异？
- 下一集：S5E06 方差分析与多重比较——总体 F 显著以后，哪几组有差异？
- 相关旧集：S3E05 Bootstrap 与置换检验 · S1E04 小样本与 t 分布
- 小 σ 结语：数据不必服从钟形，证据依然有章可循。

---

## B 站投稿简介

观察频数 (3, 12, 9) 和理论期望 (6, 12, 6) 对不上，怎么判断是不是随机起伏？一颗极端异常值就能打崩 Welch t 检验，为什么秩和检验却稳在 p = 0.0238？本集进入数理统计第 9 章非参数假设检验，从数频数到排个名一次讲透。

本集内容
- 历史脉络：1900 卡尔·皮尔逊卡方拟合优度、1945 Wilcoxon 秩和与符号秩检验、1947 Mann-Whitney U 统计量。
- 拟合优度（§9.1）：预先划定三档变化等级，手算 X² = 9/6 + 0/12 + 9/6 = 3，两类恒等式拆解为何除以 E，χ²₂ 右尾 p = 0.2231（精确多项 p = 0.2493）。
- 秩和检验（§9.2）：沿用中心 1 对照 6 人与低剂量 6 人，演示合并排秩、平秩（结）处理、6×6 胜率矩阵 U = 32/36、924 种标签交换精确零分布（p = 0.0238）及 +7→+37 极端值压测。
- 配对提示（§9.3）与 AI 对照：配对数据必须先做个人差值（符号检验 p = 0.6875 / 符号秩 p = 0.3438）；AI 输出类别漂移监控（X² = 10.034, p = 0.0066）与 1–5 分人工评级单调不变性（p = 0.0452）。

章节时间戳

参考与声明
- 教材：高祖新、言方荣《概率论与数理统计》第 2 版第 9 章 §9.1–§9.3；Pearson (1900)；Wilcoxon (1945)；Mann & Whitney (1947)。
- 拟合优度、AI 评测与 54 人试验中心 1 算例均为教学虚构数据；皮尔逊（1910）肖像取自 Wikimedia Commons 公有领域；动画由 cinekit 渲染。

系列导航：上集 S5E04 参数假设检验 · 下集 S5E06 方差分析与多重比较 · 相关 S3E05 置换检验

---

## 英文简介（YouTube）

**Title**
- **Primary**: Counting Frequencies, Ranking Values: What Do Nonparametric Tests Actually Test?
- **Alt 1**: Chi-Square Goodness-of-Fit, Wilcoxon Rank-Sum & Exact Permutations — Without Assuming Normality
- **Alt 2**: One Outlier Breaks Welch's t-Test: How Rank-Sum & Label Swapping Hold Their Ground

Twenty-four pre-specified clinical change grades come in at `(3, 12, 9)` instead of the model's expected `(6, 12, 6)`. And when a single participant's score is dragged out to an extreme outlier, Welch's t-test collapses from `p = 0.0221` to `p = 0.1639`, while Wilcoxon's rank-sum test stays locked at `p = 0.0238`. In Episode 5 of *From Samples to Conclusions* on BeyondTheBell, Little σ and I build nonparametric hypothesis testing from the ground up.

**In this episode**
- **Historical Context**: From Karl Pearson's 1900 chi-square goodness-of-fit criterion to Frank Wilcoxon's 1945 ranking methods and Mann & Whitney's 1947 $U$ statistic—how statistics built rigorous tests without assuming Gaussian tails.
- **Goodness-of-Fit (§9.1)**: With pre-specified change categories and fixed null probabilities `(0.25, 0.50, 0.25)` (`n = 24`), we hand-compute $X^2 = \sum (O_i - E_i)^2 / E_i = 3$, prove via the two-category identity why dividing by $E_i$ produces the exact binomial variance scale, explain `df = k − 1 = 2`, and read the right-tail `p = e^(-1.5) = 0.2231` against the exact multinomial `p = 0.2493`.
- **Wilcoxon Rank-Sum & Permutation Null (§9.2)**: Reusing Center 1's 12 independent participants from S5E04 (Control vs. Low-dose), we pool and rank all 12 values with average ranks for ties, map `W_L = 53` to Mann-Whitney `U_L = 32/36`, enumerate all $\binom{12}{6} = 924$ label swaps (`p = 22/924 ≈ 0.0238`, tie-corrected normal `p = 0.0242`), and stress-test `+7 → +37` to contrast robustness and clarify stochastic dominance vs. mean equality.
- **Paired Data & AI Contrasts (§9.3)**: We show why paired baseline/follow-up readings must be differenced within each participant first (Sign test `p = 0.6875`, Wilcoxon signed-rank `p = 22/64 = 0.3438`), then mirror both nonparametric tests on AI evaluation: monitoring LLM output category drift (`X² = 10.034, p = 0.0066`) and comparing independent 1–5 human ordinal ratings (`U = 52/64 = 81.2%, p = 0.0452`) with monotone scale invariance.

**Chapters**
00:00 When Observed Counts Don't Match the Model
00:59 Hand-Calculating Pearson's Goodness-of-Fit Statistic
02:23 Degrees of Freedom (df = 2) & the Right Tail of Chi-Square
04:00 Pooling Two Groups & Average Ranks for Ties
05:46 Exact Null Distribution by Swapping Group Labels
07:21 Outlier Stress Test & What Rank-Sum Actually Tests
08:55 Paired Data: Take Differences First (Sign & Signed-Rank)
10:38 AI Evaluation: Output Category Drift & Ordinal Score Ranks
12:23 Test Selection Roadmap & S5E06 Preview

**References**
- Gao Zuxin & Yan Fangrong (Eds.), *Probability Theory and Mathematical Statistics* (2nd ed.), Nanjing University Press, 2020, ISBN 9787305236167, Chapter 9 (§9.1–§9.3). https://www.sanmin.com.tw/product/eXrossPreview/2222221196821
- Karl Pearson (1900), "On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling", *Philosophical Magazine*, Series 5, 50(302), 157–175. https://doi.org/10.1080/14786440009463897
- Frank Wilcoxon (1945), "Individual Comparisons by Ranking Methods", *Biometrics Bulletin*, 1(6), 80–83. https://doi.org/10.2307/3001968
- H. B. Mann & D. R. Whitney (1947), "On a Test of Whether one of Two Random Variables is Stochastically Larger than the Other", *Annals of Mathematical Statistics*, 18(1), 50–60. https://doi.org/10.1214/aoms/1177730491

**Data & Asset Notes**
- All clinical goodness-of-fit counts (`n = 24`), outlier counterfactual (`+7 → +37`), and AI evaluation datasets (`n = 100` category counts and `8 + 8` ordinal ratings) are fictitious teaching examples. Center 1's 12 independent participants (`C1-L01..L06`, `C1-C01..C06`) reuse the fictitious 54-participant 3-center trial shared across S5E01–S5E08.
- Archival portrait: Karl Pearson (1910 photogravure, Public Domain, Wikimedia Commons: https://commons.wikimedia.org/wiki/File:Karl_Pearson,_1910.jpg ). Animations rendered with `cinekit`.

**Series**
- Previous: S5E04 — Parametric Hypothesis Testing
- Next: S5E06 — ANOVA & Multiple Comparisons
- Related: S3E05 (Bootstrap & Permutation Tests) · S1E04 (Student's t-Distribution)

---

## 标签

`数理统计` `非参数检验` `卡方检验` `拟合优度` `秩和检验` `置换检验` `假设检验` `生物统计` `大模型评测` `钟形之外`

---

## 竖屏切片文案

### 切片 1 · `00:59–02:23`（卡方拟合优度为什么除以期望 E，而不是方差 E(1−p)？）
- **标题**：卡方拟合优度为什么只除以期望 E？两行通分看穿本质
- **说明**：观察频数 `(3, 12, 9)` 对照理论期望 `(6, 12, 6)`，把两档偏差平方各自除以期望后相加得 `3`。很多人疑惑二项方差明明带 `(1−p)`，为什么皮尔逊分母只写 `E`？把两类情形通分合并，分母恰好凑出完整的 `np(1−p)`，整条式子正是 `Z²`。完整推导见主页 S5E05。

### 切片 2 · `05:46–07:21`（不查正态表！924 种标签交换画出秩和精确零分布）
- **标题**：不靠钟形曲线，怎么给两个独立组算精确 p 值？
- **说明**：把对照与低剂量 12 位参与者的变化值混合排平均秩，金色低剂量组拿到秩和 `53`。零假设下 12 个名次不动，随机分配 6 张金色标签共有 `C(12,6) = 924` 种可能；两端同样极端的情况仅占 `22` 种，直接数出精确双侧 `p = 0.0238`。完整动画见主页 S5E05。

### 切片 3 · `07:21–08:55`（一颗异常值打崩 Welch t 检验，为什么秩和检验纹丝不动？）
- **标题**：一颗异常值就能淹没显著差异？对比 Welch t 与秩和检验
- **说明**：把低剂量组最右边的 `+7` 拖成极端值 `+37`，样本方差瞬间从 `14` 炸到 `224`，Welch t 检验的 `p` 值从 `0.0221` 骤升至 `0.1639`、原本显著的组间差直接消失；而秩和检验里 `+37` 依然只是第 12 名，精确 `p = 0.0238` 纹丝不动。完整压测与边界说明见主页 S5E05。
