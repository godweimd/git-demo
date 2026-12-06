# 视频简介与发布文案 · S1E04

- **对应成片**：`S1E04_小样本的逆袭_戈塞特与t分布_钟形之外.mp4`（1920×1080 · 30fps · H.264 + AAC 单轨 · 时长 11:57 / 717.13s · 内嵌 12 章章节元数据）
- **时间戳来源**：由定稿成片内嵌章节（`ffprobe -show_chapters`）与 `work/chapters.ffmeta` 生成，格式为 `MM:SS 章节名`，秒数向下取整。

---

## 一、标题方案

- **主标题**：只跑 4 个随机种子，为什么不能再套 1.96？戈塞特与 t 分布
- **备选标题 1**：样本只有 4 个，95% 置信区间还能用 1.96 吗？从都柏林黑啤厂到 AI 评测
- **备选标题 2**：不用背公式：用高维旋转推出 t 分布，再回到 9 例罕见病临床试验
- **副标题**：钟形之外 S1E04 · 小样本的逆袭：戈塞特与 t 分布

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

上一集，我们用一千道题和中心极限定理，放心地套出了 1.96。可样本只剩 4 个时，把未知的总体标准差 σ 换成抖动的样本标准差 S，这把尺子还够宽吗？这一集和小 σ 回到 1908 年都柏林的吉尼斯黑啤厂，看戈塞特怎样用化名 Student 解决小样本问题，再用 n 维空间的正交旋转，一步步推出 t 分布的密度。

**本集内容**
- **历史故事**：1908 年，吉尼斯黑啤厂化学家戈塞特每批只能测 4 组数据。他在 1906–1907 年到卡尔·皮尔逊的实验室进修，把 3,000 名罪犯的左手中指长度抄成卡片、洗牌分成 750 组（每组 4 个）验证；1908 年 3 月以 Student 为笔名，在《生物统计》发表《均值的可能误差》。
- **核心推导**：把 n 个正态观测看作 n 维向量，向全 1 对角线正交投影，用球对称旋转（Cochran 定理）证明 $\bar X$ 与 $S^2$ 相互独立、$(n-1)S^2/\sigma^2\sim\chi^2_{n-1}$；分子分母中的未知 σ 相消后，$T=Z/\sqrt{V/\nu}$ 的密度完整积分推出，并看清它的幂律肥尾如何回到钟形。
- **AI 与大模型映射**：4 颗随机种子的示意评测中，误套 1.96 的区间是 [+0.29, +1.91]，换成自由度 3 的 t 分位数 3.182 后是 [−0.22, +2.42]，把零包了进来。n=4 的正态抽样模拟里，硬套 1.96 的覆盖率只有 85.5%。
- **生物医药场景**：1908 年论文引用的 10 位安眠药患者配对数据（Cushny 与 Peebles, 1905），以及 2024 年 ATL1102 治疗杜氏肌营养不良的 9 例 II 期开放标签试验，演示自由度 9 与自由度 8 下的 t 区间，并提示小样本要核查离群值与偏态、早期单臂信号不能替代随机对照三期。

关键公式：
$$T=\frac{\bar X-\mu}{S/\sqrt n}\sim t_{n-1},\qquad f_\nu(t)=\frac{\Gamma\!\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\,\Gamma\!\left(\frac{\nu}{2}\right)}\left(1+\frac{t^2}{\nu}\right)^{-\frac{\nu+1}{2}}$$

**章节时间戳**
00:00 1908 · 都柏林酒厂
01:22 4 颗随机种子的诱惑
02:07 波动的分母
03:11 高维正交分解
04:08 旋转不变与 Cochran 定理
05:29 卡方分布与 σ 相消
06:32 t 分布密度推导
07:30 幂律肥尾与回归钟形
08:23 回到 AI 4 种子评测
09:28 第一例临床 t 检验
10:17 9 例罕见病 II 期临床
11:37 结语

**参考资料**
- Student (W. S. Gosset), *The Probable Error of a Mean*, Biometrika, 6(1), 1–25 (1908). https://doi.org/10.1093/biomet/6.1.1
- Karl Pearson, *On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling*, Philosophical Magazine, Ser. 5, 50(302), 157–175 (1900). https://doi.org/10.1080/14786440009463897
- W. G. Cochran (1934), *The Distribution of Quadratic Forms in a Normal System, with Applications to the Analysis of Covariance*, Mathematical Proceedings of the Cambridge Philosophical Society, 30(2), 178–191.
- Peter Henderson et al., *Deep Reinforcement Learning that Matters*, AAAI 2018. https://arxiv.org/abs/1709.06560
- Cédric Colas, Olivier Sigaud, Pierre-Yves Oudeyer, *How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments* (2018). https://arxiv.org/abs/1806.08295
- Ian R. Woodcock et al. (2024), *A phase 2 open-label study of the safety and efficacy of weekly dosing of ATL1102 in patients with non-ambulatory Duchenne muscular dystrophy and pharmacology in mdx mice*, PLOS ONE, 19(1): e0294847. https://doi.org/10.1371/journal.pone.0294847

**数据与素材声明**
- 示意与模拟数据：片中 4 颗随机种子的评测提升值（+0.2、+0.9、+1.1、+2.2 个百分点）为示意数据；两万轮 n=4 正态抽样的肥尾直方图与覆盖率对比（85.5% 对 95.0%）为蒙特卡洛模拟，均为纯代码生成，用于说明原理。
- 论文报告值：10 位患者的安眠药配对睡眠增量取自戈塞特 1908 年论文所引的 Cushny 与 Peebles (1905) 数据；ATL1102 的 9 例患儿与 95% 置信区间 [0.05, 0.74] 取自 Woodcock 等 (2024)。
- 历史肖像：戈塞特肖像（约 1908 年，Wikimedia Commons 公有领域，[File:William Sealy Gosset.jpg](https://commons.wikimedia.org/wiki/File:William_Sealy_Gosset.jpg)）；卡尔·皮尔逊肖像（1910 年影印版，Wikimedia Commons 公有领域，[File:Karl Pearson, 1910.jpg](https://commons.wikimedia.org/wiki/File:Karl_Pearson,_1910.jpg)）。

**系列导航**
- 上一集：S1E03《中心极限定理与特征函数》
- 下一集：S1E05《费雪、方差分析与 F 分布》
- 合集：《钟形之外 · 第一季：随机世界的基石》

样本越少，越要对未知留出宽容的尾巴。和小 σ 一起，继续在随机与结构之间寻找数学边界。

---

## B 站投稿简介

只跑 4 个随机种子，评测结果领先一点，就能套用 1.96 判定模型更好吗？这一集从 1908 年都柏林的酿酒厂讲起，和小 σ 一起推导戈塞特的 t 分布，再回来看小样本下怎样给结果画置信区间。

本集内容
- 从戈塞特的问题出发，理解小样本估计均值时，分母里多出来的不确定性。
- 用正交几何和 Cochran 定理推导 t 分布，看看尾部为什么比标准正态分布厚。
- 回到 4 个随机种子的 AI 评测，用模拟对比常用区间的覆盖率。
- 从戈塞特引用的睡眠数据，看到 9 例杜氏肌营养不良患儿的临床研究，理解小样本报告值及其适用范围。

章节时间戳

参考资料
- Gosset（1908），The Probable Error of a Mean https://doi.org/10.1093/biomet/6.1.1
- Pearson（1900），卡方检验中的早期工作
- Cochran（1934），正态系统中二次型的分布
- Henderson 等（2018），强化学习结果的可复现性 https://arxiv.org/abs/1709.06560
- Colas 等（2018），随机种子与统计功效 https://arxiv.org/abs/1806.08295
- Woodcock 等（2024），ATL1102 二期研究 https://doi.org/10.1371/journal.pone.0294847

数据与素材声明
- AI 随机种子的得分为示意。两万轮抽样的覆盖率对比来自蒙特卡洛模拟。睡眠数据取自戈塞特论文引用的 Cushny 与 Peebles 数据，罕见病试验报告值来自 Woodcock 等。
- 戈塞特肖像约摄于 1908 年，作者未注明，Wikimedia Commons 公有领域 https://commons.wikimedia.org/wiki/File:William_Sealy_Gosset.jpg
- 卡尔·皮尔逊肖像为 1910 年影印版，作者未注明，Wikimedia Commons 公有领域 https://commons.wikimedia.org/wiki/File:Karl_Pearson,_1910.jpg

系列导航
上一集 S1E03《中心极限定理与特征函数》。下一集 S1E05《费雪、方差分析与 F 分布》。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Why You Can't Use 1.96 With Only 4 Random Seeds | Gosset & the t-Distribution
- **Alt 1**: How a Guinness Chemist Fixed Small-Sample Statistics: Student's t, Derived in n Dimensions
- **Alt 2**: From 4 Random Seeds to 9 Rare-Disease Patients: Why Small Samples Need Fatter Tails

**Description**

In the last episode we used 1.96 for 95% confidence intervals. But what if you only have 4 samples, and the standard deviation you plug in is itself an estimate? In this episode of BeyondTheBell, Little σ and I go back to the Guinness brewery in Dublin in 1908, meet William Sealy Gosset writing as "Student," and derive the t-distribution step by step from rotations in n-dimensional space.

**In this episode**
- **Historical Context**: In 1908 Gosset could only measure about 4 samples per brewing batch. After studying in Karl Pearson's lab in 1906–07, he shuffled 3,000 cards of criminals' finger-length data into 750 groups of 4 to check his result by hand, and published *The Probable Error of a Mean* in *Biometrika* in March 1908 under the pen name Student.
- **Core Derivation**: Viewing n normal observations as a vector in n-dimensional space, we project onto the all-ones diagonal and use a spherically symmetric rotation (Cochran's theorem) to show the sample mean and sample variance are independent and that (n−1)S²/σ² follows χ²ₙ₋₁. The unknown σ cancels in T = Z / √(V/ν), and we integrate out the full t density with no skipped steps.
- **AI & LLM Evaluation**: With 4 illustrative random seeds, the naive 1.96 interval is [+0.29, +1.91], while the correct t₃ = 3.182 interval is [−0.22, +2.42] and includes zero. In an n = 4 normal simulation, the nominal 95% interval built with 1.96 covers the truth only 85.5% of the time.
- **Biostatistics**: Cushny & Peebles' 10-patient sleep data analysed in Gosset's 1908 paper, and a 2024 nine-patient Phase 2 open-label trial of ATL1102 in non-ambulatory Duchenne muscular dystrophy, showing t intervals at 9 and 8 degrees of freedom, plus the cautions to check outliers and skewness and to leave efficacy to randomized Phase 3 trials.

Key identities:
T = (X̄ − μ) / (S / √n) ~ t_{n−1}
f_ν(t) = Γ((ν+1)/2) / (√(νπ) Γ(ν/2)) · (1 + t²/ν)^(−(ν+1)/2)

**Chapters**
00:00 1908 · The Dublin Brewery
01:22 The Temptation of 4 Random Seeds
02:07 The Wobbling Denominator
03:11 Orthogonal Decomposition in n Dimensions
04:08 Rotation Invariance & Cochran's Theorem
05:29 Chi-Square & the Cancellation of σ
06:32 Deriving the t Density
07:30 Power-Law Tails & the Return to the Bell Curve
08:23 Back to AI: 4-Seed Evaluation
09:28 The First Clinical t-Test
10:17 Nine Patients: A Rare-Disease Phase 2 Trial
11:37 Closing

**References**
- Student (W. S. Gosset), "The Probable Error of a Mean", Biometrika, 6(1), 1–25 (1908). https://doi.org/10.1093/biomet/6.1.1
- Karl Pearson, "On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling", Philosophical Magazine, Ser. 5, 50(302), 157–175 (1900). https://doi.org/10.1080/14786440009463897
- W. G. Cochran (1934), "The Distribution of Quadratic Forms in a Normal System, with Applications to the Analysis of Covariance", Mathematical Proceedings of the Cambridge Philosophical Society, 30(2), 178–191.
- Peter Henderson et al., "Deep Reinforcement Learning that Matters", AAAI 2018. https://arxiv.org/abs/1709.06560
- Cédric Colas, Olivier Sigaud, Pierre-Yves Oudeyer, "How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments" (2018). https://arxiv.org/abs/1806.08295
- Ian R. Woodcock et al. (2024), "A phase 2 open-label study of the safety and efficacy of weekly dosing of ATL1102 in patients with non-ambulatory Duchenne muscular dystrophy and pharmacology in mdx mice", PLOS ONE, 19(1): e0294847. https://doi.org/10.1371/journal.pone.0294847

**Data & Media Notes**
- Illustrative and simulated data: the 4-seed benchmark gains (+0.2, +0.9, +1.1, +2.2 percentage points) are illustrative, and the 20,000-round n = 4 simulation (85.5% vs. 95.0% coverage) is a Monte Carlo run. Both are generated in Python to explain the idea.
- Reported values: the 10-patient sleep data come from Cushny & Peebles (1905) as used in Gosset's 1908 paper. The nine-patient cohort and the 95% CI [0.05, 0.74] come from Woodcock et al. (2024).
- Portraits: William Sealy Gosset (c. 1908) via Wikimedia Commons, Public Domain ([File:William Sealy Gosset.jpg](https://commons.wikimedia.org/wiki/File:William_Sealy_Gosset.jpg)). Karl Pearson (1910 photogravure) via Wikimedia Commons, Public Domain ([File:Karl Pearson, 1910.jpg](https://commons.wikimedia.org/wiki/File:Karl_Pearson,_1910.jpg)).

**Series**
- Previous: S1E03 — Central Limit Theorem & Characteristic Functions
- Next: S1E05 — Fisher, ANOVA & the F-Distribution

---

## 四、标签（10 个）

`数理统计` `t分布` `戈塞特` `置信区间` `小样本` `随机种子` `AI评测` `临床试验` `生物统计学` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `01:22–02:07`（4 颗随机种子，区间没跨零就算稳赢吗）
- **标题**：只跑 4 个随机种子，+1.10 的提升区间没跨零，就能说模型更强吗？
- **说明**：4 颗种子的示意数据，平均提升 1.10，标准误 0.41，套 1.96 得到 [+0.29, +1.91]，看起来稳赢。可样本只有 4 个时，这个 1.96 还能保证 95% 吗？答案和 1908 年都柏林的一位啤酒厂化学家有关，完整推导见主页 S1E04 正片。

### 切片 2 · `05:29–06:27`（未知的 σ 为什么会相消）
- **标题**：t 分布的核心一步：分子分母里那个未知的 σ，为什么刚好约掉？
- **说明**：把标准化后的均值当作分子，卡方除以自由度再开根号当作分母，两边的 σ 上下抵消，T 的分布只由自由度决定。这是戈塞特 1908 年小样本理论的关键。完整几何与公式推导见主页 S1E04 正片。

### 切片 3 · `08:23–09:20`（3.182 把零包了进来）
- **标题**：换成 t 分位数 3.182 之后，4 个种子的“显著提升”还剩多少？
- **说明**：自由度 3 的 t 分位数是 3.182，区间从 [+0.29, +1.91] 撑宽到 [−0.22, +2.42]，把零包了进来。模拟里硬套 1.96 的 95% 区间真实覆盖率只有 85.5%。样本越少，越不能直接借用大样本的尺子，完整版见主页 S1E04 正片。
