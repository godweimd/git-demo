# 视频简介与发布文案 · S1E05

- **对应定稿成片**：`费雪方差分析与F分布_S1E05_完整推导版.mp4`（1920×1080 · 30fps · H.264 + AAC 单轨 · 时长 11:50 / 710.10s · 内嵌 12 章章节元数据；同目录留存早期 5 分半精简版 `费雪方差分析与F分布_S1E05_钟形之外.mp4`，本文案对应本次定稿发布的 12 幕完整推导版）
- **时间戳来源**：直接由定稿成片内嵌章节（`ffprobe -show_chapters`）与 `work/expanded/chapters.ffmeta` 生成，格式为 `MM:SS 章节名`，秒数向下取整。

---

## 一、标题方案

- **主标题**：如何一眼看穿多组实验的真假差异？费雪、方差分析与 F 分布
- **备选标题 1**：用九个数亲手算完 ANOVA：从洛桑麦田到 AI 消融的方差分析与 F 分布
- **备选标题 2**：高维空间的勾股定理：3B1B 风格讲透方差分析、F 检验与随机区组设计
- **副标题**：钟形之外 S1E05 · 费雪、方差分析与 F 分布

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

同时比较五种肥料、四套大模型消融配置，或者四个新药剂量组，为什么不能直接两两做检验？5 组能配出 10 对，若 10 次独立检验各自按 5% 容错、且全部没有真差异，至少误报一次的概率约为四成；10 组 45 对在独立近似下更是超过九成（实际两两比较会共用样本，独立计算只作示意）。这一集和小 σ 一起回到 1919 年英国洛桑实验站，看费雪如何把总变异正交拆解成组间与组内，并用一组能亲手跟算的九数算例和三块麦田区组算例，把方差分析、F 分布与随机区组完整走一遍。

**本集内容**
- **历史故事**：1919 年 29 岁的罗纳德·费雪进入英国洛桑实验站整理七十余年小麦田记录，建立方差分析与实验设计三大原则（重复、随机化、区组化）；1934 年斯内德克系统整理方差比分布表，并以费雪首字母命名为 $F$ 分布。
- **核心推导与九数算例**：把样本偏离总均值的差距拆成组间偏移与组内残差，利用同组残差和为零消去交叉项，得到 $\text{SST}=\text{SSB}+\text{SSW}$ 及其高维正交勾股定理；再用甲（4,5,6）、乙（6,7,8）、丙（8,9,10）九个数手算得到 $\text{SSB}=24$、$\text{SSW}=6$、$F=12$，并在 $F(2,6)$ 上读出 5% 临界值 5.14 与右尾 $p=0.008$，说明全局显著只代表至少一组均值不同，定位具体组对需要 Tukey 等多重比较调整，并核查独立实验单位与残差假设。
- **随机区组与三块麦田算例**：把土壤肥力相近的地块划成区组，从总变异中再拆出 $\text{SS}_{\text{Block}}$；用 3×3 肥力区组教学算例算出总平方和 64 拆为处理 6 + 区组 54 + 误差 4，误差均方由 9.67 降至 1、处理 $F$ 由 0.31 升至 3（但按自由度缩减后的 $F(2,4)$ 临界值 6.94 仍未达显著），并说明无重复格时交互作用无法与误差分开估计。
- **AI 与生物医药场景**：把这套框架映射到 4 配置 × 5 随机种子的 AI 消融实验（分辨 +0.8% 提升与种子波动，并以评测任务作区组），以及二期多剂量、多中心临床试验（先做全局 $F$ 检验守住多重比较防线，并以临床中心作区组剥离医院间差异）。

关键公式：
$$\text{SST} = \text{SSB} + \text{SSW}, \qquad F = \frac{\text{MSB}}{\text{MSW}} = \frac{\text{SSB}/(k-1)}{\text{SSW}/(N-k)} \sim F_{k-1,\, N-k}$$

**章节时间戳**
00:00 洛桑麦田与多重比较陷阱
00:45 偏差分解：SST = SSB + SSW
01:30 高维空间中的正交几何
02:03 均方 MSB 与 MSW 的期望
02:44 九个数算完 ANOVA
04:45 斯内德克与 F 分布的诞生
05:49 F = 12 的右尾概率与结论
07:31 随机区组与实验设计三原则
08:16 三块麦田算清区组与误差
10:22 AI 消融实验与随机种子
11:01 多剂量与多中心临床试验
11:31 结语：信号与随机涨落

**参考资料**
- R. A. Fisher (1921), *Studies in crop variation. I. An examination of the yield of dressed grain from Broadbalk*, The Journal of Agricultural Science, 11(2), 107–135. https://doi.org/10.1017/S0021859600003750
- R. A. Fisher (1925), *Statistical Methods for Research Workers* (Oliver & Boyd). 相关介绍：https://en.wikipedia.org/wiki/Ronald_Fisher
- George W. Snedecor (1934), *Calculation and Interpretation of Analysis of Variance and Covariance* (Collegiate Press)
- R. A. Fisher (1935), *The Design of Experiments* (Oliver & Boyd)
- NIST/SEMATECH e-Handbook of Statistical Methods — One-Way ANOVA & Multiple Comparisons: https://www.itl.nist.gov/div898/handbook/prc/section4/prc433.htm / https://www.itl.nist.gov/div898/handbook/prc/section4/prc47.htm
- Penn State STAT 503 — Randomized Complete Block Design: https://online.stat.psu.edu/stat503/Lesson04

**数据与素材声明**
- 教学算例与示意数据：片中 4 组方差分解点图、九数单因素 ANOVA 算例（甲 4/5/6、乙 6/7/8、丙 8/9/10）、洛桑麦田 4×4 肥力矩阵、3×3 随机区组算例、AI 消融实验 4 配置 × 5 种子分数示意数据，以及二期多剂量 × 多中心临床试验结构矩阵均为纯代码生成的教学设计数据，用于展示数学推导与实验设计结构。
- 历史年份与史料：1843 年 Broadbalk 小麦试验启动、1919 年费雪进入洛桑实验站、1934 年斯内德克以 Fisher 首字母命名 F 分布及 1935 年《实验设计》三大原则均据相关文献史料。
- 历史肖像：开场费雪肖像摄于 1913 年（作者佚名），引自 Wikimedia Commons（[File:Youngronaldfisher2.JPG](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)，公有领域 Public Domain）。

**系列导航**
- 上一集：S1E04《小样本的逆袭：戈塞特与 t 分布》｜S1E03《中心极限定理与特征函数》
- 下一集：S1E06《偏差-方差权衡与大模型的“双下降”》
- 合集：《钟形之外 · 第一季：随机世界的基石》

方差分析不轻信均值的差距，而是追问：你看到的差异，是否大过世界本身的随机涨落。和小 σ 一起，继续在随机与结构之间寻找数学边界。

---

## B 站投稿简介

同时比较多种肥料、四套 AI 消融配置或多个新药剂量组，为什么不能直接两两做检验？这一集和小 σ 一起回到 1919 年洛桑实验站，完整推导方差分析、F 分布与随机区组设计，并亲手跟算两个能口算验证的教学算例。

本集内容
- 从多重比较的假阳性风险切入，推导 SST = SSB + SSW 及其背后的高维正交勾股定理与自由度拆分。
- 用九个数亲手算完一次单因素 ANOVA（SSB=24、SSW=6、F=12），在 F(2,6) 曲线上读出 5% 临界值 5.14 与 p=0.008，讲清全局显著、Tukey 校正及独立实验单位检查。
- 拆解费雪随机区组与实验设计三原则，用 3×3 肥力区组算例展示误差均方由 9.67 降到 1、自由度同步缩减的过程。
- 将这套方法落地到 4 配置 × 5 随机种子的 AI 消融对比，以及二期多剂量、多中心临床试验。

章节时间戳

参考资料
- Fisher (1921), Broadbalk 麦田产量分析 https://doi.org/10.1017/S0021859600003750
- Fisher (1925), Statistical Methods for Research Workers https://en.wikipedia.org/wiki/Ronald_Fisher
- Snedecor (1934), Calculation and Interpretation of Analysis of Variance and Covariance
- Fisher (1935), The Design of Experiments
- NIST/SEMATECH 统计手册（单因素 ANOVA 与多重比较）https://www.itl.nist.gov/div898/handbook/prc/section4/prc433.htm
- Penn State STAT 503（随机区组设计）https://online.stat.psu.edu/stat503/Lesson04

数据与素材声明
- 片中九数算例、4×4 与 3×3 麦田肥力矩阵、AI 消融分数及临床试验矩阵均为代码生成的教学示意数据。
- 费雪肖像摄于 1913 年，作者佚名，Wikimedia Commons 公有领域 https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG

系列导航
上一集 S1E04《小样本的逆袭：戈塞特与 t 分布》；下一集 S1E06《偏差-方差权衡与大模型的“双下降”》。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Why Pairwise Tests Fail Multi-Group Experiments | Fisher, ANOVA & the F-Distribution
- **Alt 1**: ANOVA by Hand in 9 Numbers: From Rothamsted Wheat Fields to AI Ablations
- **Alt 2**: The High-Dimensional Pythagoras Behind ANOVA, F-Tests & Randomized Block Design

**Description**

When comparing 5 fertilizers, 4 AI model ablations, or multiple clinical trial doses, running separate pairwise tests inflates false-positive risk quickly—under 10 independent 5% tests with no true effect, the probability of at least one false alarm is about 40.1%, and over 90% for 45 independent tests (real pairwise comparisons share samples, so the independent formula serves as an illustration). In this 12-chapter episode of BeyondTheBell, Little σ and I return to Rothamsted Experimental Station in 1919 to derive ANOVA, the F-distribution, and randomized block design step by step, complete with two hand-calculable worked examples.

**In this episode**
- **Historical Context**: Ronald Fisher arriving at Rothamsted in 1919 to examine over 70 years of Broadbalk wheat records (begun in 1843), George Snedecor tabulating and naming the F-distribution after Fisher in 1934, and Fisher's 1935 principles of replication, randomization, and blocking.
- **Core Derivation & 9-Number Worked Example**: Splitting total deviations into between-group and within-group components, seeing the cross-term vanish, viewing SST = SSB + SSW as the Pythagorean theorem in N dimensions, and walking through 3 groups of 3 observations (4/5/6, 6/7/8, 8/9/10) to get SSB = 24, SSW = 6, F = 12, critical value 5.14 on F(2, 6), and p = 0.008—plus what an overall rejection does and does not say, Tukey adjustments, and checking independent experimental units and residuals.
- **Randomized Complete Block Design & 3×3 Example**: Stripping soil-fertility gradients into SS_Block; a 3×3 fertility-by-treatment table splits SST = 64 into Treatment 6 + Block 54 + Error 4, reducing MSE from 9.67 to 1 and raising F from 0.31 to 3 (still below the new F(2, 4) critical value of 6.94), while noting that without cell replication, interaction cannot be separated from error.
- **AI Ablations & Clinical Trials**: Applying ANOVA and blocking to 4-config × 5-seed AI ablation experiments (comparing a +0.8% gap against random-seed noise, and blocking by evaluation task) and Phase II multi-dose, multi-center clinical trials.

Key identities:
SST = SSB + SSW,   F = MSB / MSW = (SSB / (k - 1)) / (SSW / (N - k)) ~ F_{k-1, N-k}

**Chapters**
00:00 Rothamsted Wheat Fields & the Multiple-Comparison Trap
00:45 Deviation Split: SST = SSB + SSW
01:30 Orthogonal Geometry in N Dimensions
02:03 Expected Mean Squares: MSB vs. MSW
02:44 Working Through ANOVA with Nine Numbers
04:45 Snedecor and the F-Distribution
05:49 Reading F = 12: Right-Tail p-Value & Scope of Conclusion
07:31 Randomized Complete Block Design & Fisher's 3 Principles
08:16 A 3×3 Wheat Field: Separating Block Gradient from Error
10:22 AI Ablations & Random-Seed Variance
11:01 Multi-Dose & Multi-Center Clinical Trials
11:31 Finale: Signal vs. Random Fluctuation

**References**
- R. A. Fisher (1921), "Studies in crop variation. I. An examination of the yield of dressed grain from Broadbalk", The Journal of Agricultural Science, 11(2), 107–135. https://doi.org/10.1017/S0021859600003750
- R. A. Fisher (1925), *Statistical Methods for Research Workers* (Oliver & Boyd). Overview: https://en.wikipedia.org/wiki/Ronald_Fisher
- George W. Snedecor (1934), *Calculation and Interpretation of Analysis of Variance and Covariance* (Collegiate Press)
- R. A. Fisher (1935), *The Design of Experiments* (Oliver & Boyd)
- NIST/SEMATECH e-Handbook of Statistical Methods — One-Way ANOVA & Multiple Comparisons: https://www.itl.nist.gov/div898/handbook/prc/section4/prc433.htm / https://www.itl.nist.gov/div898/handbook/prc/section4/prc47.htm
- Penn State STAT 503 — Randomized Complete Block Design: https://online.stat.psu.edu/stat503/Lesson04

**Data & Media Notes**
- All numerical tables and plots shown (4-group scatter, 9-number one-way ANOVA example, 4×4 and 3×3 wheat-field block tables, 4-config × 5-seed AI ablation plot, and Phase II multi-dose × multi-center diagram) are synthetic teaching illustrations generated in Python.
- Portrait of Ronald A. Fisher (1913, anonymous photographer) via Wikimedia Commons ([File:Youngronaldfisher2.JPG](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG), Public Domain).

**Series**
- Previous: S1E04 — Small Samples & Student's t-Distribution | S1E03 — Central Limit Theorem & Characteristic Functions
- Next: S1E06 — Bias-Variance Tradeoff & Double Descent

---

## 四、标签（10 个）

`数理统计` `方差分析` `F分布` `费雪` `实验设计` `随机区组` `AI消融实验` `生物统计学` `钟形之外` `数学可视化`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `00:00–00:45`（多组两两检验为什么容易误报？）
- **标题**：5 组实验两两对比，为什么全没差别也有约四成概率误报“显著”？
- **说明**：5 组能配出 10 对，若 10 次独立检验各自按 5% 容错，全无真差异时至少误报一次的概率约为 40.1%；10 组 45 对在独立近似下更是超过九成（实际两两比较会共享样本，这里作独立示意）。1919 年费雪在洛桑实验站为了解决这个问题，用一把全局尺子开启了方差分析。完整推导与手算算例见主页 S1E05。

### 切片 2 · `02:44–04:45`（九个数亲手算完一次 ANOVA）
- **标题**：只用九个整数，两分钟亲手算通方差分析表和 F = 12
- **说明**：甲组 4/5/6、乙组 6/7/8、丙组 8/9/10，组均值 5/7/9，总均值 7。手算组间平方和 24、组内平方和 6，正好拼回总平方和 30；分别除以自由度 2 和 6，得到组间均方 12、组内均方 1，比值 F = 12。去主页 S1E05 看它在 F(2,6) 右尾上的 p 值和 Tukey 比较提醒。

### 切片 3 · `08:16–10:22`（三块麦田算清区组如何把噪声变小）
- **标题**：随机区组到底拿走了哪部分噪声？9 个数把误差均方从 9.67 降到 1
- **说明**：三行低/中/高肥力各配齐甲乙丙三个处理，总平方和 64 里足足有 54 来自地力梯度。单因素分析会把这 54 一起算进误差（误差均方 9.67，F 约 0.31）；拆出区组后误差均方降到 1、处理 F 升到 3，但自由度也会少 2 个，必须改用新的 F(2,4) 临界线判断。完整内容见主页 S1E05 正片。
