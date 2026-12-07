# 视频简介与发布文案 · S5E01

- **对应成片**：`S5E01_反复取样均值为什么不一样_抽样分布_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 12:30 / 749.50s · 135.7 MB · 内嵌 10 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：反复取样，为什么每次算出的均值都不一样？一图打通抽样分布与 χ²、t、F
- **备选标题 1**：换一套题大模型榜单就反转？从戈塞特的小样本困境，零跳步讲清抽样分布与 n-1 自由度
- **备选标题 2**：别再混淆标准差与标准误！数理统计专题第 1 集：参数、统计量与三大抽样分布源流
- **副标题**：钟形之外 S5E01 · 抽样分布与统计量
- **抖音标题**：反复取样均值为什么不一样？从大模型榜单到三大抽样分布

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

同一套大模型换一批题重新评测，平均分差忽高忽低，甚至出现排序反转；1908 年吉尼斯黑啤厂的戈塞特每批只能测极少数麦芽样本，均值同样次次不同。作为《钟形之外》全新数理统计专题《从样本到结论》第 1 集（对应教材第 6 章 §6.1–§6.2），这一集和小 σ 从反复取样的波动出发，划清总体参数与样本统计量，推演样本均值方差公式与正态样本正交几何，用一张图连起 χ²、t、F 三大抽样分布，并正式开启贯穿八集的 54 人三中心随机试验。

**本集内容**
- **历史锚点与核心问题**：由大模型 25 题重抽榜单波动（`+1.17` 至 `-2.82`）切入，连接 1908 年都柏林戈塞特的小样本均值困境，辨析固定未知的总体参数（$\mu, \sigma^2$）与随抽样变化的统计量（$\bar{X}, S^2$）。
- **核心推导**：在 $N(2, 4^2)$ 的 2,000 轮模拟重复试验中展示每轮均值落点成分布，对比 $n=6$（理论 $\mathrm{SE}=1.633$，实测 `1.653`）与 $n=24$（理论 $\mathrm{SE}=0.816$，实测 `0.815`）；四行零跳步推导 $\mathbb{E}[\bar{X}]=\mu$ 与 $\operatorname{Var}(\bar{X})=\sigma^2/n$；用三维正交投影解释正态下 $\bar{X}$ 与 $S^2$ 独立及 $n-1$ 自由度；再由独立标准正态出发，一图串起皮尔逊 $\chi^2$、戈塞特 $t$ 与费雪/斯内德克 $F$ 三大抽样分布。
- **AI 对照**：区分单题分差分布（个体异质性 $\sigma=8.0$，不随题量缩小）与平均分差抽样分布（真实优势 `+1.5` 时，$n=25/100/400$ 对应标准误 `1.60 / 0.80 / 0.40`，负均值翻车率由 `17.4%` 降至 `3.0%` 与 `0.01%`）。
- **生物统计贯穿案例**：正式发布贯穿 S5E01–S5E08 的 54 人三中心虚构随机试验（3 中心 × 对照/低剂量/高剂量 × 每组 6 人），手算中心 1 低剂量组 6 位参与者变化值 `(-3, -1, 1, 3, 5, 7)`：均值 `2`、样本标准差 $\sqrt{14}\approx 3.742$、估计标准误 `1.528`，并明确它只描述低剂量组自身平均变化，组间疗效差留待 S5E04。

关键公式：
$$\operatorname{Var}(\bar{X}) = \frac{\sigma^2}{n}, \qquad \mathrm{SE}(\bar{X}) = \frac{\sigma}{\sqrt{n}}, \qquad \frac{(n-1)S^2}{\sigma^2} \sim \chi^2_{n-1}$$

**章节时间戳**
00:00 换一套题，均值怎么变了？
01:02 总体参数 vs 样本统计量
02:04 把每轮均值落成一点：抽样分布
03:30 零跳步推导：均值与方差公式
04:44 正态样本几何：独立性与 n-1 自由度
06:13 一张图连起三大抽样分布
07:41 AI 对照：单题分差 vs 平均分差
08:57 贯穿全系列的 54 人三中心试验
10:09 手算六人变化：SD 与 SE 的边界
11:34 全集收束与下集预告

**参考资料**
- 高祖新、言方荣主编《概率论与数理统计》第 2 版（南京大学出版社，2020，ISBN 9787305236167），第 6 章 §6.1–§6.2：[中国药科大学教材备案](https://fgxk.cpu.edu.cn/_upload/article/files/08/a7/712c75d643648d651520af0f10cb/567b9122-3f6e-4d9f-bfcf-40a02feac0cd.pdf#page=14) · [同 ISBN 电子书试读](https://www.sanmin.com.tw/product/eXrossPreview/2222221196821)
- Student (W. S. Gosset), *The Probable Error of a Mean*, *Biometrika*, 6(1), 1–25 (1908). https://doi.org/10.1093/biomet/6.1.1
- Karl Pearson, *On the criterion that a given system of deviations...*, *Philosophical Magazine*, 50(302), 157–175 (1900). https://doi.org/10.1080/14786440009463897
- W. G. Cochran (1934), *The Distribution of Quadratic Forms in a Normal System*, *Math. Proc. Cambridge Philos. Soc.*, 30(2), 178–191. https://doi.org/10.1017/S0305004100016595
- R. A. Fisher (1925), *Statistical Methods for Research Workers*; G. W. Snedecor (1934), *Calculation and Interpretation of Analysis of Variance and Covariance*.

**数据与素材声明**
- 虚构与模拟数据：贯穿 S5E01–S5E08 的 54 人三中心随机试验及中心 1 低剂量组 6 位参与者变化值 `(-3, -1, 1, 3, 5, 7)` 为教学虚构数据；$N(2, 4^2)$ 的 2,000 轮重复抽样（`seed 20265101 / 20265102`）与大模型单题分差 $N(1.5, 8^2)$ 评测模拟（`seed 20265103 / 20265104`）均由 `sim_check.py` 确定性生成，用于展示抽样波动规律，不代表真实临床结局或特定商业模型实测。
- 历史肖像：威廉·戈塞特（约 1908 年，作者未注明，Wikimedia Commons 公有领域，[File:William Sealy Gosset.jpg](https://commons.wikimedia.org/wiki/File:William_Sealy_Gosset.jpg)）；卡尔·皮尔逊（1910 年影印版，作者未注明，Wikimedia Commons 公有领域，[File:Karl Pearson, 1910.jpg](https://commons.wikimedia.org/wiki/File:Karl_Pearson,_1910.jpg)）；罗纳德·费雪（1913 年，作者佚名，Wikimedia Commons 公有领域，[File:Youngronaldfisher2.JPG](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)）。
- 全部矢量曲线、三维投影、数学排版与小 σ 动画均由纯 Python 引擎 `cinekit` 程序化渲染。

**系列导航**
- 本集为数理统计专题《从样本到结论》第 1 集（`S5E01`），承接 S1E01（大数定律）与 S1E03–S1E05（中心极限定理、t 分布、F 分布）。
- 下一集预告：`S5E02` 点估计与估计量评价——面对同一批数据，矩估计、极大似然与无偏修正给出三个不同数字，到底该信谁？
- 小 σ 提醒你：单次样本只是一张随机快照，抽样分布才丈量出样本背后晃动的尺度。

---

## B 站投稿简介

同一套大模型换一批题重新评测，平均分差忽高忽低甚至排序反转；1908 年吉尼斯酒厂的戈塞特每批只能测极少数麦芽样本，均值同样次次不同。作为《钟形之外》数理统计专题《从样本到结论》第 1 集（教材第 6 章 §6.1–§6.2），这一集和小 σ 从反复取样的波动出发，划清总体参数与样本统计量，零跳步推导 Var(X̄)=σ²/n 与正态样本正交几何（n-1 自由度），用一张图连起 χ²、t、F 三大抽样分布，并正式开启贯穿八集的 54 人三中心教学随机试验。

本集要点
- 2000 轮 N(2, 4²) 模拟抽样：n=6（理论 SE=1.633，实测 1.653）对照 n=24（理论 SE=0.816，实测 0.815），4 倍样本量换来一半标准误，个体差异 σ=4 恒定不变。
- 三维正交几何分解：均值方向占 1 维、残差锁在 (n-1) 维超平面，球对称旋转给出均值方差独立及 (n-1)S²/σ² ~ χ²_{n-1}。
- AI 榜单对照：单题分差散布（σ=8）不随题量缩小；平均分差抽样分布随 n=25/100/400 收紧，负均值翻车率由 17.4% 降至 3.0% 与 0.01%。
- 生物统计贯穿案例：中心 1 低剂量组 6 人变化 (-3,-1,1,3,5,7)，均值 2、SD=√14≈3.742、SE≈1.528；仅描述该组自身平均变化，组间疗效差留待 S5E04。

章节时间戳

参考资料
- 高祖新、言方荣《概率论与数理统计》第 2 版（南京大学出版社，2020），第 6 章 §6.1–§6.2
- Gosset (1908), The Probable Error of a Mean https://doi.org/10.1093/biomet/6.1.1
- Pearson (1900), Philosophical Magazine https://doi.org/10.1080/14786440009463897
- Cochran (1934), Distribution of Quadratic Forms https://doi.org/10.1017/S0305004100016595
- Fisher (1925) / Snedecor (1934) 方差分析与 F 分布

声明：54 人三中心试验、N(2,4²) 抽样模拟与 AI 榜单模拟均为教学示意数据；戈塞特（约 1908）、皮尔逊（1910）、费雪（1913）肖像均取自 Wikimedia Commons 公有领域。下集 S5E02 见！

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Why Does the Sample Mean Change Every Time You Sample? Sampling Distributions & χ², t, F Explained
- **Alt 1**: Standard Deviation vs. Standard Error: From LLM Benchmark Noise to Sampling Distributions
- **Alt 2**: BeyondTheBell S5E01 — Population Parameters, Statistics, Orthogonal Geometry, and the Three Sampling Distributions

**Description**

Evaluate the same two language models on a fresh random draw of 25 benchmark questions and the average gap jumps around—even flipping sign. Back in 1908 at the Guinness brewery in Dublin, William Sealy Gosset ran into the exact same small-sample puzzle. In Episode 1 of *BeyondTheBell*'s Mathematical Statistics series (*From Sample to Conclusion*, S5E01), Little σ and I trace why sample means wobble from draw to draw, separate fixed population parameters from random statistics, derive $\operatorname{Var}(\bar{X}) = \sigma^2/n$ without skipping steps, visualize the $(n-1)$ degrees of freedom via orthogonal geometry, connect $\chi^2$, $t$, and $F$ on one unified map, and launch the 54-participant three-center teaching trial that anchors all eight episodes.

**In this episode**
- **Hook & History**: Six simulated 25-question benchmark draws around a true `+1.5` advantage swing from `+3.59` down to `-2.82`, connecting directly to Gosset's 1908 small-sample problem and the core distinction between fixed parameters ($\mu, \sigma^2$) and random statistics ($\bar{X}, S^2$).
- **Core Derivation**: Repeated sampling from a simulated $N(2, 4^2)$ population over 2,000 rounds compares $n = 6$ (theoretical $\mathrm{SE} = 1.633$, simulated `1.653`) against $n = 24$ (theoretical $\mathrm{SE} = 0.816$, simulated `0.815`); four-line derivation of $\mathbb{E}[\bar{X}]=\mu$ and $\operatorname{Var}(\bar{X})=\sigma^2/n$; 3D orthogonal decomposition explaining why $\bar{X} \perp S^2$ and why residual variance carries $n - 1$ degrees of freedom; and one source map linking $\chi^2_{n-1}$, $t_{n-1}$, and $F_{n_1-1,n_2-1}$ back to independent standard normals.
- **AI Benchmark Lens**: Contrasting the wide distribution of individual item gaps ($\sigma = 8.0$, invariant to benchmark size) with the shrinking sampling distribution of the mean gap ($n = 25 / 100 / 400$ cutting SE from `1.60` to `0.80` and `0.40`, and sign-flip probability from `17.4%` to `3.0%` and `0.01%`).
- **Biostatistics Anchor Trial**: Introducing the fictional 54-participant 3-center randomized trial shared across S5E01–S5E08 (Control / Low / High × 6 per center), working by hand through Center 1 Low-dose changes `(-3, -1, 1, 3, 5, 7)` to get mean `2`, sample SD $\sqrt{14} \approx 3.742$, and estimated SE `1.528`, while keeping within-group mean change distinct from between-group treatment difference (covered in S5E04).

**Chapters**
00:00 Why Does Re-Sampling Flip the Benchmark Mean?
01:02 Population Parameters vs. Sample Statistics
02:04 Dropping Every Sample Mean Into a Sampling Distribution
03:30 Zero-Skip Derivation: Mean and Variance of the Sample Mean
04:44 Normal Sample Geometry: Independence and n-1 Degrees of Freedom
06:13 One Map Connecting the χ², t, and F Distributions
07:41 AI Comparison: Item-Level Gaps vs. Sampling Distribution of the Mean
08:57 The Shared 54-Participant Three-Center Teaching Trial
10:09 Six Numbers by Hand: SD vs. SE and Scope Boundaries
11:34 Episode Recap & S5E02 Preview

**References**
- Gao Zuxin & Yan Fangrong (Eds.), *Probability Theory and Mathematical Statistics* (2nd ed., Nanjing University Press, 2020, ISBN 9787305236167), Ch. 6 (§6.1–§6.2).
- Student (W. S. Gosset), "The Probable Error of a Mean", *Biometrika*, 6(1), 1–25 (1908). https://doi.org/10.1093/biomet/6.1.1
- Karl Pearson, "On the criterion that a given system of deviations...", *Philosophical Magazine*, 50(302), 157–175 (1900). https://doi.org/10.1080/14786440009463897
- W. G. Cochran (1934), "The Distribution of Quadratic Forms in a Normal System", *Math. Proc. Cambridge Philos. Soc.*, 30(2), 178–191. https://doi.org/10.1017/S0305004100016595
- R. A. Fisher (1925), *Statistical Methods for Research Workers*; G. W. Snedecor (1934), *Calculation and Interpretation of Analysis of Variance and Covariance*.

**Data & Media Credits**
- Synthetic & simulated datasets: The 54-participant 3-center trial and Center 1 Low-dose changes `(-3, -1, 1, 3, 5, 7)` are fictional teaching data; the 2,000-round $N(2, 4^2)$ sampling simulation (`seeds 20265101 / 20265102`) and AI item-gap simulation $N(1.5, 8^2)$ (`seeds 20265103 / 20265104`) are deterministically generated in `sim_check.py`.
- Archival portraits (Wikimedia Commons, Public Domain): William Sealy Gosset (c. 1908, `File:William Sealy Gosset.jpg`), Karl Pearson (1910 photogravure, `File:Karl Pearson, 1910.jpg`), and Ronald A. Fisher (1913, `File:Youngronaldfisher2.JPG`).
- All vector plots, 3D projections, math typesetting, and Little σ animations are procedurally rendered in pure Python with `cinekit`.

**Series**
- Mathematical Statistics Series (*From Sample to Conclusion*), Episode 1 (`S5E01`), building on S1E01 and S1E03–S1E05.
- Next: `S5E02` — Point Estimation & Evaluating Estimators (Method of Moments, MLE, Bias, Variance, and MSE).

---

## 四、标签（10 个）

`抽样分布` `数理统计` `标准误` `自由度` `卡方分布` `t分布` `F分布` `大模型评测` `生物统计学` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `02:04–03:29`（2000 轮抽样动画：为什么 4 倍样本只换来一半标准误？）
- **标题**：样本量扩大 4 倍，为什么误差只缩小一半？2000 轮模拟一眼看懂抽样分布！
- **说明**：在均值为 2、标准差为 4 的正态总体里反复抽样，每轮抽 6 个点把均值落成一颗金点，2000 轮后堆出标准误 1.633 的抽样分布；把样本量翻 4 倍到 24，绿色分布宽度精确砍半到 0.816，但单个个体的差异 4 从未变小。完整推导见主页数理统计专题 S5E01。

### 切片 2 · `04:44–06:12`（三维几何看懂 n-1 自由度与均值方差独立）
- **标题**：样本方差为什么非要除以 n-1？把样本画成三维向量，一分钟彻底顿悟！
- **说明**：把 n 个正态样本看成空间里的一个向量：沿着全一轴投影得到样本均值，占掉 1 个自由度；剩下的残差向量因为离差之和恒为零，被锁死在垂直于均值轴的 n-1 维超平面里。再借助正态球对称旋转，样本均值与样本方差天然独立，完整推导见主页 S5E01。

### 切片 3 · `07:41–08:56`（大模型榜单为什么换 25 道题就能排序反转？）
- **标题**：明明模型 A 更强，只测 25 道题却有 17.4% 概率判 B 赢？别混了单题散布和标准误！
- **说明**：单道题的分差反映题库难易差异，哪怕扩到 1000 题也不会变窄；决定榜单稳定性的，是平均分差的抽样分布。真实优势 +1.5、单题标准差 8 时，测 25 题翻车率高达 17.4%，扩到 100 题降到 3.0%，400 题才降至 0.01%。完整正片见主页 S5E01。
