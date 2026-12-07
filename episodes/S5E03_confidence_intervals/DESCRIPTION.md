# 视频简介与发布文案 · S5E03

- **对应成片**：`S5E03_95置信区间的95从哪来_区间估计_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 12:26 / 746.40s · 134.5 MB · 内嵌 10 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：95% 置信区间的 95% 从哪来？四行移项推完 t 区间，100 轮模拟彻底破除头号误解
- **备选标题 1**：点估计之后如何报告精度？从戈塞特 t 枢轴量到奈曼置信区间，一图看懂均值与总体率区间
- **备选标题 2**：为什么小样本不能直接套 1.96？手算 [-1.927, 5.927] 与万轮覆盖模拟，讲透 §7.3–§7.4 区间估计
- **副标题**：钟形之外 S5E03 · 正态均值与总体率置信区间（数理统计专题第 3 集）
- **抖音标题**：95%置信区间的95%从哪来？百轮模拟破除头号误解

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

得到样本均值 $\bar{x}=2$ 和无偏样本方差 $s^2=14$ 之后，单个数字并不能说明估计有多准。这一集是《钟形之外》数理统计专题《从样本到结论》第 3 集（对应教材第 7 章 §7.3–§7.4）：和小 σ 一起从 1908 年戈塞特的 $t$ 分布与 1937 年奈曼的置信区间定义出发，在独立同分布、正态且方差未知的差值模型下零跳步推完单总体均值区间，通过 100 轮与 10,000 轮模拟看清“95%”的真实来源，再对照大模型评测榜单配对区间、54 人虚构临床试验低剂量组与总体率短算例。

**本集内容**
- **历史脉络**：从 S5E02 点估计追问精度，回溯 1908 年戈塞特的小样本 $t$ 枢轴量与 1937 年耶日·奈曼的频率学派置信区间定义。
- **核心推导**：由 $T=(\bar{X}-\mu)/(S/\sqrt{n})\sim t_{n-1}$ 四行等价移项得到均值区间；在 $t_5$ 曲线上标出 $t_{0.025,5}=2.571$（对比正态 $1.960$），对中心 1 低剂量组 6 个变化值 `(-3,-1,1,3,5,7)` 手算得 95% 区间 `[-1.927, 5.927]`；用 100 轮（实测 `93/100`）与 10,000 轮模拟（$t_5$ 实测 `95.20%` vs 误套 $z=1.96$ 跌至 `89.14%`）拆解“95% 属于造区间的方法”。
- **AI 映射**：延续 S5E01 大模型逐题配对分差模拟（真实优势 `+1.5`，单题 $\sigma=8.0$），对比 $n=25 / 100 / 400$ 的 95% 区间（`[-1.81,+5.60]`、`[-1.28,+2.32]`、`[+0.59,+2.23]`），说明为何榜单不能只报单点均分。
- **生统落地与总体率对照**：解读 54 人三中心虚构试验低剂量组 6 人区间跨过 0 的含义并严守“组内自身变化 ≠ 组间疗效差”边界；尾声以 100 次观测中 20 次阳性（$\hat{p}=0.20$）手算大样本近似 95% 总体率区间 `[0.122, 0.278]`，对照两类区间的标准误来源。

关键公式：
$$\bar{X} \pm t_{\alpha/2,\,n-1}\frac{S}{\sqrt{n}}, \qquad \hat{p} \pm z_{\alpha/2}\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$$

**章节时间戳**
00:00 点估计之后：这个数字有多准？
00:56 枢轴量法：从已知 σ 到未知 σ
02:07 四行零跳步移项：构造均值区间
03:15 手算低剂量六人：[-1.927, 5.927]
04:37 模拟 100 条区间：95% 的真实含义
06:01 破除头号误解与区间宽度三旋钮
07:20 AI 对照：逐题配对分差与区间
08:40 生统落地：解读小样本均值区间
09:45 §7.4 总体率区间：20/100 短算例
11:24 全集收束与下集预告

**参考资料**
- 高祖新、言方荣 主编，《概率论与数理统计》（第 2 版），南京大学出版社，2020 年，ISBN 9787305236167，第 7 章 §7.3、§7.4。[教材备案](https://fgxk.cpu.edu.cn/_upload/article/files/08/a7/712c75d643648d651520af0f10cb/567b9122-3f6e-4d9f-bfcf-40a02feac0cd.pdf#page=14)
- Student (W. S. Gosset, 1908), *The Probable Error of a Mean*, Biometrika, 6(1), 1–25. https://doi.org/10.1093/biomet/6.1.1
- J. Neyman (1937), *Outline of a Theory of Statistical Estimation Based on the Classical Theory of Probability*, Phil. Trans. R. Soc. A, 236, 333–380. https://doi.org/10.1098/rsta.1937.0005

**数据与素材声明**
- 教学虚构数据与模拟：贯穿本专题的 54 人三中心试验（低剂量组 6 人变化 `-3,-1,1,3,5,7`）及 `20/100` 阳性计数均为教学虚构算例；100 轮与 10,000 轮覆盖率演示（$N(2,4^2)$，`seed 20265301/20265302`）、AI 榜单配对分差（`seed 20265303`）及 10,000 轮二项覆盖验证（`seed 20265304`）均为确定性 Python 模拟重复试验（`sim_check.py`）。
- 历史肖像（均经裁切与统一暖银单色调羽化处理）：
  - William Sealy Gosset（约 1908 年，作者佚名，Wikimedia Commons [File:William Sealy Gosset.jpg](https://commons.wikimedia.org/wiki/File:William_Sealy_Gosset.jpg)，Public Domain 公有领域）。
  - Jerzy Neyman（1969 年摄于伯克利，Konrad Jacobs / Mathematisches Forschungsinstitut Oberwolfach，Wikimedia Commons [File:Jerzy_Neyman2.jpg](https://commons.wikimedia.org/wiki/File:Jerzy_Neyman2.jpg)，CC BY-SA 2.0 DE）。
- 其余纯黑舞台动态图形、数学公式与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 数理统计专题《从样本到结论》第 3 集（S5E03）
- 上一集：S5E02 · 同一批数据，为什么能估出不同的答案？（点估计与估计量评价）
- 下一集：S5E04 · 试验组变了，怎么判断它和对照组有差异？（参数假设检验）
- 关联旧集：S1E04（戈塞特与 t 分布）、S3E05（Bootstrap 与置换检验）
- 点估计指明方向，置信区间丈量误差疆界——小 σ 下集带你用检验和对照组正面交锋。

---

## B 站投稿简介

得到样本均值 x̄=2 和无偏方差 s²=14 之后，单个数字并不能说明估计有多准。本集是《钟形之外》数理统计专题《从样本到结论》第 3 集（对应教材第 7 章 §7.3–§7.4）：从小样本 t 枢轴量四行移项出发，手算低剂量组 6 人 95% 区间 [-1.927, 5.927]，用 100 轮（93/100）与 10,000 轮模拟（t(5) 95.20% vs 误套 z=1.96 跌至 89.14%）破除“真值有 95% 概率落在这个固定区间”的头号误解；再落地到大模型评测榜单配对区间（n=25/100/400）与 100 次观测 20 次阳性的总体率近似 95% 区间 [0.122, 0.278]，对照两类区间的标准误来源。

章节时间戳

参考：高祖新、言方荣《概率论与数理统计》第 2 版（南京大学出版社，2020）§7.3–§7.4；Student (1908, Biometrika)；Neyman (1937, Phil. Trans. R. Soc. A)。
声明：54 人三中心试验低剂量组（-3,-1,1,3,5,7）与 20/100 阳性计数为教学虚构算例，百轮/万轮覆盖与 AI 榜单均为确定性 Python 模拟；Gosset（约 1908，公有领域）与 Neyman（1969，Konrad Jacobs / MFO，CC BY-SA 2.0 DE）肖像引自 Wikimedia Commons；动画由 cinekit 纯 Python 渲染。

---

## 三、英文简介（YouTube）

After obtaining a point estimate ($\bar{x}=2$, $s^2=14$) in the previous episode, one question immediately follows: how precise is that single number? In Episode 3 of *From Samples to Conclusions* (our mathematical statistics series on BeyondTheBell), Little σ and I unpack what the "95%" in a 95% confidence interval actually means. Starting from William Sealy Gosset's 1908 small-sample $t$-pivot and Jerzy Neyman's 1937 frequentist framework, we invert the $t$ pivotal quantity in four zero-skip algebraic steps, work out the exact interval `[-1.927, 5.927]` for six illustrative trial changes, simulate 100 and 10,000 repeated draws to separate procedure coverage from the classic interpretation fallacy, apply confidence intervals to paired LLM benchmark differences, and close with a large-sample proportion interval (`20/100 → [0.122, 0.278]`) comparing standard error sources.

**What We Cover**
- **History**: Gosset (1908) on Student's $t$ distribution for unknown variance, and Neyman (1937) on frequentist interval estimation.
- **Core Derivation**: Inverting $T=(\bar{X}-\mu)/(S/\sqrt{n})\sim t_{n-1}$ line by line; finding $t_{0.025,5}=2.571$ vs. $z_{0.025}=1.960$; computing `[-1.927, 5.927]` for `(-3, -1, 1, 3, 5, 7)`; running 100 simulated draws (`93/100` hits) and 10,000 draws (`95.20%` with $t_5$ vs. `89.14%` when misusing $z=1.96$); debunking the fixed-interval probability fallacy and comparing 90% / 95% / 99% widths.
- **AI Benchmark Application**: Paired item-level score gaps ($\mu=+1.5, \sigma=8.0$) across $n=25$ (`[-1.81, +5.60]`), $n=100$ (`[-1.28, +2.32]`), and $n=400$ (`[+0.59, +2.23]`) showing why leaderboard gains require intervals.
- **Biostatistics & Proportions**: Interpreting the low-dose six-patient change interval (strictly within-group mean change, not yet a between-group treatment contrast vs. control), followed by a `20/100` proportion interval `[0.122, 0.278]` contrasting $t$-based mean SE against large-sample $z$-based proportion SE.

Key formulas:
$$\bar{X} \pm t_{\alpha/2,\,n-1}\frac{S}{\sqrt{n}}, \qquad \hat{p} \pm z_{\alpha/2}\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$$

**Chapters**
00:00 Beyond a Point Estimate: How Precise Is It?
00:56 The Pivotal Method: Known vs. Unknown σ
02:07 Four-Line Inversion of the t-Pivot
03:15 Worked Example: Six Low-Dose Changes [-1.927, 5.927]
04:37 100 Simulated Intervals: Where 95% Comes From
06:01 The #1 Misconception & Three Precision Knobs
07:20 AI Benchmarks: Paired Score Gaps & 95% CIs
08:40 Biostatistics: Reading a Small-Sample Mean CI
09:45 Proportion CI Short Example: 20/100 -> [0.122, 0.278]
11:24 Recap, Duality with S5E04 & Closing

**References**
- Gao Zuxin & Yan Fangrong (Eds.), *Probability Theory and Mathematical Statistics* (2nd ed.), Nanjing University Press, 2020, ISBN 9787305236167, Ch. 7 §7.3–§7.4.
- Student (W. S. Gosset, 1908), *The Probable Error of a Mean*, Biometrika, 6(1), 1–25. https://doi.org/10.1093/biomet/6.1.1
- J. Neyman (1937), *Outline of a Theory of Statistical Estimation Based on the Classical Theory of Probability*, Phil. Trans. R. Soc. A, 236, 333–380. https://doi.org/10.1098/rsta.1937.0005

**Data & Media Credits**
- Pedagogical data & simulations: The 54-participant fictitious 3-center trial (low-dose subset `-3, -1, 1, 3, 5, 7`) and `20/100` binary count are illustrative teaching examples. Repeated-sampling coverage runs (`N(2, 4^2)`, seeds `20265301/20265302`), paired AI benchmark runs (`seed 20265303`), and 10,000 binomial proportion runs (`seed 20265304`) are deterministic Python simulations (`sim_check.py`).
- Archival portraits via Wikimedia Commons (cropped and warm-silver graded for the dark stage):
  - William Sealy Gosset (c. 1908, unknown author, Public Domain): https://commons.wikimedia.org/wiki/File:William_Sealy_Gosset.jpg
  - Jerzy Neyman (1969, Konrad Jacobs / Mathematisches Forschungsinstitut Oberwolfach, CC BY-SA 2.0 DE): https://commons.wikimedia.org/wiki/File:Jerzy_Neyman2.jpg
- All vector graphics, math typesetting, and Little σ animations are procedurally rendered with `cinekit`.

**Series**
- Mathematical Statistics Series (*From Samples to Conclusions*), Episode 3 (S5E03).
- Previous: S5E02 — Point Estimation & Estimator Evaluation.
- Next: S5E04 — Parametric Hypothesis Testing (One-Sample Duality & Two-Sample Comparison).

---

## 四、标签（10 个）

`置信区间` `区间估计` `数理统计` `t分布` `参数估计` `生物统计学` `大模型评测` `概率论与数理统计` `数学可视化` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `04:37–06:01`（100 条模拟区间：95% 到底从哪来？）
- **标题**：95% 置信区间，真不是“真值有 95% 概率落在这段区间里”！
- **说明**：固定总体真值 μ = 2，每轮抽 6 个样本按 t 分布画出一条 95% 区间，连跑 100 轮实测 93 条罩住真值、7 条漏掉；跑满 10,000 轮精确收敛到 95.20%。区间一旦落地，真值要么在内要么在外，95% 属于这套反复抽样构造区间的方法本身——完整推导见主页 S5E03。

### 切片 2 · `03:15–04:37`（小样本误套 1.96 会有多惨？）
- **标题**：只有 6 个样本还硬套 1.96？一万轮实测：95% 置信区间直接缩水到 89%！
- **说明**：未知总体方差时用样本标准差 S 替代 σ，小样本必须改查自由度 n−1 的 t 分布：n=6 时临界值是 2.571 而非正态的 1.960。直接套 1.96 会把区间压窄 24%，长期覆盖率从 95% 掉到 89.14%。完整手算过程与公式移项见主页 S5E03。

### 切片 3 · `07:20–08:40`（看 AI 大模型榜单，为什么要盯紧置信区间？）
- **标题**：模型 A 在 25 道题上领先 1.9 分，为什么还不能宣布它更强？
- **说明**：当单题分差标准差高达 8 分、真实优势只有 +1.5 分时，只测 25 道题算出的 95% 置信区间宽达 [-1.81, +5.60]，大幅跨过零线；扩到 400 题区间才收紧为 [+0.59, +2.23] 稳稳高于零。只报均分不报区间等于隐藏噪声，完整拆解见主页 S5E03。
