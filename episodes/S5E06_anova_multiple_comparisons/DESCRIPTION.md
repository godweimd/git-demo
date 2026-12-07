# 视频简介与发布文案 · S5E06

- **对应成片**：`S5E06_总体F显著以后哪几组有差异_方差分析与多重比较_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 11:05 / 665.13s · 113.5 MB · 内嵌 10 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：总体 F 显著以后，哪几组真有差异？手推平方和分解与 Tukey 同时区间，如果还有第二个因素呢？
- **备选标题 1**：方差分析做完 F 显著就结束了吗？为什么不能直接做一堆两两 t 检验，一集讲透 §10.1–§10.3
- **备选标题 2**：从洛桑麦田到 AI 多配置消融：平方和正交分解、Tukey 同时置信区间与二因素交互作用
- **副标题**：钟形之外 S5E06 · 方差分析与多重比较（数理统计专题第 6 集）
- **抖音标题**：总体F显著以后哪几组真有差异？多重比较与交互作用

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

总体 $F$ 检验给出了显著结果，却只回答了“三组总体均值不全相等”，并没有点名到底哪几组之间有差异；如果在剂量之外还存在第二个因素，单看平均主效应又会不会误导结论？这一集是《钟形之外》数理统计专题《从样本到结论》第 6 集（对应教材第 10 章 §10.1–§10.3）：和小 σ 一起从 1919 年费雪在洛桑实验站的区组试验出发，补齐 54 人三中心虚构试验中心 1 的高剂量组，零跳步推导平方和分解并填完单因素方差表，用 10,000 轮零假设模拟直击多重检验的 FWER 膨胀陷阱，走通 Tukey HSD 同时置信区间与 2×2 二因素交互作用几何，再落地到 AI 四配置消融实验与临床三类比较层级。

**本集内容**
- **历史脉络**：回溯 1919 年罗纳德·费雪在洛桑农业实验站用麦田区组试验奠定方差分析，1934 年斯内德克以费雪姓氏命名 $F$ 分布，以及 1949 年图基（Tukey）与 1955 年邓尼特（Dunnett）的多重比较方法。
- **核心推导**：补齐中心 1 对照（均值 `-3`）、低剂量（均值 `+2`）、高剂量（均值 `+4`）共 18 人数据（总均值 `+1`）；零跳步证明交叉项因各组残差和为零而消失，得 $SST=306=SSB(156)+SSW(150)$、$F(2,15)=78/10=7.80$（临界值 `3.682`，$p=0.0048$）；通过 10,000 轮全局零假设模拟展示 $k=3/4/6$ 时未校正两两 $t$ 检验的 FWER 飙升至 `11.5% / 19.3% / 33.8%`；用学生化极差推出 Tukey 95% 同时置信区间（半宽 `4.74`），定位高/低剂量均胜对照，而高 vs 低（`+2.0`，区间 `[-2.74, +6.74]`）跨零不显著。
- **二因素交互**：用剂量 × 生物标志物分型（`B− / B+`）的 2×2 均值折线图对比无交互（平行线，差的差 `0`）与强交互（`B−` 差 `+2`、`B+` 差 `+12`，差的差 `+10`），说明即便合并边际差仍是 `+7`，强交互下也必须分亚型汇报（完整二因素方差表留给补集）。
- **AI 映射与生统落地**：在 4 配置 × 6 种子的大模型消融模拟（总体 $F(3,20)=7.89$，$p=0.00115$）中，演示未校正 LSD 如何对 `+CoT − Baseline (+2.7)` 误报显著，而 Tukey 同时区间 `[-0.53, +5.93]` 拦下假赢并锁定 `+RAG`；最后在三剂量临床试验中划清总体 $F$、预设剂量对照（Dunnett 半宽 `4.45` 窄于 Tukey `4.74`）与探索性全两两比较的三层边界，并衔接 S3E02 说明少组临床控 FWER 与万基因筛查控 FDR 的分工。

关键公式：
$$SST = SSB + SSW, \quad F = \frac{MSB}{MSW}; \qquad (\bar{x}_j - \bar{x}_i) \pm q_{\alpha,\,k,\,\nu}\sqrt{\frac{MSW}{n}}$$

**章节时间戳**
00:00 总体 F 显著后，谁和谁不同？
00:57 补齐高剂量组：三组 18 人亮相
02:00 平方和分解：SST = SSB + SSW
03:10 单因素方差表与 F 分布右尾
04:23 为什么不能直接做一堆两两 t 检验？
05:25 多重比较：Tukey 同时置信区间
06:46 第二个因素登场：交互作用的几何
08:00 AI 对照：多配置消融的同时比较
09:08 生统落地：三类比较的清晰边界
10:11 全集收束与下集预告

**参考资料**
- 高祖新、言方荣 主编，《概率论与数理统计》（第 2 版），南京大学出版社，2020 年，ISBN 9787305236167，第 10 章 §10.1–§10.3。[教材备案](https://fgxk.cpu.edu.cn/_upload/article/files/08/a7/712c75d643648d651520af0f10cb/567b9122-3f6e-4d9f-bfcf-40a02feac0cd.pdf#page=14) · [同 ISBN 电子书试读](https://www.sanmin.com.tw/product/eXrossPreview/2222221196821)
- R. A. Fisher (1925), *Statistical Methods for Research Workers*, Oliver and Boyd, Edinburgh.
- G. W. Snedecor (1934), *Calculation and Interpretation of Analysis of Variance and Covariance*, Collegiate Press, Ames, Iowa.
- J. W. Tukey (1949), *Comparing Individual Means in the Analysis of Variance*, *Biometrics*, 5(2), 99–114. https://doi.org/10.2307/3001913
- C. W. Dunnett (1955), *A Multiple Comparison Procedure for Comparing Several Treatments with a Control*, *Journal of the American Statistical Association*, 50(272), 1096–1121. https://doi.org/10.1080/01621459.1955.10501294

**数据与素材声明**
- 教学虚构数据与模拟：贯穿本专题的 54 人三中心虚构试验中心 1 全部三组 18 人数据（对照 `(-6,-4,-4,-3,-1,0)`、低剂量 `(-3,-1,1,3,5,7)`、高剂量 `(0,1,3,5,6,9)`）、剂量 × 生物标志物 2×2 交互均值图以及 AI 四配置 × 6 种子消融数据均为教学示意数据；10,000 轮全局零假设 FWER 膨胀实测（每组 $n=6$，`seed 20265601`）与精确分布分位数计算均为确定性 Python 程序验证（`sim_check.py`）。
- 历史肖像（经裁切与暖银单色调羽化处理）：
  - Ronald A. Fisher（约 1913 年，作者未注明，Wikimedia Commons [File:Youngronaldfisher2.JPG](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)，Public Domain 公有领域）。
- 其余纯黑舞台动态图形、数学公式与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 数理统计专题《从样本到结论》第 6 集（S5E06）
- 上一集：S5E05 · 数频数、排个名，分别能检验什么？（非参数假设检验）
- 下一集：S5E07 · 相关有多强，回归线又能预测多准？（相关分析与线性回归）
- 关联旧集：S1E05（费雪、方差分析与 F 分布）、S3E02（多重检验灾难与 FDR）
- 方差分析把混沌的总波动拆出秩序，多重比较与交互思维守住从差异走向结论的最后关口——小 σ 下集带你迈入相关与回归。

---

## B 站投稿简介

总体 F 检验给出显著结果后，其实只回答了“三组总体均值不全相等”，并没有点名哪几组之间有差异；如果现场还存在第二个因素，单看平均主效应又会不会误导结论？本集是《钟形之外》数理统计专题《从样本到结论》第 6 集（对应教材第 10 章 §10.1–§10.3）：补齐 54 人三中心虚构试验中心 1 的三剂量组（对照 -3 / 低剂量 +2 / 高剂量 +4），零跳步推导 SST=SSB+SSW（306=156+150）与 F(2,15)=7.80（p=0.0048）；用 10,000 轮零假设模拟揭开未校正两两 t 检验 FWER 膨胀至 11.5%/19.3%/33.8% 的陷阱；推导 Tukey HSD 同时置信区间与 2×2 二因素交互几何，并落地到 AI 四配置消融实验与临床三类比较层级（总体 F / Dunnett / Tukey / FDR）。

章节时间戳

参考：高祖新、言方荣《概率论与数理统计》第 2 版（南京大学出版社，2020）§10.1–§10.3；Fisher (1925)；Snedecor (1934)；Tukey (1949, Biometrics)；Dunnett (1955, JASA)。
声明：三中心试验中心 1 三组 18 人数据、2×2 交互图与 AI 四配置消融均为教学示意数据，万轮 FWER 模拟由 Python 确定性生成（seed 20265601）；Fisher（约 1913，公有领域）肖像引自 Wikimedia Commons；动画由 cinekit 纯 Python 渲染。

---

## 三、英文简介（YouTube）

An omnibus $F$-test came back significant—now what? A significant $F$-statistic only tells you that not all group means are equal; it never tells you which specific pairs differ, nor whether a second factor might reshape the story. In Episode 6 of *From Samples to Conclusions* (our mathematical statistics series on BeyondTheBell), Little σ and I trace analysis of variance from Ronald Fisher's 1919 Rothamsted wheat block trials through sum-of-squares decomposition, multiple comparisons, and two-factor interaction geometry. Using all three dose arms from Center 1 of our recurring 54-participant fictitious trial, a 10,000-run family-wise error simulation, a 4-config LLM ablation study, and a clinical comparison hierarchy, we show how simultaneous inference guards the step from observed differences to defensible conclusions.

**What We Cover**
- **History**: Fisher (1919/1925) at Rothamsted Experimental Station, Snedecor's (1934) naming of the $F$ distribution, Tukey's (1949) HSD simultaneous intervals, and Dunnett's (1955) many-to-one control contrasts.
- **One-Way ANOVA & Decomposition**: Completing Center 1's 18 participants across Control (`-3`), Low-Dose (`+2`), and High-Dose (`+4`) with grand mean `+1`; proving why the cross-term vanishes identically to yield $SST=306=SSB(156)+SSW(150)$ and $F(2,15)=78/10=7.80$ ($F_{0.05}=3.682$, $p=0.0048$).
- **Multiple Comparisons**: Simulating 10,000 global-null trials ($n=6$/group) to watch unadjusted pairwise $t$-test FWER climb to `11.5% / 19.3% / 33.8%` for $k=3,4,6$, then constructing 95% Tukey HSD simultaneous intervals (half-width `4.74`) showing both High and Low beat Control while High vs. Low (`+2.0`, `[-2.74, +6.74]`) crosses zero.
- **Two-Factor Interaction**: Comparing parallel (`0` difference-of-differences) vs. diverging (`B−: +2`, `B+: +12`, interaction `+10`) 2×2 Dose × Biomarker mean plots—showing why reporting only the `+7` marginal main effect misleads under strong interaction (full two-way ANOVA table reserved for a supplement).
- **AI Ablations & Biostatistics**: Applying Tukey intervals to a 4-config × 6-seed LLM ablation ($F(3,20)=7.89$, $p=0.00115$) where naive LSD falsely flags `+CoT − Baseline (+2.7)` while Tukey `[-0.53, +5.93]` filters out seed noise and isolates `+RAG`; closing with the clinical hierarchy of Omnibus $F$, pre-specified Dunnett (`4.45` < Tukey `4.74`), exploratory Tukey, and the FWER vs. FDR boundary from S3E02.

Key formulas:
$$SST = SSB + SSW, \quad F = \frac{MSB}{MSW}; \qquad (\bar{x}_j - \bar{x}_i) \pm q_{\alpha,\,k,\,\nu}\sqrt{\frac{MSW}{n}}$$

**Chapters**
00:00 After a Significant Omnibus F: Which Groups Differ?
00:57 Completing the High-Dose Arm: Three Groups, 18 Participants
02:00 Sum of Squares Decomposition: SST = SSB + SSW
03:10 One-Way ANOVA Table & the F(2, 15) Right Tail
04:23 Why You Cannot Run Naive Pairwise t-Tests
05:25 Multiple Comparisons: Tukey HSD Simultaneous CIs
06:46 Enter a Second Factor: Geometry of Interaction
08:00 AI Benchmarks: Simultaneous Multi-Config Ablation Comparisons
09:08 Biostatistics: Three Tiers of Clinical Comparisons (F, Dunnett, Tukey)
10:11 Recap & Next Episode Preview (S5E07)

**References**
- Gao Zuxin & Yan Fangrong (Eds.), *Probability Theory and Mathematical Statistics* (2nd ed.), Nanjing University Press, 2020, ISBN 9787305236167, Ch. 10 §10.1–§10.3.
- R. A. Fisher (1925), *Statistical Methods for Research Workers*, Oliver and Boyd, Edinburgh.
- G. W. Snedecor (1934), *Calculation and Interpretation of Analysis of Variance and Covariance*, Collegiate Press, Ames, Iowa.
- J. W. Tukey (1949), *Comparing Individual Means in the Analysis of Variance*, *Biometrics*, 5(2), 99–114. https://doi.org/10.2307/3001913
- C. W. Dunnett (1955), *A Multiple Comparison Procedure for Comparing Several Treatments with a Control*, *Journal of the American Statistical Association*, 50(272), 1096–1121. https://doi.org/10.1080/01621459.1955.10501294

**Data & Media Credits**
- Pedagogical data & simulations: Center 1's 18-participant three-dose changes (Control `(-6,-4,-4,-3,-1,0)`, Low `(-3,-1,1,3,5,7)`, High `(0,1,3,5,6,9)`), the 2×2 Dose × Biomarker interaction table, and the 4-config × 6-seed LLM ablation scores are illustrative teaching datasets. The 10,000-trial global-null FWER simulation (`seed 20265601`) and exact distribution quantiles are computed deterministically in `sim_check.py`.
- Archival portrait (cropped and warm-silver graded for the dark stage):
  - Ronald A. Fisher (c. 1913, unknown author, Public Domain, Wikimedia Commons): https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG
- All vector graphics, math typesetting, and Little σ animations are procedurally rendered with `cinekit`.

**Series**
- Mathematical Statistics Series (*From Samples to Conclusions*), Episode 6 (S5E06).
- Previous: S5E05 — Nonparametric Hypothesis Tests (Goodness-of-Fit & Rank-Sum).
- Next: S5E07 — Correlation Analysis & Linear Regression.

---

## 四、标签（10 个）

`方差分析` `ANOVA` `多重比较` `Tukey检验` `交互作用` `数理统计` `生物统计学` `大模型消融实验` `概率论与数理统计` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `04:23–05:25`（为什么不能直接做一堆两两 t 检验？）
- **标题**：6 组实验两两做普通 t 检验，全局无差异时假阳性率竟飙到 33.8%！
- **说明**：三组要配 3 对、四组 6 对、六组一下子涨到 15 对两两比较。我们在全局零假设下连跑 10,000 轮模拟，未校正两两 t 检验的整族假阳性率 FWER 依次飙到 11.5%、19.3% 和 33.8%；换用 Tukey HSD 同时校正后，无论几组都稳稳锁在 5% 红线附近——完整推导见主页 S5E06。

### 切片 2 · `06:46–08:00`（交互作用的几何直觉：为什么不能只报主效应？）
- **标题**：平均药效都是 +7，为什么在强交互下直接报主效应会严重误导？
- **说明**：把患者按生物标志物分成 B− 和 B+ 两个亚型画 2×2 均值折线图：无交互时两条线严格平行，两个组间差相减等于 0；强交互时 B− 只升 +2、B+ 暴涨 +12，差的差高达 +10，合并边际差却依然恰好是 +7。折线一旦明显张开，就必须分亚型解读——完整讲解见主页 S5E06。

### 切片 3 · `08:00–09:08`（AI 多配置消融实验：怎么拦住随机种子的“假赢”？）
- **标题**：+CoT 比基线高 2.7 分就敢写进论文亮点？Tukey 同时区间一秒拦下假赢！
- **说明**：4 个大模型配置各跑 6 个随机种子，总体 F(3,20)=7.89 显著。单看 +CoT 减基线 (+2.7)，未校正 t 检验区间 [+0.29, +5.11] 看似显著；可 4 组共有 6 对比较，换用 Tukey 同时区间立刻拉宽为 [-0.53, +5.93] 跨零拦假赢，真正扛住校正的只有 +RAG——完整拆解见主页 S5E06。
