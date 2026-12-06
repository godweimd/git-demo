# 视频简介与发布文案 · S3E02

- **对应成片**：`S3E02_多重检验灾难与FDR_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 11:13 / 672.79s · 130.83 MB · 内嵌 12 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：给死三文鱼做核磁共振测出“显著情绪”？一集讲透多重检验灾难与 FDR
- **备选标题 1**：多重检验与假发现率（FDR）：从搞笑诺奖死三文鱼，到 BH 留一法证明、AI 刷榜与两万基因火山图
- **备选标题 2**：为什么 GWAS 红线是 5×10^-8 而转录组都用 BH-FDR？四行零跳步证透假发现率
- **副标题**：钟形之外 S3E02 · 多重检验灾难与 FDR（假发现率）

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

2009 年，神经科学家 Bennett 团队把一条从超市买来的死大西洋三文鱼推进核磁共振仪，给它看人类社交情绪照片。在全扫描区域 8,064 个体素上未做校正、仅按 $p < 0.001$ 检验时，软件竟在死鱼大脑与脊柱空腔测出 16 个“显著活跃”体素；一旦加上多重检验校正，16 个亮点瞬间归零。这一集和小 σ 从这座 2012 年搞笑诺贝尔神经科学奖实验出发，拆解单次 5% 门槛在成千上万次检验下如何雪崩，对比 1936/1961 Bonferroni-Dunn 并集界防线的保守代价，完整四行零跳步用留一法证明 1995 年 Benjamini-Hochberg（BH）假发现率定理，再走进 AI 多榜单刷 SOTA 与超参数胜者诅咒、20,000 基因转录组火山图，以及 GWAS 百万 SNP 的 $5\times 10^{-8}$ 全基因组显著红线。

**本集内容**
- **历史故事**：2009/2010 年 Bennett 等人的死三文鱼 fMRI 实验（8,064 体素、16 个未校正活跃体素，获 2012 搞笑诺贝尔神经科学奖）；1936 年 Carlo Emilio Bonferroni 概率不等式与 1961 年 Olive Jean Dunn 的多重比较框架；1995 年 Yoav Benjamini 与 Yosef Hochberg 提出假发现率（FDR）并开启高通量统计时代。
- **核心推导**：量化族错误率 $\text{FWER} = 1-(1-\alpha)^m$ 的爆炸（20 次 64.2%、50 次 92.3%、100 次 99.4%、两万纯噪声基因期望蹦出 1,000 个假阳性）；用并集界一步证明 Bonferroni $\alpha'=\alpha/m$ 无需独立性假设，并展示其在 $Z\sim\mathcal{N}(3.5,1)$ 下两万基因效能从 93.8% 暴跌至 11.3%；用 $m=10, q=0.10$ 算例走通 BH 阶梯斜线与最大 $k^*=5$ 捞回机制、从 $p$ 值直方图推出斜线直觉，再以独立情形留一法四行零跳步消去 $R^{(-i)}$ 精确证明 $\text{FDR}=\frac{m_0}{m}q\le q$，并附 5,000 次蒙特卡洛验算（实测 3.97% 贴合理论 4.00%）及 2001 年 BY 相关性推广。
- **AI 与大模型映射**：通过 10,000 次零真实提升的 50 榜单空模拟，展示未校正时至少刷出 1 个 $p<0.05$ “假 SOTA”的概率高达 92.3%（平均每次白捡 2.51 个榜单）；演示 100 组零增益超参数海选的胜者诅咒（验证集最优 +2.52%，独立测试集跌回 +0.05%）；施加 BH-FDR（$q=0.05$）后，假 SOTA 误报率从 92.3% 压回 5.2%。
- **生物医药场景**：构建 20,000 基因 RNA-seq 火山图教学仿真（19,500 噪声 + 500 真实差异表达基因），对比未校正 $p<0.05$（混入 1,012 个噪声，假货占比 67.8%）、Bonferroni（0 假货但召回跌至 42.2%，漏掉 57.8%）与 BH-FDR $q=0.05$（捞出 385 个真基因、召回 77.0%，实测假货仅 4.9%）；结合 Pe'er 等（2008）估算约百万等效独立检验推导 GWAS 曼哈顿图 $5\times 10^{-8}$ 红线，总结“探索发现用 FDR，确证认定守 FWER”的双轨原则。

关键公式：
$$\text{FWER} = 1 - (1-\alpha)^m, \qquad \text{FDR} = \mathbb{E}\!\left[\frac{V}{\max(R, 1)}\right] \le \frac{m_0}{m}\,q \le q \quad \left(p_{(k)} \le \frac{k}{m}\,q\right)$$

**章节时间戳**
00:00 死三文鱼的“显著情绪”
00:56 多重检验的假阳性爆炸
01:56 Bonferroni 校正与保守代价
02:57 从 FWER 到 FDR
03:42 BH 阶梯排序法与最大 k*
04:45 为什么恰好是这条斜线？
05:35 留一法四行零跳步证明
07:24 AI 多榜单刷 SOTA 陷阱
08:29 20,000 基因转录组火山图
09:31 GWAS 全基因组显著红线
10:23 一张蓝图，三个世界
10:56 结语

**参考资料**
- C. M. Bennett, A. A. Baird, M. B. Miller & G. L. Wolford (2010), *Neural Correlates of Interspecies Perspective Taking in the Post-Mortem Atlantic Salmon: An Argument for Proper Multiple Comparisons Correction*, Journal of Serendipitous and Unexpected Results, 1(1), 1–5. https://prefrontal.org/files/posters/Bennett-Salmon-2009.pdf
- O. J. Dunn (1961), *Multiple Comparisons Among Means*, Journal of the American Statistical Association, 56(293), 52–64. https://doi.org/10.1080/01621459.1961.10482090
- Y. Benjamini & Y. Hochberg (1995), *Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing*, Journal of the Royal Statistical Society: Series B, 57(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- Y. Benjamini & D. Yekutieli (2001), *The Control of the False Discovery Rate in Multiple Testing under Dependency*, The Annals of Statistics, 29(4), 1165–1188. https://doi.org/10.1214/aos/1013699998
- I. Pe'er, R. Yelensky, D. Altshuler & M. J. Daly (2008), *Estimation of the Multiple Testing Burden for Genomewide Association Studies of Nearly All Common Variants*, Genetic Epidemiology, 32(4), 381–385. https://doi.org/10.1002/gepi.20303

**数据与素材声明**
- 论文报告值与精确计算：死三文鱼 fMRI 扫描体素数（`8,064`）、未校正门槛（`p < 0.001`）下检出的活跃体素数（`16`）与校正后归零（`0`）取自 Bennett 等（2009/2010），纯随机期望 `8064 × 0.001 = 8.06` 经 Python 精确复算；FWER 爆炸曲线、Bonferroni 效能坍塌表（`Z ~ N(3.5, 1)`）与 Pe'er 等（2008）约 `10^6` 等效独立检验导出的 `0.05 / 10^6 = 5×10^-8`（`-log10 p = 7.30`）均由 `sim_check.py` 精确计算。
- 教学示意模拟：BH 阶梯法 `m = 10, q = 0.10` 小算例、5,000 次独立检验蒙特卡洛验算（理论 `4.00%` vs 实测 `3.97%`）、10,000 次 AI 50 榜单零提升空模拟（92.3% 至少 1 个假 SOTA，BH 校正压回 5.2%）与 100 组零增益超参数胜者诅咒（验证集 `+2.52%` → 测试集 `+0.05%`）、20,000 基因 RNA-seq 火山图（19,500 噪声 + 500 真实差异表达基因，种子 `20260310`）及 22 条人类常染色体 GWAS 曼哈顿图均为 `sim_check.py` 生成的教学数值模拟，用以直观展示统计机制，并非特定商业大模型或实测患者队列数据。
- 历史肖像许可声明（均经裁切、暖银单色调与柔和椭圆羽化处理）：
  - 卡洛·埃米利奥·邦弗朗尼（Carlo Emilio Bonferroni）肖像：约 1920 年代，作者佚名，引自 Wikimedia Commons（[File:Carlo Emilio Bonferroni.jpg](https://commons.wikimedia.org/wiki/File:Carlo_Emilio_Bonferroni.jpg)，Public Domain 公有领域）。
  - 约阿夫·本杰明尼（Yoav Benjamini）肖像：作者 `ayeletb`，引自 Wikimedia Commons（[File:Yoav Benjamini.jpg](https://commons.wikimedia.org/wiki/File:Yoav_Benjamini.jpg)，CC BY-SA 1.0）。
- 死三文鱼 fMRI 矢量示意图、全部数学公式排版、曲线图表与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第三季《检验、因果与生命科学》第 2 集，紧接 S3E01 单一假设检验，系统解决高通量时代同时检验成千上万个假设的误报与效能困境。
- 相邻集数：上一集 S3E01《女士品茶与假设检验的百年之争》｜下一集预告：S3E03《回归与逻辑回归：从高尔顿的身高到 softmax》

把望远镜扫过整片星空，总会有几颗噪点恰好闪烁；多重检验校正，是分辨星辰与幻觉的滤光片。这里是钟形之外，和小 σ 一起，我们下一集见。

---

## B 站投稿简介

2009 年，Bennett 团队把一条死三文鱼放进核磁共振仪，给它看人类社交情绪照片。在 8,064 个体素上未做校正、按 p < 0.001 检验时，竟在死鱼大脑与脊柱测出 16 个“显著活跃”体素；加上多重检验校正后瞬间归零。这一集和小 σ 从这座搞笑诺贝尔奖实验出发，拆解单次 5% 门槛在成千上万次检验下如何雪崩，对比 Bonferroni 校正的保守代价，用留一法四行零跳步证明 Benjamini-Hochberg（BH）假发现率定理，再看 AI 多榜单刷 SOTA、20,000 基因转录组火山图与 GWAS 百万 SNP 的 5e-8 红线。

本集内容
- 从 2009 死三文鱼 fMRI、1936/1961 Bonferroni-Dunn 到 1995 Benjamini-Hochberg，梳理多重检验的百年破局。
- 量化 FWER 爆炸与 Bonferroni 效能坍塌，通过 m=10 算例与直方图直觉讲透 BH 阶梯斜线，并完成独立情形留一法四行消元证明与 5,000 次蒙特卡洛验算。
- 用 10,000 次 50 榜单空模拟与百组超参海选，揭示 AI 刷假 SOTA（92.3% 误报，BH 压回 5.2%）与胜者诅咒。
- 结合 20,000 基因 RNA-seq 火山图与 22 染色体 GWAS 曼哈顿图（5e-8 红线），总结“探索用 FDR、确证守 FWER”的双轨法则。

章节时间戳

参考资料
- Bennett et al. (2010), Post-Mortem Atlantic Salmon fMRI https://prefrontal.org/files/posters/Bennett-Salmon-2009.pdf
- Dunn (1961), Multiple Comparisons Among Means https://doi.org/10.1080/01621459.1961.10482090
- Benjamini & Hochberg (1995), Controlling the False Discovery Rate https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- Benjamini & Yekutieli (2001), FDR under Dependency https://doi.org/10.1214/aos/1013699998
- Pe'er et al. (2008), GWAS Multiple Testing Burden https://doi.org/10.1002/gepi.20303

数据与素材声明
死三文鱼 8,064 体素与 16 个未校正活跃体素取自 Bennett 等（2009/2010），GWAS 约 10^6 等效检验与 5e-8 红线取自 Pe'er 等（2008）；BH 算例、5,000 次 MC、AI 50 榜单与超参模拟、20,000 基因火山图及曼哈顿图均为教学数值模拟。邦弗朗尼肖像为公有领域，本杰明尼肖像源自 Wikimedia Commons（ayeletb, CC BY-SA 1.0）；其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Why a Dead Salmon Showed "Significant" Brain Activity — Multiple Testing & False Discovery Rate (FDR)
- **Alt 1**: From the Ig Nobel Dead Salmon to the 4-Line Benjamini–Hochberg Proof, AI SOTA Snooping & RNA-seq Volcano Plots
- **Alt 2**: Bonferroni vs. Benjamini–Hochberg FDR: The Math Behind RNA-seq Volcano Plots and the GWAS 5×10^-8 Line

**Description**

In 2009, neuroscientist Craig Bennett and colleagues placed a dead Atlantic salmon inside an fMRI scanner and showed it photos of human social emotions. Testing 8,064 voxels at an uncorrected p < 0.001 produced 16 "significantly active" voxels inside a dead fish—all of which vanished to zero once multiple-comparisons correction was applied. In this episode of BeyondTheBell, Little σ and I trace the arc from that 2012 Ig Nobel Prize experiment to Bonferroni–Dunn (1936/1961) and Benjamini–Hochberg (1995), derive the leave-one-out proof of FDR control in four zero-skip steps, and apply the exact same math to AI benchmark SOTA snooping, 20,000-gene RNA-seq volcano plots, and the iconic 5×10^-8 GWAS Manhattan line.

**In this episode**
- **History**: Bennett et al.'s (2009/2010) post-mortem Atlantic salmon fMRI experiment (2012 Ig Nobel Prize in Neuroscience); Bonferroni's inequality (1936) and Olive Jean Dunn's multiple-comparison framework (1961); Yoav Benjamini & Yosef Hochberg's 1995 False Discovery Rate revolution.
- **Core Derivation**: FWER explosion `1 - (1 - α)^m` (`64.2%` at 20 tests, `92.3%` at 50, `99.4%` at 100, and 1,000 expected false positives across 20,000 null genes); the one-line union-bound proof of Bonferroni (`α' = α/m`, valid under arbitrary dependence) and its power collapse (`93.8%` down to `11.3%` at 20,000 genes for `Z ~ N(3.5, 1)`); the 2×2 discovery table (`V, S, R = V + S`), a worked `m = 10, q = 0.10` step-up BH example showing why we pick the *largest* `k* = 5`, p-value histogram geometry, a four-line zero-skip leave-one-out proof canceling `R^(-i)` to yield `FDR = (m0/m)·q ≤ q`, plus a 5,000-run Monte Carlo check (`3.97%` empirical vs. `4.00%` exact) and Benjamini–Yekutieli (2001) under dependence.
- **AI & LLMs**: A 10,000-trial null simulation across 50 independent benchmarks (`92.3%` chance of ≥ 1 false SOTA at `p < 0.05`, averaging `2.51` fake wins per run), 100-config hyperparameter Winner's Curse (`+2.52%` validation peak dropping to `+0.05%` on an independent test set), and how BH (`q = 0.05`) pushes false SOTA rates back down to `5.2%`.
- **Biostatistics**: A 20,000-gene RNA-seq volcano simulation (`19,500` null + `500` true DE genes) contrasting raw `p < 0.05` (`67.8%` FDP), Bonferroni (`0.0%` FDP but `42.2%` recall), and BH `q = 0.05` (`77.0%` recall with `4.9%` empirical FDP); Pe'er et al.'s (2008) ~1 million effective independent SNPs explaining the GWAS `5×10^-8` (`-log10 p = 7.30`) Manhattan line; and the dual-track rule—FDR for high-throughput discovery, FWER for confirmatory claims.

Key equations:
FWER = 1 - (1 - α)^m,   FDR = E[ V / max(R, 1) ] ≤ (m0 / m)·q ≤ q   (BH step-up: p_(k) ≤ (k / m)·q)

**Chapters**
00:00 The Dead Salmon's "Significant Emotions"
00:56 The False-Positive Explosion (FWER)
01:56 Bonferroni Correction & Power Collapse
02:57 Paradigm Shift: From FWER to FDR
03:42 The BH Step-Up Rule & Largest k*
04:45 Why That Exact Diagonal Line?
05:35 Four-Line Leave-One-Out Proof of BH
07:24 AI Benchmark SOTA Snooping & Winner's Curse
08:29 20,000-Gene RNA-seq Volcano Plot
09:31 GWAS Manhattan Plot & the 5×10^-8 Line
10:23 One Blueprint, Three Worlds
10:56 Outro

**References**
- C. M. Bennett et al. (2010), *JSUR*, 1(1), 1–5. https://prefrontal.org/files/posters/Bennett-Salmon-2009.pdf
- O. J. Dunn (1961), *JASA*, 56(293), 52–64. https://doi.org/10.1080/01621459.1961.10482090
- Y. Benjamini & Y. Hochberg (1995), *JRSSB*, 57(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- Y. Benjamini & D. Yekutieli (2001), *Annals of Statistics*, 29(4), 1165–1188. https://doi.org/10.1214/aos/1013699998
- I. Pe'er et al. (2008), *Genetic Epidemiology*, 32(4), 381–385. https://doi.org/10.1002/gepi.20303

**Data & Media Credits**
- Reported counts & exact calculations: Post-mortem salmon scan counts (`8,064` voxels, `16` uncorrected significant voxels at `p < 0.001`, `0` after correction) are from Bennett et al. (2009/2010); GWAS effective independent testing burden (`~10^6` SNPs → `5×10^-8`) follows Pe'er et al. (2008). FWER curves and Bonferroni power tables are computed exactly in `sim_check.py`.
- Pedagogical simulations: The `m = 10` BH step-up walkthrough, 5,000-run BH Monte Carlo verification (`3.97%` vs. `4.00%`), 10,000-trial 50-benchmark AI null snooping & 100-hyperparameter Winner's Curse simulation, 20,000-gene RNA-seq volcano plot (seed `20260310`), and 22-chromosome GWAS Manhattan plot are synthetic teaching simulations computed in Python/NumPy (`sim_check.py`).
- Archival portraits via Wikimedia Commons (cropped and warm-monochrome graded for the dark stage):
  - Carlo Emilio Bonferroni (c. 1920s, unknown author, Public Domain): https://commons.wikimedia.org/wiki/File:Carlo_Emilio_Bonferroni.jpg
  - Yoav Benjamini (author `ayeletb`, CC BY-SA 1.0): https://commons.wikimedia.org/wiki/File:Yoav_Benjamini.jpg
- All vector diagrams (including the dead salmon fMRI schematic), math typesetting, and Little σ animations are procedurally rendered with `cinekit`.

**Series**
- Season 3 (*Testing, Causality & Life Sciences*), Episode 2.
- Previous: S3E01 — Lady Tasting Tea & Hypothesis Testing | Next: S3E03 — Linear & Logistic Regression: From Galton to Softmax

---

## 四、标签（10 个）

`多重检验` `假发现率` `FDR` `Bonferroni` `Benjamini-Hochberg` `数理统计` `生物统计学` `RNA-seq` `GWAS` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `00:00–00:56`（搞笑诺贝尔奖：给死三文鱼做脑部核磁共振）
- **标题**：把一条死三文鱼放进核磁共振仪，为什么能测出“显著情绪”？
- **说明**：2009 年，神经科学家 Bennett 团队把超市买来的死大西洋三文鱼推进 fMRI，给它看人类社交照片。全扫描区 8,064 个体素不做多重检验校正，仅按 p < 0.001 就测出 16 个“活跃体素”；一旦加上校正，16 个亮点瞬间归零。单次 5% 很安全，检验成千上万次就是假阳性雪崩。完整推导见主页 S3E02。

### 切片 2 · `05:35–06:40`（四行留一法消元：BH 假发现率的绝杀证明）
- **标题**：不用高深测度论，四行留一法证明 10 万引用神论文 BH-FDR！
- **说明**：Benjamini-Hochberg 的排序斜线 p_(k) ≤ (k/m)·q 为什么能精准把假发现比例锁在 q 以内？挑出任意一个真零假设 i，冻住其余 m-1 个 p 值，定义把 p_i 置 0 时的独立拒绝数 R^(-i)。对均匀分布的 p_i 取条件期望，分子和分母上的 R^(-i) 严丝合缝消掉，只剩干净的 q/m，求和即得 FDR = (m0/m)·q ≤ q。完整推导见主页 S3E02。

### 切片 3 · `07:24–08:29`（AI 50 榜单零提升模拟：92.3% 刷出“假 SOTA”）
- **标题**：新模型和基线一模一样，为什么在 50 个榜单上 92.3% 都能刷出“显著 SOTA”？
- **说明**：我们跑了 10,000 次完全零真实提升的 50 榜单空模拟：未做多重检验校正时，92.3% 的实验都会至少撞出 1 个 p < 0.05 的“假 SOTA”，平均白捡 2.51 个榜单；100 组零增益超参数海选验证集虚高 +2.52%，一上测试集就跌回 +0.05%。施加 BH-FDR 校正后，假 SOTA 误报率立刻压回 5.2%。完整正片见主页 S3E02。
