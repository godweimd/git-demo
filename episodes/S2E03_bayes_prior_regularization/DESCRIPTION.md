# 视频简介与发布文案 · S2E03

- **对应成片**：`S2E03_贝叶斯定理先验与正则化_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 08:30 / 510.42s · 95.38 MB · 内嵌 11 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：为什么“先验”会变成正则化？贝叶斯定理、L1/L2 与不确定性
- **备选标题 1**：连抛三次正面为什么不该估成 100%？从贝叶斯遗稿到 L1/L2 正则化、大模型与癌症早筛
- **备选标题 2**：一行公式三种模样：高斯先验变 L2、拉普拉斯变 L1，以及低患病率早筛为何九成假阳性
- **副标题**：钟形之外 S2E03 · 贝叶斯定理：先验、正则化与不确定性

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

拿一枚普通硬币连抛三次，结果全是正面。按最大似然估计，正面概率会被直接估成百分之百，意思是反面永远不可能出现。但你直觉上绝不会这么想——因为动手之前，脑子里就已经带着“硬币大概率接近均匀”的先验判断。换成几百万参数的神经网络，只要样本有限，单靠最大似然一样会把偶然当成必然。这一集和小 σ 从 1761 年托马斯·贝叶斯的未发表遗稿、1763 年好友理查德·普莱斯代读皇家学会、1774 与 1814 年拉普拉斯算出“明天太阳升起的概率”讲起，零跳步推出最大后验估计（MAP）如何把高斯先验长成 L2 权重衰减、把拉普拉斯先验长成 L1 稀疏 Lasso，再跨过点估计走进贝叶斯神经网络、Laplace-LoRA 与少样本上下文学习（ICL），最后回到医院体检科，用自然频率树拆解低患病率癌症早筛“双 99% 却有九成假阳性”与序贯复核的底层逻辑。

**本集内容**
- **历史故事**：1761 年英国牧师托马斯·贝叶斯去世后留下未发表手稿（历史上无确凿存世肖像）；1763 年好友理查德·普莱斯整理并代读给英国皇家学会；1774 年拉普拉斯独立写出今天通用的贝叶斯公式，并在 1814 年《概率的哲学随笔》里按 5,000 年（1,826,213 天）记录算出“明天太阳照常升起”的相继律赔率 1,826,214 : 1，同时随即补充：若掌握天体物理规律，概率远高于此。
- **核心推导**：由联合概率乘法法则一行推出 $p(\theta\mid D)\propto p(D\mid\theta)\,p(\theta)$，演示均匀先验 $\text{Beta}(1,1)$ 看到 3 次正面后得到后验均值 $4/5 = 0.80$ 以及样本量从 3 增至 200 时的后验收窄过程；对最大后验估计（MAP）两边取负对数，证明负对数似然对应拟合损失、负对数先验对应正则惩罚——高斯先验直接导出岭回归 / L2 正则化（$\lambda=\sigma^2/\tau^2$），拉普拉斯先验直接导出 Lasso / L1 正则化（$\lambda=2\sigma^2/b$）；用二维圆形与菱形约束外切几何及 20 特征真实稀疏模拟（3 真信号 + 17 纯噪声），对比 OLS（误差 1.814）、Ridge（误差 1.361，20/20 全非零）与 Lasso（误差 0.675，15/17 噪声精确归零）。
- **AI 与大模型映射**：指出点估计丢掉分布宽度的局限，用一维贝叶斯 RBF 回归展示数据区标准差 `0.17` 到了缺口与陌生区立刻张开至 `0.63`（约 3.7 倍）；介绍 Blundell 等（2015）贝叶斯神经网络与 Yang 等（ICLR 2024）Laplace-LoRA 如何只对低秩适配器做拉普拉斯高斯近似以压低大模型过度自信；解读 Xie 等（ICLR 2022）将少样本上下文学习（ICL）解释为“零权重更新下的隐式贝叶斯概念推断”。
- **生物医药场景**：用 Gigerenzer & Hoffrage（1995）倡导的自然频率树展开一万人低患病率（0.1%）癌症早筛示意模型：在灵敏度与特异度均为 99% 时，真阳性约 9.9 人、假阳性达 99.9 人，初筛阳性真患病概率仅约 `9.0%`；将 `9.0%` 作为新先验再做一次条件独立的影像或活检复核，若仍为阳性，后验概率即跃升至 `90.8%`。

关键公式：
$$p(\theta\mid D) = \frac{p(D\mid\theta)\,p(\theta)}{p(D)} \propto p(D\mid\theta)\,p(\theta), \qquad \hat w_{\text{MAP}} = \arg\min_w \big[-\log p(D\mid w) - \log p(w)\big]$$

**章节时间戳**
00:00 遗稿与明天的太阳
00:56 连抛三次正面
01:34 贝叶斯定理
02:20 从 MAP 到损失函数
02:59 高斯先验与 L2
03:44 拉普拉斯先验与 L1
04:39 BNN 与 Laplace-LoRA
05:38 上下文学习的贝叶斯解释
06:30 癌症早筛与序贯复核
07:39 一条公式，三种模样
08:12 结语

**参考资料**
- Thomas Bayes & Richard Price (1763), *An Essay towards solving a Problem in the Doctrine of Chances*, Philosophical Transactions of the Royal Society, 53, 370–418. https://doi.org/10.1098/rstl.1763.0053
- Pierre-Simon Laplace (1774), *Mémoire sur la probabilité des causes par les événements*; (1814), *Essai philosophique sur les probabilités*.
- David R. Bellhouse (2004), *The Reverend Thomas Bayes, FRS: A Biography to Celebrate the Tercentenary of His Birth*, Statistical Science, 19(1), 3–43（考证贝叶斯无确凿存世肖像）.
- Arthur E. Hoerl & Robert W. Kennard (1970), *Ridge Regression: Biased Estimation for Nonorthogonal Problems*, Technometrics, 12(1), 55–67.
- David J. C. MacKay (1992), *Bayesian Interpolation*, Neural Computation, 4(3), 415–447.
- Robert Tibshirani (1996), *Regression Shrinkage and Selection via the Lasso*, Journal of the Royal Statistical Society: Series B, 58(1), 267–288.
- Charles Blundell, Julien Cornebise, Koray Kavukcuoglu & Daan Wierstra (2015), *Weight Uncertainty in Neural Networks*, ICML 2015. https://arxiv.org/abs/1505.05424
- Sang Michael Xie, Aditi Raghunathan, Percy Liang & Tengyu Ma (2022), *An Explanation of In-context Learning as Implicit Bayesian Inference*, ICLR 2022. https://arxiv.org/abs/2111.02080
- Adam X. Yang, Maxime Robeyns, Xi Wang & Laurence Aitchison (2024), *Bayesian Low-Rank Adaptation for Large Language Models*, ICLR 2024. https://arxiv.org/abs/2308.13111
- Gerd Gigerenzer & Ulrich Hoffrage (1995), *How to Improve Bayesian Reasoning Without Instruction: Frequency Formats*, Psychological Review, 102(4), 684–704. https://doi.org/10.1037/0033-295X.102.4.684

**数据与素材声明**
- 真实数值计算：片中拉普拉斯日出相继律（`n = 1,826,213`，赔率 `1,826,214 : 1`）、Beta-二项共轭后验曲线（`n = 3, 10, 50, 200`）、稀疏线性回归对比模拟（`n = 25, p = 20`，3 个真信号 + 17 个纯噪声特征；OLS 误差 `1.814` 非零 `20/20`、Ridge 误差 `1.361` 非零 `20/20`、Lasso 误差 `0.675` 非零 `5/20` 且 `15/17` 噪声归零）、一维贝叶斯 RBF 回归预测标准差（数据区 `0.166` / 画面约 `0.17`，中间缺口 `0.634` 与外推区 `0.620` / 画面约 `0.63`）、以及四候选潜在概念 ICL 贝叶斯后验演化（`k = 0`: `25%`，`k = 1`: `53.1%`，`k = 3`: `93.5%`，`k = 5`: `99.8%`），均由仓库内 `sim_check.py` 与场景脚本通过 Python / NumPy 真实计算生成。
- 教学示意说明：一万人低患病率（`0.1%`）双 `99%` 癌症早筛自然频率树（真阳性 `9.9` 人、假阳性 `99.9` 人、初筛后验 `9.02%` ≈ `9.0%`、条件独立二次确证后验 `90.75%` ≈ `90.8%`）为本集构建的教学示意算例，用于演示 Gigerenzer & Hoffrage (1995) 的自然频率框架与序贯贝叶斯更新思想，并非特定临床试验报告值；实际临床复核须评估两次检查之间的条件相关性。Laplace-LoRA 低秩适配器框图为结构示意图。
- 历史肖像许可声明：
  - 托马斯·贝叶斯：学界考证无确凿存世肖像（Bellhouse 2004），片中以 1763 年皇家学会《哲学汇刊》第 53 卷手稿徽章呈现，避免误用存疑版画。
  - 理查德·普莱斯肖像：Benjamin West 绘于 1784 年，引自 Wikimedia Commons（[File:Richard Price West.jpg](https://commons.wikimedia.org/wiki/File:Richard_Price_West.jpg)，公有领域 Public Domain，画面进行了裁切与统一色调处理）。
  - 皮埃尔-西蒙·拉普拉斯肖像：Jean-Baptiste Paulin Guérin 绘（19 世纪初），引自 Wikimedia Commons（[File:Pierre-Simon, marquis de Laplace (1745-1827) - Guérin.jpg](https://commons.wikimedia.org/wiki/File:Pierre-Simon,_marquis_de_Laplace_(1745-1827)_-_Gu%C3%A9rin.jpg)，公有领域 Public Domain，画面进行了裁切与统一色调处理）。
- 其余全部曲线、几何外切图形、公式排版与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第二季《信息、似然与推断》独立单集，无需前置观看即可理解。
- 相邻集数：上一集 S2E02《Fisher 信息与 Cramér-Rao 下界》｜下一集预告：S2E04《香农熵与 KL 散度：给大模型套上缰绳》

先验不是偏见，而是把不确定性写进方程的起点。这里是钟形之外，和小 σ 一起，下一集见。

---

## B 站投稿简介

普通硬币连抛三次全是正面，最大似然估计会断言正面概率 100%，但你的直觉绝不会同意——因为你脑中自带先验。换成几百万参数的神经网络，只要样本有限，单靠最大似然一样会把偶然当成必然。这一集和小 σ 从贝叶斯遗稿与拉普拉斯日出问题出发，零跳步推出高斯先验如何变 L2、拉普拉斯先验如何变 L1，再走过 BNN、Laplace-LoRA、少样本上下文学习与低患病率癌症早筛的假阳性陷阱。

本集内容
- 1761 年贝叶斯留遗稿（无确凿存世肖像）、1763 年普莱斯代读皇家学会、1774/1814 年拉普拉斯通用贝叶斯公式与日出相继律（赔率 1,826,214:1）。
- 一行推出贝叶斯定理并展示 Beta-二项共轭收敛；对 MAP 取负对数，零跳步导出高斯先验⇒L2 岭回归（λ=σ²/τ²）与拉普拉斯先验⇒L1 稀疏 Lasso（λ=2σ²/b），配精确外切几何与 20 特征稀疏模拟（Lasso 将 15/17 噪声精确归零）。
- 超越单点估计：1D 贝叶斯回归展示缺口与陌生区不确定带张开近 4 倍（0.17 vs 0.63），介绍 Laplace-LoRA（ICLR 2024）低秩后验近似与少样本上下文学习（ICL，Xie et al. 2022）的隐式贝叶斯推断。
- 回到生物医药：用自然频率树拆解低患病率（0.1%）双 99% 癌症早筛初筛阳性为何仅 9.0% 真患病，以及条件独立二次复核如何将后验推升至 90.8%。

章节时间戳

参考资料
- Bayes & Price (1763), Phil. Trans. R. Soc. https://doi.org/10.1098/rstl.1763.0053
- Laplace (1774, 1814); Hoerl & Kennard (1970); MacKay (1992); Tibshirani (1996)
- Blundell et al. (2015), BNN https://arxiv.org/abs/1505.05424
- Xie et al. (2022), ICL as Implicit Bayesian Inference https://arxiv.org/abs/2111.02080
- Yang et al. (2024), Laplace-LoRA https://arxiv.org/abs/2308.13111
- Gigerenzer & Hoffrage (1995), Psychological Review https://doi.org/10.1037/0033-295X.102.4.684

数据与素材声明
稀疏回归（n=25, p=20）、1D 贝叶斯 RBF 回归及 ICL 四概念后验均由 Python/NumPy 真实计算；万人双 99% 癌症早筛与二次复核为教学示意算例，非临床报告值。历史肖像来自 Wikimedia Commons 公有领域：普莱斯（Benjamin West, 1784）、拉普拉斯（Guérin），贝叶斯无确凿存世肖像故用 1763 手稿徽章。其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Why Priors Become Regularization: Bayes' Theorem, L1/L2 & Uncertainty
- **Alt 1**: Three Heads in a Row Isn't 100%: From Bayes' Manuscript to Ridge, Lasso, LLMs & Cancer Screening
- **Alt 2**: One Equation, Three Worlds: MAP Regularization, Bayesian LoRA & Base-Rate Screening

**Description**

Flip an ordinary coin three times and get three heads. Maximum likelihood estimates the probability of heads as 100%, claiming tails can never occur. You don't buy that for a second—because you bring a prior belief that ordinary coins are roughly fair. In neural networks with millions of parameters and finite data, pure maximum likelihood makes the exact same overconfident mistake. In this standalone episode of BeyondTheBell, Little σ and I trace Bayes' rule from Thomas Bayes' posthumous 1763 paper presented by Richard Price and Pierre-Simon Laplace's 1774/1814 Rule of Succession, derive step by step how taking the negative log of a MAP objective turns a Gaussian prior into L2 weight decay and a Laplace prior into sparse L1 Lasso, move beyond point estimates into Bayesian Neural Networks, Laplace-LoRA, and implicit Bayesian in-context learning (ICL), and finish in clinical screening by unpacking why a 99%-accurate test can still produce over 90% false positives—and how sequential testing resolves it.

**In this episode**
- **History**: Thomas Bayes' unpublished manuscript after his death in 1761 (with no authenticated surviving portrait), Richard Price's 1763 presentation to the Royal Society, and Laplace's independent 1774 formulation plus his 1814 sunrise calculation over 5,000 years (1,826,213 days, odds 1,826,214 : 1—accompanied by Laplace's own caveat that physics makes the true probability far higher).
- **Core Derivation**: One-line derivation of `p(θ | D) ∝ p(D | θ) p(θ)` and live Beta-Binomial updating (`Beta(1,1) → Beta(4,1)`, mean `0.80`, tightening through `n = 200`); taking `-log` of MAP to bridge likelihood/loss and prior/regularization; exact derivations of Ridge / L2 (`λ = σ² / τ²`) from a Gaussian prior and Lasso / L1 (`λ = 2σ² / b`) from a Laplace prior; exact tangent geometry (smooth L2 circle vs. sharp L1 diamond corners) plus a real 20-feature sparse regression simulation (3 true signals, 17 pure noise features: OLS error `1.814`, Ridge `1.361` with 20/20 nonzero, Lasso `0.675` zeroing out 15/17 noise weights).
- **Deep Learning & LLMs**: Why MAP point estimates discard uncertainty; a real 1D Bayesian RBF regression whose predictive std jumps from `0.17` in data-rich regions to `0.63` (~3.7×) in the data gap and OOD tails; Blundell et al. (2015) BNNs and Yang et al. (ICLR 2024) Laplace-LoRA applying post-hoc Gaussian curvature approximations only to low-rank adapters; and Xie et al. (ICLR 2022) framing in-context learning (ICL) as implicit Bayesian inference over latent concepts with frozen weights (`ΔW = 0`).
- **Biostatistics**: A natural-frequency tree (Gigerenzer & Hoffrage 1995) for an illustrative 10,000-person low-prevalence (`0.1%`) cancer screen with `99%` sensitivity and `99%` specificity: `9.9` true positives vs. `99.9` false positives yield a `9.0%` post-test probability—and how using `9.0%` as the new prior for a conditionally independent second test raises the posterior to `90.8%`.

Key identities:
p(θ | D) = p(D | θ) p(θ) / p(D) ∝ p(D | θ) p(θ),   w_MAP = argmin_w [ -log p(D | w) - log p(w) ]

**Chapters**
00:00 A Posthumous Manuscript & Tomorrow's Sunrise
00:56 Three Heads in a Row
01:34 Bayes' Theorem & Beta-Binomial Updating
02:20 From MAP to Regularized Loss
02:59 Gaussian Prior ⇒ L2 Regularization (Ridge)
03:44 Laplace Prior ⇒ L1 Sparsity (Lasso)
04:39 BNNs & Laplace-LoRA
05:38 In-Context Learning as Implicit Bayes
06:30 Cancer Screening & Sequential Updating
07:39 One Formula, Three Faces
08:12 Outro

**References**
- T. Bayes & R. Price (1763), *Phil. Trans. R. Soc.*, 53, 370–418. https://doi.org/10.1098/rstl.1763.0053
- P.-S. Laplace (1774), *Mémoire sur la probabilité des causes par les événements*; (1814), *Essai philosophique sur les probabilités*.
- D. R. Bellhouse (2004), *Statistical Science*, 19(1), 3–43.
- A. E. Hoerl & R. W. Kennard (1970), *Technometrics*, 12(1), 55–67.
- D. J. C. MacKay (1992), *Neural Computation*, 4(3), 415–447.
- R. Tibshirani (1996), *JRSS-B*, 58(1), 267–288.
- C. Blundell et al. (2015), *ICML 2015*. https://arxiv.org/abs/1505.05424
- S. M. Xie et al. (2022), *ICLR 2022*. https://arxiv.org/abs/2111.02080
- A. X. Yang et al. (2024), *ICLR 2024*. https://arxiv.org/abs/2308.13111
- G. Gigerenzer & U. Hoffrage (1995), *Psychological Review*, 102(4), 684–704. https://doi.org/10.1037/0033-295X.102.4.684

**Data & Media Credits**
- Numerical simulations: All Beta-Binomial curves, the 20-feature sparse regression (`n = 25, p = 20`: OLS `1.814`, Ridge `1.361`, Lasso `0.675` with `15/17` noise weights set to exact zero), the 1D Bayesian RBF regression (`std = 0.166` in-dist vs. `0.634` gap / `0.620` OOD), and the 4-concept ICL posterior trajectory (`25% → 53.1% → 93.5% → 99.8%`) are computed directly in Python/NumPy (`sim_check.py`).
- Pedagogical illustrations: The 10,000-person `0.1%`-prevalence / `99%`-`99%` screening tree (`PPV1 = 9.02%`, independent 2nd test `PPV2 = 90.75%`) is an instructional illustration of Gigerenzer & Hoffrage (1995) and sequential Bayes rather than a specific clinical trial dataset; real clinical confirmation must assess conditional dependence between tests. The Laplace-LoRA diagram is conceptual.
- Archival portraits via Wikimedia Commons (cropped and color-graded to match the dark stage):
  - Thomas Bayes: No authenticated portrait exists (Bellhouse 2004); represented by a custom 1763 *Philosophical Transactions* Vol. 53 manuscript medallion.
  - Richard Price (Benjamin West, 1784, Public Domain): https://commons.wikimedia.org/wiki/File:Richard_Price_West.jpg
  - Pierre-Simon Laplace (Jean-Baptiste Paulin Guérin, early 19th c., Public Domain): https://commons.wikimedia.org/wiki/File:Pierre-Simon,_marquis_de_Laplace_(1745-1827)_-_Gu%C3%A9rin.jpg
- All remaining graphics, math typesetting, and Little σ animations are rendered procedurally with `cinekit`.

**Series**
- Standalone episode of Season 2 (*Information, Likelihood & Inference*).
- Adjacent episodes: S2E02 — Fisher Information & the Cramér-Rao Bound | Next: S2E04 — Shannon Entropy & KL Divergence

---

## 四、标签（10 个）

`贝叶斯定理` `正则化` `Lasso` `岭回归` `机器学习` `大模型` `LoRA` `癌症早筛` `生物统计学` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `02:59–04:39`（高斯先验变 L2、拉普拉斯先验变 L1 + 圆球与菱形几何对决）
- **标题**：L2 和 L1 正则化凭什么长成平方和绝对值？把先验取负对数就秒懂
- **说明**：给模型权重放一个零均值高斯先验，代入最大后验估计取负对数，立刻长出 L2 权重衰减，系数正好是噪声方差除以先验方差；把先验换成零点带尖峰的拉普拉斯分布，平方瞬间变成绝对值 Lasso。在二维几何里，光滑圆球几乎不会把权重压成零，而菱形尖角正好落在坐标轴上，能把 17 个纯噪声特征里的 15 个直接归零。完整推导见主页 S2E03。

### 切片 2 · `04:39–06:30`（贝叶斯神经网络不确定带、Laplace-LoRA 与 ICL 隐式贝叶斯推断）
- **标题**：不改大模型一个权重，只靠提示词几个例子，它到底怎么“学会”新任务的？
- **说明**：普通点估计网络只留后验最高点，遇到陌生样本也会盲目自信；保留后验分布宽度的贝叶斯网络，一旦离开训练数据区，预测不确定带立刻张开近四倍。到了百亿大模型，Laplace-LoRA 只给低秩适配器算高斯后验就能压低过度自信，而少样本上下文学习更像是前向推理内部暗中执行的隐式贝叶斯更新：给到 3 个例子，目标概念的后验概率就冲上 94%。完整正片见主页 S2E03。

### 切片 3 · `06:30–07:39`（双 99% 癌症早筛万人自然频率树与序贯复核）
- **标题**：灵敏度和特异度都是 99% 的癌症早筛，亮了阳性为什么九成都是虚惊一场？
- **说明**：别把“患病时测出阳性”当成“测出阳性就患病”。在患病率千分之一的无症状人群里按一万人展开：10 名真患者揪出 9.9 个真阳性，可 9,990 名健康人里 1% 误报会刷出 99.9 个假阳性，真患病只占约 9%。临床靠序贯贝叶斯破局——把 9% 当新先验，再做一次条件独立的影像或活检复核，若仍阳性，概率立刻跳到 90.8%。完整正片见主页 S2E03。
