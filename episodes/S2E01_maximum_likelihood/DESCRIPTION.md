# 视频简介与发布文案 · S2E01

- **对应成片**：`S2E01_最大似然估计与交叉熵_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 11:06 / 666.08s · 内嵌 10 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：大模型为什么全在用交叉熵？从费雪 1912 年的最大似然估计说起
- **备选标题 1**：1912 年的一篇六页短文，如何统一了最小二乘、交叉熵、进化树与肿瘤测序？
- **备选标题 2**：最大似然估计 = 最小化 KL 散度：拆解大语言模型预训练的核心损失函数
- **副标题**：钟形之外 S2E01 · 最大似然估计（MLE）与交叉熵

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

今天训练大语言模型，每一次参数更新都在最小化交叉熵；但在一百多年前，22 岁的罗纳德·费雪在剑桥写下六页短文，提出了一条拟合曲线的“绝对准则”。这一集和小 σ 一起，从费雪对逆概率的批评出发，走完对数似然、伯努利与高斯闭式解、KL 散度与詹森不等式，看清最大似然估计如何把大模型的下一词预测、规模定律，与 DNA 进化树重建和肿瘤纯度估计连在同一个公式上。

**本集内容**
- **历史故事**：1912 年剑桥大三的费雪在《Messenger of Mathematics》发表六页短文提出“绝对准则”；1921 年在《Metron》首次以技术含义使用“似然”并与“概率”区分；1922 年在《皇家学会哲学会刊》系统奠基最大似然理论，并以抛硬币均匀先验的换元算例说明“逆概率”为何依赖参数化，而最大似然具有参数化不变性。
- **核心推导**：由独立同分布样本的连乘似然出发，演示 1000 个 0.01 连乘在双精度浮点数下的下溢与取对数求和（$-4605.17$）；推导伯努利频率解 $\hat p=k/n$ 与高斯闭式解（方差固定时等价于最小二乘，方差估计分母为 $n$ 提示有限样本可微偏）；再借助大数定律与詹森不等式完整证明最大化似然等价于最小化 KL 散度与交叉熵，并在模型误设下仍收敛至 KL 最近投影。
- **AI 与大模型映射**：把下一词预测写为独热目标下的交叉熵与自回归链式法则的负对数似然，说明 logits 梯度 $q-y$ 与困惑度 $\mathrm{PPL}=e^{\mathcal L}$；结合 Kaplan 等人（2020）的非嵌入参数规模定律（$\alpha_N\approx0.076$），将测试损失拆解为不可压缩的语言真实熵底座与随规模收缩的 KL 散度。
- **生物医药场景**：用 Jukes-Cantor 模型与似然不变性把 1000 bp 中 150 处表观差异（$0.150$）校正为真实进化距离 $\hat d\approx0.167$，介绍 10 物种 $2{,}027{,}025$ 种无根二叉树上的 Felsenstein（1981）剪枝算法；再用肿瘤基因测序位点读段（$46/200$ 与 $460/2000$）演示二倍体杂合克隆突变的纯度估计（$\hat\rho=0.46$）与测序深度十倍提升如何让似然曲线变尖、将 95% 区间从 $[0.34,0.58]$ 收窄至 $[0.42,0.50]$。

关键公式：
$$\hat{\theta}_{\mathrm{MLE}} = \arg\max_{\theta}\sum_{i=1}^{n}\log p_{\theta}(x_{i}), \qquad -\mathbb{E}_{p^{*}}[\log p_{\theta}] = H(p^{*}) + \mathrm{KL}(p^{*}\,\|\,p_{\theta}) = H(p^{*}, p_{\theta})$$

**章节时间戳**
00:00 1912 绝对准则
00:58 逆概率与不变性
02:10 乘积与对数似然
03:07 频率与最小二乘
04:16 KL 散度与交叉熵
05:31 下一词预测
06:43 规模定律与熵底线
07:43 DNA 进化树
09:00 肿瘤纯度与曲率
10:16 概率与似然

**参考资料**
- R. A. Fisher (1912), *On an Absolute Criterion for Fitting Frequency Curves*, Messenger of Mathematics, 41, 155–160.
- R. A. Fisher (1921), *On the "Probable Error" of a Coefficient of Correlation Deduced from a Small Sample*, Metron, 1(4), 3–32.
- R. A. Fisher (1922), *On the Mathematical Foundations of Theoretical Statistics*, Phil. Trans. R. Soc. A, 222, 309–368. https://doi.org/10.1098/rsta.1922.0009
- John Aldrich (1997), *R. A. Fisher and the Making of Maximum Likelihood 1912–1922*, Statistical Science, 12(3), 162–176. https://doi.org/10.1214/ss/1030037906
- S. Kullback & R. A. Leibler (1951), *On Information and Sufficiency*, Annals of Mathematical Statistics, 22(1), 79–86. https://doi.org/10.1214/aoms/1177729694
- Halbert White (1982), *Maximum Likelihood Estimation of Misspecified Models*, Econometrica, 50(1), 1–25. https://doi.org/10.2307/1912526
- Jared Kaplan et al. (2020), *Scaling Laws for Neural Language Models*. https://arxiv.org/abs/2001.08361
- Tom Brown et al. (2020), *Language Models are Few-Shot Learners*. https://arxiv.org/abs/2005.14165
- T. H. Jukes & C. R. Cantor (1969), *Evolution of Protein Molecules*, in *Mammalian Protein Metabolism*, III, 21–132.
- Joseph Felsenstein (1981), *Evolutionary trees from DNA sequences: a maximum likelihood approach*, Journal of Molecular Evolution, 17, 368–376. https://doi.org/10.1007/BF01734359
- Alexandros Stamatakis (2014), *RAxML version 8*, Bioinformatics, 30(9), 1312–1313. https://doi.org/10.1093/bioinformatics/btu033
- Lam-Tung Nguyen et al. (2015), *IQ-TREE*, Molecular Biology and Evolution, 32(1), 268–274. https://doi.org/10.1093/molbev/msu300
- Andrew Roth et al. (2014), *PyClone: statistical inference of clonal population structure in cancer*, Nature Methods, 11, 396–398. https://doi.org/10.1038/nmeth.2883（肿瘤克隆纯度延伸阅读）

**数据与素材声明**
- 论文报告值与推算值：片中 Kaplan 等人（2020）的非嵌入参数规模定律指数 $\alpha_N\approx0.076$ 取自原文拟合报告；“参数放大 10 倍，测试损失约降低 16%”由 $10^{-0.076}\approx0.84$ 推算得出，并非原文直接给出的百分比。
- 示意数据与数值计算：片中抛硬币 10 次得 7 次正面（均匀于 $p$ 与均匀于 $p^2$ 先验对比）、1000 个 0.01 连乘下溢实验、高斯样本点、四词元 softmax 分布（`好 0.60 / 冷 0.20 / 热 0.10 / 糟 0.10`）、1000 bp 中 150 处差异的 DNA 序列对齐，以及肿瘤测序深度 200×（46 条突变读段）与 2000×（460 条突变读段）均为代码生成的示意数据；其余曲线、KL 散度、Jukes-Cantor 距离与置信区间均由公式或数值计算实时生成。肿瘤纯度换算 $f=\rho/2$ 仅对应二倍体杂合克隆突变的最简情形，实际临床分析需同步校正拷贝数与亚克隆结构。
- 历史肖像：开场罗纳德·费雪肖像摄于 1913 年（作者佚名），引自 Wikimedia Commons（[File:Youngronaldfisher2.JPG](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)，公有领域 Public Domain）。

**系列导航**
- 上一集：S1E06《偏差-方差权衡与大模型的“双下降”》
- 下一集预告：S2E02《Fisher 信息与 Cramér-Rao 下界：估计精度的天花板》
- 合集：《钟形之外 · 第二季：信息、似然与推断》

概率问：参数已知，数据会长什么样。似然问：数据已见，参数是什么。和小 σ 一起，下一集继续量一量似然曲线的“尖度”。

---

## B 站投稿简介

今天训练大语言模型，每一次参数更新都在最小化交叉熵；但在一百多年前，22 岁的罗纳德·费雪在剑桥写下六页短文，提出了一条拟合曲线的“绝对准则”。这一集和小 σ 一起，从费雪对逆概率的批评出发，走完对数似然、伯努利与高斯闭式解、KL 散度与詹森不等式，看清最大似然估计如何把大模型的下一词预测、规模定律，与 DNA 进化树重建和肿瘤纯度估计连在同一个公式上。

本集内容
- 1912 年费雪在剑桥发表六页短文提出“绝对准则”，1921 年首次在技术意义上区分“似然”与“概率”，1922 年系统奠基最大似然理论，并用均匀先验换元算例说明参数化不变性。
- 从 1000 个 0.01 连乘浮点下溢与取对数求和出发，推导伯努利频率解与高斯闭式解（方差固定时等价于最小二乘），再借助大数定律与詹森不等式证明最大化似然等价于最小化 KL 散度与交叉熵。
- 把大模型下一词预测写为自回归负对数似然，拆解 logits 梯度 q−y 与困惑度，并结合 Kaplan 等人（2020）非嵌入参数规模定律（α_N≈0.076），将测试损失分解为真实熵底座与 KL 散度。
- 回到生物医药：用 Jukes-Cantor 模型与 Felsenstein（1981）剪枝算法重建 DNA 进化树；再用 200×（46/200）与 2000×（460/2000）肿瘤测序读段展示测序深度十倍提升如何收窄纯度估计置信区间。

章节时间戳

参考资料
- Fisher (1912, 1921, 1922) https://doi.org/10.1098/rsta.1922.0009
- Aldrich (1997) https://doi.org/10.1214/ss/1030037906
- Kullback & Leibler (1951) https://doi.org/10.1214/aoms/1177729694；White (1982) https://doi.org/10.2307/1912526
- Kaplan et al. (2020) https://arxiv.org/abs/2001.08361；Brown et al. (2020) https://arxiv.org/abs/2005.14165
- Jukes & Cantor (1969)；Felsenstein (1981) https://doi.org/10.1007/BF01734359
- Stamatakis (2014) RAxML；Nguyen et al. (2015) IQ-TREE；Roth et al. (2014) PyClone https://doi.org/10.1038/nmeth.2883

数据与素材声明
Kaplan 等人（2020）α_N≈0.076 取自论文报告，“参数放大 10 倍测试损失约降 16%”由 10^(-0.076)≈0.84 推算；抛硬币 7/10、连乘下溢、高斯样本、四词元 softmax、150/1000 DNA 序列差异与 200×/2000× 肿瘤读段均为代码生成的示意数据（f=ρ/2 对应二倍体杂合克隆突变最简情形）。费雪 1913 年肖像（作者佚名）来自 Wikimedia Commons（Public Domain）。其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Why Do All LLMs Train on Cross-Entropy? From Fisher's 1912 Maximum Likelihood to Scaling Laws
- **Alt 1**: Maximum Likelihood = Minimizing KL Divergence: The Math Unifying LLMs, Phylogenetics & Cancer Genomics
- **Alt 2**: How a 6-Page 1912 Paper Became the Core Loss Function of Modern AI (MLE & Cross-Entropy)

**Description**

Every gradient step during LLM pretraining minimizes cross-entropy loss—yet the exact same equation started in a six-page paper written by a 22-year-old Cambridge undergraduate, Ronald A. Fisher, in 1912. In this episode of BeyondTheBell, Little σ and I trace why Fisher rejected flat-prior inverse probability, derive closed-form MLEs and their exact equivalence to KL divergence and cross-entropy, and follow that single yardstick into next-token prediction, scaling laws, DNA phylogenetics, and tumor purity estimation.

**In this episode**
- **Historical Arc (1912–1922)**: Fisher's 1912 "absolute criterion", his 1921 *Metron* distinction between likelihood and probability, and his 1922 *Phil. Trans. A* foundation of MLE—illustrated with a coin-flip reparameterization example showing how flat priors shift the mode while MLE remains invariant.
- **Core Derivation**: Turning products into sums with logarithms (and avoiding float64 underflow), deriving Bernoulli ($\hat p = k/n$) and Gaussian MLEs (showing MSE equals Gaussian NLL and why the MLE variance divides by $n$), and proving via the Law of Large Numbers and Jensen's inequality that maximizing likelihood minimizes KL divergence and cross-entropy—even under model misspecification.
- **LLMs & Scaling Laws**: Connecting autoregressive next-token cross-entropy, the $q - y$ logit gradient, and perplexity ($\mathrm{PPL} = e^{\mathcal L}$), then decomposing Kaplan et al.'s (2020) parameter scaling law ($\alpha_N \approx 0.076$) into an irreducible entropy floor plus shrinking KL divergence.
- **Bioinformatics & Oncology**: Correcting 150/1000 observed DNA differences into evolutionary distance ($\hat d \approx 0.167$) under Jukes-Cantor via MLE invariance, scaling up to Felsenstein's (1981) pruning algorithm over 2,027,025 unrooted binary trees for 10 taxa, and seeing how 10× sequencing depth sharpens the binomial log-likelihood peak for tumor purity ($\hat\rho = 0.46$, 95% CI narrowing from $[0.34, 0.58]$ to $[0.42, 0.50]$).

Key identities:
$$\hat{\theta}_{\mathrm{MLE}} = \arg\max_{\theta}\sum_{i=1}^{n}\log p_{\theta}(x_{i}), \qquad -\mathbb{E}_{p^{*}}[\log p_{\theta}] = H(p^{*}) + \mathrm{KL}(p^{*}\,\|\,p_{\theta}) = H(p^{*}, p_{\theta})$$

**Chapters**
00:00 The 1912 Absolute Criterion
00:58 Inverse Probability & Invariance
02:10 Products, Underflow & Log-Likelihood
03:07 Closed Forms: Frequency & Least Squares
04:16 KL Divergence & Cross-Entropy
05:31 Next-Token Prediction in LLMs
06:43 Scaling Laws & the Entropy Floor
07:43 DNA Evolutionary Trees
09:00 Tumor Purity & Likelihood Curvature
10:16 Probability vs. Likelihood

**References**
- R. A. Fisher (1912), "On an Absolute Criterion for Fitting Frequency Curves", *Messenger of Mathematics*, 41, 155–160.
- R. A. Fisher (1921), "On the 'Probable Error' of a Coefficient of Correlation Deduced from a Small Sample", *Metron*, 1(4), 3–32.
- R. A. Fisher (1922), "On the Mathematical Foundations of Theoretical Statistics", *Phil. Trans. R. Soc. A*, 222, 309–368. https://doi.org/10.1098/rsta.1922.0009
- John Aldrich (1997), "R. A. Fisher and the Making of Maximum Likelihood 1912–1922", *Statistical Science*, 12(3), 162–176. https://doi.org/10.1214/ss/1030037906
- S. Kullback & R. A. Leibler (1951), "On Information and Sufficiency", *Ann. Math. Statist.*, 22(1), 79–86. https://doi.org/10.1214/aoms/1177729694
- Halbert White (1982), "Maximum Likelihood Estimation of Misspecified Models", *Econometrica*, 50(1), 1–25. https://doi.org/10.2307/1912526
- Jared Kaplan et al. (2020), "Scaling Laws for Neural Language Models". https://arxiv.org/abs/2001.08361
- Tom Brown et al. (2020), "Language Models are Few-Shot Learners". https://arxiv.org/abs/2005.14165
- T. H. Jukes & C. R. Cantor (1969), "Evolution of Protein Molecules", in *Mammalian Protein Metabolism*, III, 21–132.
- Joseph Felsenstein (1981), "Evolutionary trees from DNA sequences: a maximum likelihood approach", *J. Mol. Evol.*, 17, 368–376. https://doi.org/10.1007/BF01734359
- Alexandros Stamatakis (2014), "RAxML version 8", *Bioinformatics*, 30(9), 1312–1313. https://doi.org/10.1093/bioinformatics/btu033
- Lam-Tung Nguyen et al. (2015), "IQ-TREE", *Mol. Biol. Evol.*, 32(1), 268–274. https://doi.org/10.1093/molbev/msu300
- Andrew Roth et al. (2014), "PyClone", *Nature Methods*, 11, 396–398. https://doi.org/10.1038/nmeth.2883

**Data & Media Notes**
- Reported vs. derived values: $\alpha_N \approx 0.076$ is reported by Kaplan et al. (2020); the ~16% loss drop per 10× parameter increase is computed from $10^{-0.076} \approx 0.84$.
- Synthetic examples: The 7/10 coin toss, 1000-term float64 underflow demo, Gaussian sample points, 4-token softmax example, 150/1000 DNA mismatch alignment, and 200×/2000× tumor read depths ($k=46$ and $k=460$) are illustrative examples generated in Python; all curves and intervals are computed numerically. Purity $\rho = 2f$ assumes a simple diploid heterozygous clonal mutation.
- Portrait of Ronald A. Fisher (1913, anonymous photographer) via Wikimedia Commons ([File:Youngronaldfisher2.JPG](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG), Public Domain).

**Series**
- Previous: S1E06 — Bias-Variance Tradeoff & Double Descent
- Next: S2E02 — Fisher Information & the Cramér-Rao Lower Bound

---

## 四、标签（10 个）

`最大似然估计` `交叉熵` `KL散度` `大语言模型` `规模定律` `罗纳德费雪` `数理统计` `进化树` `肿瘤测序` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `00:58–01:55`（同样“毫无偏见”的均匀先验，为什么给出两个不同答案？）
- **标题**：抛 10 次硬币 7 次正面，两个“无偏见”先验竟然算出两个峰值？
- **说明**：对正面概率 $p$ 取均匀先验，后验峰值落在 0.700；换一个人对 $p^2$ 取均匀先验，峰值就会挪到 $8/11 \approx 0.727$。费雪正是因为看穿了“均匀依赖参数化”，才改用只看数据的似然函数——无论横轴怎么换元，峰值永远指向同一枚硬币。完整推导见主页 S2E01。

### 切片 2 · `04:16–05:15`（三行证明：最大似然 = 最小化 KL 散度 = 交叉熵）
- **标题**：为什么大语言模型全在用交叉熵？三行公式打通统计与信息论
- **说明**：借助大数定律，平均负对数似然在样本趋于无穷时正好裂成两块：与参数无关的真分布熵，加上真分布到模型的 KL 散度。套一次詹森不等式就能看出 KL 永远非负，大模型预训练的每一步，本质上都在做最大似然估计。完整推导见主页 S2E01。

### 切片 3 · `09:00–10:15`（肿瘤测序 200× 与 2000×：似然曲线越尖，纯度估得越准）
- **标题**：同是 23% 突变频率，为什么测序深度差十倍，临床把握天差地别？
- **说明**：二倍体杂合克隆突变位点测出 46/200 条突变读段，最大似然给出肿瘤纯度 0.46，但此时似然曲线像一座缓坡，95% 置信区间宽达 $[0.34, 0.58]$。把深度提到 2000×，曲线立刻收成尖峰，区间缩到 $[0.42, 0.50]$——峰的尖度，正是下一集费雪信息的伏笔。完整内容见主页 S2E01。
