# 视频简介与发布文案 · S2E05

- **对应成片**：`S2E05_EM算法与变分推断_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 11:03 / 663.38s · 118.84 MB · 内嵌 13 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：EM 算法与变分推断：看不见的变量怎么估？从混杂螃蟹一路推到 VAE、扩散模型与单细胞 scVI
- **备选标题 1**：log 里锁着求和号怎么办？零跳步推导 ELBO 恒等式、EM 单调收敛与重参数化技巧
- **备选标题 2**：为什么 VAE、扩散模型和单细胞去批次，底层都在最大化同一条证据下界 ELBO？
- **副标题**：钟形之外 S2E05 · EM 算法与变分推断

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

六十个一维观测点来自两个不同的族群，但每个点的分组标签 $z$ 被抹掉了。知道标签就能一步算极大似然，知道参数就能用贝叶斯算归属概率；两头都未知时，对数似然里直接锁着一个求和号，求导互相耦合，彻底失去解析解。这一集和小 σ 从 1894 年卡尔·皮尔逊拆解一千只那不勒斯岸蟹、1906 年约汉·詹森写下凸函数不等式，到 1977 年哈佛三位统计学家统一提出 EM 算法出发，零跳步推导证据下界 ELBO 恒等式与 EM 单调收敛定理，再看同一条下界如何演变为变分推断、VAE 重参数化技巧、DDPM 扩散模型，以及单细胞转录组 scVI 的批次校正。

**本集内容**
- **历史故事**：1894 年皮尔逊首次提出双高斯混合模型拆分岸蟹数据却被迫手解九次方程；1906 年丹麦电话公司总工程师詹森在 *Acta Mathematica* 写下凹函数不等式；1977 年哈佛的 Dempster、Laird 与 Rubin 在 *JRSS-B* 统一命名 EM 算法并证明似然单调上升。
- **核心推导**：用自然对数曲线 $y = \ln u$ 的弦线几何与数值验算（$0.824 \ge 0.530$）直观呈现詹森不等式；引入任意辅助分布 $q(z)$，零跳步推出精确恒等式 $\log p_\theta(x) = \text{ELBO}(q,\theta) + D_{\text{KL}}(q(z)\,\|\,p_\theta(z\mid x))$；借 1D 参数切片贴合曲线和三连不等式证明 E/M 交替抬升下界绝不倒退，并用 60 点双高斯混合真实迭代见证对数似然从 `-137.9` 单调攀升至 `-99.7`。
- **AI 与大模型映射**：当高维连续隐变量的后验积分算不出时，过渡到 Neal & Hinton（1998）与 Jordan 等人（1999）的变分推断，将 ELBO 拆为“重构贴合项 − 先验 KL 正则项”；解析 Kingma & Welling（2013）VAE 编码解码架构与重参数化技巧 $z = \mu + \sigma \odot \epsilon$（两万次蒙特卡洛验算梯度方差从 `83.13` 降至 `3.94`，降幅 `21.1` 倍）；将单步隐变量延展为 $T$ 步去噪链，推导出 Ho 等人（2020）DDPM 层级 ELBO 与噪声预测误差，为季终集 S2E07 铺路。
- **生物医药场景**：回到单细胞转录组跨医院合并测序的“批次效应”难题，拆解 Lopez 等人（2018，*Nature Methods*）提出的条件变分模型 **scVI** 如何把纯净生物状态 $z$ 与技术测序深度 $l$ 解耦、由解码器吸收批次标签 $s$ 建模 ZINB 计数，在 180 细胞教学示意模拟中将生物轮廓系数从 `0.35` 提升至 `0.81`、批次隔离度压至 `-0.01`。

关键公式：
$$\log p_\theta(x) = \text{ELBO}(q, \theta) + D_{\text{KL}}\big(q(z)\,\|\,p_\theta(z\mid x)\big), \qquad \text{ELBO}(\theta, \phi) = \mathbb{E}_{q_\phi}[\log p_\theta(x\mid z)] - D_{\text{KL}}\big(q_\phi(z\mid x)\,\|\,p(z)\big)$$

**章节时间戳**
00:00 从混杂螃蟹到 EM
00:53 鸡生蛋的死锁
01:38 詹森不等式这把钥匙
02:29 零跳步推 ELBO 恒等式
03:32 EM 交替抬升下界
04:37 亲眼看 GMM 拆出双峰
05:28 当后验算不出：变分推断
06:33 VAE：把推断装进神经网络
07:26 重参数化：让梯度穿过随机
08:18 从 VAE 到扩散模型的 ELBO
09:08 单细胞 scVI：洗去批次迷雾
10:13 看不见的变量，看得见的下界
10:43 结语

**参考资料**
- K. Pearson (1894), *Contributions to the Mathematical Theory of Evolution*, Philosophical Transactions of the Royal Society of London A, 185, 71–110. https://doi.org/10.1098/rsta.1894.0003
- J. L. W. V. Jensen (1906), *Sur les fonctions convexes et les inégalités entre les valeurs moyennes*, Acta Mathematica, 30, 175–193. https://doi.org/10.1007/BF02418571
- A. P. Dempster, N. M. Laird & D. B. Rubin (1977), *Maximum Likelihood from Incomplete Data via the EM Algorithm*, Journal of the Royal Statistical Society: Series B, 39(1), 1–38. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x
- R. M. Neal & G. E. Hinton (1998), *A view of the EM algorithm that justifies incremental, sparse, and other variants*, in Learning in Graphical Models, Kluwer, pp. 355–368. https://doi.org/10.1007/978-94-011-5014-9_12
- M. I. Jordan, Z. Ghahramani, T. S. Jaakkola & L. K. Saul (1999), *An introduction to variational methods for graphical models*, Machine Learning, 37(2), 183–233. https://doi.org/10.1023/A:1007665907178
- D. P. Kingma & M. Welling (2013), *Auto-Encoding Variational Bayes*, arXiv:1312.6114. https://arxiv.org/abs/1312.6114
- J. Ho, A. Jain & P. Abbeel (2020), *Denoising Diffusion Probabilistic Models*, NeurIPS 2020. https://arxiv.org/abs/2006.11239
- R. Lopez, J. Regier, M. B. Cole, M. I. Jordan & N. Yosef (2018), *Deep generative modeling for single-cell transcriptomics*, Nature Methods, 15(12), 1053–1058. https://doi.org/10.1038/s41592-018-0229-2

**数据与素材声明**
- 精确数学与蒙特卡洛计算：片中詹森不等式示例（$u_1=0.6, u_2=3.4$, 权重 `0.4 / 0.6`, $\mathbb{E}[U]=2.28$, $\ln\mathbb{E}[U]=0.824$ vs $\mathbb{E}[\ln U]=0.530$）、离散二态隐变量精确 ELBO+KL 拆解（$\log p(x) = -0.9163$）、60 点 1D 双高斯混合真实 EM 迭代轨迹（Iter 0 `LL = -137.86` → Iter 10 `LL = -99.68`，$\hat\mu_A = -1.82, \hat\mu_B = +2.02, \hat\pi_B = 0.55$）与 1D 参数切片贴合曲线、以及 $\mathbb{E}_{z\sim\mathcal{N}(2,1)}[z^2]$ 的两万次蒙特卡洛梯度方差对比（REINFORCE `83.13` vs 重参数化 `3.94`，降幅 `21.1` 倍），均由仓库内 `sim_check.py` 通过 Python / NumPy 独立运行验证。
- 教学示意模拟：VAE 潜空间对比点云（无 KL 孤岛 vs 加 KL 连续流形）与单细胞 scVI 批次校正 180 细胞散点图（3 类细胞亚群 × 2 个测序批次，原始空间生物轮廓 `0.345` / 批次隔离 `0.302` → 潜空间生物轮廓 `0.807` / 批次隔离 `-0.008`）均为教学示意模拟，用以直观展示机制，并非 Lopez 等人（2018）原论文实测队列报告值。
- 历史肖像许可声明（均经裁切与统一暖银单色调羽化处理）：
  - 卡尔·皮尔逊肖像：1910 年影印版，作者佚名，引自 Wikimedia Commons（[File:Karl_Pearson,_1910.jpg](https://commons.wikimedia.org/wiki/File:Karl_Pearson,_1910.jpg)，Public Domain 公有领域；复用自 S1E04 素材目录）。
  - 约汉·詹森肖像：摄于 1902–1913 年间，摄影师 Theodor Vilhelm Rieger，引自 Wikimedia Commons（[File:Johan_Ludvig_William_Valdemar_Jensen_by_Vilhelm_Rieger.jpg](https://commons.wikimedia.org/wiki/File:Johan_Ludvig_William_Valdemar_Jensen_by_Vilhelm_Rieger.jpg)，Public Domain 公有领域）。
- 1977 年 JRSS-B 徽章及片中全部曲线、计算图、公式排版与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第二季《信息、似然与推断》第 5 集，承接 S2E04 香农熵与 Gibbs 不等式，为 S2E06 MCMC 采样与 S2E07 扩散模型和 AI 蛋白设计铺路。
- 相邻集数：上一集 S2E04《香农熵与 KL 散度：给大模型套上缰绳》｜下一集预告：S2E06《马尔可夫链与 MCMC：在天文数字空间里寻宝》

看不见隐变量时，抬高下界，就是逼近真相。这里是钟形之外，和小 σ 一起，下一集见。

---

## B 站投稿简介

六十个观测点来自两个族群，但分组标签 z 被抹掉了。两头都未知时，对数似然里直接锁着求和号，求导互相耦合，彻底失去解析解。这一集和小 σ 从 1894 皮尔逊拆解岸蟹、1906 詹森不等式到 1977 哈佛三人组统一提出 EM 算法出发，零跳步推导 ELBO 恒等式与 EM 单调收敛，再看同一条证据下界如何贯通变分推断、VAE 重参数化、DDPM 扩散模型与单细胞 scVI 批次校正。

本集内容
- 从 1894 皮尔逊、1906 詹森到 1977 Dempster-Laird-Rubin，梳理隐变量估计与 EM 算法起源。
- 用 ln u 弦线几何呈现詹森不等式，零跳步推出 log p(x) = ELBO + D_KL 恒等式与 EM 单调上升证明。
- 实演 60 点双高斯混合 EM 迭代，再从不可算的高维后验过渡到变分推断与重构-KL 两项拆解。
- 拆解 VAE 编码解码与重参数化（方差降 21 倍）、DDPM 多步层级 ELBO 及单细胞 scVI 批次校正。

章节时间戳

参考资料
- Pearson (1894) https://doi.org/10.1098/rsta.1894.0003
- Jensen (1906) https://doi.org/10.1007/BF02418571
- Dempster, Laird & Rubin (1977) https://doi.org/10.1111/j.2517-6161.1977.tb01600.x
- Neal & Hinton (1998); Jordan et al. (1999)
- Kingma & Welling (2013) VAE https://arxiv.org/abs/1312.6114
- Ho, Jain & Abbeel (2020) DDPM https://arxiv.org/abs/2006.11239
- Lopez et al. (2018) scVI https://doi.org/10.1038/s41592-018-0229-2

数据与素材声明
詹森不等式数值、离散 ELBO 拆解、60 点 GMM-EM 轨迹与 2 万次重参数化方差验算由 Python/NumPy 精确算出；VAE 潜空间与 scVI 180 细胞散点为教学示意模拟，非论文队列报告值。皮尔逊（1910）与詹森（1902–1913，Theodor Vilhelm Rieger）肖像引自 Wikimedia Commons 公有领域并经统一色调处理；其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: The EM Algorithm & Variational Inference: How to Estimate Hidden Variables (From GMMs to VAE, Diffusion & scVI)
- **Alt 1**: Trapped Inside a Log-Sum: Deriving the ELBO, EM Monotonicity & the Reparameterization Trick Step by Step
- **Alt 2**: Why VAEs, Diffusion Models, and Single-Cell scVI All Maximize the Same Evidence Lower Bound

**Description**

Suppose you observe 60 data points drawn from two subpopulations, but every hidden cluster label `z` has been erased. If you knew the labels, maximum likelihood would be a one-line sample mean and variance; if you knew the parameters, Bayes' rule would instantly give posterior memberships. When both are unknown, marginalizing out `z` traps a sum inside a logarithm, coupling every parameter together with no closed-form solution. In this episode of BeyondTheBell, Little σ and I trace the journey from Karl Pearson's 1894 Naples shore crabs and Johan Jensen's 1906 convexity inequality to Dempster, Laird, and Rubin's 1977 EM unification, derive the exact ELBO identity without skipping steps, and follow the exact same lower bound into Variational Inference, VAEs, DDPM diffusion models, and single-cell scVI batch correction.

**In this episode**
- **History**: Karl Pearson's 1894 two-Gaussian crab mixture (solving a nonic polynomial by hand), Johan Jensen's 1906 *Acta Mathematica* inequality, and Dempster, Laird & Rubin's 1977 *JRSS-B* paper unifying Expectation-Maximization with a monotone-ascent guarantee.
- **Core Derivation**: Visualizing Jensen's inequality on `y = ln u` (`0.824 >= 0.530`); deriving `log p_θ(x) = ELBO(q, θ) + D_KL(q(z) || p_θ(z|x))` with zero skipped steps; proving EM coordinate ascent never decreases likelihood via a 1D tangent-bound slice; and watching exact EM separate 60 unlabeled 1D points as log-likelihood climbs monotonically from `-137.9` to `-99.7`.
- **AI & Modern Generative Models**: Moving from intractable high-dimensional posteriors to Variational Inference (Neal & Hinton 1998; Jordan et al. 1999) and the reconstruction-minus-KL split; amortized inference in Kingma & Welling's (2013) VAE plus the reparameterization trick `z = μ + σ ⊙ ε` (cutting Monte Carlo gradient variance 21.1× from `83.13` to `3.94`); and unrolling the ELBO across `T` denoising steps in DDPM (Ho et al. 2020), setting up our Season 2 finale on diffusion models.
- **Biostatistics**: Tackling multi-hospital batch effects in single-cell RNA-seq with **scVI** (Lopez et al. 2018, *Nature Methods*). Conditioning the decoder on batch labels while separating biological state `z` from library size `l` raises biological silhouette from `0.35` to `0.81` and drops batch silhouette from `0.30` to `-0.01` in our 180-cell teaching simulation.

Key equations:
log p_θ(x) = ELBO(q, θ) + D_KL(q(z) || p_θ(z|x))
ELBO(θ, φ) = E_{q_φ}[log p_θ(x|z)] - D_KL(q_φ(z|x) || p(z))

**Chapters**
00:00 From Mixed Crabs to EM
00:53 The Chicken-and-Egg Deadlock
01:38 Jensen's Inequality: The Key
02:29 Deriving the ELBO Identity Step by Step
03:32 EM Coordinate Ascent on the Lower Bound
04:37 Watching GMM Separate Two Peaks Live
05:28 When the Posterior Is Intractable: Variational Inference
06:33 VAE: Neural Amortized Inference
07:26 The Reparameterization Trick
08:18 From VAEs to the Diffusion ELBO
09:08 Single-Cell scVI: Removing Batch Effects
10:13 Hidden Variables, Visible Lower Bound
10:43 Outro

**References**
- K. Pearson (1894), *Phil. Trans. R. Soc. A*, 185, 71–110. https://doi.org/10.1098/rsta.1894.0003
- J. L. W. V. Jensen (1906), *Acta Mathematica*, 30, 175–193. https://doi.org/10.1007/BF02418571
- A. P. Dempster, N. M. Laird & D. B. Rubin (1977), *JRSS-B*, 39(1), 1–38. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x
- R. M. Neal & G. E. Hinton (1998), *Learning in Graphical Models*, pp. 355–368. https://doi.org/10.1007/978-94-011-5014-9_12
- M. I. Jordan et al. (1999), *Machine Learning*, 37(2), 183–233. https://doi.org/10.1023/A:1007665907178
- D. P. Kingma & M. Welling (2013), *Auto-Encoding Variational Bayes*. https://arxiv.org/abs/1312.6114
- J. Ho, A. Jain & P. Abbeel (2020), *Denoising Diffusion Probabilistic Models*, NeurIPS 2020. https://arxiv.org/abs/2006.11239
- R. Lopez et al. (2018), *Nature Methods*, 15(12), 1053–1058. https://doi.org/10.1038/s41592-018-0229-2

**Data & Media Credits**
- Exact calculations: Jensen's inequality example (`0.824` vs `0.530`), discrete 2-state ELBO+KL decomposition (`log p(x) = -0.9163`), 60-point 1D GMM-EM trajectory (`LL: -137.86 -> -99.68`), 1D tangent-bound slice, and 20,000-sample Monte Carlo variance comparison (`83.13` vs `3.94`, `21.1×` reduction) are verified in `sim_check.py`.
- Pedagogical simulations: The 2D VAE latent-space morphing cloud and the 180-cell (3 cell types × 2 batches) scVI batch-correction scatter plots (`bio silhouette 0.345 -> 0.807`, `batch silhouette 0.302 -> -0.008`) are teaching simulations rather than reported experimental benchmarks.
- Archival portraits via Wikimedia Commons (cropped and color-graded for the dark stage, all Public Domain):
  - Karl Pearson (1910 photogravure, unknown author): https://commons.wikimedia.org/wiki/File:Karl_Pearson,_1910.jpg
  - Johan Jensen (1902–1913, Theodor Vilhelm Rieger): https://commons.wikimedia.org/wiki/File:Johan_Ludvig_William_Valdemar_Jensen_by_Vilhelm_Rieger.jpg
- All remaining diagrams, equations, and Little σ animations are rendered procedurally with `cinekit`.

**Series**
- Season 2 (*Information, Likelihood & Inference*), Episode 5.
- Previous: S2E04 — Shannon Entropy & KL Divergence | Next: S2E06 — Markov Chains & MCMC

---

## 四、标签（10 个）

`EM算法` `变分推断` `ELBO` `数理统计` `VAE` `重参数化` `扩散模型` `单细胞测序` `scVI` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `02:29–03:32`（零跳步推 ELBO：凭什么对数似然能拆成 ELBO + KL？）
- **标题**：论文里天天出现的 ELBO 证据下界，其实三行就能零跳步推出来
- **说明**：隐变量把求和号死死锁在对数里，直接极大似然根本算不动。只要在求和里同乘同除任意分布 $q(z)$，套上詹森不等式把对数推进求和号，就能撬出证据下界 ELBO；再拿原式减去它，剩下的精确差值刚好就是 $q(z)$ 到真实后验的反向 KL 散度。由吉布斯不等式，KL 永远非负，调到真实后验时间隙瞬间归零。完整正片见主页 S2E05。

### 切片 2 · `03:32–04:37`（EM 交替抬升下界：为什么每一步似然绝不倒退？）
- **标题**：EM 算法明明只猜了个近似下界，凭什么保证每一轮似然都绝不倒退？
- **说明**：把真实对数似然画成蓝线，E 步令辅助分布 $q$ 等于当前后验，KL 间隙清零，绿色下界曲线刚好在当前参数处紧贴蓝线；M 步锁住 $q$ 一步爬到绿线最高点。三连不等式直接保证新点真实似然不低于下界、下界高于旧点、旧点又紧贴蓝线——就像垫脚石一样交替把参数推上峰顶。完整 GMM 演示与 VAE 延伸见主页 S2E05。

### 切片 3 · `07:26–08:18`（重参数化技巧：怎么让梯度穿过随机采样？）
- **标题**：反向传播撞上随机采样彻底断路？VAE 用一行加法把梯度方差压降 21 倍
- **说明**：训练 VAE 时，从带参数的高斯分布里随机采出隐向量 $z$，这个抽签动作没法求导。重参数化把纯噪声 $\epsilon \sim \mathcal{N}(0, I)$ 请到计算图旁路，主路改写成确定性的 $z = \mu_\phi + \sigma_\phi \cdot \epsilon$，梯度瞬间顺畅流回编码器。在两万次蒙特卡洛验算里，它比传统得分函数估计把梯度方差从 83.1 直接压到 3.9，整整降了 21 倍。完整推导见主页 S2E05。
