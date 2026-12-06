# 视频简介与发布文案 · S2E07

- **对应成片**：`S2E07_扩散模型的统计起源_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 10:38 / 638.33s · 126.91 MB · 内嵌 13 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：扩散模型的统计起源：一滴散开的墨水，凭什么靠数学倒放时间？
- **备选标题 1**：从 1827 布朗运动到反向 SDE、CFG 与 AlphaFold 3：一集讲透扩散模型的数学骨架
- **备选标题 2**：为什么学预测噪声就等于学分数场？零跳步推导扩散模型与 AI 蛋白从头设计
- **副标题**：钟形之外 S2E07 · 扩散模型与 Score SDE（第二季终章）

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

一滴墨水滴进清水，会不可逆地散成一片混沌；可今天的扩散模型，却能从纯高斯白噪声出发倒放时间，一步步雕出高清图像，甚至造出自然界从未存在过的新药蛋白。作为第二季《信息、似然与推断》的季终集，这一集和小 σ 从 1827 年罗伯特·布朗的显微镜出发，经由 1905 爱因斯坦扩散方程、1908 朗之万方程与 1982 安德森反向 SDE，零跳步证明“学预测噪声严格等价于学分数场”，再对比随机 SDE 与概率流 ODE、拆解多尺度去噪与 CFG 引导，最后走进 RFdiffusion 从头蛋白设计与 AlphaFold 3 全原子扩散，把第二季七集百年统计思想收束为一张完整蓝图。

**本集内容**
- **历史故事**：1827 年 6 月罗伯特·布朗用北美野花 *Clarkia pulchella* 花粉、枯死植物、玻璃粉与狮身人面像石粉排除生命力假说；1905 年爱因斯坦导出均方位移 $\langle\Delta x^2\rangle=2Dt$ 与热扩散方程，证明分子存在；1908 年保罗·朗之万为单个粒子写下历史上第一条随机微分方程（SDE）。
- **核心推导**：用 400 颗布朗粒子仿真验证线性均方位移（$R^2=0.990$）；演示前向 VP-SDE 如何将双峰分布抹平为标准高斯（微分熵 `0.859 → 1.419 nats`，KL 散度 `0.544 → 0.000`）；解析 1982 年安德森反向时间定理与分数函数 $\nabla_x\log p_t(x)$ 如何求导消去配分函数 $Z_t$；沿着 Hyvärinen (2005) → Vincent (2011) → DDPM (2020) 四步推出去噪分数匹配与噪声预测的等价性（数值核验 $\text{DSM}-\text{ESM}\equiv 1.011$，跨 $\theta$ 漂移仅 `0.004`）；同屏对比 Song et al. (2021) 反向 SDE（100 步）与概率流 ODE（20 步 Heun）。
- **AI 与大模型映射**：展示多尺度去噪为何自然遵循“先低频构图、再中频结构、最后高频纹理”的频率解锁节奏，以及 Stable Diffusion / DiT 如何借 S2E05 的 VAE 潜空间压缩降维；用 S2E03 贝叶斯定理两行拆解条件分数，并通过二维仿真对比无分类器引导 CFG 在 $w=0.0 / 1.0 / 3.5$ 下对保真度与多样性的权衡。
- **生物医药前沿**：走进大卫·贝克团队 RFdiffusion（*Nature*, 2023），看 $\mathrm{SE}(3)$ 三维刚体空间反向去噪如何让 5 个靶点（每靶点仅筛 95 条）全部命中、整体湿实验成功率升至 `19%`（较传统物理法 `<1%` 提升近百倍）、HA 结合体冷冻电镜骨架 RMSD 仅 `0.63 Å`；再看 AlphaFold 3（*Nature*, 2024）如何拆掉氨基酸刚体特化框架，以统一全原子扩散联合建模蛋白、DNA/RNA、小分子药与金属离子，在 PoseBusters 盲对接基准上取得 `76.4%` 成功率。
- **第二季终章收官**：将 S2E01 最大似然、S2E02 Fisher 信息、S2E03 贝叶斯、S2E04 香农熵与 KL、S2E05 EM 与 ELBO、S2E06 MCMC 与朗之万动力学与本集 S2E07 扩散模型拼成完整知识图谱，并预告第三季《检验、因果与生命科学》。

关键公式：
$$\mathrm{d}x = \bigl[f(x,t) - g(t)^2\,\nabla_x\log p_t(x)\bigr]\mathrm{d}t + g(t)\,\mathrm{d}\bar w, \qquad \mathcal{L}_{\text{simple}}(\theta)=\mathbb{E}_{t,x_0,\varepsilon}\!\left[\|\varepsilon-\varepsilon_\theta(x_t,t)\|^2\right]$$

**章节时间戳**
00:00 永不停歇的微粒
00:57 布朗运动与扩散方程
01:42 前向加噪：融化为高斯
02:31 时间倒流：反向 SDE
03:18 亲眼看见分数场
04:08 去噪即学分数
05:23 随机 SDE 与概率流 ODE
06:15 从粗到细：多尺度生成
07:00 听懂人类指令：CFG 引导
07:55 RFdiffusion：从噪声造新蛋白
08:51 AlphaFold 3：全原子扩散
09:40 第二季全景：七块拼图合龙
10:13 结语

**参考资料**
- R. Brown (1828), *A brief account of microscopical observations made in the months of June, July and August 1827...*, Philosophical Magazine, 4(21), 161–173.
- A. Einstein (1905), *Über die von der molekularkinetischen Theorie der Wärme geforderte Bewegung von in ruhenden Flüssigkeiten suspendierten Teilchen*, Annalen der Physik, 322(8), 549–560.
- P. Langevin (1908), *Sur la théorie du mouvement brownien*, Comptes Rendus de l'Académie des Sciences, 146, 530–533.
- B. D. O. Anderson (1982), *Reverse-time diffusion equation models*, Stochastic Processes and their Applications, 12(3), 313–326. https://doi.org/10.1016/0304-4149(82)90051-5
- A. Hyvärinen (2005), *Estimation of Non-Normalized Statistical Models by Score Matching*, Journal of Machine Learning Research, 6, 695–709.
- P. Vincent (2011), *A Connection Between Score Matching and Denoising Autoencoders*, Neural Computation, 23(7), 1661–1674. https://doi.org/10.1162/NECO_a_00142
- J. Ho, A. Jain & P. Abbeel (2020), *Denoising Diffusion Probabilistic Models*, NeurIPS 2020. https://arxiv.org/abs/2006.11239
- Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon & B. Poole (2021), *Score-Based Generative Modeling through Stochastic Differential Equations*, ICLR 2021. https://arxiv.org/abs/2011.13456
- J. Ho & T. Salimans (2022), *Classifier-Free Diffusion Guidance*, NeurIPS 2021 Workshop / arXiv:2207.12598. https://arxiv.org/abs/2207.12598
- J. L. Watson et al. (2023), *De novo design of protein structure and function with RFdiffusion*, Nature, 620, 1089–1100. https://doi.org/10.1038/s41586-023-06415-8
- J. Abramson et al. (2024), *Accurate structure prediction of biomolecular interactions with AlphaFold 3*, Nature, 630, 493–500. https://doi.org/10.1038/s41586-024-07487-w

**数据与素材声明**
- 论文报告值：RFdiffusion 湿实验结合体命中率数据（5 个治疗靶点每靶点仅测 95 条全命中、整体成功率 `19%`、传统 Rosetta 物理法同组盲筛 `<1%`、提升约两个数量级，HA 结合体无需亲和力成熟达 `~30 nM`、冷冻电镜实测骨架 RMSD `0.63 Å`）引自 Watson et al. (*Nature*, 2023)；AlphaFold 3 的 PoseBusters 蛋白-配体盲对接基准成功率（口袋对齐 RMSD `< 2 Å`：AlphaFold 3 `76.4%`、AutoDock Vina `52.3%`、RoseTTAFold All-Atom `42.0%`）引自 Abramson et al. (*Nature*, 2024)。
- 教学示意模拟：400 颗布朗粒子二维随机游走与均方位移核验（实测 `10.025` vs 理论 `10.000`，$R^2=0.990$）、一维单位方差双峰混合分布的前向 VP-SDE 演进（熵 `0.859 → 1.419 nats`，KL `0.544 → 0.000`）、二维双峰 2,000 粒子解析分数场与反向 SDE（100 步，右峰 `57.0%`）对比概率流 ODE（20 步 Heun，右峰 `55.8%`，真值 `55.0%`）、$N=40{,}000$ 的 ESM vs DSM 常数差验证（$\text{DSM}-\text{ESM}\equiv 1.011$，跨 $\theta$ 漂移 `0.004`）、二维 CFG 引导对比（$w=0.0$ 命中 `49.9%`；$w=1.0$ 命中 `99.9%`，std `0.54`；$w=3.5$ 命中 `100.0%`，std `0.43`）均由 `sim_check.py` 实时数值仿真生成；多尺度“钟形图腾”去噪、RFdiffusion 三维刚体螺旋去噪与 AlphaFold 3 全原子噪声云汇聚为教学示意动画，用以直观说明机制，并非真实实验分子坐标轨迹。
- 历史肖像许可声明（均经裁切与统一暖银单色调羽化处理）：
  - 罗伯特·布朗肖像：约 1835 年油画，作者 Henry William Pickersgill（林奈学会藏），引自 Wikimedia Commons（[File:Robert_brown_botaniker.jpg](https://commons.wikimedia.org/wiki/File:Robert_brown_botaniker.jpg)，Public Domain 公有领域）。
  - 阿尔伯特·爱因斯坦肖像：1921 年维也纳摄影，作者 Ferdinand Schmutzer，引自 Wikimedia Commons（[File:Einstein_1921_by_F_Schmutzer_-_restoration.jpg](https://commons.wikimedia.org/wiki/File:Einstein_1921_by_F_Schmutzer_-_restoration.jpg)，Public Domain 公有领域）。
  - 保罗·朗之万肖像：历史档案照片，作者佚名，引自 Wikimedia Commons（[File:Langevin.jpg](https://commons.wikimedia.org/wiki/File:Langevin.jpg)，Public Domain 公有领域）。
- 其余全部曲线、公式排版与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第二季《信息、似然与推断》第 7 集（季终集），将本季似然、Fisher 信息、贝叶斯、信息熵与 KL、EM 与 ELBO、MCMC 与朗之万动力学七集思想完整合龙。
- 相邻集数：上一集 S2E06《马尔可夫链与 MCMC：在天文数字空间里寻宝》｜下一季开篇：S3E01《女士品茶与假设检验的百年之争》

熵增抹平了万物，而对数密度的梯度，替时间留下了回家的路标。这里是钟形之外，和小 σ 一起，第三季见。

---

## B 站投稿简介

一滴墨水散入清水是铁打的熵增，可现代扩散模型却能从纯高斯白噪声倒放时间，生成高清图像甚至从零设计新药蛋白。作为第二季《信息、似然与推断》的季终集，这一集和小 σ 从 1827 布朗运动、1905 爱因斯坦扩散方程与 1908 朗之万方程出发，经由 1982 安德森反向 SDE 与去噪分数匹配零跳步推导，再走进概率流 ODE、多尺度生成、CFG 引导、RFdiffusion 从头蛋白设计与 AlphaFold 3 全原子扩散，并把第二季七块统计拼图完整合龙。

本集内容
- 从 1827 布朗、1905 爱因斯坦到 1908 朗之万，梳理随机微分方程与扩散物理的起源。
- 零跳步解析前向加噪、1982 反向 SDE、分数函数消去配分函数 Z，以及 Hyvärinen-Vincent-DDPM“预测噪声等价学分数场”证明。
- 数值仿真对比反向 SDE（100 步）与概率流 ODE（20 步），解析多尺度频率解锁、VAE 潜空间与 CFG 引导权重权衡。
- 落地 RFdiffusion（Nature 2023，湿实验命中率 19%、电镜误差 0.63 Å）与 AlphaFold 3（Nature 2024，PoseBusters 盲对接 76.4%），完成第二季七集大一统收官。

章节时间戳

参考资料
- Brown (1828); Einstein (1905); Langevin (1908)
- Anderson (1982), Reverse-time diffusion equation models https://doi.org/10.1016/0304-4149(82)90051-5
- Hyvärinen (2005); Vincent (2011) https://doi.org/10.1162/NECO_a_00142
- Ho, Jain & Abbeel (2020), DDPM https://arxiv.org/abs/2006.11239
- Song et al. (2021), Score-Based Generative Modeling through SDEs https://arxiv.org/abs/2011.13456
- Ho & Salimans (2022), Classifier-Free Diffusion Guidance https://arxiv.org/abs/2207.12598
- Watson et al. (2023), RFdiffusion, Nature https://doi.org/10.1038/s41586-023-06415-8
- Abramson et al. (2024), AlphaFold 3, Nature https://doi.org/10.1038/s41586-024-07487-w

数据与素材声明
RFdiffusion（19%、0.63 Å）与 AlphaFold 3（PoseBusters 76.4% vs 52.3% vs 42.0%）为 Nature 2023/2024 论文报告值；布朗运动 MSD、前向熵/KL 演化、2D 反向 SDE vs ODE、ESM-DSM 常数差、CFG 三权重为 Python 教学数值仿真；多尺度图腾与三维蛋白/全原子去噪为教学示意动画。布朗、爱因斯坦、朗之万肖像均为 Wikimedia Commons 公有领域素材；其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: The Statistical Origins of Diffusion Models: How Math Reverses Time from Brownian Motion to AI Drug Design
- **Alt 1**: From Brown (1827) & Anderson's Reverse SDE to DDPM, CFG, RFdiffusion & AlphaFold 3
- **Alt 2**: Why Predicting Noise Equals Learning the Score Field — Diffusion Models & Season 2 Grand Unification

**Description**

Drop ink into water and entropy blurs it into uniformity. Yet modern diffusion models run time backward from pure Gaussian noise—sculpting sharp images and even designing brand-new therapeutic proteins that never existed in nature. In this Season 2 finale of BeyondTheBell (*Information, Likelihood & Inference*), Little σ and I trace the full mathematical arc from Robert Brown (1827), Albert Einstein (1905), and Paul Langevin (1908) through Brian Anderson's 1982 reverse-time SDE and denoising score matching (Hyvärinen → Vincent → DDPM), then follow the exact same equations into probability flow ODEs, multiscale generation, Classifier-Free Guidance, RFdiffusion, and AlphaFold 3—unifying all seven episodes of Season 2 into one blueprint.

**In this episode**
- **History**: Robert Brown's 1827 microscopy of *Clarkia pulchella* pollen, dead plants, glass dust, and stone dust ruling out vitalism; Einstein's 1905 mean-squared displacement law $\langle\Delta x^2\rangle = 2Dt$ and diffusion equation; Paul Langevin's 1908 first stochastic differential equation for a single particle.
- **Core Derivation**: A 400-particle 2D Brownian simulation verifying linear MSD ($R^2 = 0.990$); forward VP-SDE collapsing a bimodal density into $\mathcal{N}(0,1)$ (differential entropy `0.859 → 1.419 nats`, KL `0.544 → 0.000`); Anderson's 1982 reverse SDE and how the score $\nabla_x\log p_t(x)$ cancels the intractable normalizing constant $Z_t$; a four-step zero-skip derivation linking ESM, Vincent's DSM, and DDPM noise prediction (numerically verified constant gap `DSM − ESM ≡ 1.011`, drift `0.004`); and a side-by-side 2D simulation comparing Reverse SDE (100 steps) vs. Probability Flow ODE (20 Heun steps).
- **AI & Generative Models**: Why reverse diffusion naturally unlocks low, medium, and high spatial frequencies from coarse to fine, and how latent diffusion (Stable Diffusion / DiT) compresses images via S2E05 VAEs; Bayes' theorem (S2E03) decomposing conditional scores into Classifier-Free Guidance, with 2D simulations across `w = 0.0 / 1.0 / 3.5` illustrating the fidelity-diversity trade-off.
- **Biostatistics & AI Drug Discovery**: David Baker's RFdiffusion (*Nature*, 2023) diffusing 3D rigid-body residue frames in $\mathrm{SE}(3)$ to design de novo binders across 5 targets (95 designs tested per target, all successful; `19%` overall wet-lab hit rate vs. `<1%` for Rosetta—nearly two orders of magnitude higher; `0.63 Å` cryo-EM backbone RMSD for the HA binder); and DeepMind / Isomorphic Labs' AlphaFold 3 (*Nature*, 2024) replacing amino-acid rigid frames with unified all-atom diffusion over proteins, DNA/RNA, small-molecule ligands, and ions (`76.4%` PoseBusters blind docking success at RMSD `< 2 Å` vs. AutoDock Vina `52.3%` and RoseTTAFold All-Atom `42.0%`).
- **Season 2 Finale**: Tying together MLE (S2E01), Fisher Information (S2E02), Bayes (S2E03), Entropy & KL (S2E04), EM & ELBO (S2E05), MCMC & Langevin (S2E06), and Score-Based Diffusion (S2E07), with a preview of Season 3 (*Hypothesis Testing, Causality & Life Sciences*).

Key equations:
dx = [f(x, t) − g(t)² ∇ₓ log pₜ(x)] dt + g(t) d̄w,   L_simple(θ) = E[‖ε − ε_θ(xₜ, t)‖²]

**Chapters**
00:00 Restless Particles
00:57 Brownian Motion & the Diffusion Equation
01:42 Forward Noising: Melting into a Gaussian
02:31 Reversing Time: Anderson's Reverse SDE
03:18 Seeing the Score Field
04:08 Denoising Equals Learning the Score
05:23 Reverse SDE vs. Probability Flow ODE
06:15 Coarse to Fine: Multiscale Generation
07:00 Following Prompts: Classifier-Free Guidance
07:55 RFdiffusion: Designing New Proteins from Noise
08:51 AlphaFold 3: All-Atom Diffusion
09:40 Season 2 Blueprint: Seven Pieces Unified
10:13 Outro

**References**
- R. Brown (1828), *Philosophical Magazine*, 4(21), 161–173.
- A. Einstein (1905), *Annalen der Physik*, 322(8), 549–560.
- P. Langevin (1908), *Comptes Rendus de l'Académie des Sciences*, 146, 530–533.
- B. D. O. Anderson (1982), *Stochastic Processes and their Applications*, 12(3), 313–326. https://doi.org/10.1016/0304-4149(82)90051-5
- A. Hyvärinen (2005), *JMLR*, 6, 695–709.
- P. Vincent (2011), *Neural Computation*, 23(7), 1661–1674. https://doi.org/10.1162/NECO_a_00142
- J. Ho, A. Jain & P. Abbeel (2020), *NeurIPS 2020*. https://arxiv.org/abs/2006.11239
- Y. Song et al. (2021), *ICLR 2021*. https://arxiv.org/abs/2011.13456
- J. Ho & T. Salimans (2022), *arXiv:2207.12598*. https://arxiv.org/abs/2207.12598
- J. L. Watson et al. (2023), *Nature*, 620, 1089–1100. https://doi.org/10.1038/s41586-023-06415-8
- J. Abramson et al. (2024), *Nature*, 630, 493–500. https://doi.org/10.1038/s41586-024-07487-w

**Data & Media Credits**
- Paper-reported values: RFdiffusion experimental binder hit rates (5 targets × 95 designs tested, `19%` overall vs. `<1%` Rosetta, `~100×` gain, HA binder `~30 nM` without affinity maturation and `0.63 Å` cryo-EM backbone RMSD) are reported in Watson et al. (*Nature*, 2023). PoseBusters blind docking rates (RMSD `< 2 Å`: AlphaFold 3 `76.4%`, AutoDock Vina `52.3%`, RoseTTAFold All-Atom `42.0%`) are reported in Abramson et al. (*Nature*, 2024).
- Pedagogical simulations & schematics: The 400-particle Brownian MSD test (`10.025` vs. `10.000`, $R^2=0.990$), 1D VP-SDE entropy/KL collapse, 2,000-particle 2D score field & Reverse SDE (`57.0%`) vs. 20-step Heun ODE (`55.8%`, truth `55.0%`), $N=40{,}000$ ESM–DSM constant-gap check (`1.011`, drift `0.004`), and 2D CFG comparison (`w = 0.0 / 1.0 / 3.5`) are Python/NumPy simulations computed in `sim_check.py`. The multiscale emblem, 3D $\mathrm{SE}(3)$ helix folding, and all-atom coalescing cloud are pedagogical schematic animations.
- Archival portraits via Wikimedia Commons (cropped and warm-monochrome graded for the dark stage):
  - Robert Brown (c. 1835 oil painting by Henry William Pickersgill, Public Domain): https://commons.wikimedia.org/wiki/File:Robert_brown_botaniker.jpg
  - Albert Einstein (1921 photograph by Ferdinand Schmutzer, Public Domain): https://commons.wikimedia.org/wiki/File:Einstein_1921_by_F_Schmutzer_-_restoration.jpg
  - Paul Langevin (archival photograph, unknown author, Public Domain): https://commons.wikimedia.org/wiki/File:Langevin.jpg
- All remaining graphics, math typesetting, and Little σ animations are rendered procedurally with `cinekit`.

**Series**
- Season 2 (*Information, Likelihood & Inference*), Episode 7 (Season Finale).
- Previous: S2E06 — Markov Chains & MCMC | Next: S3E01 — Lady Tasting Tea & Hypothesis Testing

---

## 四、标签（10 个）

`扩散模型` `布朗运动` `随机微分方程` `分数匹配` `生成式AI` `数理统计` `AlphaFold3` `RFdiffusion` `生物统计学` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `02:31–03:18`（1982 安德森反向 SDE：分数函数凭什么倒放时间？）
- **标题**：一滴散开的墨水，凭什么能靠一个梯度把时间倒着放回去？
- **说明**：1982 年安德森证明，任何前向扩散随机微分方程倒着走时间，依然是一条精确的反向 SDE，唯一多出来的钥匙就是对数概率密度的梯度——分数函数 $\nabla_x\log p_t(x)$。更妙的是，求梯度时那个算不出的天文数字配分函数 $Z_t$ 直接求导归零。完整推导与二维分数场可视化见主页 S2E07。

### 切片 2 · `05:23–06:15`（反向 SDE 100 步 vs 概率流 ODE 20 步）
- **标题**：同一种扩散模型，为什么有的要跑几百步，有的十几步就能出图？
- **说明**：2021 年宋飏团队证明，每一条随机反向 SDE 背后都藏着一枚确定性孪生硬币：拿掉随机噪声项、把分数项系数减半，就得到概率流 ODE。同屏二维数值仿真里，反向 SDE 走 100 步震荡纠错，概率流 ODE 仅 20 步光滑直达且共享完全相同的边缘分布，这正是现代极速采样器与精确似然计算的数学底座。完整正片见主页 S2E07。

### 切片 3 · `07:55–08:51`（RFdiffusion：从纯噪声雕出自然界不存在的新药蛋白）
- **标题**：传统盲筛上万条序列命中率不到 1%，扩散模型怎么把造新蛋白成功率拉到 19%？
- **说明**：大卫·贝克团队在 *Nature* 发表的 RFdiffusion，把扩散过程搬进了三维刚体空间 $\mathrm{SE}(3)$，对氨基酸位置加高斯噪声、对朝向加旋转噪声，再从纯噪声云一步步去噪长出咬合靶点的全新骨架。5 个靶点每靶点仅测 95 条就全部命中，整体湿实验成功率跃升至 19%，冷冻电镜实测骨架误差仅 0.63 Å。完整内容见主页 S2E07 第二季终章。
