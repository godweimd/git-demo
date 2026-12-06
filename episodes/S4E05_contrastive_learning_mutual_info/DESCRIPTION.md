# 视频简介与发布文案 · S4E05

- **对应成片**：`S4E05_对比学习与互信息_让图像文字和蛋白说同一种语言_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 13:19 / 799.50s · 171.92 MB · 内嵌 12 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：图像、文字和蛋白如何说同一种语言？从 NCE 到 CLIP，零跳步讲透对比学习与互信息
- **备选标题 1**：对比学习全推导：NCE 绕开配分函数、InfoNCE 互信息下界、温度 τ 与生命跨模态对齐
- **备选标题 2**：一行交叉熵为何能下界香农互信息？从 2010 NCE 到 CLIP、RAG 与空间转录组
- **副标题**：钟形之外 S4E05 · 对比学习与互信息：让图像、文字和蛋白说同一种语言
- **抖音标题**：图像文字和蛋白如何说同一种语言？零跳步讲透对比学习与互信息

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

一张猫的照片是百万像素矩阵，一句话是离散词元序列，一条蛋白质是几百个氨基酸字母。三种截然不同的数据，AI 凭什么能让它们说同一种语言？如果按经典密度建模直接拟合高维联合概率，立刻会撞上无法积分的配分函数 $Z(\theta)$。2010 年，芬兰赫尔辛基大学的 Gutmann 与 Hyvärinen 提出噪声对比估计（NCE），把密度估计改写成“从人工噪声中认出真实样本”的分类任务；2018 年的 InfoNCE 将其升级为 $N$ 选 1 配对并严格接通香农互信息。这一集和小 σ 从 2010 NCE 的零积分实测出发，一步不跳用第二季的吉布斯不等式证出互信息严格下界 $I(X;Y) \ge \log N - \mathcal{L}_{\text{InfoNCE}}$，再拆解超球面上的对齐性与均匀性、温度系数 $\tau$ 的硬负样本梯度机制，最后走进 SimCLR、CLIP、大模型外脑 RAG 检索，以及 ProtST、MoleculeSTM、CONCH 与 BLEEP 空间转录组等生命科学跨模态前沿。

**本集内容**
- **历史脉络**：从 2010 年 Gutmann & Hyvärinen 的噪声对比估计 NCE（用逻辑回归与标量 $c \approx -\log Z$ 绕开高维配分函数积分），到 2018 年 Oord 等人的 InfoNCE、2020 年 SimCLR 与 2021 年 CLIP，串起对比学习十余年的统计主线。
- **核心推导**：1D 双峰能量模型 3,000 样本实测验证 NCE 全程零积分估出 $\widehat{\log Z}=2.194$（对比真值 `2.240`，误差仅 `2.06%`）；构造均匀随机槽位 $K$ 并结合 S2E04 吉布斯不等式 $D_{\text{KL}}\ge 0$ 与链式法则，无需大 $N$ 近似四步严格证出 $I(X;Y)\ge\log N-\mathcal{L}_{\text{InfoNCE}}$，并在 4 维相关高斯（$\rho=0.92$，真实互信息 `3.747 nats`）实测 $N=4\to 2048$ 捕获率从 `34.6%` 爬升至 `98.6%`；通过单位圆周 $\mathbb{S}^1$ 实测直观对比无负样本表示坍缩（`32.5%`）与完整 InfoNCE（`100.0%`）；解析温度系数 $\tau$ 的 Softmax 负样本梯度权重（$\tau=0.03$ Top-1 独吞 `93.1%` vs $\tau=0.07$ `68.5%` vs $\tau=1.00$ `11.1%`）与含假负样本的倒 U 型准确率曲线（黄金区峰值 `62.5%`）。
- **AI 与大模型映射**：拆解 SimCLR（Batch `4,096`，ImageNet 无标注线性评估 `76.5%` Top-1 追平有监督 ResNet-50）与 CLIP（`4 亿` 图文对、Batch `32,768`、初始 $\tau=0.07$，ViT-L/14 ImageNet 零样本 `76.2%`）；演示企业级 RAG 稠密向量检索的 300 篇含干扰测试库实测（原始词面 Recall@1 仅 `20.0%`、假段落误导 `80.0%` → 批内 InfoNCE `82.7%` → 加困难负样本冲至 `98.0%`、误导压至 `2.0%`）。
- **生物医药场景**：梳理生命科学跨模态代表模型——ProtST（`54.9 万` 蛋白序列-文本对对齐 ESM 与 PubMedBERT）、MoleculeSTM（超 `28 万` 分子结构-文本对支持自然语言引导编辑）、CONCH（超 `117 万` 病理图文对）与 BLEEP（H&E 切片与空间转录组双塔对齐）；并在 480 个肿瘤微环境模拟点位（160 基因、35% 脱落）上实测对称 InfoNCE 对齐：跨模态 Recall@10 从 `6.7%` 跃升 `11.2×` 至 `75.0%`，零样本分型达 `70.8%`，四大标志基因（`EPCAM` / `CD3D` / `COL1A1` / `VEGFA`）空间预测平均相关系数从线性回归的 `0.608` 提升至 `0.750`（`CD3D` 达 `0.856`）。

关键公式：
$$\mathcal{L}_{\text{InfoNCE}} = -\mathbb{E}\left[\log \frac{\exp(s(x, y^+)/\tau)}{\exp(s(x, y^+)/\tau) + \sum_{j=1}^{N-1}\exp(s(x, y_j^-)/\tau)}\right], \qquad I(X; Y) \;\ge\; \log N \;-\; \mathcal{L}_{\text{InfoNCE}}$$

**章节时间戳**
00:00 2010→2021：万物如何同语
01:10 绕开配分函数：噪声对比估计
02:04 InfoNCE 损失：从二分类到 N 选 1
03:09 零跳步绝杀：互信息严格下界
04:42 超球面几何：对齐性与均匀性
05:55 温度系数 τ 与大 Batch 生死线
07:19 双塔崛起：从 SimCLR 到 CLIP
08:40 给大模型装外脑：向量检索与 RAG
09:39 生命跨模态：蛋白、分子与病理
10:54 实测：病理切片与空间转录组对齐
12:10 一张蓝图：对比学习的统一法则
12:54 结语

**参考资料**
- M. Gutmann & A. Hyvärinen (2010), *Noise-contrastive estimation: A new estimation principle for unnormalized statistical models*, AISTATS 2010, JMLR W&CP 9, 297–304. https://proceedings.mlr.press/v9/gutmann10a.html
- A. van den Oord, Y. Li & O. Vinyals (2018), *Representation Learning with Contrastive Predictive Coding*, arXiv:1807.03748. https://arxiv.org/abs/1807.03748
- B. Poole, S. Ozair, A. van den Oord, A. A. Alemi & G. Tucker (2019), *On Variational Bounds of Mutual Information*, ICML 2019 (arXiv:1905.06922). https://arxiv.org/abs/1905.06922
- T. Chen, S. Kornblith, M. Norouzi & G. Hinton (2020), *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR), ICML 2020 (arXiv:2002.05709). https://arxiv.org/abs/2002.05709
- T. Wang & P. Isola (2020), *Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere*, ICML 2020 (arXiv:2005.10242). https://arxiv.org/abs/2005.10242
- V. Karpukhin et al. (2020), *Dense Passage Retrieval for Open-Domain Question Answering* (DPR), EMNLP 2020 (arXiv:2004.04906). https://arxiv.org/abs/2004.04906
- F. Wang & H. Liu (2021), *Understanding the Behaviour of Contrastive Loss*, CVPR 2021 (arXiv:2012.09740). https://arxiv.org/abs/2012.09740
- A. Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021 (arXiv:2103.00020). https://arxiv.org/abs/2103.00020
- M. Xu, X. Yuan, S. Miret & J. Tang (2023), *ProtST: Multi-Modality Learning of Protein Sequences and Biomedical Texts*, ICML 2023 Oral (arXiv:2301.12040). https://arxiv.org/abs/2301.12040
- S. Liu et al. (2023), *Multi-modal molecule structure–text model for text-based retrieval and editing* (MoleculeSTM), Nature Machine Intelligence, 5, 1447–1457. https://doi.org/10.1038/s42256-023-00759-6
- R. Xie, K. Pang, S. Chung, C. Perciani, S. MacParland, B. Wang & G. D. Bader (2023), *Spatially Resolved Gene Expression Prediction from H&E Histology Images via Bi-modal Contrastive Learning* (BLEEP), NeurIPS 2023 (arXiv:2306.01859). https://arxiv.org/abs/2306.01859
- M. Y. Lu et al. (2024), *A visual-language foundation model for computational pathology* (CONCH), Nature Medicine, 30, 863–874. https://doi.org/10.1038/s41591-024-02856-4

**数据与素材声明**
- 论文报告值：SimCLR 的 Batch Size（`4,096`）与 ImageNet 线性评估准确率（`76.5%` Top-1）取自 Chen 等（ICML 2020）；CLIP 的训练规模（`4 亿` 图文对）、Batch Size（`32,768`）、初始可学习温度（`0.07`）与 ViT-L/14 ImageNet 零样本准确率（`76.2%` Top-1）取自 Radford 等（ICML 2021）；ProtST（`54.9 万` 蛋白-文本对）、MoleculeSTM（超 `28 万` 分子-文本对）、CONCH（超 `117 万` 病理图文对）与 BLEEP 双塔架构分别取自上述对应原始论文。
- 教学示意模拟：1D 双峰能量模型 NCE 零积分估计（`n=3,000, k=5`，种子 `20264501`，$\widehat{\log Z}=2.194$ vs 真值 `2.240`，误差 `2.06%`）、4 维相关高斯 InfoNCE 互信息下界爬升（$\rho=0.92$，真实 `3.747 nats`，种子 `20264502`，捕获率 `34.6%→98.6%`）、单位圆周 $\mathbb{S}^1$ 对齐与均匀对比（种子 `20264503`，坍缩 `32.5%` vs InfoNCE `100.0%`）、16 排序负样本温度梯度权重及含假负样本倒 U 型曲线（种子 `20264504`，黄金区 `62.5%`）、300 篇含干扰测试库 RAG 检索实测（总语料 600 篇 / 150 条同义查询，种子 `20264505`，Recall@1 `20.0%→82.7%→98.0%`）以及 480 个肿瘤微环境点位 H&E ↔ 空间转录组 BLEEP 风格仿真（160 基因 × 35% 脱落，种子 `20264506`，Recall@10 `6.7%→75.0%`，4 标志基因平均 $r$ `0.608→0.750`）均由本集 `sim_check.py` 确定性生成。
- 视觉素材声明：本集未使用任何外部版权照片或肖像图；全部共享超球面徽章、公式排版、数据图表、热图与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第四季《高维宇宙与基础模型》第 5 集，从信息论与几何视角打通对比学习与跨模态基础模型。
- 相邻集数：上一集 S4E04《Attention 的统计真相：1964 年的核回归重生》｜下一集预告：S4E06《大模型的 Scaling Laws：算力、数据与幂律》

表象千差万别，共同的语义，终会在对比的引力中彼此认出。这里是钟形之外，和小 σ 一起，我们下集见。

---

## B 站投稿简介

一张猫的照片是百万像素矩阵，一句话是离散词元序列，一条蛋白质是几百个氨基酸字母。三种截然不同的数据，AI 凭什么能让它们说同一种语言？直接拟合高维概率会撞上无法积分的配分函数 Z(θ)。2010 年 Gutmann 与 Hyvärinen 提出噪声对比估计 NCE，把密度估计改写成真假分类；2018 年的 InfoNCE 升级为 N 选 1 配对并严格接通香农互信息。这一集和小 σ 零跳步证出互信息严格下界 I(X;Y) ≥ log N - L_InfoNCE，拆解超球面对齐性与均匀性、温度系数 τ 的硬负样本机制，最后走进 SimCLR、CLIP、RAG 向量检索，以及 ProtST、MoleculeSTM、CONCH 与 BLEEP 空间转录组等生命跨模态前沿。

本集内容
- 2010 NCE 用标量 c 替代 -log Z，1D 双峰零积分实测误差仅 2.06%，串起 NCE→InfoNCE→SimCLR→CLIP 十年主线。
- 借 S2E04 吉布斯不等式四步严格证出 I(X;Y) ≥ log N - L_InfoNCE，4 维高斯实测 N=4→2048 捕获 34.6%→98.6% 互信息。
- 用单位圆周 S^1 对比无负样本坍缩（32.5%）与完整 InfoNCE（100.0%），解析温度 τ 的梯度分布与倒 U 型权衡。
- 落地 SimCLR（76.5%）、CLIP（4 亿对零样本 76.2%）、RAG 难负样本（Recall@1 20%→98%），以及 ProtST/MoleculeSTM/CONCH 与 480 点位 H&E ↔ 空间转录组对齐（Recall@10 6.7%→75.0%，平均 r 0.608→0.750）。

章节时间戳

参考资料
- Gutmann & Hyvärinen (2010) NCE https://proceedings.mlr.press/v9/gutmann10a.html
- Oord et al. (2018) InfoNCE https://arxiv.org/abs/1807.03748
- Poole et al. (2019) MI Bounds https://arxiv.org/abs/1905.06922
- Chen et al. (2020) SimCLR https://arxiv.org/abs/2002.05709
- Wang & Isola (2020) Align & Uniform https://arxiv.org/abs/2005.10242
- Karpukhin et al. (2020) DPR https://arxiv.org/abs/2004.04906
- Wang & Liu (2021) Temp τ https://arxiv.org/abs/2012.09740
- Radford et al. (2021) CLIP https://arxiv.org/abs/2103.00020
- Xu et al. (2023) ProtST https://arxiv.org/abs/2301.12040
- Liu et al. (2023) MoleculeSTM https://doi.org/10.1038/s42256-023-00759-6
- Xie et al. (2023) BLEEP https://arxiv.org/abs/2306.01859
- Lu et al. (2024) CONCH https://doi.org/10.1038/s41591-024-02856-4

数据与素材声明
SimCLR/CLIP/ProtST/MoleculeSTM/CONCH/BLEEP 指标取自对应原论文；其余 NCE、4 维高斯、S^1、温度 τ、RAG 与 480 点位空间转录组均为本集 sim_check.py 教学模拟。全片图形与小 σ 由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: How Do Images, Text, and Proteins Speak One Language? Contrastive Learning, InfoNCE & Mutual Information Explained
- **Alt 1**: From 2010 NCE to CLIP, RAG & Spatial Transcriptomics: A Zero-Skip Proof of the InfoNCE Mutual Information Bound
- **Alt 2**: Why One Line of Cross-Entropy Lower-Bounds Shannon Mutual Information — NCE, Hypersphere Geometry & Tau Explained

**Description**

A cat photo is a million-pixel grid, a caption is a sequence of discrete tokens, and a protein is a chain of amino acids. How can modern AI map such wildly different modalities into one shared semantic language? Fitting high-dimensional joint densities directly hits an intractable wall: the partition function Z(θ). In 2010, Gutmann & Hyvärinen bypassed that integral with Noise-Contrastive Estimation (NCE), turning density estimation into real-vs-noise classification; in 2018, InfoNCE upgraded it to a 1-of-N matching task tightly linked to Shannon mutual information. In this episode of BeyondTheBell, Little σ and I walk through a zero-integral 1D NCE experiment, give a four-step, zero-skip proof of `I(X; Y) >= log N - L_InfoNCE` using Gibbs' inequality from S2E04, unpack hypersphere alignment and uniformity plus the temperature τ hard-negative gradient tradeoff, and trace the same equation across SimCLR, CLIP, RAG retrieval, and life-science foundation models (ProtST, MoleculeSTM, CONCH, and BLEEP spatial transcriptomics).

**In this episode**
- **History & Intuition**: How 2010 NCE turns `-log Z(θ)` into a learnable scalar `c` (verified on a 1D bimodal energy model with `n=3,000`: estimated `log Z = 2.194` vs. true `2.240`, `2.06%` error without any integration), setting off the decade from InfoNCE (2018) to SimCLR (2020) and CLIP (2021).
- **Zero-Skip Math & Geometry**: Four-step variational proof of `I(X; Y) >= log N - L_InfoNCE` without large-N approximations (verified on 4D correlated Gaussians, `ρ = 0.92`, true `I = 3.747 nats`, capturing `34.6%` at `N=4` up to `98.6%` at `N=2048`); Wang & Isola's alignment and uniformity on the unit circle `S^1` (no-negative collapse `32.5%` linear accuracy vs. full InfoNCE `100.0%`); and temperature `τ` softmax gradient concentration (`τ=0.03` puts `93.1%` gradient on Top-1 vs. `68.5%` at `τ=0.07` and `11.1%` at `τ=1.00`) producing an inverted-U accuracy curve (peak `62.5%`) under in-batch false negatives.
- **AI & LLMs**: SimCLR (`Batch 4,096`, `76.5%` ImageNet linear-eval Top-1 matching supervised ResNet-50), CLIP (`400M` pairs, `Batch 32,768`, initial `τ=0.07`, `76.2%` zero-shot ImageNet Top-1), and a 300-document RAG retrieval benchmark (`150` paraphrase queries + `150` lexical decoys) where hard-negative InfoNCE pushes Recall@1 from `20.0%` (`80.0%` fooled) to `82.7%` (in-batch) and `98.0%` (`2.0%` fooled).
- **Biostatistics & Life Sciences**: Cross-modal foundation models—ProtST (`549K` protein–text pairs), MoleculeSTM (`280K+` molecule–text pairs), CONCH (`1.17M+` pathology image–text pairs), and BLEEP (H&E histology ↔ spatial transcriptomics)—plus a 480-spot tumor microenvironment simulation (`160` genes, `35%` dropout) where symmetric InfoNCE lifts cross-modal Recall@10 `11.2×` (`6.7% → 75.0%`), zero-shot niche typing to `70.8%`, and mean correlation across 4 marker genes (`EPCAM`, `CD3D`, `COL1A1`, `VEGFA`) from `0.608` (Ridge regression) to `0.750` (`CD3D = 0.856`).

Key equations:
L_InfoNCE = -E[ log( exp(s(x, y+)/tau) / (exp(s(x, y+)/tau) + sum_{j=1}^{N-1} exp(s(x, y_j-)/tau)) ) ],   I(X; Y) >= log N - L_InfoNCE

**Chapters**
00:00 2010→2021: Teaching Modalities One Language
01:10 Bypassing Z(θ): Noise-Contrastive Estimation
02:04 InfoNCE Loss: From Binary to 1-of-N
03:09 Zero-Skip Proof: The Mutual Information Bound
04:42 Hypersphere Geometry: Alignment & Uniformity
05:55 Temperature τ & the Large-Batch Tradeoff
07:19 Dual Towers: From SimCLR to CLIP
08:40 External Memory for LLMs: Dense Retrieval & RAG
09:39 Life Sciences Cross-Modal Bridges: ProtST, MoleculeSTM & CONCH
10:54 Simulation: H&E Pathology ↔ Spatial Transcriptomics
12:10 One Blueprint: The Unified Law of Contrastive Learning
12:54 Outro

**References**
- M. Gutmann & A. Hyvärinen (2010), *AISTATS 2010*, JMLR W&CP 9, 297–304. https://proceedings.mlr.press/v9/gutmann10a.html
- A. van den Oord, Y. Li & O. Vinyals (2018), *CPC*, arXiv:1807.03748. https://arxiv.org/abs/1807.03748
- B. Poole et al. (2019), *ICML 2019*, arXiv:1905.06922. https://arxiv.org/abs/1905.06922
- T. Chen et al. (2020), *SimCLR*, ICML 2020, arXiv:2002.05709. https://arxiv.org/abs/2002.05709
- T. Wang & P. Isola (2020), *ICML 2020*, arXiv:2005.10242. https://arxiv.org/abs/2005.10242
- V. Karpukhin et al. (2020), *DPR*, EMNLP 2020, arXiv:2004.04906. https://arxiv.org/abs/2004.04906
- F. Wang & H. Liu (2021), *CVPR 2021*, arXiv:2012.09740. https://arxiv.org/abs/2012.09740
- A. Radford et al. (2021), *CLIP*, ICML 2021, arXiv:2103.00020. https://arxiv.org/abs/2103.00020
- M. Xu et al. (2023), *ProtST*, ICML 2023 Oral, arXiv:2301.12040. https://arxiv.org/abs/2301.12040
- S. Liu et al. (2023), *MoleculeSTM*, Nature Machine Intelligence, 5, 1447–1457. https://doi.org/10.1038/s42256-023-00759-6
- R. Xie et al. (2023), *BLEEP*, NeurIPS 2023, arXiv:2306.01859. https://arxiv.org/abs/2306.01859
- M. Y. Lu et al. (2024), *CONCH*, Nature Medicine, 30, 863–874. https://doi.org/10.1038/s41591-024-02856-4

**Data & Media Credits**
- Published literature values: SimCLR (`Batch 4,096`, `76.5%` ImageNet linear-eval), CLIP (`400M` pairs, `Batch 32,768`, initial `τ=0.07`, `76.2%` zero-shot), ProtST (`549K` pairs), MoleculeSTM (`280K+` pairs), CONCH (`1.17M+` pairs), and BLEEP architecture details are reported from the cited papers above.
- Pedagogical simulations: The 1D bimodal NCE fit (`seed 20264501`), 4D Gaussian InfoNCE bound sweep (`seed 20264502`), `S^1` collapse vs. uniformity experiment (`seed 20264503`), temperature `τ` gradient/accuracy curves (`seed 20264504`), 300-doc RAG hard-negative retrieval (`seed 20264505`), and 480-spot H&E ↔ spatial transcriptomics simulation (`seed 20264506`) are deterministic Python/NumPy simulations (`sim_check.py`).
- Visual assets: No external copyrighted photographs or portraits are used. All hypersphere graphics, math typesetting, plots, heatmaps, and Little σ animations are procedurally rendered with `cinekit`.

**Series**
- Season 4 (*High-Dimensional Universe & Foundation Models*), Episode 5.
- Previous: S4E04 — The Statistical Truth of Attention (1964 Kernel Regression Reborn) | Next: S4E06 — Scaling Laws of Foundation Models

---

## 四、标签（10 个）

`对比学习` `InfoNCE` `互信息` `CLIP` `RAG` `多模态` `生物统计学` `数理统计` `空间转录组` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `03:09–04:15`（零跳步证出 InfoNCE 互信息下界）
- **标题**：一行交叉熵凭什么能下界香农互信息？四步零跳步证出 InfoNCE 黄金不等式
- **说明**：把真实正样本随机藏进 N 个候选槽位，槽位先验熵正好是 log N；再借吉布斯不等式（KL 散度非负）与链式法则，不需要任何大 N 近似，就能严格推出 I(X;Y) ≥ log N - L_InfoNCE。4 维高斯实测里，N 增大到 2,048 时下界能捕获 98.6% 的真实互信息。完整推导见主页 S4E05。

### 切片 2 · `05:55–07:05`（温度系数 τ 的硬负样本与假负样本走钢丝）
- **标题**：CLIP 为什么把温度 τ 初始设在 0.07？对 InfoNCE 求导后答案藏在 Softmax 权重里
- **说明**：对对比损失求导会发现，每个负样本分到的排斥梯度恰好是它在负样本池里的 Softmax 概率。τ=0.03 时最硬的 Top-1 负样本一口吞下 93.1% 梯度，一旦混进同类假负样本就会把同类生生拆散；τ=1.00 又会让梯度摊平、边界模糊。只有在中间黄金温度区，表征质量才登上峰值。完整推导见主页 S4E05。

### 切片 3 · `10:54–12:05`（看普通病理切片如何反推空间基因表达？）
- **标题**：用 CLIP 同款对比学习对齐病理切片与空间转录组，480 点位仿真会发生什么？
- **说明**：在 480 个肿瘤微环境空间点位（含 35% 基因脱落）的 BLEEP 风格教学实测里，对称 InfoNCE 训练后，12×12 跨模态矩阵主对角线瞬间点亮，跨模态 Recall@10 从 6.7% 飙升 11.2 倍至 75.0%；基于共享超球面近邻预测四大标志基因，平均相关系数从线性回归的 0.608 跃升至 0.750（CD3D 达 0.856）。完整正片见主页 S4E05。
