# 视频简介与发布文案 · S4E06

- **对应成片**：`S4E06_大模型的ScalingLaws算力数据与幂律_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 12:35 / 754.68s · 149.22 MB · 内嵌 12 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：算力放大百万倍，损失为何走出直线？从齐夫幂律、拉格朗日推导到 Chinchilla 与生物基础模型
- **备选标题 1**：大模型的 Scaling Laws 全推导：6ND 算力账、黄金平衡式、数据墙与蛋白质单细胞缩放
- **备选标题 2**：70B 龙猫凭什么胜过 280B 巨兽？用拉格朗日乘子与重尾特征谱讲透大模型缩放法则
- **副标题**：钟形之外 S4E06 · 大模型的 Scaling Laws：算力、数据与幂律
- **抖音标题**：算力放大百万倍，损失为何走出直线？拉格朗日推导缩放法则

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

把算力和参数量放大十倍、百倍、甚至一百万倍，大语言模型的测试损失既不乱跳，也不突然撞墙，而是在双对数坐标上走出一条笔直的斜线。为什么会这样？这一集和小 σ 从 1935 年乔治·齐夫的词频幂律与 1951 年克劳德·香农的语言熵底板出发，算清训练算力总账 $C \approx 6ND$ 与损失三分解 $L(N,D)=E+A/N^\alpha+B/D^\beta$；再用拉格朗日乘子法零跳步推完黄金平衡式、最优幂指数与多尺度训练曲线下包络，并用重尾特征谱尾积分与流形维数解释误差为何服从幂律；随后复盘 2020 Kaplan 到 2022 Chinchilla 的修正、全生命周期推理经济学与 Llama 3 8B 过训练、Epoch AI 300T 文本数据墙与 Muennighoff 多轮重复饱和；最后走进生命科学主场，对比蛋白质大模型 ESM-2/ESMFold 的进化缩放规律，以及亿级单细胞基础模型为何早早撞上散粒噪声底板与冗余瓶颈。

**本集内容**
- **历史故事**：1935/1949 年乔治·齐夫发现词频随排名的幂律衰减与尺度不变性；1951 年克劳德·香农测算印刷英语的不可约熵底板 $E$；2020 年 OpenAI（Kaplan 等）与 2022 年 DeepMind（Hoffmann 等）将其汇成现代大模型缩放法则。
- **核心推导**：拆解 Transformer 训练算力总账（前向 `2N` + 反向激活梯度 `2N` + 权重梯度 `2N` = 每词元 `6N`，累计 $C \approx 6ND$）；在固定算力预算 $6ND = C$ 下构造拉格朗日函数求偏导，推出黄金平衡恒等式 $\alpha A/N^\alpha = \beta B/D^\beta$（在 $C_0=10^{22}$ FLOPs 下精确解得 $N^*=5.16\text{B}, D^*=323\text{B}, L^*=2.1386$，平衡值 `0.0689`）；进一步消元导出闭式指数 $a=\beta/(\alpha+\beta)$、$b=\alpha/(\alpha+\beta)$ 与下包络斜率 $-\alpha\beta/(\alpha+\beta)\approx -0.154$；并用重尾特征谱 $\lambda_k=k^{-\gamma}$ 尾积分证明误差幂律斜率 $-(\gamma-1)$（在 $\gamma=1.5/2.0/2.5$ 上精确核验），对照流形维数公式 $\alpha\approx 4/d$。
- **AI 与大模型映射**：复盘 2020 Kaplan（$N_{\text{opt}}\propto C^{0.73}$）因学习率衰减周期与嵌入参数口径导致的偏差，及 2022 Chinchilla（$E=1.69, \alpha=0.34, \beta=0.28$，三法综合等比缩放约 `20 tok/param`）在同等算力下以 `70B / 1.4T` 超过 `280B / 0.3T` Gopher（MMLU `67.5%` vs `60.0%`，推理省 `4×`）；引入全生命周期算力 $C_{\text{total}}=6ND_{\text{train}}+2ND_{\text{infer}}$ 解释 Meta Llama 3 8B 以 `15T` 词元（`1,875 tok/param`，约 Chinchilla 推荐量 `0.16T` 的 `94×`）过训练的经济学；结合 Epoch AI（ICML 2024）约 `300T` 有效公开文本存量（预计 `2026–2032` 逼近耗尽）与 Muennighoff 等（NeurIPS 2023）重复饱和公式（$R_D^*\approx 15.39$，`4` 轮保 `93.1%` 价值，`64` 轮降至 `25.2%`，渐近上限 `16.39×`）讨论数据墙边界。
- **生物医药场景**：剖析蛋白质语言模型 ESM-2（Lin et al., *Science* 2023）从 `8M` 到 `15B` 纯序列预训练下的困惑度下降（约 `12.7` 至 `3.6`）与基于 `3B` 表征的 ESMFold 单序列三维折叠表现（跳过 MSA，CAMEO TM-score `0.83`、CASP14 `0.68`，绘制超 `6.17 亿`宏基因组结构），及 Cheng 等（NeurIPS 2024 Spotlight）在 `9.39 亿`宏基因组序列上证实进化多样性决定计算最优缩放；再用 `10k → 100M` 单细胞基础模型教学仿真解构高散粒噪声底板（$E_{\text{shot}}=0.68$）与常规组织高冗余导致的平台期（百倍扩增仅降 `5.0%` vs 深测序加跨组织扰动大降 `21.4%`）。

关键公式：
$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad C \approx 6ND \;\Longrightarrow\; \alpha \frac{A}{N^\alpha} = \beta \frac{B}{D^\beta}$$

**章节时间戳**
00:00 1935 齐夫定律与双对数直线
01:12 损失三分解与算力 6ND
02:10 拉格朗日求解最优算力分配
03:17 最优幂指数与包络线定理
04:30 为什么误差恰好服从幂律？
05:43 Kaplan vs Chinchilla 世纪修正
07:02 超越 Chinchilla：推理经济学
07:55 高质量数据墙与重复饱和
09:08 蛋白质大模型 ESM-2 的进化幂律
10:26 单细胞基础模型：噪声底板与瓶颈
11:40 一张蓝图：算力、数据与秩序
12:20 结语

**参考资料**
- G. K. Zipf (1949), *Human Behavior and the Principle of Least Effort*, Addison-Wesley.
- C. E. Shannon (1951), *Prediction and Entropy of Printed English*, Bell System Technical Journal, 30(1), 50–64. https://doi.org/10.1002/j.1538-7305.1951.tb01366.x
- J. Kaplan et al. (2020), *Scaling Laws for Neural Language Models*, arXiv:2001.08361. https://arxiv.org/abs/2001.08361
- J. Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models*, NeurIPS 2022 (arXiv:2203.15556). https://arxiv.org/abs/2203.15556
- U. Sharma & J. Kaplan (2022), *Scaling Laws from the Data Manifold Dimension*, JMLR, 23(9), 1–34. https://jmlr.org/papers/v23/20-1111.html
- Y. Bahri et al. (2024), *Explaining Neural Scaling Laws*, PNAS, 121(27), e2311878121. https://doi.org/10.1073/pnas.2311878121
- N. Muennighoff et al. (2023), *Scaling Data-Constrained Language Models*, NeurIPS 2023 (arXiv:2305.16264). https://arxiv.org/abs/2305.16264
- P. Villalobos et al. (2024), *Will we run out of data? Limits of LLM scaling based on human-generated data*, ICML 2024 (arXiv:2211.04325). https://arxiv.org/abs/2211.04325
- Meta AI (2024), *The Llama 3 Herd of Models*, arXiv:2407.21783. https://arxiv.org/abs/2407.21783
- Z. Lin et al. (2023), *Evolutionary-scale prediction of atomic-level protein structure with a language model*, Science, 379(6637), 1123–1130. https://doi.org/10.1126/science.ade2574
- X. Cheng et al. (2024), *Training Compute-Optimal Protein Language Models*, NeurIPS 2024 Spotlight (arXiv:2406.05107). https://arxiv.org/abs/2406.05107

**数据与素材声明**
- 论文报告值：Kaplan 缩放指数（$N_{\text{opt}}\propto C^{0.73}, D_{\text{opt}}\propto C^{0.27}$）取自 Kaplan 等（2020）；Chinchilla Approach 3 拟合常数（$E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$）、三法综合等比缩放（约 `20 tok/param`）及 Gopher `280B/0.3T`（MMLU `60.0%`）与 Chinchilla `70B/1.4T`（MMLU `67.5%`）对比取自 Hoffmann 等（NeurIPS 2022）；Llama 3 8B 训练量 `15T` 词元取自 Meta AI（2024）；全球公开有效人类文本存量约 `300T` 词元及 `2026–2032` 耗尽窗口取自 Villalobos 等（ICML 2024）；多轮重复饱和参数 $R_D^*\approx 15.39$ 取自 Muennighoff 等（NeurIPS 2023）；ESM-2 参数跨度 `8M–15B`、ESMFold（`3B`）CAMEO TM-score `0.83`、CASP14 `0.68` 与超 `6.17 亿`宏基因组结构取自 Lin 等（*Science* 2023）；`300+` 蛋白模型（`3.5M–10.7B`）与 `9.39 亿`宏基因组序列验证取自 Cheng 等（NeurIPS 2024）。
- 确定性解析计算与教学示意模拟：齐夫双对数语料散点（$s=1.04$，种子 `20264601`）、$C_0=10^{22}$ FLOPs 下拉格朗日精确相切点（$N^*=5.16\text{B}, D^*=323\text{B}, L^*=2.1386$，平衡值 `0.0689`）与下包络斜率 `-0.154`、重尾特征谱 $\gamma=1.5/2.0/2.5$ 离散求和验证（实测斜率 `-0.498 / -0.997 / -1.495`）、全生命周期推理经济学（目标损失 $L_0=2.04$ 下 `0T / 10T / 100T` 推理量对应 $N^*=11.0\text{B} / 4.0\text{B} / 2.5\text{B}$）、ESM-2 困惑度示意曲线以及 `10k → 100M` 单细胞基础模型噪声底板与冗余对比仿真（$E_{\text{shot}}=0.68$ 百倍扩增降 `5.0%` vs $E_{\text{deep}}=0.40$ 跨组织扰动降 `21.4%`）均由 `sim_check.py` 确定性生成，片中单细胞曲线已明确标注为示意仿真。
- 历史肖像许可声明（经裁切、暖银单色调与柔和椭圆羽化处理）：
  - 克劳德·香农（Claude E. Shannon）肖像：摄于 1958 年 9 月，作者 MIT Photo Service（MIT Museum 数字化），引自 Wikimedia Commons（[File:Claude_Shannon_1958_MIT_portrait_cropped.jpg](https://commons.wikimedia.org/wiki/File:Claude_Shannon_1958_MIT_portrait_cropped.jpg)，Public Domain 公有领域）。
- 其余全部数学公式排版、双对数曲线、发光包络徽章与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第四季《高维宇宙与基础模型》第 6 集，将高维几何、低秩近似与统计缩放法则汇入同一条方程。
- 相邻集数：上一集 S4E05《对比学习与互信息：让图像、文字和蛋白说同一种语言》｜下一集全系列终章预告：S4E07《给 AI 加上“我不知道”：共形预测（Conformal Prediction）》

堆砌规模并不是盲目的暴力，真正决定天花板的，是数据里尚未被读懂的秩序。这里是钟形之外，和小 σ 一起，我们第四季大结局见。

---

## B 站投稿简介

把算力和参数放大十倍、百倍、甚至一百万倍，大模型的测试损失既不乱跳也不突然撞墙，而是在双对数坐标上走出一条笔直的斜线。这一集和小 σ 从 1935 齐夫幂律与 1951 香农语言熵底板出发，算清 6ND 算力总账，用拉格朗日乘子零跳步推完黄金平衡式与下包络定理，用重尾特征谱尾积分证明误差为何服从幂律，再复盘 Kaplan 到 Chinchilla 的修正、Llama 3 8B 推理经济学、300T 数据墙与多轮重复饱和，最后走进蛋白质大模型 ESM-2 与亿级单细胞基础模型的缩放瓶颈。

本集内容
- 从 1935 齐夫定律、1951 香农熵底板到 2020 Kaplan 与 2022 Chinchilla，梳理缩放法则脉络。
- 拆解前向 2N + 反向 4N = 6ND 算力账，在 6ND=C 下用拉格朗日推出黄金平衡与 -0.154 包络斜率，并用重尾谱尾积分和流形维数 4/d 解释幂律起源。
- 对比 Gopher 280B（60.0%）与 Chinchilla 70B（67.5%），解析 Llama 3 8B 94× 过训练的推理账单、Epoch AI 300T 数据墙与 Muennighoff 16.39× 重复上限。
- 落地生命科学：ESM-2（8M→15B）纯序列缩放与 ESMFold 折叠表现、9.39 亿宏基因组多样性实证，以及单细胞基础模型的散粒噪声底板与冗余瓶颈。

章节时间戳

参考资料
- Shannon (1951), Prediction and Entropy of Printed English https://doi.org/10.1002/j.1538-7305.1951.tb01366.x
- Kaplan et al. (2020), Scaling Laws for Neural Language Models https://arxiv.org/abs/2001.08361
- Hoffmann et al. (2022), Training Compute-Optimal LLMs (Chinchilla) https://arxiv.org/abs/2203.15556
- Bahri et al. (2024), Explaining Neural Scaling Laws, PNAS https://doi.org/10.1073/pnas.2311878121
- Muennighoff et al. (2023), Scaling Data-Constrained LMs https://arxiv.org/abs/2305.16264
- Villalobos et al. (2024), Will we run out of data?, ICML https://arxiv.org/abs/2211.04325
- Lin et al. (2023), ESM-2 & ESMFold, Science https://doi.org/10.1126/science.ade2574
- Cheng et al. (2024), Compute-Optimal Protein LMs, NeurIPS https://arxiv.org/abs/2406.05107

数据与素材声明
Kaplan/Chinchilla 拟合参数与 MMLU、Llama 3 15T、Epoch AI 300T、Muennighoff R_D*=15.39、ESM-2/ESMFold 及 Cheng 2024 宏基因组数据均取自原论文；齐夫散点、拉格朗日相切点、特征谱斜率验证、推理经济学曲线及 10k→100M 单细胞噪声底板对比为确定性数值计算或教学示意仿真。香农肖像源自 Wikimedia Commons 公有领域（1958 MIT Photo Service）；其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Why Does LLM Loss Follow a Straight Line Across Six Orders of Magnitude? Scaling Laws Derived From Scratch
- **Alt 1**: Neural Scaling Laws Explained: 6ND Compute, Lagrange Optimal Allocation, Chinchilla, the Data Wall & Bio Foundation Models
- **Alt 2**: How 70B Chinchilla Beat 280B Gopher — Heavy-Tailed Spectra, Inference Economics & Single-Cell Scaling Bottlenecks

**Description**

Scale compute and parameters by 10x, 100x, or even a million times, and a language model's test loss neither jumps wildly nor suddenly stalls—it traces a remarkably straight line on a log-log plot. Why? In this episode of BeyondTheBell, Little σ and I trace the mathematical thread from George Zipf's 1935 power law and Claude Shannon's 1951 entropy floor of English to the `C ≈ 6ND` FLOPs budget and three-term loss decomposition `L(N, D) = E + A/N^α + B/D^β`. We derive the compute-optimal allocation step by step with Lagrange multipliers, prove how heavy-tailed feature spectra generate power-law error via a tail integral, revisit the Kaplan-to-Chinchilla correction, inference-optimal overtraining (Llama 3 8B), and the public-text data wall, before examining where scaling succeeds and stalls in biology—from ESM-2 protein models to 100M-cell single-cell foundation models.

**In this episode**
- **History**: Zipf's power law and scale invariance (1935/1949), Shannon's irreducible entropy bound for printed English (1951), and the modern neural scaling synthesis from Kaplan et al. (2020) to Hoffmann et al. (2022).
- **Core Derivation**: Accounting for `C ≈ 6ND` FLOPs (forward `2N` + backward activation and weight gradients `4N`); solving `min L(N, D)` subject to `6ND = C` via Lagrange multipliers to obtain the golden balance `α·A/N^α = β·B/D^β` (`N* = 5.16B, D* = 323B, L* = 2.1386` at `C_0 = 10^22` FLOPs); closed-form exponents `a = β/(α+β)`, `b = α/(α+β)` and lower-envelope slope `-αβ/(α+β) ≈ -0.154`; and a tail-integral proof from heavy-tailed spectra `λ_k = k^(-γ)` verified across `γ = 1.5, 2.0, 2.5` alongside the manifold dimension link `α ≈ 4/d`.
- **AI & LLMs**: Why Kaplan et al. (2020) predicted `N_opt ∝ C^0.73` while Chinchilla (2022) corrected it to equal scaling (`~20 tok/param`), letting 70B Chinchilla (`1.4T` tokens, `67.5%` MMLU) outperform 280B Gopher (`0.3T` tokens, `60.0%` MMLU) at the same compute; lifecycle compute `C_total = 6ND_train + 2ND_infer` explaining why Meta overtrained Llama 3 8B on `15T` tokens (`94×` Chinchilla); and the data wall—Epoch AI's `~300T` effective public text estimate (`2026–2032` exhaustion window) and Muennighoff et al.'s multi-epoch saturation curve (`R_D* ≈ 15.39`: `93.1%` retention at 4 epochs, `25.2%` at 64 epochs, asymptotic cap `16.39×`).
- **Biostatistics & Life Sciences**: Evolutionary scaling in ESM-2 (`8M → 15B` pure-sequence pretraining; perplexity `~12.7 → 3.6`), single-sequence 3D folding with ESMFold (`3B`, no MSA at inference: CAMEO TM-score `0.83`, CASP14 `0.68`, `>617M` metagenomic structures), and Cheng et al. (NeurIPS 2024) showing evolutionary diversity across `939M` sequences restores compute-optimal scaling; contrasted with a pedagogical `10k → 100M` single-cell simulation illustrating how shot-noise floors (`E_shot = 0.68`) and tissue redundancy flatten scaling (`5.0%` loss drop vs. `21.4%` with deeper sequencing and cross-tissue perturbation diversity).

Key equations:
L(N, D) = E + A / N^α + B / D^β,   C ≈ 6ND  =>  α · A / N^α = β · B / D^β

**Chapters**
00:00 1935 Zipf's Law & Log-Log Straight Lines
01:12 Loss Decomposition & the 6ND Compute Budget
02:10 Lagrange Multipliers for Compute-Optimal Allocation
03:17 Optimal Exponents & the Lower Envelope
04:30 Why Does Error Follow a Power Law?
05:43 Kaplan vs. Chinchilla: The Turning Point
07:02 Beyond Chinchilla: Inference Economics
07:55 The Data Wall & Multi-Epoch Saturation
09:08 Protein Language Models: ESM-2 Evolutionary Scaling
10:26 Single-Cell Foundation Models: Noise Floors & Bottlenecks
11:40 One Blueprint: Compute, Data & Order
12:20 Outro

**References**
- G. K. Zipf (1949), *Human Behavior and the Principle of Least Effort*, Addison-Wesley.
- C. E. Shannon (1951), *Bell System Technical Journal*, 30(1), 50–64. https://doi.org/10.1002/j.1538-7305.1951.tb01366.x
- J. Kaplan et al. (2020), *Scaling Laws for Neural Language Models*, arXiv:2001.08361. https://arxiv.org/abs/2001.08361
- J. Hoffmann et al. (2022), *Training Compute-Optimal Large Language Models*, NeurIPS 2022. https://arxiv.org/abs/2203.15556
- U. Sharma & J. Kaplan (2022), *JMLR*, 23(9), 1–34. https://jmlr.org/papers/v23/20-1111.html
- Y. Bahri et al. (2024), *PNAS*, 121(27), e2311878121. https://doi.org/10.1073/pnas.2311878121
- N. Muennighoff et al. (2023), *NeurIPS 2023*. https://arxiv.org/abs/2305.16264
- P. Villalobos et al. (2024), *ICML 2024*. https://arxiv.org/abs/2211.04325
- Meta AI (2024), *The Llama 3 Herd of Models*. https://arxiv.org/abs/2407.21783
- Z. Lin et al. (2023), *Science*, 379(6637), 1123–1130. https://doi.org/10.1126/science.ade2574
- X. Cheng et al. (2024), *NeurIPS 2024 Spotlight*. https://arxiv.org/abs/2406.05107

**Data & Media Credits**
- Published figures: Kaplan (2020) exponents, Hoffmann et al. (2022) Chinchilla parameters and MMLU comparison (`60.0%` vs `67.5%`), Meta Llama 3 8B (`15T` tokens), Villalobos et al. (`~300T` tokens, `2026–2032`), Muennighoff et al. (`R_D* ≈ 15.39`), Lin et al. ESM-2/ESMFold (`CAMEO 0.83`, `CASP14 0.68`, `>617M` structures), and Cheng et al. (`300+` models, `939M` sequences) are taken from the original papers.
- Deterministic calculations & pedagogical simulations: The Zipf corpus scatter (`seed 20264601`), exact Lagrange tangency at `C_0 = 10^22` FLOPs, heavy-tailed spectrum discrete verification (`γ = 1.5, 2.0, 2.5`), lifecycle inference-cost curves (`L_0 = 2.04`), ESM-2 schematic perplexity curve, and `10k → 100M` single-cell noise-floor simulation (`5.0%` vs `21.4%`) are generated deterministically by `sim_check.py` (with single-cell curves explicitly labeled as illustrative simulations).
- Archival portrait via Wikimedia Commons (cropped and warm-monochrome graded):
  - Claude E. Shannon (Sep 1958, MIT Photo Service / MIT Museum, Public Domain): https://commons.wikimedia.org/wiki/File:Claude_Shannon_1958_MIT_portrait_cropped.jpg
- All formulas, log-log plots, envelope emblems, and Little σ animations are procedurally rendered in Python with `cinekit`.

**Series**
- Season 4 (*High-Dimensional Universes & Foundation Models*), Episode 6.
- Previous: S4E05 — Contrastive Learning & Mutual Information | Next (Series Finale): S4E07 — Conformal Prediction

---

## 四、标签（10 个）

`ScalingLaws` `大模型` `Chinchilla` `拉格朗日乘子` `幂律` `数据墙` `ESM2` `单细胞测序` `数理统计` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `02:10–03:17`（拉格朗日导出大模型算力黄金平衡式）
- **标题**：算力预算固定为 6ND=C，到底该买更大参数还是喂更多数据？三行拉格朗日算清！
- **说明**：把大模型测试损失写成不可约熵底板、模型容量误差和数据统计误差三项之和，在固定算力预算 6ND=C 下构造拉格朗日函数求偏导，两边同乘 N 与 D 瞬间化出黄金平衡式：α 倍模型误差严格等于 β 倍数据误差。在双对数等高线上，这一平衡恰好对应固定算力斜线与最低损失等高线的唯一切点。完整推导见主页 S4E06。

### 切片 2 · `05:43–07:02`（70B 龙猫如何同算力胜过 280B Gopher？）
- **标题**：同等算力下，为什么 700 亿参数的龙猫比 2800 亿巨兽更强，推理还便宜四倍？
- **说明**：2020 年 Kaplan 论文因为学习率衰减周期未对齐且扣掉词嵌入参数，让行业一度猛堆参数却吝啬训练词元；2022 年 DeepMind 用四百多个模型重新校准，得出参数与词元同步等比缩放（约每参数 20 词元）。同等算力正面对决中，Chinchilla 70B 喂进 1.4 万亿词元，MMLU 从 Gopher 280B 的 60.0% 提升到 67.5%，且推理开销只有四分之一。完整正片见主页 S4E06。

### 切片 3 · `10:26–11:40`（亿级单细胞模型为何早早撞上平台期？）
- **标题**：同样把数据放大一百倍，为什么单细胞基础模型不像文本大模型那样一路下降？
- **说明**：回到损失三项公式，生统视角一眼能看出两大瓶颈：一是单细胞测序存在捕获脱落与泊松散粒噪声，大幅抬高了不可约底板 E；二是常规外周血与常见组织细胞高度重复，有效多样性迅速饱和。仿真对照显示，把细胞从一百万扩到一亿，高噪高冗余模式下损失仅微降 5.0%，而加深测序并引入跨组织扰动多样性后降幅达到 21.4%。完整正片见主页 S4E06。
