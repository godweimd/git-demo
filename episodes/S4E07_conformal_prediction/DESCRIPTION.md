# 视频简介与发布文案 · S4E07

- **对应成片**：`S4E07_给AI加上我不知道_共形预测_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 12:48 / 767.83s · 171.3 MB · 内嵌 12 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：给 AI 加上一句严谨的“我不知道”：四行证明共形预测，治好大模型幻觉与高风险误诊
- **备选标题 1**：不靠高斯分布、不等大样本：零跳步讲透共形预测（Conformal Prediction）与大模型/医疗护栏
- **备选标题 2**：为何 AI 错得离谱却 99% 自信？从可交换性四行秩证明，到 GPT-4 事实护栏与前列腺病理分诊
- **副标题**：钟形之外 S4E07 · 共形预测（Conformal Prediction）· 全系列 27 集终章
- **抖音标题**：给AI加上“我不知道”：四行证明共形预测治幻觉与误诊

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

大模型一本正经地编造不存在的论文引文，影像模型把模糊肿瘤标成“99.2% 良性”——当代人工智能最隐蔽的风险，是模型明明答错了却表现得极度自信。这是因为现代深度网络的 Softmax 输出并不等于经过校准的真实概率。作为《钟形之外》第四季第七集，也是四季 27 集的全系列大结局，这一集和小 σ 从现代神经网络的过度自信现象出发，回溯 1931 年 de Finetti 的可交换性、柯尔莫哥洛夫的算法随机性与 1998 年沃夫克（Vladimir Vovk）团队创立的共形预测；不靠正态分布假设，也不等样本趋近无穷，仅用四行排列计数零跳步证明有限样本上下双边覆盖定理；再拆解让集合大小会说话的 APS 与 CQR、面对分布漂移时的加权共形与在线 ACI 自救机制；最后落地到 GPT-4 共形事实性控幻觉、瑞典 STHLM3 万例前列腺病理切片临床分诊以及极端不平衡的新药毒理 Mondrian 筛选，并共同回望四季 27 集从 1689 伯努利黑罐到 2024 共形预测的完整旅程。

**本集内容**
- **历史故事与核心问题**：通过 4,000 样本深度网络校准仿真还原 Softmax 过度自信（最高置信箱自报 `96.4%`、实测仅 `75.5%`，`ECE = 0.212`）；梳理从 1931 de Finetti 可交换性、1960s 柯尔莫哥洛夫算法随机性，到 1998 年 Gammerman–Vovk–Vapnik 创立共形预测及 2002 年切分共形预测的思想脉络。
- **核心推导**：明确共形预测的唯一前提——可交换性（高斯 $\subset$ 参数族 $\subset$ i.i.d. $\subset$ 可交换性）；用 $n=19, \alpha=0.10$ 具体手算第 $k=18$ 位门槛 $\hat{q}=0.480$；零跳步完成四行排列秩均匀分布证明，锁死有限样本双边覆盖界 $1-\alpha \le \mathbb{P}(Y_{n+1}\in C(X_{n+1})) < 1-\alpha+\frac{1}{n+1}$（连续无打平），并在 20,000 次非高斯重尾混合仿真中实测覆盖 `90.05%` 精准落入 `[90.0%, 90.5%)`；进而展示自适应预测集 APS、异方差回归 CQR（高噪区覆盖由 `76.0%` 提升至 `89.0%`），以及应对分布漂移的加权共形预测（`84.8% → 89.4%`）与在线反馈 ACI（`62.5% → 83.8%`）。
- **AI 与大模型映射**：解读 Quach 等（ICLR 2024）共形语言建模与 Mohri & Hashimoto（ICML 2024）共形事实性框架——将长文本拆解为原子事实陈述并按校准阈值剪枝或主动拒答，在 GPT-4 闭卷基准上将 FActScore 事实率由约 `30%` 提至 `80%`、NaturalQuestions 由 `78%` 提至 `93%`、MATH 由 `75%` 提至 `95%`。
- **生物医药场景与全系列收官**：还原 Olsson 等（*Nature Communications* 2022）STHLM3 前列腺穿刺病理研究（`7,788` 训练校准 / `3,059` 测试），同中心 `794` 例切片中将 `22%`（`175` 例）模糊切片亮黄灯移交人类病理医生，使自动放行病例误诊从 `14` 例（约 `2%`）暴降至 `1` 例（约 `0.1%`，降错 `14×`）；并以 `95%` 安全 vs `5%` 有毒的 4,000 分子毒理筛选仿真对比全局共形（有毒覆盖崩至 `36.0%`）与 Mondrian 分类独立校准（有毒覆盖锁死 `92.5%`，精准三向分流湿实验）；最终呈现《钟形之外》四季 27 集完整知识星图。

关键公式：
$$C(X_{n+1}) = \{ y : s(X_{n+1}, y) \le \hat{q} \}, \qquad 1 - \alpha \;\le\; \mathbb{P}\big(Y_{n+1} \in C(X_{n+1})\big) \;<\; 1 - \alpha + \frac{1}{n+1}$$

**章节时间戳**
00:00 99% 自信为何频频翻车？
01:07 唯一假设：可交换性
02:01 切分校准与非一致性分数
03:16 零跳步证明：有限样本覆盖定理
04:28 让集合大小会说话：APS 与 CQR
05:48 魔法的边界：条件覆盖与分布漂移
06:54 治大模型幻觉：共形事实性与拒答
08:04 医疗影像分诊：移交人类医生
09:20 药物毒性筛选：Mondrian 护栏
10:37 共形预测全图景：诚实边界
11:13 钟形之外 · 四季 27 集全图景
12:25 终章结语

**参考资料**
- A. Gammerman, V. Vovk & V. Vapnik (1998), *Learning by Transduction*, UAI 1998. https://arxiv.org/abs/1301.7375
- H. Papadopoulos, K. Proedrou, V. Vovk & A. Gammerman (2002), *Inductive Confidence Machines for Regression*, ECML 2002. https://doi.org/10.1007/3-540-36755-1_29
- V. Vovk, A. Gammerman & G. Shafer (2005), *Algorithmic Learning in a Random World*, Springer. https://doi.org/10.1007/b106715
- C. Guo, G. Pleiss, Y. Sun & K. Q. Weinberger (2017), *On Calibration of Modern Neural Networks*, ICML 2017. https://arxiv.org/abs/1706.04599
- Y. Romano, E. Patterson & E. J. Candès (2019), *Conformalized Quantile Regression*, NeurIPS 2019. https://arxiv.org/abs/1905.03222
- R. J. Tibshirani, R. Foygel Barber, E. J. Candès & A. Ramdas (2019), *Conformal Prediction Under Covariate Shift*, NeurIPS 2019. https://arxiv.org/abs/1904.06019
- Y. Romano, M. Sesia & E. J. Candès (2020), *Classification with Valid and Adaptive Coverage*, NeurIPS 2020. https://arxiv.org/abs/2006.02544
- I. Gibbs & E. J. Candès (2021), *Adaptive Conformal Inference Under Distribution Shift*, NeurIPS 2021. https://arxiv.org/abs/2106.00170
- A. N. Angelopoulos & S. Bates (2023), *Conformal Prediction: A Gentle Introduction*, Foundations and Trends in Machine Learning, 16(4), 494–591. https://arxiv.org/abs/2107.07511
- V. Quach, A. Fisch, T. Schuster, A. Yala, J. H. Sohn, T. S. Jaakkola & R. Barzilay (2024), *Conformal Language Modeling*, ICLR 2024. https://arxiv.org/abs/2306.10193
- C. Mohri & T. Hashimoto (2024), *Language Models with Conformal Factuality Guarantees*, ICML 2024. https://arxiv.org/abs/2402.10978
- H. Olsson, K. Kartasalo, N. Mulliqi, M. Eklund et al. (2022), *Estimating diagnostic uncertainty in artificial intelligence assisted pathology using conformal prediction*, Nature Communications, 13, 7761. https://doi.org/10.1038/s41467-022-34945-8
- U. Norinder, L. Carlsson, S. Boyer & M. Eklund (2014), *Introducing Conformal Prediction in Predictive Modeling*, Journal of Chemical Information and Modeling, 54(6), 1596–1603. https://doi.org/10.1021/ci5001168
- J. Alvarsson, S. Arvidsson McShane, U. Norinder & O. Spjuth (2021), *Predicting With Confidence: Using Conformal Prediction in Drug Discovery*, Journal of Pharmaceutical Sciences, 110(1), 42–49. https://doi.org/10.1016/j.xphs.2020.09.055

**数据与素材声明**
- 论文报告值：GPT-4 共形事实性评估结果（FActScore `~30% → ~80%`、NaturalQuestions `~78% → ~93%`、MATH `~75% → ~95%`）取自 Mohri & Hashimoto（ICML 2024）；STHLM3 前列腺穿刺病理研究队列规模（`7,788` 训练校准切片 / `1,192` 名男性，`3,059` 测试切片 / `676` 名男性）与内部测试误诊结果（`794` 例切片中传统点预测 `14` 例误诊约 `2%` vs 共形分诊标记 `175` 例约 `22%` 交由病理医生后自动放行误诊降至 `1 / 794` 约 `0.1%`）取自 Olsson 等（*Nature Communications* 2022）。
- 教学示意模拟：深度网络过度自信校准图（4,000 样本，种子 `20264701`，`ECE = 0.2123`，最高置信箱 `96.4% → 75.5%`）、$n=19$ 切分校准分数谱（种子 `20264702`，$\hat{q}=0.480$）、20,000 次非高斯重尾（Student-$t_{2.5}$ + 对数正态）覆盖验证（种子 `20264703`，实测 `90.05%`）、APS 皮肤病变分类示意与 CQR 异方差回归（种子 `20264704`，固定宽度高噪 `76.0%` vs CQR `89.0%`）、协变量漂移加权 CP 与在线 ACI 轨迹（种子 `20264705`），以及 4,000 分子 95/5 不平衡药物毒性 Mondrian 仿真（种子 `20264706`，全局有毒覆盖 `36.0%` vs Mondrian `92.5%`）均由 `sim_check.py` 确定性生成。
- 历史肖像许可声明：安德烈·柯尔莫哥洛夫（Andrey N. Kolmogorov）肖像摄于 1973 年，摄影师 Konrad Jacobs，源自 Oberwolfach 数学研究所照片库（MFO），引自 Wikimedia Commons（[File:Andrej Nikolajewitsch Kolmogorov.jpg](https://commons.wikimedia.org/wiki/File:Andrej_Nikolajewitsch_Kolmogorov.jpg)，CC BY-SA 2.0 DE），片中经裁切、暖银单色调与柔和椭圆羽化处理。
- 共形预测集发光徽章、全部数学公式排版、曲线图表、四季 27 集星图与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第四季《高维宇宙与基础模型》第 7 集 · **《钟形之外》全系列 27 集大结局**。
- 前序回顾：S4E06《大模型的 Scaling Laws：算力、数据与幂律》｜全系列合集：第一季《随机世界的基石》→ 第二季《信息、似然与推断》→ 第三季《检验、因果与生命科学》→ 第四季《高维宇宙与基础模型》。

真正的智能，不是永远给出唯一答案，而是在钟形之外，依然诚实地丈量未知的边界。27 集旅程圆满落幕，这里是钟形之外，和小 σ 一起，江湖再见！

---

## B 站投稿简介

大模型一本正经地编造引文，医学 AI 把模糊肿瘤标成“99.2% 良性”——当代 AI 最隐蔽的风险，是答错时依然极度自信。作为《钟形之外》第四季第 7 集暨全系列 27 集大结局，这一集和小 σ 不靠高斯正态假设、也不等大样本渐近，仅用四行排列计数零跳步证明共形预测（Conformal Prediction）有限样本覆盖定理，拆解 APS / CQR、加权共形与在线 ACI，并落地 GPT-4 共形事实性控幻觉、Nature Comms 万例前列腺病理分诊与新药毒理 Mondrian 筛选。

本集内容
- 还原现代深度网络 Softmax 过度自信（自报 96.4% 实测仅 75.5%），梳理 de Finetti、柯尔莫哥洛夫到 1998 沃夫克团队的思想脉络。
- 仅凭可交换性一条前提，用 n=19 手算切分校准门槛，四行排列计数零跳步证明有限样本双边覆盖界，并用 20,000 次重尾非高斯仿真验证实测 90.05%。
- 拆解自适应预测集 APS 与异方差回归 CQR（高噪区覆盖 76.0%→89.0%），以及对抗分布漂移的加权共形预测与在线 ACI 反馈。
- 落地 GPT-4 共形事实性（ICML 2024：FActScore 30%→80%，MATH 75%→95%）、STHLM3 前列腺病理分诊（误诊 14→1 例降错 14×）与不平衡毒理 Mondrian 护栏（有毒覆盖 36.0%→92.5%），并回望四季 27 集完整星图。

章节时间戳

参考资料
- Gammerman, Vovk & Vapnik (1998), UAI https://arxiv.org/abs/1301.7375
- Vovk, Gammerman & Shafer (2005), Algorithmic Learning in a Random World https://doi.org/10.1007/b106715
- Romano, Patterson & Candès (2019), CQR, NeurIPS https://arxiv.org/abs/1905.03222
- Tibshirani et al. (2019), Weighted CP, NeurIPS https://arxiv.org/abs/1904.06019
- Gibbs & Candès (2021), ACI, NeurIPS https://arxiv.org/abs/2106.00170
- Quach et al. (2024), Conformal Language Modeling, ICLR https://arxiv.org/abs/2306.10193
- Mohri & Hashimoto (2024), Conformal Factuality, ICML https://arxiv.org/abs/2402.10978
- Olsson et al. (2022), Nature Communications https://doi.org/10.1038/s41467-022-34945-8
- Norinder et al. (2014), JCIM https://doi.org/10.1021/ci5001168

数据与素材声明
GPT-4 事实性指标取自 Mohri & Hashimoto (ICML 2024)；STHLM3 前列腺病理队列（7,788 训练 / 3,059 测试，794 例内部测试误诊 14→1 例、22% 交由医生）取自 Olsson 等 (Nature Communications 2022)；其余校准图、20,000 次非高斯验证、CQR、漂移及 4,000 分子毒理 Mondrian 对比均为教学数值模拟。柯尔莫哥洛夫肖像源自 Wikimedia Commons（Konrad Jacobs / MFO, CC BY-SA 2.0 DE）；其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Teaching AI to Say "I Don't Know": Conformal Prediction Proved in 4 Lines — From LLM Factuality to Clinical Pathology
- **Alt 1**: Distribution-Free Finite-Sample Guarantees: Zero-Skip Proof of Conformal Prediction, APS, CQR & Medical AI Triage
- **Alt 2**: Why Is 99% Softmax Confidence Wrong? Conformal Prediction Explained (BeyondTheBell 27-Episode Series Finale)

**Description**

Modern neural networks routinely output 99% confidence while being completely wrong—whether an LLM fabricates a citation or a medical classifier misses a subtle tumor. Softmax scores are not calibrated probabilities. In this 27-episode series finale of BeyondTheBell, Little σ and I trace the intellectual arc from Bruno de Finetti's exchangeability and Andrey Kolmogorov's algorithmic randomness to Vladimir Vovk's Conformal Prediction. Without assuming Gaussian bells, large-sample asymptotics, or peeking inside any black-box model, we prove the exact two-sided finite-sample coverage guarantee in four lines of elementary rank symmetry, unpack adaptive sets (APS & CQR), confront distribution shift with Weighted CP and online Adaptive Conformal Inference (ACI), and land the same math in LLM Conformal Factuality, digital prostate pathology triage, and imbalanced drug toxicity screening—before zooming out over all 4 seasons and 27 episodes.

**In this episode**
- **The Overconfidence Trap & Lineage**: 4,000-sample reliability simulation illustrating modern neural overconfidence (`96.4%` stated confidence vs. `75.5%` actual accuracy, `ECE = 0.212`, echoing Guo et al., ICML 2017); historical lineage from de Finetti (1931) and Kolmogorov (1960s) to Gammerman, Vovk & Vapnik (1998) and Split Conformal Prediction (Papadopoulos et al., 2002).
- **Zero-Skip Math Derivation**: Exchangeability hierarchy (`Gaussian ⊂ Parametric ⊂ i.i.d. ⊂ Exchangeable`); concrete `n = 19, α = 0.10` split calibration walkthrough (`k = 18, q_hat = 0.480`); four-line uniform-rank proof yielding `1 - α <= P(Y_{n+1} in C(X_{n+1})) < 1 - α + 1/(n+1)` (under continuity / no ties), verified across `20,000` heavy-tailed non-Gaussian trials (`90.05%` empirical coverage inside `[90.0%, 90.5%)`); plus APS, heteroscedastic CQR (`76.0% → 89.0%` high-noise coverage), Weighted CP (`84.8% → 89.4%`), and online ACI (`62.5% → 83.8%`).
- **LLMs & Hallucination Control**: Conformal Language Modeling (Quach et al., ICLR 2024) and Conformal Factuality (Mohri & Hashimoto, ICML 2024) decomposing generations into atomic claims and pruning below a calibrated threshold—lifting GPT-4 factual accuracy from `~30% → ~80%` on FActScore, `~78% → ~93%` on NaturalQuestions, and `~75% → ~95%` on MATH.
- **Biostatistics & Clinical Safety**: Olsson et al. (*Nature Communications*, 2022) on the STHLM3 prostate biopsy cohort (`7,788` train/cal, `3,059` test), flagging `22%` (`175 / 794`) uncertain slides for human pathologists while slashing automated cancer misdiagnoses 14-fold from `14` (`~2%`) down to `1 / 794` (`~0.1%`); plus imbalanced (`95%` safe / `5%` toxic) drug toxicity screening comparing global CP (`36.0%` toxic coverage) against class-conditional Mondrian CP (`92.5%` toxic coverage) with 3-way wet-lab routing.

Key equations:
C(X_{n+1}) = { y : s(X_{n+1}, y) <= q_hat },   1 - α <= P(Y_{n+1} in C(X_{n+1})) < 1 - α + 1/(n+1)

**Chapters**
00:00 Why 99% Confident AI Still Fails
01:07 The Only Assumption: Exchangeability
02:01 Split Calibration & Nonconformity Scores
03:16 Zero-Skip Proof: Finite-Sample Coverage
04:28 Adaptive Sets That Speak: APS & CQR
05:48 Limits of the Magic: Shift, Weighting & ACI
06:54 Taming LLM Hallucinations: Conformal Factuality
08:04 Clinical Pathology Triage: Deferring to Doctors
09:20 Drug Toxicity Screening: Mondrian Guardrails
10:37 One Blueprint: Honest Finite-Sample Math
11:13 BeyondTheBell: 4 Seasons, 27-Episode Map
12:25 Series Finale Outro

**References**
- A. Gammerman, V. Vovk & V. Vapnik (1998), UAI. https://arxiv.org/abs/1301.7375
- H. Papadopoulos et al. (2002), ECML. https://doi.org/10.1007/3-540-36755-1_29
- V. Vovk, A. Gammerman & G. Shafer (2005), *Algorithmic Learning in a Random World*, Springer. https://doi.org/10.1007/b106715
- C. Guo et al. (2017), ICML. https://arxiv.org/abs/1706.04599
- Y. Romano, E. Patterson & E. J. Candès (2019), NeurIPS. https://arxiv.org/abs/1905.03222
- R. J. Tibshirani et al. (2019), NeurIPS. https://arxiv.org/abs/1904.06019
- Y. Romano, M. Sesia & E. J. Candès (2020), NeurIPS. https://arxiv.org/abs/2006.02544
- I. Gibbs & E. J. Candès (2021), NeurIPS. https://arxiv.org/abs/2106.00170
- A. N. Angelopoulos & S. Bates (2023), *FnTML*. https://arxiv.org/abs/2107.07511
- V. Quach et al. (2024), ICLR. https://arxiv.org/abs/2306.10193
- C. Mohri & T. Hashimoto (2024), ICML. https://arxiv.org/abs/2402.10978
- H. Olsson et al. (2022), *Nature Communications*, 13, 7761. https://doi.org/10.1038/s41467-022-34945-8
- U. Norinder et al. (2014), *JCIM*, 54(6), 1596–1603. https://doi.org/10.1021/ci5001168
- J. Alvarsson et al. (2021), *J. Pharm. Sci.*, 110(1), 42–49. https://doi.org/10.1016/j.xphs.2020.09.055

**Data & Media Credits**
- Published numbers: GPT-4 conformal factuality accuracy gains (`FActScore ~30%→80%`, `NQ ~78%→93%`, `MATH ~75%→95%`) are from Mohri & Hashimoto (ICML 2024); STHLM3 prostate biopsy counts (`7,788` train/cal, `3,059` test) and internal test outcomes (`14` errors / `~2%` vs. `1 / 794` / `~0.1%` with `175` / `22%` flagged) are from Olsson et al. (*Nature Communications*, 2022).
- Pedagogical simulations: The calibration diagram (`seed 20264701`), `n = 19` split toy (`seed 20264702`), `20,000`-trial non-Gaussian Monte Carlo (`seed 20264703`), CQR heteroscedastic regression (`seed 20264704`), covariate shift / ACI (`seed 20264705`), and `4,000`-molecule imbalanced Mondrian toxicity screening (`seed 20264706`) are deterministic Python/NumPy simulations (`sim_check.py`).
- Archival portrait: Andrey N. Kolmogorov (1973), photographed by Konrad Jacobs, Oberwolfach Photo Collection (MFO), via Wikimedia Commons ([File:Andrej Nikolajewitsch Kolmogorov.jpg](https://commons.wikimedia.org/wiki/File:Andrej_Nikolajewitsch_Kolmogorov.jpg), CC BY-SA 2.0 DE), cropped and warm-monochrome graded for the dark stage.
- All vector schematics, math typesetting, 27-episode constellation map, and Little σ animations are procedurally rendered with `cinekit`.

**Series**
- Season 4 (*High-Dimensional Universe & Foundation Models*), Episode 7 — **27-Episode Series Finale**.
- Previous: S4E06 — Scaling Laws of Foundation Models.

---

## 四、标签（10 个）

`共形预测` `ConformalPrediction` `不确定性量化` `大模型幻觉` `可交换性` `数理统计` `人工智能` `医疗AI` `生物统计学` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `03:16–04:28`（四行排列计数，证完有限样本分布无关定理）
- **标题**：不靠正态分布、不等样本无穷大！四行小学数数，怎么给千亿大模型锁死 90% 覆盖率？
- **说明**：共形预测不需要知道数据服从什么分布，也不管黑盒模型有多烂，只凭“可交换性”一条前提：测试点的非一致性分数在 n+1 个名次里严格均匀分布！取第 ceil((n+1)(1-α)) 小的分位数作门槛，直接数前 k 个格子，就能严丝合缝锁死 1-α ≤ P(Y∈C) < 1-α+1/(n+1)。两万次重尾非高斯实测 90.05%，完整推导见主页终章 S4E07。

### 切片 2 · `06:54–08:04`（用共形事实性治大模型幻觉）
- **标题**：大模型一本正经胡说八道怎么治？ICML 2024 用共形预测把 GPT-4 事实率从 30% 拉到 80%！
- **说明**：既然开放文本没法直接套多分类，共形事实性框架把大模型写出的长段回答拆成一条条独立原子事实，再按校准门槛删去或拒答低把握陈述——宁可少说一句，绝不胡编乱造！在 GPT-4 闭卷评测中，传记事实率从约 30% 跃升至 80%，数学推理从 75% 冲到 95%。完整原理见主页 S4E07。

### 切片 3 · `08:04–09:20`（AI 医疗分诊红绿灯：什么时候必须移交人类医生？）
- **标题**：医疗 AI 漏诊癌症怎么办？《自然·通讯》万例前列腺病理实战：教会 AI 说“我不知道”，误诊直降 14 倍！
- **说明**：在瑞典 STHLM3 万例前列腺穿刺病理研究中，引入共形预测后，AI 面对清晰切片输出单标签自动放行，面对模糊切片亮黄灯（22%）立即移交人类病理医生复核。结果同中心 794 例测试里，自动放行病例的癌症误诊从 14 例（约 2%）暴降至仅 1 例（约 0.1%），换扫描仪也只需少量切片重校准。完整正片见主页终章 S4E07。
