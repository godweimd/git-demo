# 视频简介与发布文案 · S3E04

- **对应成片**：`S3E04_生存分析与右删失_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 13:09 / 788.88s · 154.46 MB · 内嵌 12 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：失访的人为什么不能删？从二战轰炸机弹孔，零跳步讲透生存分析与 Cox 模型
- **备选标题 1**：生存分析全推导：右删失、Kaplan-Meier 乘积极限、Cox 偏似然与抗癌临床 KEYNOTE-024
- **备选标题 2**：不知道基准风险 h0(t) 怎么估回归系数？揭秘 Cox 偏似然的 Softmax 消元魔术
- **副标题**：钟形之外 S3E04 · 生存分析：右删失、Kaplan-Meier 与 Cox 比例风险模型
- **抖音标题**：失访的人为什么不能删？从二战弹孔零跳步讲透生存分析与Cox

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

1943 年，二战统计学家亚伯拉罕·沃德看了一眼盟军返航轰炸机的弹孔分布，立刻拦下了给机翼加装装甲的方案：引擎没有弹孔，不是因为它刀枪不入，而是被打中引擎的飞机根本没能飞回来。在医学临床随访里，我们每天都在面对同一类“观测不完整”的难题——中途失访或试验截止时依然健在的患者，叫做右删失（Right Censoring）。这一集和小 σ 从 1943 年沃德的幸存者洞察出发，用 2,000 人队列模拟量化直接删除失访者或将其当成全程存活会造成多大的偏误；再从生存函数与瞬时风险率出发，零跳步推完 1958 年 Kaplan-Meier 乘积极限估计、10 人队列手算与 Greenwood 置信带，以及 1972 年大卫·考克斯的比例风险模型与偏似然消元；最后延伸到用户留存、万卡 GPU 寿命、大模型 `<EOS>` 终止风险、DeepSurv 神经网络，以及改写肺癌免疫治疗史的 KEYNOTE-024 试验与非比例风险破局工具 RMST。

**本集内容**
- **历史故事**：1943 年 Abraham Wald 在哥伦比亚大学统计研究组（SRG）识破返航轰炸机弹孔里的幸存者偏差；1958 年 Edward Kaplan 与 Paul Meier 经 John Tukey 撮合合著非参数乘积极限论文；1972 年 Sir David Cox 提出半参数比例风险模型与偏似然。
- **核心推导**：通过 2,000 人模拟证明直接删去右删失者会让真实 18.0 个月的中位生存期暴跌至 7.9 个月，而当作全程存活会把 24 个月生存率从 39.7% 虚高至 51.0%，唯有 Kaplan-Meier（17.6 个月 / 39.0%）紧贴真值；一行微积分推导 $h(t)=f(t)/S(t)=-\frac{d}{dt}\ln S(t) \implies S(t)=\exp(-H(t))$；用条件概率链式法则与完整似然导出生存阶梯 $\hat{S}(t)=\prod_{t_j\le t}(1-d_j/n_j)$，配合 10 人手算与 Greenwood 置信带演练；拆解 Cox 模型 $h(t\mid x)=h_0(t)\exp(\beta^\top x)$ 与风险比 HR 误区（HR=0.50 是瞬时风险减半，非寿命必然翻倍），并完整展示事件时刻分子分母消去未知 $h_0(t_j)$ 得到风险集 Softmax 偏似然的绝杀推导及 1,000 人牛顿法拟合验证。
- **AI 与大模型映射**：统一解读互联网用户留存、万卡集群 GPU 故障寿命（健康机器即右删失）、大语言模型自回归生成 `<EOS>` 的离散时间风险函数 $h(t)=P(\text{EOS}_t\mid L\ge t)$（对比简答中位 24 tokens 与深度推理 CoT 中位 51 tokens），以及 DeepSurv / 多模态肿瘤病理模型用神经网络 $f_\theta(x)$ 端到端优化 Cox 负对数偏似然。
- **生物医药场景**：还原 2016 NEJM / 2021 JCO 里程碑试验 KEYNOTE-024（305 例 PD-L1≥50% 转移性非小细胞肺癌患者：帕博利珠单抗 154 例 vs 含铂化疗 151 例），解读主终点 PFS（10.3 vs 6.0 月，HR=0.50）与五年总生存 OS（26.3 vs 13.4 月，HR=0.62，5 年 OS 率 31.9% vs 16.3%，化疗组有效交叉率 66.0%）；并展示免疫疗法曲线交叉时如何用 $\ln(-\ln S(t))$ 双对数图与残差检验诊断比例风险违背，以及用限制性平均生存时间 RMST（曲线下面积，教学模拟净增 +4.7 个月）稳健量化临床获益。

关键公式：
$$\hat{S}(t) = \prod_{t_j \le t}\left(1 - \frac{d_j}{n_j}\right), \qquad h(t \mid x) = h_0(t)\exp(\beta^\top x), \qquad L_p(\beta) = \prod_{j=1}^k \frac{e^{\beta^\top x_{(j)}}}{\sum_{l \in R(t_j)} e^{\beta^\top x_l}}$$

**章节时间戳**
00:00 弹孔、幸存者与右删失
01:07 失访的人为什么不能删？
02:19 生存函数与瞬时风险率
03:26 Kaplan-Meier 乘积极限推导
04:37 手算演练：10 人队列画阶梯
06:01 Cox 比例风险模型
07:17 偏似然消元与 Softmax
08:27 AI 与大模型里的生存分析
09:44 抗癌实战：KEYNOTE-024
11:06 交叉曲线诊断与 RMST
12:15 一张蓝图，三个世界
12:53 结语

**参考资料**
- M. Mangel & F. J. Samaniego (1984), *Abraham Wald's Work on Aircraft Survivability*, Journal of the American Statistical Association, 79(386), 259–267. https://doi.org/10.1080/01621459.1984.10478038
- E. L. Kaplan & P. Meier (1958), *Nonparametric Estimation from Incomplete Observations*, Journal of the American Statistical Association, 53(282), 457–481. https://doi.org/10.1080/01621459.1958.10501452
- D. R. Cox (1972), *Regression Models and Life-Tables*, Journal of the Royal Statistical Society: Series B, 34(2), 187–220. https://doi.org/10.1111/j.2517-6161.1972.tb00899.x
- M. Reck et al. (2016), *Pembrolizumab versus Chemotherapy for PD-L1–Positive Non–Small-Cell Lung Cancer* (KEYNOTE-024), New England Journal of Medicine, 375, 1823–1833. https://doi.org/10.1056/NEJMoa1606774
- M. Reck et al. (2021), *Five-Year Outcomes With Pembrolizumab Versus Chemotherapy for Metastatic Non-Small-Cell Lung Cancer With PD-L1 Tumor Proportion Score ≥ 50%* (KEYNOTE-024), Journal of Clinical Oncology, 39(21), 2339–2349. https://doi.org/10.1200/JCO.21.00174

**数据与素材声明**
- 论文报告值：KEYNOTE-024 总样本量（`305` 例：帕博利珠单抗 `154` 例 vs 含铂化疗 `151` 例）、主终点 PFS 中位期（`10.3` vs `6.0` 个月，`HR = 0.50`，95% CI `0.37–0.68`，`P < 0.001`）取自 Reck 等（2016, *NEJM*）；五年随访 OS 中位期（`26.3` vs `13.4` 个月，`HR = 0.62`，95% CI `0.48–0.81`）、5 年 OS 率（`31.9%` vs `16.3%`）及化疗组有效交叉率（`66.0%`）取自 Reck 等（2021, *JCO*）。片中 KEYNOTE-024 生存曲线为锚定上述论文已发表关键节点的教学重建示意图，非原始患者级逐例数据。
- 教学示意模拟：10 人随访泳道图与 KM 手算队列（KM 中位 `18.0` 月 vs 删失错解 `12.0` 月）、2,000 人删失偏误队列模拟（种子 `20260401`，真实 `18.0` 月 / `39.7%` vs 删失访 `7.9` 月 vs 当存活 `51.0%` vs KM `17.6` 月 / `39.0%`）、1,000 人 Cox 偏似然牛顿法拟合（种子 `20260402`，634 起事件，估计 `HR = 0.472`，95% CI `0.40–0.55` 覆盖真值 `0.50`）、大模型 `<EOS>` 离散风险曲线（简答 `24` vs CoT `51` tokens）以及非比例风险交叉曲线与 RMST 教学模拟（20.0 月交叉，5 年 RMST `31.2` vs `26.5` 月，净增 `+4.7` 月）均由 `sim_check.py` 确定性生成。
- 历史肖像许可声明（均经裁切、暖银单色调与柔和椭圆羽化处理）：
  - 亚伯拉罕·沃德（Abraham Wald）肖像：摄于 Oberwolfach 数学研究所照片库，摄影师 Konrad Jacobs，引自 Wikimedia Commons（[File:Abraham Wald.jpg](https://commons.wikimedia.org/wiki/File:Abraham_Wald.jpg)，CC BY-SA 2.0 DE）。
  - 大卫·考克斯（Sir David R. Cox）肖像：1980 年由 General Motors Cancer Research Foundation 捐赠、美国国家癌症研究所（NCI / NIH）发布，引自 Wikimedia Commons（[File:Nci-vol-8182-300 david cox.jpg](https://commons.wikimedia.org/wiki/File:Nci-vol-8182-300_david_cox.jpg)，Public Domain 公有领域）。
- 二战轰炸机弹孔矢量图、Kaplan-Meier 阶梯徽章、全部数学公式排版、曲线图表与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第三季《检验、因果与生命科学》第 4 集，系统构建时间-事件数据的非参数与半参数统计推断框架。
- 相邻集数：前序已完成 S3E02《多重检验灾难与 FDR（假发现率）》｜下一集预告：S3E05《Bootstrap 与置换检验：用数据自己给自己估误差》

没有走完的故事，不是无效的数据；生存分析教会我们，在时间尚未落幕时，依然诚实地丈量生命。这里是钟形之外，和小 σ 一起，我们下一集见。

---

## B 站投稿简介

1943 年，二战统计学家沃德看着返航轰炸机密布弹孔的机翼，却要求把装甲加在几乎无伤的引擎上——因为打中引擎的飞机根本没能飞回来。在医学临床随访里，中途失访或试验截止时依然健在的患者，叫做右删失（Right Censoring），同样绝不能直接删除。这一集和小 σ 用 2,000 人模拟拆穿删失误区，零跳步推导 Kaplan-Meier 乘积极限估计、10 人手算与 Greenwood 置信带，再完整展示 Cox 比例风险模型与偏似然消去未知基准风险的 Softmax 魔术，最后走进用户留存、万卡 GPU 寿命、大模型 EOS 终止风险、KEYNOTE-024 肿瘤免疫五年总生存数据，以及交叉曲线诊断与 RMST。

本集内容
- 从 1943 沃德轰炸机弹孔、1958 Kaplan-Meier 到 1972 David Cox，梳理生存分析三大基石。
- 用 2,000 人模拟证明直接删掉失访者会让中位期从 18.0 月暴跌至 7.9 月，推导出 S(t)=exp(-H(t)) 与 KM 乘积极限公式。
- 拆解 Cox 半参数方程与 HR 常见误区，零跳步演示偏似然消去 h0(tj) 得到风险集 Softmax 的全过程。
- 映射用户留存、GPU 故障预测、LLM 结束符风险 h(t) 与 DeepSurv；实战解读 KEYNOTE-024（PFS HR=0.50、5 年 OS 31.9% vs 16.3%）及非比例风险下的 RMST。

章节时间戳

参考资料
- Mangel & Samaniego (1984), Abraham Wald's Work on Aircraft Survivability https://doi.org/10.1080/01621459.1984.10478038
- Kaplan & Meier (1958), Nonparametric Estimation from Incomplete Observations https://doi.org/10.1080/01621459.1958.10501452
- Cox (1972), Regression Models and Life-Tables https://doi.org/10.1111/j.2517-6161.1972.tb00899.x
- Reck et al. (2016), KEYNOTE-024, NEJM https://doi.org/10.1056/NEJMoa1606774
- Reck et al. (2021), KEYNOTE-024 5-Year OS, JCO https://doi.org/10.1200/JCO.21.00174

数据与素材声明
KEYNOTE-024 样本量（305 例）、PFS（10.3 vs 6.0 月，HR=0.50）与 5 年 OS（26.3 vs 13.4 月，31.9% vs 16.3%，HR=0.62，交叉率 66.0%）取自 Reck 等（NEJM 2016 / JCO 2021），片中曲线为基于论文关键节点的教学重建示意；其余 10 人/2,000 人/1,000 人模拟、LLM EOS 曲线及 RMST 交叉曲线均为教学数值模拟。沃德肖像源自 Wikimedia Commons（Konrad Jacobs, CC BY-SA 2.0 DE），考克斯肖像源自 NCI 公有领域；其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Why Can't We Drop Lost-to-Follow-Up Patients? Survival Analysis, Kaplan–Meier & Cox Partial Likelihood Explained
- **Alt 1**: From Abraham Wald's Bomber Bullet Holes to Kaplan–Meier, Cox Partial Likelihood & KEYNOTE-024 Oncology Curves
- **Alt 2**: How Cox Estimates Hazard Ratios Without Knowing the Baseline Hazard h0(t) — The Softmax Magic of Survival Analysis

**Description**

In 1943, Abraham Wald examined bullet-hole maps of returning Allied bombers and stopped engineers from armoring the bullet-riddled wings: the engines looked clean only because planes hit there never made it home. Clinical trials face the exact mirror image every day—patients who move away or are still alive when a study ends are right-censored, not useless data to be discarded. In this episode of BeyondTheBell, Little σ and I use a 2,000-patient simulation to prove why dropping censored subjects or treating them as alive both fail badly, derive the hazard-survival identity and Kaplan–Meier product-limit estimator without skipping steps, unpack Cox's 1972 proportional hazards model and the partial-likelihood cancellation of h0(t) (revealing a risk-set Softmax!), and connect the same math to GPU fleet lifetimes, LLM `<EOS>` stopping hazards, DeepSurv, the landmark KEYNOTE-024 lung cancer immunotherapy trial, and RMST when curves cross.

**In this episode**
- **History**: Abraham Wald's 1943 Columbia SRG survivability analysis; Edward Kaplan & Paul Meier's 1958 *JASA* joint paper brought together by John Tukey; Sir David Cox's 1972 *JRSSB* proportional hazards revolution.
- **Core Derivation**: 2,000-patient censoring bias simulation (true median `18.0m` / `S(24)=39.7%` vs. dropping censored `7.9m`, treating as alive `51.0%`, and KM `17.6m` / `39.0%`); calculus link `h(t) = f(t)/S(t) = -d/dt ln S(t)` → `S(t) = exp(-H(t))`; Kaplan–Meier chain rule, NPMLE check, 10-patient hand walkthrough (`median 18m`) with Greenwood 95% confidence bands; Cox semi-parametric decomposition `h(t|x) = h0(t) exp(β^T x)`, the HR misconception (`HR = 0.50` halves instantaneous hazard, not necessarily doubling median survival), and zero-skip cancellation of `h0(t_j)` in the Cox partial likelihood with a 1,000-patient Newton–Raphson fit (`HR_hat = 0.472`, 95% CI `0.40–0.55` covering true `0.50`).
- **AI & Engineering**: User retention & GPU cluster lifetimes (healthy running GPUs are right-censored), autoregressive LLM `<EOS>` probability as discrete-time hazard `h(t) = P(EOS_t | L >= t)` (concise median `24` vs. CoT `51` tokens), and DeepSurv / multimodal pathology models minimizing negative Cox log partial likelihood end-to-end.
- **Biostatistics**: Landmark phase III trial KEYNOTE-024 (Reck et al., *NEJM* 2016 & *JCO* 2021; `N = 305` PD-L1≥50% NSCLC: `154` pembrolizumab vs. `151` chemo; median PFS `10.3` vs. `6.0m`, `HR = 0.50`; 5-year median OS `26.3` vs. `13.4m`, `HR = 0.62`, 5-year OS `31.9%` vs. `16.3%` despite `66.0%` effective crossover); plus diagnosing crossing curves with `ln(-ln S(t))` plots and quantifying benefit via Restricted Mean Survival Time (`RMST`, `+4.7m` gain over 5 years).

Key equations:
S_hat(t) = prod_{t_j <= t} (1 - d_j / n_j),   h(t | x) = h0(t) exp(β^T x),   L_p(β) = prod_j exp(β^T x_(j)) / sum_{l in R(t_j)} exp(β^T x_l)

**Chapters**
00:00 Bullet Holes, Survivors & Right Censoring
01:07 Why You Can't Drop Censored Patients
02:19 Survival Function & Instantaneous Hazard
03:26 Deriving the Kaplan–Meier Estimator
04:37 10-Patient Hand Walkthrough & Greenwood CI
06:01 The Cox Proportional Hazards Model
07:17 Partial Likelihood Cancellation & Softmax
08:27 Survival Analysis in AI, GPUs & LLMs
09:44 Oncology in Action: KEYNOTE-024
11:06 Crossing Curves, PH Diagnostics & RMST
12:15 One Blueprint, Three Worlds
12:53 Outro

**References**
- M. Mangel & F. J. Samaniego (1984), *JASA*, 79(386), 259–267. https://doi.org/10.1080/01621459.1984.10478038
- E. L. Kaplan & P. Meier (1958), *JASA*, 53(282), 457–481. https://doi.org/10.1080/01621459.1958.10501452
- D. R. Cox (1972), *JRSSB*, 34(2), 187–220. https://doi.org/10.1111/j.2517-6161.1972.tb00899.x
- M. Reck et al. (2016), *NEJM*, 375, 1823–1833. https://doi.org/10.1056/NEJMoa1606774
- M. Reck et al. (2021), *JCO*, 39(21), 2339–2349. https://doi.org/10.1200/JCO.21.00174

**Data & Media Credits**
- Published clinical outcomes: KEYNOTE-024 enrollment (`305`: `154` pembrolizumab vs. `151` chemo), PFS (`10.3` vs. `6.0m`, `HR = 0.50`), and 5-year OS (`26.3` vs. `13.4m`, `HR = 0.62`, 5-year OS `31.9%` vs. `16.3%`, `66.0%` crossover) are from Reck et al. (*NEJM* 2016; *JCO* 2021). The displayed KEYNOTE-024 curves are pedagogical step reconstructions anchored to those published milestones, not individual patient-level data.
- Pedagogical simulations: The 10-patient walkthrough, 2,000-patient censoring bias simulation (`seed 20260401`), 1,000-patient Cox partial-likelihood fit (`seed 20260402`), LLM `<EOS>` discrete hazard curves, and non-PH crossing/RMST curves are deterministic Python/NumPy simulations (`sim_check.py`).
- Archival portraits via Wikimedia Commons (cropped and warm-monochrome graded for the dark stage):
  - Abraham Wald (Oberwolfach Photo Collection, photo by Konrad Jacobs, CC BY-SA 2.0 DE): https://commons.wikimedia.org/wiki/File:Abraham_Wald.jpg
  - Sir David R. Cox (1980, National Cancer Institute / NIH, Public Domain): https://commons.wikimedia.org/wiki/File:Nci-vol-8182-300_david_cox.jpg
- All vector schematics, math typesetting, and Little σ animations are procedurally rendered with `cinekit`.

**Series**
- Season 3 (*Testing, Causality & Life Sciences*), Episode 4.
- Previous completed: S3E02 — Multiple Testing & FDR | Next: S3E05 — Bootstrap & Permutation Tests

---

## 四、标签（10 个）

`生存分析` `Kaplan-Meier` `Cox模型` `右删失` `生物统计学` `数理统计` `临床试验` `风险比HR` `RMST` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `01:07–02:19`（失访的人为什么绝对不能删？）
- **标题**：做临床随访，中途失访的患者直接删掉行不行？2,000 人模拟结果惊人！
- **说明**：真实中位生存期明明是 18 个月，如果图省事把中途失访和研究截止仍健在的右删失患者全部删掉，剩下的全是早期出事的人，中位期直接暴跌到 7.9 个月；反过来当成全程存活，24 个月生存率又会从 39.7% 虚高到 51.0%。Kaplan-Meier 的精髓只有一句：失访前留在分母，失访后悄然退出。完整推导见主页 S3E04。

### 切片 2 · `07:17–08:27`（Cox 偏似然绝杀：不知 h0(t) 怎么估 β？）
- **标题**：不知道基准风险长什么样，1972 年 Cox 凭什么精准解出风险比？原来是 Softmax！
- **说明**：Cox 比例风险模型 h(t|x)=h0(t)exp(β^T x) 里藏着一个完全未知的任意时间函数 h0(t)。考克斯只盯住真实发生事件的瞬间写出条件概率，分子分母里的 h0(tj) 严丝合缝全被消元，剩下的偏似然竟然恰好是在风险集上做 Softmax 交叉熵！完整推导见主页 S3E04。

### 切片 3 · `09:44–11:06`（抗癌临床金标准：看懂 KEYNOTE-024 的 PFS、OS 与 HR）
- **标题**：抗癌新药论文里的 PFS、OS 和 HR=0.50 到底怎么看？一分钟读懂 KEYNOTE-024！
- **说明**：在改写肺癌免疫治疗史的 KEYNOTE-024 三期试验中，305 例患者随机对比帕博利珠单抗与含铂化疗：无进展生存期 PFS 风险比 HR=0.50（瞬时进展风险减半），五年总生存率更是达到 31.9% 对比 16.3%。记住高频避坑：HR=0.50 是瞬时风险减半，并不总等于中位寿命翻倍。完整正片见主页 S3E04。
