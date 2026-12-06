# 视频简介与发布文案 · S3E01

- **对应成片**：`S3E01_女士品茶与假设检验_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 10:22 / 622.17s · 117.74 MB · 内嵌 13 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：女士品茶与假设检验：从八杯奶茶，到 AI 实验与 FDA 新药审批的生死红线
- **备选标题 1**：费雪 vs 奈曼-皮尔逊百年之争：p 值到底是什么？为何偷看 A/B 测试数据会让假阳性暴涨到 37.8%？
- **备选标题 2**：零跳步证明奈曼-皮尔逊引理与样本量公式：一集讲透假设检验、序贯边界与 III 期临床 RCT
- **副标题**：钟形之外 S3E01 · 假设检验与女士品茶

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

1920 年代初英国罗桑斯特德实验站的午茶桌上，藻类学家缪丽尔·布里斯托尔声称自己能尝出奶茶是先倒奶还是先倒茶，罗纳德·费雪当场设计出八杯盲测实验，现代假设检验由此启程。然而几年之后，耶日·奈曼与埃贡·皮尔逊提出针锋相对的决策理论，与费雪展开了持续半个世纪的论战。这一集和小 σ 从八杯奶茶的 70 种组合出发，澄清科学界对 $p$ 值的最大误解，零跳步证明奈曼-皮尔逊引理并推导样本量公式，再看这套百年框架如何守住 AI 在线 A/B 测试防偷看（Peeking）与新药 III 期随机双盲临床试验的统计红线。

**本集内容**
- **历史故事**：1920s 罗桑斯特德午茶（缪丽尔·布里斯托尔、罗奇与费雪）与 1925《统计方法》、1935《实验设计》；1933 年奈曼与埃贡·皮尔逊提出决策论引发的百年之争；1950s 后教科书“混合缝合”隐患与 2016 年美国统计学会（ASA）关于 $p$ 值的声明。
- **核心推导**：八杯奶茶超几何精确分布 $\binom{8}{4}=70$（全对 $p=1/70\approx 1.43\%<5\%$）；辨析 $p=P(\text{极端数据}\mid H_0)\neq P(H_0\mid\text{数据})$；2×2 决策矩阵与双钟形曲线 $\alpha/\beta/\text{Power}$ 跷跷板；四行零跳步积分不等式证明奈曼-皮尔逊引理；从标准误 $\sigma\sqrt{2/n}$ 推出两独立样本量公式 $n=2(z_{\alpha/2}+z_\beta)^2\sigma^2/\delta^2$ 与 $n\approx 16/d^2$ 速算尺（效应减半，样本量翻四倍）。
- **AI 与大模型映射**：在线 A/B 测试真实比例算例（转化率 `5.0% → 5.2%`，80% 效能需每组 `189,938` 人、合计约 `38` 万；若仅测 `10,000`/组，效能跌至 `9.9%`）；10,000 次空对照蒙特卡洛模拟揭示偷看数据（Peeking）如何把假阳性率从 `4.9%` 推高至 `37.8%`；对比 O'Brien-Fleming 组序贯边界（FWER `4.87%`）与 Johari 等 2017 年 mSPRT 始终有效边界（FWER `2.15%`）。
- **生物医药场景**：以《新英格兰医学杂志》（NEJM 2021）司美格鲁肽 STEP 1 III 期随机双盲安慰剂对照试验（$N=1,961$，68 周减重 `-14.9%` vs `-2.4%`，净差 `-12.4` 百分点，95% CI `[-13.4, -11.5]`，$P<0.001$）为例，说明揭盲前锁死统计方案、独立数据监查委员会（DSMB）按序贯边界守门，以及 FDA 经典两项独立确证性试验 `0.025² = 0.000625`（约 `1/1,600`）的假阳性红线。

关键公式：
$$R^* = \left\{x : \frac{f_1(x)}{f_0(x)} > k\right\}, \qquad n = \frac{2(z_{\alpha/2} + z_\beta)^2\,\sigma^2}{\delta^2}$$

**章节时间戳**
00:00 一场午茶引发的统计革命
00:52 八杯奶茶与超几何分布
01:40 费雪的 p 值与最大误解
02:28 两类错误与检验效能
03:22 奈曼-皮尔逊引理
04:31 样本量公式推导
05:24 百年之争与 ASA 声明
06:15 AI 在线 A/B 测试
07:06 偷看数据的假阳性灾难
07:57 合法早停：序贯边界
08:40 新药 III 期双盲 RCT
09:38 一张蓝图，三个世界
10:08 结语

**参考资料**
- R. A. Fisher (1925), *Statistical Methods for Research Workers*, Oliver & Boyd.
- J. Neyman & E. S. Pearson (1933), *On the Problem of the Most Efficient Tests of Statistical Hypotheses*, Philosophical Transactions of the Royal Society A, 231, 289–337. https://doi.org/10.1098/rsta.1933.0009
- R. A. Fisher (1935), *The Design of Experiments*, Oliver & Boyd (Chapter II: Lady Tasting Tea).
- R. L. Wasserstein & N. A. Lazar (2016), *The ASA Statement on p-Values: Context, Process, and Purpose*, The American Statistician, 70(2), 129–133. https://doi.org/10.1080/00031305.2016.1154108
- P. C. O'Brien & T. R. Fleming (1979), *A Multiple Testing Procedure for Clinical Trials*, Biometrics, 35(3), 549–556. https://doi.org/10.2307/2530245
- R. Johari, P. Koomen, L. Pekelis & D. Walsh (2017), *Peeking at A/B Tests: Why it matters, and what to do about it*, Proceedings of ACM SIGKDD (KDD '17), 1517–1525. https://doi.org/10.1145/3097983.3097992
- J. P. H. Wilding et al. (2021), *Once-Weekly Semaglutide in Adults with Overweight or Obesity (STEP 1)*, New England Journal of Medicine, 384(11), 989–1002. https://doi.org/10.1056/NEJMoa2032183
- U.S. FDA (2019 / 2023), *Demonstrating Substantial Evidence of Effectiveness for Human Drug and Biological Products*.

**数据与素材声明**
- 论文报告值与精确计算：八杯奶茶超几何精确分布 $\binom{8}{4}=70$（`1/70, 16/70, 36/70, 16/70, 1/70`）、两独立样本正态近似样本量（$d=0.50\Rightarrow 63$，$d=0.25\Rightarrow 252$）、在线 A/B 比例检验样本量（`5.0% → 5.2%` 需 `189,938`/组，仅 `10,000`/组效能 `9.9%`）及 FDA 两项独立确证性试验联合概率 `0.025² = 0.000625` 均经 `sim_check.py` 精确核验；司美格鲁肽 STEP 1 试验数据（$N=1,961$，2:1 入组 `1,306` vs `655`，68 周 `-14.9%` vs `-2.4%`，净差 `-12.4` 百分点，95% CI `[-13.4, -11.5]`，$P<0.001$）直接引自 Wilding et al. (NEJM 2021) 报告值。
- 教学数值模拟：零假设下 `10,000` 次蒙特卡洛 Peeking 模拟（偷看 `1/5/10/20/50/100` 次实测假阳性率 `4.9% → 14.3% → 19.6% → 25.1% → 32.3% → 37.8%`）、O'Brien-Fleming 5 次组序贯临界值（`4.56 → 3.23 → 2.63 → 2.28 → 2.04`，实测 FWER `4.87%`）与 mSPRT（$\tau=0.25$，实测 FWER `2.15%`）均由 `sim_check.py` 实时仿真生成，用以直观阐释统计机制；双钟形曲线示意图与 A/B 转化率算例为教学示例。
- 历史肖像许可声明（均经裁切与统一暖银单色调羽化处理）：
  - 罗纳德·费雪肖像：1913 年，作者佚名，引自 Wikimedia Commons（[File:Youngronaldfisher2.JPG](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)，Public Domain 公有领域）。
  - 耶日·奈曼肖像：1969 年摄于伯克利，作者 Konrad Jacobs / Mathematisches Forschungsinstitut Oberwolfach，引自 Wikimedia Commons（[File:Jerzy_Neyman2.jpg](https://commons.wikimedia.org/wiki/File:Jerzy_Neyman2.jpg)，CC BY-SA 2.0 DE）。
- 其余全部曲线、公式排版与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第三季《检验、因果与生命科学》第 1 集（生物统计核心主场开篇）。
- 相邻集数：上一季终章 S2E07《扩散模型的统计起源：从布朗运动到 AI 造药》｜下一集预告：S3E02《多重检验灾难与 FDR（假发现率）》

显著性检验不是真理的印章，而是我们在不确定性里给自己定下的犯错上限。这里是钟形之外，和小 σ 一起，下集见。

---

## B 站投稿简介

1920 年代初英国罗桑斯特德实验站的午茶桌上，藻类学家缪丽尔·布里斯托尔坚持自己能尝出奶茶是先倒奶还是先倒茶，费雪当场设计出八杯盲测实验，现代假设检验由此启程。几年后，奈曼与埃贡·皮尔逊提出决策理论，与费雪展开持续半个世纪的论战。这一集和小 σ 从八杯奶茶的 70 种组合出发，澄清科学界对 p 值的最大误解，零跳步证明奈曼-皮尔逊引理并推导样本量公式，再看它如何守住 AI 在线 A/B 测试防偷看（Peeking）与新药 III 期双盲临床试验的红线。

本集内容
- 从 1920s 罗桑斯特德午茶、1925/1935 费雪到 1933 奈曼-皮尔逊引理与 2016 ASA 声明，还原假设检验百年之争。
- 计算八杯奶茶超几何精确分布（p=1/70≈1.43%），辨析 P(数据|H0)≠P(H0|数据)，四行零跳步证明似然比最优并推出样本量公式 n≈16/d²。
- 实算在线 A/B 测试样本量（5.0%→5.2% 需 189,938 人/组），用 10,000 次空模拟展示 Peeking 假阳性飙升至 37.8% 及 O'Brien-Fleming/mSPRT 合法序贯边界。
- 解析司美格鲁肽 STEP 1（NEJM 2021，1,961 例双盲，-14.9% vs -2.4%）与 FDA 两项独立确证性试验 0.025²=0.000625 的审批红线。

章节时间戳

参考资料
- Fisher (1925, 1935), Statistical Methods / The Design of Experiments
- Neyman & Pearson (1933), Phil. Trans. R. Soc. A https://doi.org/10.1098/rsta.1933.0009
- Wasserstein & Lazar (2016), ASA Statement on p-Values https://doi.org/10.1080/00031305.2016.1154108
- O'Brien & Fleming (1979), Biometrics https://doi.org/10.2307/2530245
- Johari et al. (2017), KDD '17 https://doi.org/10.1145/3097983.3097992
- Wilding et al. (2021), STEP 1, NEJM https://doi.org/10.1056/NEJMoa2032183

数据与素材声明
STEP 1 临床试验数据引自 Wilding et al. (NEJM 2021)；八杯奶茶组合、样本量及 FDA 联合概率经 Python 精确复算；10,000 次 Peeking 空模拟（4.9%→37.8%）与 O'Brien-Fleming（4.87%）/mSPRT（2.15%）及 A/B 转化率算例为教学数值模拟。费雪肖像（1913，公有领域）与奈曼肖像（1969，Konrad Jacobs / MFO，CC BY-SA 2.0 DE）均源自 Wikimedia Commons 并经统一色调处理；其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: The Lady Tasting Tea & Hypothesis Testing: From 8 Cups to AI A/B Tests and FDA Phase III Trials
- **Alt 1**: Fisher vs. Neyman-Pearson: What a p-Value Actually Means and Why Peeking Breaks A/B Testing (37.8% False Positives)
- **Alt 2**: Zero-Skip Proof of the Neyman-Pearson Lemma, Sample Size Scaling (16/d²), and Sequential Boundaries

**Description**

In the early 1920s at Rothamsted Experimental Station, phycologist Muriel Bristol claimed she could tell whether milk or tea had been poured first. Ronald Fisher turned the teatime challenge into an 8-cup randomized blind test—and set modern hypothesis testing in motion. Within a decade, Jerzy Neyman and Egon Pearson proposed a rival decision-theoretic framework, sparking a half-century debate that still shapes how science and engineering separate signal from noise. In this Season 3 opener of BeyondTheBell, Little σ and I trace the combinatorics of 8 cups of tea, dismantle the classic p-value inversion fallacy, prove the Neyman-Pearson Lemma without skipping steps, derive the two-sample size formula, and follow the same math into online AI A/B testing (peeking vs. sequential boundaries) and Phase III double-blind clinical trials.

**In this episode**
- **History**: The 1920s Rothamsted teatime experiment (Muriel Bristol, William Roach & Ronald Fisher), Fisher's *Statistical Methods* (1925) & *The Design of Experiments* (1935), the Neyman-Pearson Lemma (1933), the post-1950s textbook hybrid, and the 2016 ASA Statement on p-values.
- **Core Derivation**: Exact hypergeometric combinatorics for 8 cups (`C(8,4) = 70`, `p = 1/70 ≈ 1.43% < 5%`); why `p = P(extreme data | H0) ≠ P(H0 | data)`; the 2×2 decision table and dual-bell-curve `α / β / Power` seesaw; a four-line zero-skip proof of the Neyman-Pearson Lemma; and the two-sample size equation `n = 2(z_{α/2} + z_β)² σ² / δ²` (`n ≈ 16/d²`: halving the effect quadruples the required sample size).
- **AI & Online Experimentation**: Sizing a `5.0% → 5.2%` conversion A/B test (`189,938` users per arm for 80% power, vs. just `9.9%` power at `10,000`/arm); a 10,000-trial null Monte Carlo simulation showing repeated peeking inflating false positives from `4.9%` to `37.8%`; and valid early stopping via O'Brien-Fleming group-sequential boundaries (empirical FWER `4.87%`) and Johari et al.'s (2017) always-valid mSPRT (`2.15%`).
- **Biostatistics & Clinical Trials**: Semaglutide STEP 1 (Wilding et al., *NEJM* 2021; `N = 1,961`, 2:1 double-blind RCT, `-14.9%` vs. `-2.4%` body weight at 68 weeks, net difference `-12.4` percentage points, 95% CI `[-13.4, -11.5]`, `P < 0.001`), pre-specified statistical analysis plans monitored by independent DSMBs, and the classic FDA two-trial standard (`0.025² = 0.000625`, about 1 in 1,600).

Key equations:
R* = {x : f₁(x) / f₀(x) > k},   n = 2 (z_{α/2} + z_β)² σ² / δ²

**Chapters**
00:00 A Teatime Revolution in Statistics
00:52 Eight Cups & the Hypergeometric Distribution
01:40 Fisher's p-Value & Its Biggest Misconception
02:28 Type I / Type II Errors & Statistical Power
03:22 Proving the Neyman-Pearson Lemma
04:31 Deriving the Sample Size Formula
05:24 The Century Debate & the 2016 ASA Statement
06:15 Online A/B Testing for AI Systems
07:06 The Peeking False-Positive Disaster
07:57 Valid Early Stopping: Sequential Boundaries
08:40 Phase III Double-Blind RCTs & FDA Standards
09:38 One Blueprint, Three Worlds
10:08 Outro

**References**
- R. A. Fisher (1925), *Statistical Methods for Research Workers*, Oliver & Boyd.
- J. Neyman & E. S. Pearson (1933), *Phil. Trans. R. Soc. A*, 231, 289–337. https://doi.org/10.1098/rsta.1933.0009
- R. A. Fisher (1935), *The Design of Experiments*, Oliver & Boyd.
- R. L. Wasserstein & N. A. Lazar (2016), *The American Statistician*, 70(2), 129–133. https://doi.org/10.1080/00031305.2016.1154108
- P. C. O'Brien & T. R. Fleming (1979), *Biometrics*, 35(3), 549–556. https://doi.org/10.2307/2530245
- R. Johari, P. Koomen, L. Pekelis & D. Walsh (2017), *ACM SIGKDD (KDD '17)*, 1517–1525. https://doi.org/10.1145/3097983.3097992
- J. P. H. Wilding et al. (2021), *NEJM*, 384(11), 989–1002. https://doi.org/10.1056/NEJMoa2032183
- U.S. FDA (2019 / 2023), *Demonstrating Substantial Evidence of Effectiveness for Human Drug and Biological Products*.

**Data & Media Credits**
- Reported values & exact calculations: STEP 1 trial figures (`N = 1,961`, `1,306` vs. `655`, `-14.9%` vs. `-2.4%`, difference `-12.4` pp, 95% CI `[-13.4, -11.5]`, `P < 0.001`) are taken directly from Wilding et al. (*NEJM* 2021). Hypergeometric tea probabilities, sample size formulas, A/B power sizing, and the FDA `0.025²` calculation are verified in `sim_check.py`.
- Pedagogical simulations: The 10,000-trial null Monte Carlo peeking rates (`4.9%` to `37.8%`), O'Brien-Fleming 5-look bounds (`4.56` down to `2.04`, empirical FWER `4.87%`), and mSPRT (`τ = 0.25`, empirical FWER `2.15%`) are computed in Python/NumPy (`sim_check.py`), alongside teaching illustrations for the dual bell curves and conversion A/B test.
- Archival portraits via Wikimedia Commons (cropped and warm-monochrome graded for the dark stage):
  - Ronald A. Fisher (1913, unknown author, Public Domain): https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG
  - Jerzy Neyman (1969, Konrad Jacobs / Mathematisches Forschungsinstitut Oberwolfach, CC BY-SA 2.0 DE): https://commons.wikimedia.org/wiki/File:Jerzy_Neyman2.jpg
- All remaining graphics, math typesetting, and Little σ animations are rendered procedurally with `cinekit`.

**Series**
- Season 3 (*Testing, Causality & Life Sciences*), Episode 1.
- Previous: S2E07 — Statistical Origins of Diffusion Models | Next: S3E02 — Multiple Testing & False Discovery Rate (FDR)

---

## 四、标签（10 个）

`假设检验` `女士品茶` `p值` `奈曼皮尔逊引理` `数理统计` `AB测试` `序贯检验` `临床试验` `生物统计学` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `01:40–02:28`（p 值最常见的致命误解）
- **标题**：p = 0.02 到底是什么意思？几乎所有人都背反了条件概率
- **说明**：无数论文和科普把 p 值念成“零假设为真的概率”，甚至念成“结果纯属运气的概率”。但条件概率绝不能随便颠倒：p 值是在假定零假设 H0 成立的前提下，出现当前或更极端数据的尾部面积，即 P(极端数据 | H0)，而非 P(H0 | 数据)。完整推导与费雪本意见主页 S3E01。

### 切片 2 · `04:31–05:24`（样本量 16/d² 速算尺与平方反比律）
- **标题**：为什么真实效果只差一半，实验样本量就要直接翻四倍？
- **说明**：样本量固定时，假阳性 α 和假阴性 β 就像跷跷板此消彼长；想把两类错误同时压低，唯一正道是增大样本量 n 让标准误按 √n 缩窄。由两峰间距几何条件一步移项平方，直接得到每组样本量 n = 2(z_{α/2}+z_β)²σ²/δ²，经典双侧 5% 配 80% 效能速算约为 16/d²——效应减半，样本量从 63 人直接涨到 252 人。完整推导见主页 S3E01。

### 切片 3 · `07:06–07:57`（一万次模拟揭穿 A/B 测试偷看数据的假阳性灾难）
- **标题**：做 A/B 测试每天盯仪表盘，看到 p < 0.05 就停表？假阳性其实高达 37.8%
- **说明**：用 Python 跑一万次 A 与 B 完全没有真实差异的空对照实验：只在终点看一次，假阳性精准贴近 5%；可中途偷看 5 次就会升到 14.3%，偷看 20 次突破 25.1%，连续偷看 100 次更是暴涨到 37.8%。想合法“边看边停”，必须改用 O'Brien-Fleming 或 mSPRT 动态序贯边界。完整实验与临床案例见主页 S3E01。
