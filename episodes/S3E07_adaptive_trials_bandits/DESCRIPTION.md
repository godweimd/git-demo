# 视频简介与发布文案 · S3E07（第三季终章）

- **对应成片**：`S3E07_自适应临床试验与多臂老虎机_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 11:41 / 701.38s · 158.89 MB · 内嵌 12 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：明知新药更有效，还要平分病人吗？从 1933 汤普森采样、UCB1 证明到 I-SPY 2 抗癌试验
- **备选标题 1**：自适应临床试验与多臂老虎机：零跳步推导 Lai-Robbins 下界、UCB1 遗憾界与大模型路由
- **备选标题 2**：一篇沉睡八十年的 1933 论文，如何同时驱动大模型在线路由与 I-SPY 2 抗癌临床？
- **副标题**：钟形之外 S3E07 · 自适应临床试验与多臂老虎机（第三季终章）

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

抗癌新药临床试验做到一半，新药的肿瘤缓解率已经明显甩开旧方案，按照传统 1:1 固定随机对照试验，却仍要机械地把下一半危重患者分进较差方案。能不能边做试验边学习，把更多后来入组的患者动态倾斜给更有效的疗法？早在 1933 年，耶鲁学者威廉·汤普森就在 *Biometrika* 提出按“每种疗法是最优方案的后验概率”实时分配患者，却因当年算不动积分而沉睡近八十年。作为第三季《检验、因果与生命科学》的季终集，这一集和小 σ 从 1933 年的伦理困局出发，零跳步推完累积遗憾分解、1985 Lai–Robbins 的 KL 散度信息论下界、从 Hoeffding 不等式导出的 UCB1 乐观算法与三行有限时间对数证明、以及汤普森采样的 Beta 共轭之舞；通过 5,000 轮竞技场与 2,000 条大模型在线路由仿真落地现代 AI 与 MCTS 推理树搜索；最后回到临床主场，剖析 1985 新生儿 ECMO 试验的 11:1 警示与约束响应自适应随机化（RAR），并实战解读精准肿瘤学里程碑 I-SPY 2 乳腺癌自适应平台试验。

**本集内容**
- **历史故事**：1933 年 William R. Thompson 在 *Biometrika* 发表 10 页奠基论文；1952 年 Herbert Robbins 抽象出多臂老虎机（Multi-Armed Bandit）探索-利用权衡；1985 年 Lai & Robbins 确立 KL 渐近下界；2002 年 Auer 等提出 UCB1；2011 年 Chapelle & Li 在互联网实证复活汤普森采样。
- **核心推导**：建立累积遗憾分解 $R(T)=\sum_{a:\Delta_a>0}\Delta_a\mathbb{E}[N_a(T)]$；结合第二季 KL 散度解读 Lai–Robbins 不可逾越的对数下界；由第一季 Hoeffding 不等式令失守率 $t^{-4}$ 反解出 $\text{UCB}_a(t)=\hat\mu_a(t)+\sqrt{2\ln t/N_a(t)}$，三行不等式夹逼锁死 $N_a(T)\le 8\ln T/\Delta_a^2$ 并以巴塞尔级数 $\pi^2/3$ 补全有限时间界；完整呈现 Beta-二项共轭更新与汤普森两步无积分采样（$t=0\to 200$ 真实轨迹中冠军臂吸走 `171` 次），并在 150 场 5,000 轮竞技场对比五大策略（固定 `916.5` / 纯贪心 `170.4` / $\varepsilon$-贪心 `100.9` / UCB1 `85.6` / 汤普森 `17.5`、最优臂占比 `98.6%`）。
- **AI 与大模型映射**：从 2011 年上下文老虎机推荐与在线广告，到大模型在线路由（2,000 请求仿真：质量稳守 `92.0%` 对比全旗舰 `94.2%`，推理算力成本降至 `24.5%`，直省 `75.5%` 开销），再延伸至驱动 AlphaGo 与大模型测试时推理树搜索的 MCTS/UCT 公式（骨子里与 UCB1 同源）。
- **生物医药场景**：通过 300 例三臂抗癌试验 400 次模拟揭示“救人与求真”的双刃剑——无约束纯汤普森虽把总有效人数从 `104.7` 提至 `138.4`，却让对照组跌至 `20.9` 人导致检验效能腰斩至 `55.0%`；回顾 1985 Bartlett *Pediatrics* 新生儿 ECMO 11 活 1 亡的激进分配争议；展示加装“30 例热身 + 20% 对照保底 + 温和缓释”护栏后的约束 RAR（多救 `+13.4` 人、最优臂 `160.8` 人、效能稳守 `86.5%`）；图解篮式、伞式与平台主方案，并解读 I-SPY 2 真实毕业数据：帕博利珠单抗（Nanda 2020, *JAMA Oncology*，总臂 `69` vs `181` 例）在 TNBC 将估计 pCR 从 `22%` 推高至 `60%`（HR+/HER2- `30%` vs `13%`），奈拉替尼（Park 2016, *NEJM*，总臂 `115` vs `78` 例）在 HER2+/HR- 将估计 pCR 从 `33%` 推高至 `56%`。

关键公式：
$$\text{UCB}_a(t) = \hat{\mu}_a(t) + \sqrt{\frac{2\ln t}{N_a(t)}}, \qquad \theta_a \mid \mathcal{D} \sim \text{Beta}(1 + S_a,\; 1 + F_a)$$

**章节时间戳**
00:00 1933 沉睡八十年的论文
01:07 多臂老虎机与累积遗憾
02:09 Lai–Robbins 对数下界
02:59 面对不确定保持乐观：UCB1
03:57 UCB1 有限时间遗憾证明
04:56 汤普森采样与 Beta 共轭
06:04 五千轮竞技场实测对决
06:56 AI 推荐、大模型路由与树搜索
08:06 救人与求真：ECMO 警示
09:17 篮式、伞式与 I-SPY 2 平台
10:40 第三季终章：一张蓝图
11:28 结语

**参考资料**
- W. R. Thompson (1933), *On the likelihood that one unknown probability exceeds another in view of the evidence of two samples*, Biometrika, 25(3–4), 285–294. https://doi.org/10.1093/biomet/25.3-4.285
- H. Robbins (1952), *Some aspects of the sequential design of experiments*, Bulletin of the American Mathematical Society, 58(5), 527–535. https://doi.org/10.1090/S0002-9904-1952-09620-8
- T. L. Lai & H. Robbins (1985), *Asymptotically efficient adaptive allocation rules*, Advances in Applied Mathematics, 6(1), 4–22. https://doi.org/10.1016/0196-8858(85)90002-8
- P. Auer, N. Cesa-Bianchi & P. Fischer (2002), *Finite-time Analysis of the Multiarmed Bandit Problem*, Machine Learning, 47, 235–256. https://doi.org/10.1023/A:1013689704352
- O. Chapelle & L. Li (2011), *An Empirical Evaluation of Thompson Sampling*, Advances in Neural Information Processing Systems (NeurIPS 24). https://papers.nips.cc/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html
- S. Agrawal & N. Goyal (2012/2013), *Analysis of Thompson Sampling for the Multi-armed Bandit Problem* (COLT 2012) & *Further Optimal Regret Bounds for Thompson Sampling* (AISTATS 2013). https://proceedings.mlr.press/v31/agrawal13a.html
- R. H. Bartlett et al. (1985), *Extracorporeal circulation in neonatal respiratory failure: a prospective randomized study*, Pediatrics, 76(4), 479–487. https://doi.org/10.1542/peds.76.4.479
- J. W. Park et al. (2016), *Adaptive Randomization of Neratinib in Early Breast Cancer* (I-SPY 2), New England Journal of Medicine, 375(1), 11–22. https://doi.org/10.1056/NEJMoa1513750
- R. Nanda et al. (2020), *Effect of Pembrolizumab Plus Neoadjuvant Chemotherapy on Pathologic Complete Response in Women With Early-Stage Breast Cancer: An Analysis of the Ongoing Phase 2 Adaptively Randomized I-SPY 2 Trial*, JAMA Oncology, 6(5), 676–684. https://doi.org/10.1001/jamaoncol.2019.6650

**数据与素材声明**
- 论文报告值：1985 新生儿 ECMO 试验（`12` 例：ECMO `11` 例全活 vs 常规对照 `1` 例死亡）取自 Bartlett 等（1985, *Pediatrics*）；I-SPY 2 奈拉替尼组（实验臂 `115` 例 vs 对照 `78` 例，HER2+/HR- 估计 pCR `56%` vs `33%`）取自 Park 等（2016, *NEJM*）；I-SPY 2 帕博利珠单抗组（实验臂 `69` 例 vs 同期对照 `181` 例，TNBC 估计 pCR `60%` vs `22%`，HR+/HER2- `30%` vs `13%`）及 `85%` 贝叶斯预测三期成功毕业红线取自 Nanda 等（2020, *JAMA Oncology*）与 I-SPY 2 平台公开方案。
- 教学示意模拟：三臂伯努利老虎机理论 KL 散度与 150 场 5,000 轮竞技场仿真（种子 `20260701`）、Beta 共轭四阶段真实采样轨迹（种子 `20261001`）、2,000 条请求大模型在线路由仿真（种子 `20260703`）以及 300 例三臂抗癌试验 400 次响应自适应随机化对比仿真（种子 `20260704`）均由本集 `sim_check.py` 确定性生成。
- 历史肖像许可声明（时间轴先驱徽章，经裁切与暖银单色调羽化处理）：
  - 皮埃尔-西蒙·拉普拉斯（Pierre-Simon Laplace）：1842 年 Johann Ernst Mansfeld 铜版画/公有领域肖像，复用自本仓库 S2E03，源自 Wikimedia Commons（Public Domain）。
  - 亚伯拉罕·沃德（Abraham Wald）：摄于 Oberwolfach 数学研究所照片库，摄影师 Konrad Jacobs，复用自本仓库 S3E04，源自 Wikimedia Commons（[File:Abraham Wald.jpg](https://commons.wikimedia.org/wiki/File:Abraham_Wald.jpg)，CC BY-SA 2.0 DE）。
- 全部矢量老虎机、Beta 后验曲面、UCB 置信屋顶、篮式/伞式/平台拓扑图、数学公式排版与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第三季《检验、因果与生命科学》第 7 集（季终集）。本季七集至此全部完结（S3E01 女士品茶 → S3E02 多重检验 FDR → S3E03 回归与 Softmax → S3E04 生存分析 → S3E05 Bootstrap 与置换检验 → S3E06 因果推断与辛普森悖论 → S3E07 自适应临床试验与多臂老虎机）。
- 下一季预告：第四季《高维宇宙与基础模型》· S4E01《高维空间的反直觉几何：维度灾难与奇迹》。

探索是为了不放过更好的可能，利用是为了不辜负已知的真理。这里是钟形之外，和小 σ 一起，我们第四季见。

---

## B 站投稿简介

抗癌新药临床试验进行到一半，新药疗效已经明显领先，按传统 1:1 固定随机化却还要把一半危重患者分进较差方案？早在 1933 年，威廉·汤普森就提出按后验最优概率动态分配患者，却因算不动积分沉睡近八十年。作为第三季终章，这一集和小 σ 零跳步推导累积遗憾、1985 Lai-Robbins 对数下界、Hoeffding 催生的 UCB1 算法与三行有限时间证明、以及 Beta 共轭汤普森采样；通过 5,000 轮竞技场与大模型在线路由仿真（直省 75.5% 算力）打通推荐系统与 MCTS 树搜索；最后回到临床现场，拆解 1985 ECMO 11:1 警示、约束贝叶斯 RAR 与 I-SPY 2 乳腺癌自适应平台试验（帕博利珠单抗 TNBC 缓解率 60% vs 22%）。

本集内容
- 从 1933 汤普森论文、1952 罗宾斯多臂老虎机到 2011 互联网与抗癌临床双双复活。
- 零跳步推导累积遗憾、Lai-Robbins KL 下界、UCB1 公式与 8 ln T / Δ² 三行证明，演示 Beta 共轭后验演化与 5,000 轮五策略实测。
- 映射上下文推荐、大模型在线路由（质量稳守 92.0%、省下 75.5% 算力）及 AlphaGo / 推理模型 MCTS-UCT。
- 剖析 300 例抗癌仿真与 1985 ECMO 11:1 教训，图解篮式/伞式/平台试验及 I-SPY 2 真实数据（帕博利珠 60% vs 22%、奈拉替尼 56% vs 33%）。

章节时间戳

参考资料
- Thompson (1933), Biometrika https://doi.org/10.1093/biomet/25.3-4.285
- Robbins (1952), Bull. AMS https://doi.org/10.1090/S0002-9904-1952-09620-8
- Lai & Robbins (1985), Adv. Appl. Math. https://doi.org/10.1016/0196-8858(85)90002-8
- Auer et al. (2002), Machine Learning https://doi.org/10.1023/A:1013689704352
- Bartlett et al. (1985), Pediatrics https://doi.org/10.1542/peds.76.4.479
- Park et al. (2016), NEJM https://doi.org/10.1056/NEJMoa1513750
- Nanda et al. (2020), JAMA Oncology https://doi.org/10.1001/jamaoncol.2019.6650

数据与素材声明
ECMO 11:1 数据取自 Bartlett (1985, Pediatrics)；I-SPY 2 帕博利珠单抗（总臂 69 vs 181 例，TNBC pCR 60% vs 22%、HR+/HER2- 30% vs 13%）与奈拉替尼（总臂 115 vs 78 例，HER2+/HR- 56% vs 33%）取自 Nanda (2020, JAMA Oncology) 与 Park (2016, NEJM)；5,000 轮多臂老虎机竞技场、Beta 轨迹、LLM 路由及 300 例抗癌 RAR 仿真由 sim_check.py 生成。先驱徽章肖像源自 Wikimedia Commons（拉普拉斯公有领域，沃德 Konrad Jacobs / CC BY-SA 2.0 DE）；其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: If a New Cancer Drug Is Winning Mid-Trial, Should We Still Split Patients 50/50? Adaptive Clinical Trials & Multi-Armed Bandits
- **Alt 1**: From Thompson's Forgotten 1933 Paper to UCB1 Regret Proofs, LLM Online Routing & the I-SPY 2 Oncology Trial
- **Alt 2**: Multi-Armed Bandits Explained Without Skipping Steps: Lai–Robbins KL Bound, UCB1 Proof, Thompson Sampling & Adaptive Trials

**Description**

Halfway through an oncology clinical trial, an experimental therapy is already outperforming standard care—yet a traditional fixed 1:1 randomized trial keeps assigning half of incoming patients to the weaker arm. In 1933, Yale researcher William R. Thompson published a quiet 10-page paper in *Biometrika* proposing a radical alternative: assign each new patient in proportion to the posterior probability that each treatment is best. Without computers to evaluate the integrals, the idea slept for nearly eight decades. In this Season 3 finale of BeyondTheBell, Little σ and I trace Thompson's idea from its ethical origin to modern mathematics, deriving cumulative regret, the 1985 Lai–Robbins KL lower bound, Hoeffding-driven UCB1 with its 3-line finite-time logarithmic proof, and conjugate Beta Thompson Sampling; test five strategies across a 5,000-round arena; show how the exact same math powers contextual recommendations, LLM online routing (cutting inference cost by 75.5%), and MCTS/UCT tree search; and return to the clinic to unpack the 1985 ECMO 11:1 cautionary tale, constrained response-adaptive randomization (RAR), and landmark results from the I-SPY 2 breast cancer platform trial.

**In this episode**
- **History**: William R. Thompson (1933, *Biometrika*); Herbert Robbins (1952) framing the multi-armed bandit; Tze Leung Lai & Herbert Robbins (1985) proving the asymptotic KL lower bound; Auer et al. (2002) introducing UCB1; Chapelle & Li (2011) reviving Thompson Sampling at internet scale.
- **Core Derivation**: Regret decomposition `R(T) = sum Delta_a E[N_a(T)]`; Bernoulli KL intuition (`0.083` vs `0.253`) behind Lai–Robbins; zero-skip Hoeffding derivation of `UCB_a(t) = mu_hat_a + sqrt(2 ln t / N_a(t))` and the 3-line lockout bound `N_a(T) <= 8 ln T / Delta_a^2` plus the Basel tail `pi^2 / 3`; Beta–Binomial conjugate Thompson Sampling (`t = 0 -> 200`, best arm drawing `171` pulls); and a 150-run, `T = 5,000` arena comparing Fixed 1:1:1 (`916.5`), Pure Greedy (`170.4`), epsilon-Greedy (`100.9`), UCB1 (`85.6`), and Thompson Sampling (`17.5`, `98.6%` optimal allocation).
- **AI & LLMs**: Contextual bandits in online ads/recommendations, LLM online routing (`2,000`-query simulation retaining `92.0%` quality vs `94.2%` all-flagship while cutting compute cost by `75.5%`), and UCT/MCTS tree search in AlphaGo and test-time LLM reasoning.
- **Biostatistics**: `400`-trial simulation of a `300`-patient 3-arm oncology study showing why unconstrained Thompson Sampling halves statistical power (`55.0%`) as the control arm collapses (`20.9` patients), echoing Bartlett et al.'s (1985, *Pediatrics*) neonatal ECMO `11:1` trial; how constrained Bayesian RAR (`20%` control floor + burn-in) treats `+60.8` more patients on the best arm (`+13.4` extra responders) while holding `86.5%` power; plus basket/umbrella/platform master protocols and I-SPY 2 graduations—pembrolizumab (Nanda et al., 2020, *JAMA Oncology*, `69` vs `181` overall; TNBC pCR `60%` vs `22%`, HR+/HER2- `30%` vs `13%`) and neratinib (Park et al., 2016, *NEJM*, `115` vs `78` overall; HER2+/HR- pCR `56%` vs `33%`).

Key equations:
UCB_a(t) = mu_hat_a(t) + sqrt(2 ln(t) / N_a(t)),   theta_a | D ~ Beta(1 + S_a, 1 + F_a)

**Chapters**
00:00 A 1933 Paper That Slept for 80 Years
01:07 Multi-Armed Bandits & Cumulative Regret
02:09 The Lai–Robbins KL Lower Bound
02:59 Optimism Under Uncertainty: Deriving UCB1
03:57 Three-Line Proof of UCB1 Logarithmic Regret
04:56 Thompson Sampling & Conjugate Beta Posteriors
06:04 5,000-Round Bandit Arena Showdown
06:56 AI Recommendations, LLM Routing & MCTS
08:06 Treating vs. Proving: The 1985 ECMO Lesson
09:17 Basket, Umbrella & I-SPY 2 Adaptive Platform
10:40 Season 3 Finale: One Blueprint, Three Worlds
11:28 Outro

**References**
- W. R. Thompson (1933), *Biometrika*, 25(3–4), 285–294. https://doi.org/10.1093/biomet/25.3-4.285
- H. Robbins (1952), *Bull. AMS*, 58(5), 527–535. https://doi.org/10.1090/S0002-9904-1952-09620-8
- T. L. Lai & H. Robbins (1985), *Adv. Appl. Math.*, 6(1), 4–22. https://doi.org/10.1016/0196-8858(85)90002-8
- P. Auer, N. Cesa-Bianchi & P. Fischer (2002), *Machine Learning*, 47, 235–256. https://doi.org/10.1023/A:1013689704352
- O. Chapelle & L. Li (2011), *NeurIPS 24*. https://papers.nips.cc/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html
- S. Agrawal & N. Goyal (2013), *AISTATS*. https://proceedings.mlr.press/v31/agrawal13a.html
- R. H. Bartlett et al. (1985), *Pediatrics*, 76(4), 479–487. https://doi.org/10.1542/peds.76.4.479
- J. W. Park et al. (2016), *NEJM*, 375(1), 11–22. https://doi.org/10.1056/NEJMoa1513750
- R. Nanda et al. (2020), *JAMA Oncology*, 6(5), 676–684. https://doi.org/10.1001/jamaoncol.2019.6650

**Data & Media Credits**
- Published clinical outcomes: Neonatal ECMO (`11` ECMO survivors vs `1` control death) from Bartlett et al. (1985, *Pediatrics*); I-SPY 2 neratinib (`115` vs `78` overall; HER2+/HR- estimated pCR `56%` vs `33%`) from Park et al. (2016, *NEJM*); I-SPY 2 pembrolizumab (`69` vs `181` overall; TNBC `60%` vs `22%`, HR+/HER2- `30%` vs `13%`) and the `85%` Bayesian graduation rule from Nanda et al. (2020, *JAMA Oncology*).
- Pedagogical simulations: 150-run `T = 5,000` bandit arena (`seed 20260701`), Beta posterior trajectory (`seed 20261001`), `2,000`-query LLM online routing simulation (`seed 20260703`), and `400`-trial `300`-patient clinical RAR comparison (`seed 20260704`) are deterministically computed in `sim_check.py`.
- Archival pioneer badges via Wikimedia Commons: Pierre-Simon Laplace (Public Domain) and Abraham Wald (Oberwolfach Photo Collection, photo by Konrad Jacobs, CC BY-SA 2.0 DE). All vector schematics, math typesetting, and Little σ animations are procedurally rendered with `cinekit`.

**Series**
- Season 3 (*Testing, Causality & Life Sciences*), Episode 7 — Season Finale!
- Previous: S3E06 — Causal Inference & Simpson's Paradox | Next Season: S4E01 — Counterintuitive Geometry of High Dimensions

---

## 四、标签（10 个）

`多臂老虎机` `自适应临床试验` `汤普森采样` `UCB1` `探索与利用` `生物统计学` `大模型路由` `强化学习` `ISPY2` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `02:59–04:56`（三行绝杀：UCB1 为什么只付出对数级代价？）
- **标题**：面对未知怎么选才不亏？UCB1 靠一句“保持乐观”，三行证明锁死对数遗憾！
- **说明**：从 Hoeffding 不等式出发，把翻车概率设为 t 的 -4 次方，反解出置信半径 √(2 ln t / N_a)，就得到了多臂老虎机的经典 UCB1 公式。只要次优臂的乐观屋顶跌破真实差距 Δ，它就被数学永久封印在 8 ln T / Δ² 次以内，彻底告别线性浪费。完整推导见主页 S3E07。

### 切片 2 · `06:56–08:06`（大模型在线路由：如何靠多臂老虎机直省 75% 算力？）
- **标题**：全用旗舰大模型太烧钱？这套 1933 年的统计算法，在线省下 75.5% 推理算力！
- **说明**：把 8B 小模型、70B 中型模型和旗舰大模型看成三条手臂，以“回答质量减推理成本”为奖励，用上下文汤普森采样实时分流。2,000 条请求仿真里，简单题交给小模型、难题送进旗舰，质量稳守 92.0%，算力开销直接暴降 75.5%！完整推导见主页 S3E07。

### 切片 3 · `08:06–10:40`（救人与求真：1985 ECMO 11:1 教训与 I-SPY 2 抗癌平台）
- **标题**：抗癌试验发现新药更有效，为什么不能把病人全分给新药？1985 年血泪教训！
- **说明**：1985 年新生儿 ECMO 试验采用过于激进的自适应分配，结果 11 名新疗法婴儿全活、对照组却只剩 1 人并死亡，导致统计功效遭到激烈质疑。现代 I-SPY 2 抗癌平台加装对照保底与防漂移护栏，既守住统计严谨，又让帕博利珠单抗以 60% 对比 22% 的缓解率提前毕业！完整正片见主页 S3E07。
