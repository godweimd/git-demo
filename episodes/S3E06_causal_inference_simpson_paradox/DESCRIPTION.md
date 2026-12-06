# 视频简介与发布文案 · S3E06

- **对应成片**：`S3E06_因果推断与辛普森悖论_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 11:50 / 709.67s · 157.30 MB · 内嵌 12 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：两个分组全赢，合并后却输了？从吸烟致癌世纪之辩，零跳步讲透因果推断与辛普森悖论
- **备选标题 1**：相关绝非因果：珀尔因果三阶梯、图手术后门调整、康菲尔德不等式与真实世界倾向性评分
- **备选标题 2**：为什么把所有变量都塞进回归会错得离谱？一集拆穿辛普森悖论、对撞因子与大模型 OOD 盲区
- **副标题**：钟形之外 S3E06 · 因果推断与辛普森悖论

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

1950 年，多尔和希尔在《英国医学杂志》公布重度吸烟者的肺癌风险是不吸烟者的 9 倍以上，现代统计学教父罗纳德·费雪却公开提出质疑：相关绝非因果，会不会存在某种共同基因同时导致嗜烟与肺癌？类似的直觉冲突也出现在 1986 年《英国医学杂志》的 700 例肾结石手术数据里：开放手术在小结石（93.1% vs 86.7%）和大结石（73.0% vs 68.8%）两个亚组里全部领先，合并算总账却反以 78.0% 输给微创经皮取石术的 82.6%。这一集和小 σ 从这两桩经典历史悬案出发，系统拆解朱迪亚·珀尔的因果三阶梯与有向无环图（DAG）三大原子结构（链、叉、碰撞）；零跳步推导图手术后门调整公式、1959 年康菲尔德未知混杂灵敏度不等式，以及奈曼-鲁宾潜在结果框架中的选择偏误分解；最后穿越百年，看清为什么纯靠统计相关性训练的 AI 与大模型会在“海滩上的牛”和反事实场景里失灵，并走进生物医药的真实世界医疗数据（RWD），用倾向性评分匹配（PSM）解读 1996 年《美国医学会杂志》5,735 例重症监护右心导管研究。

**本集内容**
- **历史故事**：回溯 1950 年 Doll & Hill（*BMJ*）吸烟与肺癌研究、1957 年罗纳德·费雪的“基因混杂假说”与 1959 年康菲尔德（*JNCI*）不等式反击；串联 1923 耶日·奈曼、1957 罗纳德·费雪与 1995/2000 朱迪亚·珀尔的因果推断百年三座里程碑，并拆解 Charig 等（1986, *BMJ*）700 例肾结石临床辛普森反转。
- **核心推导**：解析朱迪亚·珀尔的因果三阶梯（关联 $P(Y\mid X)$、干预 $P(Y\mid \mathrm{do}(X))$、反事实）与 DAG 链、叉、碰撞三大原子结构（说明为何误控中介会掐断效应、误控碰撞因子会制造虚假相关）；通过图手术剪断 $Z\to X$ 零跳步推导出后门调整公式，并回算肾结石数据（按全人群 51.0% 小结石 + 49.0% 大结石加权，开放手术 83.3% 胜过微创 77.9%，净胜 +5.4 个百分点）；两行代数证明康菲尔德不等式（$RR_{\text{obs}}=9$ 对应双边关联均须 $\ge 9$，现代 E-value 联合下界 17.49，对比 $RR=2$ 时 E-value 仅 3.41）；展开奈曼-鲁宾潜在结果平行宇宙表与观察组差分解（$\Delta_{\text{obs}}=\text{ATT}+\text{选择偏误}$），揭示随机对照试验（RCT）让选择偏误精确归零的数学本质。
- **AI 与大模型映射**：结合 Beery 等（2018, ECCV）“草地上的牛 vs 海滩上的牛”案例与 2,000 样本教学仿真，展示标准经验风险最小化（ERM）模型依赖背景捷径导致域内准确率 95.9%、域外 OOD 骤降至 50.8%，而因果不变分类器域外稳守 91.6%；剖析大语言模型 Next-Token 预测停留在第一层条件关联的反事实盲区，以及不变风险最小化（IRM）和代码/仿真工具作为外部 $\mathrm{do}$-干预引擎的前沿思路。
- **生物医药场景**：推导 1983 年 Rosenbaum & Rubin 倾向性评分平衡定理 $e(Z)=P(X=1\mid Z)$，通过 2,000 例真实世界临床仿真演示严重适应症混杂如何将真实疗效 $-6.00$ 翻转成 $+5.53$，而 1:1 倾向性评分匹配（564 对，Love Plot 四项协变量 $|\text{SMD}|$ 全线压进 $<0.1$ 安全带）还原 $-5.72$、IPTW 还原 $-6.88$；实战解读 Connors 等（1996, *JAMA*）SUPPORT 研究——5,735 例美国五大教学医院 ICU 危重患者经倾向性评分精准匹配 1,008 对后，右心导管插入术（RHC）30 天死亡率比值比 OR = 1.24（95% CI 1.03–1.49），并强调 PSM 仅平衡已观测混杂、仍须叠加灵敏度分析的科学底线。

关键公式：
$$P(Y \mid \mathrm{do}(X=x)) = \sum_z P(Y \mid X=x, Z=z)\,P(Z=z), \qquad \mathbb{E}[Y\mid X=1] - \mathbb{E}[Y\mid X=0] = \text{ATT} + \big(\mathbb{E}[Y(0)\mid X=1] - \mathbb{E}[Y(0)\mid X=0]\big)$$

**章节时间戳**
00:00 吸烟与肺癌：费雪的世纪质疑
01:02 辛普森悖论：肾结石反转之谜
02:04 朱迪亚·珀尔的因果三阶梯
03:04 因果图三结构：链、叉与碰撞
04:07 图手术与后门调整公式
05:13 康菲尔德不等式与未知混杂
06:13 潜在结果框架与随机化
07:19 AI 与大模型的因果盲区
08:31 真实世界数据与倾向性评分
09:50 临床实战：5,735 例右心导管
10:53 一张蓝图，三个世界
11:35 结语

**参考资料**
- R. Doll & A. B. Hill (1950), *Smoking and Carcinoma of the Lung: Preliminary Report*, British Medical Journal, 2(4682), 739–748. https://doi.org/10.1136/bmj.2.4682.739
- E. H. Simpson (1951), *The Interpretation of Interaction in Contingency Tables*, Journal of the Royal Statistical Society: Series B, 13(2), 238–241. https://doi.org/10.1111/j.2517-6161.1951.tb00088.x
- J. Cornfield et al. (1959), *Smoking and Lung Cancer: Recent Evidence and a Discussion of Some Questions*, Journal of the National Cancer Institute, 22(1), 173–203. https://doi.org/10.1093/jnci/22.1.173
- D. B. Rubin (1974), *Estimating Causal Effects of Treatments in Randomized and Nonrandomized Studies*, Journal of Educational Psychology, 66(5), 688–701. https://doi.org/10.1037/h0037350
- P. R. Rosenbaum & D. B. Rubin (1983), *The Central Role of the Propensity Score in Observational Studies for Causal Effects*, Biometrika, 70(1), 41–55. https://doi.org/10.1093/biomet/70.1.41
- C. R. Charig, D. R. Webb, S. R. Payne & J. E. Wickham (1986), *Comparison of Treatment of Renal Calculi by Open Surgery, Percutaneous Nephrolithotomy, and Extracorporeal Shockwave Lithotripsy*, British Medical Journal, 292(6524), 879–882. https://doi.org/10.1136/bmj.292.6524.879
- J. Pearl (1995), *Causal Diagrams for Empirical Research*, Biometrika, 82(4), 669–688. https://doi.org/10.1093/biomet/82.4.669
- A. F. Connors Jr. et al. / SUPPORT Investigators (1996), *The Effectiveness of Right Heart Catheterization in the Initial Care of Critically Ill Patients*, JAMA, 276(11), 889–897. https://doi.org/10.1001/jama.276.11.889
- S. Beery, G. Van Horn & P. Perona (2018), *Recognition in Terra Incognita*, ECCV 2018. https://doi.org/10.48550/arXiv.1807.04975

**数据与素材声明**
- 论文报告值：Charig 等（1986, *BMJ*）及 Julious & Mullee（1994, *BMJ*）700 例肾结石临床计数（开放手术 `273/350 = 78.0%`、小结石 `81/87 = 93.1%`、大结石 `192/263 = 73.0%`；微创 PCNL `289/350 = 82.6%`、小结石 `234/270 = 86.7%`、大结石 `55/80 = 68.8%`）与后门调整复算（开放 `83.3%` vs 微创 `77.9%`，`+5.4` 百分点）经 `sim_check.py` 精确核验；Connors 等（1996, *JAMA*）SUPPORT 研究总样本量（`5,735` 例）、倾向性评分匹配对数（`1,008` 对）与 30 天死亡率比值比（`OR = 1.24`，95% CI `1.03–1.49`）取自原论文报告值；Cornfield 灵敏度下界与 E-value 双曲线（`RR = 9` 对应 `E = 17.49`，`RR = 2` 对应 `E = 3.41`）按解析公式精确绘出。
- 教学示意模拟：5 位患者潜在结果平行宇宙示意表、2,000 样本 AI 虚假相关与 OOD 仿真（种子 `20260601`，ERM 域内 `95.9%` → 域外 `50.8%` vs 因果不变 `89.0%` → `91.6%`）以及 2,000 例真实世界临床倾向性评分仿真（种子 `20260602`，真实 `ATE = -6.00`，粗比 `+5.53`，PSM 匹配 `564` 对还原 `-5.72`，IPTW 还原 `-6.88`，4 项基线协变量 `|SMD|` 从 `0.255–0.735` 降至 `0.010–0.037`）均由 `sim_check.py` 确定性生成。
- 历史肖像许可声明（均经裁切、暖银单色调与柔和椭圆羽化处理）：
  - 耶日·奈曼（Jerzy Neyman）肖像：1969 年 Konrad Jacobs 摄于伯克利（Oberwolfach 照片库），引自 Wikimedia Commons（[File:Jerzy Neyman2.jpg](https://commons.wikimedia.org/wiki/File:Jerzy_Neyman2.jpg)，CC BY-SA 2.0 DE）。
  - 罗纳德·费雪（Ronald A. Fisher）肖像：1913 年，作者佚名，引自 Wikimedia Commons（[File:Youngronaldfisher2.JPG](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)，Public Domain 公有领域）。
  - 朱迪亚·珀尔（Judea Pearl）肖像：2013 年摄于 NIPS 2013，作者 Better Than Bacon，引自 Wikimedia Commons（[File:Judea Pearl at NIPS 2013 (11781981594).jpg](https://commons.wikimedia.org/wiki/File:Judea_Pearl_at_NIPS_2013_(11781981594).jpg)，CC BY 2.0）。
- 全部因果图 DAG、权重杠杆图、灵敏度双曲线、统计图表、公式排版与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第三季《检验、因果与生命科学》第 6 集，打通图因果推断、潜在结果框架与真实世界医疗数据（RWD）归因。
- 相邻集数：前序已完成 S3E04《生存分析：失访的人为什么不能删？》｜季终预告：S3E07《自适应临床试验与多臂老虎机》

数据只会忠实记录世界发生了什么；只有因果，才能告诉我们改变它之后会发生什么。这里是钟形之外，和小 σ 一起，我们下一集见。

---

## B 站投稿简介

1950 年代吸烟与肺癌的世纪大辩论里，统计学教父费雪公开提出质疑：相关绝非因果，会不会是共同基因同时导致嗜烟与肺癌？1986 年 BMJ 公布的 700 例肾结石数据同样反直觉：开放手术在小结石（93.1% vs 86.7%）和大结石（73.0% vs 68.8%）两组全赢，合并算总账却反输给微创手术（78.0% vs 82.6%）。这一集和小 σ 从这两桩经典案例出发，零跳步讲透珀尔因果三阶梯、DAG 链/叉/碰撞三结构、图手术后门调整公式、康菲尔德未知混杂不等式与奈曼-鲁宾潜在结果框架，再看大模型为何在“海滩上的牛”与反事实改写上翻车，以及真实世界医疗数据（RWD）如何用倾向性评分匹配（PSM）剖析 5,735 例重症监护右心导管研究。

本集内容
- 从 1950 Doll & Hill、1957 费雪基因混杂质疑到 1959 康菲尔德不等式，拆解 700 例肾结石辛普森反转与权重杠杆。
- 讲透珀尔因果三阶梯与 DAG 链、叉、碰撞三结构，通过图手术剪断 Z→X 推出后门调整公式（回算肾结石开放 83.3% > 微创 77.9%，+5.4%）。
- 两行代数证明康菲尔德下界（RR=9 对应 E 值 17.49），拆解潜在结果选择偏误并说明 RCT 随机化为何能让偏误归零。
- 剖析 AI“海滩上的牛”OOD 崩塌（2,000 样本仿真 ERM 95.9%→50.8% vs 因果不变 91.6%）；实战解读 1983 倾向性评分平衡定理与 1996 JAMA 5,735 例 ICU 匹配研究（1,008 对，OR=1.24）。

章节时间戳

参考资料
- Doll & Hill (1950), BMJ https://doi.org/10.1136/bmj.2.4682.739
- Simpson (1951), JRSSB https://doi.org/10.1111/j.2517-6161.1951.tb00088.x
- Cornfield et al. (1959), JNCI https://doi.org/10.1093/jnci/22.1.173
- Rubin (1974), J. Educ. Psychol. https://doi.org/10.1037/h0037350
- Rosenbaum & Rubin (1983), Biometrika https://doi.org/10.1093/biomet/70.1.41
- Charig et al. (1986), BMJ https://doi.org/10.1136/bmj.292.6524.879
- Pearl (1995), Biometrika https://doi.org/10.1093/biomet/82.4.669
- Connors et al. (1996), JAMA https://doi.org/10.1001/jama.276.11.889
- Beery et al. (2018), ECCV https://doi.org/10.48550/arXiv.1807.04975

数据与素材声明
700 例肾结石计数引自 Charig 等（1986, BMJ）及 Julious & Mullee（1994, BMJ）；5,735 例 ICU 样本量、1,008 匹配对及 30 天死亡率 OR=1.24（95% CI 1.03–1.49）引自 Connors 等（1996, JAMA）；2,000 样本 OOD 仿真与 2,000 例倾向性评分仿真由 Python 确定性生成。奈曼（1969, Konrad Jacobs, CC BY-SA 2.0 DE）、费雪（1913, 公有领域）、珀尔（2013, Better Than Bacon, CC BY 2.0）肖像均源自 Wikimedia Commons；其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Winning Every Subgroup Yet Losing Overall? Causal Inference, Simpson's Paradox & Propensity Scores Explained
- **Alt 1**: Correlation Is Not Causation: Pearl's Ladder, Backdoor Adjustment, Cornfield's Inequality & Real-World Medical Data
- **Alt 2**: Why Throwing Every Variable Into Regression Breaks Causality — Colliders, OOD AI Failures & ICU Matching

**Description**

In the 1950s smoking-and-lung-cancer debate, Doll and Hill reported more than a ninefold jump in lung cancer risk among heavy smokers—yet Ronald Fisher famously pushed back: could an unmeasured genetic factor cause both smoking and cancer? A similar paradox appears in Charig et al.'s (1986, *BMJ*) 700-patient kidney stone dataset, where open surgery beats percutaneous nephrolithotomy for both small stones (93.1% vs. 86.7%) and large stones (73.0% vs. 68.8%), yet loses when the groups are pooled (78.0% vs. 82.6%). In this episode of BeyondTheBell, Little σ and I walk through Judea Pearl's Ladder of Causation and the three atomic DAG structures (chains, forks, and colliders), derive the Backdoor Adjustment formula via graph surgery without skipping steps, prove Cornfield's 1959 sensitivity bound (and E-value), decompose selection bias in the Neyman–Rubin potential outcomes framework, examine why correlation-trained AI models stumble out of distribution ("cows on a beach") and on counterfactuals, and apply Rosenbaum & Rubin's propensity score matching to real-world ICU data from Connors et al.'s (1996, *JAMA*) 5,735-patient right heart catheterization study.

**In this episode**
- **History**: Doll & Hill (1950, *BMJ*), Ronald Fisher's 1957 constitutional-confounding challenge, Cornfield et al.'s (1959, *JNCI*) mathematical rebuttal, the Neyman (1923)–Fisher (1957)–Pearl (1995/2000) timeline, and Charig et al.'s (1986, *BMJ*) 700-patient kidney stone reversal.
- **Core Derivation**: Pearl's Ladder of Causation (`P(Y|X)` vs. `P(Y|do(X))` vs. counterfactuals) and DAG chains, forks, and colliders (why controlling for a collider opens spurious association); graph surgery cutting `Z → X` to derive `P(Y|do(X=x)) = Σ_z P(Y|X=x, Z=z)P(Z=z)` and resolving the kidney stone paradox (open surgery `83.3%` vs. PCNL `77.9%`, `+5.4` percentage points); two-line proof of Cornfield's inequality (`RR_obs = 9` requires both `RR_XU ≥ 9` and `RR_UY ≥ 9`, E-value `17.49` vs. `3.41` for `RR = 2`); and Neyman–Rubin potential outcomes showing `Δ_obs = ATT + Selection Bias`, with randomization driving selection bias cleanly to zero.
- **AI & LLMs**: Beery et al.'s (2018, ECCV) "cow on a beach" shortcut failure illustrated with a 2,000-sample simulation (ERM drops from `95.9%` in-domain to `50.8%` OOD while a causal invariant classifier holds `91.6%`), why autoregressive LLM next-token prediction remains on Rung 1, and emerging fixes via invariant representations and code/simulator intervention tools.
- **Biostatistics & Real-World Data**: Rosenbaum & Rubin's (1983, *Biometrika*) balancing score theorem `e(Z) = P(X=1|Z)`, a 2,000-patient RWD simulation where confounding by indication flips a true `ATE = -6.00` into `+5.53` before 1:1 PSM (`564` matched pairs, all `|SMD| < 0.1`) recovers `-5.72` (IPTW `-6.88`), and the landmark Connors et al. (1996, *JAMA*) SUPPORT ICU cohort (`N = 5,735`, `1,008` propensity-matched pairs, 30-day mortality `OR = 1.24`, 95% CI `1.03–1.49`), paired with the essential caveat that PSM balances observed confounders only.

Key equations:
P(Y | do(X=x)) = sum_z P(Y | X=x, Z=z) P(Z=z),   E[Y|X=1] - E[Y|X=0] = ATT + (E[Y(0)|X=1] - E[Y(0)|X=0])

**Chapters**
00:00 Smoking & Lung Cancer: Fisher's Challenge
01:02 Simpson's Paradox in 700 Kidney Stone Cases
02:04 Judea Pearl's Ladder of Causation
03:04 DAG Building Blocks: Chain, Fork & Collider
04:07 Graph Surgery & the Backdoor Formula
05:13 Cornfield's Inequality Against Unmeasured Confounders
06:13 Potential Outcomes & the Magic of Randomization
07:19 Why Correlation-Trained AI Fails Out of Distribution
08:31 Real-World Data & Propensity Score Matching
09:50 ICU Case Study: 5,735 Patients & Right Heart Catheterization
10:53 One Blueprint, Three Worlds
11:35 Outro

**References**
- R. Doll & A. B. Hill (1950), *BMJ*, 2(4682), 739–748. https://doi.org/10.1136/bmj.2.4682.739
- E. H. Simpson (1951), *JRSSB*, 13(2), 238–241. https://doi.org/10.1111/j.2517-6161.1951.tb00088.x
- J. Cornfield et al. (1959), *JNCI*, 22(1), 173–203. https://doi.org/10.1093/jnci/22.1.173
- D. B. Rubin (1974), *J. Educ. Psychol.*, 66(5), 688–701. https://doi.org/10.1037/h0037350
- P. R. Rosenbaum & D. B. Rubin (1983), *Biometrika*, 70(1), 41–55. https://doi.org/10.1093/biomet/70.1.41
- C. R. Charig et al. (1986), *BMJ*, 292(6524), 879–882. https://doi.org/10.1136/bmj.292.6524.879
- J. Pearl (1995), *Biometrika*, 82(4), 669–688. https://doi.org/10.1093/biomet/82.4.669
- A. F. Connors Jr. et al. (1996), *JAMA*, 276(11), 889–897. https://doi.org/10.1001/jama.276.11.889
- S. Beery, G. Van Horn & P. Perona (2018), *ECCV*. https://doi.org/10.48550/arXiv.1807.04975

**Data & Media Credits**
- Published clinical outcomes: 700-patient kidney stone counts from Charig et al. (1986, *BMJ*) & Julious and Mullee (1994, *BMJ*); SUPPORT ICU right heart catheterization cohort (`N = 5,735`, `1,008` matched pairs, 30-day mortality `OR = 1.24`, 95% CI `1.03–1.49`) from Connors et al. (1996, *JAMA*).
- Pedagogical simulations: The 5-patient potential outcomes table, 2,000-sample OOD shortcut simulation (`seed 20260601`), and 2,000-patient RWD propensity score matching simulation (`seed 20260602`) are deterministic Python/NumPy simulations (`sim_check.py`).
- Archival portraits via Wikimedia Commons (cropped and warm-monochrome graded for the dark stage):
  - Jerzy Neyman (1969, Konrad Jacobs / Oberwolfach Photo Collection, CC BY-SA 2.0 DE): https://commons.wikimedia.org/wiki/File:Jerzy_Neyman2.jpg
  - Ronald A. Fisher (1913, anonymous photographer, Public Domain): https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG
  - Judea Pearl (2013 at NIPS, photo by Better Than Bacon, CC BY 2.0): https://commons.wikimedia.org/wiki/File:Judea_Pearl_at_NIPS_2013_(11781981594).jpg
- All causal diagrams, charts, math typesetting, and Little σ animations are rendered procedurally with `cinekit`.

**Series**
- Season 3 (*Testing, Causality & Life Sciences*), Episode 6.
- Previous completed: S3E04 — Survival Analysis | Season Finale Next: S3E07 — Adaptive Clinical Trials & Multi-Armed Bandits

---

## 四、标签（10 个）

`因果推断` `辛普森悖论` `后门准则` `倾向性评分` `生物统计学` `数理统计` `真实世界数据` `大模型OOD` `朱迪亚珀尔` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `01:02–02:04`（辛普森悖论：两组全赢，合并反输？）
- **标题**：两组全赢，合起来反而输了？700 例真实肾结石手术数据揭秘辛普森悖论！
- **说明**：1986 年《英国医学杂志》的 700 例肾结石数据里，传统开放手术在小结石（93.1% vs 86.7%）和大结石（73.0% vs 68.8%）里双双领先，可把数据合并后，微创取石术反而以 82.6% 反超开放手术的 78.0%。原因在于医生把七成五的重病大结石都交给了开放手术，拉偏了合并权重。究竟该信合并还是分层？完整图手术推导见主页 S3E06。

### 切片 2 · `03:04–04:07`（为什么绝不能把所有变量统统丢进回归？）
- **标题**：做数据分析，把收集到的变量全部塞进回归控制，为什么反而会造出虚假相关？
- **说明**：在朱迪亚·珀尔的因果图（DAG）里，所有复杂网络都由链、叉、碰撞三种三节点结构拼成：控住叉结构的混杂因子 Z 能堵死后门，控住链结构的中介 M 会掐断真实因果效应，而最反直觉的是碰撞结构 X→C←Y——它天生阻断，一旦在回归里控制了共同结果 C，反而会凭空打开虚假相关！完整推导见主页 S3E06。

### 切片 3 · `07:19–08:31`（海滩上的牛：为什么纯相关训练的大模型容易在因果上翻车？）
- **标题**：域内准确率 95.9%，换个背景直接暴跌到 50.8%？看清 AI 与大模型的因果盲区
- **说明**：训练集里牛几乎都在绿草地上、骆驼几乎都在沙漠里，标准 ERM 模型会走捷径死记背景色；一旦把牛搬到海滩上，我们的 2,000 样本仿真里准确率立刻从 95.9% 跌到近乎盲猜的 50.8%，而因果不变模型仍稳守 91.6%。大语言模型的下一个词预测本质仍停留在因果阶梯第一层关联，完整破局思路见主页 S3E06。
