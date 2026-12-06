# S3E06 分镜与脚本蓝图 ·《因果推断与辛普森悖论：相关绝非因果》

- **频道**：钟形之外（`BeyondTheBell`）
- **集号**：`S3E06`（第三季《检验、因果与生命科学》第 6 集）
- **目录**：`episodes/S3E06_causal_inference_simpson_paradox/`
- **目标时长**：约 11.5–13 分钟（12 场景，43 句旁白；1280×720 · 24fps · 纯黑无框 3B1B 风格）
- **视觉色板语义**：
  - `BLUE` `(123, 200, 255)`：处理/干预变量 $X$ / 开放手术 / 观察分布 $P(Y\mid X)$ / 倾向性评分 $e(Z)$
  - `CORAL` `(247, 133, 128)`：混杂因素 $Z$ / 辛普森反转 / 虚假相关性 / 后门路径 / 吸烟与肺癌风险
  - `GOLD` `(255, 199, 109)`：干预算子 $\mathrm{do}(X)$ / 切断箭头 / 因果阶梯 / Cornfield 灵敏度界
  - `MINT` `(116, 224, 176)`：真实因果效应 $\text{ATE}$ / 后门调整 / 随机化与平衡（$\text{SMD}<0.1$） / 经皮取石术
  - `VIOLET` `(178, 152, 255)`：潜在结果 $Y(1),Y(0)$ / 反事实阶梯 / 碰撞因子（Collider） / AI 与大模型表征

---

## 史料、文献与数值核验出处（全部经 `sim_check.py` 复算）

1. **吸烟与肺癌世纪大辩论**：
   - Richard Doll & Austin Bradford Hill (1950, *British Medical Journal*, 2(4682), 739–748, DOI: `10.1136/bmj.2.4682.739`)，*Smoking and Carcinoma of the Lung: Preliminary Report*（及 1954 年英国医生前瞻性队列研究）。
   - Ronald A. Fisher (1957–1959) 公开质疑观察性相关不能直接证明因果，提出“体质/基因混杂假说（Constitutional Hypothesis）”。
   - Jerome Cornfield, William Haenszel, E. Cuyler Hammond, Abraham M. Lilienfeld, Michael B. Shimkin & Ernst L. Wynder (1959, *JNCI*, 22(1), 173–203, DOI: `10.1093/jnci/22.1.173`)，*Smoking and Lung Cancer: Recent Evidence and a Discussion of Some Questions*——提出著名的 **Cornfield 不等式**：若无真实因果效应，未知混杂因子 $U$ 要解释 $RR_{\text{obs}} = 9.0$ 的观测相对风险，必须同时满足 $RR_{XU} \ge 9.0$ 且 $RR_{UY} \ge 9.0$（现代 Ding & VanderWeele E-value 联合下界高达 **`17.49`**）。
2. **辛普森悖论与肾结石临床真实数据**：
   - Edward H. Simpson (1951, *JRSSB*, 13(2), 238–241, DOI: `10.1111/j.2517-6161.1951.tb00088.x`)，*The Interpretation of Interaction in Contingency Tables*。
   - C. R. Charig, D. R. Webb, S. R. Payne & J. E. Wickham (1986, *BMJ*, 292(6524), 879–882, DOI: `10.1136/bmj.292.6524.879`) 与 S. A. Julious & M. A. Mullee (1994, *BMJ*) 经典 700 例肾结石治疗数据：
     - **合并汇总**：开放手术 `273/350 = 78.0%` vs 经皮肾镜取石术（PCNL）`289/350 = 82.6%`（差值 `-4.6` 百分点）；
     - **小结石（<2 cm）**：开放手术 `81/87 = 93.1%` vs PCNL `234/270 = 86.7%`；
     - **大结石（≥2 cm）**：开放手术 `192/263 = 73.0%` vs PCNL `55/80 = 68.8%`；
     - **选择偏误权重**：开放手术接诊 `75.1%` 大结石（`263/350`），PCNL 接诊 `77.1%` 小结石（`270/350`）；
     - **后门调整（按全人群 51.0% 小结石 + 49.0% 大结石加权）**：$P(\text{成功}\mid\mathrm{do}(\text{开放})) = \mathbf{83.3\%}$ vs $P(\text{成功}\mid\mathrm{do}(\text{PCNL})) = \mathbf{77.9\%}$，净因果优势 **`+5.4`** 个百分点！
3. **因果图、后门准则与潜在结果框架**：
   - Jerzy Neyman (1923) 与 Donald B. Rubin (1974, *Journal of Educational Psychology*, 66(5), 688–701, DOI: `10.1037/h0037350`)，*Estimating Causal Effects of Treatments in Randomized and Nonrandomized Studies*。
   - Judea Pearl (1995, *Biometrika*, 82(4), 669–688, DOI: `10.1093/biomet/82.4.669`)，*Causal Diagrams for Empirical Research*；Judea Pearl (2000/2009, *Causality*；2018, *The Book of Why*)。
4. **AI 虚假相关性与分布外（OOD）泛化**：
   - Sara Beery, Grant Van Horn & Pietro Perona (2018, *ECCV*, arXiv:`1807.04975`)，*Recognition in Terra Incognita*（经典的“草地上的牛 vs 海滩上的牛”分布外泛化失效）。
   - `sim_check.py` 确定性教学仿真（种子 `20260601`，`n_train=2,000, n_test=1,000`）：背景与标签 96% 强相关时，标准经验风险最小化（ERM）模型域内准确率高达 **`95.9%`**，一旦背景在测试集反转（OOD），准确率断崖跌至 **`50.8%`**（近乎盲猜）；而仅用因果形态特征的不变分类器域内 **`89.0%`**、域外稳守 **`91.6%`**。
5. **真实世界医疗数据（RWD）与倾向性评分匹配（PSM）**：
   - Paul R. Rosenbaum & Donald B. Rubin (1983, *Biometrika*, 70(1), 41–55, DOI: `10.1093/biomet/70.1.41`)，*The Central Role of the Propensity Score in Observational Studies for Causal Effects*。
   - Alfred F. Connors Jr. et al. / SUPPORT Investigators (1996, *JAMA*, 276(11), 889–897, DOI: `10.1001/jama.276.11.889`)，*The Effectiveness of Right Heart Catheterization in the Initial Care of Critically Ill Patients*：**5,735** 例美国五大教学医院 ICU 危重患者，经多变量逻辑回归计算倾向性评分并完成 **1,008** 对精准病例匹配后，右心导管插入术（RHC）与更高的 30 天死亡率相关（**OR = 1.24**，95% CI `1.03–1.49`）。
   - `sim_check.py` 2,000 例真实世界临床仿真（种子 `20260602`，`854` 例用药 vs `1,146` 例未用药，真实 $\text{ATE} = \mathbf{-6.00}$ 风险分）：因“越危重越给药”适应症混杂，直接对比错算出 **`+5.53`**（正负号彻底翻转）；1:1 倾向性评分匹配出 **`564`** 对后，四项基线协变量标准均差（SMD）由 `0.735 / 0.557 / 0.402 / 0.255` 全线压缩至 `0.037 / 0.012 / 0.010 / 0.010`（全部 `< 0.1`），准确还原 $\widehat{\text{ATE}}_{\text{PSM}} = \mathbf{-5.72}$、$\widehat{\text{ATE}}_{\text{IPTW}} = \mathbf{-6.88}$。
6. **历史肖像素材（Wikimedia Commons，均经裁切、暖银单色调与柔和椭圆羽化）**：
   - `neyman.jpg`（复用自 `episodes/S3E01_hypothesis_testing_lady_tasting_tea/assets/neyman.jpg`）：Jerzy Neyman，1969 年 Konrad Jacobs 摄于伯克利（Oberwolfach 照片库，`File:Jerzy_Neyman2.jpg`，CC BY-SA 2.0 DE）。
   - `fisher.jpg`（复用自 `episodes/S1E05_anova_f_distribution/assets/fisher.jpg`）：Ronald A. Fisher，1913 年佚名摄影（`File:Youngronaldfisher2.JPG`，Public Domain）。
   - `pearl.jpg`（`assets/pearl.jpg`）：Judea Pearl，2013 年摄于 NIPS 2013，作者 Better Than Bacon（`File:Judea_Pearl_at_NIPS_2013_(11781981594).jpg`，CC BY 2.0）。

---

## 逐幕分镜设计

### 第一幕 · 历史谜题与直觉冲突

#### 场景 1：`smoking_debate` — 吸烟与肺癌：费雪的世纪质疑（4 步）
- **画面**：
  - `step 0–2`：左侧动态绘制因果分叉图（Smoking $X$ — Lung Cancer $Y$，在 `step 1` 浮现上方珊瑚红隐藏基因 $Z$ 构成 $X \leftarrow Z \to Y$ 分叉混杂路径，在 `step 2` 亮起金色 Cornfield 边界护盾 $RR_{XU}, RR_{UY} \ge 9$）；右侧呈现 1950 Doll & Hill 证据 → 1957 费雪“基因混杂假说” → 1959 Cornfield 数学反击。
  - `step 3`：百年因果推断三大里程碑时间轴：1923 耶日·奈曼（`neyman.jpg`）→ 1957 罗纳德·费雪（`fisher.jpg`）→ 1995/2000 朱迪亚·珀尔（`pearl.jpg`）。
- **小 σ**：`curious` → `skeptical` → `eureka` → `explain`。

#### 场景 2：`simpson_kidney` — 辛普森悖论：两组都赢，合并反输？（4 步）
- **画面**：
  - 左侧：Charig (1986, *BMJ*) 700 例肾结石对比柱状图与精简四格表（汇总：开放 `78.0%` < PCNL `82.6%`；拆开大小结石：小结石 `93.1% > 86.7%`，大结石 `73.0% > 68.8%`）。
  - 右侧：**辛普森加权杠杆可视化**——两条斜线展示结石大小对治愈率的拉扯，大圆点面积直观呈现样本权重（开放手术 `75.1%` 是大结石，PCNL `77.1%` 是小结石），一眼看清“合并均值被重病比例彻底拽偏”！
- **小 σ**：`curious` → `skeptical` → `think` → `eureka`。

---

### 第二幕 · 3B1B 级几何可视化 + 严密公式推导

#### 场景 3：`causal_ladder` — 朱迪亚·珀尔的因果三阶梯（4 步）
- **画面**：
  - 左侧：三层极简发光阶梯建筑（阶梯 1 关联 `P(Y|X)` 冰蓝 → 阶梯 2 干预 `P(Y|do(X))` 琥珀金 → 阶梯 3 反事实 `P(Y_x|x',y')` 紫罗兰），带上升箭头与层间隔断线；
  - 右侧：逐层解析“看到（Seeing）”“动手做（Doing）”“假如当初（Imagining）”，点破核心铁律：**再多第一阶梯的观测数据，不加因果假设，也永远跨不上第二阶梯。**
- **小 σ**：`curious` → `explain` → `eureka` → `think`。

#### 场景 4：`dag_structures` — 因果图三大原子结构：链、叉与碰撞（4 步）
- **画面**：
  - 横向三列无框极简舞台，每个结构上方为超采样矢量 DAG（带脉动信号流粒子），下方为“不控制 vs 控制中间节点”的信息通断状态与反直觉警示：
    1. **链（Chain / 中介）** $X \to M \to Y$：不控通、控则断（误控中介吞噬真实效应）；
    2. **叉（Fork / 混杂）** $X \leftarrow Z \to Y$：不控通（后门虚假相关）、控则断（堵住后门）；
    3. **碰撞（Collider / 对撞）** $X \to C \leftarrow Y$：天然阻断、**一旦控制反而打通虚假相关**（Berkson 悖论，打破“把所有变量统统丢进回归”的迷思）。
- **小 σ**：`explain` → `explain` → `skeptical` → `eureka`。

#### 场景 5：`backdoor_derivation` — 图手术与后门准则：把 $do(X)$ 化成可算概率（4 步 · 数学高潮 1）
- **画面**：
  - 左侧：动画演示**图手术（Graph Surgery）**——从原始混杂图（$Z \to X, Z \to Y, X \to Y$）出发，金色虚线剪刀直接**斩断 $Z \to X$ 箭头**，生成截断图 $G_{\bar{X}}$！
  - 右侧：三行零跳步推导后门调整公式 $P(Y\mid \mathrm{do}(X=x)) = \sum_z P(Y\mid X=x, Z=z)P(Z=z)$，随后当场代入肾结石全人群比例（`51.0%` 小结石 + `49.0%` 大结石），一锤定音算出开放手术 `83.3%` vs PCNL `77.9%`（`+5.4` 百分点）！
- **小 σ**：`think` → `eureka` → `eureka` → `explain`。

#### 场景 6：`cornfield_sensitivity` — Cornfield 不等式：用代数反击“未知混杂”（3 步）
- **画面**：
  - 左侧：三行零跳步推导 1959 Cornfield 灵敏度下界：$RR_{\text{obs}} = \frac{1 + p_1(RR_{UY}-1)}{1 + p_0(RR_{UY}-1)} \le \min(p_1/p_0, RR_{UY})$，及现代联合下界 E-value 公式 $E = RR + \sqrt{RR(RR-1)}$。
  - 右侧：双曲线灵敏度可行域图（横轴 $RR_{XU}$、纵轴 $RR_{UY}$），对比 $RR_{\text{obs}}=9.0$（红色阴影高墙，渐近线 `9.0`，E-value `17.49`）与 $RR_{\text{obs}}=2.0$（蓝线，E-value `3.41`），彻底终结费雪的基因混杂质疑。
- **小 σ**：`think` → `eureka` → `eureka`。

#### 场景 7：`potential_outcomes` — 潜在结果框架与随机化的魔力（4 步 · 数学高潮 2）
- **画面**：
  - 左侧：平行宇宙对照表——5 位患者的 $Y_i(1)$ 与 $Y_i(0)$ 双列，现实世界只能观测到其中一列，另一列显示淡紫问号 `?`（反事实基本难题）。
  - 右侧：零跳步拆分观察均值差：
    $$\mathbb{E}[Y\mid X=1] - \mathbb{E}[Y\mid X=0] = \text{ATT} + \underbrace{\big(\mathbb{E}[Y(0)\mid X=1] - \mathbb{E}[Y(0)\mid X=0]\big)}_{\text{选择偏误}}$$
    `step 3` 抛硬币随机化让 $(Y(1),Y(0))\perp X$，用薄荷绿斜杠直接划掉选择偏误项 $= 0$，导出 RCT 金标准 $\text{ATE} = \mathbb{E}[Y(1)-Y(0)]$！
- **小 σ**：`curious` → `think` → `explain` → `eureka`。

---

### 第三幕 · 穿越百年：为什么大模型会在因果与 OOD 翻车？

#### 场景 8：`ai_spurious_ood` — 纯相关训练的盲区：从“海滩上的牛”到大模型（4 步）
- **画面**：
  - 左侧：上半区画出 Beery (2018, ECCV) 虚假相关因果图（$Y_{\text{物种}} \leftarrow E_{\text{环境}} \to B_{\text{背景}}$，ERM 走红色捷径依赖 $B$）；下半区绘制 2,000 样本模拟准确率柱状对比：ERM 域内 `95.9%` → 域外 OOD 暴跌至 `50.8%`，因果不变分类器域内 `89.0%` → 域外稳守 `91.6%`。
  - 右侧：三大 AI 与 LLM 深度映射：
    1. 视觉识别的“海滩上的牛”与捷径学习（Shortcut Learning）；
    2. LLM 预训练 $P(w_t\mid w_{<t})$ 停在因果阶梯第一层，面对反事实改写易退化为共现记忆；
    3. 前沿破局：因果表征、不变风险最小化（IRM）与“工具调用/代码仿真器 = 外部 $\mathrm{do}$-干预引擎”。
- **小 σ**：`curious` → `skeptical` → `think` → `eureka`。

---

### 第四幕 · 生物医药硬核主场 + 哲学收束

#### 场景 9：`propensity_score_theory` — 真实世界数据与倾向性评分（4 步）
- **画面**：
  - 左侧：2,000 例 RWD 仿真队列——上排绘制用药组 vs 未用药组的倾向性评分 $e(Z)$ 分布重叠曲线（标出公共支撑区域 Overlap）；下排绘制估计值森林对比条（真实 ATE `-6.00` 虚线、粗糙对比 `+5.53` 严重反向偏倚、PSM 匹配 564 对还原 `-5.72`、IPTW 加权还原 `-6.88`）。
  - 右侧：1983 Rosenbaum & Rubin 平衡定理推导：$e(Z)=P(X=1\mid Z)$ 将高维混杂压缩成一维标量，只要 $(Y(1),Y(0))\perp X\mid Z$，就有 $(Y(1),Y(0))\perp X\mid e(Z)$！附匹配前后 Love Plot（4 项协变量 SMD 全部压进 `< 0.1` 绿色安全带）。
- **小 σ**：`curious` → `explain` → `eureka` → `eureka`。

#### 场景 10：`rwd_rhc_clinical` — 临床实战：5,735 例重症监护与右心导管之谜（3 步）
- **画面**：
  - 左侧：Connors et al. (1996, *JAMA*) SUPPORT 队列流程图与效应量森林图——5,735 例 ICU 危重患者 → 严重适应症混杂（越危重越插管）→ 倾向性评分 1:1 精准匹配 **1,008 对** → 30 天死亡率比值比 **OR = 1.24**（95% CI `1.03–1.49`，点估计与区间完整落在 `OR = 1.0` 右侧红区）。
  - 右侧：深度解读这场震撼重症医学界的观察性研究如何打破 20 年临床惯性、推动后续随机对照试验验证，并郑重提醒科学底线：**倾向性评分只能平衡已观测混杂，永远要配合 Cornfield / E-value 灵敏度分析防备隐秘混杂。**
- **小 σ**：`explain` → `eureka` → `skeptical`。

#### 场景 11：`takeaway` — 一张蓝图，三个世界（2 步）
- **画面**：三列无框极简总结（数学基石：辛普森反转 → 因果三阶梯与 DAG → 后门调整、Cornfield 与潜在结果 | AI 与大模型：海滩上的牛、OOD 崩塌与不变表征 | 生物医药：RWD 倾向性评分匹配与 5,735 例 ICU 实战），下方预告本季终章 S3E07《自适应临床试验与多臂老虎机》。
- **小 σ**：`explain` → `curious`。

#### 场景 12：`outro` — 哲学收束（2 步）
- **画面**：纯黑全屏极简留白金句：
  > **“数据只会忠实记录世界发生了什么，**
  > **只有因果，才能告诉我们改变它之后会发生什么。”**
  下方极细分割线与 `钟形之外 · BeyondTheBell · S3E06`。
- **小 σ**：`happy`。
