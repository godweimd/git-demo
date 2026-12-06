# 如何一眼看穿多组实验的真假差异？

《钟形之外》S1E05 · 费雪、方差分析与 F 分布 · 完整制作分镜

**定位**：10–12 分钟完整推导版，12 幕。保留洛桑麦田、深度学习消融与多中心临床三条叙事线，增加可跟算的单因素 ANOVA、F 右尾与随机区组算例。
**主推标题**：《如何一眼看穿多组实验的真假差异？费雪、方差分析与 F 分布｜钟形之外 S1E05》  
**视觉规范**：3Blue1Brown 极简纯黑无框舞台 + Cambria Math 语义着色公式 + 2× 抗锯齿动态几何与分布图 + 哑光靛青蓝主讲宠物 **小 `σ`（Little Sigma）**。

---

## 一、核心史料与文献核查

| 锚点 | 人物 / 文献 | 核实年份与出处 | 素材 / 说明 |
| :--- | :--- | :--- | :--- |
| **农业试验与 ANOVA** | **Sir Ronald Aylmer Fisher** (1890–1962) | **1919** 进入英国洛桑实验站（Rothamsted Experimental Station，Broadbalk 小麦试验始于 1843 年，已有 76 年数据）；**1921** *Studies in crop variation. I.*；**1925** *Statistical Methods for Research Workers* | `assets/fisher.jpg`（Wikimedia Commons `File:Youngronaldfisher2.JPG`，1913 年摄，公有领域） |
| **F 分布命名** | **George W. Snedecor** (1881–1974) | **1934**, *Calculation and Interpretation of Analysis of Variance and Covariance*，将方差比分布表化并以 Fisher 首字母命名为 $F$ | 纯代码高精度 F 分布密度曲线与右尾拒绝域动画 |
| **实验设计三原则** | **R. A. Fisher** | **1935**, *The Design of Experiments*（重复、随机化、局部控制/区组化） | 洛桑麦田土壤肥力梯度区组网格动画 |
| **生统多中心区组** | 多剂量临床试验与随机完全区组设计（RCBD） | $y_{ij} = \mu + \tau_i + \beta_j + \varepsilon_{ij}$，多中心临床试验拆出中心间异质性（区组）以提升剂量检验效能 | 清晰标明「示意数据」，展示公式结构与方差表拆解 |
| **检验与区组方法** | NIST/SEMATECH 统计手册、Penn State STAT 503 | [单因素 ANOVA](https://www.itl.nist.gov/div898/handbook/prc/section4/prc433.htm)、[多重比较](https://www.itl.nist.gov/div898/handbook/prc/section4/prc47.htm)、[随机区组](https://online.stat.psu.edu/stat503/Lesson04) | 本集的九点算例和麦田 3×3 数据为教学设计 |

---

## 二、语义色标（严格延续 S1E01–S1E03）

- **总数 / 基准公式**：纯白 `PURE_WHITE` `(248, 250, 252)`（$\text{SST}$、总向量 $\mathbf{x}-\bar{\mathbf{x}}$）
- **组间信号 / 处理效应 / 关键突出**：琥珀金 `GOLD` `(246, 198, 92)`（$\text{SSB}$、$\text{MSB}$、$\mu_i$、$\text{SS}_{\text{Treat}}$、$F$ 观测值）
- **样本量 / 组内随机噪声**：冰蓝 `ICE_BLUE` `(116, 206, 248)`（$n_i$、$N$、$\text{SSW}$、$\text{MSW}$、$\text{SSE}$）
- **组数 / 噪声标准差 / 拒绝域 / 假阳性膨胀**：珊瑚红 `CORAL_RED` `(238, 92, 90)`（$k$、$\sigma$、$\alpha$、右尾拒绝域）

---

## 三、全片四级零跳步数学推演链路

1. **多重比较陷阱（Scene 1）**：
   $k$ 组两两检验共 $\binom{k}{2}$ 对。若 $m$ 次检验相互独立且所有零假设成立，家族错误率为 $1-(1-\alpha)^m$。当 $\alpha=0.05$ 时，10 次独立检验约为 $40.1\%$，45 次约为 $90.1\%$。共享样本的两两比较有相关性，画面以独立检验为示意。
2. **平方和正交分解（Scene 2–3）**：
   $$X_{ij} - \bar{X}_{\cdot\cdot} = (\bar{X}_{i\cdot} - \bar{X}_{\cdot\cdot}) + (X_{ij} - \bar{X}_{i\cdot})$$
   平方求和，交叉项 $\sum_{i=1}^k (\bar{X}_{i\cdot}-\bar{X}_{\cdot\cdot})\sum_{j=1}^{n_i}(X_{ij}-\bar{X}_{i\cdot}) = 0$（每组残差和恒为零），得：
   $$\text{SST} = \text{SSB} + \text{SSW}$$
   几何上对应 $\mathbb{R}^N$ 中 $\hat{\mathbf{x}}-\bar{\mathbf{x}} \perp \mathbf{x}-\hat{\mathbf{x}}$ 的勾股定理，自由度同步分解为 $N-1 = (k-1) + (N-k)$。
3. **均方与 F 统计量（Scene 4–5）**：
   $$\text{MSW} = \frac{\text{SSW}}{N-k}, \quad \mathbb{E}[\text{MSW}] = \sigma^2$$
   $$\text{MSB} = \frac{\text{SSB}}{k-1}, \quad \mathbb{E}[\text{MSB}] = \sigma^2 + \frac{1}{k-1}\sum_{i=1}^k n_i(\mu_i - \bar\mu)^2$$
   在 $H_0$ 且误差独立、同方差、正态的条件下，由正交子空间独立性与 Cochran 定理：$\text{SSB}/\sigma^2 \sim \chi^2_{k-1}$，$\text{SSW}/\sigma^2 \sim \chi^2_{N-k}$，且两者独立。其中 $\bar\mu$ 为按组样本量加权的总体均值。构造比值消去未知 $\sigma^2$：
   $$F = \frac{\text{MSB}}{\text{MSW}} = \frac{\text{SSB}/(k-1)}{\text{SSW}/(N-k)} \sim F_{k-1,\, N-k}$$
4. **随机区组方差再拆解（Scene 6）**：
   $$\text{SST} = \text{SS}_{\text{Treat}} + \text{SS}_{\text{Block}} + \text{SSE}$$
   区组可以吸收土壤肥力、临床中心或评测任务等系统差异，也会消耗自由度。分离出的变异足够大时，误差均方会下降。在每个处理×区组格只观测一次的加法模型里，交互与误差无法单独估计。

---

## 四、12 幕视觉分镜

| 幕次 | 场景 ID | 核心视觉舞台 | 小 `σ` 演出 |
| :---: | :--- | :--- | :--- |
| **Scene 1** | `s1_rothamsted` | 费雪 1913 羽化肖像 + 1919 洛桑麦田条块 → $k=5/10$ 成对连线网络红化与 FWER 曲线飙升 | `curious` → `shocked` |
| **Scene 2** | `s2_decomposition` | 4 组散点与组均值拆解线段（总偏差 = 琥珀金组间 + 冰蓝组内）+ 右侧逐行代数展开消交叉项 | `explain` → `eureka` |
| **Scene 3** | `s3_geometry` | $\mathbb{R}^N$ 三维正交直角三角形动画（垂直符号发光）+ 子空间自由度分解 $N-1=(k-1)+(N-k)$ | `thinking` → `happy` |
| **Scene 4** | `s4_mean_squares` | 原始平方和 vs 均方能量对比柱 + 效应量拉升时 $\text{MSB}$ 冲破 $\sigma^2$ 基准线而 $\text{MSW}$ 锚定不动 | `explain` → `curious` |
| **算例 A** | `s_worked_anova` | 甲 4/5/6、乙 6/7/8、丙 8/9/10，金色标组均值偏移，冰蓝标组内残差。边算边填表：平方和 24 / 6 / 30，自由度 2 / 6 / 8，均方 12 / 1，得 $F=12$ | 跟随散点、均值和方差表 |
| **Scene 5** | `s5_f_distribution` | 两个卡方除以自由度相除并动画约去 $\sigma^2$ + 多组自由度 $F$ 分布曲线与珊瑚红右尾拒绝域 | `explain` → `eureka` |
| **算例 B** | `s_read_f` | 在 $F(2,6)$ 曲线上画出 5% 临界线 5.14 与观测线 12，读出 $p=0.008$。全局显著意味着至少一组总体均值不同，三条连线展示待检验的组对。提及 Tukey 调整、区间、实验单位与残差检查 | 从曲线移向结论与组对 |
| **Scene 6** | `s6_blocking` | 洛桑麦田 4 肥力区组热阶对比：拆出 $\text{SS}_{\text{Block}}$ 前后 $\text{MSE}$ 收缩与 $F$ 越过临界线 + 三大原则 | `explain` → `happy` |
| **算例 C** | `s_worked_block` | 三行低/中/高肥力各含三处理，按处理列排表。行均值 8/11/14、列均值 10/11/12、总均值 11。总平方和 64 拆成 6 + 54 + 4，误差均方 9.67 → 1、处理 $F$ 约 0.31 → 3，按新的 $F(2,4)$ 临界值 6.94 判定仍未达显著 | 跟随行列均值、误差分解和新分母 |
| **Scene 7** | `s7_ai_ablation` | AI 消融实验（4 配置 × 5 随机种子示意数据）：种子波动 vs 配置差距 + 任务区组对比 | `thinking` → `explain` |
| **Scene 8** | `s8_biostats_clinical` | 多剂量 II 期试验（安慰剂/低/中/高）+ 多中心区组方差拆解结构图 | `explain` → `happy` |
| **Scene 9** | `s9_finale` | 纯黑终章：柔和 F 分布光幕 + $\text{SST}=\text{SSB}+\text{SSW}$ 与 $F=\text{MSB}/\text{MSW}$ + 两行衬线金句 | `happy` 凝视中央公式 |
