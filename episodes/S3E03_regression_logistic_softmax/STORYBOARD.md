# S3E03 分镜与脚本蓝图 ·《回归与逻辑回归：从高尔顿的身高到 softmax》

- **频道**：钟形之外（`BeyondTheBell`）
- **集号**：`S3E03`（第三季《检验、因果与生命科学》第 3 集）
- **目录**：`episodes/S3E03_regression_logistic_softmax/`
- **目标时长**：约 10–11.5 分钟（12 场景，43 句旁白；1280×720 · 24fps · 纯黑无框 3B1B 风格）
- **视觉色板语义**：
  - `BLUE` `(123, 200, 255)`：数据观测 $X, y$ / 列空间 $\text{Col}(X)$ / 概率 $p$ / Softmax 基准分布
  - `GOLD` `(255, 199, 109)`：参数 $\beta$ / 回归线与斜率 / 线性预测子 $\eta = X\beta$ / 权重矩阵 $W$
  - `CORAL` `(247, 133, 128)`：残差 $e = y - \hat{y}$ / OLS 越界概率 / 病例对照截距偏移 / 高危临床风险
  - `MINT` `(116, 224, 176)`：正交投影 $\hat{y}$ / Sigmoid 曲线 / IRLS 二次收敛 / 比值比 $\text{OR}=e^\beta$ 不变性
  - `VIOLET` `(178, 152, 255)`：广义线性模型联结函数 $g(\mu)$ / 隐藏层表征 $h^{(\ell)}$ / 线性探针分界面

---

## 史料、文献与数值核验出处（全部经 `sim_check.py` 复算）

1. **高尔顿身高回归实验**：Francis Galton (1886), *Regression towards Mediocrity in Hereditary Stature*, *Journal of the Anthropological Institute of Great Britain and Ireland*, 15, 246–263。调查 **205 对中亲父母**（mid-parent，女性身高乘 1.08 折算）与 **928 名成年子女**，发现子女身高偏离人群均值的幅度平均约为父母偏离幅度的 **$2/3$**，由此命名统计学核心词 **Regression（回归）**。
2. **最小二乘法**：Adrien-Marie Legendre (1805) 首次发表，Carl Friedrich Gauss (1809, *Theoria Motus*) 给出概率论与正态误差下的极大似然奠基。
3. **Logit 与现代逻辑回归**：Joseph Berkson (1944, *JASA*) 命名 **logit**；David R. Cox (1958, *JRSSB*, 20(2), 215–242) 奠定现代二分类逻辑回归统计推断框架。
4. **广义线性模型（GLM）统一**：John A. Nelder & Robert W. M. Wedderburn (1972), *Generalized Linear Models*, *Journal of the Royal Statistical Society: Series A*, 135(3), 370–384, DOI: `10.2307/2344614`。用指数族 + 线性预测子 + 联结函数统一高斯、伯努利、泊松等回归并统一到 IRLS 求解。
5. **线性探针（Linear Probe）**：Guillaume Alain & Yoshua Bengio (2016), *Understanding intermediate layers using linear classifier probes*, `arXiv:1610.01644`。
6. **病例对照研究 OR 不变性**：Jerome Cornfield (1951, *JNCI*) 给出稀罕病比值比近似；Ross L. Prentice & Ronald Pyke (1979), *Logistic disease incidence models and case-control studies*, *Biometrika*, 66(3), 403–411, DOI: `10.1093/biomet/66.3.403`，严格证明回顾性病例对照采样下逻辑回归 MLE 的斜率估计完全一致，仅截距偏移 $\ln(\pi_1/\pi_0)$。
7. **Framingham 心脏研究多元逻辑回归**：Framingham Heart Study 始于 **1948 年**；Jeanne Truett, Jerome Cornfield & William Kannel (1967), *A multivariate analysis of the risk of coronary heart disease in Framingham*, *Journal of Chronic Diseases*, 20(7), 511–524，率先将多元逻辑回归大规模引入前瞻性心血管队列风险预测。
8. **历史肖像素材（Wikimedia Commons，全部公有领域）**：
   - `assets/gauss.jpg`：Carl Friedrich Gauss，Christian Albrecht Jensen 绘，1840 年油画，Public Domain（`File:Carl_Friedrich_Gauss_1840_by_Jensen.jpg`）。
   - `assets/galton.jpg`：Sir Francis Galton，Gustav Graef 绘，1882 年油画，Public Domain（`File:Sir_Francis_Galton_by_Gustav_Graef.jpg`）。
   - `assets/cox.jpg`：Sir David Cox，约 1980 年，National Cancer Institute / General Motors Cancer Research Foundation，Public Domain（`File:Nci-vol-8182-300_david_cox.jpg`）。
9. **教学数值仿真（`sim_check.py` 精确复算）**：
   - **高尔顿身高复现**（$n=928$，种子 `18860303`）：$r = 0.498$，OLS 斜率 `0.676`（贴合 $2/3 \approx 0.667$）；父母高出均值 `+4.0` 英寸，子女预测仅高 `+2.71` 英寸；方差分解 $r^2 = 24.8\%$ + 残差方差 $(1-r^2) = 75.2\% = 100\%$。
   - **最小二乘正交投影**：$\max|X^\top e| = 1.78 \times 10^{-15}$，勾股定理误差 $3.55 \times 10^{-15}$。
   - **一维二分类翻车 vs 逻辑回归 & IRLS**（$n=140$，种子 `20260303`）：OLS 在 $[-3, 3]$ 上预测出 `[-0.23, 1.05]` 非法概率；逻辑回归 $\hat\beta_0 = -0.818, \hat\beta_1 = 1.589$，$\text{OR} = e^{1.589} = 4.90$；海森特征值 `[-23.19, -9.72]` 严格负定；IRLS 仅 **6 步** 二次收敛将参数误差从 `1.79` 砸到 `1.86e-11`（第 7 步 `2.22e-16`）。
   - **Softmax 与 4 层 MLP 线性探针**（种子 `20260304`）：5 词 logits `[+3.4, +2.2, +1.5, +0.4, -0.3]` → Softmax 概率 `[65.6%, 19.7%, 9.8%, 3.3%, 1.6%]`；双螺旋真实 4 层 MLP 冻结线性探针测试准确率：输入层 `59.8%` → 第 1 层 `83.3%` → 第 2 层 `99.2%` → 第 3 层 `99.2%` → 第 4 层 `99.2%`。
   - **病例对照 OR 不变性**（$N=100,000$，患病率 `1.99%`，真实 $\text{OR} = 3.00$，1:1 抽取 500 病例 + 500 对照，种子 `20260305`）：全队列 $\hat\beta_0 = -4.349, \hat\beta_1 = 1.079, \widehat{\text{OR}} = 2.94$；病例对照 $\hat\beta_0 = -0.444$（实测偏移 `+3.905` vs 理论 $\ln(\pi_1/\pi_0) = +3.899$），而斜率 $\hat\beta_1 = 1.070$、$\widehat{\text{OR}} = 2.92$（95% CI `2.25–3.79`）纹丝不动。
   - **Framingham 风格 10 年冠心病队列**（$N=4,000$，456 例事件 `11.4%`，AUC = `0.756`，种子 `20260306`）：糖尿病 OR `2.53` (1.93–3.31)、当前吸烟 OR `1.98` (1.60–2.45)、年龄每+10岁 OR `1.86` (1.66–2.10)、收缩压每+20 OR `1.50` (1.33–1.68)、胆固醇每+40 OR `1.44` (1.29–1.61)；低危个体 10 年风险 `3.2%` vs 多重高危个体 `69.3%`。

---

## 逐幕分镜设计

### 第一幕 · 历史谜题与直觉冲突

#### 场景 1：`galton_hook` — 高尔顿的“向平庸回归”（4 步）
- **画面**：纯黑舞台三段百年历史时间轴（三幅公有领域真迹肖像）：
  - 节点 1（左）：1805/1809 Gauss 暖银油画肖像（`gauss.jpg`）+ “最小二乘法：误差平方最小”。
  - 节点 2（中）：1886 Francis Galton 暖银油画肖像（`galton.jpg`）+ “205 对父母 · 928 名子女 · 向平庸回归”。
  - 节点 3（右）：1958 David Cox 暖银肖像（`cox.jpg`）& 1972 Nelder-Wedderburn + “逻辑回归 → GLM → Softmax”。
- **小 σ**：`curious` → `explain` → `explain` → `eureka`。

#### 场景 2：`galton_paradox` — 为什么高父母的孩子更矮，人类却没越长越矮？（3 步）
- **画面**：
  - 左侧：928 名成年子女 vs 中亲身高的超采样散点图，45° 虚线（若完全继承 $y=x$）vs 金色回归实线（斜率 `0.676` $\approx 2/3$），标出高父母（+4 英寸）子女均值仅 +2.71 英寸。
  - 右侧：揭开百年悖论——斜率公式 $\hat\beta_1 = r\,\frac{s_y}{s_x} \approx \frac{2}{3} < 1$ 纯粹源于不完全相关；同步画出上下两段方差守恒条（解释方差 $r^2 = 24.8\%$ + 条件残差方差 $1-r^2 = 75.2\% = 100\%$），解释为何全人群身高分布稳态不变！
- **小 σ**：`curious` → `think` → `eureka`。

---

### 第二幕 · 3B1B 级几何可视化 + 严密公式推导

#### 场景 3：`ols_projection` — 最小二乘的几何灵魂：正交投影（4 步）
- **画面**：
  - 左侧：3B1B 风格立体斜视几何图——蓝灰色列空间平面 $\text{Col}(X)$、从原点射向空中的观测向量 $y$、垂直落下的珊瑚红残差向量 $e = y - \hat{y}$（带醒目直角符号 $\perp$）、以及平面内的薄荷绿正交投影 $\hat{y} = X\hat{\beta}$。
  - 右侧：三行零跳步矩阵推导逐拍点亮：
    1. 优化目标：$\min_\beta \|y - X\beta\|_2^2$
    2. 几何正交：$e \perp \text{Col}(X) \iff X^\top(y - X\hat\beta) = 0$
    3. 正规方程：$X^\top X \hat\beta = X^\top y \implies \hat\beta = (X^\top X)^{-1} X^\top y$，帽子矩阵 $H = X(X^\top X)^{-1}X^\top$。
- **小 σ**：`think` → `explain` → `explain` → `eureka`。

#### 场景 4：`logit_sigmoid_or` — 从直线翻车到 Logit、Sigmoid 与比值比（5 步）
- **画面**：
  - 左侧：140 例二分类散点（$y \in \{0, 1\}$），`step 0` 先画珊瑚红 OLS 直线冲出 $[0,1]$ 区间（左 `-0.23`、右 `+1.05` 红色警示区）；`step 2–4` 浮现优雅薄荷绿 Sigmoid 曲线 $p(x)=\sigma(\hat\beta_0 + \hat\beta_1 x)$，标注 $x$ 每增 1 单位，赔率放大 `4.90×`。
  - 右侧：三步空间映射桥与公式推导：
    1. 概率 $p \in (0,1) \longrightarrow$ 赔率 $\text{Odds} = \dfrac{p}{1-p} \in (0,+\infty) \longrightarrow$ 对数赔率 $\text{logit}(p) = \ln\dfrac{p}{1-p} = \beta^\top x \in (-\infty, +\infty)$
    2. 反解一步得 Sigmoid：$p(x) = \sigma(\beta^\top x) = \dfrac{1}{1 + e^{-\beta^\top x}}$
    3. 比值比绝杀：$\Delta x_j = +1 \implies \text{Odds}' = e^{\beta_j}\cdot\text{Odds}$，即 $\text{OR}_j = e^{\beta_j}$（本例 $e^{1.589} = 4.90$）。
- **小 σ**：`skeptical` → `think` → `explain` → `eureka` → `explain`。

#### 场景 5：`mle_irls_proof` — 零跳步推导：得分方程、凹海森与 IRLS 二次收敛（5 步 · 全集数学高潮！）
- **画面**：
  - 左侧四步零跳步微积分推导：
    1. 伯努利对数似然（负值即交叉熵）：$\ell(\beta) = \sum_{i=1}^n [y_i \ln p_i + (1-y_i)\ln(1-p_i)]$
    2. 利用 $\sigma'(z) = p(1-p)$ 消去分母，得分方程惊人同构：$\nabla_\beta \ell(\beta) = X^\top(y - p) = 0$（残差再一次垂直于列空间！）
    3. 二阶海森矩阵：$H(\beta) = -X^\top W X$，$W = \text{diag}(p_i(1-p_i)) \succ 0 \implies$ 严格凹函数，全局唯一极大值！
    4. 牛顿-拉夫逊一步化为 **IRLS**：$\beta^{(t+1)} = (X^\top W X)^{-1} X^\top W z$，$z = X\beta^{(t)} + W^{-1}(y - p)$。
  - 右侧：`step 2` 绘出 $(\beta_0, \beta_1)$ 严格凹对数似然等高线山峰 + 特征值 `(-23.2, -9.7) < 0`；`step 3–4` 动画绘制真实 IRLS 路径仅 **6 步** 从 $(0,0)$ 精准命中峰顶，下方同步展示对数误差柱/曲线从 `1.79` 二次坍缩到 `1.86e-11`！
- **小 σ**：`think` → `eureka` → `think` → `explain` → `eureka`。

#### 场景 6：`glm_unification` — 1972 广义线性模型（GLM）大统一（3 步）
- **画面**：纯黑无框三行大统一架构图（呼应 1972 Nelder & Wedderburn）：
  - 顶部统一骨架：$\text{线性预测子 } \eta = X\beta \xleftrightarrow{\text{联结函数 } g(\mu)=\eta} \text{指数族分布 } Y \sim \text{ExpFam}(\mu) \xrightarrow{\text{同一引擎}} \text{IRLS}$。
  - 下方三列优雅对齐（绝无卡片边框，纯极简细分割线与语义高亮）：
    - **线性回归**：高斯分布 $\mathcal{N}(\mu, \sigma^2)$｜恒等联结 $g(\mu)=\mu$｜连续数值（身高、血压）
    - **逻辑回归**：伯努利分布 $\text{Bern}(p)$｜对数赔率 $g(p)=\ln\frac{p}{1-p}$｜二分类与临床发病概率
    - **泊松回归**：泊松分布 $\text{Pois}(\lambda)$｜对数联结 $g(\lambda)=\ln\lambda$｜计数与发病率建模
- **小 σ**：`curious` → `explain` → `eureka`。

---

### 第三幕 · 穿越百年：大模型里的 Softmax 与线性探针

#### 场景 7：`ai_softmax` — 大模型输出层：Softmax 就是 K 分类逻辑回归（4 步）
- **画面**：
  - 左侧：Transformer 最终隐藏向量 $h \in \mathbb{R}^d$ 经线性投影 $W_{\text{vocab}} h$ 得到词表 logits $z_k$，再经 $\text{softmax}(z_k/\tau) = \dfrac{e^{z_k/\tau}}{\sum_j e^{z_j/\tau}}$ 变为下一词概率柱状图（真实算例：`概率 65.6%`、`模型 19.7%`、`分布 9.8%`、`矩阵 3.3%`、`随机 1.6%`），并在 `step 3` 演示温度系数 $\tau$ 缩放（低温变尖锐、高温变平缓）。
  - 右侧：两行精确代数证明 **$K=2$ 时 Softmax 严格退化为 Sigmoid**：分子分母同除 $e^{z_1}$ 即得 $\dfrac{1}{1+e^{-(z_2-z_1)}}$，彻底打通 1958 逻辑回归与现代大语言模型 LM Head！
- **小 σ**：`curious` → `explain` → `eureka` → `explain`。

#### 场景 8：`ai_linear_probe` — 线性探针：用逻辑回归透视深度网络黑箱（3 步）
- **画面**：呼应 Alain & Bengio (2016) `arXiv:1610.01644`，全部基于 `sim_check.py` 真实训练的 4 层 MLP 双螺旋数据：
  - 左图：原始 2D 输入空间纠缠的双螺旋点云 + 惨淡的逻辑回归线性分界（测试准确率仅 `59.8%`）。
  - 中图：4 层隐藏空间末端 2D 表征点云——原本缠死在一起的蓝/红螺旋被非线性隐藏层彻底展开，一条笔直薄荷绿逻辑回归超平面干净切开（准确率 `99.2%`）！
  - 右图：逐层冻结线性探针测试准确率柱/折线图（输入层 `59.8%` → 第 1 层 `83.3%` → 第 2–4 层 `99.2%`），揭示深度网络本质是在替最后一层逻辑回归把空间“揉直”！
- **小 σ**：`curious` → `think` → `eureka`。

---

### 第四幕 · 生物医药硬核主场 + 哲学收束

#### 场景 9：`case_control_or` — 病例对照研究的 OR 不变性奇迹（4 步）
- **画面**：呼应 Cornfield (1951) 与 Prentice & Pyke (1979)：
  - 左侧：100,000 人罕见病总体（患病率 `1.99%`）→ 1:1 回顾性抽样（500 病例 + 500 对照，比例飙到 `50%`）的采样流示意图 + 实测对比条：截距 $\hat\beta_0$ 从 `-4.35` 剧跳至 `-0.44`（偏移 `+3.91` 精准贴合理论 `+3.90`），而比值比 $\widehat{\text{OR}}$ 稳如磐石（全队列 `2.94` vs 病例对照 `2.92`）！
  - 右侧：三行贝叶斯零跳步证明：
    $$\ln\frac{P(Y=1\mid x, S=1)}{P(Y=0\mid x, S=1)} = \underbrace{\Big(\beta_0 + \ln\frac{\pi_1}{\pi_0}\Big)}_{\text{截距平移}} + \underbrace{\beta^\top x}_{\text{斜率与 OR 纹丝不动！}}$$
- **小 σ**：`curious` → `skeptical` → `think` → `eureka`。

#### 场景 10：`framingham_risk` — Framingham 心脏研究：临床风险评分的诞生（4 步）
- **画面**：致敬 1948 Framingham 心脏研究与 1967 Truett-Cornfield-Kannel 奠基论文，展示 4,000 例教学队列真实拟合结果：
  - 左侧：顶刊级 **Forest Plot（森林图）**（垂直虚线 $\text{OR}=1.0$），五条带 95% 置信区间横须的误差点清晰排列：
    - 糖尿病：`2.53` (1.93–3.31)
    - 当前吸烟：`1.98` (1.60–2.45)
    - 年龄 (每+10岁)：`1.86` (1.66–2.10)
    - 收缩压 (每+20)：`1.50` (1.33–1.68)
    - 胆固醇 (每+40)：`1.44` (1.29–1.61)
  - 右侧：个体 10 年冠心病风险 Sigmoid 曲线，高亮两名真实画像受试者：低危个体（45 岁无三高不吸烟）$\eta=-3.40 \to$ **`3.2%`** vs 多重高危个体（65 岁糖+烟+高血压+高血脂）$\eta=+0.81 \to$ **`69.3%`**；右下角紧凑嵌入 ROC 曲线微图与 **`AUC = 0.756`**。
- **小 σ**：`explain` → `explain` → `skeptical` → `eureka`。

#### 场景 11：`takeaway` — 一张蓝图，三个世界（2 步）
- **画面**：三列无框极简总结（数学基石：正交投影 → Logit/IRLS → GLM 统一｜AI 与大模型：LM Head Softmax 与逐层线性探针｜生物医药：病例对照 OR 不变性与 Framingham 心血管风险评分），下方预告下一集 S3E04《生存分析：失访的人为什么不能删？》。
- **小 σ**：`explain` → `curious`。

#### 场景 12：`outro` — 哲学收束（2 步）
- **画面**：纯黑全屏极简留白金句：
  > **“从一把直尺投影复杂世界，到一条 S 曲线度量生命风险；**
  > **最朴素的线性结构，往往藏在最深邃智能的最后一公里。”**
  下方极细分割线与 `钟形之外 · BeyondTheBell · S3E03`。
- **小 σ**：`happy`。
