# S3E04 分镜与脚本蓝图 ·《生存分析：失访的人为什么不能删？》

- **频道**：钟形之外（`BeyondTheBell`）
- **集号**：`S3E04`（第三季《检验、因果与生命科学》第 4 集）
- **目录**：`episodes/S3E04_survival_analysis/`
- **目标时长**：约 11–12.5 分钟（12 场景，43 句旁白；1280×720 · 24fps · 纯黑无框 3B1B 风格）
- **视觉色板语义**：
  - `BLUE` `(123, 200, 255)`：生存函数 $S(t)$ / 在风险人数 $n_j$ / 基准风险 $h_0(t)$ / 化疗对照组
  - `CORAL` `(247, 133, 128)`：终点事件 $d_j$ / 瞬时风险 $h(t)$ / 弹孔与删失偏误 / 高风险组（$\text{HR}>1$）
  - `GOLD` `(255, 199, 109)`：右删失 `+` 标记 / 失访与研究截止 / 中位生存期 / 风险比 $\text{HR}$
  - `MINT` `(116, 224, 176)`：Kaplan-Meier $\hat{S}(t)$ / 免疫治疗组（帕博利珠单抗） / 偏似然消元 $h_0(t_j)$ / 引擎装甲
  - `VIOLET` `(178, 152, 255)`：累积风险 $H(t)$ / 偏似然 $L_p(\beta)$ / AI 与大模型 `<EOS>` 风险模型 / RMST 面积

---

## 史料、文献与数值核验出处（全部经 `sim_check.py` 复算）

1. **二战沃德与轰炸机弹孔**：Abraham Wald (1943)，哥伦比亚大学统计研究组（Columbia SRG）备忘录 *A Method of Estimating Plane Vulnerability Based on Damage of Survivors*，后由 Marc Mangel & Francisco J. Samaniego (1984, *JASA*, 79(386), 259–267, DOI: `10.1080/01621459.1984.10478038`) 公开整理发表。
2. **Kaplan-Meier 乘积极限估计**：Edward L. Kaplan & Paul Meier (1958, *JASA*, 53(282), 457–481, DOI: `10.1080/01621459.1958.10501452`)，*Nonparametric Estimation from Incomplete Observations*。两人原本各自独立投稿至 *JASA*，经编辑 John Tukey 居中撮合历时四年合为一篇，成为现代统计学最高引论文之一。
3. **Cox 比例风险模型与偏似然**：Sir David R. Cox (1972, *JRSSB*, 34(2), 187–220, DOI: `10.1111/j.2517-6161.1972.tb00899.x`)，*Regression Models and Life-Tables*；偏似然严格形式化见 Cox (1975, *Biometrika*)。
4. **KEYNOTE-024 肿瘤免疫三期临床试验**：
   - 首发主终点报告：Martin Reck et al. (2016, *New England Journal of Medicine*, 375:1823–1833, DOI: `10.1056/NEJMoa1606774`)。入组 **305 例** PD-L1 TPS $\ge 50\%$ 转移性非小细胞肺癌（NSCLC）初治患者（帕博利珠单抗组 **154 例** vs 含铂化疗组 **151 例**）。主终点无进展生存期（PFS）：中位 **10.3 个月** vs **6.0 个月**，**HR = 0.50**（95% CI 0.37–0.68，$P < 0.001$）。
   - 五年长期随访更新：Martin Reck et al. (2021, *Journal of Clinical Oncology*, 39(21):2339–2349, DOI: `10.1200/JCO.21.00174`)。总生存期（OS）：中位 **26.3 个月** vs **13.4 个月**，**HR = 0.62**（95% CI 0.48–0.81）；5 年（60 个月）OS 率 **31.9%** vs **16.3%**（尽管化疗组有效交叉至抗 PD-(L)1 治疗的比例高达 **66.0%**）。
5. **历史肖像素材（Wikimedia Commons）**：
   - `assets/wald.jpg`：Abraham Wald，由 Konrad Jacobs 摄于 Oberwolfach 数学研究所照片库，引自 Wikimedia Commons（`File:Abraham_Wald.jpg`，CC BY-SA 2.0 DE）。
   - `assets/cox.jpg`：Sir David R. Cox，1980 年由 General Motors Cancer Research Foundation 捐赠、美国国家癌症研究所（NCI / NIH）发布，引自 Wikimedia Commons（`File:Nci-vol-8182-300_david_cox.jpg`，Public Domain）。
6. **教学数值仿真（`sim_check.py` 精确复算）**：
   - **10 人手算队列**（24 个月随访，5 起事件 + 5 例右删失）：
     - `t=3`：$n=10, d=1 \Rightarrow \hat{S}=0.900$；`t=5+`（删失）→ $n$ 降至 8；
     - `t=7`：$n=8, d=1 \Rightarrow \hat{S}=0.788$（精确 `0.7875`）；`t=9+`（删失）→ $n$ 降至 6；
     - `t=12`：$n=6, d=2 \Rightarrow \hat{S}=0.525$；`t=15+`（删失）→ $n$ 降至 3；
     - `t=18`：$n=3, d=1 \Rightarrow \hat{S}=0.350$（SE `0.185`），KM 中位生存期 = **`18.0` 个月**；`t=21+, 24+`（研究截止）。
     - 若删掉 5 例删失患者：中位跌至 **`12.0` 个月**，$t=18$ 时生存率错算为 **`0.0%`**。
   - **2,000 人删失偏误模拟**（真实指数分布中位 `18.0` 月，真实 24 月生存率 `39.7%`；24 月截止 + 独立随机失访 → 981 起事件、1,019 例右删失，删失率 `51.0%`）：
     - 直接删掉失访/截止者：中位暴跌至 **`7.9` 个月**，24 月生存率错成 `0.0%`；
     - 把删失者当成全程存活：24 月生存率虚高至 **`51.0%`**（中位推过 `24+` 月）；
     - Kaplan-Meier：中位 **`17.6` 个月**，24 月生存率 **`39.0%`**，紧贴真实值。
   - **1,000 人 Cox 偏似然牛顿法拟合**（双组 Weibull 模拟，真实 $\beta = -\ln 2 = -0.693$，真实 $\text{HR} = 0.50$，634 起事件）：
     - 极大化偏对数似然 $\ell_p(\beta)$ 还原 $\hat{\beta} = -0.750 \pm 0.082$，$\widehat{\text{HR}} = 0.472$（95% CI `0.40–0.55`），精准包住真实值 `0.50`。
   - **大模型 `<EOS>` 离散风险函数演示**：简答模式中位长度 `24` tokens，深度推理（CoT）模式中位长度 `51` tokens。
   - **非比例风险交叉曲线与 RMST(60m) 教学模拟**：两组在 `20.0` 个月发生曲线交叉，5 年限制性平均生存时间 $\text{RMST}_A = 26.5$ 个月 vs $\text{RMST}_B = 31.2$ 个月，净获益 $\Delta\text{RMST} = +4.7$ 个月。

---

## 逐幕分镜设计

### 第一幕 · 历史谜题与直觉冲突

#### 场景 1：`wald_bomber` — 弹孔、幸存者与右删失（4 步）
- **画面**：
  - `step 0–2`：左侧超采样矢量绘制俯视 B-17 轰炸机轮廓（机翼与机身布满珊瑚红弹孔；`step 1` 点亮引擎与驾驶舱的薄荷绿装甲保护框）；右侧同步呈现 1943 哥伦比亚 SRG 沃德的逆向洞察，并在 `step 2` 映射到医学随访里的镜像难题——**右删失（Right Censoring）**。
  - `step 3`：三段百年历史时间轴：1943 亚伯拉罕·沃德（`wald.jpg`）→ 1958 卡普兰 · 迈耶（极简 KM 阶梯+删失符号矢量徽章）→ 1972 大卫·考克斯（`cox.jpg`）。
- **小 σ**：`curious` → `eureka` → `think` → `explain`。

#### 场景 2：`censoring_trap` — 失访的人为什么不能删？（4 步）
- **画面**：
  - 左侧：10 位患者 24 个月随访泳道图（Swimmer Plot），每条时间轴标清珊瑚红实心事件圆点与金色 `+` 右删失标记（中途失访 / 研究截止），一眼看懂什么叫“只知道他活过了 $C_i$”。
  - 右侧：`step 1–3` 展开 2,000 人队列模拟对比曲线（真实 `18.0` 月 / `39.7%`）：
    - 珊瑚红曲线「直接删掉失访者」：中位暴跌至 `7.9` 月；
    - 琥珀金曲线「当成全程存活」：24 月生存率虚高至 `51.0%`；
    - 薄荷绿曲线「Kaplan-Meier 保留至失访前」：`17.6` 月 / `39.0%` 严丝合缝贴合真值！
- **小 σ**：`explain` → `skeptical` → `skeptical` → `eureka`。

---

### 第二幕 · 3B1B 级几何可视化 + 严密公式推导

#### 场景 3：`survival_hazard` — 生存函数与瞬时风险率（4 步）
- **画面**：左右双舞台：
  - 左侧：从生存函数 $S(t)=P(T>t)$ 出发，零跳步推出风险函数定义 $h(t)=\lim_{\Delta t\to 0^+}\frac{P(t\le T<t+\Delta t\mid T\ge t)}{\Delta t}=\frac{f(t)}{S(t)}$，再经 $f(t)=-S'(t) \Rightarrow h(t)=-\frac{d}{dt}\ln S(t)$，积分瞬间解出黄金恒等式 $S(t)=\exp\!\big(-\int_0^t h(u)\,du\big) = e^{-H(t)}$。
  - 右侧：上下联动双图——上排画出三种风险率 $h(t)$（蓝色恒定指数、珊瑚红老化上升、薄荷绿术后早期高危后下降），下排同步画出对应的生存曲线 $S(t)$。
- **小 σ**：`curious` → `think` → `explain` → `eureka`。

#### 场景 4：`km_derivation` — Kaplan-Meier 乘积极限推导（4 步）
- **画面**：
  - 上半区：时间轴闯关链条可视化（$t_0 \to t_1 \to t_2 \to \dots \to t_k$），展示每关在风险人数 $n_j$、出事人数 $d_j$ 与中途悄然退出但不触发下跌的金色删失 `+`。
  - 下半区：三行零跳步推导：
    1. 条件概率链式法则：$S(t_k) = \prod_{j=1}^k P(T > t_j \mid T > t_{j-1})$
    2. 经验闯关概率：$\hat{S}(t) = \prod_{t_j \le t}\!\left(1 - \dfrac{d_j}{n_j}\right)$
    3. 非参数极大似然（NPMLE）验证：最大化 $\prod_j (1-q_j)^{n_j-d_j} q_j^{d_j}$ 即得 $\hat{q}_j = d_j/n_j$。
- **小 σ**：`curious` → `think` → `explain` → `eureka`。

#### 场景 5：`km_walkthrough` — 手算演练：10 人队列画阶梯（4 步）
- **画面**：
  - 左侧：完整超采样绘制 10 人队列的 Kaplan-Meier 阶梯曲线（含金色 `+` 删失刻度、横向 0.50 中位虚线与 `18.0` 月锚点），`step 2` 铺开 Greenwood 95% 置信区间半透明带，`step 3` 叠加珊瑚红“删掉失访者”错误阶梯（中位 `12.0` 月、末尾砸到 `0%`）。
  - 右侧：同步逐行点亮精简计算表（$t, n_j, d_j, c_j, \hat{S}(t)$），并在 `step 2` 展示 Greenwood 方差公式 $\widehat{\text{Var}}(\hat{S}(t))=\hat{S}(t)^2\sum_{t_j\le t}\frac{d_j}{n_j(n_j-d_j)}$，提醒尾部 $n_j$ 骤减时置信带变宽。
- **小 σ**：`explain` → `explain` → `think` → `eureka`。

#### 场景 6：`cox_model` — Cox 比例风险模型：拆开时间与特征（4 步）
- **画面**：
  - 左侧：1972 年 David Cox 方程居中点亮 $h(t\mid x)=h_0(t)\exp(\beta^\top x)$，用颜色清晰拆分“只随时间变的基准风险 $h_0(t)$”与“只随特征变的倍率 $e^{\beta^\top x}$”；随后展示两个体相除时 $h_0(t)$ 消去，导出恒定风险比 $\text{HR}=e^{\beta^\top(x_1-x_2)}$。
  - 右侧：在 $S(t)=S_0(t)^{\text{HR}}$ 关系下绘制三条对比曲线（$\text{HR}=0.50$ 薄荷绿、$\text{HR}=1.00$ 冰蓝、$\text{HR}=2.00$ 珊瑚红），并在底部点出常见误区：**$\text{HR}=0.50$ 是瞬时风险减半，并不总等于中位生存期翻倍**。
- **小 σ**：`curious` → `explain` → `eureka` → `skeptical`。

#### 场景 7：`cox_partial_likelihood` — 偏似然绝杀：不知 $h_0(t)$ 怎么估 $\beta$？（4 步 · 数学高潮）
- **画面**：左右双舞台：
  - 左侧：三行零跳步偏似然推导：
    1. 事件时刻 $t_j$ 的条件概率：$P(i \text{ 出事}\mid \mathcal{R}(t_j))=\dfrac{h(t_j\mid x_i)}{\sum_{\ell\in\mathcal{R}(t_j)}h(t_j\mid x_\ell)}$
    2. 代入 Cox 模型，**薄荷绿斜杠动画上下消去 $h_0(t_j)$**！得到 $\dfrac{e^{\beta^\top x_i}}{\sum_{\ell\in\mathcal{R}(t_j)}e^{\beta^\top x_\ell}}$
    3. 连乘所有事件时刻得偏似然 $L_p(\beta)$ — 惊人等价：**每个事件时刻恰好是在风险集 $\mathcal{R}(t_j)$ 上的 Softmax 交叉熵！**
  - 右侧：1,000 人模拟队列（634 事件，真实 $\beta=-0.693$）的偏对数似然凹曲线 $\ell_p(\beta)$，牛顿法登顶 $\hat{\beta}=-0.750\pm 0.082$（$\widehat{\text{HR}}=0.472$，95% CI `0.40–0.55` 精准覆盖真值 `0.50`）。
- **小 σ**：`think` → `think` → `eureka` → `eureka`。

---

### 第三幕 · 穿越百年：AI、大模型与工程里的生存分析

#### 场景 8：`ai_survival` — 从用户留存、GPU 寿命到大模型 `<EOS>` 风险（4 步）
- **画面**：
  - 左侧：大模型解码 `<EOS>` 离散风险曲线联动图——上排画 $h(t)=P(\text{EOS}_t\mid L\ge t)$（简答模式在 22 token 附近飙升 vs 深度推理 CoT 在 48 token 附近上升），下排同步画出序列生存概率 $S(t)=\prod_{s=1}^t(1-h(s))$（中位长度 `24` vs `51` tokens）。
  - 右侧：三大 AI 与工程映射逐拍展开：
    1. 用户留存与万卡集群 GPU 故障寿命预测（未宕机机器 = 右删失）；
    2. LLM 自回归解码终止概率 $p_t(\text{EOS}) \equiv h(t)$；
    3. DeepSurv / 多模态病理大模型：用神经网络 $f_\theta(x)$ 替换 $\beta^\top x$，端到端优化负对数 Cox 偏似然！
- **小 σ**：`curious` → `explain` → `eureka` → `eureka`。

---

### 第四幕 · 生物医药硬核主场 + 哲学收束

#### 场景 9：`keynote024_clinical` — 肿瘤免疫实战：KEYNOTE-024 的 OS、PFS 与 HR（4 步）
- **画面**：
  - 左侧：基于 Reck 等（NEJM 2016 / JCO 2021）已发表里程碑锚点教学重建的 KEYNOTE-024 五年总生存（OS）KM 曲线（薄荷绿：帕博利珠单抗 $n=154$；冰蓝：含铂化疗 $n=151$），标注中位线（`26.3` vs `13.4` 月）与 60 个月 5 年生存平台（`31.9%` vs `16.3%`）。
  - 右侧：逐拍点亮四大临床核心指标：
    - 2016 NEJM 主终点 **PFS**：中位 `10.3` vs `6.0` 月，**HR = 0.50**（95% CI 0.37–0.68，$P<0.001$）；
    - 2021 JCO 五年更新 **OS**：中位 `26.3` vs `13.4` 月，**HR = 0.62**（95% CI 0.48–0.81）；
    - 尽管化疗组有效交叉率达 **66.0%**，5 年 OS 率仍接近翻倍（`31.9%` vs `16.3%`）；
    - 引出免疫治疗特有挑战：延迟起效与长尾平台对比例风险假设的考验。
- **小 σ**：`explain` → `explain` → `eureka` → `think`。

#### 场景 10：`ph_check_rmst` — 比例风险失效时怎么办？交叉曲线与 RMST（3 步）
- **画面**：
  - 左侧：经典非比例风险交叉生存曲线（教学模拟：前期风险高、后期长尾反超，在 `20.0` 个月交叉），`step 2` 用半透明薄荷绿/紫罗兰填充 60 个月曲线下面积可视化 **RMST**！
  - 右侧：
    - `step 1`：上方展示 $\log(-\log \hat{S}(t))$ 对 $\log t$ 诊断小图——两条线不再平行而是交叉，直接宣告比例风险假设破产；
    - `step 2`：下方亮出破局公式 $\text{RMST}(\tau)=\int_0^\tau S(t)\,dt$，直接算出 5 年内两组平均生存时间 `26.5` vs `31.2` 月（净获益 **`+4.7` 个月**），与 KM、Cox 组成现代临床生存分析铁三角。
- **小 σ**：`skeptical` → `think` → `eureka`。

#### 场景 11：`takeaway` — 一张蓝图，三个世界（2 步）
- **画面**：三列无框极简总结（数学基石：右删失 $n_j$ → KM 乘积极限 → Cox 偏似然消元 | AI 与工程：留存/GPU 寿命、LLM `<EOS>` 风险与 DeepSurv | 生物医药：KEYNOTE-024 的 PFS/OS/HR 与 RMST），下方预告下一集 S3E05《Bootstrap 与置换检验：用数据自己给自己估误差》。
- **小 σ**：`explain` → `curious`。

#### 场景 12：`outro` — 哲学收束（2 步）
- **画面**：纯黑全屏极简留白金句：
  > **“没有走完的故事，不是无效的数据；**
  > **生存分析教会我们，在时间尚未落幕时，依然诚实地丈量生命。”**
  下方极细分割线与 `钟形之外 · BeyondTheBell · S3E04`。
- **小 σ**：`happy`。
