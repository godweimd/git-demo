# S3E07 分镜与脚本蓝图 ·《自适应临床试验与多臂老虎机》（第三季终章）

- **频道**：钟形之外（`BeyondTheBell`）
- **集号**：`S3E07`（第三季《检验、因果与生命科学》第 7 集 · 季终集）
- **目录**：`episodes/S3E07_adaptive_trials_bandits/`
- **目标时长**：约 12–13.5 分钟（12 场景，42 句旁白；1280×720 · 24fps · 纯黑无框 3B1B 风格）
- **视觉色板语义**：
  - `BLUE` `(123, 200, 255)`：置信上界 UCB / 探索奖励项 $\sqrt{2\ln t/N_a}$ / 对照组与临床平台框架
  - `GOLD` `(255, 199, 109)`：最优臂 $\mu^*$ / 乐观顶棚 / 关键定理与历史里程碑
  - `CORAL` `(247, 133, 128)`：累积遗憾 $R(T)$ / 次优间隙 $\Delta_a$ / 固定试验浪费与 ECMO 警示
  - `MINT` `(116, 224, 176)`：汤普森采样（Thompson Sampling）/ Beta 后验胜出 / 约束 RAR 获益与 I-SPY 2 毕业
  - `VIOLET` `(178, 152, 255)`：Lai–Robbins KL 信息论下界 / 上下文大模型路由 / MCTS 推理搜索

---

## 史料、文献与数值核验出处（全部经 `sim_check.py` 复算）

1. **1933 汤普森采样起源与多臂老虎机奠基**：
   - William R. Thompson (1933, *Biometrika*, 25(3–4), 285–294, DOI: `10.1093/biomet/25.3-4.285`), *On the likelihood that one unknown probability exceeds another in view of the evidence of two samples*：首次提出按后验概率动态分配临床受试者的贝叶斯自适应原则。
   - Herbert Robbins (1952, *Bulletin of the American Mathematical Society*, 58(5), 527–535), *Some aspects of the sequential design of experiments*：正式抽象出“多臂老虎机（Multi-Armed Bandit）”序贯决策与探索-利用权衡。
   - Tze Leung Lai & Herbert Robbins (1985, *Advances in Applied Mathematics*, 6(1), 4–22, DOI: `10.1016/0196-8858(85)90002-8`), *Asymptotically efficient adaptive allocation rules*：证明随机多臂老虎机不可逾越的 KL 散度对数遗憾下界。
   - Peter Auer, Nicolò Cesa-Bianchi & Paul Fischer (2002, *Machine Learning*, 47, 235–256, DOI: `10.1023/A:1013689704352`), *Finite-time Analysis of the Multiarmed Bandit Problem*：提出基于 Hoeffding 不等式的 UCB1 算法及有限时间对数遗憾界。
   - Olivier Chapelle & Lihong Li (2011, *NeurIPS 24*), *An Empirical Evaluation of Thompson Sampling*：在互联网广告与新闻推荐上实证复活沉睡 78 年的汤普森采样。
   - Shipra Agrawal & Navin Goyal (2012, *COLT* / 2013, *AISTATS*), *Analysis of Thompson Sampling for the Multi-armed Bandit Problem*：严格证明汤普森采样同样达到渐近最优的 Lai–Robbins 对数遗憾界。
2. **多臂老虎机理论验证与 5,000 轮竞技场仿真（`sim_check.py`, 种子 `20260701`）**：
   - 三臂伯努利老虎机真实有效率 $\mu = [0.65,\, 0.45,\, 0.30]$，次优间隙 $\Delta = [0.20,\, 0.35]$，对应 KL 散度 $D_{\text{KL}}(\nu_a\|\nu^*) = [0.08312,\, 0.25325]$，Lai–Robbins 渐近系数 $3.7883$。
   - 150 次重复、$T = 5,000$ 轮实测平均累积遗憾与最优臂占比：
     - **固定 1:1:1 RCT**：累积遗憾 **`916.5`**（线性暴涨），最优臂占比 **`33.3%`**；
     - **纯贪心（每臂各试 3 次）**：累积遗憾 **`170.4`**（锁死次优臂线性发散），最优臂占比 **`84.5%`**；
     - **$\varepsilon$-贪心（$\varepsilon=0.10$）**：累积遗憾 **`100.9`**（长期线性拖尾），最优臂占比 **`92.5%`**；
     - **UCB1**：累积遗憾 **`85.6`**（对数弯折稳健反超 $\varepsilon$-贪心），最优臂占比 **`93.0%`**；
     - **汤普森采样（Beta 共轭）**：累积遗憾仅 **`17.5`**，最优臂占比高达 **`98.6%`**！
   - Beta 共轭演化轨迹（种子 `20261001`）：从 $t=0$ 全臂 $\text{Beta}(1,1)$，经 $t=15$、$t=60$ 演化到 $t=200$ 时，最优臂收敛为抽中 `171` 次的瘦高尖峰（$\text{Beta}(110,63)$），两条次优臂分别抽中 `21` 次与 `8` 次，三峰自然错开。
3. **AI 与大模型在线路由仿真（`sim_check.py`, 种子 `20260703`）**：
   - 呼应 RouteLLM（Ong et al., 2025, *ICLR*）与上下文多臂老虎机在线路由架构，2,000 条三档难度请求（简单 60% / 中等 25% / 困难 15%）在 8B / 70B / 旗舰三层模型间路由：
     - 全走旗舰大模型：质量 **`94.2%`**，推理成本 **`100.0%`**；
     - 全走 8B 小模型：成本仅 **`5.0%`**，但质量暴跌至 **`74.9%`**；
     - 上下文汤普森采样路由器：质量稳守 **`92.0%`**，推理成本降至 **`24.5%`**（直省 **`75.5%`** 算力；分流比 8B `52.5%` / 70B `34.2%` / 旗舰 `13.3%`）。
4. **临床自适应随机化对比仿真与真实试验里程碑**：
   - 300 例三臂抗癌试验仿真（`sim_check.py`, 种子 `20260704`，400 次重复，真实有效率：对照 `25%` / 药 A `30%` / 药 B `50%`）：
     - **固定 1:1:1 RCT**：最优臂 B 分得 `100.0` 人，总有效 `104.7` 人，检验效能（Power）`91.8%`；
     - **无约束纯汤普森采样**：最优臂 B 飙至 `250.3` 人，总有效 `138.4` 人，但对照组暴跌至 `20.9` 人，检验效能腰斩至 **`55.0%`**；
     - **约束贝叶斯 RAR（30 人热身 + 20% 对照保底 + Thall–Wathen 幂次缓释）**：最优臂 B 分得 **`160.8`** 人，总有效 **`118.1`** 人（比固定试验多救 `+13.4` 人），对照组稳守 `64.3` 人，检验效能仍高达 **`86.5%`**！
   - **1985 新生儿 ECMO 警示案例**：R. H. Bartlett et al. (1985, *Pediatrics*, 76(4), 479–487)，采用激进“赢家继续（Play-the-Winner）”设计，12 例重症呼吸衰竭新生儿中 **11 例入 ECMO 全部存活、仅 1 例入常规对照并死亡**，因对照组样本量跌至 1 引发广泛统计争议。
   - **I-SPY 2 乳腺癌自适应平台试验**（Barker, Esserman & Donald Berry 架构，10 种分子亚型，主终点病理完全缓解率 pCR，达到 **85%** 贝叶斯预测三期成功率即“毕业”）：
     - **帕博利珠单抗组**：R. Nanda et al. (2020, *JAMA Oncology*, 6(5), 676–684, DOI: `10.1001/jamaoncol.2019.6650`)，自适应入组 **69 例**实验组 vs **181 例**同期对照，三阴性乳腺癌（TNBC）估计 pCR 由 **`22%`** 飙升至 **`60%`**，HR+/HER2- 亚型由 **`13%`** 提升至 **`30%`**，双双提前毕业。
     - **奈拉替尼组**：J. W. Park et al. (2016, *NEJM*, 375(1), 11–22, DOI: `10.1056/NEJMoa1513750`)，入组 **115 例**实验组 vs **78 例**对照，在 HER2+/HR- 亚型将估计 pCR 由 **`33%`** 提升至 **`56%`** 成功毕业。
5. **素材说明**：本集视觉主体全部采用 `cinekit` 3× 超采样矢量装置、Beta 共轭演化曲面、置信上界动画与平台临床拓扑图；时间轴中复用 `S3E04_survival_analysis/assets/wald.jpg`（Abraham Wald，序贯分析奠基人，Konrad Jacobs 摄，CC BY-SA 2.0 DE）与 `S2E03_bayes_prior_regularization/assets/laplace.jpg`（Pierre-Simon Laplace，公有领域）作为贝叶斯与序贯分析的思想先驱徽章，1933 Thompson 与 1952 Robbins 采用极简论文年代徽章呈现（严守无开放许可绝不滥用网络肖像的原则）。

---

## 逐幕分镜设计

### 第一幕 · 历史谜题与直觉冲突

#### 场景 1：`thompson_1933` — 1933 沉睡八十年的论文（4 步）
- **画面**：
  - `step 0–2`：左侧动态绘制传统 1:1 临床分配天平（一边新药绿光亮起，硬币却仍在机械地把一半危重患者送进弱效旧方案），随后浮现 1933 年 *Biometrika* 论文卡片与汤普森“按后验最优概率分配”的核心方程 $P(A_t=a)=\Pr(\theta_a=\max_j\theta_j\mid\mathcal{D}_{t-1})$；右侧呈现临床伦理悖论与沉睡八十年的历史伏笔。
  - `step 3`：横贯屏幕的百年多臂老虎机里程碑时间轴：1933 Thompson → 1952 Robbins → 1985 Lai & Robbins → 2002 Auer UCB1 → 2011 互联网复活与 I-SPY 2 抗癌平台。
- **小 σ**：`curious` → `skeptical` → `eureka` → `explain`。

#### 场景 2：`explore_exploit` — 探索与利用：多臂老虎机与累积遗憾（4 步）
- **画面**：
  - 左侧：三台极简 3B1B 发光矢量“单臂老虎机 / 候选疗法”（Arm 1 真实 $\mu_1=0.65$ 金色、Arm 2 $\mu_2=0.45$ 冰蓝、Arm 3 $\mu_3=0.30$ 珊瑚红），带动态拉杆与问号隐藏遮罩，直观演化“纯贪心锁死次优”与“固定 1:1:1 浪费三分之二”。
  - 右侧：定义次优间隙 $\Delta_a = \mu^* - \mu_a$ 与累积遗憾分解恒等式：
    $$R(T) = T\mu^* - \mathbb{E}\!\left[\sum_{t=1}^T X_{A_t,t}\right] = \sum_{a:\Delta_a>0}\Delta_a\,\mathbb{E}[N_a(T)]$$
    点明目标：让次优臂拉动次数 $\mathbb{E}[N_a(T)]$ 增长得越慢越好！
- **小 σ**：`curious` → `skeptical` → `think` → `eureka`。

---

### 第二幕 · 3B1B 级几何可视化 + 严密公式推导

#### 场景 3：`lai_robbins_limit` — 信息论天花板：Lai–Robbins 对数遗憾下界（3 步）
- **画面**：
  - 左侧：对比两组伯努利分布曲线与 KL 散度几何面积——次优臂 2（$0.45$ vs $0.65$，$D_{\text{KL}}=0.083$，极其接近、难辨真假）与次优臂 3（$0.30$ vs $0.65$，$D_{\text{KL}}=0.253$，差异悬殊、一眼看穿）。
  - 右侧：写出 1985 Lai–Robbins 渐近下界公式：
    $$\liminf_{T\to\infty}\frac{\mathbb{E}[R(T)]}{\ln T}\ge \sum_{a:\Delta_a>0}\frac{\Delta_a}{D_{\text{KL}}(\nu_a\|\nu^*)}$$
    并解释为何不可能做到 $O(1)$：任何次优臂若拉得少于 $\frac{\ln T}{D_{\text{KL}}}$ 次，算法就无法排除它其实是最优臂的可能！
- **小 σ**：`think` → `explain` → `eureka`。

#### 场景 4：`ucb_derivation` — 面对不确定保持乐观：UCB1 零跳步推导（4 步 · 数学高潮 1）
- **画面**：
  - 左侧：三行零跳步从 Hoeffding 不等式推到 UCB1：
    1. $P(\mu_a - \hat\mu_a \ge \varepsilon) \le e^{-2N_a\varepsilon^2}$
    2. 令失败率 $\delta = t^{-4} \implies \varepsilon = \sqrt{\dfrac{2\ln t}{N_a(t)}}$
    3. $\text{UCB}_a(t) = \underbrace{\hat\mu_a(t)}_{\text{利用}} + \underbrace{\sqrt{\dfrac{2\ln t}{N_a(t)}}}_{\text{探索奖励}}$
  - 右侧：**三臂“乐观屋顶”动态柱状置信区间图**——Arm 1 均值高但拉得多（窄置信条），Arm 2 样本少（高高耸起的冰蓝探索屋顶暂时顶过 Arm 1），让观众亲眼看见“乐观原则”如何自动驱动探索！
- **小 σ**：`curious` → `think` → `eureka` → `explain`。

#### 场景 5：`ucb_regret_proof` — 三行绝杀：UCB1 有限时间对数遗憾证明（4 步 · 数学高潮 2）
- **画面**：
  - 左侧：完整三行不等式链条（零跳步）：
    1. 若好事件成立且选了次优臂 $a$：$\mu_a + 2r_a \ge \hat\mu_a + r_a \ge \hat\mu^* + r^* \ge \mu^*$
    2. 移项平方立得锁死门槛：$2\sqrt{\dfrac{2\ln T}{N_a}} \ge \Delta_a \implies N_a(T) \le \dfrac{8\ln T}{\Delta_a^2}$
    3. 补上越界尾项 $\sum_{t=1}^\infty 2t^{-2} = \frac{\pi^2}{3}$，汇总得出 Auer et al. (2002) 有限时间对数界！
  - 右侧：**置信宽度撞穿 $\Delta_a$ 红线的锁死几何图**——展示 $2\sqrt{2\ln T/N_a}$ 随 $N_a$ 增大沿双曲线急速下坠，一旦跌破水平红线 $\Delta_a$，次优臂的乐观屋顶再也摸不到 $\mu^*$，被数学彻底封印！
- **小 σ**：`think` → `eureka` → `eureka` → `explain`。

#### 场景 6：`thompson_sampling` — 汤普森采样：Beta 共轭后验的优雅之舞（4 步 · 数学高潮 3）
- **画面**：
  - 左侧：Beta-二项共轭更新方程与两步极简算法：
    - 先验 $\text{Beta}(1,1) \xrightarrow{S_a\text{胜},\,F_a\text{负}} \text{Beta}(1+S_a,\,1+F_a)$
    - ① 各抽一个随机样本 $\tilde\theta_a \sim \text{Beta}(1+S_a, 1+F_a)$；② 选最大值 $A_t = \arg\max_a \tilde\theta_a$
    - 等价律：$P(A_t=a) = P(\theta_a = \max_j\theta_j \mid \text{data})$，无需算任何复杂多重积分！
  - 右侧：**四阶段动态 Beta 概率密度演化图**（由 `sim_check.py` 真实轨迹 $t=0 \to 15 \to 60 \to 200$ 驱动）：三条曲线从完全重叠的平顶均匀分布，逐步收束成 Arm 1 的瘦高薄荷绿尖峰（$n=171$）与次优臂的扁平残峰（$n=15, 14$），采样垂线动画跃动！
- **小 σ**：`curious` → `explain` → `eureka` → `eureka`。

#### 场景 7：`bandit_arena_sim` — 五千轮竞技场：固定试验 vs 贪心 vs UCB1 vs 汤普森（3 步）
- **画面**：
  - 左侧：150 次重复、$T=5,000$ 轮真实仿真累积遗憾曲线（对数纵轴或清晰分区线性纵轴，突出线性 vs 对数的天壤之别）：固定 1:1:1 RCT 直线冲到 **`916.5`**、纯贪心 **`170.4`**、$\varepsilon$-贪心 **`100.9`**、UCB1 对数弯折压到 **`85.6`**、汤普森采样贴地飞驰仅 **`17.5`**（对照 Lai–Robbins 渐近虚线）。
  - 右侧：最终成绩对照条形图（累积遗憾 & 最优臂分配占比：固定 `33.3%` → UCB1 `93.0%` → 汤普森 **`98.6%`**），点出为什么 2011 年 Chapelle & Li 一测就让汤普森采样引爆工业界。
- **小 σ**：`curious` → `eureka` → `explain`。

---

### 第三幕 · 穿越百年：从互联网推荐、大模型路由到推理树搜索

#### 场景 8：`ai_llm_routing` — AI 与大模型里的多臂老虎机（4 步）
- **画面**：
  - 左侧：上半区画出**上下文老虎机大模型在线路由架构图**（用户 Query 特征 $x_t$ → 路由器按 $\tilde\theta_{c,m}-\lambda\,\text{Cost}_m$ 动态分流给 `8B 小模型` / `70B 中型` / `旗舰大模型`）；下半区呈现 2,000 请求仿真帕累托对比（全旗舰质量 `94.2%` / 成本 `100%`；全 8B 质量 `74.9%` / 成本 `5%`；上下文汤普森路由器质量 **`92.0%`** / 成本仅 **`24.5%`**，直省 **`75.5%`** 算力！）。
  - 右侧：三大现代 AI 核心映射：
    1. 互联网信息流与广告推荐（2011 Chapelle & Li 复活上下文汤普森）；
    2. 大模型在线路由与算力节省（离线 RouteLLM 先验 + 在线 Bandit 抗漂移）；
    3. 强化学习与 AlphaGo / 推理模型树搜索（MCTS 里的 UCT / PUCT 公式，骨子里就是 UCB1）。
- **小 σ**：`curious` → `explain` → `eureka` → `eureka`。

---

### 第四幕 · 生物医药硬核主场 + 第三季收官哲学

#### 场景 9：`clinical_ethics_ecmo` — 救人与求真：自适应随机化的双刃剑与 ECMO 警示（3 步）
- **画面**：
  - 左侧：300 例三臂抗癌试验 400 次仿真三行对比面板（固定 1:1:1 RCT vs 无约束纯汤普森 vs 约束贝叶斯 RAR），用双柱直观对比「总有效患者数 / 最优臂人数」与「统计检验效能 Power」：
    - 固定 1:1:1：`104.7` 有效 / `100` 人用最优药 / 效能 `91.8%`；
    - 无约束 TS：`138.4` 有效 / `250` 人用最优药 / 对照仅 `21` 人 → **效能腰斩至 `55.0%`！**
    - 约束贝叶斯 RAR（20% 对照保底）：**`118.1` 有效（多救 `+13.4` 人） / `161` 人用最优药 / 效能稳守 `86.5%`！**
  - 右侧：1985 Bartlett *Pediatrics* 新生儿 ECMO 警示（11 活 vs 1 死，对照组跌到 1 人引发学界质疑），并列出生物统计自适应临床试验三大铁律：**对照组保底、防范时间漂移、严守一类错误与效能**。
- **小 σ**：`skeptical` → `think` → `eureka`。

#### 场景 10：`ispy2_platform` — 抗癌临床革命：篮式、伞式试验与 I-SPY 2 平台（4 步）
- **画面**：
  - 左侧：上半区绘制极简矢量对比图——**篮式试验（Basket：同突变跨癌种）**、**伞式试验（Umbrella：同癌种分亚型）** 与 **平台试验（Platform：共享对照动态进出）**；下半区还原 **I-SPY 2** 贝叶斯响应自适应数据条形图：
    - 帕博利珠单抗（Nanda 2020, *JAMA Oncol.*, `69` vs `181` 例）：TNBC 估计 pCR **`60%` vs `22%`**，HR+/HER2- **`30%` vs `13%`**；
    - 奈拉替尼（Park 2016, *NEJM*, `115` vs `78` 例）：HER2+/HR- 估计 pCR **`56%` vs `33%`**。
  - 右侧：解析 I-SPY 2 架构（10 种分子亚型 + 贝叶斯 RAR 动态倾斜 + **85%** 三期预测成功率毕业红线），让 1933 年汤普森跨越九十年在抗癌前线大放异彩。
- **小 σ**：`explain` → `eureka` → `eureka` → `happy`。

#### 场景 11：`season3_finale_takeaway` — 第三季终章：一张蓝图，三个世界（2 步）
- **画面**：
  - `step 0`：本集三栏极简总览（数学基石：Regret / Lai–Robbins / UCB1 / Thompson | AI 与大模型：上下文推荐 / LLM 路由 / MCTS | 生物医药：ECMO 警示 / 约束 RAR / I-SPY 2 平台）。
  - `step 1`：底部平滑升起**第三季 7 集星图收官条**（S3E01 女士品茶 → E02 FDR → E03 回归与 Softmax → E04 生存分析 → E05 Bootstrap → E06 因果推断 → E07 自适应试验）与**第四季预告**：`第四季《高维宇宙与基础模型》· S4E01 高维空间的反直觉几何`。
- **小 σ**：`explain` → `curious`。

#### 场景 12：`outro` — 哲学收束（2 步）
- **画面**：纯黑全屏极简留白金句：
  > **“探索是为了不放过更好的可能，**
  > **利用是为了不辜负已知的真理。”**
  下方极细分割线与 `钟形之外 · BeyondTheBell · S3E07 · 第三季终章`。
- **小 σ**：`happy`。
