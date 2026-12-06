# 视频简介与发布文案 · S3E05

- **对应成片**：`S3E05_Bootstrap与置换检验_钟形之外.mp4`（1280×720 · 24fps · H.264 + AAC 单轨 · 时长 13:59 / 838.96s · 179.41 MB · 内嵌 12 章节元数据）
- **时间戳来源**：直接由定稿成片内嵌章节与 `work/episode/chapters.ffmeta`（经 `ffprobe` 校对）按秒四舍五入生成，格式为 `MM:SS 章节名`。

---

## 一、标题方案

- **主标题**：用数据自己给自己估误差？从达尔文 15 对玉米到 36.8% 袋外魔术，零跳步讲透 Bootstrap 与置换检验
- **备选标题 1**：没有方差公式怎么算置信区间？一集讲透 1935 费雪置换检验、1979 埃弗隆自助法、随机森林与进化树 98%
- **备选标题 2**：进化树分支上的 98% 是怎么算出来的？揭秘 Bootstrap 自助法的 36.8% 袋外极限与失效边界
- **副标题**：钟形之外 S3E05 · Bootstrap 自助法与置换检验

---

## 二、中文简介（B 站 / 视频号 / 知乎视频）

**简介正文**

样本均值有标准差除以根号 n 的现成公式，但一旦换成偏态数据的中位数、大模型的 F1 分数、肿瘤早筛的 ROC-AUC，甚至一棵生物进化树，经典教科书里根本找不到简洁的解析方差公式。1979 年，斯坦福统计学家布拉德利·埃弗隆借用“男爵扯着自己的靴带拔出泥潭”的寓言，提出了用算力替代公式的 Bootstrap 自助法；而早在 1935 年，罗纳德·费雪就用达尔文的 15 对玉米数据开创了不依赖正态假设的精确置换检验。这一集和小 σ 从 1935 年达尔文玉米的 32,768 种符号翻转出发，零跳步推导经验分布插件原理与著名的 36.8% 袋外极限，对比偏态样本的百分位置信区间与对称正态近似，拆穿均匀分布最大值等三大失效红线；最后走进 Bagging 与随机森林的免费 OOB 验证、500 题大模型 F1 配对评测、240 例肿瘤早筛分层 ROC 置信带，以及 1985 年费尔森斯坦改写进化生物学的系统发育树分支支持率。

**本集内容**
- **历史故事**：1935 年 Ronald A. Fisher 在《实验设计》中用 Charles Darwin (1876) 的 15 对杂交与自交玉米株高差（平均差 +20.93，含 -67 与 -48 异常负值）穷举全部 $2^{15}=32,768$ 种符号翻转，算出精确双侧 $p = 0.0527$（对比经典配对 $t$ 检验 $p = 0.0497$）；1979 年 Bradley Efron 奠基 Bootstrap 自助法；1985 年 Joseph Felsenstein 将 Bootstrap 引入分子进化树分析。
- **核心推导**：给出随机置换加一法 $p = (1 + \#\{|T^{*(b)}| \ge |T_{\text{obs}}|\})/(B + 1)$（Phipson & Smyth 2010）；阐明经验累积分布函数 $\hat{F}_n(x) = \frac{1}{n}\sum I(X_i \le x)$ 的插件原理与有放回重抽样等价性；零跳步泰勒展开证明单个样本全程未被抽中的袋外概率 $(1 - 1/n)^n \to e^{-1} \approx 36.8\%$（入袋独特样本占 $63.2\%$）；通过 40 例右偏样本中位数（$B=2,000$）展示百分位 95% 区间 `(4.86, 7.93)` 成功覆盖真值 `7.39` 而对称正态 `(4.42, 7.32)` 失手；清晰辨析“置换无放回算 $p$ 值 vs 自助法有放回估 SE/CI”，并用均匀分布 $U(0, 10)$ 最大值卡死 `64.3%` 尖刺反例点出边界极值、极小样本与非独立序列（需用 Block/Cluster Bootstrap）三大红线。
- **AI 与大模型映射**：用含噪正弦回归演示 1996 Breiman Bagging 将单棵未剪枝深树测试 MSE 从 `0.561` 降至 `0.418`，同时每棵树天然留出的 `36.3%` 袋外样本构成免费 OOB 误差（`0.448`）紧贴独立测试曲线，并由集成方差公式 $\text{Var}(\bar{f}) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$ 点出 2001 随机森林随机特征压低相关性 $\rho$ 的本质；再用 500 题信息抽取 F1 评测（模型 A `82.60%` vs 模型 B `83.75%`，看似 `+1.15%`）演示配对 Bootstrap 95% CI `(-2.04%, +4.13%)` 跨 0 与配对置换 $p = 0.512$，且按题号配对将标准误从 `2.69%` 压低 41% 至 `1.59%`。
- **生物医药场景**：在 240 例肿瘤早筛队列（100 例阳性 + 140 例阴性，实测 `AUC = 0.870`）上用 $B=2,000$ 次分层 Bootstrap 绘制 ROC 95% 置信阴影带，切出 AUC 95% CI `(0.822, 0.915)`（SE `0.024`），与经典 DeLong 解析法 `(0.824, 0.917)` 吻合到小数点后三位；再以 5 物种 × 200 DNA 碱基位点列重建 1,000 棵树，还原 1985 年 Felsenstein 进化树分支支持率（强演化支 `100%`、稳健主干 `89.7%` 与快速辐射弱短枝 `55.2%`）。

关键公式：
$$\hat{F}_n(x) = \frac{1}{n}\sum_{i=1}^n I(X_i \le x), \qquad \lim_{n\to\infty}\left(1 - \frac{1}{n}\right)^n = e^{-1} \approx 36.8\%$$

**章节时间戳**
00:00 拔靴带自举与百年重抽样
01:08 1935 费雪置换检验：达尔文玉米
02:35 经验分布插件原理
03:50 36.8% 袋外魔术推导
05:09 偏态样本与百分位置信区间
06:23 置换 vs 自助法与失效边界
07:46 Bagging、随机森林与 OOB
09:10 大模型配对重抽样评测
10:20 肿瘤早筛 ROC-AUC 置信带
11:42 进化树支持率：Felsenstein 1985
13:02 一张蓝图，三个世界
13:44 结语

**参考资料**
- C. Darwin (1876), *The Effects of Cross and Self Fertilisation in the Vegetable Kingdom*; R. A. Fisher (1935), *The Design of Experiments*.
- B. Efron (1979), *Bootstrap Methods: Another Look at the Jackknife*, The Annals of Statistics, 7(1), 1–26. https://doi.org/10.1214/aos/1176344552
- J. Felsenstein (1985), *Confidence Limits on Phylogenies: An Approach Using the Bootstrap*, Evolution, 39(4), 783–791. https://doi.org/10.1111/j.1558-5646.1985.tb00420.x
- E. R. DeLong, D. M. DeLong & D. L. Clarke-Pearson (1988), *Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach*, Biometrics, 44(3), 837–845.
- L. Breiman (1996), *Bagging Predictors*, Machine Learning, 24(2), 123–140. https://doi.org/10.1007/BF00058655
- L. Breiman (2001), *Random Forests*, Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- B. Phipson & G. K. Smyth (2010), *Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn*, Statistical Applications in Genetics and Molecular Biology, 9(1), Article 39. https://doi.org/10.2202/1544-6115.1585

**数据与素材声明**
- 历史真实数据：达尔文 15 对玉米（*Zea mays*）杂交减自交株高差（单位：八分之一英寸：`49, -67, 8, 16, 6, 23, 28, 41, 14, 29, 56, 24, 75, 60, -48`，均差 `+20.93`，穷举 $2^{15}=32,768$ 种翻转得双侧极端 `1,726` 种，精确双侧 $p=0.0527$）取自 Darwin (1876) 与 Fisher (1935)，由 `sim_check.py` 精确穷举复算。
- 教学示意模拟：经验分布与 `n=10` 袋外抽样演示（种子 `20260501`/`20260502`）、40 例右偏生物标志物中位数自助法（种子 `20260503`，$B=2,000$，真值 `7.39`，百分位 CI `4.86–7.93` vs 正态 `4.42–7.32`）、$U(0, 10)$ 最大值失效反例（种子 `20260504`，$n=30, B=4,000$，观测最大值 `9.701`，实测卡死 `64.3%`）、80 棵未剪枝深树 Bagging 与 OOB 曲线（种子 `20260505`，单树 MSE `0.561` → 集成 `0.418`，OOB `0.448`，平均袋外 `36.3%`）、500 题大模型 F1 配对重抽样（种子 `20260506`，`+1.15%` 95% CI `-2.04%` 到 `+4.13%`，$p=0.512$，SE `1.59%` vs 非配对 `2.69%`）、240 例肿瘤早筛分层 ROC-AUC 自助法（种子 `20260507`，`AUC=0.870`，95% CI `0.822–0.915` 对比 DeLong `0.824–0.917`）以及 5 物种 × 200 DNA 位点列进化树自助法（种子 `20260508`，$B=1,000$，支持率 `100% / 89.7% / 55.2%`）均由 `sim_check.py` 确定性生成。
- 历史肖像许可声明（均经裁切、暖银单色调与柔和椭圆羽化处理）：
  - 罗纳德·费雪（Ronald A. Fisher）肖像：摄于 1913 年，作者佚名，引自 Wikimedia Commons（[File:Youngronaldfisher2.JPG](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)，Public Domain 公有领域）。
  - 布拉德利·埃弗隆（Bradley Efron）肖像：2007 年 7 月 27 日美国国家科学奖章颁奖礼，摄影师 Ryan K. Morris（美国国家科学基金会 / 联邦政府作品），引自 Wikimedia Commons（[File:Bradley Efron National Medal of Science 2007 (cropped).jpg](https://commons.wikimedia.org/wiki/File:Bradley_Efron_National_Medal_of_Science_2007_%28cropped%29.jpg)，Public Domain 公有领域 `PD-US-Gov`）。
- 拔靴带循环矢量徽章、进化树矢量徽章、全部数学公式排版、直方图/曲线图表与小 σ 动画均由 `cinekit` 纯 Python 代码渲染。

**系列导航**
- 本季定位：第三季《检验、因果与生命科学》第 5 集，补齐非参数重抽样推断与计算统计基石。
- 相邻集数：上一集 S3E04《生存分析：失访的人为什么不能删？》｜下一集预告：S3E06《因果推断与辛普森悖论：相关绝非因果》

不必幻想无限次重来，只要诚实对待手头的数据，它自己就会告诉你结论有多稳固。这里是钟形之外，和小 σ 一起，我们下一集见。

---

## B 站投稿简介

样本均值有标准差除以根号 n 的现成公式，但一旦换成偏态数据的中位数、大模型的 F1 分数、肿瘤早筛的 ROC-AUC，甚至一棵生物进化树，经典教科书里根本找不到干净的解析方差公式。这一集和小 σ 从 1935 年费雪翻转达尔文 15 对玉米符号的精确置换检验出发，零跳步推导 1979 年埃弗隆的经验分布插件原理与 36.8% 袋外极限，拆解百分位置信区间、置换与自助法辨析及三大失效红线，最后走进 Bagging 与随机森林的免费 OOB 验证、500 题大模型 F1 配对评测、240 例肿瘤早筛 ROC 置信带，以及 1985 年费尔森斯坦的进化树分支支持率。

本集内容
- 1935 费雪穷举达尔文 15 对玉米 32,768 种符号翻转（精确双侧 p=0.0527 对比 t 检验 0.0497）与随机置换加一法。
- 经验分布插件原理与零跳步证明 (1-1/n)^n → e^-1 ≈ 36.8% 袋外极限；40 例偏态中位数百分位 CI 覆盖真值而对称正态失手。
- 辨析置换检验（无放回算 p 值）与 Bootstrap（有放回估 SE/CI），并用 U(0,10) 最大值 64.3% 尖刺反例点出三大失效红线。
- 落地 Bagging/随机森林免费 OOB 误差、大模型 F1 配对评测（SE 压低 41%）、肿瘤早筛 ROC 置信带（吻合 DeLong）与 Felsenstein 1985 进化树分支支持率。

章节时间戳

参考资料
- Darwin (1876); Fisher (1935), The Design of Experiments
- Efron (1979), Bootstrap Methods, Annals of Statistics https://doi.org/10.1214/aos/1176344552
- Felsenstein (1985), Confidence Limits on Phylogenies, Evolution https://doi.org/10.1111/j.1558-5646.1985.tb00420.x
- Breiman (1996, 2001), Bagging & Random Forests https://doi.org/10.1023/A:1010933404324
- Phipson & Smyth (2010), Permutation P-values Should Never Be Zero https://doi.org/10.2202/1544-6115.1585

数据与素材声明
达尔文 15 对玉米株高差取自 Darwin (1876) 与 Fisher (1935) 并精确穷举 32,768 种翻转；偏态中位数、U(0,10) 最大值反例、80 棵树 Bagging/OOB、500 题 F1 配对评测、240 例 ROC-AUC 与 5 物种进化树均为确定性教学模拟。费雪（1913）与埃弗隆（2007, Ryan K. Morris / NSF）肖像源自 Wikimedia Commons 公有领域；其余动画由 cinekit 渲染。

---

## 三、英文简介（YouTube）

**Title**
- **Primary**: Estimating Uncertainty From a Single Sample? Bootstrap, Permutation Tests & the 36.8% Out-of-Bag Limit Explained
- **Alt 1**: From Fisher's 1935 Corn Permutation Test to Efron's Bootstrap, Random Forests OOB & Felsenstein's Phylogenetic Trees
- **Alt 2**: Where Do Those "98%" Numbers on Evolutionary Trees Come From? The Math & Limits of the Bootstrap

**Description**

For a simple sample mean, standard error is neatly given by σ / √n. Switch to a skewed biomarker median, an LLM benchmark's F1 score, a cancer screening ROC-AUC, or a phylogenetic tree, and closed-form variance formulas vanish. In 1979, Bradley Efron introduced the Bootstrap—using computation to resample the observed sample with replacement—building on a resampling spirit dating back to Ronald Fisher's 1935 exact permutation test on Darwin's 15 maize pairs. In this episode of BeyondTheBell, Little σ and I walk through all 32,768 sign flips of Darwin's data, derive the empirical plug-in principle and the e^-1 ≈ 36.8% out-of-bag limit without skipping steps, compare percentile CIs against symmetric normal intervals, expose the classic U(0, θ) maximum failure mode, and connect the exact same math to Bagging, Random Forests' free OOB error, paired LLM F1 evaluation, stratified ROC confidence bands, and Joseph Felsenstein's landmark 1985 phylogenetic bootstrap.

**In this episode**
- **History**: Fisher (1935) enumerating all `2^15 = 32,768` sign flips on Darwin's (1876) 15 pairs of cross- vs. self-fertilized maize (mean diff `+20.93` eighths of an inch; exact two-sided `p = 0.0527` vs. paired `t`-test `p = 0.0497`); Efron's 1979 *Annals of Statistics* bootstrap; Felsenstein's 1985 *Evolution* phylogenetic support.
- **Core Derivation**: Plus-one Monte Carlo permutation p-value (Phipson & Smyth 2010); empirical CDF plug-in principle `F_hat_n(x)` and its equivalence to resampling with replacement; calculus proof that `(1 - 1/n)^n → e^-1 ≈ 36.8%` stay out-of-bag (`63.2%` unique in-bag); skewed median example (`n = 40`, `B = 2,000`, true median `7.39`: percentile 95% CI `4.86–7.93` covers truth while normal CI `4.42–7.32` misses); contrasting permutation (without replacement, null `H0`, p-values) vs. bootstrap (with replacement, SE & CI); and three failure boundaries led by the `U(0, 10)` maximum spiking at `64.3%`.
- **AI & LLMs**: Breiman's Bagging (1996) & Random Forests (2001) cutting single-tree test MSE from `0.561` to `0.418` while `36.3%` free OOB samples track test MSE (`0.448`), plus the ensemble variance formula `ρσ² + ((1-ρ)/B)σ²`; 500-item paired LLM F1 evaluation (`+1.15pp` raw lead, paired 95% CI `-2.04pp` to `+4.13pp`, paired permutation `p = 0.512`, pairing cutting SE by 41% from `2.69pp` to `1.59pp`).
- **Biostatistics**: Stratified bootstrap (`B = 2,000`) on a 240-patient early cancer detection cohort (`100` cases, `140` controls; `AUC = 0.870`, 95% CI `0.822–0.915`, matching DeLong `0.824–0.917`); and Felsenstein (1985) column resampling over `L = 200` DNA sites (`B = 1,000` trees) yielding `100%`, `89.7%`, and `55.2%` clade support values.

Key equations:
F_hat_n(x) = (1/n) * sum_{i=1}^n I(X_i <= x),   lim_{n->inf} (1 - 1/n)^n = e^-1 ≈ 36.8%

**Chapters**
00:00 Bootstrapping & a Century of Resampling
01:08 Fisher's 1935 Permutation Test: Darwin's Maize
02:35 The Empirical CDF Plug-In Principle
03:50 Deriving the 36.8% Out-of-Bag Limit
05:09 Skewed Samples & Percentile Confidence Intervals
06:23 Permutation vs. Bootstrap & Failure Boundaries
07:46 Bagging, Random Forests & Free OOB Error
09:10 Paired Resampling for LLM Benchmarks
10:20 Biomarker ROC Curves & Stratified AUC Bands
11:42 Clade Support on Trees: Felsenstein (1985)
13:02 One Blueprint, Three Worlds
13:44 Outro

**References**
- B. Efron (1979), *The Annals of Statistics*, 7(1), 1–26. https://doi.org/10.1214/aos/1176344552
- J. Felsenstein (1985), *Evolution*, 39(4), 783–791. https://doi.org/10.1111/j.1558-5646.1985.tb00420.x
- L. Breiman (1996), *Machine Learning*, 24(2), 123–140. https://doi.org/10.1007/BF00058655
- L. Breiman (2001), *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- B. Phipson & G. K. Smyth (2010), *SAGMB*, 9(1), Article 39. https://doi.org/10.2202/1544-6115.1585

**Data & Media Credits**
- Historical data: Darwin's (1876) 15 maize height differences analyzed in Fisher (1935), verified by exact enumeration of all 32,768 sign flips (`sim_check.py`).
- Pedagogical simulations: Skewed median (`seed 20260503`), `U(0,10)` maximum counterexample (`seed 20260504`), Bagging/OOB (`seed 20260505`), 500-item LLM F1 (`seed 20260506`), 240-patient stratified ROC (`seed 20260507`), and 5-taxon DNA bootstrap tree (`seed 20260508`) are deterministic Python/NumPy simulations (`sim_check.py`).
- Archival portraits via Wikimedia Commons (cropped and warm-monochrome graded for the dark stage):
  - Ronald A. Fisher (1913, unknown author, Public Domain): https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG
  - Bradley Efron (2007, Ryan K. Morris / NSF, Public Domain `PD-US-Gov`): https://commons.wikimedia.org/wiki/File:Bradley_Efron_National_Medal_of_Science_2007_%28cropped%29.jpg
- All vector schematics, math typesetting, and Little σ animations are procedurally rendered with `cinekit`.

**Series**
- Season 3 (*Testing, Causality & Life Sciences*), Episode 5.
- Previous: S3E04 — Survival Analysis | Next: S3E06 — Causal Inference & Simpson's Paradox

---

## 四、标签（10 个）

`Bootstrap` `置换检验` `自助法` `随机森林` `生物统计学` `数理统计` `进化树` `大模型评测` `置信区间` `钟形之外`

---

## 五、竖屏切片文案（45–60 秒短视频复用）

### 切片 1 · `03:50–05:09`（为什么每次自助重抽样总剩下 36.8% 袋外样本？）
- **标题**：随机森林里神秘的 36.8% 袋外验证集是怎么来的？三行微积分秒懂！
- **说明**：从 n 个样本里做 n 次有放回重抽样，任意单个样本单次避开的概率是 1 - 1/n，连抽 n 次全都落选的概率就是 (1 - 1/n)^n。取对数做一阶泰勒展开，随着样本量增大它精准收敛到 e^-1 ≈ 36.8%！这就是随机森林免费袋外误差（OOB）的数学来源。完整推导见主页 S3E05。

### 切片 2 · `06:23–07:46`（置换检验 vs Bootstrap 一字之差，什么时候还会翻车？）
- **标题**：置换检验和 Bootstrap 到底怎么选？这个均匀分布反例直接让自助法卡死 64.3%！
- **说明**：记住一句口诀：置换检验是无放回打乱标签，强行构造原假设 H0 算 p 值；Bootstrap 是有放回重抽样本，保留数据结构估标准误和置信区间。但面对均匀分布最大值这种边界极端值，Bootstrap 永远抽不出比样本更大的数，64.3% 直接卡死在原样本最大值！完整正片见主页 S3E05。

### 切片 3 · `11:42–13:02`（顶刊进化树分支旁标的 98%、90%、55% 到底是什么？）
- **标题**：Nature 和 Science 进化树分支上标的 98%、55% 是怎么算的？原来全是 Bootstrap！
- **说明**：1985 年进化生物学家费尔森斯坦灵光一闪，把 DNA 多序列比对里的每一个碱基位点列当成独立样本：有放回重抽 200 列重建 1,000 棵树，统计每个演化分支重现了多少次。100% 和 89.7% 说明演化关系稳健，而 55.2% 提醒科学家这一短枝证据尚弱，绝不可草率下结论！完整正片见主页 S3E05。
