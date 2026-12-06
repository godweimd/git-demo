# S1E03 视频简介与发布文案

> **对应定稿成片**：`S1E03_中心极限定理_历史故事版.mp4`（时长 `12:51`，`1280×720 @ 24fps`，H.264 + AAC 48kHz 立体声单轨，嵌入 14 段 MP4 章节；时间戳严格取自 `work/historical_cut/chapters.ffmeta` 与 `ffprobe` 章节输出。目录内较早导出的 `S1E03_中心极限定理_钟形之外_完整正片.mp4` 与 `S1E03_中心极限定理_有声试片.mp4` 为早期迭代版本，不对应本简介时间戳。）

---

## 标题方案

- **主标题**：AI 榜单上的一点提升，到底有多可信？
- **备选标题 1**：同一千道题多答对 6 道，算不算模型更强？从棣莫弗到中心极限定理
- **备选标题 2**：为什么不同分布的样本均值都会靠向钟形？特征函数与置信区间完整推导
- **副标题**：钟形之外 S1E03 · 中心极限定理与特征函数

---

## 中文简介（B 站 / 视频号 / 知乎视频）

同一批 1,000 道题，模型 A 答对 80.0%，模型 B 答对 80.6%，净差只有 6 道题。如果换一批题重新评测，这个排名顺序还会一样吗？

本集和小 σ 一起，从 1733 年伦敦的二项概率求和问题出发，完整走一遍中心极限定理的推导，再把同一套工具放回 AI 评测榜单和临床随访数据里：

- **历史缘起**：接续伯努利 1713 年《猜度术》的黑罐问题，看棣莫弗如何在 1733 年用平滑曲线下的面积近似 100 次抛掷的二项概率之和（1738 年英文版收入《机会的学说》第二版）。
- **核心推导**：先展开平方方格推出均值的波动尺度 $\mathrm{SD}(\bar X_n)=\sigma/\sqrt{n}$，再用特征函数在零点附近的二阶泰勒展开、对数极限 $\varphi_{Z_n}(t)\to e^{-t^2/2}$、分部积分验算标准正态密度与莱维连续性定理，不跳步说明标准化均值如何收敛到标准正态分布。
- **回到 AI 榜单**：按逐题配对构造分差 $D_j=B_j-A_j$，结合大数定律与斯卢茨基定理用样本标准差替换总体标准差，算出示意榜单的标准误（约 1.03 个百分点）与近似 95% 置信区间 $[-1.42,\,+2.62]$ 个百分点——区间横跨零，现有数据尚不足以判定两者的平均得分排序。
- **生物医药落地**：把“同一道题的两次作答”换成“同一位患者康复前后的两次测量”，解读 Enfield 等（2010）关于 815 名重度终末期慢阻肺患者六分钟步行距离的研究报告值（平均变化 $+86.4\text{ m}$，95% CI $81.5\text{–}91.3\text{ m}$），区分估计精度与因果归因。

### 章节时间戳

00:00 从黑罐到钟形
01:37 AI 榜单
01:58 重复抽样
02:44 均值的方差
03:48 标准化
04:37 特征函数
05:33 零点附近
06:39 指数极限
07:38 正态分布
09:00 逐题配对
09:59 估计标准误
10:53 置信区间
11:53 六分钟步行距离
12:39 结语

### 参考资料

- Abraham de Moivre (1733 / 1738) 英译资料，约克大学：https://www.york.ac.uk/depts/maths/histstat/demoivre.htm
- Eugene Seneta，大数定律与早期概率史考证（*Bernoulli*, 19(4)）：https://projecteuclid.org/journals/bernoulli/volume-19/issue-4/A-Tricentenary-history-of-the-Law-of-Large-Numbers/10.3150/12-BEJSP12.pdf#page=6
- James Norris，剑桥大学《Probability and Measure》§10.3（特征函数与莱维连续性定理）：https://www.statslab.cam.ac.uk/~jrn10/Lectures/prob.pdf#page=41
- Joshua Tebbs，南卡罗来纳大学《Mathematical Statistics》（STAT 512 讲义，斯卢茨基定理）：https://people.stat.sc.edu/Tebbs/stat512/s24notes.pdf#page=165
- Maxime Peyrard et al. (ACL 2021)，逐样本配对比较多个 NLP 系统：https://aclanthology.org/2021.acl-long.179/
- Kyle Enfield et al. (2010)，815 名重度终末期慢阻肺患者肺康复六分钟步行距离回顾性队列研究：https://pmc.ncbi.nlm.nih.gov/articles/PMC3047503/

### 数据与素材声明

- **示意数据**：片中 AI 榜单 1,000 道题得分（模型 A 80.0%、模型 B 80.6%、逐题配对 750 / 144 / 50 / 56、估计标准误约 1.03 个百分点、近似 95% 置信区间 $[-1.42,\,+2.62]$ 个百分点）、100 次公平抛掷 45–55 次（精确概率 72.8747%，连续性校正正态近似面积 72.8668%）以及 12,000 轮硬币与右偏指数分布模拟，均为本集教学示意数据。
- **论文报告值**：第四幕六分钟步行距离数据（815 名患者、平均变化 $+86.4\text{ m}$、95% CI $81.5\text{–}91.3\text{ m}$）引自 Enfield 等（2010）原文报告值；原研究使用线性混合效应模型分析前后测量，片中配对图示仅表现同一对象的两次测量结构，不作额外因果推断。
- **历史肖像素材**：
  - 亚伯拉罕·棣莫弗（Abraham de Moivre）肖像：Joseph Highmore 作于 1736 年，英国皇家学会藏（RS.9548），Wikimedia Commons 公有领域（PD-Art）：https://commons.wikimedia.org/wiki/File:Abraham_de_Moivre_by_Joseph_Highmore.jpg
  - 雅各布·伯努利（Jacob Bernoulli）肖像：Niklaus Bernoulli 作于 1687 年，Wikimedia Commons 公有领域（PD-Art）：https://commons.wikimedia.org/wiki/File:Jakob_Bernoulli.jpg

### 系列导航

- 上一集：S1E02《过拟合的数学起源：一致大数定律》｜S1E01《大数定律》
- 下一集预告：S1E04《小样本的逆袭：戈塞特与 t 分布》——样本量很小、只跑几个随机种子时，为什么不能再直接套正态的 1.96
- 系列合集：《钟形之外 · 第一季：随机世界的基石》（合集链接待发布时补充）

下次看到一个平均提升，和小 σ 一起先问数据如何配对，再把区间放回数字旁边。

---

## B 站投稿简介

同一批 1,000 道题，模型 A 答对 80.0%，模型 B 答对 80.6%。如果换一批题，这个排名顺序还会一样吗？这一集和小 σ 一起，从棣莫弗的硬币问题出发，看看中心极限定理怎样帮助我们估计抽样误差。

本集内容
- 用平滑曲线近似二项概率之和，从伯努利的黑罐问题走到棣莫弗的钟形曲线。
- 用重复抽样和均值的方差解释标准误，再用特征函数推导中心极限定理。
- 按逐题配对看榜单示例。0.6 个百分点的净胜差对应的近似 95% 置信区间跨过 0。
- 用肺康复研究的六分钟步行距离，理解配对前后差及其置信区间。

章节时间戳

参考资料
- 棣莫弗（1733 / 1738），约克大学史料 https://www.york.ac.uk/depts/maths/histstat/demoivre.htm
- Seneta，早期大数定律史 https://projecteuclid.org/journals/bernoulli/volume-19/issue-4/A-Tricentenary-history-of-the-Law-of-Large-Numbers/10.3150/12-BEJSP12.pdf#page=6
- Norris，特征函数与莱维连续性定理 https://www.statslab.cam.ac.uk/~jrn10/Lectures/prob.pdf#page=41
- Tebbs，斯卢茨基定理 https://people.stat.sc.edu/Tebbs/stat512/s24notes.pdf#page=165
- Peyrard 等（2021），NLP 的逐样本配对比较 https://aclanthology.org/2021.acl-long.179/
- Enfield 等（2010），815 名慢阻肺患者的肺康复研究 https://pmc.ncbi.nlm.nih.gov/articles/PMC3047503/

数据与素材声明
- AI 榜单采用教学示意数据。肺康复样本规模与六分钟步行距离的变化来自 Enfield 等（2010）的研究。
- 棣莫弗肖像，Joseph Highmore，1736，Wikimedia Commons 公有领域（PD-Art） https://commons.wikimedia.org/wiki/File:Abraham_de_Moivre_by_Joseph_Highmore.jpg
- 伯努利肖像，Niklaus Bernoulli，1687，Wikimedia Commons 公有领域（PD-Art） https://commons.wikimedia.org/wiki/File:Jakob_Bernoulli.jpg

系列导航
上一集 S1E02《过拟合的数学起源：一致大数定律》。下一集 S1E04《小样本的逆袭：戈塞特与 t 分布》。

---

## 英文简介（YouTube）

**Title:** How Much Should You Trust a +0.6% Gain on an AI Benchmark? | BeyondTheBell S1E03

On the same 1,000 questions, Model A scores 80.0% and Model B scores 80.6%—a net gap of just six questions. If we drew a fresh test set from the same task, would the ranking even hold?

In this episode of BeyondTheBell, Little σ and I trace that question back to 1733 London, work through the characteristic-function proof of the Central Limit Theorem without skipping steps, and apply the exact same paired-difference framework to both an AI leaderboard and a pulmonary rehabilitation study.

**What we cover:**
- **Historical thread (1713 → 1733):** Picking up from Jacob Bernoulli's *Ars Conjectandi* (1713), we see how Abraham de Moivre approximated a sum of binomial probabilities using the area under a smooth curve (privately printed in 1733, later included in the 1738 second edition of *The Doctrine of Chances*).
- **Full derivation:** We derive the sampling spread $\mathrm{SD}(\bar X_n)=\sigma/\sqrt{n}$ from an $n\times n$ error grid, standardize sums into unit-variance terms, justify differentiating inside the expectation via dominated convergence, take the second-order Taylor expansion and log limit to get $\varphi_{Z_n}(t)\to e^{-t^2/2}$, verify the standard normal density via integration by parts, and invoke Lévy's continuity theorem.
- **Back to the AI benchmark:** Pairing the two models question by question ($D_j=B_j-A_j$) and applying the Law of Large Numbers with Slutsky's theorem gives an estimated standard error of ~1.03 percentage points and an approximate 95% confidence interval of $[-1.42,\,+2.62]$ percentage points—crossing zero.
- **From a question to a patient:** Swapping paired test items for before-and-after measurements on the same person, we look at reported 6-minute walk distance outcomes from Enfield et al. (2010) ($n=815$ patients with severe end-stage COPD; mean change $+86.4\text{ m}$, 95% CI $81.5\text{–}91.3\text{ m}$) and distinguish estimation precision from causal attribution.

**Chapters:**
00:00 From the Black Urn to the Bell Curve
01:37 The AI Leaderboard
01:58 Repeated Sampling
02:44 Variance of the Sample Mean
03:48 Standardization
04:37 Characteristic Functions
05:33 Behavior Near Zero
06:39 The Exponential Limit
07:38 Identifying the Normal Distribution
09:00 Question-by-Question Pairing
09:59 Estimating the Standard Error
10:53 Building the 95% Confidence Interval
11:53 Six-Minute Walk Distance
12:39 Closing

**References:**
- Abraham de Moivre (1733/1738) English text archive, University of York: https://www.york.ac.uk/depts/maths/histstat/demoivre.htm
- Eugene Seneta, *A Tricentenary History of the Law of Large Numbers* (*Bernoulli* 19(4)): https://projecteuclid.org/journals/bernoulli/volume-19/issue-4/A-Tricentenary-history-of-the-Law-of-Large-Numbers/10.3150/12-BEJSP12.pdf#page=6
- James Norris, *Probability and Measure* §10.3, University of Cambridge: https://www.statslab.cam.ac.uk/~jrn10/Lectures/prob.pdf#page=41
- Joshua Tebbs, *Mathematical Statistics* (STAT 512 notes, Slutsky's Theorem), University of South Carolina: https://people.stat.sc.edu/Tebbs/stat512/s24notes.pdf#page=165
- Maxime Peyrard et al. (ACL 2021), paired instance-level evaluation of NLP systems: https://aclanthology.org/2021.acl-long.179/
- Kyle Enfield et al. (2010), retrospective cohort study of 6-minute walk distance after pulmonary rehabilitation: https://pmc.ncbi.nlm.nih.gov/articles/PMC3047503/

**Data & Image Credits:**
- *Illustrative data:* The 1,000-question AI leaderboard example (80.0% vs. 80.6%, paired table 750 / 144 / 50 / 56, SE ≈ 1.03 percentage points, 95% CI $[-1.42,\,+2.62]$ percentage points), the 100-coin-toss 45–55 calculation (exact 72.8747% vs. continuity-corrected normal area 72.8668%), and the 12,000-trial coin and right-skewed exponential simulations are illustrative numerical examples created for this episode.
- *Published clinical values:* The 6-minute walk distance figures ($n=815$, mean change $+86.4\text{ m}$, 95% CI $81.5\text{–}91.3\text{ m}$) are reported values from Enfield et al. (2010), which analyzed pre/post measurements with a linear mixed-effects model; the paired corridor graphic illustrates only the paired measurement structure.
- *Portraits:* Abraham de Moivre by Joseph Highmore (1736), Royal Society (RS.9548), Public Domain (PD-Art) via Wikimedia Commons: https://commons.wikimedia.org/wiki/File:Abraham_de_Moivre_by_Joseph_Highmore.jpg · Jacob Bernoulli by Niklaus Bernoulli (1687), Public Domain (PD-Art) via Wikimedia Commons: https://commons.wikimedia.org/wiki/File:Jakob_Bernoulli.jpg

**Series Navigation:**
- Previous: S1E01 *Law of Large Numbers* · S1E02 *Uniform Law of Large Numbers & Overfitting*
- Up Next: S1E04 *Student's t-Distribution* — why 1.96 stops working when sample sizes are small
- Playlist: *BeyondTheBell · Season 1: Foundations of Randomness*

Next time you see an average gain, check how the numbers were paired—and put the interval back beside the number.

---

## 标签（10 个）

`中心极限定理` `特征函数` `置信区间` `数理统计` `概率论` `AI评测` `大模型榜单` `生物统计` `医学统计` `钟形之外`

---

## 竖屏切片文案（3 条，每条 45–60 秒）

### 切片 1：AI 榜单差 0.6%，为什么还排不出高下？（对应正片 `09:00–09:59` 或 `10:53–11:53`）

- **标题**：同一千道题多对 6 道，为什么不能说模型 B 更强？
- **说明**：把模型 A（80.0%）和模型 B（80.6%）在同一批 1,000 道题上逐题配对，真正决定波动的不是那 6 道净胜题，而是两个模型作答不一致的 106 道题。由此算出的标准误约 1.03 个百分点，近似 95% 置信区间从 −1.42 到 +2.62 个百分点，正好横跨零。想看从中心极限定理到斯卢茨基定理的完整推导，欢迎点进《钟形之外》S1E03 完整版。

### 切片 2：1733 年的伦敦，正态曲线最初是怎么算出来的？（对应正片 `00:28–01:27`）

- **标题**：为了少算 11 项组合数，棣莫弗在 1733 年画出了钟形曲线
- **说明**：抛 100 次公平硬币，正面落在 45 到 55 次的概率要把 11 项二项概率逐个相加。1733 年，伦敦的法国数学家棣莫弗从正中间那一项入手，用一条平滑曲线下面的面积去近似这一长串离散概率——现代换算精确值 72.8747%，曲线面积约 72.8668%。完整历史故事与特征函数证明，见《钟形之外》S1E03 正片。

### 切片 3：样本量增大，均值的波动为什么按根号 n 缩小？（对应正片 `02:44–03:48`）

- **标题**：一个乘法方格看懂：为什么标准误分母是根号 n 而不是 n
- **说明**：把平均误差平方展开，会得到一张 $n\times n$ 的乘法方格：对角线上是每次误差自己的平方，非对角线是两次不同观测的乘积。因为观测相互独立且误差均值为零，非对角线的交叉项取期望后全部归零，只留下 $n$ 个 $\sigma^2$ 再除以 $n^2$，开平方后就得到 $\sigma/\sqrt{n}$。更多从特征函数到临床配对案例的推导，欢迎观看《钟形之外》S1E03 完整版。
