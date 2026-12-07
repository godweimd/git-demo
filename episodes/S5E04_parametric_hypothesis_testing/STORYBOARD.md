# S5E04 · 试验组变了，怎么判断它和对照组有差异？

《钟形之外》数理统计专题《从样本到结论》第四集。目标时长 10–14 分钟。承接 S5E03 的均值区间，按路线图覆盖教材第 8 章 §8.1、§8.2、§8.3、§8.4 和 §8.6 的均值例题。

## 四幕 · 场景与镜头

| 场景 | 画面与讲解 |
| --- | --- |
| 女士品茶 | 金色与银蓝杯具俯视落位。把费雪书中的八杯、八选四与全中组合画成一个计数问题。金色的一个结果对应 70 种排列中的 1 种。金线连接离散计数与后续连续概率。 |
| 零假设 | 出现以零为界的双向数轴。写出 $H_0:\mu_D=0$、$H_1:\mu_D\ne0$，先定双侧与 $\alpha=0.05$。以实际状态和检验决策解释两类错误。 |
| 配对差值 | 六位参与者的基线、随访逐行连线，合并成六个带符号的变化值。算出 $\bar D=2$、离差平方和 70、$s_D^2=14$、$\widehat{\mathrm{SE}}=\sqrt{14/6}=1.528$。把样本均值减掉零假设值，再除以标准误，得 $t=1.309$。 |
| 双侧尾面积 | 一对镜像游标从零移至 $\pm1.309$，显出两块珊瑚色尾区，合计 $p=0.2474$。切换到预设决策边界 $\pm2.571$，两尾各 $0.025$。按 $p<\alpha$ 规则，本例不拒绝零假设。 |
| 与置信区间对偶 | 逐行将 $\lvert(\bar D-\mu_0)/\widehat{\mathrm{SE}}\rvert\le c$ 变成距离不等式，继而将 $\mu_0$ 放入两端点间。数轴上检验候选值 0、1、6 与 95% 区间 $[-1.927,5.927]$ 的位置。 |
| 加入对照 | 从三中心结构聚焦中心 1 的 12 人。金蓝两组的点同标尺展开，连接的是组均值。反事实示意中平移对照点，显示保持低剂量不变、组间差仍可改变，随后恢复原数据。 |
| Welch 标准误 | 从均值差的方差拆出两项与协方差。独立样本模型令协方差为零，加两项方差贡献再开平方。推导 t 值与 Welch–Satterthwaite 自由度并对照两组区间。 |
| AI 评测 | 同题两列连线，说明相关性进入差值方差。独立抽题画为两列彼此独立的样本。补充 Koehn 机器翻译评测的配对重抽样，区分语料级 BLEU 与本集的逐题得分示意。 |
| 两种结论 | 同一零线并排呈现组内平均变化与两组平均变化差的区间。回扣比较对象、估计与不确定性，预告非参数检验。 |

## 数值、假设与素材

- 费雪 1935 年的书写的是试验设计。指定先奶四杯的纯猜测零假设下，$\binom84=70$ 个组合等可能，选四杯全部正确的概率是 $1/70$。画面采用自制茶杯图。历史肖像沿用 S5E02 的费雪年轻时照片。
- 虚构三中心试验有对照、低剂量与高剂量组，每个中心每组 6 人。低剂量 C1-L01 至 C1-L06 直接读取 S5E03 的数据。第四集首次补录对照 C1-C01 至 C1-C06 的演示行，个人变化为 $(-6,-4,-4,-3,-1,0)$。中心 1 的算例只涉及其中两组。
- 配对差值独立同分布且正态时，零假设下严格用 $t_5$。低剂量组双侧 $p=0.2474$，95% 区间 $[-1.927,5.927]$，估计对象为低剂量组自己的平均变化。
- 两组平均变化差定义为低剂量减对照。组间独立、组内分别为独立正态差值样本时，用 Welch 近似，无需共同方差。估计为 $5$，标准误 $1.770$，$t=2.825$，有效自由度 $8.068$，双侧 $p=0.0221$，95% 区间 $[0.924,9.076]$。两项检验均按同一双侧 5% 阈值单独演示。
- AI 题号和配对关系为教学示意。Koehn 的配对 Bootstrap 是真实历史案例。逐题示意使用自制数据。

## 出处

- R. A. Fisher, *The Design of Experiments* (1935), Ch. II。另参见对书中记述的历史考证。[A Closer Look at the Lady Tasting Tea](https://academic.oup.com/jrssig/article/18/5/34/7038291)
- B. L. Welch (1947), *The Generalization of ‘Student’s’ Problem When Several Different Population Variances Are Involved*。[Biometrika](https://doi.org/10.1093/biomet/34.1-2.28)
- NIST/SEMATECH, *Two-Sample t-Test for Equal Means*。[工程统计手册](https://www.itl.nist.gov/div898/handbook/eda/section3/eda353.htm)
- R. L. Wasserstein 与 N. A. Lazar (2016)，ASA 关于 p 值的声明。[The American Statistician](https://doi.org/10.1080/00031305.2016.1154108)
- Philipp Koehn (2004), *Statistical Significance Tests for Machine Translation Evaluation*。[ACL Anthology](https://aclanthology.org/W04-3250/)
- Ronald A. Fisher 约 1913 年肖像，摄影者未列，Wikimedia Commons 标注公有领域，复用 S5E02 资产。[Young Ronald Fisher](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)
