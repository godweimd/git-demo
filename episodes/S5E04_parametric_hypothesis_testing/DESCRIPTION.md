# S5E04 视频简介与发布文案

- **对应定稿成片**：`S5E04_参数假设检验_钟形之外.mp4`（12:25，1280 × 720，24 fps，单 AAC 音轨）
- **章节时间**来自成片内嵌章节，取最接近的整秒。

## 标题方案

- **主标题**：试验组变了，怎么判断它和对照组有差异？
- **备选标题 1**：低剂量组平均多了 2，为什么还要看对照组？
- **备选标题 2**：从女士品茶到 Welch 检验，双侧 p 值怎么读？
- **副标题**：钟形之外 S5E04 · 参数假设检验

## 中文简介

低剂量组平均增加了 2 个单位。加上对照组以后，为什么会得到一个组间差 5，还会得到不同的检验结论？

- 从费雪的八杯茶出发，看零假设怎样决定参照分布。
- 逐步计算六位参与者的配对 t 检验，在 t 曲线上读双侧 p 值，再把检验反解成上一集的 95% 置信区间。
- 加入独立对照组，从两组均值的方差推导 Welch 标准误，并比较两个估计对象及各自的区间。
- 把前后两列换成两个模型，比较同题配对与独立抽题，补充机器翻译的配对重抽样案例。

```text
00:00 八杯茶与零假设
01:10 双侧检验与两类错误
02:20 同一人的前后变化
03:49 双尾面积就是 p 值
05:19 从检验反解置信区间
06:49 把对照组请进来
08:10 Welch 两独立样本检验
09:57 AI 评测的同题与独立抽题
11:23 同一条零线，两种问题
```

参考资料

- 费雪《实验设计》（1935）第二章，及其试验设计的历史考证。[Significance](https://academic.oup.com/jrssig/article/18/5/34/7038291)
- Welch（1947），不等方差的两独立样本比较。[Biometrika](https://doi.org/10.1093/biomet/34.1-2.28)
- NIST 工程统计手册的两样本 t 检验与 ASA 的 p 值声明。[NIST](https://www.itl.nist.gov/div898/handbook/eda/section3/eda353.htm) · [ASA](https://doi.org/10.1080/00031305.2016.1154108)
- Koehn（2004），机器翻译评测中的配对重抽样。[ACL Anthology](https://aclanthology.org/W04-3250/)

三中心试验、12 人的两组样本和 AI 题号均为虚构教学示意。机器翻译案例援引的是论文中的方法。费雪照片摄于 1913 年 1 月 31 日，摄影者不详，Commons 标注美国与欧盟公有领域。茶杯图与统计动画由本集制作，使用合成旁白与程序配乐。[肖像来源](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)

系列导航 · 上一集 S5E03《95% 置信区间的 95% 从哪来？》 · 下一集 S5E05《非参数假设检验》 · [《从样本到结论》专题路线图](../../CHANNEL_ROADMAP.md)

小 σ：先说清谁和谁比较。

## English description

The low-dose group’s outcome increased by 2 units on average. The estimated difference in mean change between the groups is 5 units. Why do the two tests give different answers?

- Use Fisher’s eight cups of tea to see how a null hypothesis defines the reference distribution.
- Work through a paired t-test for six participants, read the two-tailed p-value, and recover the previous episode’s 95% confidence interval by inverting the test.
- Add an independent control group and derive Welch’s standard error from the variance contributions of both group means.
- Compare matched questions with independently sampled question sets, then see how paired resampling has been used to evaluate machine translation.

```text
00:00 Eight cups of tea and a null hypothesis
01:10 Two-sided tests and two types of error
02:20 Paired before-and-after changes
03:49 The two tails of a p-value
05:19 From a test back to a confidence interval
06:49 Bringing in the control group
08:10 Welch’s test for two independent samples
09:57 Matched questions vs. independent samples in AI evaluation
11:23 One zero line, two questions
```

References

- Fisher (1935), *The Design of Experiments*, Chapter II, with historical context. [Significance](https://academic.oup.com/jrssig/article/18/5/34/7038291)
- Welch (1947), independent-sample inference with unequal variances. [Biometrika](https://doi.org/10.1093/biomet/34.1-2.28)
- Guidance on two-sample t-tests and the interpretation of p-values. [NIST](https://www.itl.nist.gov/div898/handbook/eda/section3/eda353.htm) · [ASA](https://doi.org/10.1080/00031305.2016.1154108)
- Koehn (2004), paired resampling in machine translation evaluation. [ACL Anthology](https://aclanthology.org/W04-3250/)

The three-center trial, the 12 observations used in this episode, and the AI question IDs are fictional teaching examples. The machine translation paper is cited for its method. Fisher’s portrait was taken on January 31, 1913 by an unknown photographer. Wikimedia Commons lists it as public domain in the United States and European Union. The tea illustrations and statistical animations were made for this episode, which uses synthesized narration and a programmatically generated score. [Portrait credit](https://commons.wikimedia.org/wiki/File:Youngronaldfisher2.JPG)

Series · Previous S5E03, *Where Does the 95% in a Confidence Interval Come From?* · Next S5E05, *Nonparametric Hypothesis Tests* · [Series roadmap](../../CHANNEL_ROADMAP.md)

Little σ: Start by naming what you’re comparing.

## 标签

`钟形之外` `数理统计` `假设检验` `p值` `配对t检验` `Welch检验` `置信区间` `AI评测` `生物统计` `女士品茶`

## 竖屏切片文案

### 01 · p 值画出来，就是曲线两边的面积。

先在零假设下画 t 分布，再依照观测到的统计量切出双尾。这一次的两块面积加起来是 0.2474，完整版继续讲它与 95% 置信区间的关系。

### 02 · 同一组数据提出两个问题，为什么会有两个结论？

低剂量组自身平均增加 2 个单位，减去对照组平均变化以后，组间差估计为 5。完整版用两条区间解释，比较对象变了，标准误也怎样跟着变。

### 03 · 两个 AI 做同一批题，为什么要按题号对齐？

同题的难度同时影响两个模型的得分，把两份记录按题号配对才能算出逐题差值。完整版还比较分别独立抽题时，如何计算均值差的不确定性。
