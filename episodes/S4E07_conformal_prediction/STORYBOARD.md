# S4E07 分镜脚本 · 给 AI 加上“我不知道”：共形预测（Conformal Prediction）

- **频道**：钟形之外（BeyondTheBell）
- **集号**：S4E07（第四季《高维宇宙与基础模型》第 7 集 · **全系列 27 集大结局**）
- **目标档位**：硬核推导集（约 12–13 分钟，12 个核心章节，41 条口语化旁白短句，单行字幕严格 $\le 24$ 字）
- **舞台规范**：纯黑极简 3B1B 舞台（1280×720, 24fps）、语义着色 Cambria Math 公式、3× 超采样抗锯齿矢量图形、右下角小 `σ` 净空导视、AAC 单轨内嵌章节。

## 一、视觉色彩语义

| 色彩 | RGB | 语义 |
| :--- | :--- | :--- |
| `BLUE` 冰蓝 | `(123, 200, 255)` | 校准集样本规模 $n$ / 黑盒模型预测 $\hat{f}(x), \hat{p}(y\mid x)$ / 测试样本 $X_{n+1}$ |
| `MINT` 薄荷绿 | `(116, 224, 176)` | 目标覆盖率 $1-\alpha$ / 共形预测集 $C(X_{n+1})$ / CQR 与 Mondrian 有效覆盖 |
| `GOLD` 琥珀金 | `(255, 199, 109)` | 分位数阈值 $\hat{q}$ / 有限样本覆盖定理 / 可交换性对称 / 全系列终章主色 |
| `CORAL` 珊瑚红 | `(247, 133, 128)` | 容错率 $\alpha$ / 过度自信 Softmax 幻觉 / 分布漂移违背 / 漏诊与毒性警报 |
| `VIOLET` 淡紫 | `(178, 152, 255)` | 非一致性分数 $s(x,y)$ / 排序秩 $\text{rank}$ / APS 累积评分 / 大模型共形事实性 |

## 二、真实数据与确定性仿真核验（来源：`sim_check.py`）

1. **现代深度网络过度自信校准仿真（呼应 Guo et al., ICML 2017，种子 `20264701`）**：
   - 4,000 个测试样本的 5 分类未校准深度网络：期望校准误差 `ECE = 0.2123`，最高置信区间平均预测概率达 **`96.4%`**，而实际正确率只有 **`75.5%`**——Softmax 输出绝不等于真实概率。
   - 历史脉络：1931 年 Bruno de Finetti 提出可交换性 → 1960s 柯尔莫哥洛夫（Andrey Kolmogorov，肖像源自 MFO / Konrad Jacobs, CC BY-SA 2.0 DE）建立算法随机性思想 → 其门生 Vladimir Vovk 与 Alex Gammerman、Vladimir Vapnik 于 1998 年（UAI）奠基直推置信机器 → 2002 年 Papadopoulos 等（ECML）提出切分（归纳）共形预测 → 2005 年 Vovk、Gammerman 与 Shafer 出版经典专著 *Algorithmic Learning in a Random World*。
2. **切分共形预测手算示例与 20,000 次非高斯蒙特卡洛验证（种子 `20264702` / `20264703`）**：
   - 手算校准集：$n = 19, \alpha = 0.10 \implies k = \lceil(19+1)(1-0.10)\rceil = 18$，取第 18 小的非一致性分数 $\hat{q} = 0.480$ 作为阈值，对任意新点输出集合 $C(X_{n+1}) = \{y : s(X_{n+1}, y) \le \hat{q}\}$。
   - 零跳步有限样本覆盖定理：由可交换性，$(s_1, \dots, s_n, s_{n+1})$ 的所有排列等概率，故 $s_{n+1}$ 的秩在 $\{1, \dots, n+1\}$ 上严格均匀分布，直接数数即得：
     $$1 - \alpha \;\le\; \frac{\lceil (n+1)(1-\alpha) \rceil}{n+1} \;\le\; \mathbb{P}\big(Y_{n+1} \in C(X_{n+1})\big) \;<\; 1 - \alpha + \frac{1}{n+1}$$
   - 20,000 次重尾偏态非高斯混合分布（Student-$t_{2.5}$ + 对数正态）仿真（$n=199, \alpha=0.10$）：实测覆盖率 **`90.05%`**，精准落在理论闭区间 **`[90.0%, 90.5%)`** 内，且秩直方图 20 个区间近乎完全平坦（约 `5.0%`）。
3. **自适应预测集合：APS 与 CQR（Romano et al., NeurIPS 2019 / 2020，种子 `20264704`）**：
   - **APS（分类）**：按预测概率从大到小累加至包含真类 $s(x,y)=\sum_{j:\hat p_j \ge \hat p_y}\hat p_j$。取 $\hat q = 0.88$ 时，清晰病例（最高概率 `0.93`）输出单标签 $|C(x)|=1$，模糊病例（`0.44 / 0.33 / 0.16 / 0.07`）自动扩大为 3 个候选标签 $|C(x)|=3$，直接用集合大小量化不确定性。
   - **CQR（异方差回归，1,500 校准 / 4,000 测试）**：传统等宽残差共形预测虽满足全局 `90.0%` 覆盖，但低噪声区过度保守（`100.0%`）、高噪声区严重欠覆盖（`76.0%`）；**CQR** 对分位数回归上下界做共形修正后，全局 **`90.5%`**，低噪声区 **`92.9%`**、高噪声区 **`89.0%`**，宽度随噪声自适应伸缩。
4. **魔法的边界与破局：分布漂移（Tibshirani et al., NeurIPS 2019; Gibbs & Candès, NeurIPS 2021，种子 `20264705`）**：
   - 协变量漂移仿真（$P_{\text{cal}}=\mathcal N(0,1) \to P_{\text{test}}=\mathcal N(0.85,1)$，误差随 $|x|$ 放大）：同分布时覆盖 **`90.0%`**；漂移后标准共形预测跌至 **`84.8%`**；用似然比权重 $w(x)=dP_{\text{test}}/dP_{\text{cal}}$ 做**加权共形预测**后恢复至 **`89.4%`**。
   - 在线时变漂移（$t=40$ 波动率突增 `1.85×`）：静态阈值漂移后覆盖率暴跌至 **`62.5%`**；**自适应共形推断（ACI）** 按负反馈 $\alpha_{t+1}=\alpha_t+\gamma(\alpha-\text{err}_t)$ 自动收紧阈值，漂移后平均覆盖率拉回 **`83.8%`** 并持续贴近 `90%`。
5. **大模型幻觉控制：共形语言建模与共形事实性（Quach et al., ICLR 2024; Mohri & Hashimoto, ICML 2024）**：
   - 将大模型生成回答拆解为原子事实陈述，用校准阈值 $\hat\tau$ 过滤不可靠断言（或在低把握时主动拒答 / 收紧陈述粒度），在任意黑盒大模型上给出严格的事实性风险控制。
   - **Mohri & Hashimoto (ICML 2024)** 在 GPT-4 闭卷问答与推理上的论文报告值：**FActScore（人物传记）** 事实正确率由基础约 **`30%`** 提升至 **`80%`**，**NaturalQuestions** 由 **`78%`** 提升至 **`93%`**，**MATH** 由 **`75%`** 提升至 **`95%`**。
6. **生物医药硬核落地：病理分诊与药物毒性 Mondrian 护栏**：
   - **AI 病理影像辅助诊断（Olsson et al., *Nature Communications* 2022）**：瑞典 STHLM3 前列腺穿刺活检队列（`7,788` 例训练/校准来自 `1,192` 名男性；`3,059` 例测试来自 `676` 名男性）。同中心内部测试（`794` 例）中，传统 AI 点预测出现 **`14`** 例癌症误诊（约 **`2%`**）；引入共形预测后，系统将 **`175`** 例模糊切片（**`22%`**）标记为不确定并移交人类病理医生，其余 **`78%`** 明确放行病例中错误降至仅 **`1 / 794`**（约 **`0.1%`**，误诊率大降 **`14×`**），且少量样本即可重新校准适配外部扫描仪与医院。
   - **不平衡药物毒性筛选与 Mondrian CP（Norinder et al., *JCIM* 2014; Alvarsson et al., *J. Pharm. Sci.* 2021，种子 `20264706`）**：制药毒理库中 `95%` 安全分子 vs 仅 `5%` 有毒分子（`4,000` 个测试分子，$\alpha=0.10$）。标准全局共形预测虽达到 `90.1%` 全局覆盖，却因多数类主导阈值导致**有毒分子覆盖率崩塌至 `36.0%`**；改用**按类别分别校准的 Mondrian 共形预测**后，有毒分子覆盖率牢牢锁在 **`92.5%`**（安全分子 **`89.4%`**），测试分子自然分流为 `49.1%` 明确安全、`13.3%` 明确有毒与 `37.5%` 模糊复测（送入湿实验）。

## 三、分场设计（四幕 · 12 章节）

| 幕 | 场景 ID | 章节名 | 核心画面 | 句数 |
| :---: | :--- | :--- | :--- | :---: |
| 第一幕 | `overconfident_hook` | 99% 自信为何频频翻车？ | 左：深度网络校准可靠性图（预测 `96.4%` vs 实测 `75.5%`，ECE `0.212`）；右：1973 柯尔莫哥洛夫肖像（Konrad Jacobs, MFO）+ `1931 → 1960s → 1998 → 2002 → 2024` 共形时间轴 | 4 |
| 第一幕 | `exchangeability_idea` | 唯一假设：可交换性 | 左：$n+1$ 个样本在任意排列 $\pi$ 下联合分布完全对称动画；右：同心嵌套层级（高斯 $\subset$ 参数族 $\subset$ i.i.d. $\subset$ 可交换性）与黑盒无关特性 | 3 |
| 第二幕 | `nonconformity_split` | 切分校准与非一致性分数 | 左：训练集 + 校准集切分流水线与分类/回归非一致性分数公式；右：$n=19$ 实测分数排序条形谱、第 `18` 位阈值 $\hat q = 0.480$ 切割线与预测集构造 | 4 |
| 第二幕 | `finite_sample_proof` | 零跳步证明：有限样本覆盖定理 | 左：四行零跳步排列秩均匀证明推出双边不等式 $1-\alpha \le P < 1-\alpha+\frac{1}{n+1}$；右：均匀秩槽位图 + 20,000 次重尾非高斯仿真实测 `90.05%` | 4 |
| 第二幕 | `adaptive_sets_aps_cqr` | 让集合大小会说话：APS 与 CQR | 左：APS 分类对比（清晰病例 $|C|=1$ vs 模糊病例 $|C|=3$）；右：异方差回归散点图对比固定宽度（高噪跌至 `76.0%`）与 CQR 自适应包络（高噪 `89.0%`） | 4 |
| 第二幕 | `shift_and_limits` | 魔法的边界：条件覆盖与分布漂移 | 左：协变量漂移对比柱（IID `90.0%` → 漂移 `84.8%` → 加权 CP `89.4%`）；右：在线时变漂移曲线（静态跌至 `62.5%` vs ACI 反馈跟踪 `83.8%`） | 3 |
| 第三幕 | `llm_conformal_hallucination` | 治大模型幻觉：共形事实性与拒答 | 左：大模型回答拆解为原子事实 → 评分 → 低于阈值 $\hat\tau$ 剪枝/拒答流水线；右：Mohri & Hashimoto (ICML 2024) 三大榜单实测对照（FActScore `30→80%`, NQ `78→93%`, MATH `75→95%`） | 4 |
| 第四幕 | `medical_pathology_triage` | 医疗影像分诊：移交人类医生 | 左：Olsson et al. (*Nature Comms* 2022) STHLM3 前列腺病理分诊流（`78%` 单标签自动放行 + `22%` 模糊移交病理医生）；右：误诊率对比柱（`14 / 794 ≈ 2%` 暴降至 `1 / 794 ≈ 0.1%`，降错 `14×`） | 4 |
| 第四幕 | `drug_toxicity_mondrian` | 药物毒性筛选：Mondrian 护栏 | 左：95% 安全 vs 5% 有毒极度不平衡下，全局阈值漏毒 vs Mondrian 分类双阈值 $\hat q_{\text{safe}}, \hat q_{\text{tox}}$；右：4,000 分子仿真柱对比（有毒覆盖 `36.0% → 92.5%`）与三向湿实验分流条 | 4 |
| 收束 | `episode_takeaway` | 共形预测全图景：诚实边界 | 四柱收束 S4E07 核心脉络（可交换性 → 秩均匀证明 → 大模型共形事实性 → 医疗与毒理安全阀） | 2 |
| 终章 | `series_finale_map` | 钟形之外 · 四季 27 集全图景 | 四季 27 集完整知识星图（S1 随机基石 → S2 信息似然 → S3 检验因果与生命科学 → S4 高维宇宙与基础模型），从 1689 伯努利黑罐呼应到 2024 共形预测 | 3 |
| 结语 | `outro` | 终章结语 | 纯黑极简舞台 + 发光共形预测集徽章 + 全系列终章金句与小 σ 致谢 | 2 |

## 四、主要参考文献与史料出处

- A. Gammerman, V. Vovk & V. Vapnik (1998), *Learning by Transduction*, Proceedings of UAI 1998, 148–155. https://arxiv.org/abs/1301.7375
- H. Papadopoulos, K. Proedrou, V. Vovk & A. Gammerman (2002), *Inductive Confidence Machines for Regression*, Proceedings of ECML 2002, 345–356. https://doi.org/10.1007/3-540-36755-1_29
- V. Vovk, A. Gammerman & G. Shafer (2005), *Algorithmic Learning in a Random World*, Springer. https://doi.org/10.1007/b106715
- C. Guo, G. Pleiss, Y. Sun & K. Q. Weinberger (2017), *On Calibration of Modern Neural Networks*, ICML 2017 (arXiv:1706.04599). https://arxiv.org/abs/1706.04599
- J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani & L. Wasserman (2018), *Distribution-Free Predictive Inference for Regression*, JASA, 113(523), 1094–1111. https://doi.org/10.1080/01621459.2017.1307116
- Y. Romano, E. Patterson & E. J. Candès (2019), *Conformalized Quantile Regression*, NeurIPS 2019 (arXiv:1905.03222). https://arxiv.org/abs/1905.03222
- R. J. Tibshirani, R. Foygel Barber, E. J. Candès & A. Ramdas (2019), *Conformal Prediction Under Covariate Shift*, NeurIPS 2019 (arXiv:1904.06019). https://arxiv.org/abs/1904.06019
- Y. Romano, M. Sesia & E. J. Candès (2020), *Classification with Valid and Adaptive Coverage*, NeurIPS 2020 (arXiv:2006.02544). https://arxiv.org/abs/2006.02544
- I. Gibbs & E. J. Candès (2021), *Adaptive Conformal Inference Under Distribution Shift*, NeurIPS 2021 (arXiv:2106.00170). https://arxiv.org/abs/2106.00170
- A. N. Angelopoulos & S. Bates (2023), *Conformal Prediction: A Gentle Introduction*, Foundations and Trends in Machine Learning, 16(4), 494–591. https://arxiv.org/abs/2107.07511
- V. Quach, A. Fisch, T. Schuster, A. Yala, J. H. Sohn, T. S. Jaakkola & R. Barzilay (2024), *Conformal Language Modeling*, ICLR 2024 (arXiv:2306.10193). https://arxiv.org/abs/2306.10193
- C. Mohri & T. Hashimoto (2024), *Language Models with Conformal Factuality Guarantees*, ICML 2024 (arXiv:2402.10978). https://arxiv.org/abs/2402.10978
- H. Olsson, K. Kartasalo, N. Mulliqi, M. Capuccini, P. Ruusuvuori, H. Samaratunga, B. Delahunt, C. Lindskog, E. A. M. Janssen, A. Blilie, M. Eklund et al. (2022), *Estimating diagnostic uncertainty in artificial intelligence assisted pathology using conformal prediction*, Nature Communications, 13, 7761. https://doi.org/10.1038/s41467-022-34945-8
- U. Norinder, L. Carlsson, S. Boyer & M. Eklund (2014), *Introducing Conformal Prediction in Predictive Modeling: A Transparent and Flexible Alternative to Applicability Domain Determination*, Journal of Chemical Information and Modeling, 54(6), 1596–1603. https://doi.org/10.1021/ci5001168
- J. Alvarsson, S. Arvidsson McShane, U. Norinder & O. Spjuth (2021), *Predicting With Confidence: Using Conformal Prediction in Drug Discovery*, Journal of Pharmaceutical Sciences, 110(1), 42–49. https://doi.org/10.1016/j.xphs.2020.09.055
