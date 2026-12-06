# S4E04 分镜脚本 · Attention 的统计真相：1964 年的核回归重生

- **频道**：钟形之外（BeyondTheBell）
- **集号**：S4E04（第四季《高维宇宙与基础模型》第 4 集）
- **目标档位**：硬核推导集（约 11–13 分钟，12 个核心章节，42 条口语化旁白短句，单行字幕严格 $\le 24$ 字）
- **舞台规范**：纯黑极简 3B1B 舞台（1280×720, 24fps）、语义着色 Cambria Math 公式、3× 超采样抗锯齿矢量图形、右下角小 `σ` 净空导视、AAC 单轨内嵌章节。

## 一、视觉色彩语义

| 色彩 | RGB | 语义 |
| :--- | :--- | :--- |
| `BLUE` 冰蓝 | `(123, 200, 255)` | 查询向量 $Q, q, x$ / 缩放后健康分布 / 线性注意力 $O(Nd^2)$ / 基因表达输入 |
| `GOLD` 琥珀金 | `(255, 199, 109)` | 键向量 $K, k_i, x_i$ / 核权重 $w_i$ / 带宽 $h$ 与缩放因子 $\sqrt{d_k}$ / 主控转录因子 TF |
| `CORAL` 珊瑚红 | `(247, 133, 128)` | 未缩放方差爆炸 / Softmax 独热坍缩与梯度消失 / 过窄带宽抖动 / $O(N^2)$ 内存墙 / 虚假共表达 |
| `MINT` 薄荷绿 | `(116, 224, 176)` | 值向量 $V, v_i, y_i$ / 最优平滑曲线 $\hat{m}(x)$ / 梯度恢复 / 单细胞基础模型与虚拟扰动逆转 |
| `VIOLET` 淡紫 | `(178, 152, 255)` | 核函数 $K_h$ / 特征映射 $\phi(\cdot)$ / 多头语义子空间 / 基因调控网络注意力权重 |

## 二、真实数据与确定性仿真核验（来源：`sim_check.py`）

1. **一维非线性曲线与 Nadaraya–Watson 三带宽实测（$n=44$，$\sigma=0.30$，种子 `20264401`）**：
   - 真函数 $m(x)=\sin(1.45x)+0.38\cos(2.65x)$；线性 OLS 回归均方误差 `0.5456`。
   - 高斯核 Nadaraya–Watson 估计：过窄带宽 $h=0.045$ 锯齿过拟合（MSE `0.1107`）；最优带宽 $h^*=0.191$ 丝滑贴合真曲线（MSE **`0.0606`**，较 OLS 降 **`88.9%`**）；过宽带宽 $h=1.05$ 抹平波峰欠拟合（MSE `0.3491`）。
2. **高斯核平滑与点积 Softmax 精确等价验证（$d=16, n=8, h=0.70, \tau=h^2=0.49$，种子 `20264402`）**：
   - 单位球面上高斯核权重 $w_i^{\text{NW}}$ 与 $\text{softmax}(q^\top k_i / h^2)$ 最大绝对误差 **`2.78 × 10⁻¹⁷`**，输出最大绝对误差 **`1.11 × 10⁻¹⁶`**（浮点机器精度级完全一致）。
3. **随机点积方差随维度 $d$ 爆炸与 $1/\sqrt{d}$ 恢复（各 20,000 次采样，种子 `20264403`）**：
   - $d=4$：未缩放方差 `4.04`（SD `2.01`，理论 `2.00`）→ 缩放方差 **`1.011`**；
   - $d=64$：未缩放方差 `63.90`（SD `7.99`，理论 `8.00`）→ 缩放方差 **`0.998`**；
   - $d=512$：未缩放方差 `505.63`（SD `22.49`，理论 `22.63`）→ 缩放方差 **`0.988`**。
4. **Softmax 饱和坍缩与梯度死亡实测（序列长 $L=32$，每维度 2,000 轮，种子 `20264404`）**：
   - $d=4$：未缩放最大权重 `0.350`，归一化熵 `0.649`；
   - $d=64$：未缩放最大权重飙至 `0.816`（熵跌至 `0.144`）vs 缩放后稳守 `0.166`（熵 `0.869`）；
   - $d=512$：未缩放平均最大权重 **`0.931`**，归一化熵暴跌至 **`0.048`**，Jacobian 梯度范数跌至 `0.088`；典型 16-token 样本未缩放最大权重高达 **`99.97%`**（几乎纯独热尖峰，梯度趋近归零）vs 缩放后最大权重 **`18.92%`**、梯度健壮。
5. **标准注意力 $O(N^2 d)$ vs 线性核注意力 $O(N d^2)$ 计算量（单头 $d=64$）**：
   - $N=512$：`33.6M` vs `4.2M`（**`8×`**）；
   - $N=4,096$：`2,147.5M` vs `33.6M`（**`64×`**）；
   - $N=16,384$：`34,359.7M` vs `134.2M`（**`256×`**）；
   - $N=19,264$（人类全基因组常见编码基因数）：`47,501M` vs `157.8M`（**`301×`**）。
6. **真实生物基础模型论文参数与单细胞 GRN 调控仿真（600 细胞 × 12 心肌基因，种子 `20264406`）**：
   - **Geneformer**（Theodoris et al., 2023, *Nature* 618:616–624）：预训练于约 **`3,000 万`**（精确 `2,990 万` / Genecorpus-30M）个人类单细胞转录组，用基因相对表达排序编码（Rank-Value Encoding）将细胞转化为基因“句子”，并通过 *in silico* 虚拟扰动在心肌病中锁定候选治疗靶点。
   - **scFoundation**（Hao et al., 2024, *Nature Methods* 21:1481–1491）：预训练于超 **`5,000 万`** 个人类单细胞，约 **`1 亿`** 参数，覆盖 **`19,264`** 个基因，采用读深感知（RDA）与非对称编码器-解码器 Transformer。
   - **12 基因心肌 GRN 教学仿真**：定向调控边恢复 AUROC，传统皮尔逊相关性仅 `0.860`（下游共靶基因 `MYH6` 与 `TNNT2` 虚假共表达高达 **`0.777`**），而上下文自注意力高达 **`0.985`**（把 `MYH6-TNNT2` 虚假权重压至 **`0.013`**，精准点亮上游主控转录因子 `GATA4` 权重 **`0.384`**）；虚拟扰动表型逆转榜前四名全锁定核心转录因子（`NKX2-5` `0.633`、`MEF2C` `0.543`、`GATA4` `0.531`、`TBX5` `0.520`），显著高于下游靶基因（`NPPA` `0.196`、`CPT1B` `0.082`）。

## 三、分场设计（四幕 · 12 章节）

| 幕 | 场景 ID | 章节名 | 核心画面 | 句数 |
| :---: | :--- | :--- | :--- | :---: |
| 第一幕 | `nw_1964_hook` | 1964 地球两端的核回归 | 左侧 1964 第比利斯（Nadaraya）↔ 巴尔的摩（Watson）双点连线 + 非线性散点 OLS 失灵 vs 局部平滑窗口；右侧 1964 → 2015 → 2017 → 2019 跨越半世纪脉络 | 4 |
| 第二幕 | `kde_to_nw_proof` | 零跳步：从核密度到核回归 | 左侧四行零跳步微积分推导（条件期望 → Parzen-Rosenblatt 联合核密度 → 积掉 $y$ 核 → Nadaraya–Watson 加权平均）；右侧局部核窗口切片动画 | 4 |
| 第二幕 | `bandwidth_bias_var` | 带宽与温度：偏方差拉锯战 | 左侧三带宽曲线动态对比（$h=0.045$ 锯齿 vs $h^*=0.191$ 贴合 vs $h=1.05$ 欠拟合）；右侧 U 型均方误差曲线（呼应 S1E06） | 3 |
| 第二幕 | `nw_is_attention` | 一行变形：核回归就是 Attention | 高斯核指数展开 $-\|q-k_i\|^2/(2h^2)=q^\top k_i/h^2-\text{const}$，分子分母公因子划消 → 瞬间变身 $\text{softmax}(QK^\top/\tau)V$ + 符号一一映射表（$10^{-17}$ 机器精度等价） | 4 |
| 第二幕 | `sqrt_d_variance_proof` | 为什么要除以 √d？方差推导 | 左侧零跳步证明 $\mathbb{E}[q^\top k]=0$、$\text{Var}(q^\top k)=\sum \text{Var}(q_j k_j)=d$（直接呼应 S1E01/E03）；右侧 $d=4,64,512$ 点积分布爆炸膨胀 vs 除以 $\sqrt{d}$ 稳守 $\mathcal{N}(0,1)$ | 4 |
| 第二幕 | `softmax_gradient_death` | Softmax 饱和与梯度死亡实测 | 左侧 $d=512$ 典型 16-token 权重对比（未缩放 `99.97%` 独热尖峰 vs 缩放 `18.92%` 柔和分布）；右侧随维度 $d$ 变化的归一化熵崩塌曲线（`0.870→0.048`）与梯度范数公式 $\partial p_i/\partial z_i=p_i(1-p_i)$ | 4 |
| 第三幕 | `attention_learnable_kernel` | 从固定核到可学习多头投影 | 左侧 $W_Q, W_K, W_V$ 把刚性欧氏距离扭曲为语义度量空间；右侧多头注意力（Multi-Head）并行多核分工 + 句法/指代/语义注意力连接弧线可视化 | 4 |
| 第三幕 | `kernel_trick_linear_attn` | 核技巧突围：突破 N² 复杂度 | 左侧矩阵乘法结合律视觉重排：$(N\times N)(N\times d)$ 内存墙 vs $\phi(Q)(\phi(K)^\top V)$ 的 $O(N d^2)$ 闪电通道；右侧对数坐标计算量对比（$N=19264$ 提速 `301×`） | 3 |
| 第四幕 | `single_cell_gene_sentence` | 细胞即句子：Geneformer 与 scFoundation | 左侧单细胞基因表达谱 → 基因“句子”词元化管线；右侧 **Geneformer**（2023 *Nature*，~3,000 万细胞，排名编码）与 **scFoundation**（2024 *Nature Methods*，5,000 万细胞、1 亿参数、19,264 基因）双雄架构图 | 4 |
| 第四幕 | `grn_attention_perturbation` | 基因调控网络与虚拟敲除实测 | 左侧 12 基因心肌网络：皮尔逊相关矩阵（AUROC `0.860`，`MYH6-TNNT2` 假相关 `0.777`）vs 自注意力矩阵（AUROC `0.985`，精准锁死 `GATA4` `0.384`）；右侧 *in silico* 虚拟敲除表型逆转排行榜（前四全是主控 TF） | 4 |
| 收束 | `takeaway` | 一张蓝图：跨世纪的平滑哲学 | 四柱串联全集脉络（1964 核回归 → $\sqrt{d}$ 守恒 → 可学习多头与线性核 → 单细胞基础模型）+ 下集 S4E05《对比学习与互信息》预告 | 2 |
| 结语 | `outro` | 结语 | 纯黑极简舞台 + 旋转核权重与注意力星轨徽章 + 哲学金句收束 | 2 |

## 四、主要参考文献与史料出处

- M. Rosenblatt (1956), *Remarks on Some Nonparametric Estimates of a Density Function*, Annals of Mathematical Statistics, 27(3), 832–837. https://doi.org/10.1214/aoms/1177728190
- E. Parzen (1962), *On Estimation of a Probability Density Function and Mode*, Annals of Mathematical Statistics, 33(3), 1065–1076. https://doi.org/10.1214/aoms/1177704472
- E. A. Nadaraya (1964), *On Estimating Regression*, Theory of Probability and Its Applications, 9(1), 141–142. https://doi.org/10.1137/1109020
- G. S. Watson (1964), *Smooth Regression Analysis*, Sankhyā: The Indian Journal of Statistics, Series A, 26(4), 359–372. https://www.jstor.org/stable/25049340
- D. Bahdanau, K. Cho & Y. Bengio (2015), *Neural Machine Translation by Jointly Learning to Align and Translate*, ICLR 2015 (arXiv:1409.0473). https://arxiv.org/abs/1409.0473
- A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser & I. Polosukhin (2017), *Attention Is All You Need*, NeurIPS 30 (arXiv:1706.03762). https://arxiv.org/abs/1706.03762
- Y.-H. H. Tsai, S. Bai, M. Yamada, L.-P. Morency & R. Salakhutdinov (2019), *Transformer Dissection: An Unified Understanding for Transformer's Attention via the Lens of Kernel*, EMNLP-IJCNLP 2019, pp. 4344–4353. https://aclanthology.org/D19-1443/
- A. Katharopoulos, A. Vyas, N. Pappas & F. Fleuret (2020), *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, ICML 2020 (arXiv:2006.16236). https://arxiv.org/abs/2006.16236
- C. V. Theodoris et al. (2023), *Transfer learning enables predictions in network biology* (Geneformer), Nature, 618(7965), 616–624. https://doi.org/10.1038/s41586-023-06139-9
- M. Hao et al. (2024), *Large-scale foundation model on single-cell transcriptomics* (scFoundation), Nature Methods, 21(8), 1481–1491. https://doi.org/10.1038/s41592-024-02305-7
