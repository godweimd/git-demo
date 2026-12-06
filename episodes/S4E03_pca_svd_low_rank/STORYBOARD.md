# S4E03 分镜脚本 · PCA、SVD 与低秩世界的奥秘

- **频道**：钟形之外（BeyondTheBell）
- **集号**：S4E03（第四季《高维宇宙与基础模型》第 3 集）
- **目标档位**：硬核推导集（约 11–13 分钟，12 个核心章节，42 条口语化旁白短句，单行字幕严格 $\le 24$ 字）
- **舞台规范**：纯黑极简 3B1B 舞台（1280×720, 24fps）、语义着色 Cambria Math 公式、3× 超采样抗锯齿矢量图形、右下角小 `σ` 净空导视、AAC 单轨内嵌章节。

## 一、视觉色彩语义

| 色彩 | RGB | 语义 |
| :--- | :--- | :--- |
| `BLUE` 冰蓝 | `(123, 200, 255)` | 数据矩阵 $X$ / 右奇异向量 $V$ / 特征向量 $v_i$ / 主成分坐标 |
| `GOLD` 琥珀金 | `(255, 199, 109)` | 奇异值 $\sigma_i$ / 特征值 $\lambda_i$ / 总能量与最优定理 / 历史里程碑 |
| `CORAL` 珊瑚红 | `(247, 133, 128)` | 垂直残差 / 截断尾误差 / 全量微调过拟合 / Marchenko–Pastur 噪声海 |
| `MINT` 薄荷绿 | `(116, 224, 176)` | 正交投影 / 左奇异向量 $U$ / LoRA 低秩更新 $BA$ / 生物真信号与 ALRA 修复 |
| `VIOLET` 淡紫 | `(178, 152, 255)` | 协方差矩阵 $S$ / 秩 $r,k$ / 零空间 $\ker(B)$ / 基因共表达模块 |

## 二、真实数据与确定性仿真核验（来源：`sim_check.py`）

1. **二维相关生物测量点云（$n=48$，种子 `20264301`）**：
   - 协方差矩阵特征值 $\lambda_1 = 5.0102$、$\lambda_2 = 0.5452$，第一主成分解释 `90.2%` 总方差。
   - OLS 纵向回归斜率 `0.7327` vs 皮尔逊正交拟合（PCA）斜率 `0.8936`；正交残差均方误差 PCA `0.5452` 严格小于 OLS `0.5870`，且严格验证勾股守恒 $\lambda_1 + \lambda_2 = 5.5554$。
2. **2×2 线性映射的 SVD 几何分解**：
   - $A = \begin{pmatrix} 2.15 & 0.95 \\ 0.55 & 1.35 \end{pmatrix}$ 拆解为旋转 $V^\top \to$ 沿坐标轴拉伸 $\Sigma = \text{diag}(2.592, 0.919) \to$ 旋转 $U$，单位圆平滑变形为倾斜椭圆。
3. **72×72 结构化矩阵低秩逼近实测（种子 `20264302`）**：
   - Rank 1：`66.7%` 能量 / `2.8%` 存储；Rank 3：`89.1%` 能量 / `8.4%` 存储；
   - Rank 6：`98.5%` 能量 / `16.8%` 存储（Frobenius 误差由 `14.844` 降至 `3.119`，谱范数误差由 `9.832` 降至 `1.029`）；
   - Rank 12：`99.0%` 能量 / `33.6%` 存储。
4. **GPT-3 175B 微调真实论文数据（Hu et al., ICLR 2022, Table 4）**：
   - 全量微调（Full FT）：`175,255.8M` 可训练参数（`100%`），WikiSQL `73.8%`、MNLI `89.5%`、SAMSum R1 `52.0`。
   - LoRA（紧凑版）：`4.7M` 参数（仅 **`0.0027%`**，压缩超 37,000 倍；论文总体报告最高万倍级缩减），WikiSQL `73.4%`、MNLI **`91.7%`**、SAMSum R1 **`53.8`**。
   - LoRA（高秩版）：`37.7M` 参数（`0.0215%`），WikiSQL **`74.0%`**、MNLI `91.6%`、SAMSum R1 `53.4`。
5. **LoRA 低秩微调与过拟合仿真（$d=64, r^*=4, n=180$，种子 `20264303`）**：
   - 零样本基准 MSE `5.3525`；Rank 1 (`3.1%` 参数) `3.7091` → Rank 2 (`6.2%`) `2.2874` → **Rank 4 (`12.5%`) `0.0182`**（最佳泛化点）；
   - 继续放开秩至全量 Rank 64 (`100%` 参数)，训练误差最低（`0.1171`），但测试 MSE 反升至 **`0.0990`**（恶化 **`5.4` 倍**）。
6. **单细胞 RNA-seq 去噪与基因模块仿真（400 细胞 × 800 基因，4 免疫亚群 + 1 跨谱系增殖程序，种子 `20264304`）**：
   - **Marchenko–Pastur 与 Gavish–Donoho 阈值**：$\beta = 0.5$，噪声 $\sigma = 0.35$，MP 理论上界 `16.899`，GD 盲估最优硬阈值 `19.587`（$\omega(0.5)=2.172$）；前 5 个真实生物奇异值尖峰 `[165.7, 118.7, 103.9, 73.7, 67.6]` 鹤立鸡群，第 6 奇异值 `16.689` 精准落入噪声海；截断秩 5 去噪后 RMSE 从 `0.3492` 骤降至 `0.0478`（下降 **`86.3%`**）。
   - **ALRA 保留真零补全（65% 技术脱落）**：原始观测与真值相关性仅 `0.510`；普通秩 5 SVD 虽将相关性拉升至 `0.963`，却把真实生物零的保留率摧毁至 **`0.3%`**；ALRA 以负尾镜像分位数 $|q_{0.001}|$ 截断后，真实生物零保留率跃回 **`95.0%`**，技术脱落找回率达 **`100.0%`**，相关性稳守 **`0.954`**。

## 三、分场设计（四幕 · 12 章节）

| 幕 | 场景 ID | 章节名 | 核心画面 | 句数 |
| :---: | :--- | :--- | :--- | :---: |
| 第一幕 | `pearson_1901_hook` | 1901 皮尔逊的垂直拟合 | 左侧 OLS 纵向残差 vs 右侧皮尔逊正交垂足拟合动态对比 + 1910 皮尔逊真迹肖像（复用 S1E04）+ 百年里程碑条 | 4 |
| 第二幕 | `pca_two_faces_pythagoras` | 勾股定理：最小误差即最大方差 | 动态旋转单位轴 $u$，同屏展示勾股直角三角形 $\|x_i\|^2=(x_i^\top u)^2+\|r_i\|^2$ 与方差/残差互补扫描双曲线 | 3 |
| 第二幕 | `lagrange_eigen_proof` | 拉格朗日乘子与特征分解 | 左侧四行零跳步拉格朗日求导推 $Su=\lambda u$ 与正交性证明；右侧 2D 协方差椭圆主轴 $v_1,v_2$ 与 $\sqrt{\lambda_1},\sqrt{\lambda_2}$ | 4 |
| 第二幕 | `svd_geometry_dance` | 奇异值分解：旋转、拉伸、再旋转 | 3B1B 标志性三步几何管线：单位圆 $(v_1,v_2) \xrightarrow{V^\top}$ 对齐坐标轴 $\xrightarrow{\Sigma}$ 拉伸椭圆 $\xrightarrow{U}$ 旋转定型 + 外积展开式与 $X^\top X=V\Sigma^2 V^\top$ | 4 |
| 第二幕 | `eckart_young_theorem` | Eckart–Young 最佳低秩定理 | 左侧奇异值谱截断 $X_k$（前 $k$ 保留 vs 尾端丢弃）；右侧四行零跳步维度交集证明（$\dim(\ker B)+\dim(W_{k+1})=p+1>p$） | 4 |
| 第二幕 | `rank_energy_spectrum` | 低秩压缩与奇异值骤降实测 | 72×72 矩阵在 Rank 1 / 3 / 6 / 12 逐级清晰化画廊 + 奇异值陡降谱与累积能量曲线（Rank 6 锁住 98.5% 能量） | 3 |
| 第三幕 | `lora_intrinsic_rank` | 大模型微调之谜与 LoRA 骨架 | 左侧 GPT-3 175B 稠密更新矩阵 $\Delta W$（$12288\times 12288$）vs 右侧瘦长低秩旁路 $B\cdot A$（$B=0$ 零初始化、$\alpha/r$ 缩放、推理零延迟合并） | 4 |
| 第三幕 | `lora_gpt3_and_sim` | LoRA 实测：万倍压缩反超全量 | 左侧 Hu et al. (2022) GPT-3 175B 真实三榜单对比（4.7M vs 175.3B，MNLI 91.7% vs 89.5%）；右侧 $d=64$ 仿真 U 型测试曲线（Rank 4 `0.0182` vs 全量 `0.0990`） | 4 |
| 第四幕 | `scrna_svd_mp_law` | 单细胞去噪与 Marchenko–Pastur | 左侧 400×800 单细胞奇异值直方图 + MP 理论噪声海曲线 + GD 最优硬阈值 `19.587` 切出 5 根生物尖峰；右侧 RMSE 降 86.3% 对比 | 4 |
| 第四幕 | `scrna_alra_gene_modules` | ALRA 保留真零与基因模块 | 左侧普通 SVD 毁掉真零（0.3%）vs ALRA 负尾镜像阈值拉回 95.0% 真零分布图；右侧 4×4 右奇异向量 $V$ 基因共表达模块载荷矩阵 + 免疫细胞 PCA 散点 | 4 |
| 收束 | `takeaway` | 一张蓝图：低秩世界的秩序 | 四柱串联全集脉络（1901 皮尔逊 → SVD/EY → LoRA → 单细胞）+ 下集 S4E04《Attention 的统计真相》预告 | 2 |
| 结语 | `outro` | 结语 | 纯黑极简舞台 + 旋转低秩奇异轴徽章 + 哲学金句收束 | 2 |

## 四、主要参考文献与史料出处

- K. Pearson (1901), *On Lines and Planes of Closest Fit to Systems of Points in Space*, Philosophical Magazine, Series 6, 2(11), 559–572. https://doi.org/10.1080/14786440109462720
- H. Hotelling (1933), *Analysis of a complex of statistical variables into principal components*, Journal of Educational Psychology, 24(6), 417–441 & 24(7), 498–520. https://doi.org/10.1037/h0071325
- C. Eckart & G. Young (1936), *The approximation of one matrix by another of lower rank*, Psychometrika, 1(3), 211–218. https://doi.org/10.1007/BF02288367
- A. Aghajanyan, L. Zettlemoyer & S. Gupta (2021), *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*, ACL-IJCNLP 2021, pp. 7319–7328. https://aclanthology.org/2021.acl-long.568/
- E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang & W. Chen (2022), *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022 (arXiv:2106.09685). https://arxiv.org/abs/2106.09685
- V. A. Marchenko & L. A. Pastur (1967), *Distribution of eigenvalues for some sets of random matrices*, Mathematics of the USSR-Sbornik, 1(4), 457–483. https://doi.org/10.1070/SM1967v001n04ABEH001994
- M. Gavish & D. L. Donoho (2014), *The Optimal Hard Threshold for Singular Values is 4/√3*, IEEE Transactions on Information Theory, 60(8), 5040–5053. https://doi.org/10.1109/TIT.2014.2323359
- G. C. Linderman, J. Zhao, M. Roulis, P. Bielecki, R. A. Flavell, B. Nadler & Y. Kluger (2022), *Zero-preserving imputation of single-cell RNA-seq data*, Nature Communications, 13, 192. https://doi.org/10.1038/s41467-021-27729-z
