# S4E02 分镜脚本 · James-Stein 悖论：三维以上，样本均值不再最优

- **频道**：钟形之外（BeyondTheBell）
- **集号**：S4E02（第四季《高维宇宙与基础模型》第 2 集）
- **目标档位**：硬核推导集（约 13 分 38 秒，13 个章节，46 条口语化旁白短句，单行字幕严格 $\le 24$ 字）
- **舞台规范**：纯黑极简 3B1B 舞台（1280×720, 24fps）、语义着色 Cambria Math 公式、2×/3× 超采样抗锯齿矢量图形、右下角小 `σ` 净空导视、AAC 单轨内嵌章节。

## 一、视觉色彩语义

| 色彩 | RGB | 语义 |
| :--- | :--- | :--- |
| `BLUE` 冰蓝 | `(123, 200, 255)` | 原始观测 $X$ / 样本均值 MLE / 维度 $p$ / OLS 无收缩 |
| `GOLD` 琥珀金 | `(255, 199, 109)` | 真值参数 $\theta$ / 收缩中心与群体均值 / 历史里程碑与定理 |
| `CORAL` 珊瑚红 | `(247, 133, 128)` | 高维噪声 $\varepsilon$ / 方差 $\sigma^2$ / 过长误差 / 低计数假阳性 |
| `MINT` 薄荷绿 | `(116, 224, 176)` | James-Stein 收缩估计 $\hat\theta_{\text{JS}}$ / 风险下降增益 / `limma` & `DESeq2` 收益 |
| `VIOLET` 淡紫 | `(178, 152, 255)` | 经验贝叶斯先验 $\tau^2$ / 散度 $\nabla\cdot g$ / 岭回归与 Weight Decay $\lambda$ |

## 二、真实数据与确定性仿真核验（来源：`sim_check.py`）

1. **1970 MLB 18 名击球手真实数据（Efron & Morris 1975, *JASA*, Table 1）**：
   - 前 45 次击球全体均值 $\bar y = 0.2654$，标准差 $\hat\sigma = 0.0658$，自由度 $k-3=15$，收缩保留因子 $c = 0.2117$（向均值拉回 78.8%）。
   - MLE 总平方误差 `0.0753` vs James-Stein 总平方误差 `0.0213`（精确提升 `3.53` 倍，总误差下降 `71.7%`；方差稳定 arcsin 变换版 `0.0215`，`3.50` 倍），18 人中 `16` 人更准。
   - 典型个例：Roberto Clemente（`.400` → JS `.294` vs 剩余赛季 `.346`，经典“克莱门特难题”）、Frank Robinson（`.378` → `.289` vs `.298`）、Thurman Munson（`.178` → `.247` vs `.316`）、Max Alvis（`.156` → `.242` vs `.200`）。
2. **高维噪声正交与观测过长仿真（$\|\theta\|=3.0$，30,000 次蒙特卡洛）**：
   - $p=1$: $P(\|X\|>\|\theta\|)=49.9\%$；$p=3$: $63.4\%$（均值夹角 $60.1^\circ$）；$p=10$: $93.5\%$（$75.1^\circ$，长度比 $1.42\times$）；$p=20$: $99.9\%$（$79.6^\circ$）；$p=50$: $100.0\%$（$83.5^\circ$，长度比 $2.55\times$）。
3. **精确风险曲线（非中心卡方级数展开 + 40,000 次正部蒙特卡洛，MLE 基准 = 1.000）**：
   - $p=3$: 零点 JS `0.667` / $\text{JS}^+$ `0.534`；$p=5$: `0.400` / `0.275`；$p=10$: `0.200` / `0.124`；$p=20$: `0.100` / `0.059`。对一切 $\theta\in\mathbb{R}^p$ 严格低于 1.000。
4. **高维岭回归与 Weight Decay 仿真（$n=75, p=45$，种子 `20264202`）**：
   - OLS 测试 MSE `2.347`（$\|\hat\beta\|=2.929$）→ 最优 Ridge（$\lambda=16.36$）测试 MSE `1.254`（下降 `46.6%`，$\|\hat\beta\|=2.036$ 逼近真值 `2.377`）。
5. **生物医药 1 · `limma` 调节 t 统计量仿真（$G=20,000$ 基因，$n=3$/组，$d_g=4, d_0=4, s_0^2=0.25$，种子 `20264203`）**：
   - Top-500 假阳性从 `155` 降至 `70`（真阳性 `345 → 430`）；Top-1000 真阳性检出 `553 → 679`（`+126`）；全局 ROC-AUC `0.9164 → 0.9432`。
6. **生物医药 2 · `DESeq2` RNA-seq MA-plot 收缩仿真（$G=2,500$ 基因，$n=3$/组，种子 `20264204`）**：
   - 低计数无差异基因假尖峰（$|\log_2\text{FC}|>1.5$）从 `37` 清零至 `0`；高计数真实差异基因幅值保留 `89.0%`；整体 $\log_2\text{FC}$ MSE 从 `0.2490` 降至 `0.1348`（下降 `45.8%`）。

## 三、分场设计（四幕 · 12 章节）

| 幕 | 场景 ID | 章节名 | 核心画面 | 句数 |
| :---: | :--- | :--- | :--- | :---: |
| 第一幕 | `stein_paradox_hook` | 1956 斯坦因的惊世悖论 | 三维门槛球体动画 + 1809 高斯 / 1950 沃德 / 1956-61 斯坦因徽章 / 1975 埃弗隆历史时间轴 | 4 |
| 第一幕 | `baseball_1970` | 1970 棒球 18 人收缩奇迹 | 18 位 MLB 球员前 45 击球 → 向 .265 收缩箭线图 + SSE 柱状对比（0.0753 → 0.0213，3.53×） | 4 |
| 第二幕 | `geometry_overlength` | 高维几何：观测为何必然过长？ | 左图高维直角三角形（$\theta \perp \varepsilon \Rightarrow \|X\| > \|\theta\|$）向原点垂足投影；右图维度 $p$ vs 过长概率曲线（50%→100%） | 4 |
| 第二幕 | `js_formula_intro` | James-Stein 公式与正部修正 | 醒目语义着色公式 + $(p-2)$ 维度门控标尺 + 径向收缩曲线（普通 JS 负翻号 vs 正部 $\text{JS}^+$ 截断） | 4 |
| 第二幕 | `stein_lemma_proof` | 斯坦因引理：分部积分消去真值 | 风险展开交叉项 $\mathbb{E}[(X_i-\theta_i)g_i(X)]$ + 高斯密度导数曲线 + 零跳步分部积分三行证明 | 3 |
| 第二幕 | `risk_dominance_proof` | 三行绝杀：一致风险占优证明 | 左侧散度计算与 SURE 三行绝杀推导；右侧 $p=3,5,10,20$ 精确风险曲线全线压在 1.0 红线之下 | 4 |
| 第二幕 | `empirical_bayes_view` | 经验贝叶斯与“克莱门特难题” | 层次贝叶斯两层网络（$\theta_i \sim \mathcal{N}(0,\tau^2) \to X_i$）与后验权重映射 + 克莱门特个例与总误差权衡 | 4 |
| 第三幕 | `ridge_weight_decay` | 岭回归与大模型 Weight Decay | 左侧 SVD 轴收缩因子 $\frac{d_j^2}{d_j^2+\lambda}$ 柱图；右侧 $n=75,p=45$ 岭回归 $\lambda$ 测试误差 U 曲线（2.347→1.254） | 4 |
| 第三幕 | `llm_shrinkage_modern` | 大模型里的现代收缩家族 | 纯黑极简三列机制图谱：标签平滑（向均匀分布收缩）、AdamW/LoRA（参数向零收缩）、多任务/MoE（跨任务借力） | 3 |
| 第四幕 | `bio_limma_eb` | 基因芯片与 limma 调节 t 统计量 | 左侧 $s_g^2 \to \tilde s_g^2$ 方差向 $s_0^2$ 收缩箭流图；右侧 20,000 基因小样本假阳性暴跌与 AUC/Top-500 对比 | 4 |
| 第四幕 | `bio_deseq2_lfc` | RNA-seq 与 DESeq2 倍数收缩 | 左右/动态对照 2,500 基因 MA-plot（原始低计数喇叭口发散 vs 经验贝叶斯收缩后低计数清零、高计数保真 89%） | 4 |
| 收束 | `takeaway` + `outro` | 一张蓝图与结语 | 四步知识蓝图 + 下集 S4E03《PCA、SVD 与低秩世界的奥秘》预告 + 纯黑哲学金句收束 | 4 |

## 四、主要参考文献与史料出处

- C. Stein (1956), *Inadmissibility of the Usual Estimator for the Mean of a Multivariate Normal Distribution*, Proceedings of the Third Berkeley Symposium on Mathematical Statistics and Probability, Vol. 1, pp. 197–206.
- W. James & C. Stein (1961), *Estimation with Quadratic Loss*, Proceedings of the Fourth Berkeley Symposium on Mathematical Statistics and Probability, Vol. 1, pp. 361–379.
- B. Efron & C. Morris (1973), *Stein's Estimation Rule and Its Competitors—An Empirical Bayes Approach*, JASA, 68(341), 117–130.
- B. Efron & C. Morris (1975), *Data Analysis Using Stein's Estimator and Its Generalizations*, JASA, 70(350), 311–319.
- B. Efron & C. Morris (1977), *Stein's Paradox in Statistics*, Scientific American, 236(5), 119–127.
- C. M. Stein (1981), *Estimation of the Mean of a Multivariate Normal Distribution*, Annals of Statistics, 9(6), 1135–1151.
- A. E. Hoerl & R. W. Kennard (1970), *Ridge Regression: Biased Estimation for Nonorthogonal Problems*, Technometrics, 12(1), 55–67.
- G. K. Smyth (2004), *Linear Models and Empirical Bayes Methods for Assessing Differential Expression in Microarray Experiments*, Statistical Applications in Genetics and Molecular Biology, 3(1), Article 3.
- M. I. Love, W. Huber & S. Anders (2014), *Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2*, Genome Biology, 15(12), 550.
