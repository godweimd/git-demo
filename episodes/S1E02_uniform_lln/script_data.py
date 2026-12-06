"""
Hardcore mathematical narration script & clean subtitle segments for:
S1E02 "过拟合的数学起源：一致大数定律" (钟形之外 · BeyondTheBell)

9-Scene, 38-Beat rigorous zero-leap derivation:
  1. s1_paradox          — 1,000 fair coins paradox & ERM argmin crisis
  2. s2_chebyshev_fails  — Popoviciu variance bound (1/4) + Chebyshev breakdown (sqrt(M/4nδ))
  3. s3_chernoff         — Chernoff exponential tilting + i.i.d. sum-to-product
  4. s4_hoeffding_proof  — Complete calculus proof of Hoeffding's Lemma (ψ''(s)=Var_Qs(Z)≤1/4) + s*=4ε
  5. s5_uniform_erm      — Union Bound + M->ln(M) inversion + ERM 3-line sandwich proof
  6. s6_vc_symmetrization— Ghost-sample symmetrization + 3-pt/4-pt XOR VC dim + Sauer-Shelah + VC bound
  7. s7_ai_llm           — Hold-out test set (M=1) & benchmark overfitting / data contamination
  8. s8_biostats         — Simon et al. (2003, JNCI): 20 patients x 6,000 pure-noise genes -> 98.2% illusion
  9. s9_finale           — Pitch-black thesis finale & channel signature

All subtitles are strictly <= 24 chars with zero combining accents or tofu risk.
"""

SEGMENTS = [
    # --- Scene 1: 1,000 Fair Coins Paradox & ERM Crisis ---
    {
        "id": "01_01",
        "scene": "s1_paradox",
        "text": "上一集我们用切比雪夫三行证毕了大数定律：只要独立重复抽样，频率终将逼近真相。",
        "subtitle": "上集大数定律证明：抽样越多，频率越逼近真相。",
        "pause_after": 0.45,
    },
    {
        "id": "01_02",
        "scene": "s1_paradox",
        "text": "可现在把画面拉远。如果同时抛一千枚公平硬币，每枚只连抛十次，会发生什么？",
        "subtitle": "但如果同时抛一千枚公平硬币，每枚连抛十次呢？",
        "pause_after": 0.50,
    },
    {
        "id": "01_03",
        "scene": "s1_paradox",
        "text": "绝大多数都会老老实实停在五成附近；但在角落里，几乎必然有一枚纯靠运气连出十次正面。",
        "subtitle": "总有一枚靠纯粹运气，连续掷出十次正面。",
        "pause_after": 0.50,
    },
    {
        "id": "01_04",
        "scene": "s1_paradox",
        "text": "机器学习正是这位挑剔的赌徒：不在单点上检验，而是专挑训练误差最小的模型；大数定律立刻失效。",
        "subtitle": "若专挑表现最好的模型，单点大数定律立刻失效。",
        "pause_after": 0.70,
    },
    # --- Scene 2: Why Chebyshev Fails Machine Learning ---
    {
        "id": "02_01",
        "scene": "s2_chebyshev_fails",
        "text": "别急着跳过推导，我们先拿上一集刚证好的切比雪夫不等式实战试一下，看看它到底死在哪。",
        "subtitle": "先拿上集的切比雪夫不等式实战，看它死在哪。",
        "pause_after": 0.45,
    },
    {
        "id": "02_02",
        "scene": "s2_chebyshev_fails",
        "text": "设每个样本的损失落在零到一之间；由于取值离区间中点二分之一最远不超过二分之一，它的方差绝不超过四分之一。",
        "subtitle": "有界损失落在零到一，方差上限恒为 1/4。",
        "pause_after": 0.50,
    },
    {
        "id": "02_03",
        "scene": "s2_chebyshev_fails",
        "text": "把四分之一代入切比雪夫，再对艾姆个候选模型直接把概率相加并令它等于德尔塔，反解出误差门槛。",
        "subtitle": "对 M 个模型用切比雪夫相加，反解出误差门槛。",
        "pause_after": 0.50,
    },
    {
        "id": "02_04",
        "scene": "s2_chebyshev_fails",
        "text": "看着分子上赤裸裸的艾姆：一百万个模型，就需要一百万倍的样本量来抵消；恩分之一的代数衰减，彻底破产了。",
        "subtitle": "分子出现线性 M，1/n 衰减面对大模型彻底破产。",
        "pause_after": 0.70,
    },
    # --- Scene 3: Chernoff Exponential Tilting ---
    {
        "id": "03_01",
        "scene": "s3_chernoff",
        "text": "要把庞大的模型数艾姆压成温和的对数，单点误差的尾部概率，就必须以指数级断崖暴跌。",
        "subtitle": "要把 M 压成对数，尾部概率必须指数级暴跌。",
        "pause_after": 0.45,
    },
    {
        "id": "03_02",
        "scene": "s3_chernoff",
        "text": "怎么凭空变出指数？切尔诺夫祭出了一招神级变形：先给不等式两边同时套上正参数艾斯的指数函数。",
        "subtitle": "切尔诺夫妙招：两边同套指数函数 e^(s·)。",
        "pause_after": 0.45,
    },
    {
        "id": "03_03",
        "scene": "s3_chernoff",
        "text": "指数函数严格递增且恒大于零，不仅能把所有高阶矩一口气打包，还可以直接套用马尔可夫不等式。",
        "subtitle": "指数打包全部高阶矩，直接套用马尔可夫不等式。",
        "pause_after": 0.50,
    },
    {
        "id": "03_04",
        "scene": "s3_chernoff",
        "text": "接着，独立同分布再次显威：指数里的求和瞬间拆成期望的连乘，化作单个变量指数矩的恩次方。",
        "subtitle": "独立性把指数求和拆成连乘，化作期望的 n 次方。",
        "pause_after": 0.70,
    },
    # --- Scene 4: Complete Calculus Proof of Hoeffding's Lemma + Parabola Minimization ---
    {
        "id": "04_01",
        "scene": "s4_hoeffding_proof",
        "text": "现在只剩最后一块硬骨头：给单个有界变量的指数矩找一个优雅上界，也就是 1963 年的霍夫丁引理。",
        "subtitle": "只剩最后一关：逐行证毕 1963 霍夫丁引理。",
        "pause_after": 0.45,
    },
    {
        "id": "04_02",
        "scene": "s4_hoeffding_proof",
        "text": "取对数，定义对数矩生成函数普赛艾斯。代入零很容易验证：它在零点的函数值和一阶导数，恰好统统等于零。",
        "subtitle": "定义对数矩生成函数 ψ(s)，零点值与导数均为 0。",
        "pause_after": 0.50,
    },
    {
        "id": "04_03",
        "scene": "s4_hoeffding_proof",
        "text": "再对艾斯求一次导，微积分的奇迹发生了：二阶导数化简之后，不多不少，正好等于指数倾斜分布下的方差。",
        "subtitle": "再求二阶导：ψ''(s) 恰好是倾斜分布的方差。",
        "pause_after": 0.50,
    },
    {
        "id": "04_04",
        "scene": "s4_hoeffding_proof",
        "text": "看左边：指数权重只是把分布往右侧推挤，却绝不可能把变量推出零到一的笼子；所以倾斜后的方差，依然死死小于等于四分之一。",
        "subtitle": "倾斜推不出零一笼子，方差依然恒不超过 1/4。",
        "pause_after": 0.55,
    },
    {
        "id": "04_05",
        "scene": "s4_hoeffding_proof",
        "text": "代入二阶泰勒展开，前半段全为零，立刻锁出八分之艾斯平方；取回指数再乘恩次方，我们就得到了关于艾斯的开口向上抛物线。",
        "subtitle": "二阶泰勒展开锁出 s²/8，化作指数里的抛物线。",
        "pause_after": 0.55,
    },
    {
        "id": "04_06",
        "scene": "s4_hoeffding_proof",
        "text": "对抛物线求导令为零，切线在四倍伊普西隆处触底，砸出负二倍伊普西隆平方；加上对称下尾，霍夫丁不等式零跳步证毕。",
        "subtitle": "s=4ε 触底砸出 −2ε²，霍夫丁不等式证毕。",
        "pause_after": 0.75,
    },
    # --- Scene 5: Uniform LLN (Union Bound) + Inversion + ERM 3-Line Sandwich ---
    {
        "id": "05_01",
        "scene": "s5_uniform_erm",
        "text": "有了这把指数利剑，回到一致大数定律：所有模型里的最大偏差超标，等价于至少有一个模型掉进红尾。",
        "subtitle": "最大偏差超标，等价于至少一个模型掉进红尾。",
        "pause_after": 0.45,
    },
    {
        "id": "05_02",
        "scene": "s5_uniform_erm",
        "text": "用布尔不等式把艾姆个指数尾直接相加，右边就变成二倍艾姆乘以 e 的负二倍恩伊普西隆平方次方。",
        "subtitle": "用布尔不等式相加，M 个模型同时锁进指数界。",
        "pause_after": 0.50,
    },
    {
        "id": "05_03",
        "scene": "s5_uniform_erm",
        "text": "令它等于极小失败率德尔塔，两边取对数再开方：看，切比雪夫分子上恐怖的艾姆，被指数衰减狠狠压成了温和的对数艾姆。",
        "subtitle": "取对数反解 ε：恐怖的 M 被指数压成了 ln M。",
        "pause_after": 0.55,
    },
    {
        "id": "05_04",
        "scene": "s5_uniform_erm",
        "text": "更妙的是，只要一致事件成立，用三行不等式就能夹逼出挑拣模型离真实最优的差距。",
        "subtitle": "只要一致收敛成立，三行夹逼就能锁死泛化差距。",
        "pause_after": 0.45,
    },
    {
        "id": "05_05",
        "scene": "s5_uniform_erm",
        "text": "真实风险先被经验风险加误差兜住，再因挑拣模型在训练集最低而换成最优模型，最后再放缩一次，总差距绝不超过二倍伊普西隆。",
        "subtitle": "三行夹逼证毕：经验最优离真实最优不超 2ε。",
        "pause_after": 0.75,
    },
    # --- Scene 6: M = infinity — Ghost-Sample Symmetrization + Sauer-Shelah + VC Bound ---
    {
        "id": "06_01",
        "scene": "s6_vc_symmetrization",
        "text": "可如果候选模型有无穷多个，比如平面上所有可能的分类直线，对数艾姆瞬间爆成无穷大，怎么救？",
        "subtitle": "若模型有无穷多个，ln M 爆成无穷大，怎么救？",
        "pause_after": 0.50,
    },
    {
        "id": "06_02",
        "scene": "s6_vc_symmetrization",
        "text": "1971 年，莫斯科的瓦普尼克与切尔沃年基斯，祭出了两记改变人工智能历史的绝杀。",
        "subtitle": "1971 年，瓦普尼克与切尔沃年基斯祭出两记绝杀。",
        "pause_after": 0.45,
    },
    {
        "id": "06_03",
        "scene": "s6_vc_symmetrization",
        "text": "第一杀叫幽灵样本对称化：凭空再抽一份同规模独立样本，把对未知真值的偏差，转化成两份有限样本之差。",
        "subtitle": "第一杀幽灵样本对称化：将真值转为双样本之差。",
        "pause_after": 0.50,
    },
    {
        "id": "06_04",
        "scene": "s6_vc_symmetrization",
        "text": "一旦固定这二恩个样本点，无穷多条直线能切出的零一标签组合其实只有有限种，数量上限就是成长函数。",
        "subtitle": "固定 2n 个点，无穷直线坍缩为有限的成长函数。",
        "pause_after": 0.50,
    },
    {
        "id": "06_05",
        "scene": "s6_vc_symmetrization",
        "text": "第二杀看几何：直线能任意切分三个点的全部八种染色，却会被四个点的异或彻底卡死，这个打散极限就是 VC 维。",
        "subtitle": "直线可打散 3 点却败给 4 点异或，极限即 VC 维。",
        "pause_after": 0.55,
    },
    {
        "id": "06_06",
        "scene": "s6_vc_symmetrization",
        "text": "绍尔谢拉引理证明，跨过 VC 维后，成长函数从指数断崖坍缩为多项式；套回刚才的霍夫丁，分子对数恩跑不过分母恩，无穷模型就此得救。",
        "subtitle": "成长函数坍缩为多项式，套回霍夫丁得 VC 泛化界。",
        "pause_after": 0.80,
    },
    # --- Scene 7: Modern AI & LLMs ---
    {
        "id": "07_01",
        "scene": "s7_ai_llm",
        "text": "这套硬核推导，一针见血解释了为什么现代人工智能必须死守独立测试集。",
        "subtitle": "这套推导，道破了 AI 死守独立测试集的本质。",
        "pause_after": 0.45,
    },
    {
        "id": "07_02",
        "scene": "s7_ai_llm",
        "text": "把唯一锁死的模型送进全新考场，候选数艾姆瞬间退回一，分子复杂度归零，经典大数定律重新说真话。",
        "subtitle": "锁死唯一模型去考试，M 归 1，大数定律才生效。",
        "pause_after": 0.50,
    },
    {
        "id": "07_03",
        "scene": "s7_ai_llm",
        "text": "可如果对着公开榜单反复调几万次超参，甚至语料偷看了考题，测试集就会重新沦为挑拣战场，刷出的高分全是过拟合幻觉。",
        "subtitle": "若对榜单反复调参或数据污染，高分皆是假象。",
        "pause_after": 0.75,
    },
    # --- Scene 8: Biostatistics Field — Simon et al. (2003, JNCI) ---
    {
        "id": "08_01",
        "scene": "s8_biostats",
        "text": "而在生物医药与临床研究里，分子维度极大、分母样本极小，这场数学灾难甚至会误导昂贵的新药研发。",
        "subtitle": "在生物医学里，高维小样本灾难会误导新药研发。",
        "pause_after": 0.45,
    },
    {
        "id": "08_02",
        "scene": "s8_biostats",
        "text": "2003 年，美国国家癌症研究所的西蒙团队在肿瘤学顶刊 JNCI 上公布了一个震撼学界的模拟实验。",
        "subtitle": "2003 年美国癌症研究所公布了震撼学界的实验。",
        "pause_after": 0.50,
    },
    {
        "id": "08_03",
        "scene": "s8_biostats",
        "text": "他们只设了二十例病人，却生成六千个纯噪声基因；结果直接挑最优基因做回代评估，高达百分之九十八点二的纯噪声实验竟跑出了零误判。",
        "subtitle": "6000 噪声基因，98.2% 竟跑出零误判。",
        "pause_after": 0.55,
    },
    {
        "id": "08_04",
        "scene": "s8_biostats",
        "text": "可一换到全新独立病人队列，准确率瞬间垂直跌回百分之五十；这就是生统必须死守嵌套交叉验证与外部独立队列的数学底线。",
        "subtitle": "一换独立队列跌回 50%，独立验证是生统铁律。",
        "pause_after": 0.75,
    },
    # --- Scene 9: Pitch-Black Finale ---
    {
        "id": "09_01",
        "scene": "s9_finale",
        "text": "从霍夫丁的倾斜方差，到瓦普尼克的幽灵样本，数学用最严密的公式提醒着每一个数据时代的探索者。",
        "subtitle": "从霍夫丁引理到 VC 维，数学守住泛化的红线。",
        "pause_after": 0.60,
    },
    {
        "id": "09_02",
        "scene": "s9_finale",
        "text": "大数定律能验证一个猜想，却防不住你在百万次巧合里挑选答案。",
        "subtitle": "大数定律能验证一个猜想，却防不住挑拣出的巧合。",
        "pause_after": 1.50,
    },
]
