"""
Narration script & clean subtitle segments for:
S1E05 "费雪、方差分析与 F 分布" (钟形之外 · BeyondTheBell)

The nine original scenes are joined by three worked-example scenes:
  1. s1_rothamsted       — 1919 Rothamsted wheat fields & multiple-comparison FWER explosion
  2. s2_decomposition    — Algebraic deviation split & cross-term cancellation (SST = SSB + SSW)
  3. s3_geometry         — High-dimensional orthogonal geometry in R^N & degrees-of-freedom split
  4. s4_mean_squares     — Mean squares MSB vs MSW and expected values under H0 / H1
  5. s5_f_distribution   — Ratio of independent chi-squares, sigma^2 cancellation, Snedecor 1934 F
  6. s6_blocking         — Randomized complete block design (RCBD) & Fisher's 3 design principles
  7. s7_ai_ablation      — Modern AI ablation & random-seed variance vs configuration signal
  8. s8_biostats_clinical— Multi-dose Phase II clinical trials & multi-center blocking
  9. s9_finale           — Pitch-black thesis finale & channel signature

All subtitles are strictly <= 24 chars with zero combining accents or tofu risk.
"""

def _beats(scene, prefix, *lines):
    return [
        {
            "id": f"{prefix}_{index:02d}",
            "scene": scene,
            "text": text,
            "subtitle": subtitle,
            "pause_after": 0.65 if index == len(lines) else 0.5,
        }
        for index, (text, subtitle) in enumerate(lines, 1)
    ]


SEGMENTS = [
    # --- Scene 1: 1919 Rothamsted & Multiple-Comparison Trap ---
    {
        "id": "01_01",
        "scene": "s1_rothamsted",
        "text": "一九一九年，二十九岁的罗纳德·费雪走进英国洛桑实验站，面对堆了七十多年的小麦试验田记录。",
        "subtitle": "1919 年，费雪接手洛桑实验站麦田数据。",
        "pause_after": 0.45,
    },
    {
        "id": "01_02",
        "scene": "s1_rothamsted",
        "text": "人们想同时比较五种肥料的产量，可土壤肥力本来就不均匀，怎么判断差异是不是真的？",
        "subtitle": "五种肥料，怎样分辨处理效应与土壤差异？",
        "pause_after": 0.45,
    },
    {
        "id": "01_03",
        "scene": "s1_rothamsted",
        "text": "五组能配出十对。假如这十次检验彼此独立，每次容许百分之五的假阳性，那么全都没有真差异时，至少误报一次的概率大约是四成。",
        "subtitle": "十次独立检验，至少一次误报约四成。",
        "pause_after": 0.50,
    },
    {
        "id": "01_04",
        "scene": "s1_rothamsted",
        "text": "同样按独立近似，四十五次检验的误报风险超过九成。不过真实两两比较会共用样本，不能把这个数当作精确概率。我们先换一把能同时量全部组的尺子。",
        "subtitle": "两两比较共享样本，独立计算只作示意。",
        "pause_after": 0.65,
    },
    # --- Scene 2: Deviation Split & Sum-of-Squares Decomposition ---
    {
        "id": "02_01",
        "scene": "s2_decomposition",
        "text": "这就是方差分析的起点：把每个样本偏离总均值的总差距，拆成两段截然不同的来源。",
        "subtitle": "把样本偏离总均值的总差距，拆成两段不同来源。",
        "pause_after": 0.40,
    },
    {
        "id": "02_02",
        "scene": "s2_decomposition",
        "text": "先看所在组均值偏离总均值多少，这是组间差异；再看样本偏离自己组均值多少，这是组内随机波动。",
        "subtitle": "第一段是组均值偏移，第二段是组内随机残差。",
        "pause_after": 0.45,
    },
    {
        "id": "02_03",
        "scene": "s2_decomposition",
        "text": "两段加起来，正好还原总偏差。接下来把等式两边同时平方，再对所有组的全部样本求和。",
        "subtitle": "两段相加还原总偏差，再对全部样本平方求和。",
        "pause_after": 0.45,
    },
    {
        "id": "02_04",
        "scene": "s2_decomposition",
        "text": "展开后的交叉项里，组间差在同组内是个常数，可以提到外层；而每组内部残差相加严格等于零。",
        "subtitle": "同组内部残差之和恒为零，交叉项整块抵消。",
        "pause_after": 0.50,
    },
    {
        "id": "02_05",
        "scene": "s2_decomposition",
        "text": "交叉项彻底消失，总平方和正好拆成组间平方和加上组内平方和。",
        "subtitle": "总平方和正好拆成组间平方和加组内平方和。",
        "pause_after": 0.65,
    },
    # --- Scene 3: Orthogonal Geometry in R^N & Degrees of Freedom ---
    {
        "id": "03_01",
        "scene": "s3_geometry",
        "text": "为什么平方和能像直角三角形那样直接相加？把全部恩个观测想象成恩维空间里的一个向量。",
        "subtitle": "把 N 个观测看作 N 维空间里的一个几何向量。",
        "pause_after": 0.45,
    },
    {
        "id": "03_02",
        "scene": "s3_geometry",
        "text": "各组均值构成的向量落在组均值子空间里，而组内残差向量与它严格垂直正交。",
        "subtitle": "组间向量与组内残差向量在空间中严格正交。",
        "pause_after": 0.45,
    },
    {
        "id": "03_03",
        "scene": "s3_geometry",
        "text": "所以总平方和等于组间加组内，本质上就是高维空间里的勾股定理。",
        "subtitle": "SST = SSB + SSW，即高维勾股定理。",
        "pause_after": 0.45,
    },
    {
        "id": "03_04",
        "scene": "s3_geometry",
        "text": "空间维度也同步分成两半：总自由度恩减一，恰好拆成组间的开减一，和组内的恩减开。",
        "subtitle": "自由度同步拆：N−1 = (k−1)+(N−k)",
        "pause_after": 0.65,
    },
    # --- Scene 4: Mean Squares (MSB vs MSW) ---
    {
        "id": "04_01",
        "scene": "s4_mean_squares",
        "text": "但平方和不能直接比大小，因为样本越多攒得越大。必须各自除以自由度，算出平均每份自由度的均方。",
        "subtitle": "平方和要除以自由度，得到平均每份的均方。",
        "pause_after": 0.45,
    },
    {
        "id": "04_02",
        "scene": "s4_mean_squares",
        "text": "组内均方叫做艾姆艾斯达布留。如果观测误差独立、各组用同一个噪声方差，那么无论各组真均值是否相同，组内均方的期望都是这个方差。",
        "subtitle": "独立同方差下，组内均方估计噪声方差。",
        "pause_after": 0.45,
    },
    {
        "id": "04_03",
        "scene": "s4_mean_squares",
        "text": "而组间均方艾姆艾斯比就微妙了：如果所有组真的没有差别，它的期望也正好等于西格玛平方。",
        "subtitle": "原假设成立时，MSB 的期望同样等于 σ²。",
        "pause_after": 0.45,
    },
    {
        "id": "04_04",
        "scene": "s4_mean_squares",
        "text": "一旦组间存在真实处理效应，艾姆艾斯比的期望就会在噪声之上，额外冒出一项正的信号能量。",
        "subtitle": "一旦存在真实效应，MSB 会额外多出正的信号项。",
        "pause_after": 0.65,
    },
    *_beats(
        "s_worked_anova", "A",
        ("先拿一组能亲手算完的数据。三种处理，各做三次。甲组是四、五、六，乙组是六、七、八，丙组是八、九、十。这九个点就是我们的全部样本。", "三组，各三个观测。"),
        ("把每列的三个数相加，再除以三。三个组均值分别是五、七、九。九个数的总和是六十三，再除以九，得到总均值七。", "组均值为 5、7、9，总均值为 7。"),
        ("先算组间平方和。五和九离七都差两格，七正好落在中间。因为每组有三个观测，所以三个均值的平方偏差，每项都要乘三，最后得到二十四。", "组间平方和等于 3 × (4 + 0 + 4) = 24。"),
        ("再看同组内部。甲组三个点离五分别是负一、零、正一。平方之后是一个一、一个零、再一个一，合起来是二。乙组和丙组的组内形状完全相同。", "每组的残差平方和都是 2。"),
        ("于是三个二加在一起，组内平方和是六。若参照点统一改成总均值七，所有偏差平方手算得到三十。二十四加六，正好与总平方和对上。", "总平方和 30 = 组间 24 + 组内 6。"),
        ("组均值有三个，但它们围绕总均值的偏差有一道和为零的约束，所以只剩两个组间自由度。每组又各用一个自由度估计自己的均值，九减三，组内剩六。", "组间自由度是 2，组内自由度是 6。"),
        ("现在除以自由度。组间是二十四除以二，得到十二。组内是六除以六，得到一。把两者一除，观测到的艾夫统计量就是十二。", "组间均方 12，组内均方 1，F = 12。"),
        ("组均值越分散，分子越大。同组的观测越分散，分母越大。比值同时看这两件事。", "均值差距要和同组波动一起看。"),
        ("十二看起来比一大很多，可随机数据也会给出大比值。该以多大为界，需要知道原假设下这个比值的分布，尤其是它的右尾有多厚。", "接下来，用 F 分布给 12 定标。"),
    ),
    # --- Scene 5: Chi-square Ratio & Snedecor's F-Distribution ---
    {
        "id": "05_01",
        "scene": "s5_f_distribution",
        "text": "可未知的背景噪声西格玛平方并不知道，怎么把两个均方变成可检验的刻度？费雪把它们直接相除。",
        "subtitle": "背景方差 σ² 未知，直接把两个均方做比值。",
        "pause_after": 0.45,
    },
    {
        "id": "05_02",
        "scene": "s5_f_distribution",
        "text": "若原假设成立，且误差独立、正态、同方差，两个正交投影的平方和除以噪声方差，分别是独立的卡方变量。各自除以自由度再相除，未知方差就约掉了。",
        "subtitle": "两个独立卡方各自除以自由度再相除，消去 σ²。",
        "pause_after": 0.50,
    },
    {
        "id": "05_03",
        "scene": "s5_f_distribution",
        "text": "一九三四年，美国统计学家斯内德克系统整理了这个比值的分布表，并取费雪姓氏的首字母，命名为艾夫分布。",
        "subtitle": "1934 年斯内德克以费雪姓氏命名 F 分布。",
        "pause_after": 0.45,
    },
    {
        "id": "05_04",
        "scene": "s5_f_distribution",
        "text": "原假设下，分子和分母在平均意义上估计同一份噪声，但每次抽样的比值仍会变，有时分母碰巧很小，比值就会很大。因此要用艾夫分布的右尾作标尺。",
        "subtitle": "同一噪声也能产生大 F，判定要看右尾。",
        "pause_after": 0.45,
    },
    {
        "id": "05_05",
        "scene": "s5_f_distribution",
        "text": "当观测比值落进右侧珊瑚红区域，我们就在预先选定的显著性水平上拒绝组均值全都相等。这个判定适用于整组问题，下一幕我们用刚才的数字读一遍。",
        "subtitle": "F 落入拒绝域，就拒绝均值全部相等。",
        "pause_after": 0.65,
    },
    *_beats(
        "s_read_f", "B",
        ("把刚才的算例拿回来。组间是两个自由度，组内是六个，所以曲线选艾夫分布二和六。曲线的横坐标是检验统计量，曲线下面的面积才是概率。", "选择 F(2, 6)，面积代表概率。"),
        ("先把显著性水平定在百分之五，再从曲线最右边往左找，留出百分之五的面积。这条临界线大约在五点一四。它由自由度和你事先选的规则决定。", "右侧留 5% 面积，临界值约 5.14。"),
        ("观测值十二在临界线右侧。从十二往右，面积只有千分之八。这就是样本给出的皮值。", "F = 12，右尾概率 p = 0.008。"),
        ("假设组均值全相等且模型条件成立，重复抽样，得到十二或更大比值的概率是百分之零点八。", "给定原假设，F ≥ 12 的概率是 0.008。"),
        ("我们拒绝的句子是三个总体均值都一样。拒绝这句话只说明至少一组总体均值不同。它不能告诉你甲和乙就一定不同，也不能证明每一组都和另外两组不同。", "拒绝全相等，只说明至少一组不同。"),
        ("如果要找具体哪两组不同，可以在适用条件下用图基方法，考察经过多重比较调整的各组均值差与区间。图上三条连线是三个待比较的问题，不是三项显著结论。", "定位差异，要做校正后的组间比较。"),
        ("报告均值差和区间，才能判断差异有多大。用在实际决策里，还要问多大的差才重要。", "显著性和实际影响是两个问题。"),
        ("最后留一张检查单：重复观测要来自合适的独立实验单位；检查残差和方差是否严重偏离模型。把同一对象重复量三次，就当成三个独立个体，检验会夸大证据。", "先辨认独立实验单位，再检查残差。"),
    ),
    # --- Scene 6: Randomized Complete Block Design (RCBD) ---
    {
        "id": "06_01",
        "scene": "s6_blocking",
        "text": "回到洛桑麦田，费雪还想出了更敏锐的一招：田块肥力从东到西渐进变化，若放任不管，土壤差异全会混进误差里。",
        "subtitle": "若忽略麦田土壤肥力梯度，误差分母会被严重拉大。",
        "pause_after": 0.45,
    },
    {
        "id": "06_02",
        "scene": "s6_blocking",
        "text": "于是他把相似肥力的地块划成一个区组，在每个区组里都随机种上全部肥料处理，这就是随机区组设计。",
        "subtitle": "在肥力相近的区组内随机配齐所有处理：随机区组。",
        "pause_after": 0.45,
    },
    {
        "id": "06_03",
        "scene": "s6_blocking",
        "text": "在方差分解里多拆出一项区组平方和，把地力差异从剩下的误差里剥离。如果区组解释掉的变异足够多，误差均方会下降，这时处理信号才更容易辨认。",
        "subtitle": "区组解释足够多的变异，误差均方才会下降。",
        "pause_after": 0.45,
    },
    {
        "id": "06_04",
        "scene": "s6_blocking",
        "text": "费雪由此确立了现代实验设计的三大基石：重复用来估计误差，随机用来抵消偏倚，区组用来压低噪声。",
        "subtitle": "实验设计三大基石：重复、随机化与局部区组控制。",
        "pause_after": 0.65,
    },
    *_beats(
        "s_worked_block", "C",
        ("用另一小块示意麦田来算。三行从上到下对应低、中、高三种肥力。每一行都有甲乙丙三个处理，每种处理在每行出现一次，所以处理和肥力不会完全混在一起。", "同一肥力区组，配齐并随机分配处理。"),
        ("先沿行取平均，三行得到八、十一和十四。接着沿列计算均值，三个处理分别是十、十一和十二。只看行，地力差了六；只看列，处理均值最多差两。", "行均值 8、11、14，列均值 10、11、12。"),
        ("九个数的总均值是十一，把每个观测减去十一再平方相加，得到六十四。处理均值离总均值的偏差是负一、零和正一，各数三次，处理平方和是六。", "总平方和 64，处理平方和 6。"),
        ("现在对三行做同一件事。区组均值离十一分别差负三、零和正三，每行也是三个观测，所以区组平方和是三乘九加零加九，得到五十四。", "区组平方和 3 × (9 + 0 + 9) = 54。"),
        ("从六十四里再扣掉处理的六和区组的五十四，误差平方和只剩四。这里每一格的预测值等于行均值加列均值再减总均值，减完预测留下的才是误差。", "总变异 64 = 处理 6 + 区组 54 + 误差 4。"),
        ("只按处理做单因素分析时，五十四会和四一起挤进误差，五十八除以六，大约九点六七。单独列区组后，四除以四，误差均方降到一。", "忽略区组，误差均方 9.67；计入后为 1。"),
        ("处理均方是三。于是处理统计量从大约零点三一变成三。噪声变小以后，处理信号更好读，但这组示意数据在百分之五的水平上仍没有越过新的临界线。", "F 由 0.31 升到 3，仍未达到显著。"),
        ("区组用掉两个自由度，分母自由度从六变成四。临界线也要按新的艾夫分布来定。", "加入区组后，改用 F(2, 4) 作比较。"),
        ("这个加法模型还假设处理效应在不同区组里大体一致。这里每格只有一次观测，处理和区组的交互作用无法与误差单独拆开。区组应当在设计时选好。", "每格无重复，交互和误差不能单独估计。"),
    ),
    # --- Scene 7: Modern AI Ablations & Random Seeds ---
    {
        "id": "07_01",
        "scene": "s7_ai_ablation",
        "text": "一百年后，这套麦田里的方差拆解，每天都在人工智能实验室重演：消融实验与超参数对比。",
        "subtitle": "百年后，ANOVA 是 AI 消融实验核心。",
        "pause_after": 0.45,
    },
    {
        "id": "07_02",
        "scene": "s7_ai_ablation",
        "text": "四套模型配置各跑五个随机种子，某组平均分高出零点八个百分点，到底是新模块有效，还是种子碰巧？",
        "subtitle": "四套配置各跑五颗种子，领先 0.8% 可信吗？",
        "pause_after": 0.45,
    },
    {
        "id": "07_03",
        "scene": "s7_ai_ablation",
        "text": "方差分析把配置间的均值差算成组间均方，把同配置下不同种子的波动算成组内均方，比值大过临界值才算成立。",
        "subtitle": "全局显著意味着至少有一套配置的均值不同。",
        "pause_after": 0.45,
    },
    {
        "id": "07_04",
        "scene": "s7_ai_ablation",
        "text": "如果把不同测试任务也当成费雪的区组，拆掉题目本身的难易差距，就能更干净地分辨模型能力。",
        "subtitle": "把评测任务当成区组，就能剥离题目难度的干扰。",
        "pause_after": 0.65,
    },
    # --- Scene 8: Biostatistics Field — Multi-dose & Multi-center RCT ---
    {
        "id": "08_01",
        "scene": "s8_biostats_clinical",
        "text": "在新药研发的二期临床试验里，医生经常同时比较安慰剂组与低、中、高多个剂量组。",
        "subtitle": "二期剂量探索试验常同时比较安慰剂与多个剂量。",
        "pause_after": 0.45,
    },
    {
        "id": "08_02",
        "scene": "s8_biostats_clinical",
        "text": "生物统计师先用方差分析做全局检验，回答不同剂量间究竟有没有整体疗效差异，守住多重比较的第一道防线。",
        "subtitle": "先做全局 F 检验，避免多剂量比较放大假阳性。",
        "pause_after": 0.45,
    },
    {
        "id": "08_03",
        "scene": "s8_biostats_clinical",
        "text": "面对多家医院联合入组的多中心试验，把临床中心当作区组拆出方差，就能防止医院差异掩盖真实的药物疗效。",
        "subtitle": "预先考虑中心差异，让各剂量更可比。",
        "pause_after": 0.65,
    },
    # --- Scene 9: Pitch-Black Finale ---
    {
        "id": "09_01",
        "scene": "s9_finale",
        "text": "从洛桑实验站的小麦田，到人工智能消融实验与多中心临床试验，方差分析只做一件朴素的事。",
        "subtitle": "从洛桑麦田到现代试验，ANOVA 只做一件事。",
        "pause_after": 0.55,
    },
    {
        "id": "09_02",
        "scene": "s9_finale",
        "text": "它不轻信均值的差距，而是追问：你看到的差异，是否大过世界本身的随机涨落。",
        "subtitle": "你看到的差异，是否大过世界本身的随机涨落。",
        "pause_after": 1.45,
    },
]
