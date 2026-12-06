"""
Story-driven narration script & clean subtitle segments for:
"大数定律的推导：伯努利的二十年执念与切比雪夫的三行绝杀"
(3Blue1Brown frameless pitch-black cinematic style)

All subtitles are kept concise (<= 24 Chinese chars per beat) so reading pace stays calm
and cinema typography stays crisp on a single line at 1920x1080.
"""

SEGMENTS = [
    # --- Scene 1: 1689 Basel, Jacob Bernoulli & the Hidden Urn ---
    {
        "id": "01_01",
        "scene": "s1_bernoulli",
        "text": "1689年的瑞士巴塞尔，数学家雅各布·伯努利，正盯着一个装满黑白石子的神秘黑罐。",
        "subtitle": "1689 年巴塞尔，雅各布·伯努利凝视着一个装满石子的黑罐。",
        "pause_after": 0.45,
    },
    {
        "id": "01_02",
        "scene": "s1_bernoulli",
        "text": "哪怕不懂数学的人也凭直觉相信：摸出的石子越多，样本比例就越接近罐子里的真实占比。",
        "subtitle": "直觉告诉我们：抽样越多，频率就越逼近真相。",
        "pause_after": 0.50,
    },
    {
        "id": "01_03",
        "scene": "s1_bernoulli",
        "text": "可伯努利却被这个问题折磨了整整二十年：凭什么直觉一定是真的？运气会不会一直把我们骗下去？",
        "subtitle": "但伯努利苦思二十年：凭什么直觉一定是对的？",
        "pause_after": 0.70,
    },
    # --- Scene 2: Random Walks & Bernoulli's 20-Year Struggle ---
    {
        "id": "02_01",
        "scene": "s2_walks",
        "text": "如果我们把每一次独立抽样的平均值画成曲线，刚开始它会在真值附近剧烈震荡。",
        "subtitle": "抽样初期，样本均值在真值 μ 附近剧烈震荡。",
        "pause_after": 0.45,
    },
    {
        "id": "02_02",
        "scene": "s2_walks",
        "text": "但随着次数不断增加，无数条混乱轨迹，仿佛被一只无形的手，慢慢收束进狭窄的误差通道里。",
        "subtitle": "随着次数增加，所有轨迹被收束进 ±ε 的窄带。",
        "pause_after": 0.50,
    },
    {
        "id": "02_03",
        "scene": "s2_walks",
        "text": "伯努利用极其繁琐的二项式展开，艰难啃下了第一个证明，却因为不够优雅，直到去世八年后才被公开发表。",
        "subtitle": "伯努利用繁琐的二项式展开证毕，去世八年后才问世。",
        "pause_after": 0.70,
    },
    # --- Scene 3: 1867 St. Petersburg, Chebyshev Enters ---
    {
        "id": "03_01",
        "scene": "s3_chebyshev",
        "text": "整整一百五十年后，在圣彼得堡，俄国数学家切比雪夫给出了一记震撼数学界的降维打击。",
        "subtitle": "1867 年圣彼得堡，切比雪夫给出了震撼的降维打击。",
        "pause_after": 0.45,
    },
    {
        "id": "03_02",
        "scene": "s3_chebyshev",
        "text": "他发现，根本不需要关心随机变量具体长什么形状，只要知道它的方差西格玛平方。",
        "subtitle": "无需知道具体分布形状，只需抓住方差 σ²。",
        "pause_after": 0.45,
    },
    {
        "id": "03_03",
        "scene": "s3_chebyshev",
        "text": "就能用这条极其简洁的不等式，死死锁住它偏离均值超过伊普西隆的概率上限。",
        "subtitle": "切比雪夫不等式，死死锁住了跑偏的概率上限。",
        "pause_after": 0.70,
    },
    # --- Scene 4: Geometric Proof of Chebyshev's Inequality ---
    {
        "id": "04_01",
        "scene": "s4_proof",
        "text": "这条不等式的推导，只需要两步几何直觉。方差的本质，是偏差平方在整个分布上的加权平均。",
        "subtitle": "方差的本质，是偏差平方 (x − μ)² 的加权总和。",
        "pause_after": 0.50,
    },
    {
        "id": "04_02",
        "scene": "s4_proof",
        "text": "现在我们把中间安全区全部扔掉，只保留两侧偏离超过伊普西隆的红色危险尾部，总和只会变小。",
        "subtitle": "只保留两侧红色尾部，积分总和必然变小。",
        "pause_after": 0.50,
    },
    {
        "id": "04_03",
        "scene": "s4_proof",
        "text": "再把尾巴上更大的偏差平方，统统压低成门槛伊普西隆平方，提出常数后，剩下的恰好就是尾部概率。",
        "subtitle": "将尾部偏差压低至 ε²，提出常数即得尾部概率。",
        "pause_after": 0.50,
    },
    {
        "id": "04_04",
        "scene": "s4_proof",
        "text": "两边同时除以伊普西隆平方，切比雪夫不等式，三行之内优雅落定。",
        "subtitle": "两边同除 ε²，切比雪夫不等式瞬间诞生。",
        "pause_after": 0.70,
    },
    # --- Scene 5: The Knock-Out Blow — Variance Shrinks by 1/n ---
    {
        "id": "05_01",
        "scene": "s5_shrink",
        "text": "现在迎来最后的临门一脚：把恩次独立同分布的测量求平均，得到样本均值。",
        "subtitle": "将 n 次独立同分布观测求平均，得到样本均值。",
        "pause_after": 0.45,
    },
    {
        "id": "05_02",
        "scene": "s5_shrink",
        "text": "独立性让所有交叉波动彼此抵消，总方差线性相加成恩倍方差；而系数恩分之一平方后变成恩方分之一。",
        "subtitle": "独立性抵消交叉项，样本均值方差骤缩为 σ² / n。",
        "pause_after": 0.55,
    },
    {
        "id": "05_03",
        "scene": "s5_shrink",
        "text": "看着左边的分布曲线：随着抽样次数恩飙升，曲线被狠狠压成一根针，两侧红尾瞬间清零。",
        "subtitle": "n 不断飙升，分布曲线坍缩成针，红尾概率清零。",
        "pause_after": 0.50,
    },
    {
        "id": "05_04",
        "scene": "s5_shrink",
        "text": "把它代进切比雪夫不等式，分母上多出一个无情的恩；当恩趋向无穷，跑偏的概率上限彻底归零。",
        "subtitle": "代入切比雪夫不等式，当 n → ∞，跑偏概率归零。",
        "pause_after": 0.75,
    },
    # --- Scene 6: Finale — Order Emerging from Chaos ---
    {
        "id": "06_01",
        "scene": "s6_finale",
        "text": "不必假设世界服从正态分布，只需独立重复与有限方差，混沌在庞大数量面前终将低头。",
        "subtitle": "只需独立重复与有限方差，混沌终将在大数前低头。",
        "pause_after": 0.55,
    },
    {
        "id": "06_02",
        "scene": "s6_finale",
        "text": "单次随机不可预测，但无穷次重复，必将显露秩序。这就是大数定律的数学力量。",
        "subtitle": "单次随机不可预测，无穷重复必将显露秩序。",
        "pause_after": 1.40,
    },
]
