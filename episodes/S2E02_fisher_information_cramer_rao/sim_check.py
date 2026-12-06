"""S2E02 分镜数字核对：所有写进旁白的模拟数值都由本脚本真实算出。

运行：python episodes/S2E02_fisher_information_cramer_rao/sim_check.py
"""

import numpy as np

rng = np.random.default_rng(20261205)


def gaussian_mean(n=25, sigma=2.0, reps=200_000):
    x = rng.normal(0.0, sigma, size=(reps, n))
    return x.mean(axis=1).var(), sigma**2 / n


def bernoulli(n=50, p=0.3, reps=200_000):
    x = rng.binomial(1, p, size=(reps, n))
    return x.mean(axis=1).var(), p * (1 - p) / n


def cauchy(n=50, reps=20_000):
    """柯西位置参数 gamma=1：I = 1/(2 gamma^2)，CR 下界 = 2/n。"""
    x = rng.standard_cauchy(size=(reps, n))
    med = np.median(x, axis=1)
    mean = x.mean(axis=1)
    # MLE：从中位数起点做牛顿/不动点迭代
    th = med.copy()
    for _ in range(50):
        r = x - th[:, None]
        score = (2 * r / (1 + r**2)).sum(axis=1)
        hess = (2 * (r**2 - 1) / (1 + r**2) ** 2).sum(axis=1)  # d score / d th 的相反数的负号见下
        # d score/d th = -sum 2(1 - r^2)/(1 + r^2)^2 ；牛顿：th - score/(d score/d th)
        dscore = -(2 * (1 - r**2) / (1 + r**2) ** 2).sum(axis=1)
        step = np.where(dscore < 0, score / (-dscore), 0.0)
        th = th + np.clip(step, -1, 1)
    # 统计量的离散程度：均值用四分位距，避免方差不存在
    q = lambda a: np.subtract(*np.percentile(a, [75, 25]))
    return {
        "bound": 2.0 / n,
        "var_median": med.var(),
        "var_mle": th.var(),
        "iqr_mean": q(mean),
        "iqr_median": q(med),
        "eff_median": (2.0 / n) / med.var(),
        "eff_mle": (2.0 / n) / th.var(),
        "median_asym": np.pi**2 / (4 * n),
    }


def uniform_counterexample(n=20, theta=1.0, reps=400_000):
    x = rng.uniform(0, theta, size=(reps, n))
    est = (n + 1) / n * x.max(axis=1)
    return est.mean(), est.var(), theta**2 / (n * (n + 2)), theta**2 / n


def pk_design(k=np.log(2) / 6.0, V=1.0, grid=np.linspace(0, 48, 4801)):
    """单室静脉推注 C(t)=exp(-k t)/V，参数 (V, k)，加性高斯噪声 sigma=1。
    两点采样 det(FIM) = [C1 C2 (t2-t1)/V]^2，比较几种方案。"""
    def det_fim(times):
        t = np.asarray(times, float)
        c = np.exp(-k * t) / V
        g = np.stack([-c / V, -t * c], axis=1)  # dC/dV, dC/dk
        fim = g.T @ g
        return np.linalg.det(fim), fim

    best = (0, None)
    for i, t1 in enumerate(grid[::20]):
        for t2 in grid[::20]:
            if t2 <= t1:
                continue
            d, _ = det_fim([t1, t2])
            if d > best[0]:
                best = (d, (t1, t2))
    out = {"k": k, "t_half": 6.0, "1/k": 1 / k, "best_pair": best[1], "best_det": best[0]}
    for name, ts in {
        "0h + 1/k": [0.0, 1 / k],
        "0.5h + 1h": [0.5, 1.0],
        "2h + 4h": [2.0, 4.0],
        "24h + 48h": [24.0, 48.0],
    }.items():
        d, fim = det_fim(ts)
        cov = np.linalg.inv(fim) if np.linalg.matrix_rank(fim) == 2 else None
        out[name] = (d, float(np.sqrt(cov[1, 1])))
    base = out["0h + 1/k"][1]
    for name in ("0h + 1/k", "0.5h + 1h", "2h + 4h", "24h + 48h"):
        out["k 标准误相对最优倍数 " + name] = out[name][1] / base
    return out


if __name__ == "__main__":
    print("Gaussian mean:", gaussian_mean())
    print("Bernoulli:", bernoulli())
    for k, v in cauchy().items():
        print("Cauchy", k, v)
    print("Uniform(0,theta) 无偏估计: mean, var, exact, 'CR bound':", uniform_counterexample())
    for k, v in pk_design().items():
        print("PK", k, v)
