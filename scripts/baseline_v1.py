"""研究基准 v1 的统计与报告组件（只读地用 quant/ 的引擎，不改它）。

协议见 research/PROTOCOL-V1.md（v1.2.1）。本模块只做三件事：

1. 把日净值折成月度算术主动收益，并按 §4.2 算 Newey–West HAC 单侧 p 值；
2. 按 §4.4 做 9 个假设的 Holm–Bonferroni 阶梯（报 `p_adj`，不是固定门槛）；
3. 按 §4.5 给 A/B/C 定级（5bp 主检验、10bp 只看 CAGR 方向、20bp 压力测试）。

所有函数都是纯函数，方便 tests/ 用人工短序列验证。
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

PROTOCOL_VERSION = "v1.2.1"
ALPHA = 0.05
FAMILY_SIZE = 9  # 3 策略 × 3 标的；成本档不进检验族
COST_TIERS = (5.0, 10.0, 20.0)  # 滑点 bp，单边
PRIMARY_TIER = 5.0
BOOT_REPS = 2000
BOOT_BLOCK = 3
BOOT_SEED = 20261205
MIN_MONTH_DAYS = 15  # 首个残月不足 15 个交易日则并入下一个月

_ND = NormalDist()


# --------------------------------------------------------------------------- #
# 月度收益与主动收益
# --------------------------------------------------------------------------- #
def monthly_returns(eq: pd.Series, min_days: int = MIN_MONTH_DAYS) -> pd.Series:
    """把日净值折成月度算术收益；首个不足 `min_days` 天的残月并入下一个月。

    返回索引为 `pd.PeriodIndex(freq="M")`，值为该月内日收益的复利。
    """
    r = eq.dropna().pct_change().dropna()
    if len(r) == 0:
        return pd.Series(dtype=float)
    key = r.index.to_period("M")
    out = (1.0 + r).groupby(key).prod() - 1.0
    counts = r.groupby(key).size()
    if len(out) > 1 and counts.iloc[0] < min_days:
        merged = (1.0 + out.iloc[0]) * (1.0 + out.iloc[1]) - 1.0
        out = pd.concat([pd.Series([merged], index=out.index[1:2]), out.iloc[2:]])
        counts = counts.iloc[1:]
        counts.iloc[0] = counts.iloc[0]
    return out.astype(float)


def monthly_active(eq_strat: pd.Series, eq_bench: pd.Series) -> pd.Series:
    """月度主动收益 D_t = R_strategy,t − R_benchmark,t（同一交易日索引）。"""
    if not eq_strat.index.equals(eq_bench.index):
        raise ValueError("策略与基准的交易日索引不一致，不能比较")
    a = monthly_returns(eq_strat)
    b = monthly_returns(eq_bench)
    idx = a.index.intersection(b.index)
    return (a.reindex(idx) - b.reindex(idx)).dropna().astype(float)


# --------------------------------------------------------------------------- #
# Newey–West HAC
# --------------------------------------------------------------------------- #
def nw_lags(n: int) -> int:
    """协议 §4.2：L = floor(4 × (n/100)^(2/9))。"""
    return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def nw_long_run_var(x: np.ndarray | pd.Series, lags: int | None = None) -> float:
    """Bartlett 核的长期方差 V_LR（= γ0 + 2Σ(1−j/(L+1))γ_j）。

    用 n 作为分母（与统计量的 1/n 归一一致）。
    """
    a = np.asarray(x, dtype=float)
    n = a.size
    if n < 2:
        return float("nan")
    L = nw_lags(n) if lags is None else int(lags)
    L = max(0, min(L, n - 1))
    mu = a.mean()
    d = a - mu
    v = float(np.dot(d, d) / n)
    for j in range(1, L + 1):
        w = 1.0 - j / (L + 1.0)
        v += 2.0 * w * float(np.dot(d[j:], d[:-j]) / n)
    return v


def hac_t(x: np.ndarray | pd.Series, lags: int | None = None) -> dict:
    """单侧单样本 t：`t = mean / sqrt(V_LR/n)`。"""
    a = np.asarray(x, dtype=float)
    n = a.size
    L = nw_lags(n) if lags is None else int(lags)
    v = nw_long_run_var(a, L)
    se = float(np.sqrt(v / n)) if n > 0 else float("nan")
    mean = float(a.mean()) if n > 0 else float("nan")
    t = mean / se if se and np.isfinite(se) and se > 0 else float("nan")
    return {"n": n, "lags": L, "mean": mean, "se": se, "t": t, "sigma_lr": float(np.sqrt(v))}


def one_sided_p(t: float) -> float:
    """p = 1 − Φ(t)，渐近标准正态（协议 §4.2 锁定口径）。"""
    if not np.isfinite(t):
        return float("nan")
    return float(1.0 - _ND.cdf(t))


# --------------------------------------------------------------------------- #
# Holm–Bonferroni
# --------------------------------------------------------------------------- #
def holm_adjust(pvals) -> list[float]:
    """Holm 调整后 p 值，顺序与输入一致。

    `p_adj(k) = max_{j≤k} min(1, (m−j+1)·p_(j))`，其中 (j) 是升序排名。
    拒绝 ⇔ `p_adj ≤ alpha`；这正是阶梯法，`0.05/m` 只是第一步的门槛。
    """
    p = [float(x) for x in pvals]
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adj = [1.0] * m
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def holm_ladder(pvals) -> dict:
    """返回 `p_adj`、是否拒绝、以及阶梯卡在第几步（1 起；全过为 None）。"""
    p = [float(x) for x in pvals]
    m = len(p)
    adj = holm_adjust(p)
    rejected = [a <= ALPHA for a in adj]
    order = sorted(range(m), key=lambda i: p[i])
    stop = None
    for k, i in enumerate(order):
        if p[i] > ALPHA / (m - k):
            stop = k + 1
            break
    return {"p_adj": adj, "rejected": rejected, "stop_step": stop}


# --------------------------------------------------------------------------- #
# 功效（MDE）
# --------------------------------------------------------------------------- #
def z_one_sided(alpha: float) -> float:
    return float(_ND.inv_cdf(1.0 - alpha))


def mde_annual(sigma_m: float, n: int, alpha: float = ALPHA) -> float:
    """单侧 MDE（年化）：12 × (z_{1−α} + z_{0.80}) × σ_m / √n。"""
    return float(12.0 * (z_one_sided(alpha) + _ND.inv_cdf(0.80)) * sigma_m / np.sqrt(n))


def mde_hac(sigma_m: float, sigma_lr: float, n: int, alpha: float = ALPHA) -> float:
    """HAC 口径 MDE = IID MDE × (σ_LR/σ_m)，协议 §5.2。"""
    return float(mde_annual(sigma_m, n, alpha) * (sigma_lr / sigma_m))


# --------------------------------------------------------------------------- #
# Bootstrap 区间（仅描述，不参与判定）
# --------------------------------------------------------------------------- #
def bootstrap_mean_ci(x, reps: int = BOOT_REPS, block: int = BOOT_BLOCK, seed: int = BOOT_SEED) -> dict:
    """circular block bootstrap 给 `mean(x)` 的年化算术值区间（percentile 95%）。

    协议 §4.3：这个区间只能叫「年化算术主动收益区间」，不是 CAGR 差的置信区间。
    """
    a = np.asarray(x, dtype=float)
    n = a.size
    if n == 0:
        return {"lo": float("nan"), "hi": float("nan"), "reps": reps, "block": block, "seed": seed}
    rng = np.random.default_rng(seed)
    k = int(min(block, n))
    n_blocks = int(np.ceil(n / k))
    means = np.empty(reps, dtype=float)
    for b in range(reps):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + np.arange(k)[None, :]).reshape(-1) % n
        means[b] = a[idx[:n]].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"lo": float(lo) * 12.0, "hi": float(hi) * 12.0, "reps": reps, "block": block, "seed": seed}


# --------------------------------------------------------------------------- #
# 定级
# --------------------------------------------------------------------------- #
def classify(rejected_5bp: bool, cagr_diff_10bp: float) -> str:
    """协议 §4.5。返回 "A" / "B" / "C"。"""
    two_side = bool(np.isfinite(cagr_diff_10bp) and cagr_diff_10bp > 0)
    if rejected_5bp and two_side:
        return "A"
    if rejected_5bp or two_side:
        return "B"
    return "C"


GRADE_TEXT = {
    "A": "通过预注册门槛（5bp 被 Holm 拒绝且 10bp CAGR 差为正）",
    "B": "未达 A：或 5bp 未过 Holm 但 10bp 方向为正，或 5bp 过但 10bp 方向翻负",
    "C": "5bp 未被 Holm 拒绝，且 10bp CAGR 差不正",
}
