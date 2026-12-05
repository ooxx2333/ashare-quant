"""研究基准 v1 的统计口径与报告一致性测试。

覆盖协议 v1.2.1 的判定链：Holm 阶梯 / 单侧 MDE / HAC 单侧 p / CAGR 方向 /
A·B·C 分级 / bootstrap 只做区间 / 三份报告数字一致。
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scripts.baseline_v1 as bv  # noqa: E402
import scripts.run_baseline_v1 as drv  # noqa: E402


# --------------------------------------------------------------------------- #
# Holm
# --------------------------------------------------------------------------- #
def test_holm_adjusted_p_matches_reviewer_example():
    """评审给的例子：p=(0.003, 0.006, 0.009, ...) → 0.027 / 0.048 / 0.063。"""
    p = [0.003, 0.006, 0.009, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    adj = bv.holm_adjust(p)
    assert adj[0] == pytest.approx(0.027, abs=1e-12)
    assert adj[1] == pytest.approx(0.048, abs=1e-12)
    assert adj[2] == pytest.approx(0.063, abs=1e-12)
    out = bv.holm_ladder(p)
    assert out["rejected"][:2] == [True, True]
    assert out["rejected"][2:] == [False] * 7
    assert out["stop_step"] == 3


def test_holm_is_not_a_fixed_threshold():
    """0.006 > 0.00556，但按 1/8 的门槛仍被拒绝——固定门槛是错的。"""
    p = [0.003, 0.006, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    adj = bv.holm_adjust(p)
    assert p[1] > 0.05 / 9
    assert adj[1] <= 0.05


def test_holm_matches_bruteforce_stepdown():
    rng = np.random.default_rng(7)
    p = rng.uniform(0, 0.05, size=9).tolist()
    adj = bv.holm_adjust(p)
    order = sorted(range(9), key=lambda i: p[i])
    m = 9
    reject = [True] * 9
    for k, i in enumerate(order):
        if not reject[i]:
            continue
        if p[i] > bv.ALPHA / (m - k):
            for j in order[k:]:
                reject[j] = False
    for i in range(9):
        assert (adj[i] <= bv.ALPHA) == reject[i]


def test_holm_single_and_monotone():
    assert bv.holm_adjust([0.03]) == [pytest.approx(0.03)]
    p = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]
    adj = bv.holm_adjust(p)
    order = np.argsort(p)
    assert all(adj[order[k]] <= adj[order[k + 1]] + 1e-15 for k in range(len(p) - 1))


# --------------------------------------------------------------------------- #
# MDE（单侧）
# --------------------------------------------------------------------------- #
def test_mde_uses_one_sided_z_and_matches_protocol_table():
    # σ_m = 4%，n=119 → 10.94%/年（协议 §5.1）
    z = 1.6448536269514722
    z80 = 0.8416212335729143
    manual = 12 * (z + z80) * 0.04 / np.sqrt(119)
    assert bv.mde_annual(0.04, 119) == pytest.approx(manual, rel=1e-12)
    assert bv.mde_annual(0.04, 119) == pytest.approx(0.1094, abs=5e-4)
    # Holm 首步（2.5392）比单次更严
    assert bv.mde_annual(0.04, 119, alpha=0.05 / 9) > bv.mde_annual(0.04, 119)
    assert bv.mde_annual(0.04, 119, alpha=0.05 / 9) == pytest.approx(0.1488, abs=1e-3)


def test_mde_hac_scales_by_long_run_ratio():
    base = bv.mde_annual(0.04, 119)
    assert bv.mde_hac(0.04, 0.04, 119) == pytest.approx(base, rel=1e-12)
    assert bv.mde_hac(0.04, 0.048, 119) == pytest.approx(base * 1.2, rel=1e-12)


# --------------------------------------------------------------------------- #
# HAC 与单侧 p
# --------------------------------------------------------------------------- #
def test_nw_lag_rule():
    assert bv.nw_lags(119) == 4
    assert bv.nw_lags(107) == 4
    assert bv.nw_lags(131) == 4
    assert bv.nw_lags(20) == 2      # 4×0.2^(2/9)=2.80 → 2
    assert bv.nw_lags(100) == 4


def test_one_sided_p_is_normal_cdf():
    assert bv.one_sided_p(0.0) == pytest.approx(0.5)
    assert bv.one_sided_p(1.6448536269514722) == pytest.approx(0.05, abs=1e-12)
    assert bv.one_sided_p(2.5392) == pytest.approx(0.05 / 9, abs=2e-5)
    assert bv.one_sided_p(-1.0) > 0.5  # 负 t 不显著（单侧）


def test_hac_se_and_t_on_known_series():
    x = pd.Series([0.01] * 60)
    h = bv.hac_t(x)
    assert h["n"] == 60
    # 常数序列：长期方差为 0，t 会炸到极大值（实现上没有除零，但不可用于判定）
    assert h["se"] < 1e-12
    assert abs(h["t"]) > 1e6
    rng = np.random.default_rng(3)
    y = pd.Series(rng.normal(0.002, 0.02, size=120))
    h2 = bv.hac_t(y)
    assert h2["lags"] == 4
    assert h2["se"] > 0
    assert abs(h2["mean"] - y.mean()) < 1e-12
    # t 与 p 的关系必须一致
    assert bv.one_sided_p(h2["t"]) == pytest.approx(1 - bv._ND.cdf(h2["t"]))


def test_hac_long_run_var_not_smaller_than_naive_on_positive_autocorr():
    rng = np.random.default_rng(11)
    e = rng.normal(0, 1, size=400)
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, len(e)):
        x[i] = 0.6 * x[i - 1] + e[i]
    naive = x.var(ddof=0)
    lr = bv.nw_long_run_var(x)
    assert lr > naive * 1.3


# --------------------------------------------------------------------------- #
# 月度收益与主动收益
# --------------------------------------------------------------------------- #
def _eq_from_daily(daily: list[float], start="2020-12-28") -> pd.Series:
    """第 t 天净值 = prod_{i<=t}(1+d_i)；第一天没有前置价，其收益不可观测。"""
    idx = pd.bdate_range(start=start, periods=len(daily))
    lvl = np.concatenate([[1.0], np.cumprod(1 + np.array(daily[1:]))])
    return pd.Series(lvl, index=idx)


def _expected_month_returns(daily: list[float], start: str) -> pd.Series:
    """独立实现：按日期分组，把 i>=1 的日收益按月复利（首日无可观测收益）。"""
    idx = pd.bdate_range(start=start, periods=len(daily))
    g = pd.Series(daily, index=idx).iloc[1:]
    return (1 + g).groupby(g.index.to_period("M")).prod() - 1


def test_monthly_returns_compound_within_month():
    daily = [0.01] * 10 + [0.02] * 10 + [0.005] * 20   # 40 个交易日，跨 1、2 月
    eq = _eq_from_daily(daily, start="2021-01-04")
    m = bv.monthly_returns(eq)
    exp = _expected_month_returns(daily, "2021-01-04")
    assert len(m) == 2
    for k in range(2):
        assert m.iloc[k] == pytest.approx(float(exp.iloc[k]), rel=1e-12)


def test_first_short_month_is_merged():
    # 2021-01 只有 5 个交易日（收益可观测 4 天）→ 整段并入 2021-02 的月度收益
    daily = [0.01] * 25
    eq = _eq_from_daily(daily, start="2021-01-25")
    m = bv.monthly_returns(eq)
    assert len(m) == 1
    assert m.iloc[0] == pytest.approx(1.01 ** 24 - 1, rel=1e-12)
    assert str(m.index[0]) == "2021-02"


def test_monthly_active_requires_aligned_index():
    a = _eq_from_daily([0.01] * 30)
    b = _eq_from_daily([0.0] * 30)
    b.index = b.index + pd.Timedelta(days=1)
    with pytest.raises(ValueError):
        bv.monthly_active(a, b)


# --------------------------------------------------------------------------- #
# 分级
# --------------------------------------------------------------------------- #
def test_classify_follows_protocol_45():
    assert bv.classify(True, 0.001) == "A"
    assert bv.classify(True, -0.001) == "B"    # 成本脆弱
    assert bv.classify(False, 0.001) == "B"    # 有方向、但未过检验
    assert bv.classify(False, -0.001) == "C"
    assert bv.classify(False, 0.0) == "C"
    assert bv.classify(False, float("nan")) == "C"


# --------------------------------------------------------------------------- #
# Bootstrap 只做区间
# --------------------------------------------------------------------------- #
def test_bootstrap_returns_annualized_interval_only():
    rng = np.random.default_rng(5)
    x = pd.Series(rng.normal(0.003, 0.02, size=72))
    ci = bv.bootstrap_mean_ci(x, reps=200, block=3)
    assert set(ci) == {"lo", "hi", "reps", "block", "seed"}
    assert ci["lo"] < ci["hi"]
    # 年化口径：区间应落在 x.mean()*12 附近
    assert ci["lo"] <= x.mean() * 12 <= ci["hi"]
    # 不能有 p 值之类的判定字段
    assert "p" not in ci and "p_boot" not in ci


def test_classify_does_not_accept_bootstrap():
    import inspect
    sig = inspect.signature(bv.classify)
    assert list(sig.parameters) == ["rejected_5bp", "cagr_diff_10bp"]


# --------------------------------------------------------------------------- #
# 三份报告一致性
# --------------------------------------------------------------------------- #
def _fake_row():
    return {
        "标的": "测试ETF", "代码": "000000", "策略": "双均线", "策略键": "ma_cross",
        "成本档bp": 5.0, "数据版本": "v2", "窗口起": "2020-01-01", "窗口止": "2021-01-01",
        "交易日数": 240, "n月": 12, "sigma_m": 0.03, "sigma_lr_ratio": 1.1, "HAC_L": 4,
        "HAC_t": 1.23, "HAC_p": 0.1093, "主动均值月度": 0.002, "策略CAGR": 0.05,
        "基准CAGR": 0.02, "CAGR差": 0.03, "MDE_IID": 0.1, "MDE_HAC": 0.11,
        "CI_lo": -0.02, "CI_hi": 0.07, "笔数": 4, "配对次数": 2, "胜率": 0.5, "盈亏比": 1.2,
        "年化换手": 3.0, "夏普": 0.4, "最大回撤": -0.2,
        "Holm调整后p": 0.3, "Holm拒绝": False, "A/B/C": "B",
        "fold_tables": [], "folds": pd.DataFrame(), "stability": pd.DataFrame(),
        "optimize_mode": [], "n_failures": 0, "chart": None,
    }


def test_crosscheck_catches_missing_numbers():
    import shutil
    import uuid
    work = os.path.join(ROOT, ".tmp_test", f"xc_{uuid.uuid4().hex[:8]}")
    os.makedirs(work, exist_ok=True)
    try:
        r = _fake_row()
        csv = os.path.join(work, "b.csv")
        htm = os.path.join(work, "b.html")
        md = os.path.join(work, "b.md")
        pd.DataFrame([r])[["标的", "策略", "成本档bp", "HAC_p", "CAGR差", "代码"]].to_csv(csv, index=False)
        with open(htm, "w", encoding="utf-8") as f:
            f.write("<p>测试ETF · 双均线 · 5bp</p><p>0.1093</p><p>27 格</p>")
        with open(md, "w", encoding="utf-8") as f:
            f.write("27 格\n| A | 1 |\n| B | 0 |\n| C | 0 |\n")
        assert drv.crosscheck([r], csv, htm, md, expected_rows=1) == []

        with open(htm, "w", encoding="utf-8") as f:
            f.write("<p>测试ETF · 双均线 · 5bp</p><p>0.9999</p><p>27 格</p>")
        probs = drv.crosscheck([r], csv, htm, md, expected_rows=1)
        assert any("p=" in p for p in probs)
    finally:
        shutil.rmtree(work, ignore_errors=True)
