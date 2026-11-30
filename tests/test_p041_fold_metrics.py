# -*- coding: utf-8 -*-
"""P0-4.1 / R5：每折指标必须把「样本外第一天」的收益算进去。

手工构造短序列（已知初始净值 + 三天收益），手算预期值再和函数输出比，
不依赖真实行情跑完看数字是否存在。
"""
import numpy as np
import pandas as pd
import pytest

from quant import metrics, walkforward


def seg(vals, start="2019-01-02"):
    idx = pd.bdate_range(start, periods=len(vals))
    return pd.Series([float(v) for v in vals], index=idx)


def with_base(base, s):
    """把「测试期前一日 = base」并进序列：这是分折指标应该看到的口径。"""
    prior = pd.DatetimeIndex([s.index[0] - pd.Timedelta(days=1)])
    both = pd.concat([pd.Series([float(base)], index=prior), s])
    return both / float(base)


def test_fold_sharpe_includes_first_oos_return():
    s = seg([110.0, 99.0, 108.9])          # +10%, -10%, +10%
    want = metrics.perf(with_base(100.0, s))["夏普"]
    got = walkforward._fold_metrics(s, 100.0)["夏普"]
    assert got == pytest.approx(want, rel=1e-12)

    old = metrics.perf(s / s.iloc[0])["夏普"]   # 旧的「只做 seg/base」
    assert abs(got - old) > 1e-6, "首日收益进了夏普，结果就应该和旧口径不同"


def test_fold_sortino_includes_first_oos_return():
    # 需要至少两个下跌日，否则 downside std 的 ddof=1 会退化成 NaN
    s = seg([110.0, 99.0, 94.05, 105.336])     # +10%, -10%, -5%, +12%
    want = metrics.perf(with_base(100.0, s))["索提诺"]
    got = walkforward._fold_metrics(s, 100.0)["索提诺"]
    assert got == pytest.approx(want, rel=1e-12)
    old = metrics.perf(s / s.iloc[0])["索提诺"]
    assert abs(got - old) > 1e-6


def test_fold_drawdown_uses_correct_initial_nav():
    """首日就跌 20%：回撤必须从「测试期前一日净值」算起，等于 -20%。"""
    s = seg([80.0, 84.0, 86.0])
    got = walkforward._fold_metrics(s, 100.0)["最大回撤"]
    assert got == pytest.approx(-0.20, abs=1e-12)
    # 旧口径把首日收盘当 1.0 起点，会算成 0%
    assert metrics.perf(s / s.iloc[0])["最大回撤"] == pytest.approx(0.0, abs=1e-12)


def test_fold_metrics_match_daily_returns():
    s = seg([103.0, 101.5, 105.2, 104.0])
    base = 100.0
    daily = with_base(base, s).pct_change().dropna()
    got = walkforward._fold_metrics(s, base)
    assert got["累计收益"] == pytest.approx(float((1 + daily).prod() - 1), rel=1e-12)
    assert got["累计收益"] == pytest.approx(s.iloc[-1] / base - 1, rel=1e-12)
    assert got["交易日数"] == len(s) + 1     # 含「测试期前一日」那条初始净值
    assert got["年化收益"] == pytest.approx(
        (1 + float((1 + daily).prod() - 1)) ** (252 / len(daily)) - 1, rel=1e-9)


def test_fold_first_return_not_double_counted():
    """首日 +10%、次日 +10%：整折是 +21%，不是 +10% 也不是 +32.1%。"""
    s = seg([110.0, 121.0])
    got = walkforward._fold_metrics(s, 100.0)
    assert got["累计收益"] == pytest.approx(0.21, abs=1e-12)
    assert got["累计收益"] != pytest.approx(0.10, abs=1e-6)
