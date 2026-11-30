# -*- coding: utf-8 -*-
"""比较窗口口径的测试（用户要求：策略与基准必须来自同一次回测、同窗口）。

三个断言：
  1. `compare.own()` 会去掉标的上市前的空行（NaN）；
  2. 同一标的的三个策略样本外窗口完全一致，基准窗口与策略逐日相同；
  3. 「用面板日历」和「用标的自有区间」确实会得到不同的样本外起点——
     这就是报告中 2016 vs 2017 起点的来源，必须在报告里标明。
"""
import numpy as np
import pandas as pd
import pytest

from quant import compare, engine, walkforward
from quant.strategies import Strategy, ma_cross

COSTS = engine.Costs()
CAP = 1_000_000.0


def two_code_panel(seed=5):
    """A 从头就有数据；B 直到 2012-05-28 才上市（之前是 NaN 空行）。

    这个错位复刻了真实情况：面板日历从 2011-12 开始，而 510300 到 2012-05-28 才有数据。
    """
    idx = pd.bdate_range("2012-01-02", "2019-12-31")
    rng = np.random.default_rng(seed)
    out = {}
    for code, first in (("AAA", idx[0]), ("BBB", pd.Timestamp("2012-05-28"))):
        r = rng.normal(0.0005, 0.012, len(idx))
        close = 10 * np.exp(np.cumsum(r))
        a = pd.Series(close, index=idx)
        a.loc[a.index < first] = np.nan
        out[code] = a
    close = pd.DataFrame(out)
    open_ = close.shift(1).fillna(close) * 1.001
    # OHLC 必须自洽：high 不低于 max(open, close)，low 不高于 min(open, close)，
    # 否则 validate_panel 会正确地把它当成坏数据阻断（这里以前就是这么写错的）
    high = np.maximum(open_, close) * 1.005
    low = np.minimum(open_, close) * 0.995
    vol = close.notna().astype(float) * 1e7
    return compare_helpers(close, open_, high, low, vol)


def compare_helpers(close, open_, high, low, vol):
    from quant import data
    return data.Panel(close=close, open=open_, high=high, low=low, volume=vol,
                      codes=list(close.columns), version="test")


def test_own_trims_leading_nan():
    panel = two_code_panel()
    own = compare.own(panel, "BBB")
    assert not own.close["BBB"].isna().any()
    assert own.close.index[0] == pd.Timestamp("2012-05-28")
    # 面板日历（并集）与标的自有区间是两件事
    assert compare.single(panel, "BBB").close.index[0] < own.close.index[0]


def test_strategy_and_bench_share_window():
    panel = two_code_panel()
    sub = compare.own(panel, "BBB")
    strat = Strategy("ma", ma_cross, {"fast": [5], "slow": [20]}, "x")
    wf = walkforward.walk_forward(sub, strat, COSTS, capital=CAP)
    oos = wf["oos_equity"]

    c = compare.compare(panel, "BBB", "双均线", oos, COSTS, CAP, trades=wf["trades"])
    # 窗口 = 策略样本外序列的首尾（首条是 OOS 前一天的初始基准净值，两边都有这一天）
    assert c.window == (oos.index[0], oos.index[-1])
    assert c.eq_strat.index.equals(c.eq_bench.index)
    assert c.strat["交易日数"] == c.bench_window["交易日数"] == len(oos)
    # 基准在全样本（标的自有历史，不含上市前空行）上重跑，交易日数 = 自有历史天数
    assert c.bench_full["交易日数"] == len(sub.close)
    # 超额 = 策略年化 − 同窗口基准年化，不能拿全样本基准算
    assert c.excess_ann == pytest.approx(c.strat["年化收益"] - c.bench_window["年化收益"], rel=1e-12)


def test_calendar_vs_own_changes_first_oos_year():
    panel = two_code_panel()
    strat = Strategy("ma", ma_cross, {"fast": [5], "slow": [20]}, "x")
    by_cal = walkforward.walk_forward(compare.single(panel, "BBB"), strat, COSTS, capital=CAP)
    by_own = walkforward.walk_forward(compare.own(panel, "BBB"), strat, COSTS, capital=CAP)
    # 用面板日历：上市前的空行把「预热 250 天」的检查凑满，第一折被提前到 2016
    assert int(by_cal["folds"]["测试年"].min()) == 2016
    # 用标的自有区间：2012-05 才有数据，够不着 2016 折要求的预热，第一折从 2017 开始
    assert int(by_own["folds"]["测试年"].min()) == 2017
    assert by_own["oos_equity"].index[0] > by_cal["oos_equity"].index[0]
