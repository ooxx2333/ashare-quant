# -*- coding: utf-8 -*-
"""P0-4.2 / R8：年化换手率必须和年化收益用同一个时间口径（n 个净值只有 n-1 段收益）。"""
import numpy as np
import pandas as pd

from quant import metrics


def _equity(n, daily=0.001, start="2021-01-04"):
    idx = pd.bdate_range(start=start, periods=n)
    return pd.Series(100.0 * (1 + daily) ** np.arange(n), index=idx)


def _trades(eq, notional=1000.0):
    rows = [{"date": d, "code": "AAA", "side": "BUY", "qty": 100,
             "price": 10.0, "amount": notional, "fee": 5.0} for d in eq.index]
    return pd.DataFrame(rows)


def test_turnover_uses_return_intervals_not_equity_points():
    eq = _equity(253)                     # 253 个净值 → 252 段收益 → 正好 1 年
    tr = _trades(eq)
    years = (len(eq) - 1) / metrics.TRADING_DAYS
    expected = tr["amount"].abs().sum() / eq.mean() / years
    assert abs(metrics.turnover_ratio(tr, eq) - expected) < 1e-9


def test_turnover_and_cagr_share_the_same_year_count():
    eq = _equity(127)                     # 126 段收益 → 半年
    tr = _trades(eq)
    years = (len(eq) - 1) / metrics.TRADING_DAYS
    assert abs(metrics.turnover_ratio(tr, eq)
               - tr["amount"].sum() / eq.mean() / years) < 1e-9
    # 年化收益的指数也用同一个 years：126 段收益翻倍应等于 2**(252/126)-1
    doubled = pd.Series([1.0, 2.0] + [2.0] * 124,
                        index=pd.bdate_range(start="2021-01-04", periods=126))
    cagr = metrics.perf(doubled)["年化收益"]
    assert abs(cagr - (2 ** (metrics.TRADING_DAYS / 125) - 1)) < 1e-9


def test_turnover_does_not_count_extra_day():
    eq = _equity(21)
    tr = _trades(eq)
    old = tr["amount"].sum() / eq.mean() / (len(eq) / metrics.TRADING_DAYS)
    new = metrics.turnover_ratio(tr, eq)
    assert new != old
    assert abs(new - tr["amount"].sum() / eq.mean() / ((len(eq) - 1) / metrics.TRADING_DAYS)) < 1e-9
