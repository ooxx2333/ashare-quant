# -*- coding: utf-8 -*-
"""R6：成交量容量不足一手时，必须一笔都不成交（不能因为容量为 0 反而恢复整笔委托）。"""
import numpy as np
import pandas as pd
import pytest

from conftest import flat_panel
from quant import engine, strategies
from quant.engine import Costs

CAP = 1_000_000.0
LOT = 100


def target(panel, weights):
    return pd.DataFrame({"AAA": weights}, index=panel.close.index)


def run(panel, weights):
    return engine.run(panel, target(panel, weights), Costs(), CAP)


def test_volume_capacity_below_one_lot():
    # 0.5 手 = 50 股，最大参与 10% → 容量 5 股，不足一手
    p = flat_panel(n=6, volume=0.5)
    r = run(p, [1.0] * 6)
    assert len(r.trades) == 0
    assert float(r.positions.iloc[-1, 0]) == 0.0


def test_volume_capacity_exactly_one_lot():
    # 10 手 = 1000 股，参与 10% → 容量正好 100 股 = 一手
    p = flat_panel(n=6, volume=10.0)
    r = run(p, [1.0] * 6)
    buys = r.trades[r.trades["side"] == "BUY"]
    assert len(buys) >= 1
    assert int(buys.iloc[0]["qty"]) == LOT


def test_buy_sell_participation_limit():
    # 500 手 = 50000 股，参与 10% → 每天最多 5000 股
    p = flat_panel(n=8, volume=500.0)
    r = run(p, [1.0] * 8)
    buys = r.trades[r.trades["side"] == "BUY"]
    assert int(buys.iloc[0]["qty"]) == 5000


def test_volume_unit_consistency():
    # volume 单位是「手」：100 手 → 容量 1000 股；翻倍到 200 手 → 2000 股
    a = run(flat_panel(n=4, volume=100.0), [1.0] * 4)
    b = run(flat_panel(n=4, volume=200.0), [1.0] * 4)
    qa = int(a.trades[a.trades["side"] == "BUY"].iloc[0]["qty"])
    qb = int(b.trades[b.trades["side"] == "BUY"].iloc[0]["qty"])
    assert qa == 1000 and qb == 2000


def test_sell_capacity_below_one_lot_does_not_sell():
    # 先在高成交量下建仓，再把成交量打到不足一手，卖出必须成交 0 股
    n = 8
    idx = pd.bdate_range("2021-01-04", periods=n)
    px = np.full(n, 10.0)
    vol = np.array([1e6, 1e6, 1e6, 0.5, 0.5, 0.5, 0.5, 0.5])
    f = lambda a: pd.DataFrame({"AAA": a}, index=idx)  # noqa: E731
    from quant import data
    p = data.Panel(close=f(px), open=f(px), high=f(px + 0.05), low=f(px - 0.05),
                   volume=f(vol), codes=["AAA"], version="test")
    r = engine.run(p, target(p, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), Costs(), CAP)
    sells = r.trades[r.trades["side"] == "SELL"]
    # 成交量塌到 0.5 手（容量 5 股 < 1 手）时，卖出必须整笔作废：
    # 旧实现 `_floor_lot(...) or qty` 会在容量为 0 时把整笔委托放回来。
    assert len(sells) == 0
    assert float(r.positions.iloc[-1, 0]) > 0     # 卖不动，仓位原样留下
    assert float(r.trades[r.trades["side"] == "BUY"].iloc[0]["qty"]) > 0
