# -*- coding: utf-8 -*-
"""R7 边界：优化全失败的折必须从**第一个测试交易日开盘**就吃到零目标权重。

信号在 T 日收盘产生、T+1 开盘成交（engine 用 shift(1)）。所以要让失败折首日开盘
就按 0 权重成交，必须在「失败折首日的前一个交易日」写 0 目标——
那一天正好是上一折信号窗口的最后一天，旧实现把它留给了上一折的旧参数。
"""
import pandas as pd
import pytest

from conftest import make_panel
from quant import engine, walkforward
from quant.strategies import Strategy

CAP = 1_000_000.0
FAIL_TRAIN_END_YEAR = 2014          # 训练窗到 2014 年底 → 测试年 2015 那一折全失败


def half_strategy(fail_years_train_end=()):
    """恒定 50% 仓位；指定训练窗结束年份的所有组合都炸。"""
    def fn(panel, k):
        end_year = int(panel.close.index[-1].year)
        if end_year in fail_years_train_end:
            raise RuntimeError(f"训练窗到 {end_year} 全炸")
        return pd.DataFrame(0.5, index=panel.close.index, columns=panel.close.columns)
    return Strategy(name="half", fn=fn, grid={"k": [1, 2]}, desc="边界探针")


def build(volume_mask=None):
    panel = make_panel("2011-01-03", "2018-12-31", seed=13)
    if volume_mask is not None:
        for day, vol in volume_mask.items():
            panel.volume.loc[pd.Timestamp(day), :] = vol
    wf = walkforward.walk_forward(panel, half_strategy([FAIL_TRAIN_END_YEAR]),
                                  engine.Costs(), capital=CAP,
                                  train_years=2, min_train_years=2)
    return panel, wf


def first_day_of(panel, year):
    idx = panel.close.index
    return idx[idx >= pd.Timestamp(f"{year}-01-01")][0]


def last_day_before(panel, day):
    idx = panel.close.index
    before = idx[idx < day]
    assert len(before), "面板里找不到边界日"
    return before[-1]


# ---------- 1. 边界日：上一折还在持仓，但它的信号必须已经被清零 ----------

def test_previous_fold_still_holds_until_boundary():
    panel, wf = build()
    d0 = first_day_of(panel, 2015)
    boundary = last_day_before(panel, d0)
    pos = wf["oos_positions"]
    assert float(pos.loc[boundary].sum()) > 0.0, "上一折在边界日收盘本该还持有 50% 仓位"
    assert pos.index.tolist().index(boundary) + 1 == pos.index.tolist().index(d0)


# ---------- 2. 失败折第一个交易日开盘必须清仓 ----------

def test_failed_fold_liquidates_on_first_trading_day():
    panel, wf = build()
    d0 = first_day_of(panel, 2015)
    pos = wf["oos_positions"]
    trades = wf["trades"]
    assert len(trades), "整个回测都没有成交，测试前提不成立"
    trades = trades.assign(date=pd.to_datetime(trades["date"]))

    sells_today = trades[(trades["date"] == d0) & (trades["side"] == "SELL")]
    assert len(sells_today) >= 1, f"{d0.date()} 开盘没有卖出成交，旧参数还被沿用"
    assert float(pos.loc[d0].sum()) == 0.0, f"{d0.date()} 收盘仍有上一折遗留仓位"


# ---------- 3. 首日卖不掉时，后续交易日必须继续尝试 ----------

def test_keeps_trying_when_first_day_cannot_fill():
    panel, wf = build()
    d0 = first_day_of(panel, 2015)
    # 让失败折首日成交量只有 0.5 手 → 容量 5 股 < 1 手 → 当天卖不出去
    _, wf2 = build(volume_mask={str(d0.date()): 0.5})
    pos = wf2["oos_positions"]
    assert float(pos.loc[d0].sum()) > 0.0, "首日成交量为 0.5 手时本来就不该卖出去"
    after = pos.loc[pos.index > d0]
    in_2015 = after.loc[:pd.Timestamp("2015-12-31")]
    assert float(in_2015.iloc[:5].iloc[-1].sum()) == 0.0, "卖不掉之后没有继续尝试清仓"
    assert float(in_2015.to_numpy().sum()) == 0.0, "2015 年（失败折）不该再有持仓"
    t = wf2["trades"].assign(date=pd.to_datetime(wf2["trades"]["date"]))
    assert int(((t["side"] == "SELL") & (t["date"] > d0)).sum()) >= 1, "后续交易日没有继续挂卖单"


# ---------- 4. 失败折之后，成功折必须重新建仓（参数切换没被破坏） ----------

def test_successful_fold_after_failure_resumes():
    panel, wf = build()
    d1 = first_day_of(panel, 2016)
    pos = wf["oos_positions"]
    in_2016 = pos[(pos.index >= d1) & (pos.index <= pd.Timestamp("2016-12-31"))]
    assert float(in_2016.to_numpy().max()) > 0.0, "失败折之后的成功折没有恢复交易"

    folds = wf["folds"].set_index("测试年")
    assert folds.loc[2015, "优化模式"] == "optimization_failed"
    assert folds.loc[2016, "优化模式"] == "optimized"
    assert pd.isna(folds.loc[2015, "k"])
    assert folds.loc[2016, "k"] == 1
