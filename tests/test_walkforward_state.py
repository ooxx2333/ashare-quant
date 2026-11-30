# -*- coding: utf-8 -*-
"""R1：walk-forward 折间账户状态必须连续。

这些测试构造的是真实可执行的跨折场景，而不是「净值拼接恒等式」：
  * 第一折买满之后，第二折必须继承同一个账户（现金、持仓都不重置）；
  * 参数在折间换掉，不许回头改写历史成交；
  * 折边界上的信号与成交时点仍然只差一个交易日（T+1）。
"""
import numpy as np
import pandas as pd
import pytest

from conftest import make_panel
from quant import strategies, walkforward
from quant.engine import Costs


def gate_strategy():
    """恒定目标权重的策略：gate=1 满仓、gate=0 空仓。用来把账户状态盯死。"""
    def fn(panel, gate=1):
        return pd.DataFrame(float(gate), index=panel.close.index,
                            columns=panel.close.columns)
    return strategies.Strategy("gate", fn, {"gate": [1]}, "测试：恒定目标权重")


def run_wf(panel, schedule=None):
    return walkforward.walk_forward(
        panel, gate_strategy(), Costs(), capital=1_000_000.0,
        train_years=2, min_train_years=2, params_for_year=schedule)


@pytest.fixture(scope="module")
def wf_full():
    panel = make_panel(start="2014-01-02", end="2020-12-31", seed=5)
    return panel, run_wf(panel, lambda y: {"gate": 1})


def test_walkforward_cash_continuity(wf_full):
    _, wf = wf_full
    f = wf["folds"]
    assert "起始现金" in f.columns and "期末现金" in f.columns
    assert len(f) >= 2
    for i in range(1, len(f)):
        assert f.iloc[i]["起始现金"] == pytest.approx(f.iloc[i - 1]["期末现金"], abs=1e-6)


def test_walkforward_position_continuity(wf_full):
    _, wf = wf_full
    f = wf["folds"]
    assert "起始持仓数" in f.columns and "期末持仓数" in f.columns
    for i in range(1, len(f)):
        assert f.iloc[i]["起始持仓数"] == pytest.approx(f.iloc[i - 1]["期末持仓数"], abs=1e-9)
    # 满仓策略第一折结束时必须真的持有仓位，否则「连续」是空的
    assert f.iloc[0]["期末持仓数"] > 0


def test_parameter_change_no_historical_trades():
    panel = make_panel(start="2014-01-02", end="2020-12-31", seed=5)
    a = run_wf(panel, lambda y: {"gate": 1})
    b = run_wf(panel, lambda y: {"gate": 1 if y < 2019 else 0})
    cut = pd.Timestamp("2019-01-01")
    ta = a["trades"]
    tb = b["trades"]
    ta1 = ta[ta["date"] < cut].reset_index(drop=True)
    tb1 = tb[tb["date"] < cut].reset_index(drop=True)
    assert len(ta1) == len(tb1) and len(ta1) > 0
    pd.testing.assert_series_equal(ta1["qty"], tb1["qty"])
    pd.testing.assert_series_equal(ta1["date"], tb1["date"])
    # 2019 年以前的净值也不受影响（参数只能在生效时点之后改变未来）
    ea, eb = a["oos_equity"], b["oos_equity"]
    pd.testing.assert_series_equal(ea[ea.index < cut], eb[eb.index < cut])


def test_t1_state_continuity_across_folds():
    # 需要一笔真实的卖出，所以让参数在 2019 年把仓位关掉（只靠 gate=1 永远不会卖）
    panel = make_panel(start="2014-01-02", end="2020-12-31", seed=5)
    wf = run_wf(panel, lambda y: {"gate": 1 if y < 2019 else 0})
    pos = wf["oos_positions"]
    tr = wf["trades"]
    prev = pos.shift(1)
    sells = tr[tr["side"] == "SELL"]
    assert len(sells) > 0
    for _, r in sells.iterrows():
        held_prev_close = float(prev.loc[r["date"], r["code"]])
        assert r["qty"] <= held_prev_close + 1e-9, f"{r['date']} 卖了当日买入的份额"


def test_fold_boundary_execution_timing():
    panel = make_panel(start="2014-01-02", end="2020-12-31", seed=5)
    wf = run_wf(panel, lambda y: {"gate": 0 if y < 2018 else 1})
    tr = wf["trades"]
    assert len(tr) > 0
    first_2018 = panel.close.index[panel.close.index >= pd.Timestamp("2018-01-01")][0]
    assert tr["date"].min() == first_2018, "新参数应当在测试年首个交易日开盘生效"
    o = float(panel.open.loc[first_2018, "AAA"])
    slip = Costs().slippage_bps / 1e4
    assert float(tr.iloc[0]["price"]) == pytest.approx(o * (1 + slip))
    # 2018 之前不许有任何成交
    assert not (tr["date"] < first_2018).any()
