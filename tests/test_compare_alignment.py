# -*- coding: utf-8 -*-
"""R4：策略与基准必须是「同一天、同一初始账户状态」才能比。"""
import numpy as np
import pandas as pd
import pytest

from conftest import make_panel
from quant import compare, metrics, strategies, walkforward
from quant.engine import Costs

CAP = 1_000_000.0


def gate_strategy():
    def fn(panel, gate=1):
        return pd.DataFrame(float(gate), index=panel.close.index,
                            columns=panel.close.columns)
    return strategies.Strategy("gate", fn, {"gate": [1]}, "测试：恒定目标权重")


@pytest.fixture(scope="module")
def cmp_obj():
    panel = make_panel(start="2014-01-02", end="2020-12-31", seed=5)
    wf = walkforward.walk_forward(panel, gate_strategy(), Costs(),
                                  capital=CAP, train_years=2, min_train_years=2)
    return panel, compare.compare(panel, "AAA", "gate", wf["oos_equity"],
                                  Costs(), CAP, trades=wf["trades"])


def test_compare_exact_date_index_alignment(cmp_obj):
    _, c = cmp_obj
    assert c.eq_strat is not None and c.eq_bench is not None
    assert c.eq_strat.index.equals(c.eq_bench.index)
    assert len(c.eq_strat) == len(c.eq_bench)


def test_compare_initial_account_state_alignment(cmp_obj):
    _, c = cmp_obj
    # 两条曲线的第一个点都必须是「全部现金、零持仓」
    assert float(c.eq_strat.iloc[0]) == pytest.approx(CAP)
    assert float(c.eq_bench.iloc[0]) == pytest.approx(CAP)
    # 第一个交易日（基准点之后那一天）才开始交易，两边都一样
    assert c.strat["交易日数"] == c.bench_window["交易日数"]


def test_compare_first_day_return_consistency(cmp_obj):
    _, c = cmp_obj
    ys = metrics.yearly(c.eq_strat)
    yb = metrics.yearly(c.eq_bench)
    first_year = c.eq_strat.index[1].year
    want_s = float(c.eq_strat.iloc[1] / c.eq_strat.iloc[0] - 1)
    want_b = float(c.eq_bench.iloc[1] / c.eq_bench.iloc[0] - 1)
    assert ys.loc[first_year, "first_day_ret"] == pytest.approx(want_s, abs=1e-12)
    assert yb.loc[first_year, "first_day_ret"] == pytest.approx(want_b, abs=1e-12)
