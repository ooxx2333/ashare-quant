# -*- coding: utf-8 -*-
"""R5 / R8：样本外首日收益不能再被吃掉；年化口径按「收益样本数」算。"""
import numpy as np
import pandas as pd
import pytest

from conftest import make_panel
from quant import metrics, strategies, walkforward
from quant.engine import Costs

CAP = 1_000_000.0


def gate_strategy():
    def fn(panel, gate=1):
        return pd.DataFrame(float(gate), index=panel.close.index,
                            columns=panel.close.columns)
    return strategies.Strategy("gate", fn, {"gate": [1]}, "测试：恒定目标权重")


@pytest.fixture(scope="module")
def wf():
    panel = make_panel(start="2014-01-02", end="2020-12-31", seed=5)
    return walkforward.walk_forward(panel, gate_strategy(), Costs(),
                                    capital=CAP, train_years=2, min_train_years=2)


def test_yearly_includes_first_oos_return(wf):
    eq = wf["oos_equity"]
    assert float(eq.iloc[0]) == pytest.approx(CAP), "样本外序列必须带一条初始基准净值"
    y = metrics.yearly(eq)
    first_year = eq.index[1].year
    assert not np.isnan(y.loc[first_year, "first_day_ret"])
    assert y.loc[first_year, "first_day_ret"] == pytest.approx(
        float(eq.iloc[1] / eq.iloc[0] - 1), abs=1e-12)


def test_yearly_matches_compounded_daily_returns():
    idx = pd.bdate_range("2020-12-30", "2021-01-06")
    eq = pd.Series([1000.0, 1010.0, 1050.0, 1039.5, 1049.9, 1060.4], index=idx)
    y = metrics.yearly(eq)
    assert float((1 + y["return"]).prod()) == pytest.approx(float(eq.iloc[-1] / eq.iloc[0]))


def test_first_oos_return_not_double_counted():
    idx = pd.bdate_range("2020-12-30", "2021-01-06")
    eq = pd.Series([1000.0, 1010.0, 1050.0, 1039.5, 1049.9, 1060.4], index=idx)
    y = metrics.yearly(eq)
    assert y.loc[2020, "return"] == pytest.approx(0.01)      # 只有 1%
    assert y.loc[2021, "return"] == pytest.approx(1060.4 / 1010.0 - 1)
    assert y.loc[2021, "first_day_ret"] == pytest.approx(1050.0 / 1010.0 - 1)


def test_annualization_uses_return_count():
    n = 253
    eq = pd.Series(1000.0 * 1.001 ** np.arange(n),
                   index=pd.bdate_range("2021-01-04", periods=n))
    m = metrics.perf(eq)
    assert m["交易日数"] == n
    assert m["年化收益"] == pytest.approx(1.001 ** 252 - 1, rel=1e-9)
