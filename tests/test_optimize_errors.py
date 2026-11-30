# -*- coding: utf-8 -*-
"""R7：参数优化不许把失败组合静默吞掉。"""
import pandas as pd
import pytest

from conftest import make_panel
from quant import strategies, walkforward
from quant.engine import Costs


def boom_strategy():
    def fn(panel, k=1):
        if k == 3:
            raise RuntimeError("这个参数组合炸了")
        return pd.DataFrame(1.0, index=panel.close.index, columns=panel.close.columns)
    return strategies.Strategy("boom", fn, {"k": [1, 2, 3]}, "测试：部分参数失败")


def test_optimize_records_failed_combinations():
    panel = make_panel(start="2018-01-02", end="2019-12-31")
    best, score, tbl = walkforward.optimize(panel, boom_strategy(), Costs(), 1_000_000.0)
    failures = tbl.attrs["failures"]
    assert len(failures) == 1
    f = failures[0]
    assert f["params"] == {"k": 3}
    assert f["type"] == "RuntimeError"
    assert "炸了" in f["message"]
    assert tbl.attrs["n_fail"] == 1 and tbl.attrs["n_ok"] == 2


def test_optimize_strict_mode_raises():
    panel = make_panel(start="2018-01-02", end="2019-12-31")
    with pytest.raises(RuntimeError):
        walkforward.optimize(panel, boom_strategy(), Costs(), 1_000_000.0, strict=True)
