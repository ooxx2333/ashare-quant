# -*- coding: utf-8 -*-
"""P0-4.1 / R3：校验通过之后数据被改动，不能靠布尔缓存绕过门禁。"""
import numpy as np
import pandas as pd
import pytest

from conftest import make_panel
from quant import engine
from quant.datastore import PanelValidationError


def weights(panel, w=0.5):
    return pd.DataFrame(w, index=panel.close.index, columns=panel.close.columns)


def test_modified_panel_after_validation_is_rechecked():
    panel = make_panel("2018-01-02", "2018-06-29", seed=3)
    engine._ensure_valid(panel)          # 第一次校验通过
    assert getattr(panel, "_validation_done", False) is True

    panel.volume.iloc[5, 0] = -100.0     # 校验后把成交量改成负数
    with pytest.raises(PanelValidationError):
        engine._ensure_valid(panel)


def test_modified_ohlc_after_validation_blocks_backtest():
    """最重要的一条：走完整回测入口，必须阻断。"""
    panel = make_panel("2018-01-02", "2018-06-29", seed=4)
    engine._ensure_valid(panel)
    i = panel.close.index[10]
    panel.high.loc[i, "AAA"] = panel.low.loc[i, "AAA"] - 1.0   # high < low

    with pytest.raises(PanelValidationError) as ei:
        engine.run(panel, weights(panel), capital=1_000_000.0)
    assert "high" in str(ei.value)


def test_modified_volume_after_validation_is_rechecked():
    panel = make_panel("2018-01-02", "2018-06-29", seed=5)
    engine._ensure_valid(panel)
    first = panel.validation["warnings"][:]

    panel.volume.iloc[0, 0] = 0.0        # 变成停牌日：是 warning，但要重新校验
    engine._ensure_valid(panel)
    assert panel.validation["warnings"] != first or any(
        "成交量为 0" in w for w in panel.validation["warnings"])

    panel.volume.iloc[1, 0] = -1.0       # 再改成负数：必须阻断
    with pytest.raises(PanelValidationError):
        engine._ensure_valid(panel)


def test_unchanged_panel_can_be_reused_safely():
    panel = make_panel("2018-01-02", "2018-06-29", seed=6)
    w = weights(panel)
    r1 = engine.run(panel, w, capital=1_000_000.0)
    r2 = engine.run(panel, w, capital=1_000_000.0)
    pd.testing.assert_series_equal(r1.equity, r2.equity)
    assert getattr(panel, "_validation_fingerprint", None)
