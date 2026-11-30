# -*- coding: utf-8 -*-
"""R3：数据完整性问题必须阻断正式回测，而不是只记一笔。"""
import numpy as np
import pandas as pd
import pytest

from conftest import flat_panel, make_panel_multi
from quant import datastore as ds, engine, strategies
from quant.engine import Costs


def run(panel):
    return engine.run(panel, strategies.buy_hold(panel), Costs(), 1_000_000.0)


def test_invalid_ohlc_blocks_backtest():
    p = flat_panel(n=20)
    p.high.iloc[5] = p.open.iloc[5] - 1.0        # high 低于开盘价
    with pytest.raises(ds.DataIntegrityError) as ei:
        run(p)
    assert "high" in str(ei.value)


def test_duplicate_dates_blocks_backtest():
    p = flat_panel(n=20)
    idx = p.close.index[:5].append(p.close.index[3:5]).append(p.close.index[5:])
    for f in ("close", "open", "high", "low", "volume"):
        setattr(p, f, getattr(p, f).reindex(idx))
    with pytest.raises(ds.DataIntegrityError) as ei:
        run(p)
    assert "重复" in str(ei.value)


def test_invalid_volume_blocks_backtest():
    p = flat_panel(n=20)
    p.volume.iloc[7] = -100.0
    with pytest.raises(ds.DataIntegrityError) as ei:
        run(p)
    assert "成交" in str(ei.value) or "volume" in str(ei.value)


def test_known_missing_data_is_warning(monkeypatch):
    p = make_panel_multi(codes=("AAA", "BBB"), start="2020-01-02", end="2020-06-30")
    gap_day = p.close.index[40]
    p.close.loc[gap_day, "BBB"] = np.nan
    p.open.loc[gap_day, "BBB"] = np.nan
    p.high.loc[gap_day, "BBB"] = np.nan
    p.low.loc[gap_day, "BBB"] = np.nan
    p.volume.loc[gap_day, "BBB"] = np.nan
    monkeypatch.setattr(ds, "known_gaps", lambda: {"BBB": {str(gap_day.date()): "白名单：源缺失"}})

    out = ds.validate_panel(p)
    assert out["blocking"] == []
    assert any(str(gap_day.date()) in w for w in out["warnings"]), out["warnings"]
    run(p)  # 白名单内的缺口允许继续跑


def test_run_backtest_requires_valid_panel(monkeypatch):
    from quant import pipeline

    bad = flat_panel(n=20)
    bad.low.iloc[3] = bad.high.iloc[3] + 5.0     # low 高于最高价
    monkeypatch.setattr(pipeline, "load_panel", lambda *a, **k: bad)
    with pytest.raises(ds.DataIntegrityError):
        pipeline.load_checked_panel(["AAA"], beg="20210101", end="20211231")
