# -*- coding: utf-8 -*-
"""P0-4.2 / R3：校验失败后不得留下「已通过」的缓存，门禁不能被捕获异常绕过。"""
import pytest

from conftest import flat_panel
from quant import datastore as ds, engine, strategies
from quant.engine import Costs

CAP = 1_000_000.0


def _run(panel):
    return engine.run(panel, strategies.buy_hold(panel), Costs(), CAP)


def _bad_panel():
    p = flat_panel(n=20)
    p.high.iloc[5] = p.open.iloc[5] - 1.0        # high 低于开盘价 → blocking
    return p


def test_second_run_still_raises_after_catching_first_error():
    p = _bad_panel()
    with pytest.raises(ds.DataIntegrityError):
        _run(p)
    # 数据一个字没改，异常被调用方吃掉了 —— 第二次仍然必须拦住
    with pytest.raises(ds.DataIntegrityError):
        _run(p)


def test_failed_validation_does_not_set_done_flag():
    p = _bad_panel()
    with pytest.raises(ds.DataIntegrityError):
        _run(p)
    assert not getattr(p, "_validation_done", False), "校验失败却标记成了已完成"
    assert not getattr(p, "_validation_ok", False), "校验失败却标记成了通过"


def test_non_raising_validation_cannot_open_the_gate():
    p = _bad_panel()
    out = ds.validate_panel(p, raise_on_blocking=False)
    assert out["blocking"], "这个面板本来就有 blocking 问题"
    # 只做「不抛错」的诊断校验，不能给 engine 开绿灯
    with pytest.raises(ds.DataIntegrityError):
        _run(p)


def test_mutation_after_successful_validation_is_rechecked():
    p = flat_panel(n=20)
    _run(p)                                       # 先成功一次，缓存生效
    assert getattr(p, "_validation_done", False)
    p.low.iloc[3] = p.high.iloc[3] + 5.0          # 校验后才破坏数据
    with pytest.raises(ds.DataIntegrityError):
        _run(p)


def test_valid_panel_runs_and_caches_success():
    p = flat_panel(n=20)
    first = _run(p)
    second = _run(p)
    assert getattr(p, "_validation_done", False)
    assert getattr(p, "_validation_ok", False)
    assert first.equity.equals(second.equity)
