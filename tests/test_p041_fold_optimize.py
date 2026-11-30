# -*- coding: utf-8 -*-
"""P0-4.1 / R7：每一折的参数优化都必须留下完整、互不覆盖的失败记录。"""
import pandas as pd
import pytest

from conftest import make_panel
from quant import engine, walkforward
from quant.strategies import Strategy


def probe_strategy():
    """k=3 必炸；异常信息带上训练窗口结束年份，用来验证「不同折不互相覆盖」。"""
    def fn(panel, k):
        if k == 3:
            end_year = int(panel.close.index[-1].year)
            raise RuntimeError(f"这个参数组合炸了（训练窗到 {end_year}）")
        return pd.DataFrame(0.5, index=panel.close.index, columns=panel.close.columns)
    return Strategy(name="probe", fn=fn, grid={"k": [1, 2, 3]}, desc="R7 探针")


def run(**kw):
    panel = make_panel("2014-01-02", "2020-12-31", seed=9)
    return walkforward.walk_forward(panel, probe_strategy(), engine.Costs(),
                                    capital=1_000_000.0, train_years=2,
                                    min_train_years=2, **kw)


def test_each_fold_records_optimization_failures():
    wf = run()
    fails = wf["optimize_failures"]
    assert fails, "每折都该记录失败组合"
    folds = set(wf["folds"]["测试年"])
    years = {f["fold_year"] for f in fails}
    assert years == folds, f"失败记录应覆盖所有折，实际 {sorted(years)} vs {sorted(folds)}"
    assert all(f["params"] == {"k": 3} for f in fails)


def test_fold_failures_are_not_overwritten():
    wf = run()
    msgs = [f["exception_message"] for f in wf["optimize_failures"]]
    assert len(msgs) >= 2
    assert len(set(msgs)) >= 2, f"不同折的失败信息被覆盖成了同一条：{msgs}"


def test_optimize_failure_contains_parameters():
    f = run()["optimize_failures"][0]
    assert f["params"] == {"k": 3}
    assert set(f) >= {"fold_year", "train_start", "train_end", "params",
                      "status", "exception_type", "exception_message"}


def test_optimize_failure_contains_exception_reason():
    f = run()["optimize_failures"][0]
    assert f["exception_type"] == "RuntimeError"
    assert "炸了" in f["exception_message"]
    assert f["status"] == "failed"


def test_optimize_summary_counts_are_consistent():
    wf = run()
    s = wf["optimize_summary"]
    assert len(s) == len(wf["folds"])
    for _, row in s.iterrows():
        assert row["total_combinations"] == 3
        assert row["failed_combinations"] == 1
        assert row["successful_combinations"] == 2
        assert row["total_combinations"] == row["successful_combinations"] + row["failed_combinations"]
    assert int(s["failed_combinations"].sum()) == len(wf["optimize_failures"])


def test_strict_mode_blocks_failed_optimization():
    with pytest.raises(RuntimeError):
        run(strict=True)
