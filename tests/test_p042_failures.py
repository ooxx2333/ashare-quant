# -*- coding: utf-8 -*-
"""P0-4.2 / R7：全部组合失败的折必须进汇总，三种优化模式必须分得开。"""
import pandas as pd
import pytest

from conftest import make_panel
from quant import engine, walkforward
from quant.strategies import Strategy

CAP = 1_000_000.0
FAIL_TRAIN_END_YEAR = 2018          # 训练窗到 2018 年底 = 测试年 2019 那一折


def fold_strategy(fail_years_train_end=(), fail_all=False):
    """某个训练窗结束年份的所有参数组合都炸，其余正常。"""
    def fn(panel, k):
        end_year = int(panel.close.index[-1].year)
        if fail_all or end_year in fail_years_train_end:
            raise RuntimeError(f"训练窗到 {end_year} 全部炸了")
        return pd.DataFrame(0.5, index=panel.close.index, columns=panel.close.columns)
    return Strategy(name="foldprobe", fn=fn, grid={"k": [1, 2]}, desc="R7 折级探针")


def run(fail_years=(), fail_all=False, **kw):
    panel = make_panel("2014-01-02", "2020-12-31", seed=7)
    return walkforward.walk_forward(panel, fold_strategy(fail_years, fail_all), engine.Costs(),
                                    capital=CAP, train_years=2, min_train_years=2, **kw)


# ---------- 1. 全失败折仍在失败记录里 ----------

def test_failed_fold_still_appears_in_optimize_failures():
    wf = run([FAIL_TRAIN_END_YEAR])
    years = {f["fold_year"] for f in wf["optimize_failures"]}
    assert 2019 in years, f"2019 折全部失败却从失败记录里消失了：{sorted(years)}"
    assert all(f["status"] == "failed" for f in wf["optimize_failures"])


# ---------- 2. 汇总明确标出该折失败 ----------

def test_optimize_summary_marks_failed_fold():
    wf = run([FAIL_TRAIN_END_YEAR])
    s = wf["optimize_summary"]
    row = s[s["测试年"] == 2019]
    assert len(row) == 1, "全失败折也必须有一行"
    row = row.iloc[0]
    assert row["optimization_mode"] == "optimization_failed"
    assert int(row["total_combinations"]) == 2
    assert int(row["failed_combinations"]) == 2
    assert int(row["successful_combinations"]) == 0


# ---------- 3. 全折失败不能表现成「没有失败」 ----------

def test_all_folds_failed_is_not_reported_as_no_failure():
    wf = run(fail_all=True)
    assert wf["optimize_failures"], "全部折都失败，失败列表却是空的"
    s = wf["optimize_summary"]
    assert len(s) >= 1
    assert set(s["optimization_mode"]) == {"optimization_failed"}
    assert int(s["failed_combinations"].astype(float).sum()) == len(wf["optimize_failures"])
    # 结果仍然要产出（全现金），但必须带着失败证据
    assert len(wf["oos_equity"]) > 0


# ---------- 4. 外部参数模式不能算成「零失败」 ----------

def test_external_params_marked_and_not_counted_as_zero_failure():
    wf = run([], params_for_year=lambda y: {"k": 1})
    s = wf["optimize_summary"]
    assert set(s["optimization_mode"]) == {"external_params"}
    for _, row in s.iterrows():
        assert row["total_combinations"] is None, "没跑优化就不能记成 0 个组合"
        assert row["failed_combinations"] is None, "没跑优化就不能记成 0 个失败"
    assert wf["optimize_failures"] == []


# ---------- 5. 失败折不得继承上一折参数 ----------

def test_failed_fold_does_not_inherit_previous_params():
    wf = run([FAIL_TRAIN_END_YEAR])
    folds = wf["folds"]
    row = folds[folds["测试年"] == 2019]
    assert len(row) == 1
    row = row.iloc[0]
    assert row["优化模式"] == "optimization_failed"
    assert pd.isna(row["k"]), "失败折不该带上任何参数"
    pos = wf["oos_positions"]
    after = pos[(pos.index >= "2019-02-01") & (pos.index <= "2019-12-31")]
    assert float(after.to_numpy().sum()) == 0.0, "失败折里仍在用上一折参数持仓"
