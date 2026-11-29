# -*- coding: utf-8 -*-
"""滚动样本外（walk-forward）：这才是策略能不能上实盘的唯一证据。

做法：每年只用"之前 3 年"挑参数，再拿挑出来的参数只交易"下一年"，
把各年样本外净值按复利串起来。作为对照的"全样本最优"就是过拟合的参照物。
"""
from __future__ import annotations

import pandas as pd

from . import engine, metrics
from .strategies import Strategy, iter_grid


def _slice_panel(panel, start, end):
    m = (panel.close.index >= start) & (panel.close.index <= end)
    return type(panel)(close=panel.close.loc[m], open=panel.open.loc[m],
                       high=panel.high.loc[m], low=panel.low.loc[m],
                       volume=panel.volume.loc[m], codes=panel.codes)


def backtest(panel, strat_fn, params, costs, capital=1_000_000.0):
    w = strat_fn(panel, **params)
    return engine.run(panel, w, costs=costs, capital=capital)


def optimize(panel, strat: Strategy, costs, capital=1_000_000.0, metric="夏普"):
    """样本内按指标挑最优参数。返回 (params, 指标值, 全部组合的结果表)。"""
    rows = []
    for p in iter_grid(strat.grid):
        if strat.name == "ma_cross" and p["fast"] >= p["slow"]:
            continue
        try:
            res = backtest(panel, strat.fn, p, costs, capital)
            m = metrics.summarize(res.equity, res.trades)
        except Exception:
            continue
        if not m or m.get(metric) is None:
            continue
        rows.append({**p, metric: m[metric], "年化收益": m["年化收益"],
                     "最大回撤": m["最大回撤"], "年化换手": m["年化换手"]})
    if not rows:
        return None, float("-inf"), pd.DataFrame()
    tbl = pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True)
    best = {}
    for k in strat.grid:
        v = tbl.iloc[0][k]
        best[k] = int(v) if float(v).is_integer() else float(v)
    return best, float(tbl.iloc[0][metric]), tbl


def walk_forward(panel, strat: Strategy, costs, capital=1_000_000.0,
                 train_years=3, min_train_years=2):
    """逐年滚动。返回 dict(oos_equity, folds, full_best)。"""
    years = sorted(set(panel.close.index.year))
    folds, pieces = [], []
    level = 1.0

    for y in years:
        train = [yy for yy in years if y - train_years <= yy < y]
        if len(train) < min_train_years:
            continue
        tr_start = pd.Timestamp(f"{train[0]}-01-01")
        tr_end = pd.Timestamp(f"{y - 1}-12-31")
        te_start = pd.Timestamp(f"{y}-01-01")
        te_end = pd.Timestamp(f"{y}-12-31")
        if (panel.close.index < tr_start).sum() < 250:
            continue  # 起点没有足够预热数据

        warm = tr_start - pd.Timedelta(days=560)  # 给慢均线留预热
        pan_tr = _slice_panel(panel, warm, tr_end)
        params, is_metric, _ = optimize(pan_tr, strat, costs, capital)
        if params is None:
            continue

        pan_te = _slice_panel(panel, warm, te_end)
        res = backtest(pan_te, strat.fn, params, costs, capital)
        eq = res.equity.loc[(res.equity.index >= te_start) & (res.equity.index <= te_end)].dropna()
        if len(eq) < 20:
            continue
        eq = eq / eq.iloc[0]
        m = metrics.perf(eq)

        pieces.append(eq * level)
        level *= float(eq.iloc[-1])
        folds.append({"测试年": y, **params,
                      "样本内夏普": round(is_metric, 3),
                      "样本外收益": round(float(eq.iloc[-1] - 1), 4),
                      "样本外夏普": round(m["夏普"], 3) if m["夏普"] == m["夏普"] else None,
                      "样本外回撤": round(m["最大回撤"], 4)})

    oos = pd.concat(pieces).sort_index() if pieces else pd.Series(dtype=float)
    full_best, full_metric, full_tbl = optimize(panel, strat, costs, capital)
    return {"oos_equity": oos, "folds": pd.DataFrame(folds),
            "full_best": full_best, "full_metric": full_metric, "full_table": full_tbl}
