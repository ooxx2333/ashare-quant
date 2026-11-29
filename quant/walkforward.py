# -*- coding: utf-8 -*-
"""滚动样本外（walk-forward）：这才是策略能不能上实盘的唯一证据。

审计 S3 修了三处：
  1. **预热不再污染打分**：挑参数时，指标只在「训练窗口 [tr_start, tr_end]」上算，
     预热那一段（warm = tr_start - 560 天）只用来把均线喂热，不参与夏普。
  2. **折与折之间用日收益拼接**：不再 `eq/eq.iloc[0]`（那会把每年第一个交易日的
     盈亏结构性地抹掉），改成取含预热部分的完整净值、算日收益、跨年复利。
  3. **参数稳定性单独出表**：记录每年选出什么参数、改了几次、改的频率。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import engine, metrics
from .strategies import Strategy, iter_grid

WARM_DAYS = 560


def _slice_panel(panel, start, end):
    m = (panel.close.index >= start) & (panel.close.index <= end)
    return type(panel)(close=panel.close.loc[m], open=panel.open.loc[m],
                       high=panel.high.loc[m], low=panel.low.loc[m],
                       volume=panel.volume.loc[m], codes=panel.codes,
                       version=getattr(panel, "version", None),
                       meta=getattr(panel, "meta", {}))


def backtest(panel, strat_fn, params, costs, capital=1_000_000.0):
    w = strat_fn(panel, **params)
    return engine.run(panel, w, costs=costs, capital=capital)


def _metrics_between(equity: pd.Series, start, end) -> dict:
    """只在 [start, end] 上算指标；预热区间的盈亏不计入。"""
    eq = equity.loc[(equity.index >= start) & (equity.index <= end)].dropna()
    if len(eq) < 3:
        return {}
    return metrics.perf(eq)


def optimize(panel, strat: Strategy, costs, capital=1_000_000.0, metric="夏普",
             eval_from=None, eval_to=None):
    """样本内按指标挑最优参数。

    eval_from/eval_to: 指标计算窗口。传了就在预热后的净值上只截这一段打分，
    避免「3 年训练 + 1.5 年预热」被悄悄当成 4.5 年样本用（审计 S3）。
    """
    rows = []
    for p in iter_grid(strat.grid):
        if strat.name == "ma_cross" and p["fast"] >= p["slow"]:
            continue
        try:
            res = backtest(panel, strat.fn, p, costs, capital)
            if eval_from is not None:
                m = _metrics_between(res.equity, eval_from, eval_to or res.equity.index[-1])
            else:
                m = metrics.summarize(res.equity, res.trades)
        except Exception:
            continue
        if not m or m.get(metric) is None or not np.isfinite(m[metric]):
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


def stability(folds: pd.DataFrame, grid: dict) -> pd.DataFrame:
    """参数稳定性：每个参数在折间取过哪些值、改了几次。"""
    if folds is None or not len(folds):
        return pd.DataFrame()
    out = []
    n = len(folds)
    for k in grid:
        if k not in folds:
            continue
        vals = list(folds[k])
        changes = sum(1 for a, b in zip(vals, vals[1:]) if a != b)
        out.append({
            "参数": k,
            "各年取值": " → ".join(str(v) for v in vals),
            "不同取值数": len(set(vals)),
            "改了几次": changes,
            "跳变率": f"{changes / max(n - 1, 1):.0%}",
        })
    return pd.DataFrame(out)


def walk_forward(panel, strat: Strategy, costs, capital=1_000_000.0,
                 train_years=3, min_train_years=2):
    """逐年滚动。返回 dict(oos_equity, folds, full_best, stability, ...)。"""
    years = sorted(set(panel.close.index.year))
    folds, pieces, trades_all = [], [], []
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

        warm = tr_start - pd.Timedelta(days=WARM_DAYS)  # 只负责把均线喂热，不参与打分
        pan_tr = _slice_panel(panel, warm, tr_end)
        params, is_metric, _ = optimize(pan_tr, strat, costs, capital,
                                        eval_from=tr_start, eval_to=tr_end)
        if params is None:
            continue

        pan_te = _slice_panel(panel, warm, te_end)
        res = backtest(pan_te, strat.fn, params, costs, capital)

        # 日收益 → 跨折复利。用 eq_full.pct_change() 保留该年第一个交易日的盈亏
        eq_full = res.equity.dropna()
        ret = eq_full.pct_change()
        ret = ret.loc[(ret.index >= te_start) & (ret.index <= te_end)]
        if len(ret.dropna()) < 20:
            continue  # 该年有效交易日太少（标的不存在/停牌），这一折不成立
        # 注意：不要因为「全年空仓、日收益全为 0」就丢掉这一折——那是策略的真实结果，
        # 丢掉它会让样本外窗口少一整年，而且不同策略的窗口就对不齐了（纪律：同窗口才可比）。

        eq_fold = level * (1 + ret.fillna(0.0)).cumprod()
        m = metrics.perf(eq_fold)
        pieces.append(eq_fold)
        level = float(eq_fold.iloc[-1])
        if res.trades is not None and len(res.trades):
            t = res.trades.copy()
            t["date"] = pd.to_datetime(t["date"])
            t = t.loc[(t["date"] >= te_start) & (t["date"] <= te_end)]
            if len(t):
                trades_all.append(t.assign(折=y))

        row = {"测试年": y, **params,
               "样本内夏普": round(is_metric, 3),
               "样本外收益": round(float((1 + ret.fillna(0)).prod() - 1), 4),
               "样本外夏普": round(m["夏普"], 3) if m.get("夏普") == m.get("夏普") else None,
               "样本外回撤": round(m["最大回撤"], 4)}
        folds.append(row)

    oos = pd.concat(pieces).sort_index() if pieces else pd.Series(dtype=float)
    trades = pd.concat(trades_all, ignore_index=True) if trades_all else pd.DataFrame()
    full_best, full_metric, full_tbl = optimize(panel, strat, costs, capital)
    fdf = pd.DataFrame(folds)
    return {"oos_equity": oos, "folds": fdf, "trades": trades,
            "full_best": full_best, "full_metric": full_metric, "full_table": full_tbl,
            "stability": stability(fdf, strat.grid)}
