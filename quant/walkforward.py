# -*- coding: utf-8 -*-
"""滚动样本外（walk-forward）：这才是策略能不能上实盘的唯一证据。

审计 S3 修了「预热污染打分 / 折间用 eq/eq.iloc[0] 抹掉首日 / 参数稳定性不出表」。
P0-4（R1/R4/R5/R7）再把「账户」这件事修对：

  * **一个连续账户**：不再是每折从预热期重开一笔资金，而是把每折参数对应的
    目标权重拼成一条时间轴，一次连续回测 —— 现金、持仓、T+1 可卖数量跨折继承；
  * **参数生效时点明确**：第 y 年的参数在「测试年前最后一个交易日收盘」产生信号、
    在「测试年第一个交易日开盘」成交；新参数不可能回头改写历史成交；
  * **初始基准净值**：样本外序列的第一条是 OOS 开始前一天的账户价值（全现金），
    这样样本外第一天的收益不会被 pct_change 吃掉；
  * **优化失败留痕**：失败参数组合记参数/异常类型/原因，成功与失败数量都进报告。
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


def backtest(panel, strat_fn, params, costs, capital=1_000_000.0, state=None):
    w = strat_fn(panel, **params)
    return engine.run(panel, w, costs=costs, capital=capital, state=state)


def _metrics_between(equity: pd.Series, start, end) -> dict:
    """只在 [start, end] 上算指标；预热区间的盈亏不计入。"""
    eq = equity.loc[(equity.index >= start) & (equity.index <= end)].dropna()
    if len(eq) < 3:
        return {}
    return metrics.perf(eq)


def _fold_metrics(seg: pd.Series, base: float) -> dict:
    """分折指标（P0-4.1 / R5）：把「测试期前一日净值」作为起点接进序列。

    直接 `perf(seg / seg.iloc[0])` 会让 `pct_change()` 丢掉样本外第一天的收益，
    夏普/索提诺/回撤全部少算一天。这里把 base 作为前一日净值拼进去：
      base -> 第一天收盘 -> 第二天收盘 -> ...
    这样首日收益被且只被计入一次，回撤也从真实的初始净值起算。
    """
    seg = seg.astype(float)
    prior = pd.DatetimeIndex([seg.index[0] - pd.Timedelta(days=1)])
    eq = pd.concat([pd.Series([float(base)], index=prior), seg])
    return metrics.perf(eq / float(base))


def optimize(panel, strat: Strategy, costs, capital=1_000_000.0, metric="夏普",
             eval_from=None, eval_to=None, strict: bool = False):
    """样本内按指标挑最优参数。

    eval_from/eval_to: 指标计算窗口。传了就在预热后的净值上只截这一段打分，
    避免「3 年训练 + 1.5 年预热」被悄悄当成 4.5 年样本用（审计 S3）。

    strict=False：失败的参数组合跳过，但记在返回表的 `attrs["failures"]` 里，
    报告必须披露（P0-4 / R7）；strict=True：一有异常立刻抛出。
    """
    rows = []
    failures: list[dict] = []
    n_skipped = 0
    for p in iter_grid(strat.grid):
        if strat.name == "ma_cross" and p["fast"] >= p["slow"]:
            n_skipped += 1
            continue
        try:
            res = backtest(panel, strat.fn, p, costs, capital)
            if eval_from is not None:
                m = _metrics_between(res.equity, eval_from, eval_to or res.equity.index[-1])
            else:
                m = metrics.summarize(res.equity, res.trades)
        except Exception as exc:                       # noqa: BLE001
            if strict:
                raise
            failures.append({"params": dict(p), "type": type(exc).__name__,
                             "message": str(exc)[:300]})
            continue
        if not m or m.get(metric) is None or not np.isfinite(m[metric]):
            failures.append({"params": dict(p), "type": "NoMetric",
                             "message": f"{metric} 非有限值或样本不足"})
            continue
        rows.append({**p, metric: m[metric], "年化收益": m["年化收益"],
                     "最大回撤": m["最大回撤"], "年化换手": m["年化换手"]})
    if not rows:
        tbl = pd.DataFrame()
        tbl.attrs.update({"failures": failures, "n_ok": 0, "n_fail": len(failures),
                          "n_skipped": n_skipped, "n_total": n_skipped + len(failures)})
        return None, float("-inf"), tbl
    tbl = pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True)
    tbl.attrs.update({"failures": failures, "n_ok": len(rows), "n_fail": len(failures),
                      "n_skipped": n_skipped, "n_total": len(rows) + len(failures) + n_skipped})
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
    for k in grid:
        if k not in folds:
            continue
        # 优化全失败的折没有参数（NaN），不参与"改了几次"的统计
        vals = [v for v in folds[k].tolist() if pd.notna(v)]
        changes = sum(1 for a, b in zip(vals, vals[1:]) if a != b)
        out.append({
            "参数": k,
            "各年取值": " → ".join(str(v) for v in vals),
            "不同取值数": len(set(vals)),
            "改了几次": changes,
            "跳变率": f"{changes / max(len(vals) - 1, 1):.0%}",
        })
    return pd.DataFrame(out)


def _plan(panel, strat, costs, capital, train_years, min_train_years,
          params_for_year, strict):
    """先决定每折用哪组参数、哪一段是测试期。这些决策只用测试年开始之前的数据。"""
    years = sorted(set(panel.close.index.year))
    idx = panel.close.index
    plan = []
    for y in years:
        train = [yy for yy in years if y - train_years <= yy < y]
        if len(train) < min_train_years:
            continue
        tr_start = pd.Timestamp(f"{train[0]}-01-01")
        tr_end = pd.Timestamp(f"{y - 1}-12-31")
        te_start = pd.Timestamp(f"{y}-01-01")
        te_end = pd.Timestamp(f"{y}-12-31")
        if (idx < tr_start).sum() < 250:
            continue  # 起点没有足够预热数据

        fails = 0
        fold_failures: list[dict] = []
        record = {
            "测试年": y,
            "train_start": str(tr_start.date()),
            "train_end": str(tr_end.date()),
            "optimization_mode": "optimized",
            "total_combinations": 0,
            "successful_combinations": 0,
            "failed_combinations": 0,
            "skipped_combinations": 0,
        }
        if params_for_year is not None:
            params = dict(params_for_year(y))
            is_metric = float("nan")
            # P0-4.2 / R7：外部指定参数时**没有跑优化**，计数必须是 None 而不是 0，
            # 否则报告上「0 个失败」会被读成「优化过、没失败」。
            record.update({
                "optimization_mode": "external_params",
                "total_combinations": None,
                "successful_combinations": None,
                "failed_combinations": None,
                "skipped_combinations": None,
            })
        else:
            warm = tr_start - pd.Timedelta(days=WARM_DAYS)
            pan_tr = _slice_panel(panel, warm, tr_end)
            params, is_metric, tbl = optimize(pan_tr, strat, costs, capital,
                                              eval_from=tr_start, eval_to=tr_end,
                                              strict=strict)
            attrs = dict(tbl.attrs) if tbl is not None else {}
            fails = int(attrs.get("n_fail", 0))
            record.update({
                "total_combinations": int(attrs.get("n_total", 0)),
                "successful_combinations": int(attrs.get("n_ok", 0)),
                "failed_combinations": int(attrs.get("n_fail", 0)),
                "skipped_combinations": int(attrs.get("n_skipped", 0)),
            })
            # 每折的失败记录单独留存（带上折年份与训练窗），绝不与别的折合并或覆盖
            fold_failures = [{
                "fold_year": y,
                "train_start": record["train_start"],
                "train_end": record["train_end"],
                "params": dict(f.get("params") or {}),
                "status": "failed",
                "exception_type": f.get("type"),
                "exception_message": f.get("message"),
            } for f in (attrs.get("failures") or [])]
        if params is None:
            # P0-4.2 / R7：全部组合失败的折**不许 continue 掉**——它必须出现在
            # plan / 失败汇总 / 折表里，否则「一年没跑成」会彻底消失，
            # 且上一折的参数会顺着目标权重时间轴一直延续进这一年。
            record["optimization_mode"] = "optimization_failed"
            plan.append({"year": y, "train_start": tr_start, "test_start": te_start,
                         "test_end": te_end, "params": None, "is_metric": float("nan"),
                         "n_failed": fails, "failures": fold_failures,
                         "failure_record": record})
            continue
        plan.append({"year": y, "train_start": tr_start, "test_start": te_start,
                     "test_end": te_end, "params": params, "is_metric": is_metric,
                     "n_failed": fails, "failures": fold_failures,
                     "failure_record": record})
    return plan


def walk_forward(panel, strat: Strategy, costs, capital=1_000_000.0,
                 train_years=3, min_train_years=2, params_for_year=None,
                 strict: bool = False):
    """逐年滚动的**连续账户**回测。

    返回 dict：
      oos_equity   连续样本外净值（第一条是 OOS 前一天的初始净值 = capital）
      oos_cash     每日收盘现金（用于验证折间连续）
      oos_positions 每日收盘持仓
      folds        每折一行（参数、收益、起止现金/持仓、失败组合数）
      trades       样本外逐笔成交
      plan         每折的决策计划（参数与生效窗口）
    """
    plan = _plan(panel, strat, costs, capital, train_years, min_train_years,
                 params_for_year, strict)
    idx = panel.close.index
    if not plan:
        empty = pd.Series(dtype=float)
        return {"oos_equity": empty, "oos_cash": empty, "oos_positions": pd.DataFrame(),
                "folds": pd.DataFrame(), "trades": pd.DataFrame(),
                "stability": pd.DataFrame(), "full_best": None,
                "full_metric": float("-inf"), "full_table": pd.DataFrame(),
                "optimize_failures": [], "optimize_summary": pd.DataFrame(),
                "full_optimize_failures": [], "full_optimize_summary": {},
                "plan": plan}

    first_te = plan[0]["test_start"]
    k0 = int(idx.searchsorted(first_te))
    run_from = idx[k0 - 1] if k0 > 0 else idx[0]   # 初始基准日：全现金那一行

    # 拼一条连续的目标权重时间轴：每折参数的信号窗口 = 测试年首日前一交易日起
    target = pd.DataFrame(0.0, index=idx, columns=panel.close.columns)
    for k, p in enumerate(plan):
        i0 = int(idx.searchsorted(p["test_start"]))
        sig_start = idx[i0 - 1] if i0 > 0 else idx[0]
        if k + 1 < len(plan):
            i1 = int(idx.searchsorted(plan[k + 1]["test_start"]))
            sig_end = idx[i1 - 1]
        else:
            sig_end = idx[-1]
        if p["params"] is None:
            # 优化全失败的折：这一段保持 0 权重（全现金），绝不让上一折参数续命。
            # 关键在**边界日**：engine 用 shift(1)，T 日收盘的信号 T+1 开盘才成交，
            # 所以要让失败折第一个交易日开盘就按 0 权重成交，必须把
            # 「失败折首日的前一个交易日」（也就是上一折信号窗口的最后一天）写成 0。
            # 只 continue 的话，那一天留着上一折的旧权重，失败折首日开盘仍会建/持仓。
            target.loc[sig_start, :] = 0.0
            continue
        w = strat.fn(panel, **p["params"])
        m = (idx >= sig_start) & (idx <= sig_end)
        target.loc[m, :] = w.reindex(idx[m], columns=panel.close.columns).to_numpy()

    pan_run = _slice_panel(panel, run_from, idx[-1])
    res = engine.run(pan_run, target.loc[pan_run.close.index],
                     costs=costs, capital=capital)
    eq = res.equity.dropna()
    cash = res.cash.reindex(eq.index)
    pos = res.positions.reindex(eq.index)

    folds, trades_all = [], []
    for p in plan:
        in_year = (eq.index >= p["test_start"]) & (eq.index <= p["test_end"])
        seg = eq[in_year]
        if len(seg) < 20:
            continue
        before = eq.index[eq.index < seg.index[0]]
        base_date = before[-1] if len(before) else None
        base = float(eq.loc[base_date]) if base_date is not None else float(capital)
        if base <= 0:
            continue
        m = _fold_metrics(seg, base)          # R5：首日收益必须进指标

        rec = p["failure_record"]
        params = p["params"] or {}
        # 优化全失败的折没有参数：整行参数列留空（NaN），但必须保留这一行，
        # 否则"这一年没跑成"在折表里彻底消失。
        row = {"测试年": p["year"], **{k: params.get(k) for k in strat.grid},
               "优化模式": rec.get("optimization_mode"),
               "样本内夏普": round(float(p["is_metric"]), 3) if np.isfinite(p["is_metric"]) else None,
               "样本外收益": round(float(m.get("累计收益", float("nan"))), 4),
               "样本外夏普": round(float(m["夏普"]), 3) if m.get("夏普") is not None else None,
               "样本外回撤": round(float(m["最大回撤"]), 4),
               "起始日期": seg.index[0].date(), "期末日期": seg.index[-1].date(),
               "起始现金": float(cash.loc[base_date]) if base_date is not None else float(capital),
               "期末现金": float(cash.loc[seg.index[-1]]),
               "起始持仓数": float(pos.loc[base_date].sum()) if base_date is not None else 0.0,
               "期末持仓数": float(pos.loc[seg.index[-1]].sum()),
               "参与组合数": rec.get("total_combinations"),
               "成功组合数": rec.get("successful_combinations"),
               "失败组合数": rec.get("failed_combinations")}
        folds.append(row)

    if res.trades is not None and len(res.trades):
        t = res.trades.copy()
        t["date"] = pd.to_datetime(t["date"])
        t = t.loc[t["date"] >= plan[0]["test_start"]]
        if len(t):
            trades_all.append(t.assign(折=t["date"].dt.year))

    oos = eq
    trades = pd.concat(trades_all, ignore_index=True) if trades_all else pd.DataFrame()
    full_best, full_metric, full_tbl = optimize(panel, strat, costs, capital)
    full_attrs = dict(full_tbl.attrs) if full_tbl is not None else {}
    fdf = pd.DataFrame(folds)
    # P0-4.1 / R7：折级失败记录各自独立，和「全样本优化」分开暴露，互不覆盖
    fold_failures = [f for p in plan for f in p.get("failures", [])]
    summary = pd.DataFrame([p["failure_record"] for p in plan])
    return {"oos_equity": oos, "oos_cash": cash, "oos_positions": pos,
            "folds": fdf, "trades": trades,
            "full_best": full_best, "full_metric": full_metric, "full_table": full_tbl,
            "stability": stability(fdf, strat.grid),
            "optimize_failures": fold_failures,
            "optimize_summary": summary,
            "full_optimize_failures": [{"scope": "full", **f} for f in
                                       (full_attrs.get("failures") or [])],
            "full_optimize_summary": {
                "total_combinations": int(full_attrs.get("n_total", 0)),
                "successful_combinations": int(full_attrs.get("n_ok", 0)),
                "failed_combinations": int(full_attrs.get("n_fail", 0)),
                "skipped_combinations": int(full_attrs.get("n_skipped", 0)),
            },
            "plan": plan}
