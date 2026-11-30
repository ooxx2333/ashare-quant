# -*- coding: utf-8 -*-
"""绩效指标。全部按日频、252 交易日年化。"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def drawdown(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return equity / peak - 1.0


def perf(equity: pd.Series, rf: float = 0.0) -> dict:
    eq = equity.dropna()
    if len(eq) < 3:
        return {}
    r = eq.pct_change().dropna()
    n_days = len(eq)
    # 年化用「有效收益样本数」：n 个净值只有 n-1 个收益间隔（P0-4 / R8）。
    years = len(r) / TRADING_DAYS
    total = eq.iloc[-1] / eq.iloc[0] - 1.0
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1.0 if years > 0 else np.nan
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = (r.mean() * TRADING_DAYS - rf) / vol if vol > 0 else np.nan
    dd = drawdown(eq)
    mdd = dd.min()
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan
    downside = r[r < 0].std(ddof=1) * np.sqrt(TRADING_DAYS)
    sortino = (r.mean() * TRADING_DAYS) / downside if downside > 0 else np.nan
    return {
        "累计收益": total,
        "年化收益": cagr,
        "年化波动": vol,
        "夏普": sharpe,
        "索提诺": sortino,
        "最大回撤": mdd,
        "卡玛": calmar,
        "年化换手": np.nan,  # 由外部按成交额/净值补
        "交易日数": n_days,
    }


def yearly(equity: pd.Series) -> pd.DataFrame:
    """逐年收益。用**日收益连乘**，不再用 g.iloc[-1]/g.iloc[0]-1
    （后者会把每年第一个交易日的涨跌整段抹掉，审计 M3）。"""
    eq = equity.dropna()
    r = eq.pct_change()
    out = []
    for y, g in eq.groupby(eq.index.year):
        rr = r.loc[g.index].dropna()
        ret = float((1 + rr).prod() - 1.0) if len(rr) else 0.0
        dd = drawdown(g).min()
        out.append({"year": y, "return": ret, "maxdd": dd,
                    "first_day_ret": float(rr.iloc[0]) if len(rr) else np.nan})
    return pd.DataFrame(out).set_index("year")


def turnover_ratio(trades: pd.DataFrame, equity: pd.Series) -> float:
    """年化换手 = 年化双边成交额 / 平均净值。

    P0-4.2 / R8：年化口径必须和 `perf()` 一致——n 个净值只有 n-1 段收益间隔。
    以前这里用 `len(equity)/252`，比 `perf()` 的 `len(r)/252 = (n-1)/252` 多算一天，
    样本越短偏差越大（21 个交易日会差 5%）。
    """
    if trades is None or not len(trades):
        return 0.0
    eq = equity.dropna()
    years = max(len(eq) - 1, 0) / TRADING_DAYS
    if years <= 0:
        return 0.0
    notional = trades["amount"].abs().sum()
    avg_eq = eq.mean()
    return float(notional / avg_eq / years)


def summarize(equity: pd.Series, trades: pd.DataFrame | None = None) -> dict:
    m = perf(equity)
    if trades is not None:
        m["年化换手"] = turnover_ratio(trades, equity)
        m["交易笔数"] = len(trades)
        m["总费用"] = float(trades["fee"].sum()) if len(trades) else 0.0
    return m
