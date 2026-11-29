# -*- coding: utf-8 -*-
"""策略库。每个策略 = 一个纯函数：panel -> 目标权重 DataFrame。

约定：
  * 只用 t 日及之前的数据算权重（shift 之类的防未来函数由策略自己负责）
  * 权重 0~1 表示仓位比例，不加杠杆、不做空（A股融券成本高，先不碰）
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class Strategy:
    name: str
    fn: Callable
    grid: dict
    desc: str


def _long_only(panel, long_signal: pd.DataFrame, scale: pd.DataFrame | None = None) -> pd.DataFrame:
    """把布尔信号转成权重；scale 给定时按比例缩放仓位。"""
    w = long_signal.astype(float)
    if scale is not None:
        w = (w * scale).clip(0.0, 1.0)
    return w.reindex(index=panel.close.index, columns=panel.close.columns).fillna(0.0)


# ---------------------------------------------------------------- 双均线
def ma_cross(panel, fast: int, slow: int, vol_target: float = 0.0) -> pd.DataFrame:
    """快线上穿慢线持有，下穿空仓。vol_target>0 时按 20 日实现波动率缩放仓位。"""
    c = panel.close
    f = c.rolling(fast, min_periods=fast).mean()
    s = c.rolling(slow, min_periods=slow).mean()
    sig = f > s
    scale = None
    if vol_target > 0:
        rv = c.pct_change().rolling(20).std() * np.sqrt(252)
        scale = (vol_target / rv.replace(0, np.nan)).clip(upper=1.0)
    return _long_only(panel, sig, scale)


# ---------------------------------------------------------------- 唐奇安通道
def donchian(panel, entry: int, exit_: int) -> pd.DataFrame:
    """收盘突破 entry 日最高价开仓，跌破 exit 日最低价平仓。"""
    c, h, l = panel.close, panel.high, panel.low
    hi = h.rolling(entry, min_periods=entry).max().shift(1)
    lo = l.rolling(exit_, min_periods=exit_).min().shift(1)
    up = (c > hi).to_numpy()
    dn = (c < lo).to_numpy()
    out = np.zeros_like(up, dtype=float)
    state = 0.0
    for i in range(len(c)):
        if state == 0 and up[i]:
            state = 1.0
        elif state == 1 and dn[i]:
            state = 0.0
        out[i] = state
    return pd.DataFrame(out, index=c.index, columns=c.columns)


# ---------------------------------------------------------------- 时序动量
def ts_momentum(panel, lookback: int, skip: int = 0) -> pd.DataFrame:
    """过去 lookback 日（跳过最近 skip 日）收益为正则持有。"""
    c = panel.close
    past = c.shift(skip + lookback)
    ret = c.shift(skip) / past - 1.0
    return _long_only(panel, ret > 0)


# ---------------------------------------------------------------- 买入持有
def buy_hold(panel) -> pd.DataFrame:
    return pd.DataFrame(1.0, index=panel.close.index, columns=panel.close.columns)


def iter_grid(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


STRATEGIES: dict[str, Strategy] = {
    "ma_cross": Strategy(
        "ma_cross", ma_cross,
        {"fast": [10, 20, 30, 40], "slow": [40, 60, 90, 120]},
        "双均线：快线上穿慢线持有，下穿空仓"),
    "donchian": Strategy(
        "donchian", donchian,
        {"entry": [20, 40, 55, 80], "exit_": [10, 20, 30]},
        "唐奇安通道：突破 N 日高点入场，跌破 M 日低点离场"),
    "ts_momentum": Strategy(
        "ts_momentum", ts_momentum,
        {"lookback": [20, 60, 120, 250], "skip": [0, 5, 20]},
        "时序动量：过去 N 日收益为正则持有"),
}
