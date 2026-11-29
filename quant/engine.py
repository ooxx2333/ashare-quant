# -*- coding: utf-8 -*-
"""A股回测引擎：按日线开盘价成交，建模了这几件会吃掉收益的事。

  * 信号 T 日收盘产生 -> T+1 日开盘成交（不用未来信息）
  * 佣金（万 2.5，最低 5 元）、卖出印花税（万 5）、过户费（十万分之一）
  * 滑点（默认 5bp，买入上浮、卖出下浮）
  * 一手 100 股，按整手取整
  * 一字板（high==low 且偏离前收 >4.5%）视为无法成交
  * 停牌（当日无价）用最近有效价估值，但不参与交易
  * T+1：当日买入的份额当日不可卖
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Costs:
    commission: float = 0.00025      # 佣金 万2.5（ETF 实际常见更低，这里保守取高）
    min_commission: float = 5.0      # 单笔最低 5 元
    stamp_duty: float = 0.0005       # 印花税 万5，仅股票卖出
    transfer_fee: float = 0.00001    # 过户费 十万分之一，仅股票双边
    slippage_bps: float = 5.0        # 滑点 bp
    lot: int = 100                   # 一手股数
    max_participation: float = 0.10  # 单日最多吃掉成交量的 10%

    def buy_cost(self, amount: float, code: str = "") -> float:
        f = max(amount * self.commission, self.min_commission)
        if not is_fund(code):
            f += amount * self.transfer_fee
        return f

    def sell_cost(self, amount: float, code: str = "") -> float:
        f = max(amount * self.commission, self.min_commission)
        if not is_fund(code):
            f += amount * self.stamp_duty + amount * self.transfer_fee
        return f


def is_fund(code: str) -> bool:
    """ETF/LOF：免印花税、免过户费。沪市 5 开头，深市 15/16/18 开头。"""
    c = str(code).zfill(6)
    return c.startswith("5") or c[:2] in ("15", "16", "18")


@dataclass
class Result:
    equity: pd.Series
    positions: pd.DataFrame
    trades: pd.DataFrame
    costs_paid: float


def _floor_lot(x: np.ndarray | float, lot: int) -> np.ndarray | int:
    if isinstance(x, np.ndarray):
        y = np.where(np.isfinite(x) & (x > 0), x, 0.0)
        return (y // lot * lot).astype(int)
    if not np.isfinite(x) or x <= 0:
        return 0
    return int(x // lot) * lot


def run(panel, target: pd.DataFrame, costs: Costs | None = None,
        capital: float = 1_000_000.0) -> Result:
    """target: index=交易日, columns=代码, 值=目标权重(0~1)，剩余为现金。

    信号在 t 日收盘算出，t+1 开盘执行 —— 用 shift(1) 表达。
    """
    costs = costs or Costs()
    cal = panel.close.index
    px_open = panel.open.reindex(cal)
    px_close = panel.close.reindex(cal)
    cols = list(px_open.columns)
    prev_close = px_close.shift(1)

    tw = target.reindex(cal).reindex(columns=cols).shift(1).clip(lower=0.0)
    gross = tw.sum(axis=1)
    tw = tw.div(gross.where(gross > 1.0, 1.0), axis=0).fillna(0.0)

    locked = ((panel.high == panel.low) & panel.high.notna()
              & ((panel.open / prev_close - 1).abs() > 0.045)).reindex(cal).fillna(False)

    O = px_open.to_numpy(float)
    C = px_close.to_numpy(float)
    LK = locked.to_numpy(bool)
    W = tw.to_numpy(float)
    V = panel.volume.reindex(cal).to_numpy(float)

    n_days, n_codes = O.shape
    sh = np.zeros(n_codes)
    cash = float(capital)
    last_px = np.zeros(n_codes)
    eq = np.full(n_days, np.nan)
    pos = np.zeros((n_days, n_codes))
    trades: list[tuple] = []

    for i in range(n_days):
        o, c, w = O[i], C[i], W[i]
        ok_o = np.isfinite(o) & (o > 0)
        mark = np.where(ok_o, o, last_px)

        if (w > 0).any() or (sh > 0).any():
            eq_open = cash + float((sh * mark).sum())
            if eq_open > 0:
                tgt_val = w * eq_open
                cur_val = sh * mark
                # 不能交易：无价 / 一字板 / 无量
                tradable = ok_o & ~LK[i] & (V[i] > 0)

                # --- 先卖 ---
                for j in np.where((tgt_val < cur_val - 1e-9) & tradable & (sh > 0))[0]:
                    price = o[j] * (1 - costs.slippage_bps / 1e4)
                    want = (cur_val[j] - tgt_val[j]) / price
                    qty = min(_floor_lot(want, costs.lot), sh[j])
                    qty = min(qty, _floor_lot(V[i, j] * 100 * costs.max_participation, costs.lot) or qty)
                    if qty <= 0:
                        continue
                    amt = qty * price
                    fee = costs.sell_cost(amt, cols[j])
                    cash += amt - fee
                    sh[j] -= qty
                    trades.append((cal[i], cols[j], "SELL", qty, price, amt, fee))

                # --- 再买（用卖出后的现金重新算一次权益，避免超买）---
                for j in np.where((tgt_val > cur_val + 1e-9) & tradable)[0]:
                    price = o[j] * (1 + costs.slippage_bps / 1e4)
                    eq_now = cash + float((sh * mark).sum())
                    tgt_now = w[j] * eq_now
                    if tgt_now <= sh[j] * price + 1e-9:
                        continue
                    want = (tgt_now - sh[j] * price) / price
                    qty = _floor_lot(want, costs.lot)
                    room = _floor_lot(V[i, j] * 100 * costs.max_participation, costs.lot)
                    if room > 0:
                        qty = min(qty, room)
                    max_qty = _floor_lot(cash / (price * (1 + costs.commission)), costs.lot)
                    qty = min(qty, max_qty)
                    if qty > 0:
                        amt = qty * price
                        fee = costs.buy_cost(amt, cols[j])
                        if amt + fee <= cash + 1e-9:
                            cash -= amt + fee
                            sh[j] += qty
                            trades.append((cal[i], cols[j], "BUY", qty, price, amt, fee))

        ok_c = np.isfinite(c) & (c > 0)
        last_px = np.where(ok_c, c, mark)
        eq[i] = cash + float((sh * last_px).sum())
        pos[i] = sh

    equity = pd.Series(eq, index=cal, name="equity")
    positions = pd.DataFrame(pos, index=cal, columns=cols)
    trades_df = pd.DataFrame(trades, columns=["date", "code", "side", "qty", "price", "amount", "fee"])
    costs_paid = float(trades_df["fee"].sum()) if len(trades_df) else 0.0
    return Result(equity, positions, trades_df, costs_paid)
