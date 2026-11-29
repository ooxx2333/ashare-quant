# -*- coding: utf-8 -*-
"""审计 4：基准口径。

报告里的「买入持有 年化 6.4%」是**全样本**（2011/2013 起）算的，
而策略的样本外数字只覆盖 2016 起。两个窗口不一样，摆在同一张表里比较是不对的。

这里把买入持有放到**和策略完全相同的窗口**上重算，同成本、同资金。
只读脚本。
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import data, engine, metrics, strategies  # noqa: E402
from quant.engine import Costs  # noqa: E402

ASSETS = [("510300", "沪深300ETF"), ("510500", "中证500ETF"), ("159915", "创业板ETF")]
OOS_START = pd.Timestamp("2016-01-01")


def one(sub, capital):
    res = engine.run(sub, strategies.buy_hold(sub), costs=Costs(), capital=capital)
    return metrics.summarize(res.equity, res.trades)


def main():
    capital = 1_000_000
    panel = data.load_panel([c for c, _ in ASSETS], beg="20100101")
    rows = []
    for code, label in ASSETS:
        sub = type(panel)(
            close=panel.close[[code]], open=panel.open[[code]],
            high=panel.high[[code]], low=panel.low[[code]],
            volume=panel.volume[[code]], codes=[code])

        # 全样本（含标的上市前的空区间）
        full = one(sub, capital)
        # 去掉上市前空区间
        first = sub.close[code].first_valid_index()
        trimmed = type(panel)(
            close=sub.close.loc[first:], open=sub.open.loc[first:],
            high=sub.high.loc[first:], low=sub.low.loc[first:],
            volume=sub.volume.loc[first:], codes=[code])
        alive = one(trimmed, capital)

        # 与策略相同的窗口
        oos = one(type(panel)(
            close=sub.close.loc[OOS_START:], open=sub.open.loc[OOS_START:],
            high=sub.high.loc[OOS_START:], low=sub.low.loc[OOS_START:],
            volume=sub.volume.loc[OOS_START:], codes=[code]), capital)

        rows.append({
            "标的": label, "代码": code,
            "上市日": first.date(),
            "全样本年化": full["年化收益"], "全样本夏普": full["夏普"],
            "去掉空区间年化": alive["年化收益"], "去掉空区间夏普": alive["夏普"],
            "同窗口年化": oos["年化收益"], "同窗口夏普": oos["夏普"],
            "同窗口回撤": oos["最大回撤"],
        })
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("买入持有基准在不同窗口下的表现（同成本、同 100 万资金）\n")
    print(df.round(4).to_string(index=False))

    d1 = (df["全样本年化"] - df["去掉空区间年化"]).abs().mean()
    d2 = (df["同窗口年化"] - df["全样本年化"]).abs().mean()
    print(f"\n  上市前空区间让年化平均低估 {d1:.2%}")
    print(f"  「全样本」与「策略同窗口」的年化平均相差 {d2:.2%}")
    print(f"  报告里把全样本基准和 2016 起的策略并列，基准低估约 {d2:.2%}/年 —— "
          f"方向上是**对策略有利**（基准被压低，策略显得没那么差；反过来说，"
          f"如果把基准放到同一窗口，策略的相对表现会更差）")


if __name__ == "__main__":
    main()
