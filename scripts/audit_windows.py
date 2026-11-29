# -*- coding: utf-8 -*-
"""只读审计：把报告里几组「起点/基准年化」逐一对上号。

回答三个问题：
  1. 每只 ETF 自己有多少历史？多标的面板（日历）从哪天开始？
  2. 同一只 ETF 的买入持有，在「全样本 / 2016 起 / 2017 起」「100 万 / 50 万」下各是多少？
  3. 滚动样本外到底从哪年开始，取决于面板日历还是取决于该 ETF 自己的第一个交易日？

跑法：python scripts/audit_windows.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import compare, data, metrics, strategies, walkforward  # noqa: E402
from quant.engine import Costs  # noqa: E402

COSTS = Costs()
ASSETS = [("510300", "沪深300ETF"), ("510500", "中证500ETF"), ("159915", "创业板ETF")]
STRAT = strategies.STRATEGIES["ma_cross"]


def bh(sub, start=None, capital=1_000_000.0):
    p = compare.trim(sub, start, sub.close.index[-1]) if start else sub
    r = compare.buy_hold(p, COSTS, capital=capital)
    m = metrics.summarize(r.equity, r.trades)
    return m, p


def fmt(m):
    return f"{m['年化收益']:+.2%} / 夏普 {m['夏普']:.2f} / 回撤 {m['最大回撤']:.1%} / {m['交易日数']} 天"


def main():
    panel = data.load_panel([c for c, _ in ASSETS], beg="20100101")
    cal = panel.close.index
    print(f"数据版本 {panel.version}")
    print(f"多标的面板日历：{cal[0].date()} ~ {cal[-1].date()}，{len(cal)} 个交易日\n")

    rows = []
    for code, label in ASSETS:
        sub = compare.single(panel, code)
        s = sub.close[code].dropna()
        own_start, own_end = s.index[0], s.index[-1]
        own = compare.trim(sub, own_start, own_end)

        m_full, p_full = bh(own, capital=1_000_000.0)
        m_2016, _ = bh(own, "2016-01-04", 1_000_000.0)
        m_2017a, _ = bh(own, "2017-01-03", 1_000_000.0)
        m_2017b, _ = bh(own, "2017-01-03", 500_000.0)

        wf_own = walkforward.walk_forward(own, STRAT, COSTS, capital=1_000_000.0)
        wf_cal = walkforward.walk_forward(sub, STRAT, COSTS, capital=1_000_000.0)
        o, c = wf_own["oos_equity"], wf_cal["oos_equity"]

        print(f"== {label} {code} ==")
        print(f"  自身历史      {own_start.date()} ~ {own_end.date()}（{len(s)} 天）")
        print(f"  面板日历打头  {max(cal[0], own_start).date()} 之前有 {(cal < own_start).sum()} 个空行")
        print(f"  买入持有·全样本(自身) {fmt(m_full)}")
        print(f"  买入持有·2016 起      {fmt(m_2016)}")
        print(f"  买入持有·2017 起 100万 {fmt(m_2017a)}")
        print(f"  买入持有·2017 起 50 万 {fmt(m_2017b)}")
        print(f"  样本外·自身面板  {o.index[0].date()} ~ {o.index[-1].date()}（{len(o)} 天）")
        print(f"  样本外·面板日历  {c.index[0].date()} ~ {c.index[-1].date()}（{len(c)} 天）")
        if len(o) and len(c):
            mw = metrics.summarize(o * 1e6, wf_own["trades"])
            mf = metrics.summarize(c * 1e6, wf_cal["trades"])
            print(f"  策略年化：自身面板 {mw['年化收益']:+.2%} / 面板日历 {mf['年化收益']:+.2%}")
        print()

        rows.append({
            "标的": f"{label} {code}",
            "自身首日": own_start.date(), "自身末日": own_end.date(), "自身天数": len(s),
            "面板日历首日": cal[0].date(), "面板天数": len(cal),
            "持有·全样本": round(float(m_full["年化收益"]), 4),
            "持有·2016起": round(float(m_2016["年化收益"]), 4),
            "持有·2017起100万": round(float(m_2017a["年化收益"]), 4),
            "持有·2017起50万": round(float(m_2017b["年化收益"]), 4),
            "OOS·自身": f"{o.index[0].date()} ~ {o.index[-1].date()}",
            "OOS·自身天数": len(o),
            "OOS·面板": f"{c.index[0].date()} ~ {c.index[-1].date()}",
            "OOS·面板天数": len(c),
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
