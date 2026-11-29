# -*- coding: utf-8 -*-
"""P0-2 验收：基准与策略是否真的同窗口 / 同资金 / 同成本 / 同数据版本。

跑法：python scripts/verify_p0_compare.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import compare, data, metrics, strategies, walkforward  # noqa: E402
from quant.engine import Costs  # noqa: E402

OK, FAIL = [], []


def check(cond, name, detail=""):
    (OK if cond else FAIL).append(name)
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


COSTS = Costs()
CAP = 500_000.0        # 故意用非 100 万，确认资金是同一个数
CODE = "510300"

print("=" * 78 + "\nP0-2 统一比较口径\n" + "=" * 78)
panel = data.load_panel([CODE], beg="20100101")
sub = compare.single(panel, CODE)
strat = strategies.STRATEGIES["ma_cross"]
wf = walkforward.walk_forward(sub, strat, COSTS, capital=CAP)
oos = wf["oos_equity"]
print(f"  数据版本 {panel.version}，标的存续 {sub.close.index[0].date()} ~ {sub.close.index[-1].date()}")
print(f"  策略样本外 {oos.index[0].date()} ~ {oos.index[-1].date()}，{len(oos)} 个交易日")

c = compare.compare(panel, CODE, "双均线", oos, COSTS, capital=CAP)

check(list(c.eq_bench.index) == list(oos.index), "基准与策略的有效交易日完全相同",
      f"基准 {len(c.eq_bench)} 天 / 策略 {len(oos)} 天")
check(c.eq_bench.index[0] == oos.index[0] and c.eq_bench.index[-1] == oos.index[-1],
      "基准与策略起止日期相同", f"{c.window[0].date()} ~ {c.window[1].date()}")
check(c.capital == CAP, "初始资金相同", f"{c.capital:,.0f}")
check(c.data_version == str(panel.version), "数据版本相同", c.data_version)

m_strat = metrics.summarize(oos)
check(abs(m_strat["年化收益"] - c.strat["年化收益"]) < 1e-12,
      "策略指标与 compare() 里的一致", f"{c.strat['年化收益']:.4%}")

# 基准确实用了同一套成本：对比「零成本」重跑
zero = Costs(commission=0.0, min_commission=0.0, stamp_duty=0.0,
             transfer_fee=0.0, slippage_bps=0.0)
c_free = compare.compare(panel, CODE, "双均线", oos, zero, capital=CAP)
check(c_free.bench_window["年化收益"] > c.bench_window["年化收益"],
      "基准确实被收了成本（零成本重跑更高）",
      f"{c_free.bench_window['年化收益']:.2%} vs {c.bench_window['年化收益']:.2%}")

# 全样本基准 vs 同窗口基准：这就是审计 S1 的差
gap = c.bench_full["年化收益"] - c.bench_window["年化收益"]
check(abs(gap) > 0.005, "全样本基准与同窗口基准存在系统性差异（必须并列展示）",
      f"全样本 {c.bench_full['年化收益']:.2%} vs 同窗口 {c.bench_window['年化收益']:.2%}  差 {gap*100:+.2f}pp")
check(c.bench_full["交易日数"] > c.bench_window["交易日数"],
      "全样本基准的交易日数更多（含策略窗口之前的区间）",
      f"{c.bench_full['交易日数']} vs {c.bench_window['交易日数']}")

# 基准是买入持有：末日仓位应满仓，净值不应为负、不应有 NaN
check(bool(c.eq_bench.notna().all()), "基准净值无缺失")
check(float(c.eq_bench.iloc[0]) > 0, "基准净值从正数开始")
# 第一天权重被 shift(1)，所以第一期基本不动（只差第一天的价格波动后仍等于资金）
ret0 = float(c.eq_bench.pct_change().abs().max())
check(ret0 < 0.20, "基准日收益没有异常跳变", f"max |日收益| {ret0:.2%}")

row = c.as_row("沪深300ETF")
print("\n  对比行：")
for k, v in row.items():
    print(f"    {k}: {v}")
check(row["超额年化"] is not None and abs(row["超额年化"] - (row["样本外年化"] - row["同窗口基准年化"])) < 1e-12,
      "「超额年化」= 策略年化 − 同窗口基准年化")

# 多策略汇总表
cmps = [compare.compare(panel, CODE, d, oos, COSTS, capital=CAP)
        for d in ("双均线", "唐奇安通道")]
tbl = compare.compare_table(cmps, {"510300": "沪深300ETF"})
check(len(tbl) == 2 and "超额年化" in tbl.columns, "compare_table 能汇总多策略",
      f"{list(tbl.columns)[:4]}…")

print("\n" + "=" * 78 + f"\n通过 {len(OK)} 项，失败 {len(FAIL)} 项")
for f in FAIL:
    print("  FAILED:", f)
sys.exit(1 if FAIL else 0)
