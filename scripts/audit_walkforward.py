# -*- coding: utf-8 -*-
"""审计 3：滚动样本外的方法学。

查三件事：
  1. 「每年只用前 3 年挑参数」这句话是不是真的（预热期被算进挑参数的有效期了吗）
  2. 选出来的参数在相邻年份之间跳不跳（参数稳定性）
  3. 逐年收益率的定义有没有错位一天

只读脚本，不改生产代码。
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import data, metrics, strategies, walkforward  # noqa: E402
from quant.engine import Costs  # noqa: E402


def sep(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


costs = Costs()
capital = 1_000_000
panel = data.load_panel(["510300"], beg="20130101")
strat = strategies.STRATEGIES["ma_cross"]

# ---------------------------------------------------------------- 1. 训练窗口
sep("1. 「前 3 年挑参数」实际用掉多少年")
years = sorted(set(panel.close.index.year))
rows = []
for y in years:
    train = [yy for yy in years if y - 3 <= yy < y]
    if len(train) < 2:
        continue
    tr_start = pd.Timestamp(f"{train[0]}-01-01")
    tr_end = pd.Timestamp(f"{y-1}-12-31")
    if (panel.close.index < tr_start).sum() < 250:
        continue
    warm = tr_start - pd.Timedelta(days=560)
    pan_tr = walkforward._slice_panel(panel, warm, tr_end)
    params, is_metric, tbl = walkforward.optimize(pan_tr, strat, costs, capital)
    res = walkforward.backtest(pan_tr, strat.fn, params, costs, capital)
    eq_all = res.equity.dropna()
    eq_tr = eq_all.loc[tr_start:tr_end].dropna()
    m_all = metrics.perf(eq_all / eq_all.iloc[0])
    m_tr = metrics.perf(eq_tr / eq_tr.iloc[0])
    rows.append({
        "测试年": y, "参数": f"{params['fast']}/{params['slow']}",
        "参与挑参数的起点": eq_all.index[0].date(),
        "名义训练起点": tr_start.date(),
        "多用了天数": int((eq_all.index < tr_start).sum()),
        "夏普(含预热)": round(is_metric, 3),
        "夏普(只算3年)": round(m_tr["夏普"], 3),
    })
tbl = pd.DataFrame(rows)
print(tbl.to_string(index=False))
d = (tbl["夏普(含预热)"] - tbl["夏普(只算3年)"]).abs()
print(f"\n  名义 3 年 vs 实际（3 年 + 约 1.5 年预热）挑参数：夏普差 中位 {d.median():.3f}、最大 {d.max():.3f}")
print(f"  平均多用了 {tbl['多用了天数'].mean():.0f} 个交易日来做参数选择"
      f"（名义窗口的 {tbl['多用了天数'].mean()/756:.0%}）")

# ---------------------------------------------------------------- 2. 参数稳定性
sep("2. 参数稳定性：相邻年份选出来的参数跳不跳")
chg = 0
for i in range(1, len(tbl)):
    a, b = tbl.loc[i-1, "参数"], tbl.loc[i, "参数"]
    chg += a != b
print(f"  相邻折之间参数保持不变 {len(tbl)-1-chg}/{len(tbl)-1} 次，改变 {chg} 次"
      f"（跳变率 {chg/max(len(tbl)-1,1):.0%}）")
print("  参数在折间反复跳变，本身就说明「哪个参数好」是噪声，不是规律。")

# ---------------------------------------------------------------- 3. 逐年收益定义
sep("3. 逐年收益率：metrics.yearly 少算了每年第一天的涨跌")
wf = walkforward.walk_forward(panel, strat, costs, capital)
oos = wf["oos_equity"]
a = metrics.yearly(oos)
r = oos.pct_change().dropna()                       # 每年的第一天在这里面
b = r.groupby(r.index.year).apply(lambda x: float((1 + x).prod() - 1))
cmp = pd.DataFrame({"metrics.yearly": a["return"], "按日收益连乘": b})
cmp["差值"] = cmp["按日收益连乘"] - cmp["metrics.yearly"]
print(cmp.round(4).to_string())
print(f"  平均低估 {cmp['差值'].mean():+.4f}，绝对值最大 {cmp['差值'].abs().max():.4f}"
      f"（= 每个年度第一个交易日的涨跌被排除，而那天恰好常是跳空日）")

# ---------------------------------------------------------------- 4. 折数与网格
sep("4. 搜索空间与多重检验面")
n_oos = len(wf["folds"])
n_grid = len(strategies.iter_grid(strat.grid))
print(f"  样本外折数 {n_oos}，网格组合 {n_grid}，"
      f"同一份数据上做了 {n_oos}×{n_grid} = {n_oos*n_grid} 次参数选择")
print(f"  三只 ETF × 三个策略 => 总共 {3*3} 条「样本外」曲线，再从中挑最好的那条，"
      f"等于又加了一层事后选择")
print(f"  OOS 区间 {oos.index[0].date()} ~ {oos.index[-1].date()}，"
      f"{len(oos)/252:.1f} 年，{len(oos)} 个交易日")
