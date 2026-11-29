# -*- coding: utf-8 -*-
"""冒烟测试：取一只 ETF，跑一个策略，看引擎是否讲道理。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant import data, engine, metrics, strategies

t0 = time.time()
pan = data.load_panel(["510300"], beg="20130101")
print("取数", pan.close.shape, pan.close.index[0].date(), pan.close.index[-1].date(),
      f"{time.time()-t0:.1f}s")

c = pan.close["510300"]
print("首末收盘", float(c.iloc[0]), float(c.iloc[-1]), "NaN", int(c.isna().sum()))

bh = engine.run(pan, strategies.buy_hold(pan), capital=1e6)
m = metrics.summarize(bh.equity, bh.trades)
print("买入持有", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})

for name, strat in strategies.STRATEGIES.items():
    p = {k: v[0] for k, v in strat.grid.items()}
    if name == "ma_cross":
        p = {"fast": 20, "slow": 60}
    t1 = time.time()
    w = strat.fn(pan, **p)
    res = engine.run(pan, w, capital=1e6)
    mm = metrics.summarize(res.equity, res.trades)
    print(f"{name} {p} 耗时{time.time()-t1:.2f}s",
          {k: (round(v, 3) if isinstance(v, float) else v) for k, v in mm.items() if k in
           ("累计收益", "年化收益", "夏普", "最大回撤", "年化换手", "交易笔数", "总费用")})
    print("  年期收益:", {int(y): round(r, 3) for y, r in metrics.yearly(res.equity)["return"].items()})

print(f"总耗时 {time.time()-t0:.1f}s")
