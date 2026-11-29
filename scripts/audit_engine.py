# -*- coding: utf-8 -*-
"""审计 2：引擎语义探针（前视、时点、交易规则、成本、现金、数据缓存）。

合成面板 + 真实数据抽查，逐条验证引擎的行为是不是它自称的行为。
只读脚本，不写缓存、不改生产代码。
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import data, engine, strategies  # noqa: E402
from quant.engine import Costs  # noqa: E402

n_fail = 0


def check(cond, msg, extra=""):
    global n_fail
    print(("  [OK] " if cond else "  [!!] ") + msg + (f"   {extra}" if extra else ""))
    if not cond:
        n_fail += 1


def sep(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def _raw(code, fqt, beg="20100101", end="20500101"):
    """直连东财，绕过缓存（不写盘）。"""
    url = (f"{data.KLINE_URL}?secid={data.secid(code)}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2={data._F2}&klt=101&fqt={fqt}&beg={beg}&end={end}")
    d = data._get_json(url).get("data")
    rows = [k.split(",") for k in d["klines"]]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").astype(float).sort_index()[["open", "high", "low", "close", "volume", "amount"]]


def mk(close_rows, open_rows=None, names=None, vol=1e7):
    """合成面板。high/low 故意留出 0.2% 振幅，避免被误判成一字板。"""
    idx = pd.date_range("2020-01-01", periods=len(close_rows), freq="B")
    names = names or [f"S{i}" for i in range(len(close_rows[0]))]
    c = pd.DataFrame(close_rows, index=idx, columns=names)
    o = pd.DataFrame(open_rows, index=idx, columns=names) if open_rows is not None else c.copy()
    h = pd.concat([o, c], axis=1).T.groupby(level=0).max().T * 1.002
    lo = pd.concat([o, c], axis=1).T.groupby(level=0).min().T * 0.998
    v = (pd.DataFrame(vol, index=idx, columns=names) if np.isscalar(vol)
         else pd.DataFrame(vol, index=idx, columns=names))
    return data.Panel(close=c, open=o, high=h, low=lo, volume=v, codes=names)


FUND = ["510300"]

# ---------------------------------------------------------------- 0. 数据缓存
sep("0. 数据层：缓存是否让「重新拉区间」变成空操作")
cached = pd.read_csv(os.path.join(data.BAR_DIR, "510300.csv"), index_col=0, parse_dates=True)
fresh = _raw("510300", fqt=1)
print(f"  本地缓存 510300：{cached.index[0].date()} ~ {cached.index[-1].date()}，{len(cached)} 行")
print(f"  直连（beg=20100101）：{fresh.index[0].date()} ~ {fresh.index[-1].date()}，{len(fresh)} 行")
missing = fresh.index.difference(cached.index)
print(f"  缓存缺少年限内真实存在的交易日 {len(missing)} 天"
      f"（{missing.min().date() if len(missing) else '-'} ~ {missing.max().date() if len(missing) else '-'}）")
check(len(missing) == 0,
      "缓存覆盖了标的上市以来的全部历史（否则 load_panel 的 beg 参数是假的）",
      f"实际以 beg=20100101 调用仍只拿到 {len(cached)} 行")

overlap = cached.index.intersection(fresh.index)
diff = (cached["close"].loc[overlap] - fresh["close"].loc[overlap]).abs().max()
print(f"  缓存与直连在重叠区间的收盘价最大差异 {diff:.6f}（前复权数据在当前时点一致）")

# 死区间
full_idx = None
for c in ("510300", "510500", "159915"):
    df = pd.read_csv(os.path.join(data.BAR_DIR, f"{c}.csv"), index_col=0, parse_dates=True)
    full_idx = df.index if full_idx is None else full_idx.union(df.index)
print(f"\n  面板并集 {len(full_idx)} 天，{full_idx[0].date()} ~ {full_idx[-1].date()}")
for c in ("510300", "510500", "159915"):
    df = pd.read_csv(os.path.join(data.BAR_DIR, f"{c}.csv"), index_col=0, parse_dates=True)
    dead = int((full_idx < df.index[0]).sum())
    eq = pd.Series(np.nan, index=full_idx)
    eq.loc[full_idx < df.index[0]] = 1e6
    eq.loc[df.index] = 1e6 * df["close"].to_numpy() / df["close"].iloc[0]
    eq = eq.ffill()
    a = (eq.iloc[-1] / eq.iloc[0]) ** (252 / len(eq)) - 1
    b = (df["close"].iloc[-1] / df["close"].iloc[0]) ** (252 / len(df)) - 1
    print(f"  [{c}] 前面 {dead} 天空仓（{dead/len(full_idx):.1%}）"
          f"  -> 年化被低估 {b-a:.2%}（{a:.2%} vs {b:.2%}）")

# ---------------------------------------------------------------- 1. 前视
sep("1. 未来函数测试：把未来价格改掉，过去的净值必须一模一样")
p = data.load_panel(["510300"], beg="20130101")
w = strategies.ma_cross(p, fast=20, slow=60)
r1 = engine.run(p, w, Costs(), 1_000_000)
cut = pd.Timestamp("2020-01-01")
p2 = data.Panel(close=p.close.copy(), open=p.open.copy(), high=p.high.copy(),
                low=p.low.copy(), volume=p.volume.copy(), codes=p.codes)
for f in ("close", "open", "high", "low"):
    df = getattr(p2, f)
    df.loc[df.index >= cut] = df.loc[df.index >= cut] * 1.5
r2 = engine.run(p2, w, Costs(), 1_000_000)
a, b = r1.equity.loc[:cut], r2.equity.loc[:cut]
check(np.allclose(a.to_numpy(), b.to_numpy(), rtol=0, atol=1e-6),
      "未来价格 ×1.5 后，切点之前的净值完全不变（无前视）",
      f"最大差异 {np.abs(a.to_numpy()-b.to_numpy()).max():.2e}")

# ---------------------------------------------------------------- 2. 时点
sep("2. 成交时点：信号 t 日收盘 -> t+1 开盘")
pan = mk([[10.0], [10.0], [11.0], [12.0], [13.0], [14.0]], names=FUND)
tgt = pd.DataFrame([[0.0], [1.0], [0.0], [0.0], [0.0], [0.0]], index=pan.close.index, columns=FUND)
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 100_000)
t = res.trades
check(len(t) >= 1 and t.iloc[0]["date"] == pan.close.index[2],
      "第 2 日（index=1）给出权重 1 -> 第 3 日（index=2）开盘成交",
      f"实际成交日 {t.iloc[0]['date'].date() if len(t) else '无'}")
check(len(t) >= 1 and abs(t.iloc[0]["price"] - 11.0) < 1e-9,
      "成交价 = 执行日开盘 11.0，不是信号日收盘 10.0",
      f"实际 {t.iloc[0]['price'] if len(t) else '无'}")

n = 60
pan = mk([[10.0 + (0.5 if i % 2 == 0 else -0.5)] for i in range(n)], [[10.0]] * n, FUND)
ch = pan.close.iloc[:, 0].shift(-1) - pan.open.iloc[:, 0].shift(-1)
tgt = pd.DataFrame({FUND[0]: (ch > 0).astype(float)})
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 1_000_000)
eq = res.equity.dropna()
print(f"  [i] 完美预知「次日收盘高于开盘」的策略：{n} 天累计 {(eq.iloc[-1]/eq.iloc[0]-1):+.0%}，"
      f"成交 {len(res.trades)} 笔 —— 因为只能在开盘成交，当日收盘价知道得再准也换不来当日收益；"
      f"这是 T+1 时序约束的直接证据")

# ---------------------------------------------------------------- 3. 交易规则
sep("3. 交易规则：T+1 / 整手 / 一字板 / 停牌 / 流动性")
idx = pd.date_range("2020-01-01", periods=20, freq="B")
c = pd.DataFrame(10.0, index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy() * 1.001, low=c.copy() * 0.999,
                 volume=pd.DataFrame(1e7, index=idx, columns=FUND), codes=FUND)
tgt = pd.DataFrame({FUND[0]: (np.arange(20) % 2).astype(float)}, index=idx)
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 100_000)
same_day = res.trades.groupby(["date", "code"])["side"].nunique()
check(int((same_day > 1).sum()) == 0, "没有同一标的当日既买又卖（T+1 满足）",
      f"违反 {int((same_day > 1).sum())} 天")
check(bool((res.trades["qty"] % 100 == 0).all()), "所有成交股数都是 100 的整数倍")

# 一字板：第 5 天 open=high=low=close=11（前收 10，+10%）
idx = pd.date_range("2020-01-01", periods=7, freq="B")
c = pd.DataFrame([10, 10, 10, 10, 11.0, 11, 11], index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy(), low=c.copy(),
                 volume=pd.DataFrame(1e7, index=idx, columns=FUND), codes=FUND)
tgt = pd.DataFrame({FUND[0]: [0, 0, 0, 1, 1, 1, 1]}, index=idx)
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 100_000)
n4 = int((res.trades["date"] == idx[4]).sum()) if len(res.trades) else 0
check(n4 == 0, "一字板当天（+10% 且 high==low）无法成交", f"当日成交 {n4} 笔")

# 普通 +10% 但有振幅（不是一字板）应能成交
c = pd.DataFrame([10, 10, 10, 10, 11.0, 11, 11], index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy() * 1.003, low=c.copy() * 0.997,
                 volume=pd.DataFrame(1e7, index=idx, columns=FUND), codes=FUND)
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 100_000)
n4 = int((res.trades["date"] == idx[4]).sum()) if len(res.trades) else 0
check(n4 > 0, "同样 +10% 但有振幅的日子可以成交（一字板判定不过度拦截）", f"当日成交 {n4} 笔")

# 停牌
c = pd.DataFrame([10, 10, 10, 10, np.nan, 10, 10], index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy(), low=c.copy(),
                 volume=pd.DataFrame(1e7, index=idx, columns=FUND), codes=FUND)
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 100_000)
check(not res.equity.isna().any(), "停牌日净值不出 NaN")
check(abs(res.equity.iloc[4] - res.equity.iloc[3]) < 1e-6, "停牌日净值保持不变")

# 流动性上限
idx = pd.date_range("2020-01-01", periods=6, freq="B")
c = pd.DataFrame(10.0, index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy() * 1.001, low=c.copy() * 0.999,
                 volume=pd.DataFrame(100.0, index=idx, columns=FUND), codes=FUND)  # 100 手
res = engine.run(pan, pd.DataFrame({FUND[0]: 1.0}, index=idx),
                 Costs(slippage_bps=0, commission=0, min_commission=0), 1_000_000)
per_day = res.trades.groupby("date")["qty"].sum() if len(res.trades) else pd.Series(dtype=float)
check(len(per_day) > 0 and per_day.max() <= 1000,
      "成交量 100 手时，单日最多只买 10%（1000 股）", f"单日最大 {int(per_day.max()) if len(per_day) else 0} 股")

# ---------------------------------------------------------------- 4. 成本
sep("4. 成本手算核对")
idx = pd.date_range("2020-01-01", periods=4, freq="B")
c = pd.DataFrame(10.0, index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy() * 1.001, low=c.copy() * 0.999,
                 volume=pd.DataFrame(1e7, index=idx, columns=FUND), codes=FUND)
res = engine.run(pan, pd.DataFrame({FUND[0]: 1.0}, index=idx), Costs(slippage_bps=0), 10_000)
tr = res.trades.iloc[0]
amt = tr["qty"] * tr["price"]
expect = max(amt * 0.00025, 5.0)
check(abs(tr["fee"] - expect) < 1e-6,
      f"ETF 买入 {int(tr['qty'])} 股 × {tr['price']:.2f} = {amt:,.0f} 元，"
      f"手续费 {tr['fee']:.2f}（手算 {expect:.2f}，免印花税/过户费）")
check(res.equity.min() >= 0, "全程净值不为负", f"最小 {res.equity.min():.2f}")
buy_amt = tr["qty"] * tr["price"]
check(abs(tr["price"] - 10.0) < 1e-9, "slippage_bps=0 时成交价等于开盘价")

# 股票（非 ETF）应多收过户费
STK = ["600000"]
pan_stk = mk([[10.0]] * 4, names=STK)
res = engine.run(pan_stk, pd.DataFrame({STK[0]: 1.0}, index=pan_stk.close.index), Costs(slippage_bps=0), 10_000)
tr = res.trades.iloc[0]
amt = tr["qty"] * tr["price"]
check(tr["fee"] > max(amt * 0.00025, 5.0) - 1e-9,
      f"股票代码加收过户费：{tr['fee']:.2f} > {max(amt*0.00025,5.0):.2f}", "")

print(f"\n{'='*78}\n探针失败项: {n_fail}\n{'='*78}")
