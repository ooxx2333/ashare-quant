# -*- coding: utf-8 -*-
"""审计 1：数据质量 / 复权 / 成本口径 / 统计功效。

只读脚本，不修改任何生产代码。输出是审计报告里数字的来源。
用法：python scripts/audit_data.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import data  # noqa: E402

ASSETS = {"510300": "沪深300ETF", "510500": "中证500ETF", "159915": "创业板ETF"}
LIST_DATE = {"510300": "2012-05-28", "510500": "2013-02-06", "159915": "2011-12-09"}


def sep(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def raw_bars(code, fqt):
    """绕过缓存直连（用于对比前复权/不复权），不写盘。"""
    url = (f"{data.KLINE_URL}?secid={data.secid(code)}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2={data._F2}&klt=101&fqt={fqt}&beg=20100101&end=20500101")
    d = data._get_json(url).get("data")
    rows = [k.split(",") for k in d["klines"]]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").astype(float).sort_index()[["open", "high", "low", "close", "volume", "amount"]]


# ---------------------------------------------------------------- 1. 单文件体检
sep("1. 本地缓存文件体检")
cached = {}
for code, label in ASSETS.items():
    p = os.path.join(data.BAR_DIR, f"{code}.csv")
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    cached[code] = df
    gaps = df.index.to_series().diff().dt.days
    r = df["close"].pct_change()
    big = r.abs().sort_values(ascending=False)
    print(f"\n[{code}] {label}")
    print(f"  行数 {len(df)}   区间 {df.index[0].date()} ~ {df.index[-1].date()}"
          f"   上市日 {LIST_DATE[code]}")
    print(f"  日期重复 {int(df.index.duplicated().sum())}   单调递增 {df.index.is_monotonic_increasing}")
    print(f"  NaN: " + " ".join(f"{c}={int(df[c].isna().sum())}" for c in df.columns))
    print(f"  非正价格: {(df[['open','high','low','close']] <= 0).any(axis=1).sum()}"
          f"   成交量为 0: {int((df['volume'] == 0).sum())}")
    print(f"  最大单日涨跌 {big.iloc[0]:+.2%} ({big.index[0].date()})"
          f"   次大 {big.iloc[1]:+.2%} ({big.index[1].date()})")
    print(f"  最长日期缺口 {int(gaps.max())} 天（含长假）"
          f"   >10 天的缺口 {int((gaps > 10).sum())} 次")
    # 成交量单位：amount / (volume * close) 应 ~1（股）或 ~100（手）
    unit = (df["amount"] / (df["volume"] * df["close"])).replace([np.inf, -np.inf], np.nan).median()
    print(f"  amount/(volume*close) 中位数 = {unit:.3f}  ->  volume 单位约为 "
          f"{'手(100股)' if 50 < unit < 200 else '股' if unit < 5 else '未知'}")

# ---------------------------------------------------------------- 2. 交易日历覆盖
sep("2. 交易日历覆盖 / 停牌式缺失")
idx = None
for df in cached.values():
    idx = df.index if idx is None else idx.union(df.index)
print(f"  三只 ETF 的日期并集 {len(idx)} 天，{idx[0].date()} ~ {idx[-1].date()}")
for code, df in cached.items():
    start = max(df.index[0], pd.Timestamp(LIST_DATE[code]))
    uni = idx[(idx >= start) & (idx <= df.index[-1])]
    miss = uni.difference(df.index)
    print(f"  [{code}] 上市后应有 {len(uni)} 天，实际 {len(df[df.index >= start])} 天，"
          f"缺失 {len(miss)} 天 {list(miss[:5].date) if len(miss) else ''}")

# ---------------------------------------------------------------- 3. 复权因子
sep("3. 前复权 vs 不复权（复权因子会不会被未来改写）")
for code in ASSETS:
    adj = cached[code]["close"]
    raw = raw_bars(code, fqt=0)["close"]
    common = adj.index.intersection(raw.index)
    ratio = (adj.loc[common] / raw.loc[common])
    steps = ratio.round(6).diff().abs() > 1e-6
    print(f"  [{code}] 共同交易日 {len(common)}   复权比 起 {ratio.iloc[0]:.4f} -> 末 {ratio.iloc[-1]:.4f}")
    print(f"        比值发生跳变 {int(steps.sum())} 次（=历史发生过的分红/拆分档数）；"
          f"最近一次 {ratio[steps].index[-1].date() if steps.any() else '无'}")
    # 同一份原始数据在新分红后会被重算 -> 用最后一天比值说明“只对最新价成立”
    print(f"        含义：除最后一日外，{code} 的历史价格都被缩放了 "
          f"{(1 - ratio.iloc[0]):.1%}，且每次新分红会再改写一次")

# ---------------------------------------------------------------- 4. 相关性 / 独立性
sep("4. 三只 ETF 的相关性（决定“3 个标的”到底等于多少个独立样本）")
rets = pd.DataFrame({c: cached[c]["close"].pct_change() for c in ASSETS}).dropna()
print(rets.corr().round(3).to_string())
print(f"  平均两两相关 {rets.corr().values[np.triu_indices(3, 1)].mean():.3f}")

# ---------------------------------------------------------------- 5. 成本口径
sep("5. 成本口径：5 万资金下最低佣金到底吃掉多少")
comm, mini, slip = 0.00025, 5.0, 5 / 1e4
for notional in (16_667, 25_000, 50_000, 100_000, 1_000_000):
    c = max(notional * comm, mini)
    print(f"  单笔 {notional:>9,} 元：佣金 {c:>7.2f} 元 = {c / notional * 1e4:>5.2f}‱"
          f"（名义 {comm*1e4:.2f}‱）  单边总成本 {(c / notional + slip) * 1e4:>5.2f}‱"
          f"  往返 {(2 * c / notional + 2 * slip) * 1e4:>5.2f}‱")
print("  注：5 万资金若分 3 只 ETF，单只约 1.67 万 -> 佣金实际费率 3.0‱，是名义值的 1.2 倍")

# ---------------------------------------------------------------- 6. 统计功效
sep("6. 统计功效：11 年样本外能分辨多小的夏普")
for sr in (-0.05, 0.0, 0.19, 0.35, 0.50):
    se = np.sqrt((1 + sr ** 2 / 2) / 11)
    print(f"  真实年化夏普 {sr:+.2f} -> 11 年后观测值的标准误 {se:.2f}，"
          f"95% 区间宽 ±{1.96 * se:.2f}")
print("  结论：样本外 11 年、3 只高度相关的标的，SE≈0.30。")
print("        观测到 0.19 与 0 在统计上无法区分；要分辨 0.1 的差异需要 ~100 年。")

# ---------------------------------------------------------------- 7. 无风险利率
sep("7. 夏普口径：rf=0 的高估")
for sr, vol in ((0.19, 0.25), (0.70, 0.22), (0.37, 0.27)):
    rf = 0.02
    print(f"  波动 {vol:.0%}、rf=0 时夏普 {sr:.2f} -> 扣 rf=2% 后 {(sr * vol - rf) / vol:.2f}")
