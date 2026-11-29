# -*- coding: utf-8 -*-
"""东财行情客户端 —— 只依赖标准库 + pandas，不装 akshare 那种全家桶。

提供三样东西：
  1. fetch_bars     单标的日线（前复权），带本地 CSV 缓存
  2. fetch_universe 全A 快照（代码/名称/市值/上市日/行业）
  3. load_panel     把一堆标的拼成对齐的面板（open/high/low/close/volume）
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
CLIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"

# klt=101 日线；fqt=1 前复权；fqt=0 不复权
_F2 = "f51,f52,f53,f54,f55,f56,f57"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAR_DIR = os.path.join(ROOT, "data", "bars")
os.makedirs(BAR_DIR, exist_ok=True)


def _get_json(url: str, timeout: int = 25, retries: int = 4) -> dict:
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:  # 代理抖动/限流，退避重试
            last = exc
            time.sleep(1.2 * (i + 1))
    raise RuntimeError(f"请求失败 {url} :: {last}")


def secid(code: str, market: int | None = None) -> str:
    """6 位代码 -> 东财 secid。market: 1=沪 0=深（股票列表里直接给了）。"""
    code = str(code).zfill(6)
    if market in (0, 1):
        return f"{market}.{code}"
    if code.startswith(("5", "6", "9")):
        return f"1.{code}"
    return f"0.{code}"


def fetch_bars(code: str, beg: str = "20100101", end: str = "20500101",
               fqt: int = 1, sid: str | None = None, refresh: bool = False) -> pd.DataFrame:
    """日线。返回 index=date 的 DataFrame[open, high, low, close, volume, amount]。"""
    path = os.path.join(BAR_DIR, f"{code}.csv")
    if os.path.exists(path) and not refresh:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df

    url = (f"{KLINE_URL}?secid={sid or secid(code)}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2={_F2}&klt=101&fqt={fqt}&beg={beg}&end={end}")
    data = _get_json(url).get("data")
    if not data or not data.get("klines"):
        raise RuntimeError(f"{code} 没取到 K 线（代码或网络有问题）")

    rows = [k.split(",") for k in data["klines"]]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").astype(float)
    df.index.name = "date"
    df = df[["open", "high", "low", "close", "volume", "amount"]].sort_index()
    df.to_csv(path, encoding="utf-8")
    return df


def fetch_universe(page_size: int = 100, max_pages: int = 60) -> pd.DataFrame:
    """全A 快照（当前时点）。注意：这是"今天"的名单，用它回测会有幸存者偏差。"""
    out, page = [], 1
    while page <= max_pages:
        url = (f"{CLIST_URL}?pn={page}&pz={page_size}&po=1&np=1&fltt=2&invt=2&fid=f20"
               f"&fs=m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23"
               f"&fields=f12,f13,f14,f20,f21,f26,f100")
        d = _get_json(url).get("data") or {}
        diff = d.get("diff") or []
        if not diff:
            break
        out.extend(diff)
        if len(out) >= d.get("total", 0):
            break
        page += 1
        time.sleep(0.25)
    df = pd.DataFrame(out).rename(columns={
        "f12": "code", "f13": "market", "f14": "name", "f20": "mktcap",
        "f21": "float_mktcap", "f26": "list_date", "f100": "industry"})
    df["list_date"] = pd.to_datetime(df["list_date"], format="%Y%m%d", errors="coerce")
    df = df.sort_values("mktcap", ascending=False).reset_index(drop=True)
    return df


@dataclass
class Panel:
    """多标的对齐面板。所有字段都是 index=交易日, columns=代码。"""
    close: pd.DataFrame
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame
    codes: list = field(default_factory=list)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    def returns(self) -> pd.DataFrame:
        return self.close.pct_change()


def load_panel(codes, beg="20100101", end="20500101", refresh=False) -> Panel:
    frames = {}
    for c in codes:
        sid = None
        if isinstance(c, (tuple, list)):
            c, sid = c
        try:
            frames[str(c)] = fetch_bars(str(c), beg=beg, end=end, sid=sid, refresh=refresh)
        except Exception as exc:
            print(f"  [跳过] {c}: {exc}")
    if not frames:
        raise RuntimeError("一个标的都没取到")
    names = list(frames)
    out = {}
    for f in ("open", "high", "low", "close", "volume"):
        out[f] = pd.DataFrame({n: frames[n][f] for n in names}).sort_index()
    # 只保留至少有一个标的在交易的日期
    idx = out["close"].dropna(how="all").index
    return Panel(codes=names, **{k: v.reindex(idx) for k, v in out.items()})
