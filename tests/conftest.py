# -*- coding: utf-8 -*-
"""pytest 公共夹具：把项目根目录放进 sys.path，并提供构造小面板 / 临时数据仓库的工具。"""
import os
import shutil
import sys
import uuid

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from quant import data  # noqa: E402


def make_panel(start="2012-01-02", end="2020-12-31", seed=11, drift=0.0005, vol=0.010):
    """构造一只「像样」的合成标的：工作日日历、随机游走收盘价、开盘带跳空。

    不用真实数据，是为了让测试不依赖网络和缓存，也不受退市/停牌干扰。
    """
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    ret = rng.normal(drift, vol, len(idx))
    close = 10.0 * np.exp(np.cumsum(ret))
    prev = np.r_[10.0, close[:-1]]
    open_ = prev * (1 + rng.normal(0.0, 0.002, len(idx)))
    high = np.maximum(open_, close) * 1.004
    low = np.minimum(open_, close) * 0.996
    vol_ = np.full(len(idx), 1e7)

    def frame(a):
        return pd.DataFrame({"AAA": a}, index=idx)

    return data.Panel(close=frame(close), open=frame(open_), high=frame(high),
                      low=frame(low), volume=frame(vol_), codes=["AAA"], version="test")


def make_panel_multi(codes=("AAA", "BBB"), start="2015-01-05", end="2019-12-31",
                     seed=7, vol=0.010, volume=1e7):
    """多标的合成面板。第 k 只标的用略高的漂移，保证相关性不为 1。"""
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    cols = {f: {} for f in ("open", "high", "low", "close")}
    for k, code in enumerate(codes):
        ret = rng.normal(0.0004 + 0.0003 * k, vol, len(idx))
        close = 10.0 * np.exp(np.cumsum(ret))
        prev = np.r_[10.0, close[:-1]]
        open_ = prev * (1 + rng.normal(0.0, 0.002, len(idx)))
        cols["close"][code] = close
        cols["open"][code] = open_
        cols["high"][code] = np.maximum(open_, close) * 1.004
        cols["low"][code] = np.minimum(open_, close) * 0.996
    frames = {k: pd.DataFrame(v, index=idx) for k, v in cols.items()}
    vol_frame = pd.DataFrame({c: np.full(len(idx), float(volume)) for c in codes}, index=idx)
    return data.Panel(close=frames["close"], open=frames["open"], high=frames["high"],
                      low=frames["low"], volume=vol_frame, codes=list(codes), version="test")


def flat_panel(n=12, price=10.0, volume=1e6, start="2021-01-04", code="AAA"):
    """价格恒定的面板：用来单测成交量约束 / 成交价规则，涨跌不影响判断。"""
    idx = pd.bdate_range(start, periods=n)
    f = lambda v: pd.DataFrame({code: v}, index=idx)  # noqa: E731
    return data.Panel(close=f(np.full(n, price)), open=f(np.full(n, price)),
                      high=f(np.full(n, price + 0.05)), low=f(np.full(n, price - 0.05)),
                      volume=f(np.full(n, float(volume))), codes=[code], version="test")


@pytest.fixture
def panel():
    return make_panel()


def _frame(dates, base=10.0, step=0.1):
    idx = pd.DatetimeIndex(dates)
    px = base + np.arange(len(idx)) * step
    return pd.DataFrame({"open": px, "high": px + 0.05, "low": px - 0.05,
                         "close": px + 0.02, "volume": 1000.0, "amount": px * 100000.0},
                        index=idx)


@pytest.fixture
def store():
    """独立的临时数据仓库：把 datastore 的三个路径指到项目内的 .tmp_test 下。

    不用系统 temp——DSH 沙箱会拒绝写 C:\\Users\\...\\AppData\\Local\\Temp。
    """
    from quant import datastore as ds

    base = os.path.join(ROOT, ".tmp_test", uuid.uuid4().hex[:8])
    os.makedirs(os.path.join(base, "bars"), exist_ok=True)
    mp = pytest.MonkeyPatch()
    mp.setattr(ds, "DATA_ROOT", base)
    mp.setattr(ds, "CURRENT_FILE", os.path.join(base, "CURRENT"))
    mp.setattr(ds, "LEGACY_BAR_DIR", os.path.join(base, "bars"))
    try:
        yield ds
    finally:
        mp.undo()
        shutil.rmtree(base, ignore_errors=True)
