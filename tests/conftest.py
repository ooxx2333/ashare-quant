# -*- coding: utf-8 -*-
"""pytest 公共夹具：把项目根目录放进 sys.path，并提供构造小面板的工具。"""
import os
import sys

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


@pytest.fixture
def panel():
    return make_panel()
