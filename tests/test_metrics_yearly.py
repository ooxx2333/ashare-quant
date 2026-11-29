# -*- coding: utf-8 -*-
"""metrics.yearly 的边界测试（用户要求：验证年度收益的实际数值，不只看字段存在）。

背景（审计 M3）：旧实现是 `g.iloc[-1] / g.iloc[0] - 1`，会把**每年第一个交易日**的
涨跌整段抹掉；而且如果净值在每折开头被重新归一到 1.0，这一天的盈亏还会被结构性清零。
现在改用「日收益连乘」：r = eq.pct_change()，按年 (1+rr).prod()-1。
"""
import numpy as np
import pandas as pd
import pytest

from quant import metrics


def eq_from(pairs):
    """用 (日期, 净值) 列表造一条净值曲线。"""
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d, _ in pairs])
    return pd.Series([v for _, v in pairs], index=idx, dtype=float)


def test_first_day_positive_return_is_counted():
    """年度第一个交易日上涨 10%，必须算进这一年的收益。"""
    eq = eq_from([
        ("2020-12-30", 1.00),
        ("2020-12-31", 1.10),   # 2020 最后一个交易日
        ("2021-01-04", 1.21),   # 2021 第一个交易日：+10%
        ("2021-12-31", 1.331),  # 2021 最后一个交易日：+10%
    ])
    y = metrics.yearly(eq)
    assert y.loc[2021, "return"] == pytest.approx(0.21, rel=1e-9)      # 1.10 × 1.10 - 1
    assert y.loc[2021, "first_day_ret"] == pytest.approx(0.10, rel=1e-9)
    # 旧口径（首尾相除）会得到 1.331/1.21-1 = 0.10，两天里少算一天
    assert y.loc[2021, "return"] != pytest.approx(0.10, rel=1e-6)


def test_first_day_negative_return_is_counted():
    """年度第一个交易日下跌 10%，同样必须计入（不能因为是负数就被忽略）。"""
    eq = eq_from([
        ("2020-12-31", 1.10),
        ("2021-01-04", 0.99),   # -10%
        ("2021-12-31", 1.089),  # 再涨 10%
    ])
    y = metrics.yearly(eq)
    assert y.loc[2021, "first_day_ret"] == pytest.approx(-0.10, rel=1e-9)
    # (-10%) 之后 +10%：1.089/1.10 = 0.99，全年 -1%
    assert y.loc[2021, "return"] == pytest.approx(-0.01, rel=1e-9)


def test_cross_year_uses_previous_year_close():
    """跨年首日收益必须以上一年的最后净值为基准，而不是当年自己的第一个值。"""
    eq = eq_from([
        ("2020-12-31", 1.00),
        ("2021-01-04", 1.50),
        ("2021-01-05", 1.50),
    ])
    y = metrics.yearly(eq)
    assert y.loc[2021, "first_day_ret"] == pytest.approx(0.50, rel=1e-9)
    assert y.loc[2021, "return"] == pytest.approx(0.50, rel=1e-9)
    # 2020 年只有一个交易日、且没有前置净值 → 该年收益为 0，不是用它自己的首尾相除
    assert y.loc[2020, "return"] == pytest.approx(0.0, abs=1e-12)


def test_yearly_product_equals_total():
    """日收益连乘 == 年度收益连乘 == 首尾净值之比（三条路径必须一致）。"""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2019-12-20", "2022-06-30")
    r = pd.Series(rng.normal(0.0004, 0.012, len(idx)), index=idx)
    eq = (1 + r).cumprod() * 1.0

    y = metrics.yearly(eq)
    prod_yearly = float((1 + y["return"]).prod())
    total = float(eq.iloc[-1] / eq.iloc[0])
    daily = float(eq.pct_change().dropna().add(1).prod())
    assert prod_yearly == pytest.approx(total, rel=1e-9)
    assert daily == pytest.approx(total, rel=1e-9)


def test_series_first_day_without_prior_nav():
    """全序列第一天没有前置净值：该日不产生收益（等价 0 起点），
    该年的 first_day_ret 取该年第一个**有效**收益，而不是 NaN 或无意义值。"""
    eq = eq_from([
        ("2021-01-04", 1.00),   # 序列第一天，无前置净值
        ("2021-01-05", 1.05),   # 有效收益 +5%
        ("2021-12-31", 1.10),
    ])
    y = metrics.yearly(eq)
    assert y.loc[2021, "first_day_ret"] == pytest.approx(0.05, rel=1e-9)
    assert y.loc[2021, "return"] == pytest.approx(0.10, rel=1e-9)
    # 明确：第一天不贡献收益，总收益就是 1.05 → 1.10
    assert float(eq.iloc[-1] / eq.iloc[0] - 1) == pytest.approx(0.10, rel=1e-9)
    # 该年只有一个数据日的极端情况下，收益为 0 而不是 NaN
    one = metrics.yearly(eq_from([("2021-01-04", 1.00)]))
    assert one.loc[2021, "return"] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(one.loc[2021, "first_day_ret"])
