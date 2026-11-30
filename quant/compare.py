# -*- coding: utf-8 -*-
"""统一比较口径（审计 S1 的修复）。

问题出在哪：原来「买入持有」基准用的是**全样本**（2013 起、含上市前的空区间），
而策略只跑样本外（2016 起）。两边窗口不同、有效交易日不同，年化收益不可比，
而且方向上对策略有利（基准被压低了约 4.9 个百分点/年）。

这里的 `compare()` 强制四件事同时成立：
    同窗口 / 同初始资金 / 同成本假设 / 同数据版本（同一个 Panel）
并把「全样本基准」「同窗口基准」「策略−基准」三组数字一起交出来。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import engine, metrics, strategies


def single(panel, code: str):
    """从多标的面板里切出单标的子面板（保留 version/meta，便于报告标注数据版本）。"""
    return type(panel)(close=panel.close[[code]], open=panel.open[[code]],
                       high=panel.high[[code]], low=panel.low[[code]],
                       volume=panel.volume[[code]], codes=[code],
                       version=getattr(panel, "version", None),
                       meta={code: (getattr(panel, "meta", {}) or {}).get(code, {})})


def trim(panel, start, end):
    """按日期切片，返回同类型 Panel。"""
    m = (panel.close.index >= pd.Timestamp(start)) & (panel.close.index <= pd.Timestamp(end))
    return type(panel)(close=panel.close.loc[m], open=panel.open.loc[m],
                       high=panel.high.loc[m], low=panel.low.loc[m],
                       volume=panel.volume.loc[m], codes=panel.codes,
                       version=getattr(panel, "version", None),
                       meta=getattr(panel, "meta", {}))


def own(panel, code: str):
    """切出单标的，并把面板裁剪到该标的真正有行情的区间（去掉上市前的空行）。

    为什么必须裁：多标的面板取的是所有标的日期的并集，510300 在它上市前有 109 行、
    510500 有 304 行全是 NaN。这些空行会让 `walk_forward` 的「预热够不够 250 天」
    检查被空行凑满，于是把第一折提前到标的还没有数据、更谈不上预热的年份。
    裁掉之后，「预热必须是真实成交日」才成立。
    """
    sub = single(panel, code)
    s = sub.close[code].dropna()
    if not len(s):
        return sub
    return trim(sub, s.index[0], s.index[-1])


def buy_hold(panel, costs, capital: float = 1_000_000.0):
    """在给定面板上做买入持有（同一套成本、整手、T+1、成交量约束）。"""
    return engine.run(panel, strategies.buy_hold(panel), costs=costs, capital=capital)


@dataclass
class Comparison:
    code: str
    label: str
    window: tuple
    capital: float
    data_version: str
    strat: dict = field(default_factory=dict)
    bench_window: dict = field(default_factory=dict)
    bench_full: dict = field(default_factory=dict)
    eq_strat: pd.Series | None = None
    eq_bench: pd.Series | None = None

    @property
    def excess_ann(self):
        a, b = self.strat.get("年化收益"), self.bench_window.get("年化收益")
        return None if a is None or b is None else a - b

    @property
    def excess_sharpe(self):
        a, b = self.strat.get("夏普"), self.bench_window.get("夏普")
        return None if a is None or b is None else a - b

    @property
    def excess_dd(self):
        a, b = self.strat.get("最大回撤"), self.bench_window.get("最大回撤")
        return None if a is None or b is None else a - b

    def as_row(self, name: str = "") -> dict:
        start, end = self.window
        return {
            "标的": name or self.code, "策略": self.label,
            "窗口起": start.date() if start is not None else None,
            "窗口止": end.date() if end is not None else None,
            "交易日数": self.strat.get("交易日数"),
            "初始资金": self.capital,
            "样本外年化": self.strat.get("年化收益"),
            "同窗口基准年化": self.bench_window.get("年化收益"),
            "超额年化": self.excess_ann,
            "样本外夏普": self.strat.get("夏普"),
            "同窗口基准夏普": self.bench_window.get("夏普"),
            "样本外回撤": self.strat.get("最大回撤"),
            "同窗口基准回撤": self.bench_window.get("最大回撤"),
            "全样本基准年化": self.bench_full.get("年化收益"),
            "年化换手": self.strat.get("年化换手"),
            "数据版本": self.data_version,
        }


def compare(panel, code: str, label: str, oos_equity: pd.Series,
            costs, capital: float = 1_000_000.0, trades=None) -> Comparison:
    """把「策略样本外」和「同窗口买入持有」放在同一把尺子上量。

    参数
    ----
    panel       : 多标的面板（提供数据版本）
    code        : 标的代码
    label       : 策略显示名
    oos_equity  : 策略的样本外净值（index=交易日），窗口由它决定
    costs, capital : 与策略完全相同的成本与初始资金
    trades      : 可选，样本外逐笔成交（用来算换手率）；不传则换手为空
    """
    sub = own(panel, code)
    eq_s = oos_equity.dropna()
    ver = str(getattr(panel, "version", "") or "")
    if not len(eq_s):
        return Comparison(code, label, (None, None), capital, ver)
    start, end = eq_s.index[0], eq_s.index[-1]

    # 同窗口基准：同一份数据、同一资金、同一成本、同一有效交易日。
    # eq_s 的第一条是「OOS 开始前一天的账户价值（全现金）」，基准也从同一天、
    # 同样全现金开始 —— 两边起始账户状态一致（P0-4 / R4）。
    win = trim(sub, start, end)
    b_win = buy_hold(win, costs, capital)
    if not eq_s.index.equals(b_win.equity.index):
        raise ValueError(
            "策略与基准的交易日索引不一致："
            f"策略 {len(eq_s)} 天（{start.date()}~{end.date()}）、"
            f"基准 {len(b_win.equity)} 天，不能直接比"
        )
    # 全样本基准：该标的自身全部历史（已去掉上市前空行），只作参考，不用于比较
    b_full = buy_hold(sub, costs, capital)

    return Comparison(
        code=code, label=label, window=(start, end), capital=capital,
        data_version=ver,
        strat=metrics.summarize(eq_s, trades),  # 已是绝对净值，换手率分母直接可用
        bench_window=metrics.summarize(b_win.equity),
        bench_full=metrics.summarize(b_full.equity),
        eq_strat=eq_s,
        eq_bench=b_win.equity,
    )


def compare_table(comparisons, names: dict | None = None) -> pd.DataFrame:
    names = names or {}
    return pd.DataFrame([c.as_row(names.get(c.code, c.code)) for c in comparisons])
