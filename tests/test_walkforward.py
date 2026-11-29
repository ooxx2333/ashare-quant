# -*- coding: utf-8 -*-
"""walk_forward 的折间连续性测试（用户要求的 6 项）。

被测对象：`quant/walkforward.py` 的 `walk_forward()`。
核心命题：它必须等价于一个**可执行的**滚动样本外过程——
  * 每年只用此前 3 年（真实成交日，不含预热）挑参数；
  * 每年第一天（含第一天）的真实盈亏都要算进去；
  * 上一折的净值水平被下一折继承；参数在折间切换时不会回头改写历史成交；
  * 信号日与成交日仍满足 T+1；折与折之间不重复、不漏算。
"""
import numpy as np
import pandas as pd
import pytest

from quant import engine, metrics, walkforward
from quant.strategies import Strategy, buy_hold, ma_cross

COSTS = engine.Costs()
CAP = 1_000_000.0


def _wf(panel, strat=None):
    strat = strat or Strategy("ma", ma_cross, {"fast": [5], "slow": [20]}, "测试用双均线")
    return walkforward.walk_forward(panel, strat, COSTS, capital=CAP)


# ---------------------------------------------------------------- 1. 预热不参与打分
def test_warmup_does_not_score(panel):
    """每折的「样本内夏普」必须等于：同一份 [预热+训练] 数据跑出来、但只在训练窗口上算的夏普。"""
    wf = _wf(panel)
    assert len(wf["folds"]) >= 2, "合成数据至少要有两折才能比较"
    for _, row in wf["folds"].iterrows():
        y = int(row["测试年"])
        tr_start = pd.Timestamp(f"{y - 3}-01-01")
        tr_end = pd.Timestamp(f"{y - 1}-12-31")
        warm = tr_start - pd.Timedelta(days=walkforward.WARM_DAYS)
        pan_tr = walkforward._slice_panel(panel, warm, tr_end)
        res = walkforward.backtest(pan_tr, ma_cross,
                                   {"fast": int(row["fast"]), "slow": int(row["slow"])}, COSTS, CAP)
        m = walkforward._metrics_between(res.equity, tr_start, tr_end)
        assert row["样本内夏普"] == pytest.approx(round(m["夏普"], 3), abs=1e-3)

    # 若把预热也算进去，至少有一折的夏普会不同（证明前面的断言不是恒真）
    diffs = []
    for _, row in wf["folds"].iterrows():
        y = int(row["测试年"])
        tr_start = pd.Timestamp(f"{y - 3}-01-01")
        tr_end = pd.Timestamp(f"{y - 1}-12-31")
        warm = tr_start - pd.Timedelta(days=walkforward.WARM_DAYS)
        pan_tr = walkforward._slice_panel(panel, warm, tr_end)
        res = walkforward.backtest(pan_tr, ma_cross,
                                   {"fast": int(row["fast"]), "slow": int(row["slow"])}, COSTS, CAP)
        full = metrics.perf(res.equity)["夏普"]
        trimmed = walkforward._metrics_between(res.equity, tr_start, tr_end)["夏普"]
        diffs.append(abs(full - trimmed))
    assert max(diffs) > 1e-6, "预热没被排除（或本测试失效）"


# ---------------------------------------------------------------- 2. 每折首日收益保留
def test_first_oos_day_return_kept(panel):
    """每折第一个样本外交易日的盈亏必须在净值里，不能被归一到 1.0 抹掉。"""
    wf = _wf(panel)
    oos = wf["oos_equity"]
    years = list(wf["folds"]["测试年"])

    # 第一折：净值序列的第一个点 = level(1.0) × (1 + 首日收益)，所以不一定等于 1
    first_seg = oos.loc[str(years[0])]
    first_params = wf["folds"].iloc[0]
    warm = pd.Timestamp(f"{years[0] - 3}-01-01") - pd.Timedelta(days=walkforward.WARM_DAYS)
    res = walkforward.backtest(walkforward._slice_panel(panel, warm, oos.index[-1]),
                               ma_cross, {"fast": int(first_params["fast"]),
                                          "slow": int(first_params["slow"])}, COSTS, CAP)
    r = res.equity.dropna().pct_change()
    r0 = float(r.loc[first_seg.index[0]])
    assert first_seg.iloc[0] == pytest.approx(1.0 * (1 + r0), rel=1e-9)

    # 后续每折：进入该年的第一笔净值 = 上一折最后净值 × (1 + 该年首日收益)
    for y in years[1:]:
        seg = oos.loc[str(y)]
        before = oos.loc[oos.index < seg.index[0]]
        assert len(before)
        r0 = float(seg.iloc[0] / before.iloc[-1] - 1)
        # 与该年真正的行情对得上：首日收益不可能被结构性置零后仍恰好等于真实值
        row = wf["folds"].set_index("测试年").loc[y]
        warm = pd.Timestamp(f"{int(y) - 3}-01-01") - pd.Timedelta(days=walkforward.WARM_DAYS)
        res = walkforward.backtest(walkforward._slice_panel(panel, warm, seg.index[-1]),
                                   ma_cross, {"fast": int(row["fast"]),
                                              "slow": int(row["slow"])}, COSTS, CAP)
        rr = res.equity.dropna().pct_change()
        assert r0 == pytest.approx(float(rr.loc[seg.index[0]]), rel=1e-9)


def test_old_style_renormalisation_would_lose_first_day(panel):
    """对照实验：旧口径 eq/eq.iloc[0] 拼接会漏掉首日，新口径不会。"""
    wf = _wf(panel)
    oos = wf["oos_equity"]
    old = 1.0
    for _, row in wf["folds"].iterrows():
        y = int(row["测试年"])
        warm = pd.Timestamp(f"{y - 3}-01-01") - pd.Timedelta(days=walkforward.WARM_DAYS)
        pan_te = walkforward._slice_panel(panel, warm, pd.Timestamp(f"{y}-12-31"))
        res = walkforward.backtest(pan_te, ma_cross,
                                   {"fast": int(row["fast"]), "slow": int(row["slow"])}, COSTS, CAP)
        seg = res.equity.dropna().loc[f"{y}-01-01":f"{y}-12-31"]
        old *= float(seg.iloc[-1] / seg.iloc[0])   # 旧口径
    new = float(oos.iloc[-1])
    assert new != pytest.approx(old, rel=1e-6)


# ---------------------------------------------------------------- 3. 折间状态继承
def test_fold_state_is_inherited(panel):
    """净值水平逐折继承：最终净值 = 首折起点 × 各次日收益连乘。

    注意第一折的首日收益体现在 `oos.iloc[0]` 上（= 1 + r0）：它不是 1.0，
    这正是「首日盈亏没被抹掉」的证据，所以连乘要带上这个起点。
    """
    wf = _wf(panel)
    oos = wf["oos_equity"]
    ret = oos.pct_change()
    expected = float(oos.iloc[0]) * float((1 + ret.iloc[1:].fillna(0.0)).prod())
    assert float(oos.iloc[-1]) == pytest.approx(expected, rel=1e-9)

    # 逐折核对：第 k 折末 = 第 k-1 折末 × (1 + 第 k 折收益)
    # FIXME: folds 里的「样本外收益」四舍五入到 4 位，连乘会有 1e-4 量级的累计误差
    level = 1.0
    for _, row in wf["folds"].iterrows():
        seg = oos.loc[str(int(row["测试年"]))]
        level = level * (1 + float(row["样本外收益"]))
        assert float(seg.iloc[-1]) == pytest.approx(level, rel=1e-3)
    assert float(oos.iloc[-1]) == pytest.approx(level, rel=1e-3)


# ---------------------------------------------------------------- 4. 参数切换不改写历史
def test_later_data_does_not_rewrite_past(panel):
    """把数据截断到 2018 年底重跑，2018 年及以前的样本外净值必须逐点相同。"""
    full = _wf(panel)["oos_equity"]
    cut = walkforward._slice_panel(panel, panel.close.index[0], pd.Timestamp("2018-12-31"))
    part = _wf(cut)["oos_equity"]
    common = part.index.intersection(full.index)
    assert len(common) > 100
    assert np.allclose(part.loc[common].to_numpy(), full.loc[common].to_numpy(), rtol=1e-12)


def test_no_trade_before_its_signal_and_only_t_plus_1(panel):
    """T+1：第 i 日收盘给的权重，只允许在第 i+1 日开盘成交；信号日当天不能成交。"""
    idx = panel.close.index
    target = pd.DataFrame(0.0, index=idx, columns=panel.close.columns)
    target.iloc[10:] = 1.0                       # 第 10 个交易日收盘发出「买入」
    res = engine.run(panel, target, costs=COSTS, capital=CAP)
    assert len(res.trades) == 1
    t = res.trades.iloc[0]
    assert pd.Timestamp(t["date"]) == idx[11]    # 次日成交
    # 成交价 = 执行日开盘价（按滑点方向偏移，买入向上）
    o = float(panel.open.iloc[11, 0])
    bps = COSTS.slippage_bps / 1e4
    assert float(t["price"]) == pytest.approx(o * (1 + bps), rel=1e-9)
    assert pd.Timestamp(t["date"]) != idx[10]


# ---------------------------------------------------------------- 5. 拼接无重复/遗漏
def test_concat_has_no_gaps_or_duplicates(panel):
    wf = _wf(panel)
    oos = wf["oos_equity"]
    assert oos.index.is_unique
    assert oos.index.is_monotonic_increasing
    years = [int(y) for y in wf["folds"]["测试年"]]
    assert sorted(set(oos.index.year)) == years
    # 每一折的交易日数加起来必须正好等于整条样本外序列（不重不漏）
    total = sum(len(oos.loc[str(y)]) for y in years)
    assert total == len(oos)


# ---------------------------------------------------------------- 6. 空仓年份不被丢弃
def test_flat_year_fold_is_kept(panel):
    """整年空仓（日收益全为 0）也是一折，必须保留：否则不同策略的窗口对不齐。

    这正是修掉的那个 bug：`walk_forward` 曾经因为 `ret.std() == 0` 把整折丢掉，
    导致唐奇安通道在中证500上少了 2018 一整年（2160 天 → 1917 天）。
    这里让策略在偶数年 12 月 29 日之前持仓、之后空仓，于是奇数年整年不交易。
    """
    idx = panel.close.index
    pos = np.zeros(len(idx))
    for i, d in enumerate(idx):
        # 12 月 20 日之前就清仓，保证「卖出」发生在偶数年内部，奇数年整年不交易
        if d.year % 2 == 0 and d < pd.Timestamp(f"{d.year}-12-20"):
            pos[i] = 1.0

    def even_year_then_cash(panel):
        # 用完整日历的 index（引擎会 reindex 到实际面板），避免切片后长度不一致
        return pd.DataFrame({"AAA": pos}, index=idx)

    strat = Strategy("even_year_cash", even_year_then_cash, {}, "偶数年持仓、奇数年空仓")
    wf = walkforward.walk_forward(panel, strat, COSTS, capital=CAP)
    folds = wf["folds"].set_index("测试年")
    odd = [y for y in folds.index if int(y) % 2 == 1]
    assert odd, "合成数据应包含奇数年"
    for y in odd:
        assert float(folds.loc[y, "样本外收益"]) == pytest.approx(0.0, abs=1e-12)
    # 样本外序列覆盖所有折的年份，一年都不少
    assert sorted(set(wf["oos_equity"].index.year)) == sorted(int(y) for y in folds.index)
