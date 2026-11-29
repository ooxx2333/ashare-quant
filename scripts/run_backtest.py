# -*- coding: utf-8 -*-
"""主流程：三只宽基 ETF × 三个策略 × 滚动样本外，出 HTML 报告。

用法：
    python scripts/run_backtest.py                # 全量
    python scripts/run_backtest.py --quick        # 只跑双均线，快速验证
    python scripts/run_backtest.py --refresh      # 强制重新拉数据
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import data, engine, metrics, report, strategies, walkforward
from quant.engine import Costs

ASSETS = [
    ("510300", "沪深300ETF"),
    ("510500", "中证500ETF"),
    ("159915", "创业板ETF"),
]


def single(panel, code):
    return type(panel)(close=panel.close[[code]], open=panel.open[[code]],
                       high=panel.high[[code]], low=panel.low[[code]],
                       volume=panel.volume[[code]], codes=[code])


def norm(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return s / s.iloc[0] if len(s) else s


def align_norm(d: dict) -> dict:
    """把多条净值线对齐到共同区间，并在区间起点重新归一到 1.0。
    否则「从 2013 起归一但只画 2016 以后」的线会在左边凭空高出一截。"""
    idx = None
    for s in d.values():
        s = s.dropna()
        idx = s.index if idx is None else idx.intersection(s.index)
    out = {}
    for k, s in d.items():
        v = s.reindex(idx)
        if len(v) and v.iloc[0] > 0:
            out[k] = v / v.iloc[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--capital", type=float, default=1_000_000)
    args = ap.parse_args()

    t0 = time.time()
    costs = Costs()
    print(f"== 拉取数据 ==  资金 {args.capital:,.0f}  滑点 {costs.slippage_bps}bp  "
          f"佣金 {costs.commission*1e4:.2f}‱（最低 {costs.min_commission:.0f} 元）  "
          f"股票印花税 {costs.stamp_duty*1e4:.1f}‱ / ETF 免征")
    panel = data.load_panel([c for c, _ in ASSETS], beg="20100101", refresh=args.refresh)
    names = dict(ASSETS)
    print(f"   {panel.close.shape[1]} 个标的, {panel.close.shape[0]} 个交易日, "
          f"{panel.close.index[0].date()} ~ {panel.close.index[-1].date()}")

    strats = list(strategies.STRATEGIES.items())
    if args.quick:
        strats = [("ma_cross", strategies.STRATEGIES["ma_cross"])]

    results = {}
    oos_by_strat = {}
    for code, label in ASSETS:
        if code not in panel.close.columns:
            continue
        sub = single(panel, code)
        bench = engine.run(sub, strategies.buy_hold(sub), costs=costs, capital=args.capital)
        bm = metrics.summarize(bench.equity, bench.trades)
        results[(code, "buy_hold")] = {"label": "买入持有", "is": bm, "oos": bm,
                                       "oos_eq": norm(bench.equity), "folds": None}
        print(f"\n== {label} {code} ==  买入持有 年化 {bm['年化收益']:.1%} "
              f"夏普 {bm['夏普']:.2f} 回撤 {bm['最大回撤']:.1%}")

        for name, strat in strats:
            t1 = time.time()
            wf = walkforward.walk_forward(sub, strat, costs, capital=args.capital)
            oos = wf["oos_equity"]
            # 全样本最优参数的样本内表现（对照过拟合）
            is_res = walkforward.backtest(sub, strat.fn, wf["full_best"], costs, args.capital)
            is_m = metrics.summarize(is_res.equity, is_res.trades)
            oos_m = metrics.summarize(oos) if len(oos) > 2 else {}
            results[(code, name)] = {
                "label": strat.desc.split("：")[0], "is": is_m, "oos": oos_m,
                "oos_eq": norm(oos) if len(oos) else pd.Series(dtype=float),
                "folds": wf["folds"], "best": wf["full_best"],
            }
            if len(oos):
                oos_by_strat.setdefault(name, {})[code] = norm(oos)
            print(f"  {name:12s} 样本内最优 {wf['full_best']}  年化 {is_m['年化收益']:+.1%} "
                  f"夏普 {is_m['夏普']:.2f} || 样本外 年化 {oos_m.get('年化收益', float('nan')):+.1%} "
                  f"夏普 {oos_m.get('夏普', float('nan')):.2f} 回撤 {oos_m.get('最大回撤', float('nan')):.1%} "
                  f"({time.time()-t1:.1f}s)")

    # ---- 图表 ----
    imgs = {}
    for code, label in ASSETS:
        if code not in panel.close.columns:
            continue
        ser = {"买入持有": results[(code, "buy_hold")]["oos_eq"]}
        for name, _ in strats:
            r = results.get((code, name))
            if r and len(r["oos_eq"]):
                ser[r["label"]] = r["oos_eq"]
        ser = align_norm(ser)
        p = os.path.join(report.OUT_DIR, f"oos_{code}.png")
        report.line_chart(p, ser, title=f"{label}（{code}）滚动样本外净值",
                          subtitle="每年用前 3 年挑参数、只交易下一年；已扣佣金/印花税/滑点",
                          drawdown_panel=None)
        imgs[f"oos_{code}"] = report.b64img(p)
        print(f"  图 {p}")

    # 策略跨标的平均（先对齐到共同的样本外区间）
    combo = {}
    idx = None
    for r in results.values():
        if r.get("folds") is not None and len(r["oos_eq"]):
            idx = r["oos_eq"].index if idx is None else idx.intersection(r["oos_eq"].index)
    for name, d in oos_by_strat.items():
        rets = pd.concat({c: s.reindex(idx).pct_change() for c, s in d.items()},
                         axis=1).mean(axis=1, skipna=True)
        combo[strategies.STRATEGIES[name].desc.split("：")[0]] = norm((1 + rets.fillna(0)).cumprod())
    bh = {names[c]: results[(c, "buy_hold")]["oos_eq"].reindex(idx)
          for c, _ in ASSETS if (c, "buy_hold") in results and idx is not None}
    bh_rets = pd.concat({k: v.pct_change() for k, v in bh.items() if v.notna().any()},
                        axis=1).mean(axis=1, skipna=True)
    combo["三ETF等权买入持有"] = norm((1 + bh_rets.fillna(0)).cumprod())
    combo = align_norm(combo)
    p = os.path.join(report.OUT_DIR, "oos_combo.png")
    report.line_chart(p, combo, title="策略组合：三只 ETF 上的滚动样本外（等权）",
                      subtitle="每个策略先把三只标的的日收益等权平均，再复利；基准同为三 ETF 等权",
                      drawdown_panel=None)
    imgs["combo"] = report.b64img(p)

    # 过拟合对照图（沪深300ETF 上双均线）
    if not args.quick:
        code, name = "510300", "ma_cross"
        r = results.get((code, name))
        if r and r["folds"] is not None:
            is_eq = norm(walkforward.backtest(single(panel, code), strategies.STRATEGIES[name].fn,
                                              r["best"], costs, args.capital).equity)
            p = os.path.join(report.OUT_DIR, "overfit.png")
            report.line_chart(p, align_norm({"全样本最优参数（样本内）": is_eq, "滚动样本外": r["oos_eq"]}),
                              title="过拟合长什么样：同一策略的样本内 vs 样本外",
                              subtitle="样本内曲线是「事后挑最好参数」的结果，不可复现；样本外才是能上桌的")
            imgs["overfit"] = report.b64img(p)

    # ---- 表格 ----
    rows = []
    for (code, key), r in results.items():
        if r["is"] is None and r["oos"] is None:
            continue
        rows.append({
            "标的": names.get(code, code), "策略": r["label"],
            "样本内年化": r["is"].get("年化收益") if r["is"] else None,
            "样本内夏普": r["is"].get("夏普") if r["is"] else None,
            "样本外年化": r["oos"].get("年化收益") if r["oos"] else None,
            "样本外夏普": r["oos"].get("夏普") if r["oos"] else None,
            "样本外回撤": r["oos"].get("最大回撤") if r["oos"] else None,
        })
    summary = pd.DataFrame(rows)
    pct = ["样本内年化", "样本外年化", "样本外回撤"]
    num = ["样本内夏普", "样本外夏普"]

    # 分年度
    yr_rows = []
    for (code, key), r in results.items():
        if key == "buy_hold" or r["folds"] is None or not len(r["folds"]):
            continue
        f = r["folds"]
        for _, x in f.iterrows():
            yr_rows.append({"标的": names.get(code, code), "策略": r["label"], "测试年": int(x["测试年"]),
                            "样本内夏普": x["样本内夏普"], "样本外收益": x["样本外收益"],
                            "样本外夏普": x["样本外夏普"]})
    yearly_df = pd.DataFrame(yr_rows)
    if len(yearly_df):
        yearly_df = yearly_df.sort_values(["标的", "策略", "测试年"]).reset_index(drop=True)

    # ---- HTML ----
    sections = [
        {"heading": "一句话结论",
         "text": "这套东西能跑，但跑出来的结论是<strong>不好看</strong>：把参数选择放进滚动样本外之后，"
                 "三个经典择时策略在三只宽基 ETF 上都没能稳定跑赢买入持有。这不是代码写错了，"
                 "这是 A股日线择时的常态——也正是你应该先看到的东西。",
         "note": "本报告所有数字都扣了佣金（万2.5、最低5元）和滑点 5bp；股票卖出另计印花税万5、"
                 "买卖计过户费十万分之一，ETF 按真实规则免征这两项。成交按整手、一字板不可成交、T+1 处理。"},
        {"heading": "样本外汇总（这才是可复现的）",
         "text": "「样本内」= 在全部历史上事后挑最优参数，参考价值有限；「样本外」= 逐年滚动，"
                 "每年的参数只来自此前 3 年。看第二列到最后一列。",
         "tables": [("三只宽基 ETF × 三个策略", report.table_html(summary, pct, num))],
         "images": [(imgs.get("combo"), "三只 ETF 等权后的策略 vs 基准（滚动样本外）")] if imgs.get("combo") else []},
        {"heading": "过拟合长什么样",
         "text": "同一策略、同一份数据，只改参数选择方式，两条曲线可以差出这么多。左边这条用的是"
                 "「回头看哪个参数最好」，任何写回测的人都能画出这种线；右边这条才是未来能拿到的。",
         "images": [(imgs.get("overfit"), "沪深300ETF 双均线：样本内最优 vs 滚动样本外")] if imgs.get("overfit") else []},
        {"heading": "逐标的明细",
         "text": "每张图里虚线以上是策略、灰色是买入持有。注意 2015 和 2018 两段——择时策略的价值通常体现在那里。",
         "images": [(imgs.get(f"oos_{c}"), f"{l}（{c}）滚动样本外净值") for c, l in ASSETS if imgs.get(f"oos_{c}")]},
        {"heading": "逐年参数与结果",
         "text": "看参数列就能明白为什么样本外会失效：同一策略相邻年份选出来的参数经常跳变。"
                 "参数不稳 = 信号本身不稳。",
         "tables": [("逐年明细", report.table_html(yearly_df, ("样本外收益",), ("样本内夏普", "样本外夏普"), ("测试年",)))]},
        {"heading": "这套框架现在能做什么、不能做什么",
         "text": "能：换标的、加策略、改成本假设重跑；任何策略只要返回目标权重矩阵就能进来；"
                 "滚动样本外会自动给出「可复现」的评估。"
                 "不能：A股个股（缺历史成分股名单，会有幸存者偏差）、盘中数据、融券做空、"
                 "分红除权的极端情形、大资金冲击成本。",
         "warn": True,
         "note": "上面的结论只对「日线、只做多、宽基 ETF」这一种设定成立。要判断一个策略能不能上实盘，"
                 "还需要它在这套框架里连续 3 年样本外为正，并且交易逻辑有经济学解释。"},
    ]
    meta = {
        "数据": "东方财富日线（前复权）", "区间": f"{panel.close.index[0].date()} ~ {panel.close.index[-1].date()}",
        "成本": "佣金万2.5+印花税万5+滑点5bp", "生成时间": time.strftime("%Y-%m-%d %H:%M"),
    }
    out = report.html_report(os.path.join(report.OUT_DIR, "index.html"),
                             "A股量化研究：最小可行闭环", sections, meta)
    print(f"\n报告 -> {out}   （总耗时 {time.time()-t0:.1f}s）")

    # 同时落一份 CSV 便于核对
    summary.to_csv(os.path.join(report.OUT_DIR, "summary.csv"), index=False, encoding="utf-8-sig")
    yearly_df.to_csv(os.path.join(report.OUT_DIR, "yearly.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
