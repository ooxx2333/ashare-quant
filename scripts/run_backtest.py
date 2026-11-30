# -*- coding: utf-8 -*-
"""主流程：三只宽基 ETF × 三个策略 × 滚动样本外，出 HTML 报告。

用法：
    python scripts/run_backtest.py                # 全量
    python scripts/run_backtest.py --quick        # 只跑双均线，快速验证
    python scripts/run_backtest.py --refresh      # 强制重新拉数据

P0 之后的口径（审计 S1/S3）：
  * 基准一律用「与策略完全相同窗口 + 相同资金 + 相同成本」重跑，不再拿全样本基准跟
    样本外策略比；全样本基准只作为参考列并列展示。
  * 挑参数的指标只在训练窗口内计算，预热区间不参与打分。
  * 折与折之间按日收益复利拼接，每年第一个交易日的盈亏不再被抹掉。
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import compare, data, engine, metrics, pipeline, report, strategies, walkforward
from quant.engine import Costs

ASSETS = [
    ("510300", "沪深300ETF"),
    ("510500", "中证500ETF"),
    ("159915", "创业板ETF"),
]


def norm(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return s / s.iloc[0] if len(s) else s


def _num(v):
    """P0-4.2 / R7：外部参数模式下没跑优化，计数是 None —— 显示成「—」而不是 0。"""
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except (TypeError, ValueError):
        pass
    return int(v)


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
    # 正式回测入口：加载 + 数据质量分级。blocking 级问题在这里就会抛异常，
    # 不会再出现「数据坏了但报告照常生成」（P0-4 / R3）。
    panel = pipeline.load_checked_panel([c for c, _ in ASSETS], beg="20100101",
                                        refresh=args.refresh)
    names = dict(ASSETS)
    print(f"   数据版本 {panel.version}   {panel.close.shape[1]} 个标的, "
          f"{panel.close.shape[0]} 个交易日, "
          f"{panel.close.index[0].date()} ~ {panel.close.index[-1].date()}")
    for w in getattr(panel, "warnings", []):
        print(f"   [warn] {w}")

    strats = list(strategies.STRATEGIES.items())
    if args.quick:
        strats = [("ma_cross", strategies.STRATEGIES["ma_cross"])]

    results = {}
    oos_by_strat = {}
    bench_win = {}          # 每个标的「同窗口」基准净值（与策略同窗口同成本）
    win_rows = []           # 每个标的的比较窗口（起止/交易日数/资金/成本/数据版本）
    for code, label in ASSETS:
        if code not in panel.close.columns:
            continue
        # 裁掉该标的上市前的空行：预热必须是真实成交日，不能用空行凑数
        sub = compare.own(panel, code)
        dropped = int((panel.close.index < sub.close.index[0]).sum())
        bench = engine.run(sub, strategies.buy_hold(sub), costs=costs, capital=args.capital)
        bm = metrics.summarize(bench.equity, bench.trades)
        results[(code, "buy_hold")] = {"label": "买入持有", "is": bm, "oos": bm,
                                       "oos_eq": norm(bench.equity), "folds": None}
        print(f"\n== {label} {code} ==  自身历史 {sub.close.index[0].date()} ~ "
              f"{sub.close.index[-1].date()}（{len(sub.close)} 天，剔除上市前空行 {dropped} 个）  "
              f"买入持有（全样本）年化 {bm['年化收益']:.1%} "
              f"夏普 {bm['夏普']:.2f} 回撤 {bm['最大回撤']:.1%}")

        for name, strat in strats:
            t1 = time.time()
            wf = walkforward.walk_forward(sub, strat, costs, capital=args.capital)
            oos = wf["oos_equity"]
            # 全样本最优参数的样本内表现（对照过拟合）
            is_res = walkforward.backtest(sub, strat.fn, wf["full_best"], costs, args.capital)
            is_m = metrics.summarize(is_res.equity, is_res.trades)
            oos_m = (metrics.summarize(oos, wf.get("trades")) if len(oos) > 2 else {})
            cmp_ = compare.compare(panel, code, strat.desc.split("：")[0], oos, costs,
                                   args.capital, trades=wf.get("trades"))
            results[(code, name)] = {
                "label": strat.desc.split("：")[0], "is": is_m, "oos": oos_m,
                "oos_eq": norm(oos) if len(oos) else pd.Series(dtype=float),
                "folds": wf["folds"], "best": wf["full_best"], "cmp": cmp_,
                "stability": wf.get("stability"), "window": cmp_.window,
                "failures": wf.get("optimize_failures") or [],
                "opt_summary": wf.get("optimize_summary"),
                "full_failures": wf.get("full_optimize_failures") or [],
                "full_summary": wf.get("full_optimize_summary") or {},
            }
            if len(oos):
                oos_by_strat.setdefault(name, {})[code] = norm(oos)
                bench_win.setdefault(code, norm(cmp_.eq_bench))
            print(f"  {name:12s} 样本内最优 {wf['full_best']}  年化 {is_m['年化收益']:+.1%} "
                  f"夏普 {is_m['夏普']:.2f} || 样本外 年化 {oos_m.get('年化收益', float('nan')):+.1%} "
                  f"夏普 {oos_m.get('夏普', float('nan')):.2f} || 同窗口基准 "
                  f"{cmp_.bench_window.get('年化收益', float('nan')):.1%} → 超额 "
                  f"{(cmp_.excess_ann or 0) * 100:+.2f}pp  ({time.time()-t1:.1f}s)")

    # ---- 图表 ----
    imgs = {}
    for code, label in ASSETS:
        if code not in panel.close.columns:
            continue
        ser = {"买入持有（全样本）": results[(code, "buy_hold")]["oos_eq"]}
        for name, _ in strats:
            r = results.get((code, name))
            if r and len(r["oos_eq"]):
                ser[r["label"]] = r["oos_eq"]
        ser = align_norm(ser)
        p = os.path.join(report.OUT_DIR, f"oos_{code}.png")
        report.line_chart(p, ser, title=f"{label}（{code}）滚动样本外净值",
                          subtitle="每年用前 3 年挑参数、只交易下一年；已扣佣金/滑点（ETF 免印花税与过户费）",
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
    if idx is not None:
        bh_rets = pd.concat({names.get(c, c): s.reindex(idx).pct_change()
                             for c, s in bench_win.items()}, axis=1).mean(axis=1, skipna=True)
        combo["三ETF等权买入持有"] = norm((1 + bh_rets.fillna(0)).cumprod())
    combo = align_norm(combo)
    p = os.path.join(report.OUT_DIR, "oos_combo.png")
    report.line_chart(p, combo, title="策略组合：三只 ETF 上的滚动样本外（等权）",
                      subtitle="每个策略先把三只标的的日收益等权平均，再复利；基准是同窗口同成本的三 ETF 等权",
                      drawdown_panel=None)
    imgs["combo"] = report.b64img(p)

    # 过拟合对照图（沪深300ETF 上双均线）
    if not args.quick:
        code, name = "510300", "ma_cross"
        r = results.get((code, name))
        if r and r["folds"] is not None:
            is_eq = norm(walkforward.backtest(compare.own(panel, code), strategies.STRATEGIES[name].fn,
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

    # 统一口径对比表（策略 vs 同窗口基准）
    cmps = [r["cmp"] for (c, k), r in results.items() if k != "buy_hold" and r.get("cmp")]
    cmp_df = compare.compare_table(cmps, names) if cmps else pd.DataFrame()
    if len(cmp_df):
        cmp_df = cmp_df.sort_values(["标的", "策略"]).reset_index(drop=True)

    # 比较窗口核对表：每只 ETF 自身历史、剔除的空行、策略与基准共同的窗口
    win_rows = []
    for code, label in ASSETS:
        if code not in panel.close.columns:
            continue
        rs = [r["cmp"] for (c, k), r in results.items()
              if c == code and k != "buy_hold" and r.get("cmp") and r["cmp"].window[0] is not None]
        if not rs:
            continue
        sub = compare.own(panel, code)
        uniq = {(c.window[0], c.window[1], c.strat.get("交易日数")) for c in rs}
        win_rows.append({
            "标的": label, "代码": code, "数据版本": panel.version,
            "自身数据起": sub.close.index[0].date(),
            "自身数据止": sub.close.index[-1].date(),
            "剔除上市前空行": int((panel.close.index < sub.close.index[0]).sum()),
            "比较窗口起": min(c.window[0] for c in rs).date(),
            "比较窗口止": max(c.window[1] for c in rs).date(),
            "交易日数": rs[0].strat.get("交易日数"),
            "初始资金": f"{args.capital / 1e4:.0f} 万",
            "成本假设": (f"佣金{costs.commission*1e4:.2f}‱（最低{costs.min_commission:.0f}元）"
                         f"+滑点{costs.slippage_bps}bp"),
            "三策略窗口是否一致": "是" if len(uniq) == 1 else f"否（{len(uniq)} 种）",
        })
    windows_df = pd.DataFrame(win_rows)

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

    # 参数稳定性
    st_rows = []
    for (code, key), r in results.items():
        st = r.get("stability")
        if key == "buy_hold" or st is None or not len(st):
            continue
        for _, x in st.iterrows():
            st_rows.append({"标的": names.get(code, code), "策略": r["label"],
                            "参数": x["参数"], "各年取值": x["各年取值"],
                            "不同取值数": x["不同取值数"], "改了几次": x["改了几次"],
                            "跳变率": x["跳变率"]})
    stab_df = pd.DataFrame(st_rows)

    # 账户连续性核对：每折「期末现金/持仓」与下一折「起始现金/持仓」必须严格相等
    cont_rows, fail_rows, opt_rows = [], [], []
    for (code, key), r in results.items():
        if key == "buy_hold" or r["folds"] is None or not len(r["folds"]):
            continue
        f = r["folds"].reset_index(drop=True)
        for i, x in f.iterrows():
            nxt = f.iloc[i + 1] if i + 1 < len(f) else None
            cash_ok = "-" if nxt is None else (
                "衔接" if abs(float(x["期末现金"]) - float(nxt["起始现金"])) < 1e-6 else "断点")
            pos_ok = "-" if nxt is None else (
                "衔接" if abs(float(x["期末持仓数"]) - float(nxt["起始持仓数"])) < 1e-9 else "断点")
            cont_rows.append({
                "标的": names.get(code, code), "策略": r["label"], "测试年": int(x["测试年"]),
                "起始日期": x["起始日期"], "期末日期": x["期末日期"],
                "起始现金": round(float(x["起始现金"]), 2), "期末现金": round(float(x["期末现金"]), 2),
                "起始持仓数": round(float(x["起始持仓数"]), 2),
                "期末持仓数": round(float(x["期末持仓数"]), 2),
                "现金衔接": cash_ok, "持仓衔接": pos_ok,
                "失败组合数": int(x.get("失败组合数") or 0),
            })
        for fail in (r.get("failures") or []):
            fail_rows.append({"标的": names.get(code, code), "策略": r["label"],
                              "折年份": fail.get("fold_year"),
                              "训练期": f"{fail.get('train_start')} ~ {fail.get('train_end')}",
                              "参数": str(fail.get("params")), "状态": fail.get("status"),
                              "异常类型": fail.get("exception_type"),
                              "原因": str(fail.get("exception_message"))[:120]})
        s = r.get("opt_summary")
        if s is not None and len(s):
            for _, x in s.iterrows():
                opt_rows.append({"标的": names.get(code, code), "策略": r["label"],
                                 "折年份": int(x["测试年"]),
                                 "训练期": f"{x['train_start']} ~ {x['train_end']}",
                                 "优化模式": x.get("optimization_mode"),
                                 "参与组合数": _num(x["total_combinations"]),
                                 "成功组合数": _num(x["successful_combinations"]),
                                 "失败组合数": _num(x["failed_combinations"]),
                                 "跳过组合数": _num(x["skipped_combinations"])})
    cont_df = pd.DataFrame(cont_rows)
    fail_df = pd.DataFrame(fail_rows)
    opt_df = pd.DataFrame(opt_rows)
    breaks = int((cont_df["现金衔接"] == "断点").sum() + (cont_df["持仓衔接"] == "断点").sum()) if len(cont_df) else 0

    # ---- HTML ----
    sections = [
        {"heading": "一句话结论",
         "text": "这套东西能跑，但跑出来的结论是<strong>不好看</strong>：把参数选择放进滚动样本外之后，"
                 "三个经典择时策略在三只宽基 ETF 上都没能稳定跑赢买入持有——"
                 "而且这次是拿<strong>同窗口、同资金、同成本</strong>的基准比出来的，不是拿全样本基准糊弄。"
                 "这不是代码写错了，这是 A股日线择时的常态。",
         "note": "本报告所有数字都扣了佣金（万2.5、最低5元）和滑点 5bp；ETF 免印花税、免过户费"
                 "（按沪深两市真实规则，不是套用股票费率）。成交按整手、一字板不可成交、T+1 处理。"},
        {"heading": "比较窗口：谁的哪一段在跟谁比",
         "text": "每只 ETF 的样本外起点由<strong>它自己有真实行情的那一天</strong>决定，不由多标的面板的日历决定。"
                 "面板取的是三只 ETF 日期的并集，510300 在上市前有 109 行、510500 有 304 行是空的——"
                 "这些空行曾经让「预热够不够 250 天」的检查被凑满，把第一折提前到标的名下还没有数据的年份。"
                 "现在先按标的自有区间裁剪（下表「剔除上市前空行」列），再滚动；窗口起点是"
                 "<strong>第一个测试年的前一个交易日</strong>（那天账户全现金 100 万，策略与基准都从这里出发），"
                 "所以 510300 是 2016-12-30 起（测试年 2017 起）、510500 是 2017-12-29 起、159915 是 2015-12-31 起。"
                 "同一只 ETF 的三个策略窗口必须完全一致（最后一列核对），基准在同窗口上重跑。",
         "tables": [("比较窗口与口径", report.table_html(
             windows_df, (), (), ("交易日数", "剔除上市前空行")))],
         "note": "「全样本基准年化」列用的也是<em>该标的自身</em>全部历史（已剔除上市前空行），"
                 "和旧版本「三只标的共用一条日历」的口径不同，数字会变——这不是改数据，是改归属。"},
        {"heading": "统一口径：策略 vs 同窗口基准（审计 S1 的修复）",
         "text": "「同窗口基准」= 用与策略<em>完全相同的起止日期、相同初始资金、相同成本</em>重跑的买入持有。"
                 "「超额年化」= 策略年化 − 同窗口基准年化。最后一列的全样本基准只作参考："
                 "它包含了标的上市前的空区间，拿来跟样本外策略比会系统性低估基准。",
         "tables": [("策略与基准同口径对比", report.table_html(
             cmp_df, ("样本外年化", "同窗口基准年化", "超额年化", "样本外回撤", "同窗口基准回撤", "全样本基准年化"),
             ("样本外夏普", "同窗口基准夏普", "年化换手")))],
         "images": [(imgs.get("combo"), "三只 ETF 等权后的策略 vs 同窗口基准（滚动样本外）")] if imgs.get("combo") else []},
        {"heading": "样本内 vs 样本外",
         "text": "「样本内」= 在全部历史上事后挑最优参数，参考价值有限；「样本外」= 逐年滚动，"
                 "每年的参数只来自此前 3 年（预热数据不参与打分）。",
         "tables": [("三只宽基 ETF × 三个策略", report.table_html(summary, pct, num))]},
        {"heading": "过拟合长什么样",
         "text": "同一策略、同一份数据，只改参数选择方式，两条曲线可以差出这么多。左边这条用的是"
                 "「回头看哪个参数最好」，任何写回测的人都能画出这种线；右边这条才是未来能拿到的。",
         "images": [(imgs.get("overfit"), "沪深300ETF 双均线：样本内最优 vs 滚动样本外")] if imgs.get("overfit") else []},
        {"heading": "逐标的明细",
         "text": "每张图里最高的一条是买入持有（全样本归一），其余是各策略的滚动样本外。"
                 "注意 2015 和 2018 两段——择时策略的价值通常体现在那里，但代价是踏空与成本。",
         "images": [(imgs.get(f"oos_{c}"), f"{l}（{c}）滚动样本外净值") for c, l in ASSETS if imgs.get(f"oos_{c}")]},
        {"heading": "账户连续性：跨折继承现金与持仓（P0-4 / R1）",
         "text": "样本外不是「每年开一个新账户」，而是<strong>同一个账户</strong>被一条连续的目标权重时间轴驱动："
                 "第 y 年的参数在「测试年前最后一个交易日收盘」产生信号、在「测试年第一个交易日开盘」成交，"
                 "现金、持仓、T+1 可卖数量全部从上一年继承下来。下表每一折都核对"
                 "「上一折期末现金/持仓 = 下一折起始现金/持仓」，出现断点会直接在「衔接」列暴露出来。",
         "tables": [("逐折账户状态", report.table_html(
             cont_df, ("起始现金", "期末现金", "起始持仓数", "期末持仓数"), (), ("测试年",)))] if len(cont_df) else [],
         "note": f"断点 {breaks} 处（应为 0）。起始值取的是「测试年开始前一天收盘」的账户状态，"
                 "所以相邻两折必然严格相等；样本外净值的第一条也是这一天（全现金），"
                 "基准从同一天、同样全现金开始。"},
        {"heading": "参数优化失败披露（P0-4 / P0-4.1 · R7）",
         "text": f"本轮逐折优化共记录 {int(opt_df['失败组合数'].sum()) if len(opt_df) else 0} 个失败组合。"
                 "旧实现用 `except Exception: continue` 把它们悄悄丢掉，等于在一个不完整的候选集里挑参数；"
                 "现在每折不覆盖地留下「折年份 / 训练窗 / 参数 / 异常类型 / 原因」，"
                 "并单独给出参与、成功、失败、跳过的组合数。全样本优化与逐折优化分开统计，不混用。",
         "tables": ([("逐折优化计数", report.table_html(opt_df, (), ("参与组合数", "成功组合数",
                                                                    "失败组合数", "跳过组合数"),
                                                        ("折年份",)))] if len(opt_df) else [])
                   + ([("失败的参数组合", report.table_html(fail_df, (), (), ()))] if len(fail_df) else []),
         "note": "失败数为 0 说明本轮所有参数组合都成功算完；非 0 时结论只在「剩下的组合」里成立，必须这样引用。"},
        {"heading": "参数稳定性（审计 S3 的修复）",
         "text": "看「各年取值」就知道样本外为什么失效：同一策略相邻年份选出来的参数经常跳变。"
                 "跳变率越高，说明这个参数越像是噪声，而不是信号。",
         "tables": [("参数随折变化", report.table_html(stab_df, (), ("不同取值数", "改了几次"), ()))] if len(stab_df) else []},
        {"heading": "逐年参数与结果",
         "text": "收益按日收益连乘计算（不再用首尾净值相除，那会漏掉每年第一个交易日的盈亏）。",
         "tables": [("逐年明细", report.table_html(yearly_df, ("样本外收益",), ("样本内夏普", "样本外夏普"), ("测试年",)))] if len(yearly_df) else []},
        {"heading": "这套框架现在能做什么、不能做什么",
         "text": "能：换标的、加策略、改成本假设重跑；任何策略只要返回目标权重矩阵就能进来；"
                 "滚动样本外会自动给出「可复现」的评估；基准自动同窗口同成本对齐。"
                 "不能：A股个股（缺历史成分股名单，会有幸存者偏差）、盘中数据、融券做空、"
                 "分红除权的极端情形、大资金冲击成本。",
         "warn": True,
         "note": "上面的结论只对「日线、只做多、宽基 ETF」这一种设定成立。要判断一个策略能不能上实盘，"
                 "还需要它在这套框架里连续 3 年样本外为正、超额稳定，并且交易逻辑有经济学解释。"},
    ]
    meta = {
        "数据": f"东方财富日线（前复权），数据版本 {panel.version}",
        "区间": f"{panel.close.index[0].date()} ~ {panel.close.index[-1].date()}",
        "成本": "佣金万2.5（最低5元）+ 滑点5bp；ETF 免印花税/过户费，股票印花税万5+过户费十万分之一",
        "生成时间": time.strftime("%Y-%m-%d %H:%M"),
    }
    out = report.html_report(os.path.join(report.OUT_DIR, "index.html"),
                             "A股量化研究：最小可行闭环", sections, meta)
    print(f"\n报告 -> {out}   （总耗时 {time.time()-t0:.1f}s）")

    # 同时落一份 CSV 便于核对
    summary.to_csv(os.path.join(report.OUT_DIR, "summary.csv"), index=False, encoding="utf-8-sig")
    if len(windows_df):
        windows_df.to_csv(os.path.join(report.OUT_DIR, "windows.csv"), index=False, encoding="utf-8-sig")
    if len(cmp_df):
        cmp_df.to_csv(os.path.join(report.OUT_DIR, "compare.csv"), index=False, encoding="utf-8-sig")
    if len(yearly_df):
        yearly_df.to_csv(os.path.join(report.OUT_DIR, "yearly.csv"), index=False, encoding="utf-8-sig")
    if len(stab_df):
        stab_df.to_csv(os.path.join(report.OUT_DIR, "stability.csv"), index=False, encoding="utf-8-sig")
    if len(cont_df):
        cont_df.to_csv(os.path.join(report.OUT_DIR, "continuity.csv"), index=False, encoding="utf-8-sig")
    if len(opt_df):
        opt_df.to_csv(os.path.join(report.OUT_DIR, "optimize_summary.csv"), index=False,
                      encoding="utf-8-sig")
    if len(fail_df):
        fail_df.to_csv(os.path.join(report.OUT_DIR, "optimize_failures.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
