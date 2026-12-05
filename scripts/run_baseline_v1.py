"""执行研究基准 v1 的 27 格实验（3 策略 × 3 ETF × 3 成本档）。

严格按 research/PROTOCOL-V1.md（v1.2.1）执行，不改 quant/、不扩网格、不换策略。

用法：
    python scripts/run_baseline_v1.py            # 全量 27 格
    python scripts/run_baseline_v1.py --no-chart # 不画图，只出 CSV/MD（调试用）
"""

from __future__ import annotations

import argparse
import dataclasses
import html as _html
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scripts.baseline_v1 as bv  # noqa: E402
from quant import compare, pipeline, report, strategies  # noqa: E402
from quant.engine import Costs  # noqa: E402
import quant.walkforward as wfmod  # noqa: E402

CAPITAL = 1_000_000.0
RF = 0.02
DATA_VERSION = "v2"
# 协议 §2.1 把样本窗口冻在 2026-11-27 收盘。本地 v2 快照此后还会自然增长
# （写作时已到 2026-12-04），所以这里显式截断到冻结末端，否则 n 会多一个月、
# 与冻结的 MDE 表对不上。这只是执行冻结口径，不是看结果后改规则。
WINDOW_END = "2026-11-27"
CODES = [("510300", "沪深300ETF"), ("510500", "中证500ETF"), ("159915", "创业板ETF")]
STRATS = ["ma_cross", "donchian", "ts_momentum"]
STRAT_NAME = {"ma_cross": "双均线", "donchian": "唐奇安通道", "ts_momentum": "时序动量"}
TIERS = list(bv.COST_TIERS)
OUT_CSV = os.path.join(ROOT, "reports", "baseline_v1.csv")
OUT_HTML = os.path.join(ROOT, "reports", "baseline_v1.html")
OUT_MD = os.path.join(ROOT, "research", "RESULTS-V1.md")
IMG_DIR = os.path.join(ROOT, "reports", "img", "baseline_v1")


# --------------------------------------------------------------------------- #
# 逐笔统计（FIFO 配对，只做事后分析）
# --------------------------------------------------------------------------- #
def trade_stats(trades: pd.DataFrame) -> dict:
    if trades is None or len(trades) == 0:
        return {"笔数": 0, "配对次数": 0, "胜率": np.nan, "盈亏比": np.nan}
    t = trades.copy()
    t["date"] = pd.to_datetime(t["date"])
    t = t.sort_values("date")
    lots: list[dict] = []
    pnls: list[float] = []
    for _, r in t.iterrows():
        qty = float(r["qty"])
        px = float(r["price"])
        fee = float(r.get("fee") or 0.0)
        if qty <= 0:
            continue
        if r["side"] == "BUY":
            lots.append({"qty": qty, "px": px, "fee": fee})
            continue
        remain = qty
        sell_fee = fee
        while remain > 1e-9 and lots:
            lot = lots[0]
            take = min(remain, lot["qty"])
            buy_fee = lot["fee"] * (take / lot["qty"]) if lot["qty"] else 0.0
            pnl = take * (px - lot["px"]) - buy_fee - sell_fee * (take / qty)
            pnls.append(pnl)
            lot["qty"] -= take
            lot["fee"] -= buy_fee
            remain -= take
            if lot["qty"] <= 1e-9:
                lots.pop(0)
    if not pnls:
        return {"笔数": len(t), "配对次数": 0, "胜率": np.nan, "盈亏比": np.nan}
    a = np.array(pnls)
    wins = a[a > 0]
    losses = a[a < 0]
    payoff = (wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else np.nan
    return {"笔数": len(t), "配对次数": len(a), "胜率": len(wins) / len(a), "盈亏比": payoff}


# --------------------------------------------------------------------------- #
# 单格
# --------------------------------------------------------------------------- #
def run_cell(panel, code, label, skey, tier, capture_tables=None, make_chart=True):
    costs = Costs(slippage_bps=float(tier))
    strat = strategies.STRATEGIES[skey]
    sub = compare.own(panel, code)

    if capture_tables is None:
        wf = wfmod.walk_forward(sub, strat, costs, capital=CAPITAL)
        fold_tables = []
    else:
        orig = wfmod.optimize
        captured: list[pd.DataFrame] = []

        def patched(*a, **k):  # noqa: ANN001
            best, metric, tbl = orig(*a, **k)
            captured.append(tbl)
            return best, metric, tbl

        wfmod.optimize = patched
        try:
            wf = wfmod.walk_forward(sub, strat, costs, capital=CAPITAL)
        finally:
            wfmod.optimize = orig
        # 最后一表是全样本优化，不属于任何折
        fold_tables = captured[: len(wf["plan"])]

    if wf["oos_equity"] is None or len(wf["oos_equity"]) < 30:
        raise RuntimeError(f"{code}/{skey}/{tier}bp 没有可用的样本外序列")

    cmp = compare.compare(panel, code, STRAT_NAME[skey], wf["oos_equity"], costs,
                          capital=CAPITAL, trades=wf.get("trades"))
    d = bv.monthly_active(cmp.eq_strat, cmp.eq_bench)
    h = bv.hac_t(d)
    sigma_m = float(d.std(ddof=1))
    p = bv.one_sided_p(h["t"])
    mde_iid = bv.mde_annual(sigma_m, h["n"])
    mde_h = bv.mde_hac(sigma_m, h["sigma_lr"], h["n"])
    ci = bv.bootstrap_mean_ci(d)
    cagr_s = float(cmp.strat.get("年化收益", np.nan))
    cagr_b = float(cmp.bench_window.get("年化收益", np.nan))
    ts = trade_stats(wf.get("trades"))
    folds = wf["folds"]

    chart = None
    if make_chart:
        os.makedirs(IMG_DIR, exist_ok=True)
        path = os.path.join(IMG_DIR, f"{code}_{skey}_{int(tier)}.png")
        # 净值归一后再画：绝对金额作为 y 轴刻度既难读、标签也会互相压住；
        # 回撤不画子图（`report.line_chart` 的子图会盖住日期刻度），数值在表里给。
        base_s = float(cmp.eq_strat.iloc[0])
        base_b = float(cmp.eq_bench.iloc[0])
        ser = {"策略": cmp.eq_strat / base_s, "同窗口基准": cmp.eq_bench / base_b}
        report.line_chart(
            path, ser,
            title=f"{label} · {STRAT_NAME[skey]} · 滑点 {int(tier)}bp",
            subtitle=f"样本外 {cmp.window[0].date()} ~ {cmp.window[1].date()}；"
                     f"同窗口同成本基准；月数 n={h['n']}；"
                     f"最大回撤 {float(cmp.strat.get('最大回撤', float('nan'))) * 100:.1f}%",
            width=1000, height=430,
        )
        chart = path

    return {
        "标的": label, "代码": code, "策略": STRAT_NAME[skey], "策略键": skey,
        "成本档bp": float(tier),
        "数据版本": DATA_VERSION,
        "窗口起": cmp.window[0].date(), "窗口止": cmp.window[1].date(),
        "交易日数": int(cmp.strat.get("交易日数", 0)),
        "n月": int(h["n"]),
        "sigma_m": sigma_m,
        "sigma_lr_ratio": (h["sigma_lr"] / sigma_m) if sigma_m else np.nan,
        "HAC_L": int(h["lags"]),
        "HAC_t": float(h["t"]),
        "HAC_p": p,
        "主动均值月度": float(h["mean"]),
        "策略CAGR": cagr_s, "基准CAGR": cagr_b, "CAGR差": cagr_s - cagr_b,
        "MDE_IID": mde_iid, "MDE_HAC": mde_h,
        "CI_lo": ci["lo"], "CI_hi": ci["hi"],
        "笔数": ts["笔数"], "配对次数": ts["配对次数"],
        "胜率": ts["胜率"], "盈亏比": ts["盈亏比"],
        "年化换手": float(cmp.strat.get("年化换手", np.nan)),
        "夏普": float(cmp.strat.get("夏普", np.nan)),
        "最大回撤": float(cmp.strat.get("最大回撤", np.nan)),
        "fold_tables": fold_tables,
        "folds": folds,
        "stability": wf.get("stability"),
        "optimize_mode": list(wf["folds"].get("优化模式", [])) if len(wf["folds"]) else [],
        "n_failures": int(sum(int(x or 0) for x in wf["folds"].get("失败组合数", []))) if len(wf["folds"]) else 0,
        "chart": chart,
    }


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
def fmt_pct(x) -> str:
    return "—" if not np.isfinite(x) else f"{x * 100:.2f}%"


def fmt_num(x, nd: int = 3) -> str:
    return "—" if not np.isfinite(x) else f"{x:.{nd}f}"


def heatmap_html(tables: list[pd.DataFrame], keys: list[str], metric: str = "夏普") -> str:
    """折内训练窗打分的参数热力图（只用训练窗，协议 §8）。"""
    if not tables:
        return "<p class='note'>本格没有可用的折内训练窗表（外部参数或优化失败），不生成热力图。</p>"
    frames = []
    for t in tables:
        if t is None or len(t) == 0:
            continue
        frames.append(t[list(keys) + [metric]].copy())
    if not frames:
        return "<p class='note'>折内训练窗表为空，不生成热力图。</p>"
    allr = pd.concat(frames, ignore_index=True)
    agg = allr.groupby(list(keys), as_index=False)[metric].mean()
    r1, r2 = keys[0], keys[1]
    pivot = agg.pivot(index=r1, columns=r2, values=metric).sort_index(ascending=False)
    vals = pivot.to_numpy(dtype=float)
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    rng = (hi - lo) or 1.0
    head = "<tr><th>" + _html.escape(r1) + " \\ " + _html.escape(r2) + "</th>" + \
           "".join(f"<th>{c}</th>" for c in pivot.columns) + "</tr>"
    body = []
    for i, idxv in enumerate(pivot.index):
        tds = [f"<th>{idxv}</th>"]
        for j, col in enumerate(pivot.columns):
            v = pivot.iloc[i, j]
            if not np.isfinite(v):
                tds.append("<td class='r'>—</td>")
                continue
            a = 0.10 + 0.62 * (v - lo) / rng
            tds.append(f"<td class='r' style='background:rgba(37,99,235,{a:.2f})'>{v:.3f}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return ("<p class='note'>每格是「该参数组合在各折训练窗（3 年、不含预热）上的平均夏普」，"
            "只用训练数据打分，与样本外无关。</p>"
            f"<table><thead>{head}</thead><tbody>{''.join(body)}</tbody></table>")


def summary_frame(rows: list[dict]) -> pd.DataFrame:
    cols = ["标的", "代码", "策略", "成本档bp", "窗口起", "窗口止", "交易日数", "n月",
            "策略CAGR", "基准CAGR", "CAGR差", "HAC_t", "HAC_p", "Holm调整后p",
            "Holm拒绝", "A/B/C", "sigma_m", "sigma_lr_ratio", "MDE_IID", "MDE_HAC"]
    df = pd.DataFrame(rows)
    return df[cols]


def render_html(rows: list[dict], stop_step, meta: dict, out_path: str):
    sdf = summary_frame(rows)
    disp = sdf.copy()
    for c in ("策略CAGR", "基准CAGR", "CAGR差", "MDE_IID", "MDE_HAC"):
        disp[c] = disp[c].map(fmt_pct)
    for c in ("sigma_m",):
        disp[c] = disp[c].map(lambda x: fmt_pct(x))
    for c in ("sigma_lr_ratio", "HAC_t", "HAC_p", "Holm调整后p"):
        disp[c] = disp[c].map(lambda x: fmt_num(x, 3))
    disp["成本档bp"] = disp["成本档bp"].map(lambda x: f"{int(x)}")
    tbl_summary = report.table_html(disp)

    sections: list[dict] = []
    sections.append({
        "heading": "0. 一句话结论",
        "text": meta["headline"],
        "tables": [("27 格总表（9 格 × 3 成本档；Holm 判定只认 5bp 主档）", tbl_summary)],
    })
    sections.append({
        "heading": "1. 判定口径（协议 v1.2.1 摘要）",
        "text": (
            "主检验：月度主动收益 D_t = R_strategy − R_benchmark 的 HAC(Newey–West) 单侧 t 检验，"
            "p = 1 − Φ(t_HAC)（渐近标准正态）；9 格构成一个检验族，用 Holm–Bonferroni 阶梯，"
            "判定看调整后 p 值 p_adj ≤ 0.05，而 0.05/9 = 0.00556 只是第一步的门槛。"
            "A 级 = 5bp 被 Holm 拒绝且 10bp 的 CAGR 差为正；10bp 只查方向、不要求显著；20bp 只作压力测试。"
            "bootstrap 只给「年化算术主动收益区间」，不参与判定。"
        ),
        "tables": [("Holm 阶梯", report.table_html(pd.DataFrame([
            {"项": "检验族大小 m", "值": str(bv.FAMILY_SIZE)},
            {"项": "首步门槛 0.05/m", "值": f"{0.05 / bv.FAMILY_SIZE:.5f}"},
            {"项": "阶梯卡在第几步（1 起，None=全过）", "值": "—" if stop_step is None else str(stop_step)},
            {"项": "HAC 滞后 L（各格）", "值": "按 L = floor(4·(n/100)^(2/9))"},
        ])))],
    })

    for r in rows:
        h = f"2.{rows.index(r) + 1} {r['标的']} · {r['策略']} · {int(r['成本档bp'])}bp"
        info = pd.DataFrame([
            {"指标": "比较窗口", "值": f"{r['窗口起']} ~ {r['窗口止']}（{r['交易日数']} 个交易日）"},
            {"指标": "完整月数 n", "值": str(r["n月"])},
            {"指标": "策略 CAGR / 基准 CAGR", "值": f"{fmt_pct(r['策略CAGR'])} / {fmt_pct(r['基准CAGR'])}"},
            {"指标": "CAGR 差（经济量，不参与显著性）", "值": fmt_pct(r["CAGR差"])},
            {"指标": "月度主动收益均值", "值": fmt_pct(r["主动均值月度"])},
            {"指标": "σ_m（月度样本标准差）", "值": fmt_pct(r["sigma_m"])},
            {"指标": "σ_LR/σ_m（HAC 长期方差倍数）", "值": fmt_num(r["sigma_lr_ratio"], 3)},
            {"指标": "HAC t / L", "值": f"{fmt_num(r['HAC_t'], 3)} / {r['HAC_L']}"},
            {"指标": "单侧 p（渐近正态）", "值": fmt_num(r["HAC_p"], 4)},
            {"指标": "Holm 调整后 p（仅 5bp 参与判定）", "值": fmt_num(r["Holm调整后p"], 4)
                if np.isfinite(r["Holm调整后p"]) else "—（非主档，只作附录）"},
            {"指标": "Holm 拒绝", "值": "是" if r["Holm拒绝"] else "否"},
            {"指标": "IID 规划 MDE / HAC 实际 MDE（年化）",
             "值": f"{fmt_pct(r['MDE_IID'])} / {fmt_pct(r['MDE_HAC'])}"},
            {"指标": "年化算术主动收益区间（bootstrap 95%，仅参考）",
             "值": f"[{fmt_pct(r['CI_lo'])}, {fmt_pct(r['CI_hi'])}]"},
            {"指标": "逐笔：笔数 / 配对 / 胜率 / 盈亏比",
             "值": f"{r['笔数']} / {r['配对次数']} / {fmt_pct(r['胜率'])} / {fmt_num(r['盈亏比'], 2)}"},
            {"指标": "年化换手 / 夏普 / 最大回撤",
             "值": f"{fmt_num(r['年化换手'], 2)}× / {fmt_num(r['夏普'], 2)} / {fmt_pct(r['最大回撤'])}"},
            {"指标": "A/B/C 等级", "值": f"{r['A/B/C']} — {bv.GRADE_TEXT[r['A/B/C']]}"},
        ])
        tables = [("本格指标", report.table_html(info))]
        images = []
        if r.get("chart"):
            images.append((r["chart"], "样本外净值（对数轴）与策略回撤"))
        f = r.get("folds")
        if f is not None and len(f):
            fold_disp = f.copy()
            for c in ("样本外收益", "样本外夏普", "样本内夏普"):
                if c in fold_disp:
                    fold_disp[c] = fold_disp[c].map(lambda x: fmt_num(x, 3))
            keep = [c for c in ("测试年", "参数", "优化模式", "样本内夏普", "样本外收益",
                                "样本外夏普", "起始现金", "期末现金", "起始持仓数", "期末持仓数",
                                "失败组合数") if c in fold_disp]
            tables.append(("折表（连续账户：相邻折的期末现金/持仓 = 下一折起始）",
                           report.table_html(fold_disp[keep])))
        st = r.get("stability")
        if st is not None and len(st):
            tables.append(("参数稳定性（跳变率 = 改参数次数 / 可比较折数）",
                           report.table_html(st)))
        if r.get("fold_tables"):
            keys = list(strategies.STRATEGIES[r["策略键"]].grid.keys())
            tables.append(("参数热力图（仅训练窗打分）", heatmap_html(r["fold_tables"], keys)))
        sections.append({"heading": h, "text": "", "tables": tables, "images": images})

    sections.append({
        "heading": "3. 与判定无关、但必须一起看的东西",
        "text": (
            "统计功效：见每格的 IID 规划 MDE 与 HAC 实际 MDE。若 MDE 远大于观测到的 CAGR 差，"
            "那么「不显著」是样本长度问题，不能读成「策略无效」；反过来，显著也只说明"
            "「当前样本下与 0 有差异」，不说明未来可复制。"
            "本报告没有独立的样本外留出段——2016–2026 已被反复看过，见协议 §9。"
        ),
        "tables": [],
    })
    report.html_report(out_path, "研究基准 v1 · 27 格实验结果", sections, meta={
        "数据版本": DATA_VERSION,
        "协议": f"research/PROTOCOL-V1.md（{bv.PROTOCOL_VERSION}）",
        "资金": f"{CAPITAL:,.0f} 元",
        "无风险利率": f"{RF:.0%}/年",
        "成本": "滑点 5/10/20bp（单边）+ 佣金万2.5（最低5元）；ETF 免印花税/过户费",
        "生成时间": meta["now"],
        "运行耗时": meta["elapsed"],
    })


def render_md(rows: list[dict], stop_step, meta: dict, out_path: str):
    sdf = summary_frame(rows)
    primary = [r for r in rows if r["成本档bp"] == bv.PRIMARY_TIER]
    grades = {g: sum(1 for r in primary if r["A/B/C"] == g) for g in "ABC"}
    rejected = [r for r in primary if r["Holm拒绝"]]

    lines: list[str] = []
    lines.append("# 研究基准 v1 · 结果（RESULTS-V1）\n")
    lines.append(f"> 协议：`research/PROTOCOL-V1.md`（{bv.PROTOCOL_VERSION}）｜数据版本 {DATA_VERSION}｜"
                 f"资金 {CAPITAL:,.0f} 元｜rf={RF:.0%}｜生成于 {meta['now']}，运行 {meta['elapsed']}\n")
    lines.append("## 0. 结论摘要\n")
    lines.append(meta["headline"] + "\n")
    lines.append("| 等级 | 格子数（5bp 主档，共 9 格） | 含义 |")
    lines.append("|---|---|---|")
    for g in "ABC":
        lines.append(f"| {g} | {grades[g]} | {bv.GRADE_TEXT[g]} |")
    lines.append("")
    lines.append(f"Holm 阶梯：9 个原始 p 升序后，"
                 + ("全部通过" if stop_step is None else f"卡在第 {stop_step} 步")
                 + "。\n")

    lines.append("## 1. 27 格总表\n")
    lines.append("> 成本档只影响「5bp 主检验 / 10bp 方向 / 20bp 压力」三种角色；"
                 "Holm 判定只在 5bp 档执行。\n")
    head = ("| 标的 | 策略 | 成本 | 窗口 | 交易日 | n月 | 策略CAGR | 基准CAGR | CAGR差 | "
            "HAC t | p | p_adj | 拒绝 | 等级 |")
    lines.append(head)
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['标的']} | {r['策略']} | {int(r['成本档bp'])}bp | "
            f"{r['窗口起']}~{r['窗口止']} | {r['交易日数']} | {r['n月']} | "
            f"{fmt_pct(r['策略CAGR'])} | {fmt_pct(r['基准CAGR'])} | {fmt_pct(r['CAGR差'])} | "
            f"{fmt_num(r['HAC_t'], 3)} | {fmt_num(r['HAC_p'], 4)} | "
            + (f"{fmt_num(r['Holm调整后p'], 4)}" if np.isfinite(r["Holm调整后p"]) else "—")
            + f" | {'是' if r['Holm拒绝'] else '否'} | {r['A/B/C']} |")
    lines.append("")

    lines.append("## 2. Q1–Q4\n")
    lines.append(f"**Q1（有没有格通过预注册门槛）**：5bp 主档 9 格里 "
                 f"A 级 {grades['A']} 格、B 级 {grades['B']} 格、C 级 {grades['C']} 格。"
                 + ("没有任何一格通过 Holm 校正。" if not rejected else
                    "被 Holm 拒绝的是：" + "；".join(f"{r['标的']}/{r['策略']}"
                                                 f"（p={r['HAC_p']:.4f}, p_adj={r['Holm调整后p']:.4f}）"
                                                 for r in rejected) + "。")
                 + "\n")
    mde = np.nanmedian([r["MDE_HAC"] for r in primary])
    lines.append(f"**Q2（要多大样本/效应才能分辨）**：5bp 档 HAC 实际 MDE 的中位数是 {mde * 100:.1f}%/年"
                 f"（按各格实测 σ_m 与 σ_LR/σ_m 计算）。也就是说，任何一个低于这个量级的优势，"
                 f"在 8–11 年样本上都不可能有 80% 功效被检出。\n")
    lines.append("**Q3（成本）**：10bp 档只查方向。")
    flip = []
    for code, label in CODES:
        for skey in STRATS:
            a = next(r for r in rows if r["代码"] == code and r["策略键"] == skey and r["成本档bp"] == 5.0)
            b = next(r for r in rows if r["代码"] == code and r["策略键"] == skey and r["成本档bp"] == 10.0)
            if (a["CAGR差"] > 0) != (b["CAGR差"] > 0):
                flip.append(f"{label}/{STRAT_NAME[skey]}（5bp {fmt_pct(a['CAGR差'])} → 10bp {fmt_pct(b['CAGR差'])}）")
    lines.append(("方向在 5bp→10bp 之间翻转的有 " + str(len(flip)) + " 格" +
                  ("：" + "；".join(flip) if flip else "") + "。"
                  "方向翻转只说明成本敏感，不构成显著性结论。") + "\n")
    # 算术均值与几何收益的符号背离：波动拖累的直接证据，不构成任何等级的豁免
    sign_flip = []
    for r in primary:
        if np.isfinite(r["HAC_t"]) and np.isfinite(r["CAGR差"]):
            if (r["HAC_t"] > 0) != (r["CAGR差"] > 0):
                sign_flip.append(
                    f"{r['标的']}/{r['策略']}（月度算术均值 {r['主动均值月度'] * 100:+.2f}%/月、"
                    f"t={r['HAC_t']:+.2f}，却 CAGR 差 {fmt_pct(r['CAGR差'])}）")
    if sign_flip:
        lines.append("**符号背离（必读）**：以下格子的 CAGR 差方向与月度算术主动收益方向相反，"
                     "说明几何收益被波动拖累："
                     + "；".join(sign_flip)
                     + "。按协议 §4.1，显著性只看月度算术均值与 HAC t，CAGR 差只作经济量，"
                     "所以这类格子不能因为 CAGR 差为正就算赢。\n")
    def _jump(s) -> float:
        """`stability["跳变率"]` 是 "25%" 这种展示字符串（引擎只读、不作改动的模块不允许动）。"""
        try:
            return float(str(s).rstrip("%")) / 100.0
        except (TypeError, ValueError):
            return float("nan")

    jumps = [np.nanmean([_jump(v) for v in r["stability"]["跳变率"]]) for r in primary
             if r.get("stability") is not None and len(r["stability"])]
    lines.append(f"**Q4（参数邻域是否平滑）**：5bp 档各格参数跳变率均值 {np.nanmean(jumps) * 100:.0f}%"
                 f"（改参数次数 / 可比较折数）。跳变率高说明每年挑出来的参数不稳定，"
                 f"热力图可以看形状：平滑但无效 = 信号真实而弱；不平滑 = 噪声。\n")

    lines.append("## 3. 不能下的结论\n")
    lines.append("- 不能把「某格 A 级」读成「该策略未来能赚钱」：样本是 2016–2026，且此前已看过这九格。\n"
                 "- 不能把不显著读成「策略无效」：MDE 中位数远大于多数观测效应，不显著可能只是样本不够。\n"
                 "- 不能用 10bp/20bp 的正负去改写 5bp 的显著性结论。\n"
                 "- 不能把 bootstrap 区间当成 CAGR 差的置信区间（它是年化算术主动收益区间）。\n")

    lines.append("## 4. 异常记录\n")
    anomalies = meta["anomalies"]
    if anomalies:
        for a in anomalies:
            lines.append(f"- {a}")
    else:
        lines.append("- 无：27 格全部正常运行，无缺失值、无全失败折、无跳过。")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# --------------------------------------------------------------------------- #
# 交叉核对
# --------------------------------------------------------------------------- #
def crosscheck(rows: list[dict], out_csv: str, out_html: str, out_md: str,
               expected_rows: int = 27) -> list[str]:
    problems: list[str] = []
    df = pd.read_csv(out_csv, dtype={"代码": str})
    if len(df) != expected_rows:
        problems.append(f"CSV 行数 {len(df)} != {expected_rows}")
    html = open(out_html, encoding="utf-8").read()
    md = open(out_md, encoding="utf-8").read()
    for r in rows:
        p = f"{r['HAC_p']:.4f}"
        diff = fmt_pct(r["CAGR差"])
        tag = f"{r['标的']} · {r['策略']} · {int(r['成本档bp'])}bp"
        if tag not in html:
            problems.append(f"HTML 缺少格标题：{tag}")
        if p not in html:
            problems.append(f"HTML 缺少 {tag} 的 p={p}")
        row = df[(df["代码"].astype(str).str.zfill(6) == str(r["代码"]).zfill(6))
                 & (df["策略"] == r["策略"])
                 & (df["成本档bp"] == r["成本档bp"])]
        if len(row) != 1:
            problems.append(f"CSV 中 {tag} 命中 {len(row)} 行")
            continue
        if abs(float(row.iloc[0]["HAC_p"]) - r["HAC_p"]) > 1e-9:
            problems.append(f"CSV/内存 p 不一致：{tag}")
        if abs(float(row.iloc[0]["CAGR差"]) - r["CAGR差"]) > 1e-9:
            problems.append(f"CSV/内存 CAGR 差不一致：{tag}")
    for g in "ABC":
        if f"| {g} |" not in md:
            problems.append(f"RESULTS 缺少等级行 {g}")
    if "27 格" not in html or "27 格" not in md:
        problems.append("HTML/RESULTS 未出现「27 格」字样")
    return problems


# --------------------------------------------------------------------------- #
def truncate_panel(panel, end: str):
    """把面板日历截到 `end`（含）。`load_panel` 的 end 只影响取数请求，不改并集日历。"""
    keep = panel.close.index <= pd.Timestamp(end)
    return dataclasses.replace(
        panel,
        close=panel.close.loc[keep], open=panel.open.loc[keep],
        high=panel.high.loc[keep], low=panel.low.loc[keep],
        volume=panel.volume.loc[keep],
    )


# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-chart", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    print(f"协议 {bv.PROTOCOL_VERSION}｜数据版本 {DATA_VERSION}｜27 格 = 3 策略 × 3 ETF × 3 成本档")
    codes = [c for c, _ in CODES]
    panel = pipeline.load_checked_panel(codes, "2010-01-01", WINDOW_END)
    panel = truncate_panel(panel, WINDOW_END)
    raw_last = panel.close.index[-1]
    if str(raw_last.date()) > WINDOW_END:
        raise SystemExit(f"面板末端 {raw_last.date()} 晚于协议冻结窗口 {WINDOW_END}，拒绝运行")
    print(f"面板：{len(panel.close)} 个交易日（{panel.close.index[0].date()} ~ "
          f"{raw_last.date()}，已按协议冻结在 {WINDOW_END}），版本 {panel.version}；"
          f"validation blocking={len(getattr(panel, 'blocking', []))}")

    rows: list[dict] = []
    for tier in TIERS:
        for code, label in CODES:
            for skey in STRATS:
                capture = [] if tier == bv.PRIMARY_TIER else None
                r = run_cell(panel, code, label, skey, tier,
                             capture_tables=capture,
                             make_chart=not args.no_chart)
                rows.append(r)
                print(f"  {label:10s} {STRAT_NAME[skey]:6s} {int(tier):>2d}bp  "
                      f"CAGR {r['策略CAGR'] * 100:6.2f}% vs 基准 {r['基准CAGR'] * 100:6.2f}%  "
                      f"差 {r['CAGR差'] * 100:6.2f}pp  n={r['n月']}  "
                      f"t={r['HAC_t']:.2f} p={r['HAC_p']:.4f}")

    # Holm：只用 5bp 主档的 9 个 p
    primary = [r for r in rows if r["成本档bp"] == bv.PRIMARY_TIER]
    ladder = bv.holm_ladder([r["HAC_p"] for r in primary])
    for r, padj, rej in zip(primary, ladder["p_adj"], ladder["rejected"]):
        r["Holm调整后p"] = float(padj)
        r["Holm拒绝"] = bool(rej)
    for r in rows:
        if r["成本档bp"] != bv.PRIMARY_TIER:
            r["Holm调整后p"] = np.nan
            r["Holm拒绝"] = False
    # A/B/C：每格要在**同一标的同一策略**的 10bp 档上取 CAGR 方向
    for r in rows:
        ten = next(x for x in rows if x["代码"] == r["代码"]
                   and x["策略键"] == r["策略键"] and x["成本档bp"] == 10.0)
        r["A/B/C"] = bv.classify(bool(r["Holm拒绝"]), float(ten["CAGR差"]))

    n_rej = sum(1 for r in primary if r["Holm拒绝"])
    n_a = sum(1 for r in primary if r["A/B/C"] == "A")
    headline = (
        f"27 格（9 格 × 3 成本档）已全部跑完。5bp 主档 9 个假设中，Holm 校正后 "
        f"{n_rej} 格被拒绝，A 级 {n_a} 格。"
        + ("这说明在当前 2016–2026 样本上，现有三个策略族没有任何一格的超额能通过预注册门槛。"
           if n_rej == 0 else
           "通过 Holm 的格子见总表；仍须结合 MDE 与样本外限制解读。")
    )

    anomalies: list[str] = []
    for r in rows:
        if r["n月"] < 24:
            anomalies.append(f"{r['标的']}/{r['策略']}/{int(r['成本档bp'])}bp 的月数只有 {r['n月']}，不足两年")
        if not np.isfinite(r["策略CAGR"]) or not np.isfinite(r["基准CAGR"]):
            anomalies.append(f"{r['标的']}/{r['策略']}/{int(r['成本档bp'])}bp 的 CAGR 非法")
        if r["n_failures"]:
            anomalies.append(f"{r['标的']}/{r['策略']}/{int(r['成本档bp'])}bp 有 {r['n_failures']} 个失败组合")
        if np.nan_to_num(r["sigma_m"]) <= 0:
            anomalies.append(f"{r['标的']}/{r['策略']}/{int(r['成本档bp'])}bp 的 σ_m 非正")
    anomalies = list(dict.fromkeys(anomalies))

    meta = {
        "headline": headline,
        "now": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed": f"{(time.time() - t0) / 60:.1f} 分钟",
        "anomalies": anomalies,
    }

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    sdf = summary_frame(rows)
    sdf.to_csv(OUT_CSV, index=False, encoding="utf-8")
    render_html(rows, ladder["stop_step"], meta, OUT_HTML)
    render_md(rows, ladder["stop_step"], meta, OUT_MD)

    problems = crosscheck(rows, OUT_CSV, OUT_HTML, OUT_MD)
    print(f"\nCSV  -> {OUT_CSV}")
    print(f"HTML -> {OUT_HTML}")
    print(f"MD   -> {OUT_MD}")
    if problems:
        print("\n交叉核对发现问题：")
        for p in problems:
            print("  -", p)
        return 1
    print("交叉核对：CSV / HTML / RESULTS 三处数字一致，27 格齐全。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
