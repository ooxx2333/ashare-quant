# -*- coding: utf-8 -*-
"""P0-3 验收：滚动样本外的三处修复是否真的生效。

  1. 预热数据不参与参数打分（S3-a）
  2. 折与折之间用日收益拼接，不再抹掉每年第一个交易日（S3-b）
  3. 参数稳定性单独出表（S3-c）

跑法：python scripts/verify_p0_walkforward.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import data, metrics, strategies, walkforward  # noqa: E402
from quant.engine import Costs  # noqa: E402
from quant.walkforward import WARM_DAYS, _metrics_between, _slice_panel  # noqa: E402

OK, FAIL = [], []


def check(cond, name, detail=""):
    (OK if cond else FAIL).append(name)
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


COSTS = Costs()
CAP = 1_000_000.0
CODE = "510300"

print("=" * 78 + "\nP0-3 滚动样本外\n" + "=" * 78)
full = data.load_panel([CODE], beg="20100101")
sub = _slice_panel(full, pd.Timestamp("2012-01-01"), pd.Timestamp("2021-12-31"))
strat = strategies.STRATEGIES["ma_cross"]
print(f"  数据版本 {full.version}，区间 {sub.close.index[0].date()} ~ {sub.close.index[-1].date()}，"
      f"{len(sub.close)} 个交易日")

# ---------- 1. 预热不参与打分 ----------
print("\n[1] 预热数据不参与参数打分")
y = 2020
tr_start, tr_end = pd.Timestamp("2017-01-01"), pd.Timestamp("2019-12-31")
warm = tr_start - pd.Timedelta(days=WARM_DAYS)
pan_tr = _slice_panel(sub, warm, tr_end)
n_warm = int(((pan_tr.close.index >= warm) & (pan_tr.close.index < tr_start)).sum())
n_eval = int(((pan_tr.close.index >= tr_start) & (pan_tr.close.index <= tr_end)).sum())
n_all = len(pan_tr.close)
print(f"    训练面板共 {n_all} 天 = 预热 {n_warm} + 训练 {n_eval}")
check(n_warm > 300, "训练面板里确实混着一年多的预热数据（不修就白用）", f"{n_warm} 天")

best_w, m_w, _ = walkforward.optimize(pan_tr, strat, COSTS, CAP)          # 旧口径：预热一起算
best_e, m_e, tbl_e = walkforward.optimize(pan_tr, strat, COSTS, CAP,      # 新口径：只算训练窗口
                                          eval_from=tr_start, eval_to=tr_end)
print(f"    旧口径（含预热）最优 {best_w} 夏普 {m_w:.3f}")
print(f"    新口径（仅 3 年）最优 {best_e} 夏普 {m_e:.3f}")
check(m_w != m_e, "两种口径算出的夏普不同（说明预热确实在污染）",
      f"差 {m_w - m_e:+.3f}")

# 新口径的打分窗口必须等于「训练年」的天数，不多一天
res = walkforward.backtest(pan_tr, strat.fn, best_e, COSTS, CAP)
m_manual = _metrics_between(res.equity, tr_start, tr_end)
check(abs(m_manual["夏普"] - m_e) < 1e-12, "打分只用 [训练起, 训练止] 区间",
      f"窗口 {n_eval} 天，夏普 {m_e:.3f}")
eq_win = res.equity.loc[(res.equity.index >= tr_start) & (res.equity.index <= tr_end)]
check(len(eq_win) == n_eval, "打分窗口的交易日数 = 训练窗口交易日数",
      f"{len(eq_win)} == {n_eval}")
check(n_eval < n_all, "打分窗口比训练面板短（预热被排除在外）", f"{n_eval} < {n_all}")

# ---------- 2. 折间按日收益拼接 ----------
print("\n[2] 折与折之间按日收益拼接")
wf = walkforward.walk_forward(sub, strat, COSTS, CAP)
oos, folds = wf["oos_equity"], wf["folds"]
print(f"    折数 {len(folds)}，样本外 {oos.index[0].date()} ~ {oos.index[-1].date()}，{len(oos)} 天")
check(len(folds) >= 5, "至少 5 折", f"{len(folds)}")

prod = float(np.prod(1 + folds["样本外收益"].values))
total = float(oos.iloc[-1] / oos.iloc[0])
check(abs(prod - total) / max(abs(total), 1e-9) < 0.02,
      "各折样本外收益连乘 ≈ 最终净值水平", f"{prod:.4f} vs {total:.4f}")

# 逐年收益：metrics.yearly 与 folds 的样本外收益应当严格一致
yr = metrics.yearly(oos)
merged = folds.set_index("测试年")["样本外收益"].to_dict()
max_gap = 0.0
for yy, r in yr.iterrows():
    if int(yy) in merged:
        max_gap = max(max_gap, abs(float(r["return"]) - float(merged[int(yy)])))
check(max_gap < 5e-4, "metrics.yearly 的逐年收益 = folds 的样本外收益（首日不再丢）",
      f"最大差 {max_gap:.2e}（folds 里四舍五入到 1e-4）")

# 旧实现（eq.iloc[-1]/eq.iloc[0]-1）会丢掉每年第一个交易日的盈亏
gaps = []
for _, r in folds.iterrows():
    yy = int(r["测试年"])
    seg = oos.loc[(oos.index >= pd.Timestamp(f"{yy}-01-01")) & (oos.index <= pd.Timestamp(f"{yy}-12-31"))]
    if len(seg) < 2:
        continue
    old_style = float(seg.iloc[-1] / seg.iloc[0] - 1)      # 抹掉首日
    new_style = float(r["样本外收益"])                      # 保留首日
    gaps.append(abs(old_style - new_style))
check(np.mean(gaps) > 0.0005, "旧口径（抹掉首日）与正确口径存在可见差异",
      f"平均 |差| {np.mean(gaps):.4%}，最大 {np.max(gaps):.2%}")
check(np.max(gaps) > 0.002, "至少有一年首日盈亏超过 0.2%（这就是 S3-b 的影响量级）",
      f"最大 {np.max(gaps):.2%}")

# 折的边界日收益不应被结构性置零
first_days = [pd.Timestamp(f"{int(yy)}-01-01") for yy in folds["测试年"]]
rets = oos.pct_change()
nz = 0
for fd in first_days:
    idx = rets.index[rets.index >= fd]
    if len(idx) and np.isfinite(rets.loc[idx[0]]):
        if abs(float(rets.loc[idx[0]])) > 1e-12:
            nz += 1
check(nz >= len(first_days) // 2, "每年第一个交易日的盈亏被保留（不再恒为 0）",
      f"{nz}/{len(first_days)} 年首日收益非零")

check(bool(oos.notna().all()), "样本外净值无缺失")
check(bool((oos > 0).all()), "样本外净值始终为正")

# ---------- 3. 参数稳定性 ----------
print("\n[3] 参数稳定性")
st = wf.get("stability")
check(st is not None and len(st) > 0, "稳定性表非空", f"{len(st)} 个参数")
row = st[st["参数"] == "fast"].iloc[0]
vals = list(folds["fast"])
changes = sum(1 for a, b in zip(vals, vals[1:]) if a != b)
check(int(row["改了几次"]) == changes, "「改了几次」与实际折间变化一致",
      f"{row['改了几次']} 次，取值 {' → '.join(map(str, vals))}")
check(row["跳变率"] == f"{changes / max(len(vals) - 1, 1):.0%}", "「跳变率」= 变化次数/(折数-1)",
      row["跳变率"])
check(int(row["不同取值数"]) <= len(set(vals)) and int(row["不同取值数"]) >= 1,
      "「不同取值数」在合理范围内", f"{row['不同取值数']} 种")

# ---------- 4. 逐笔成交 ----------
print("\n[4] 样本外逐笔成交")
tr = wf.get("trades")
check(tr is not None and len(tr) > 0, "walk_forward 带回逐笔成交", f"{0 if tr is None else len(tr)} 笔")
if tr is not None and len(tr):
    tcol = "date" if "date" in tr.columns else tr.columns[0]
    check(pd.to_datetime(tr[tcol]).between(oos.index[0], oos.index[-1]).all(),
          "所有成交都落在样本外区间内")
    m_oos = metrics.summarize(oos * CAP, tr)   # 净值从 1.0 起，乘回资金才有正确的换手分母
    check(np.isfinite(m_oos["年化换手"]) and 0 < m_oos["年化换手"] < 200,
          "样本外年化换手可计算", f"{m_oos['年化换手']:.1f} 倍/年")

print("\n" + "=" * 78 + f"\n通过 {len(OK)} 项，失败 {len(FAIL)} 项")
for f in FAIL:
    print("  FAILED:", f)
sys.exit(1 if FAIL else 0)
