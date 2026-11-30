# -*- coding: utf-8 -*-
"""P0-1 数据层验收脚本。

分两部分：
  A. 离线（临时目录 + 假网络）：迁移、区间补齐、改写触发新版本、失败抛错、完整性检查
  B. 在线（真实 v2）：复现 510300 缺 150 天，并验证修复后取到完整区间

跑法：python scripts/verify_p0_data.py
"""
import os
import shutil
import sys
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import quant.datastore as ds  # noqa: E402

OK, FAIL = [], []


def check(cond, name, detail=""):
    (OK if cond else FAIL).append(name)
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def fake_frame(dates, base=10.0, shift=0.0):
    n = len(dates)
    idx = pd.DatetimeIndex(dates)
    px = pd.Series([base + i * 0.1 + shift for i in range(n)], index=idx)
    return pd.DataFrame({"open": px, "high": px + 0.05, "low": px - 0.05,
                         "close": px + 0.02, "volume": 1000.0, "amount": px * 100000.0})


# ---------------------------------------------------------------- A. 离线
print("=" * 78 + "\nA. 离线：版本目录 / 区间补齐 / 改写分支 / 失败路径\n" + "=" * 78)

real = dict(DATA_ROOT=ds.DATA_ROOT, CURRENT_FILE=ds.CURRENT_FILE,
            LEGACY_BAR_DIR=ds.LEGACY_BAR_DIR, _download=ds._download)
tmp = os.path.join(ROOT, ".tmp_verify")          # 沙箱内只能写工作区，用项目内临时目录
shutil.rmtree(tmp, ignore_errors=True)
os.makedirs(tmp, exist_ok=True)
ds.DATA_ROOT = tmp
ds.CURRENT_FILE = os.path.join(tmp, "CURRENT")
ds.LEGACY_BAR_DIR = os.path.join(tmp, "bars")
os.makedirs(ds.LEGACY_BAR_DIR, exist_ok=True)

# 造假的历史缓存：000001 只覆盖 2021 年以后
legacy_dates = pd.bdate_range("2021-01-04", "2021-12-31")
fake_frame(legacy_dates).to_csv(os.path.join(ds.LEGACY_BAR_DIR, "000001.csv"),
                                encoding="utf-8", float_format="%.6f", lineterminator="\n")
legacy_sha = ds._sha256_file(os.path.join(ds.LEGACY_BAR_DIR, "000001.csv"))

v = ds.current_version()
check(ds.list_versions() == ["v1", "v2"], "首次调用把旧缓存冻结成 v1 并复制出 v2", str(ds.list_versions()))
check(ds.read_manifest("v1").get("sealed") is True, "v1 被标记为 sealed（只读快照）")
check(v == "v2", "当前工作版本是 v2", v)
check(ds._sha256_file(ds.csv_path("v1", "000001")) == legacy_sha, "v1 的 CSV 与原始文件逐字节一致")
check(ds.read_meta("v1", "000001")["rows"] == len(legacy_dates), "v1 metadata 记录了行数",
      str(ds.read_meta("v1", "000001")["rows"]))
m1 = ds.read_meta("v1", "000001")
for k in ("source", "requested_beg", "requested_end", "data_beg", "data_end",
          "downloaded_at", "rows", "sha256", "fqt"):
    if k not in m1:
        check(False, f"metadata 缺字段 {k}")
check(all(k in m1 for k in ("source", "requested_beg", "requested_end", "data_beg",
                            "data_end", "downloaded_at", "rows", "sha256", "fqt")),
      "metadata 含全部要求字段（来源/请求区间/实际区间/下载时间/行数/sha256/复权）")

# --- 区间不足自动补齐（假网络返回更长的历史）
full_dates = pd.bdate_range("2019-01-02", "2021-12-31")
calls = []


def dl_full(code, beg, end, fqt=1, sid=None):
    if code not in ("000001",):                 # 模拟：不存在的代码取不到数据
        raise ds.DataEmptyError(f"{code} 无数据")
    calls.append((beg, end))
    d = full_dates[(full_dates >= pd.Timestamp(beg[:4] + "-" + beg[4:6] + "-" + beg[6:]))
                   & (full_dates <= pd.Timestamp(end[:4] + "-" + end[4:6] + "-" + end[6:]))]
    f = fake_frame(d)
    if code == "000001":
        # 与旧缓存重叠部分保持一致
        old = ds.load_frame("v2", "000001", verify=False)
        both = d.intersection(old.index)
        for c in ("open", "high", "low", "close"):
            f.loc[both, c] = old.loc[both, c]
        f.loc[both, "volume"] = old.loc[both, "volume"]
        f.loc[both, "amount"] = old.loc[both, "amount"]
    return f


ds._download = dl_full
df = ds.fetch_bars("000001", beg="20190101", end="20211231")
check(len(df) == len(full_dates), "缓存只到 2021、请求 2019 起 -> 自动补齐",
      f"{len(df)} 行 / 期望 {len(full_dates)}")
check(str(df.index[0].date()) == "2019-01-02", "补齐后起点前移到 2019-01-02", str(df.index[0].date()))
check(ds.current_version() == "v2", "只是补齐、没改写历史 -> 原地扩展，不新开版本")
check(calls, "补齐时确实向接口发起了（并集区间）请求", str(calls[-1]))

# --- 同一版本重复取数：sha 应保持不变
sha_a = ds.read_meta("v2", "000001")["sha256"]
ds.fetch_bars("000001", beg="20190101", end="20211231")
sha_b = ds.read_meta("v2", "000001")["sha256"]
check(sha_a == sha_b, "同版本重复取数 sha256 保持不变", f"{sha_a[:12]}…")

# --- 历史价格被改写（模拟分红重算）-> 必须开新版本，旧版本字节不变
v2_csv_sha = ds._sha256_file(ds.csv_path("v2", "000001"))


def dl_shift(code, beg, end, fqt=1, sid=None):
    d = full_dates[(full_dates >= pd.Timestamp(beg[:4] + "-" + beg[4:6] + "-" + beg[6:]))
                   & (full_dates <= pd.Timestamp(end[:4] + "-" + end[4:6] + "-" + end[6:]))]
    return fake_frame(d, shift=-0.5)          # 全线下移 0.5，模拟前复权重算


ds._download = dl_shift
df2 = ds.fetch_bars("000001", beg="20190101", end="20211231", refresh=True)
check(ds.current_version() == "v3", "重叠区间价格变化 -> 自动开新版本 v3", ds.current_version())
check(ds.read_manifest("v2").get("sealed") is True, "旧版本 v2 被封存")
check(ds._sha256_file(ds.csv_path("v2", "000001")) == v2_csv_sha, "v2 的 CSV 字节未被覆盖")
check(abs(float(df2["close"].iloc[0]) - float(df["close"].iloc[0]) + 0.5) < 1e-9,
      "新版本返回的是重算后的价格")
check(ds.read_meta("v3", "000001")["sha256"] == ds._sha256_file(ds.csv_path("v3", "000001")),
      "v3 metadata 的 sha256 与文件一致")

# --- 失败路径
def dl_empty(code, beg, end, fqt=1, sid=None):
    raise ds.DataEmptyError(f"{code} 空数据")


ds._download = dl_empty
try:
    ds.fetch_bars("000002", beg="20190101", end="20211231")
    check(False, "接口返回空数据时抛 DataEmptyError")
except ds.DataEmptyError:
    check(True, "接口返回空数据时抛 DataEmptyError")

ds._download = dl_full
try:
    ds.load_panel(["000001", "999999"], beg="20200101", end="20211231")
    check(False, "load_panel 遇到坏代码应抛异常")
except ds.DataError as exc:
    check("999999" in str(exc), "load_panel 不再静默跳过：坏代码直接抛异常", str(exc).splitlines()[0])

# --- 缓存损坏
ds._download = dl_full
corrupt = ds.csv_path("v3", "000001")
with open(corrupt, "a", encoding="utf-8") as f:
    f.write("2022-01-03,1,1,1,1,1,1\n")
try:
    ds.load_frame("v3", "000001")
    check(False, "CSV 被改动后应报校验失败")
except ds.DataIntegrityError as exc:
    check(True, "CSV 与 metadata 不符时抛 DataIntegrityError", str(exc).splitlines()[0])

# --- 完整性检查
bad = fake_frame(pd.bdate_range("2020-01-01", "2020-01-10"))
bad.iloc[3, bad.columns.get_loc("high")] = 1.0        # high < close
bad.iloc[5, bad.columns.get_loc("volume")] = 0.0
issues = ds.check_frame(bad, "TEST")
check(any("high" in x for x in issues), "完整性检查能发现 high < close", "; ".join(issues))
check(any("成交量" in x for x in issues), "完整性检查能发现 0 成交量")
dup = pd.concat([bad, bad.iloc[[0]]]).sort_index()
check(any("重复日期" in x for x in ds.check_frame(dup, "TEST")), "完整性检查能发现重复日期")

# 还原
ds.DATA_ROOT, ds.CURRENT_FILE = real["DATA_ROOT"], real["CURRENT_FILE"]
ds.LEGACY_BAR_DIR, ds._download = real["LEGACY_BAR_DIR"], real["_download"]
shutil.rmtree(tmp, ignore_errors=True)

# ---------------------------------------------------------------- B. 在线
print("\n" + "=" * 78 + "\nB. 在线：510300 的 150 个交易日\n" + "=" * 78)
v1 = ds.read_meta("v1", "510300") if os.path.exists(ds.meta_path("v1", "510300")) else None
old = ds.load_frame("v1", "510300", verify=False) if v1 else None
if old is not None:
    print(f"  v1（审计时快照）：{len(old)} 行，{old.index[0].date()} ~ {old.index[-1].date()}")

cur = ds.current_version()
fixed = ds.fetch_bars("510300", beg="20100101", end="20500101")
print(f"  {cur}（修复后）    ：{len(fixed)} 行，{fixed.index[0].date()} ~ {fixed.index[-1].date()}")
if old is not None:
    extra = len(fixed) - len(old)
    check(extra >= 150, f"补齐了 {extra} 个交易日（审计缺失 150 个）", f"{len(old)} -> {len(fixed)}")
    check(fixed.index[0] <= pd.Timestamp("2012-05-28"),
          "起点前移到 2012-05-28 或更早", str(fixed.index[0].date()))
    both = old.index.intersection(fixed.index)
    same = (old.loc[both, ["open", "high", "low", "close"]] -
            fixed.loc[both, ["open", "high", "low", "close"]]).abs().max().max() < 1e-6
    check(bool(same), "与旧数据重叠区间价格一致（说明是补历史，不是换了一套数据）")

check(ds._sha256_file(os.path.join(ds.LEGACY_BAR_DIR, "510300.csv"))
      == ds.read_meta("v1", "510300")["sha256"] if os.path.exists(ds.meta_path("v1", "510300")) else True,
      "旧目录 data/bars/510300.csv 未被改动")

panel = ds.load_panel(["510300", "510500", "159915"], beg="20100101")
print(f"  面板：{panel.version}  {panel.close.shape[0]} 个交易日")
val = ds.validate_panel(panel, raise_on_blocking=False)
check(val["blocking"] == [], "正式面板没有 blocking 级数据问题", str(val["blocking"]))
miss = ds._panel_missing(panel)
check(miss.get("510300", {}).get("missing", 1) == 0, "510300 在存续期内没有缺失交易日",
      str(miss.get("510300")))
for code in ("510500", "159915"):
    mm = miss.get(code, {})
    print(f"  {code} 缺失 {mm.get('missing')} 天（白名单外 {mm.get('unexpected')} 天）"
          f"  {mm.get('unexpected_examples', [])}")
    check(mm.get("unexpected", 1) == 0, f"{code} 没有白名单外的新缺口", str(mm.get("unexpected_examples")))

print("\n" + "=" * 78)
print(f"通过 {len(OK)} 项，失败 {len(FAIL)} 项")
if FAIL:
    for f in FAIL:
        print("  FAILED:", f)
sys.exit(1 if FAIL else 0)
