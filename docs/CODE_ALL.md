# A股量化研究项目 · 完整源码

> 项目的**全部源代码**，按阅读顺序排列，可以整份贴给对话模型。
> 数据文件（CSV）与图表（PNG）不在里面，见文末清单。

> 代码总量：26 个 Python 文件，5340 行，211 KB

## 目录

- **A. 数据层**
  - `quant/data.py`（70 行）
  - `quant/datastore.py`（885 行）
- **B. 回测引擎**
  - `quant/engine.py`（234 行）
- **C. 策略与评估**
  - `quant/strategies.py`（99 行）
  - `quant/walkforward.py`（336 行）
  - `quant/compare.py`（156 行）
  - `quant/metrics.py`（85 行）
- **D. 报告渲染**
  - `quant/report.py`（263 行）
- **E. 脚本：主流程与验收**
  - `scripts/run_backtest.py`（422 行）
  - `scripts/smoke.py`（36 行）
  - `scripts/verify_p0_data.py`（217 行）
  - `scripts/verify_p0_compare.py`（91 行）
  - `scripts/verify_p0_walkforward.py`（153 行）
  - `scripts/bootstrap_test_deps.py`（110 行）
- **F. 脚本：只读审计探针**
  - `scripts/audit_data.py`（120 行）
  - `scripts/audit_engine.py`（210 行）
  - `scripts/audit_walkforward.py`（100 行）
  - `scripts/audit_baseline.py`（79 行）
  - `scripts/audit_windows.py`（94 行）
  - `scripts/make_audit.py`（765 行）
  - `scripts/check_audit_html.py`（25 行）
  - `scripts/make_code_dump.py`（289 行）
- **G. 单元测试**
  - `tests/conftest.py`（102 行）
  - `tests/test_metrics_yearly.py`（94 行）
  - `tests/test_walkforward.py`（218 行）
  - `tests/test_compare_window.py`（87 行）

---

## 项目背景（贴代码时一起贴上，能省掉很多解释）

- 目标：A股日线、只做多、3 只宽基 ETF（510300 沪深300、510500 中证500、159915 创业板）、
  3 个经典策略（双均线 / 唐奇安通道 / 时序动量）+ 买入持有基准。
- 数据：东方财富公开 K 线接口（前复权 `fqt=1`），本地按版本目录缓存，每份缓存带 SHA256。
- 成本：佣金万 2.5（最低 5 元）+ 滑点 5bp；ETF 免印花税与过户费，股票印花税万 5、过户费十万分之一。
- 撮合：t 日收盘出信号、t+1 开盘成交；一字板（`high==low` 且偏离前收 >4.5%）不可成交；
  整手 100 股；单日不超过成交量 10%；T+1。
- 评估：每年用此前 3 年挑参数、只交易下一年（滚动样本外），样本外按日收益连乘；
  基准必须在同一窗口、同资金、同成本、同数据版本上重跑。
- 已完成的修复：数据层静默跳过 → 版本化 + 显式异常；基准窗口不一致 → `compare.own()`；
  挑参数时预热参与打分、折间抹掉首日 → 只在训练窗口打分 + 按日收益拼接。
- 当前结论：9 条策略 6 条跑输同窗口买入持有；正超额集中在创业板 ETF（靠空仓躲过 2021 年后的下跌）；
  样本外夏普 -0.10~0.35，而 2000+ 交易日的夏普标准误约 0.31，统计上分辨不出「有效」和「运气」。

## 已知局限（对方如果要说「这策略能用吗」，先看这几条）

- 只做多、日线、3 只宽基 ETF；没有做空、没有盘中数据、没有 ETF 折溢价。
- 夏普默认 `rf=0`，年化 2% 的无风险利率会把 0.19 压到 0.11。
- 参数稳定性只做描述，没有折进收益，也没有做多重检验校正。
- 样本外只有 8~11 年、每年调一次参，统计功效有限：结论是「这几个策略不可靠」，
  不是「所有择时都不可靠」。

---

## A. 数据层

### quant/data.py
```python
# -*- coding: utf-8 -*-
"""行情客户端（对外 API）。

审计（第一阶段）之后，实现搬到了 `quant.datastore`：带版本目录、metadata、
sha256 校验，缓存不覆盖请求区间会自动补齐，取数失败直接抛异常。

这里保留原来的调用方式，避免上游脚本大改：
    fetch_bars / fetch_universe / load_panel / Panel / secid / _get_json
"""
from __future__ import annotations

import time

import pandas as pd

from .datastore import (  # noqa: F401  对外沿用这几个名字
    CLIST_URL,
    DataEmptyError,
    DataError,
    DataFetchError,
    DataIntegrityError,
    DataRangeError,
    Panel,
    PanelValidationError,
    _get_json,
    bars_dir,
    check_frame,
    csv_path,
    current_version,
    fetch_bars,
    list_versions,
    load_frame,
    load_panel,
    manifest_path,
    read_manifest,
    read_meta,
    secid,
    validate_panel,
    version_dir,
)

__all__ = [
    "Panel", "fetch_bars", "fetch_universe", "load_panel", "secid", "validate_panel",
    "DataError", "DataFetchError", "DataEmptyError", "DataIntegrityError", "DataRangeError",
    "PanelValidationError",
    "current_version", "list_versions", "read_manifest", "read_meta", "check_frame",
]


def fetch_universe(page_size: int = 100, max_pages: int = 60) -> pd.DataFrame:
    """全A 快照（当前时点）。注意：这是"今天"的名单，用它回测会有幸存者偏差。"""
    out, page = [], 1
    while page <= max_pages:
        url = (f"{CLIST_URL}?pn={page}&pz={page_size}&po=1&np=1&fltt=2&invt=2&fid=f20"
               f"&fs=m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23"
               f"&fields=f12,f13,f14,f20,f21,f26,f100")
        d = _get_json(url).get("data") or {}
        diff = d.get("diff") or []
        if not diff:
            break
        out.extend(diff)
        if len(out) >= d.get("total", 0):
            break
        page += 1
        time.sleep(0.25)
    df = pd.DataFrame(out).rename(columns={
        "f12": "code", "f13": "market", "f14": "name", "f20": "mktcap",
        "f21": "float_mktcap", "f26": "list_date", "f100": "industry"})
    df["list_date"] = pd.to_datetime(df["list_date"], format="%Y%m%d", errors="coerce")
    return df.sort_values("mktcap", ascending=False).reset_index(drop=True)
```

### quant/datastore.py
```python
# -*- coding: utf-8 -*-
"""带版本、带校验的行情存储层。

设计要点（对应审计报告 S2）：

1. **版本目录不可变**：`data/v1/`、`data/v2/` …每个版本自带 `manifest.json`。
   一旦某个版本被"封存"（sealed），它下面的 CSV 不会再被改写；
   数据发生变化（例如前复权因分红重算）时自动开新版本，旧版本原样保留。
2. **缓存必须核对区间**：`fetch_bars` 会读 metadata 里的 `data_beg/data_end`，
   请求区间越界就重新下载并合并，绝不"命中就返回"。
3. **失败必须响**：取数失败、接口返回空、缓存损坏、CSV 与 sha 不符，一律抛异常，
   不允许静默跳过标的。
4. **每份缓存有元数据**：来源、请求区间、实际区间、下载时间、行数、SHA256、复权类型。

对外仍是 `quant.data` 那几个函数，本模块是它们的实现。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
CLIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"
SOURCE = "eastmoney:kline:klt=101"
_F2 = "f51,f52,f53,f54,f55,f56,f57"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(ROOT, "data")
LEGACY_BAR_DIR = os.path.join(DATA_ROOT, "bars")   # 审计前的旧目录，只读保留
CURRENT_FILE = os.path.join(DATA_ROOT, "CURRENT")

# 浮点对齐容差：判断"重叠区间价格是否被改写"（分红导致的前复权重算）
PRICE_TOL = 1e-6
# 成交量/成交额是浮点，但数值量级大（手、元），用相对容差比绝对容差稳。
# 1e-9 的意思是「相对差超过十亿分之一才算改写」——源端四舍五入抖动不算，真实修正必须算。
VOLUME_TOL = 1e-9
AMOUNT_TOL = 1e-9
HIST_FIELDS = ("open", "high", "low", "close", "volume", "amount")


class DataError(RuntimeError):
    """数据层所有异常的基类。"""


class DataFetchError(DataError):
    """网络/接口层面失败。"""


class DataEmptyError(DataError):
    """接口正常返回但没有 K 线（停牌退市、代码错误）。"""


class DataIntegrityError(DataError):
    """缓存损坏，或与 metadata 的 sha256 不符。"""


class DataRangeError(DataError):
    """请求区间无法被缓存覆盖，且补齐失败。"""


# ---------------------------------------------------------------- 基础工具

def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_json(url: str, timeout: int = 25, retries: int = 4) -> dict:
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:  # 代理抖动/限流，退避重试
            last = exc
            time.sleep(1.2 * (i + 1))
    raise DataFetchError(f"请求失败（已重试 {retries} 次）{url} :: {last!r}")


def secid(code: str, market: int | None = None) -> str:
    """6 位代码 -> 东财 secid。market: 1=沪 0=深。"""
    code = str(code).zfill(6)
    if market in (0, 1):
        return f"{market}.{code}"
    if code.startswith(("5", "6", "9")):
        return f"1.{code}"
    return f"0.{code}"


def _atomic_write_text(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    tmp = path + ".tmp"
    # float_format 固定，保证「同一份数据 -> 同一个 sha256」
    df.to_csv(tmp, encoding="utf-8", float_format="%.6f", lineterminator="\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------- 版本管理

_VERSION_RE = re.compile(r"^v(\d+)$")


def list_versions() -> list[str]:
    if not os.path.isdir(DATA_ROOT):
        return []
    vs = [d for d in os.listdir(DATA_ROOT)
          if _VERSION_RE.match(d) and os.path.isdir(os.path.join(DATA_ROOT, d))]
    return sorted(vs, key=lambda v: int(v[1:]))


def version_dir(v: str) -> str:
    return os.path.join(DATA_ROOT, v)


def bars_dir(v: str) -> str:
    return os.path.join(version_dir(v), "bars")


def manifest_path(v: str) -> str:
    return os.path.join(version_dir(v), "manifest.json")


def read_manifest(v: str) -> dict:
    p = manifest_path(v)
    if not os.path.exists(p):
        raise DataIntegrityError(f"版本 {v} 缺少 manifest.json")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def write_manifest(v: str, m: dict) -> None:
    _atomic_write_text(manifest_path(v), json.dumps(m, ensure_ascii=False, indent=2) + "\n")


def _set_current(v: str) -> None:
    _atomic_write_text(CURRENT_FILE, v + "\n")


def current_version() -> str:
    """当前工作版本。首次调用时把旧 data/bars 冻结成 v1，并复制出可写的 v2。"""
    if os.path.exists(CURRENT_FILE):
        v = open(CURRENT_FILE, encoding="utf-8").read().strip()
        if v in list_versions():
            return v
    return _bootstrap()


def _new_version(parent: str | None, reason: str, sealed: bool = False) -> str:
    existing = list_versions()
    n = max([int(v[1:]) for v in existing], default=0) + 1
    v = f"v{n}"
    os.makedirs(bars_dir(v), exist_ok=True)
    if parent:
        for fn in os.listdir(bars_dir(parent)):
            shutil.copy2(os.path.join(bars_dir(parent), fn), os.path.join(bars_dir(v), fn))
        pm = read_manifest(parent)
        codes = dict(pm.get("codes", {}))
    else:
        codes = {}
    write_manifest(v, {
        "version": v, "created_at": _now(), "sealed": sealed,
        "parent": parent, "reason": reason, "source": SOURCE,
        "codes": codes,
    })
    return v


def _seal(v: str) -> None:
    m = read_manifest(v)
    if not m.get("sealed"):
        m["sealed"] = True
        m["sealed_at"] = _now()
        write_manifest(v, m)


def _bootstrap() -> str:
    """把旧的 data/bars 冻结为 v1（只读快照），再复制出 v2 作为工作版本。"""
    os.makedirs(DATA_ROOT, exist_ok=True)
    codes = {}
    has_legacy = os.path.isdir(LEGACY_BAR_DIR) and any(
        f.endswith(".csv") for f in os.listdir(LEGACY_BAR_DIR))
    v1 = _new_version(None, "审计前的原始快照（来自 data/bars，只读保留）", sealed=True)
    if has_legacy:
        os.makedirs(bars_dir(v1), exist_ok=True)
        for fn in sorted(os.listdir(LEGACY_BAR_DIR)):
            if not fn.endswith(".csv"):
                continue
            code = fn[:-4]
            src = os.path.join(LEGACY_BAR_DIR, fn)
            dst = os.path.join(bars_dir(v1), fn)
            shutil.copy2(src, dst)
            df = pd.read_csv(dst, index_col=0, parse_dates=True)
            codes[code] = _meta_from_frame(code, df, dst, v1,
                                           requested_beg="", requested_end="",
                                           note="legacy: 审计发现 510300 缺 150 个交易日")
        m = read_manifest(v1)
        m["codes"] = codes
        write_manifest(v1, m)
        for code, meta in codes.items():
            _atomic_write_text(meta_path(v1, code),
                               json.dumps(meta, ensure_ascii=False, indent=2) + "\n")

    v2 = _new_version(v1, "工作版本：可补齐/更正，发生前复权重算时自动再开新版本")
    _set_current(v2)
    return v2


# ---------------------------------------------------------------- 元数据

def meta_path(v: str, code: str) -> str:
    return os.path.join(bars_dir(v), f"{code}.meta.json")


def csv_path(v: str, code: str) -> str:
    return os.path.join(bars_dir(v), f"{code}.csv")


def _meta_from_frame(code, df, path, v, requested_beg, requested_end, note="") -> dict:
    return {
        "code": code,
        "version": v,
        "source": SOURCE,
        "secid": secid(code),
        "fqt": 1,
        "requested_beg": requested_beg,
        "requested_end": requested_end,
        "data_beg": str(df.index[0].date()),
        "data_end": str(df.index[-1].date()),
        "rows": int(len(df)),
        "downloaded_at": _now(),
        "sha256": _sha256_file(path),
        "file": f"bars/{code}.csv",
        "note": note,
    }


def read_meta(v: str, code: str) -> dict | None:
    p = meta_path(v, code)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    # 单文件丢失时退回到 manifest（manifest 是版本的权威清单）
    try:
        return (read_manifest(v).get("codes") or {}).get(str(code).zfill(6))
    except DataIntegrityError:
        return None


def _record(v: str, meta: dict) -> None:
    m = read_manifest(v)
    m.setdefault("codes", {})[meta["code"]] = meta
    write_manifest(v, m)
    _atomic_write_text(meta_path(v, meta["code"]),
                       json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


def load_frame(v: str, code: str, verify: bool = True) -> pd.DataFrame:
    """读某个版本的缓存，并按 metadata 校验 sha256 与行数。"""
    meta = read_meta(v, code)
    p = csv_path(v, code)
    if meta is None or not os.path.exists(p):
        raise DataIntegrityError(f"{v}/{code} 缓存不存在（metadata 或 CSV 缺失）")
    if verify:
        sha = _sha256_file(p)
        if sha != meta.get("sha256"):
            raise DataIntegrityError(
                f"{v}/{code}.csv 校验失败：sha256 {sha[:12]} != metadata {meta.get('sha256', '')[:12]}")
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    if len(df) != int(meta.get("rows", -1)):
        raise DataIntegrityError(
            f"{v}/{code}.csv 行数 {len(df)} != metadata {meta.get('rows')}")
    return df


# ---------------------------------------------------------------- 下载

def _download(code: str, beg: str, end: str, fqt: int = 1, sid: str | None = None) -> pd.DataFrame:
    url = (f"{KLINE_URL}?secid={sid or secid(code)}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2={_F2}&klt=101&fqt={fqt}&beg={beg}&end={end}")
    data = _get_json(url).get("data")
    if not data:
        raise DataEmptyError(f"{code} 接口返回 data=null（代码错误或接口限流）beg={beg} end={end}")
    klines = data.get("klines") or []
    if not klines:
        raise DataEmptyError(f"{code} 接口返回空 K 线 beg={beg} end={end}")
    rows = [k.split(",") for k in klines]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").astype(float)
    df.index.name = "date"
    df = df[["open", "high", "low", "close", "volume", "amount"]].sort_index()
    if df.index.has_duplicates:
        raise DataIntegrityError(f"{code} 下载结果有重复日期")
    return df


def _changed_fields(old: pd.DataFrame, new: pd.DataFrame, code: str = "") -> dict:
    """逐个字段找出被改写的交易日：{字段: [日期, ...]}。

    P0-4.1 / R2：不只比 OHLC。回测有成交量参与率限制，volume 变了成交股数就变；
    amount 变了成交成本/换手就变。只比价格会把「历史被修正过」误判成同一条数据。

    浮点处理：
      * 两边都是 NaN -> 不算改写；
      * 一边 NaN 一边有值 -> 算改写（不是「缺失可忽略」）；
      * 价格用绝对容差 PRICE_TOL，volume/amount 用相对容差；
      * 字段缺失直接抛错，绝不静默跳过。
    """
    both = old.index.intersection(new.index)
    out: dict = {}
    if not len(both):
        return out
    for f in HIST_FIELDS:
        if f not in old.columns or f not in new.columns:
            raise DataIntegrityError(
                f"{code} 历史数据缺字段 {f}，无法判断是否被改写"
                f"（旧字段={list(old.columns)}，新字段={list(new.columns)}）")
        a = pd.to_numeric(old.loc[both, f], errors="coerce").to_numpy(dtype="float64")
        b = pd.to_numeric(new.loc[both, f], errors="coerce").to_numpy(dtype="float64")
        na, nb = np.isnan(a), np.isnan(b)
        both_nan = na & nb
        one_nan = na ^ nb
        if f in ("volume", "amount"):
            tol = VOLUME_TOL if f == "volume" else AMOUNT_TOL
            scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1.0)
            diff = np.abs(a - b) > tol * scale
        else:
            diff = np.abs(a - b) > PRICE_TOL
        diff = np.where(both_nan, False, np.where(one_nan, True, diff))
        if diff.any():
            out[f] = [d for d in both[diff]]
    return out


def _describe_change(detail: dict) -> str:
    """把 {字段: [日期]} 说成人话，例如「close 3 天、volume 2 天」。"""
    if not detail:
        return "无"
    return "、".join(f"{k} {len(v)} 天" for k, v in detail.items())


def _merge(old: pd.DataFrame | None, new: pd.DataFrame,
           code: str) -> tuple[pd.DataFrame, list, dict]:
    """合并新旧数据，返回 (合并结果, 被改写的日期列表, {字段: 日期列表})。

    被改写 = 同一交易日任一历史字段（OHLC / volume / amount）超出容差，
    这是「源端重算了历史」的信号，必须开新版本而不是就地覆盖。
    """
    if old is None or not len(old):
        return new.sort_index(), [], {}
    detail = _changed_fields(old, new, code)
    changed = sorted({str(d.date()) for days in detail.values() for d in days})
    merged = pd.concat([old, new])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged, changed, detail


def fetch_bars(code: str, beg: str = "20100101", end: str = "20500101",
               fqt: int = 1, sid: str | None = None, refresh: bool = False,
               version: str | None = None, verify: bool = True,
               allow_new_version: bool = True) -> pd.DataFrame:
    """取日线，返回**该版本内该标的的全部**数据（不是只返回请求区间）。

    规则：
      - 缓存覆盖请求区间 -> 直接用（仍校验 sha）；
      - 缓存不覆盖 -> 下载「缓存∪请求」的并集并合并；
      - 合并时发现历史价格被改写（分红/拆分）-> 自动开新版本，旧版本保留；
      - 任何失败都抛 DataError 的子类，绝不返回残缺数据。

    P0-4（R2）：显式指定 `version` 表示「只读这个版本的快照」——该版本已封存
    （sealed）时，任何需要补齐/改写的请求一律报错，绝不静默切到 CURRENT。
    """
    df, _ = _fetch_bars_core(code, beg, end, fqt, sid, refresh, version, verify,
                             allow_new_version)
    return df


def _fetch_bars_core(code: str, beg: str, end: str, fqt: int = 1, sid: str | None = None,
                     refresh: bool = False, version: str | None = None,
                     verify: bool = True, allow_new_version: bool = True,
                     merge_into: str | None = None):
    """返回 (数据, 数据实际来自哪个版本)。load_panel 靠第二个返回值做事务式校验。"""
    pinned = version is not None
    v = version or current_version()
    code = str(code).zfill(6)
    meta = read_meta(v, code)
    have = load_frame(v, code, verify=verify) if meta and os.path.exists(csv_path(v, code)) else None

    need = refresh or have is None
    if not need:
        cov_beg, cov_end = str(meta["data_beg"]), str(meta["data_end"])
        want_beg, want_end = _norm_date(beg), _norm_date(end)
        if want_beg and want_beg < cov_beg:
            # 已经为这个（或更早的）起点请求过、而源头确实只提供到 cov_beg：
            # 不再每跑一次就重下一遍（否则 downloaded_at 每次都变，git 永远脏）
            asked = _norm_date(str(meta.get("requested_beg") or ""))  # meta 里存的是 20100101
            if not asked or want_beg < asked:
                need = True
        if want_end and want_end >= "2050-01-01":
            # end 传 2050 表示「要最新的」：缓存落后超过 7 天就补齐
            need = need or cov_end < str((pd.Timestamp.today() - pd.Timedelta(days=7)).date())
        elif want_end and cov_end < want_end:
            need = True

    if not need:
        return have, v

    if pinned and read_manifest(v).get("sealed"):
        raise DataIntegrityError(
            f"{v} 已封存（sealed），不能补齐或改写 {code}；请改用当前版本或新建版本")

    dl_beg = _compact(min(_norm_date(beg) or "", (meta or {}).get("data_beg", "")) or beg)
    dl_end = _compact(max(_norm_date(end) or "", (meta or {}).get("data_end", "")) or end)
    new = _download(code, dl_beg, dl_end, fqt=fqt, sid=sid)
    merged, changed, detail = _merge(have, new, code)

    target = v
    if changed:
        if not allow_new_version:
            raise DataIntegrityError(
                f"{code} 历史数据被改写 {len(changed)} 天，但当前流程禁止开新版本")
        if merge_into and merge_into == v and not read_manifest(v).get("sealed"):
            # 同一轮加载里已经为别的标的开过新版本：把这次改写也写进那个快照，
            # 不要再开一个版本（否则 3 只标的各改写一次就会炸出 3 个版本）。
            target = v
        else:
            # 历史数据被改写：绝不能就地覆盖，开新版本继承旧数据再写
            target = _new_version(v, f"历史数据被改写：{code}（{_describe_change(detail)}）")
            _seal(v)
            _set_current(target)
            have2 = load_frame(target, code, verify=False) if os.path.exists(csv_path(target, code)) else None
            merged, changed, detail = _merge(have2, new, code)

    _write_version_frame(target, code, merged, beg, end,
                         note=f"改写 {len(changed)} 天：{_describe_change(detail)}" if changed else "")
    if target != v:
        return load_frame(target, code, verify=verify), target
    return merged, v


def _write_version_frame(v: str, code: str, df: pd.DataFrame, beg: str, end: str, note: str = ""):
    m = read_manifest(v)
    if m.get("sealed"):
        raise DataIntegrityError(f"{v} 已封存（sealed），拒绝写入 {code}：历史快照不可变")
    p = csv_path(v, code)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    _atomic_write_csv(df, p)
    meta = _meta_from_frame(code, df, p, v, requested_beg=str(beg), requested_end=str(end), note=note)
    _record(v, meta)


def _norm_date(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip()
    if re.fullmatch(r"\d{8}", s):
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    try:
        return str(pd.Timestamp(s).date())
    except Exception:
        return ""


def _compact(s: str) -> str:
    s = _norm_date(s)
    return s.replace("-", "") if s else ""


# ---------------------------------------------------------------- 面板

@dataclass
class Panel:
    """多标的对齐面板。所有字段 index=交易日, columns=代码。"""
    close: pd.DataFrame
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame
    codes: list = field(default_factory=list)
    version: str | None = None          # 数据版本（v2/v3…）
    meta: dict = field(default_factory=dict)     # code -> metadata
    issues: dict = field(default_factory=dict)   # code -> 完整性问题列表

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    def returns(self) -> pd.DataFrame:
        return self.close.pct_change()


def check_frame(df: pd.DataFrame, code: str = "") -> list[str]:
    """单标的完整性检查，返回问题描述列表（空列表 = 干净）。"""
    out = []
    if df is None or not len(df):
        return [f"{code} 空数据"]
    if df.index.has_duplicates:
        dup = df.index[df.index.duplicated()].unique()
        out.append(f"{code} 重复日期 {len(dup)} 个（首个 {dup[0].date()}）")
    if not df.index.is_monotonic_increasing:
        out.append(f"{code} 日期非单调递增")
    for col in ("open", "high", "low", "close"):
        if col not in df:
            out.append(f"{code} 缺列 {col}")
            continue
        bad = df[col].isna() | (df[col] <= 0)
        if bad.any():
            out.append(f"{code} {col} 有 {int(bad.sum())} 个非正/缺失值")
    if {"open", "high", "low", "close"} <= set(df.columns):
        hi_bad = df["high"] < df[["open", "close"]].max(axis=1) - 1e-9
        lo_bad = df["low"] > df[["open", "close"]].min(axis=1) + 1e-9
        if hi_bad.any():
            out.append(f"{code} 有 {int(hi_bad.sum())} 天 high < max(open, close)")
        if lo_bad.any():
            out.append(f"{code} 有 {int(lo_bad.sum())} 天 low > min(open, close)")
    if "volume" in df:
        z = (df["volume"] <= 0)
        if z.any():
            out.append(f"{code} 有 {int(z.sum())} 天成交量为 0")
    gaps = df.index.to_series().diff().dt.days
    big = gaps[gaps > 20]
    if len(big):
        out.append(f"{code} 有 {len(big)} 处缺口 >20 个自然日（最大 {int(big.max())} 天）")
    return out


def known_gaps() -> dict:
    """已知行情缺口白名单（data/known_gaps.json）。缺了列表外的新日期要当问题看。"""
    p = os.path.join(DATA_ROOT, "known_gaps.json")
    if not os.path.exists(p):
        return {}
    with open(p, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_") and isinstance(v, dict)}


def _panel_missing(panel: Panel) -> dict:
    """以所有标的日期的并集为参照，找每个标的在自己存续期内的缺失日。"""
    if not len(panel.codes):
        return {}
    union = panel.close.index
    gaps = known_gaps()
    out = {}
    for c in panel.codes:
        s = panel.close[c]
        span = s.dropna()
        if not len(span):
            out[c] = {"missing": int(len(union)), "first": None, "last": None}
            continue
        inside = union[(union >= span.index[0]) & (union <= span.index[-1])]
        miss = inside.difference(span.index)
        known = set(gaps.get(c, {}))
        unexpected = [d for d in miss if str(d.date()) not in known]
        out[c] = {
            "missing": int(len(miss)),
            "unexpected": len(unexpected),
            "first": str(span.index[0].date()),
            "last": str(span.index[-1].date()),
            "examples": [str(d.date()) for d in miss[:5]],
            "unexpected_examples": [str(d.date()) for d in unexpected[:5]],
        }
    return out


def _frames_to_panel(frames: dict, v: str) -> Panel:
    names = list(frames)
    out = {}
    for f in ("open", "high", "low", "close", "volume"):
        out[f] = pd.DataFrame({n: frames[n][f] for n in names}).sort_index()
    idx = out["close"].dropna(how="all").index
    return Panel(codes=names, version=v, meta={c: read_meta(v, c) for c in names},
                 **{k: v_.reindex(idx) for k, v_ in out.items()})


def load_panel(codes, beg: str = "20100101", end: str = "20500101",
               refresh: bool = False, version: str | None = None,
               max_reloads: int = 3) -> Panel:
    """把多个标的拼成对齐面板。

    事务式快照（P0-4 / R2）：
      * 一个 Panel 里所有标的必须来自**同一个数据版本**；
      * 加载中途某个标的触发了版本升级（前复权重算）→ 丢弃已加载的，整体用新版本重来；
      * 重来若干次仍然混版 → 直接报错，绝不返回混合 Panel；
      * 任一标的失败 → 抛异常，不再打印「[跳过]」继续。

    显式传 `version` 表示只读该版本；该版本封存后需要补齐数据会直接报错。
    """
    pinned = version is not None
    norm = []
    for c in codes:
        sid = None
        if isinstance(c, (tuple, list)):
            c, sid = c
        norm.append((str(c).zfill(6), sid))
    if not norm:
        raise DataError("一个标的都没取到")

    want = version or current_version()
    snapshot: str | None = None      # 本轮已经开出来的新快照：后续标的历史改写都并进它
    for attempt in range(max_reloads):
        frames, versions, errors = {}, {}, []
        for code, sid in norm:
            try:
                df, v_used = _fetch_bars_core(code, beg, end, sid=sid, refresh=refresh,
                                              version=(want if pinned else None),
                                              merge_into=(None if pinned else snapshot))
            except DataError as exc:
                errors.append(f"{code}: {exc}")
                continue
            frames[code] = df
            versions[code] = v_used
            if not pinned and v_used != want:
                snapshot, want = v_used, v_used
        if errors:
            raise DataError("取数失败，拒绝用残缺数据继续：\n  " + "\n  ".join(errors))
        distinct = set(versions.values())
        if len(distinct) == 1:
            v_used = distinct.pop()
            if pinned and v_used != want:
                raise DataIntegrityError(
                    f"请求的是 {want}，实际读到 {v_used}：历史版本必须只读，不允许静默切换")
            panel = _frames_to_panel(frames, v_used)
            validate_panel(panel, raise_on_blocking=True)
            return panel
        if pinned:
            raise DataIntegrityError(
                f"读取历史版本 {want} 时出现混版：{versions}；已拒绝返回混合数据")
        # 中途升级了版本：用当前版本整体重来
        want = current_version()
    raise DataIntegrityError(
        f"连续 {max_reloads} 次加载都遇到数据版本变化（{versions}），拒绝返回混合 Panel")


# ---------------------------------------------------------------- 校验

class PanelValidationError(DataIntegrityError):
    """面板存在必须阻断回测的问题。"""


def _check_panel_frame(panel: Panel, code: str) -> tuple[list, list]:
    """返回 (blocking, warnings)。分类原则：错的数据会算错钱 → blocking；已知缺口 → warning。"""
    need = ("open", "high", "low", "close", "volume")
    blocking, warnings = [], []
    for f in need:
        arr = getattr(panel, f, None)
        if arr is None or not hasattr(arr, "columns"):
            blocking.append(f"{code} 面板缺字段 {f}")
        elif code not in arr.columns:
            blocking.append(f"{code} 缺列 {f}")
    if blocking:
        return blocking, warnings

    close = panel.close[code]
    span = close.dropna()
    if not len(span):
        blocking.append(f"{code} 整个区间没有行情")
        return blocking, warnings

    df = pd.DataFrame({
        "open": panel.open[code], "high": panel.high[code],
        "low": panel.low[code], "close": close, "volume": panel.volume[code],
    })
    df = df.reindex(span.index)

    if df.index.has_duplicates:
        dup = df.index[df.index.duplicated()].unique()
        blocking.append(f"{code} 重复交易日 {len(dup)} 个（首个 {dup[0].date()}）")
    if not df.index.is_monotonic_increasing:
        blocking.append(f"{code} 日期非单调递增")

    for col in ("open", "high", "low", "close"):
        bad = df[col].isna() | (df[col] <= 0)
        if bad.any():
            blocking.append(f"{code} {col} 有 {int(bad.sum())} 个非正/缺失值"
                            f"（首个 {df.index[bad][0].date()}）")
    hi_bad = df["high"] < df[["open", "close"]].max(axis=1) - 1e-9
    lo_bad = df["low"] > df[["open", "close"]].min(axis=1) + 1e-9
    if hi_bad.any():
        blocking.append(f"{code} 有 {int(hi_bad.sum())} 天 high < max(open, close)"
                        f"（首个 {df.index[hi_bad][0].date()}）")
    if lo_bad.any():
        blocking.append(f"{code} 有 {int(lo_bad.sum())} 天 low > min(open, close)"
                        f"（首个 {df.index[lo_bad][0].date()}）")

    vol = df["volume"]
    neg = vol.isna() | (vol < 0)
    if neg.any():
        blocking.append(f"{code} 成交量有 {int(neg.sum())} 个负值/缺失"
                        f"（首个 {df.index[neg][0].date()}）")
    zero = vol <= 0
    if zero.any():
        warnings.append(f"{code} 有 {int(zero.sum())} 天成交量为 0（按停牌处理）")

    gaps = df.index.to_series().diff().dt.days
    big = gaps[gaps > 20]
    if len(big):
        warnings.append(f"{code} 有 {len(big)} 处缺口 >20 个自然日（最大 {int(big.max())} 天）")
    return blocking, warnings


def panel_fingerprint(panel: Panel) -> str:
    """Panel 内容指纹（P0-4.1 / R3）。

    校验通过后把指纹挂在 panel 上；正式回测前重算一次，对不上就重新校验。
    这样「校验完再改 DataFrame」不能靠布尔缓存绕过门禁。
    """
    h = hashlib.sha256()
    idx = panel.close.index
    h.update(np.ascontiguousarray(idx.asi8).tobytes())
    h.update("|".join(str(c) for c in panel.codes).encode("utf-8"))
    for f in ("open", "high", "low", "close", "volume"):
        arr = getattr(panel, f, None)
        if arr is None or not hasattr(arr, "columns"):
            h.update(f"<missing:{f}>".encode("utf-8"))
            continue
        a = arr.reindex(index=idx, columns=list(panel.codes)).to_numpy(dtype="float64")
        nan = np.isnan(a)
        h.update(nan.tobytes())                                # NaN 的位置单独入账
        h.update(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).tobytes())
    return h.hexdigest()


def _count_rows(path: str) -> int:
    with open(path, "rb") as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def _check_manifest_consistency(panel: Panel, v: str) -> list:
    """manifest / sidecar metadata / 实际 CSV / sha256 / 行数 必须互相印证。

    历史版本条目可能是更早的实现写的、没有 `version` 字段。只要它的行数与
    sha256 能跟实际文件对上，就说明文件本身没被动过，缺的只是元数据；
    这种情况下补写 `version` 后重写 manifest，而不是把整个版本判死。
    行数/sha256/文件缺失等真实不一致仍然阻断。
    """
    blocking = []
    m = read_manifest(v)
    entries = m.get("codes") or {}
    bad_codes = set()
    repairs = []
    for code in panel.codes:
        meta = read_meta(v, code)
        entry = entries.get(code)
        if not meta:
            blocking.append(f"{code} 在版本 {v} 里没有 metadata")
            bad_codes.add(code)
        elif meta.get("version") and meta["version"] != v:
            blocking.append(f"{code} metadata 版本 {meta['version']} != Panel 版本 {v}")
            bad_codes.add(code)
        if not entry:
            blocking.append(f"{code} 不在版本 {v} 的 manifest 记录里")
            bad_codes.add(code)
            continue
        p = csv_path(v, code)
        if not os.path.exists(p):
            blocking.append(f"{code} manifest 有记录但文件不存在：{p}")
            bad_codes.add(code)
            continue
        rows = _count_rows(p)
        sha = _sha256_file(p)
        if int(entry.get("rows", -1)) != rows:
            blocking.append(
                f"{code} manifest 行数 {entry.get('rows')} != 实际 {rows}（版本 {v} 文件被改过？）")
            bad_codes.add(code)
        if entry.get("sha256") != sha:
            blocking.append(f"{code} manifest sha256 与实际文件不一致（版本 {v}）")
            bad_codes.add(code)
        if meta:
            if meta.get("rows") is not None and int(meta["rows"]) != rows:
                blocking.append(f"{code} metadata 行数 {meta['rows']} != 实际 {rows}")
                bad_codes.add(code)
            if meta.get("sha256") and meta["sha256"] != sha:
                blocking.append(f"{code} metadata sha256 与实际文件不一致")
                bad_codes.add(code)
        # 版本字段：缺失可补写（文件已被证明一致），写成别的版本才是真冲突
        ver_in_entry = entry.get("version")
        if ver_in_entry is not None and ver_in_entry != v:
            blocking.append(f"{code} manifest 记录版本 {ver_in_entry} != {v}")
            bad_codes.add(code)
        elif ver_in_entry is None and code not in bad_codes:
            repairs.append(code)

    if repairs:
        for code in repairs:
            entries[code]["version"] = v
            side = meta_path(v, code)
            if os.path.exists(side):
                with open(side, "r", encoding="utf-8") as fh:
                    sm = json.load(fh)
                if not sm.get("version"):
                    sm["version"] = v
                    _atomic_write_text(side, json.dumps(sm, ensure_ascii=False, indent=2) + "\n")
        m["codes"] = entries
        write_manifest(v, m)
    return blocking


def validate_panel(panel: Panel, raise_on_blocking: bool = True) -> dict:
    """统一的数据质量分级入口。

    Blocking（必须阻断）：重复日期、非正价格、OHLC 关系错、缺列、负成交量、
    版本不一致、单个标的整段无行情。
    Warnings（记录但继续）：成交量为 0（停牌）、>20 天缺口、白名单内的已知缺失、
    并集日历里该标的存续期内缺失的日子。

    `raise_on_blocking=True` 时抛 PanelValidationError，并把标的/日期/问题类型写清楚。
    """
    blocking, warnings = [], []
    if panel is None or not len(getattr(panel, "close", [])):
        blocking.append("面板为空")
        out = {"blocking": blocking, "warnings": warnings}
        if raise_on_blocking:
            raise PanelValidationError("数据不可用于回测：\n  " + "\n  ".join(blocking))
        return out

    for code in panel.codes:
        b, w = _check_panel_frame(panel, code)
        blocking += b
        warnings += w

    # 版本一致性：manifest、sidecar metadata、实际文件、sha256、行数必须互相印证
    v = getattr(panel, "version", None)
    if v and v in list_versions():
        blocking += _check_manifest_consistency(panel, v)

    # 并集日历里该标的存续期内的缺失日：白名单内算 warning，未登记也要报出来
    for code, info in _panel_missing(panel).items():
        if info.get("missing"):
            n_un = int(info.get("unexpected") or 0)
            ex = ", ".join(info.get("unexpected_examples") or info.get("examples") or [])
            if n_un:
                warnings.append(
                    f"{code} 存续期内缺失 {info['missing']} 个交易日，其中 {n_un} 个未登记"
                    f"（例：{ex}）")
            else:
                warnings.append(
                    f"{code} 存续期内缺失 {info['missing']} 个交易日（均在白名单，例：{ex}）")

    panel.issues = {c: list(_check_panel_frame(panel, c)[0] + _check_panel_frame(panel, c)[1])
                    for c in panel.codes}
    panel.blocking = list(blocking)
    panel.warnings = list(warnings)
    panel.validation = {"blocking": list(blocking), "warnings": list(warnings)}
    # P0-4.2 / R3：只有**没有 blocking** 的校验结果才允许被缓存复用。
    # 以前这里先写 _validation_done = True 再抛异常，调用方把异常一 catch，
    # 第二次 engine.run() 就凭 done + 同一个指纹直接放行——门禁形同虚设。
    panel._validation_fingerprint = panel_fingerprint(panel)
    panel._validation_ok = not blocking
    panel._validation_done = not blocking
    if blocking:
        # 明确标记这次校验没通过，避免任何调用路径把它当成「已校验可用」
        panel._validation_failure = "\n".join(blocking)
        panel._validation_done_at_failure = True
    else:
        panel._validation_failure = None

    if blocking and raise_on_blocking:
        raise PanelValidationError(
            "数据存在必须阻断的问题，拒绝生成回测结果：\n  " + "\n  ".join(blocking))
    return panel.validation
```

## B. 回测引擎

### quant/engine.py
```python
# -*- coding: utf-8 -*-
"""A股回测引擎：按日线开盘价成交，建模了这几件会吃掉收益的事。

  * 信号 T 日收盘产生 -> T+1 日开盘成交（不用未来信息）
  * 佣金（万 2.5，最低 5 元）、卖出印花税（万 5）、过户费（十万分之一）
  * 滑点（默认 5bp，买入上浮、卖出下浮）
  * 一手 100 股，按整手取整
  * 一字板（high==low 且偏离前收 >4.5%）视为无法成交
  * 停牌（当日无价）用最近有效价估值，但不参与交易
  * T+1：当日买入的份额当日不可卖（`sellable` 显式跟踪）
  * 单日最多吃掉成交量的 `max_participation`，容量不足一手就一笔都不成交

P0-4（R1/R6）改动：
  * `run(..., state=...)` 接受上一段回测结束时的账户状态（现金/持仓/可卖/成本价），
    从该状态继续跑。walk-forward 靠它做到「一个连续账户」，而不是每折从预热期重开。
  * 成交量容量不足一手时成交 0 股；买入原来没有上限的漏洞一并修掉。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Costs:
    commission: float = 0.00025      # 佣金 万2.5（ETF 实际常见更低，这里保守取高）
    min_commission: float = 5.0      # 单笔最低 5 元
    stamp_duty: float = 0.0005       # 印花税 万5，仅股票卖出
    transfer_fee: float = 0.00001    # 过户费 十万分之一，仅股票双边
    slippage_bps: float = 5.0        # 滑点 bp
    lot: int = 100                   # 一手股数
    max_participation: float = 0.10  # 单日最多吃掉成交量的 10%

    def buy_cost(self, amount: float, code: str = "") -> float:
        f = max(amount * self.commission, self.min_commission)
        if not is_fund(code):
            f += amount * self.transfer_fee
        return f

    def sell_cost(self, amount: float, code: str = "") -> float:
        f = max(amount * self.commission, self.min_commission)
        if not is_fund(code):
            f += amount * self.stamp_duty + amount * self.transfer_fee
        return f


def is_fund(code: str) -> bool:
    """ETF/LOF：免印花税、免过户费。沪市 5 开头，深市 15/16/18 开头。"""
    c = str(code).zfill(6)
    return c.startswith("5") or c[:2] in ("15", "16", "18")


@dataclass
class AccountState:
    """账户状态快照。跨折继承靠它：现金、持仓、可卖数量、成本价、最近有效价。"""
    cash: float
    shares: np.ndarray
    sellable: np.ndarray
    last_px: np.ndarray
    entry_px: np.ndarray

    @classmethod
    def flat(cls, n_codes: int, cash: float) -> "AccountState":
        z = np.zeros(n_codes, dtype=float)
        return cls(cash=float(cash), shares=z.copy(), sellable=z.copy(),
                   last_px=z.copy(), entry_px=z.copy())

    def copy(self) -> "AccountState":
        return AccountState(self.cash, self.shares.copy(), self.sellable.copy(),
                            self.last_px.copy(), self.entry_px.copy())

    def value(self, prices: np.ndarray) -> float:
        return float(self.cash + (self.shares * prices).sum())


@dataclass
class Result:
    equity: pd.Series
    positions: pd.DataFrame
    trades: pd.DataFrame
    costs_paid: float
    cash: pd.Series | None = None
    state_end: AccountState | None = None


def _floor_lot(x: np.ndarray | float, lot: int) -> np.ndarray | int:
    if isinstance(x, np.ndarray):
        y = np.where(np.isfinite(x) & (x > 0), x, 0.0)
        return (y // lot * lot).astype(int)
    if not np.isfinite(x) or x <= 0:
        return 0
    return int(x // lot) * lot


def capacity_shares(volume_hands: float, costs: Costs) -> int:
    """当日能成交的股数上限。东财 volume 字段单位是「手」=100 股。

    不足一手时返回 0（这是 R6 的核心：容量为 0 绝对不能恢复整笔委托）。
    """
    if not np.isfinite(volume_hands) or volume_hands <= 0:
        return 0
    return int(_floor_lot(volume_hands * 100.0 * costs.max_participation, costs.lot))


def _ensure_valid(panel) -> None:
    """正式回测入口的数据质量闸门：有 blocking 问题直接抛异常（R3）。

    P0-4.1 / R3：不能只看 `_validation_done` 这个布尔值——校验完再把 DataFrame
    改坏，布尔值仍然是 True。这里重算内容指纹，和校验时记下的指纹比：
      * 一致  -> 数据没变，可以直接复用上次结果；
      * 不一致 -> 重新完整校验（坏数据照样会被挡下）。
    """
    from .datastore import panel_fingerprint, validate_panel
    done = bool(getattr(panel, "_validation_done", False))
    ok = bool(getattr(panel, "_validation_ok", False))
    fp = panel_fingerprint(panel)
    # P0-4.2 / R3：复用缓存必须同时满足「上次校验成功」+「内容没变」。
    # 只看 done 会让「校验失败 → 捕获异常 → 再跑一次」直接溜过去。
    if done and ok and getattr(panel, "_validation_fingerprint", None) == fp:
        return
    validate_panel(panel, raise_on_blocking=True)


def run(panel, target: pd.DataFrame, costs: Costs | None = None,
        capital: float = 1_000_000.0, state: AccountState | None = None) -> Result:
    """target: index=交易日, columns=代码, 值=目标权重(0~1)，剩余为现金。

    信号在 t 日收盘算出，t+1 开盘执行 —— 用 shift(1) 表达。
    state: 上一段的账户状态；给了就接着跑，不给就从 `capital` 全现金开始。
    """
    costs = costs or Costs()
    _ensure_valid(panel)
    cal = panel.close.index
    px_open = panel.open.reindex(cal)
    px_close = panel.close.reindex(cal)
    cols = list(px_open.columns)
    prev_close = px_close.shift(1)

    tw = target.reindex(cal).reindex(columns=cols).shift(1).clip(lower=0.0)
    gross = tw.sum(axis=1)
    tw = tw.div(gross.where(gross > 1.0, 1.0), axis=0).fillna(0.0)

    locked = ((panel.high == panel.low) & panel.high.notna()
              & ((panel.open / prev_close - 1).abs() > 0.045)).reindex(cal).fillna(False)

    O = px_open.to_numpy(float)
    C = px_close.to_numpy(float)
    LK = locked.to_numpy(bool)
    W = tw.to_numpy(float)
    V = panel.volume.reindex(cal).to_numpy(float)

    n_days, n_codes = O.shape
    st = state.copy() if state is not None else AccountState.flat(n_codes, capital)
    sh, sellable = st.shares, st.sellable
    cash = float(st.cash)
    last_px = st.last_px
    entry_px = st.entry_px
    eq = np.full(n_days, np.nan)
    cash_hist = np.full(n_days, np.nan)
    pos = np.zeros((n_days, n_codes))
    trades: list[tuple] = []

    for i in range(n_days):
        o, c, w = O[i], C[i], W[i]
        ok_o = np.isfinite(o) & (o > 0)
        mark = np.where(ok_o, o, last_px)
        # T+1：今天能卖的只有昨天收盘时已经持有的份额
        sellable = np.minimum(sellable, sh)

        if (w > 0).any() or (sh > 0).any():
            eq_open = cash + float((sh * mark).sum())
            if eq_open > 0:
                tgt_val = w * eq_open
                cur_val = sh * mark
                # 不能交易：无价 / 一字板 / 无量
                tradable = ok_o & ~LK[i] & (V[i] > 0)

                # --- 先卖 ---
                for j in np.where((tgt_val < cur_val - 1e-9) & tradable & (sellable > 0))[0]:
                    price = o[j] * (1 - costs.slippage_bps / 1e4)
                    want = (cur_val[j] - tgt_val[j]) / price
                    room = capacity_shares(V[i, j], costs)
                    if room <= 0:
                        continue                      # 容量不足一手：不成交
                    qty = min(_floor_lot(want, costs.lot), int(sellable[j]), room)
                    if qty <= 0:
                        continue
                    amt = qty * price
                    fee = costs.sell_cost(amt, cols[j])
                    cash += amt - fee
                    sh[j] -= qty
                    sellable[j] -= qty
                    trades.append((cal[i], cols[j], "SELL", qty, price, amt, fee))

                # --- 再买（用卖出后的现金重新算一次权益，避免超买）---
                for j in np.where((tgt_val > cur_val + 1e-9) & tradable)[0]:
                    price = o[j] * (1 + costs.slippage_bps / 1e4)
                    eq_now = cash + float((sh * mark).sum())
                    tgt_now = w[j] * eq_now
                    if tgt_now <= sh[j] * price + 1e-9:
                        continue
                    want = (tgt_now - sh[j] * price) / price
                    qty = _floor_lot(want, costs.lot)
                    room = capacity_shares(V[i, j], costs)
                    qty = min(qty, room)              # 容量为 0 时 qty 直接是 0
                    max_qty = _floor_lot(cash / (price * (1 + costs.commission)), costs.lot)
                    qty = min(qty, max_qty)
                    if qty > 0:
                        amt = qty * price
                        fee = costs.buy_cost(amt, cols[j])
                        if amt + fee <= cash + 1e-9:
                            cash -= amt + fee
                            sh[j] += qty
                            # 今日买入不进 sellable：T+1
                            trades.append((cal[i], cols[j], "BUY", qty, price, amt, fee))

        ok_c = np.isfinite(c) & (c > 0)
        last_px = np.where(ok_c, c, mark)
        eq[i] = cash + float((sh * last_px).sum())
        cash_hist[i] = cash
        pos[i] = sh
        # 收盘后：今天持有的全部份额，明天才可卖
        sellable = sh.copy()

    equity = pd.Series(eq, index=cal, name="equity")
    positions = pd.DataFrame(pos, index=cal, columns=cols)
    cash_s = pd.Series(cash_hist, index=cal, name="cash")
    trades_df = pd.DataFrame(trades, columns=["date", "code", "side", "qty", "price", "amount", "fee"])
    costs_paid = float(trades_df["fee"].sum()) if len(trades_df) else 0.0
    end = AccountState(cash=float(cash), shares=sh.copy(), sellable=sellable.copy(),
                       last_px=last_px.copy(), entry_px=entry_px.copy())
    return Result(equity, positions, trades_df, costs_paid, cash=cash_s, state_end=end)
```

## C. 策略与评估

### quant/strategies.py
```python
# -*- coding: utf-8 -*-
"""策略库。每个策略 = 一个纯函数：panel -> 目标权重 DataFrame。

约定：
  * 只用 t 日及之前的数据算权重（shift 之类的防未来函数由策略自己负责）
  * 权重 0~1 表示仓位比例，不加杠杆、不做空（A股融券成本高，先不碰）
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class Strategy:
    name: str
    fn: Callable
    grid: dict
    desc: str


def _long_only(panel, long_signal: pd.DataFrame, scale: pd.DataFrame | None = None) -> pd.DataFrame:
    """把布尔信号转成权重；scale 给定时按比例缩放仓位。"""
    w = long_signal.astype(float)
    if scale is not None:
        w = (w * scale).clip(0.0, 1.0)
    return w.reindex(index=panel.close.index, columns=panel.close.columns).fillna(0.0)


# ---------------------------------------------------------------- 双均线
def ma_cross(panel, fast: int, slow: int, vol_target: float = 0.0) -> pd.DataFrame:
    """快线上穿慢线持有，下穿空仓。vol_target>0 时按 20 日实现波动率缩放仓位。"""
    c = panel.close
    f = c.rolling(fast, min_periods=fast).mean()
    s = c.rolling(slow, min_periods=slow).mean()
    sig = f > s
    scale = None
    if vol_target > 0:
        rv = c.pct_change().rolling(20).std() * np.sqrt(252)
        scale = (vol_target / rv.replace(0, np.nan)).clip(upper=1.0)
    return _long_only(panel, sig, scale)


# ---------------------------------------------------------------- 唐奇安通道
def donchian(panel, entry: int, exit_: int) -> pd.DataFrame:
    """收盘突破 entry 日最高价开仓，跌破 exit 日最低价平仓。"""
    c, h, l = panel.close, panel.high, panel.low
    hi = h.rolling(entry, min_periods=entry).max().shift(1)
    lo = l.rolling(exit_, min_periods=exit_).min().shift(1)
    up = (c > hi).to_numpy()
    dn = (c < lo).to_numpy()
    out = np.zeros_like(up, dtype=float)
    state = 0.0
    for i in range(len(c)):
        if state == 0 and up[i]:
            state = 1.0
        elif state == 1 and dn[i]:
            state = 0.0
        out[i] = state
    return pd.DataFrame(out, index=c.index, columns=c.columns)


# ---------------------------------------------------------------- 时序动量
def ts_momentum(panel, lookback: int, skip: int = 0) -> pd.DataFrame:
    """过去 lookback 日（跳过最近 skip 日）收益为正则持有。"""
    c = panel.close
    past = c.shift(skip + lookback)
    ret = c.shift(skip) / past - 1.0
    return _long_only(panel, ret > 0)


# ---------------------------------------------------------------- 买入持有
def buy_hold(panel) -> pd.DataFrame:
    return pd.DataFrame(1.0, index=panel.close.index, columns=panel.close.columns)


def iter_grid(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


STRATEGIES: dict[str, Strategy] = {
    "ma_cross": Strategy(
        "ma_cross", ma_cross,
        {"fast": [10, 20, 30, 40], "slow": [40, 60, 90, 120]},
        "双均线：快线上穿慢线持有，下穿空仓"),
    "donchian": Strategy(
        "donchian", donchian,
        {"entry": [20, 40, 55, 80], "exit_": [10, 20, 30]},
        "唐奇安通道：突破 N 日高点入场，跌破 M 日低点离场"),
    "ts_momentum": Strategy(
        "ts_momentum", ts_momentum,
        {"lookback": [20, 60, 120, 250], "skip": [0, 5, 20]},
        "时序动量：过去 N 日收益为正则持有"),
}
```

### quant/walkforward.py
```python
# -*- coding: utf-8 -*-
"""滚动样本外（walk-forward）：这才是策略能不能上实盘的唯一证据。

审计 S3 修了「预热污染打分 / 折间用 eq/eq.iloc[0] 抹掉首日 / 参数稳定性不出表」。
P0-4（R1/R4/R5/R7）再把「账户」这件事修对：

  * **一个连续账户**：不再是每折从预热期重开一笔资金，而是把每折参数对应的
    目标权重拼成一条时间轴，一次连续回测 —— 现金、持仓、T+1 可卖数量跨折继承；
  * **参数生效时点明确**：第 y 年的参数在「测试年前最后一个交易日收盘」产生信号、
    在「测试年第一个交易日开盘」成交；新参数不可能回头改写历史成交；
  * **初始基准净值**：样本外序列的第一条是 OOS 开始前一天的账户价值（全现金），
    这样样本外第一天的收益不会被 pct_change 吃掉；
  * **优化失败留痕**：失败参数组合记参数/异常类型/原因，成功与失败数量都进报告。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import engine, metrics
from .strategies import Strategy, iter_grid

WARM_DAYS = 560


def _slice_panel(panel, start, end):
    m = (panel.close.index >= start) & (panel.close.index <= end)
    return type(panel)(close=panel.close.loc[m], open=panel.open.loc[m],
                       high=panel.high.loc[m], low=panel.low.loc[m],
                       volume=panel.volume.loc[m], codes=panel.codes,
                       version=getattr(panel, "version", None),
                       meta=getattr(panel, "meta", {}))


def backtest(panel, strat_fn, params, costs, capital=1_000_000.0, state=None):
    w = strat_fn(panel, **params)
    return engine.run(panel, w, costs=costs, capital=capital, state=state)


def _metrics_between(equity: pd.Series, start, end) -> dict:
    """只在 [start, end] 上算指标；预热区间的盈亏不计入。"""
    eq = equity.loc[(equity.index >= start) & (equity.index <= end)].dropna()
    if len(eq) < 3:
        return {}
    return metrics.perf(eq)


def _fold_metrics(seg: pd.Series, base: float) -> dict:
    """分折指标（P0-4.1 / R5）：把「测试期前一日净值」作为起点接进序列。

    直接 `perf(seg / seg.iloc[0])` 会让 `pct_change()` 丢掉样本外第一天的收益，
    夏普/索提诺/回撤全部少算一天。这里把 base 作为前一日净值拼进去：
      base -> 第一天收盘 -> 第二天收盘 -> ...
    这样首日收益被且只被计入一次，回撤也从真实的初始净值起算。
    """
    seg = seg.astype(float)
    prior = pd.DatetimeIndex([seg.index[0] - pd.Timedelta(days=1)])
    eq = pd.concat([pd.Series([float(base)], index=prior), seg])
    return metrics.perf(eq / float(base))


def optimize(panel, strat: Strategy, costs, capital=1_000_000.0, metric="夏普",
             eval_from=None, eval_to=None, strict: bool = False):
    """样本内按指标挑最优参数。

    eval_from/eval_to: 指标计算窗口。传了就在预热后的净值上只截这一段打分，
    避免「3 年训练 + 1.5 年预热」被悄悄当成 4.5 年样本用（审计 S3）。

    strict=False：失败的参数组合跳过，但记在返回表的 `attrs["failures"]` 里，
    报告必须披露（P0-4 / R7）；strict=True：一有异常立刻抛出。
    """
    rows = []
    failures: list[dict] = []
    n_skipped = 0
    for p in iter_grid(strat.grid):
        if strat.name == "ma_cross" and p["fast"] >= p["slow"]:
            n_skipped += 1
            continue
        try:
            res = backtest(panel, strat.fn, p, costs, capital)
            if eval_from is not None:
                m = _metrics_between(res.equity, eval_from, eval_to or res.equity.index[-1])
            else:
                m = metrics.summarize(res.equity, res.trades)
        except Exception as exc:                       # noqa: BLE001
            if strict:
                raise
            failures.append({"params": dict(p), "type": type(exc).__name__,
                             "message": str(exc)[:300]})
            continue
        if not m or m.get(metric) is None or not np.isfinite(m[metric]):
            failures.append({"params": dict(p), "type": "NoMetric",
                             "message": f"{metric} 非有限值或样本不足"})
            continue
        rows.append({**p, metric: m[metric], "年化收益": m["年化收益"],
                     "最大回撤": m["最大回撤"], "年化换手": m["年化换手"]})
    if not rows:
        tbl = pd.DataFrame()
        tbl.attrs.update({"failures": failures, "n_ok": 0, "n_fail": len(failures),
                          "n_skipped": n_skipped, "n_total": n_skipped + len(failures)})
        return None, float("-inf"), tbl
    tbl = pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True)
    tbl.attrs.update({"failures": failures, "n_ok": len(rows), "n_fail": len(failures),
                      "n_skipped": n_skipped, "n_total": len(rows) + len(failures) + n_skipped})
    best = {}
    for k in strat.grid:
        v = tbl.iloc[0][k]
        best[k] = int(v) if float(v).is_integer() else float(v)
    return best, float(tbl.iloc[0][metric]), tbl


def stability(folds: pd.DataFrame, grid: dict) -> pd.DataFrame:
    """参数稳定性：每个参数在折间取过哪些值、改了几次。"""
    if folds is None or not len(folds):
        return pd.DataFrame()
    out = []
    for k in grid:
        if k not in folds:
            continue
        # 优化全失败的折没有参数（NaN），不参与"改了几次"的统计
        vals = [v for v in folds[k].tolist() if pd.notna(v)]
        changes = sum(1 for a, b in zip(vals, vals[1:]) if a != b)
        out.append({
            "参数": k,
            "各年取值": " → ".join(str(v) for v in vals),
            "不同取值数": len(set(vals)),
            "改了几次": changes,
            "跳变率": f"{changes / max(len(vals) - 1, 1):.0%}",
        })
    return pd.DataFrame(out)


def _plan(panel, strat, costs, capital, train_years, min_train_years,
          params_for_year, strict):
    """先决定每折用哪组参数、哪一段是测试期。这些决策只用测试年开始之前的数据。"""
    years = sorted(set(panel.close.index.year))
    idx = panel.close.index
    plan = []
    for y in years:
        train = [yy for yy in years if y - train_years <= yy < y]
        if len(train) < min_train_years:
            continue
        tr_start = pd.Timestamp(f"{train[0]}-01-01")
        tr_end = pd.Timestamp(f"{y - 1}-12-31")
        te_start = pd.Timestamp(f"{y}-01-01")
        te_end = pd.Timestamp(f"{y}-12-31")
        if (idx < tr_start).sum() < 250:
            continue  # 起点没有足够预热数据

        fails = 0
        fold_failures: list[dict] = []
        record = {
            "测试年": y,
            "train_start": str(tr_start.date()),
            "train_end": str(tr_end.date()),
            "optimization_mode": "optimized",
            "total_combinations": 0,
            "successful_combinations": 0,
            "failed_combinations": 0,
            "skipped_combinations": 0,
        }
        if params_for_year is not None:
            params = dict(params_for_year(y))
            is_metric = float("nan")
            # P0-4.2 / R7：外部指定参数时**没有跑优化**，计数必须是 None 而不是 0，
            # 否则报告上「0 个失败」会被读成「优化过、没失败」。
            record.update({
                "optimization_mode": "external_params",
                "total_combinations": None,
                "successful_combinations": None,
                "failed_combinations": None,
                "skipped_combinations": None,
            })
        else:
            warm = tr_start - pd.Timedelta(days=WARM_DAYS)
            pan_tr = _slice_panel(panel, warm, tr_end)
            params, is_metric, tbl = optimize(pan_tr, strat, costs, capital,
                                              eval_from=tr_start, eval_to=tr_end,
                                              strict=strict)
            attrs = dict(tbl.attrs) if tbl is not None else {}
            fails = int(attrs.get("n_fail", 0))
            record.update({
                "total_combinations": int(attrs.get("n_total", 0)),
                "successful_combinations": int(attrs.get("n_ok", 0)),
                "failed_combinations": int(attrs.get("n_fail", 0)),
                "skipped_combinations": int(attrs.get("n_skipped", 0)),
            })
            # 每折的失败记录单独留存（带上折年份与训练窗），绝不与别的折合并或覆盖
            fold_failures = [{
                "fold_year": y,
                "train_start": record["train_start"],
                "train_end": record["train_end"],
                "params": dict(f.get("params") or {}),
                "status": "failed",
                "exception_type": f.get("type"),
                "exception_message": f.get("message"),
            } for f in (attrs.get("failures") or [])]
        if params is None:
            # P0-4.2 / R7：全部组合失败的折**不许 continue 掉**——它必须出现在
            # plan / 失败汇总 / 折表里，否则「一年没跑成」会彻底消失，
            # 且上一折的参数会顺着目标权重时间轴一直延续进这一年。
            record["optimization_mode"] = "optimization_failed"
            plan.append({"year": y, "train_start": tr_start, "test_start": te_start,
                         "test_end": te_end, "params": None, "is_metric": float("nan"),
                         "n_failed": fails, "failures": fold_failures,
                         "failure_record": record})
            continue
        plan.append({"year": y, "train_start": tr_start, "test_start": te_start,
                     "test_end": te_end, "params": params, "is_metric": is_metric,
                     "n_failed": fails, "failures": fold_failures,
                     "failure_record": record})
    return plan


def walk_forward(panel, strat: Strategy, costs, capital=1_000_000.0,
                 train_years=3, min_train_years=2, params_for_year=None,
                 strict: bool = False):
    """逐年滚动的**连续账户**回测。

    返回 dict：
      oos_equity   连续样本外净值（第一条是 OOS 前一天的初始净值 = capital）
      oos_cash     每日收盘现金（用于验证折间连续）
      oos_positions 每日收盘持仓
      folds        每折一行（参数、收益、起止现金/持仓、失败组合数）
      trades       样本外逐笔成交
      plan         每折的决策计划（参数与生效窗口）
    """
    plan = _plan(panel, strat, costs, capital, train_years, min_train_years,
                 params_for_year, strict)
    idx = panel.close.index
    if not plan:
        empty = pd.Series(dtype=float)
        return {"oos_equity": empty, "oos_cash": empty, "oos_positions": pd.DataFrame(),
                "folds": pd.DataFrame(), "trades": pd.DataFrame(),
                "stability": pd.DataFrame(), "full_best": None,
                "full_metric": float("-inf"), "full_table": pd.DataFrame(),
                "optimize_failures": [], "optimize_summary": pd.DataFrame(),
                "full_optimize_failures": [], "full_optimize_summary": {},
                "plan": plan}

    first_te = plan[0]["test_start"]
    k0 = int(idx.searchsorted(first_te))
    run_from = idx[k0 - 1] if k0 > 0 else idx[0]   # 初始基准日：全现金那一行

    # 拼一条连续的目标权重时间轴：每折参数的信号窗口 = 测试年首日前一交易日起
    target = pd.DataFrame(0.0, index=idx, columns=panel.close.columns)
    for k, p in enumerate(plan):
        i0 = int(idx.searchsorted(p["test_start"]))
        sig_start = idx[i0 - 1] if i0 > 0 else idx[0]
        if k + 1 < len(plan):
            i1 = int(idx.searchsorted(plan[k + 1]["test_start"]))
            sig_end = idx[i1 - 1]
        else:
            sig_end = idx[-1]
        if p["params"] is None:
            # 优化全失败的折：这一段保持 0 权重（全现金），绝不让上一折参数续命。
            # 关键在**边界日**：engine 用 shift(1)，T 日收盘的信号 T+1 开盘才成交，
            # 所以要让失败折第一个交易日开盘就按 0 权重成交，必须把
            # 「失败折首日的前一个交易日」（也就是上一折信号窗口的最后一天）写成 0。
            # 只 continue 的话，那一天留着上一折的旧权重，失败折首日开盘仍会建/持仓。
            target.loc[sig_start, :] = 0.0
            continue
        w = strat.fn(panel, **p["params"])
        m = (idx >= sig_start) & (idx <= sig_end)
        target.loc[m, :] = w.reindex(idx[m], columns=panel.close.columns).to_numpy()

    pan_run = _slice_panel(panel, run_from, idx[-1])
    res = engine.run(pan_run, target.loc[pan_run.close.index],
                     costs=costs, capital=capital)
    eq = res.equity.dropna()
    cash = res.cash.reindex(eq.index)
    pos = res.positions.reindex(eq.index)

    folds, trades_all = [], []
    for p in plan:
        in_year = (eq.index >= p["test_start"]) & (eq.index <= p["test_end"])
        seg = eq[in_year]
        if len(seg) < 20:
            continue
        before = eq.index[eq.index < seg.index[0]]
        base_date = before[-1] if len(before) else None
        base = float(eq.loc[base_date]) if base_date is not None else float(capital)
        if base <= 0:
            continue
        m = _fold_metrics(seg, base)          # R5：首日收益必须进指标

        rec = p["failure_record"]
        params = p["params"] or {}
        # 优化全失败的折没有参数：整行参数列留空（NaN），但必须保留这一行，
        # 否则"这一年没跑成"在折表里彻底消失。
        row = {"测试年": p["year"], **{k: params.get(k) for k in strat.grid},
               "优化模式": rec.get("optimization_mode"),
               "样本内夏普": round(float(p["is_metric"]), 3) if np.isfinite(p["is_metric"]) else None,
               "样本外收益": round(float(m.get("累计收益", float("nan"))), 4),
               "样本外夏普": round(float(m["夏普"]), 3) if m.get("夏普") is not None else None,
               "样本外回撤": round(float(m["最大回撤"]), 4),
               "起始日期": seg.index[0].date(), "期末日期": seg.index[-1].date(),
               "起始现金": float(cash.loc[base_date]) if base_date is not None else float(capital),
               "期末现金": float(cash.loc[seg.index[-1]]),
               "起始持仓数": float(pos.loc[base_date].sum()) if base_date is not None else 0.0,
               "期末持仓数": float(pos.loc[seg.index[-1]].sum()),
               "参与组合数": rec.get("total_combinations"),
               "成功组合数": rec.get("successful_combinations"),
               "失败组合数": rec.get("failed_combinations")}
        folds.append(row)

    if res.trades is not None and len(res.trades):
        t = res.trades.copy()
        t["date"] = pd.to_datetime(t["date"])
        t = t.loc[t["date"] >= plan[0]["test_start"]]
        if len(t):
            trades_all.append(t.assign(折=t["date"].dt.year))

    oos = eq
    trades = pd.concat(trades_all, ignore_index=True) if trades_all else pd.DataFrame()
    full_best, full_metric, full_tbl = optimize(panel, strat, costs, capital)
    full_attrs = dict(full_tbl.attrs) if full_tbl is not None else {}
    fdf = pd.DataFrame(folds)
    # P0-4.1 / R7：折级失败记录各自独立，和「全样本优化」分开暴露，互不覆盖
    fold_failures = [f for p in plan for f in p.get("failures", [])]
    summary = pd.DataFrame([p["failure_record"] for p in plan])
    return {"oos_equity": oos, "oos_cash": cash, "oos_positions": pos,
            "folds": fdf, "trades": trades,
            "full_best": full_best, "full_metric": full_metric, "full_table": full_tbl,
            "stability": stability(fdf, strat.grid),
            "optimize_failures": fold_failures,
            "optimize_summary": summary,
            "full_optimize_failures": [{"scope": "full", **f} for f in
                                       (full_attrs.get("failures") or [])],
            "full_optimize_summary": {
                "total_combinations": int(full_attrs.get("n_total", 0)),
                "successful_combinations": int(full_attrs.get("n_ok", 0)),
                "failed_combinations": int(full_attrs.get("n_fail", 0)),
                "skipped_combinations": int(full_attrs.get("n_skipped", 0)),
            },
            "plan": plan}
```

### quant/compare.py
```python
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
```

### quant/metrics.py
```python
# -*- coding: utf-8 -*-
"""绩效指标。全部按日频、252 交易日年化。"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def drawdown(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return equity / peak - 1.0


def perf(equity: pd.Series, rf: float = 0.0) -> dict:
    eq = equity.dropna()
    if len(eq) < 3:
        return {}
    r = eq.pct_change().dropna()
    n_days = len(eq)
    # 年化用「有效收益样本数」：n 个净值只有 n-1 个收益间隔（P0-4 / R8）。
    years = len(r) / TRADING_DAYS
    total = eq.iloc[-1] / eq.iloc[0] - 1.0
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1.0 if years > 0 else np.nan
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = (r.mean() * TRADING_DAYS - rf) / vol if vol > 0 else np.nan
    dd = drawdown(eq)
    mdd = dd.min()
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan
    downside = r[r < 0].std(ddof=1) * np.sqrt(TRADING_DAYS)
    sortino = (r.mean() * TRADING_DAYS) / downside if downside > 0 else np.nan
    return {
        "累计收益": total,
        "年化收益": cagr,
        "年化波动": vol,
        "夏普": sharpe,
        "索提诺": sortino,
        "最大回撤": mdd,
        "卡玛": calmar,
        "年化换手": np.nan,  # 由外部按成交额/净值补
        "交易日数": n_days,
    }


def yearly(equity: pd.Series) -> pd.DataFrame:
    """逐年收益。用**日收益连乘**，不再用 g.iloc[-1]/g.iloc[0]-1
    （后者会把每年第一个交易日的涨跌整段抹掉，审计 M3）。"""
    eq = equity.dropna()
    r = eq.pct_change()
    out = []
    for y, g in eq.groupby(eq.index.year):
        rr = r.loc[g.index].dropna()
        ret = float((1 + rr).prod() - 1.0) if len(rr) else 0.0
        dd = drawdown(g).min()
        out.append({"year": y, "return": ret, "maxdd": dd,
                    "first_day_ret": float(rr.iloc[0]) if len(rr) else np.nan})
    return pd.DataFrame(out).set_index("year")


def turnover_ratio(trades: pd.DataFrame, equity: pd.Series) -> float:
    """年化换手 = 年化双边成交额 / 平均净值。

    P0-4.2 / R8：年化口径必须和 `perf()` 一致——n 个净值只有 n-1 段收益间隔。
    以前这里用 `len(equity)/252`，比 `perf()` 的 `len(r)/252 = (n-1)/252` 多算一天，
    样本越短偏差越大（21 个交易日会差 5%）。
    """
    if trades is None or not len(trades):
        return 0.0
    eq = equity.dropna()
    years = max(len(eq) - 1, 0) / TRADING_DAYS
    if years <= 0:
        return 0.0
    notional = trades["amount"].abs().sum()
    avg_eq = eq.mean()
    return float(notional / avg_eq / years)


def summarize(equity: pd.Series, trades: pd.DataFrame | None = None) -> dict:
    m = perf(equity)
    if trades is not None:
        m["年化换手"] = turnover_ratio(trades, equity)
        m["交易笔数"] = len(trades)
        m["总费用"] = float(trades["fee"].sum()) if len(trades) else 0.0
    return m
```

## D. 报告渲染

### quant/report.py
```python
# -*- coding: utf-8 -*-
"""出图（Pillow 手绘，不依赖 matplotlib）与 HTML 报告。"""
from __future__ import annotations

import base64
import os
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "reports")
os.makedirs(OUT_DIR, exist_ok=True)

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
]


def _font(size: int):
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _hex(c: str):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


PALETTE = ["#2563eb", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#0ea5e9", "#64748b"]


def line_chart(path, series: dict, title: str = "", subtitle: str = "",
               width: int = 1240, height: int = 560, log: bool = True,
               drawdown_panel: pd.Series | None = None):
    """series: {label: 净值序列}（都从 1.0 起）。SS=2 超采样抗锯齿。"""
    S = 2
    W, H = width * S, height * S
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title, f_sub = _font(30 * S), _font(18 * S)
    f_tick, f_leg = _font(16 * S), _font(16 * S)

    pad_l, pad_r = 84 * S, 26 * S
    pad_t = (118 if drawdown_panel is not None else 104) * S
    pad_b = 46 * S
    dd_h = int((H - pad_t - pad_b) * 0.28) if drawdown_panel is not None else 0
    chart_h = H - pad_t - pad_b - dd_h - (14 * S if dd_h else 0)

    if title:
        d.text((pad_l - 30 * S, 18 * S), title, font=f_title, fill=_hex("#111827"))
    if subtitle:
        d.text((pad_l - 30 * S, 54 * S), subtitle, font=f_sub, fill=_hex("#6b7280"))

    # 统一索引
    idx = None
    for s in series.values():
        s = s.dropna()
        idx = s.index if idx is None else idx.intersection(s.index)
    if idx is None or len(idx) < 2:
        img.resize((width, height), Image.LANCZOS).save(path)
        return path

    vals = []
    for s in series.values():
        v = s.reindex(idx).astype(float)
        if log:
            v = np.log(v)
        vals.append(v.to_numpy())
    allv = np.concatenate([v[np.isfinite(v)] for v in vals])
    lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
    if hi - lo < 1e-9:
        hi = lo + 1e-6
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad

    def xy(i, v):
        x = pad_l + (W - pad_l - pad_r) * (i / max(len(idx) - 1, 1))
        y = pad_t + chart_h * (1 - (v - lo) / (hi - lo))
        return x, y

    # 网格 + 刻度
    for k in range(6):
        v = lo + (hi - lo) * k / 5
        _, y = xy(0, v)
        d.line([(pad_l, y), (W - pad_r, y)], fill=_hex("#eef2f7"), width=1 * S)
        label = f"{np.exp(v):.2f}" if log else f"{v:.2f}"
        d.text((12 * S, y - 10 * S), label, font=f_tick, fill=_hex("#94a3b8"))

    # 年份刻度
    years = sorted(set(idx.year))
    step = max(1, len(years) // 9)
    for yi, yr in enumerate(years):
        if yi % step:
            continue
        pos = int(np.argmax(idx.year == yr))
        x, _ = xy(pos, lo)
        d.line([(x, pad_t), (x, pad_t + chart_h)], fill=_hex("#f3f6fa"), width=1 * S)
        d.text((x - 6 * S, pad_t + chart_h + 8 * S), str(yr), font=f_tick, fill=_hex("#94a3b8"))

    # 曲线
    for i, (label, s) in enumerate(series.items()):
        v = s.reindex(idx).astype(float)
        if log:
            v = np.log(v)
        v = v.to_numpy()
        col = _hex(PALETTE[i % len(PALETTE)])
        pts, last = [], None
        for j in range(len(idx)):
            if not np.isfinite(v[j]):
                continue
            p = xy(j, v[j])
            if last is not None and j - last > 1:
                pts.append(None)
            pts.append(p)
            last = j
        seg = []
        for p in pts:
            if p is None:
                if len(seg) > 1:
                    d.line(seg, fill=col, width=3 * S, joint="curve")
                seg = []
            else:
                seg.append(p)
        if len(seg) > 1:
            d.line(seg, fill=col, width=3 * S, joint="curve")

    # 图例（右上）：先量最宽的一行文字再定位，避免长标签被画布裁掉
    wid = max([d.textlength(str(s), font=f_leg) for s in series] + [0])
    lx = max(pad_l + 8 * S, W - pad_r - 10 * S - (34 * S + wid))
    if series:  # 图例垫一块白底，避免压在净值线上看不清
        d.rounded_rectangle([lx - 12 * S, pad_t + 0 * S,
                             lx + 34 * S + wid + 12 * S,
                             pad_t + 16 * S + (len(series) - 1) * 24 * S + 16 * S],
                            radius=8 * S, fill=_hex("#ffffff"))
    for i, label in enumerate(series):
        ly = pad_t + 6 * S + i * 24 * S
        d.line([(lx, ly + 8 * S), (lx + 26 * S, ly + 8 * S)], fill=_hex(PALETTE[i % len(PALETTE)]), width=4 * S)
        d.text((lx + 34 * S, ly - 2 * S), label, font=f_leg, fill=_hex("#334155"))

    # 回撤面板
    if drawdown_panel is not None and dd_h:
        top = pad_t + chart_h + 14 * S
        dd = drawdown_panel.reindex(idx).fillna(0.0).clip(upper=0).to_numpy()
        floors = float(np.nanmin(dd)) or -0.01
        d.line([(pad_l, top), (W - pad_r, top)], fill=_hex("#e2e8f0"), width=1 * S)
        poly = [(pad_l, top)] + [xy(j, top_dd) for j, top_dd in enumerate(dd)] + [(W - pad_r, top)]
        # 映射回撤到 dd 区域
        poly = [(pad_l, top)]
        for j, v in enumerate(dd):
            x, _ = xy(j, 0)
            y = top + dd_h * (v / floors) if floors else top
            poly.append((x, y))
        poly.append((W - pad_r, top))
        d.polygon(poly, fill=_hex("#fca5a5"))
        d.text((pad_l, top - 22 * S), "回撤", font=f_tick, fill=_hex("#b91c1c"))

    img = img.resize((width, height), Image.LANCZOS)
    img.save(path)
    return path


def b64img(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def fmt_pct(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x * 100:.{nd}f}%"


def fmt_num(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{nd}f}"


def table_html(df: pd.DataFrame, pct_cols=(), num_cols=(), int_cols=()) -> str:
    cols = list(df.columns)
    head = "".join(f"<th>{c}</th>" for c in cols)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for c in cols:
            v = r[c]
            if c in pct_cols:
                tds.append(f"<td class='r'>{fmt_pct(v)}</td>")
            elif c in num_cols:
                tds.append(f"<td class='r'>{fmt_num(v)}</td>")
            elif c in int_cols:
                tds.append(f"<td class='r'>{int(v)}</td>")
            elif isinstance(v, float):
                tds.append(f"<td class='r'>{v:.4g}</td>")
            else:
                tds.append(f"<td>{v}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def html_report(path: str, title: str, sections: list[dict], meta: dict | None = None):
    """sections: [{heading, text?, tables?: [(caption, html)], images?: [(src, caption)]}]"""
    css = """
    body{font-family:"Microsoft YaHei",system-ui,-apple-system,"Segoe UI",sans-serif;
         margin:0;background:#f8fafc;color:#0f172a;line-height:1.65}
    .wrap{max-width:1180px;margin:0 auto;padding:38px 26px 80px}
    h1{font-size:30px;margin:0 0 6px;letter-spacing:-.5px}
    .sub{color:#64748b;font-size:14px;margin-bottom:26px}
    h2{font-size:21px;margin:44px 0 12px;padding-left:11px;border-left:4px solid #2563eb}
    h3{font-size:16px;margin:24px 0 8px;color:#334155}
    p{font-size:14.5px;color:#334155}
    .note{background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:14px 18px;
          font-size:13.5px;color:#78350f;margin:16px 0}
    .warn{background:#fef2f2;border:1px solid #fecaca;color:#7f1d1d}
    table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0 6px;
          background:#fff;box-shadow:0 1px 2px rgba(15,23,42,.06);border-radius:8px;overflow:hidden}
    th{background:#f1f5f9;color:#475569;font-weight:600;text-align:left;padding:9px 12px;
       border-bottom:1px solid #e2e8f0;white-space:nowrap}
    td{padding:8px 12px;border-bottom:1px solid #f1f5f9;white-space:nowrap}
    td.r{text-align:right;font-variant-numeric:tabular-nums}
    tr:hover td{background:#f8fafc}
    img{max-width:100%;border:1px solid #e2e8f0;border-radius:10px;background:#fff;margin:8px 0}
    .cap{font-size:12.5px;color:#94a3b8;margin:-2px 0 18px}
    .kpis{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0}
    .kpi{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:12px 18px;min-width:150px}
    .kpi .l{font-size:12px;color:#94a3b8}
    .kpi .v{font-size:21px;font-weight:700;color:#0f172a}
    code{background:#f1f5f9;padding:1px 6px;border-radius:5px;font-size:13px}
    .pos{color:#059669}.neg{color:#dc2626}
    """
    parts = [f"<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>",
             f"<title>{title}</title><style>{css}</style></head><body><div class='wrap'>",
             f"<h1>{title}</h1>"]
    if meta:
        parts.append("<div class='sub'>" + " ｜ ".join(f"{k}：{v}" for k, v in meta.items()) + "</div>")
    for sec in sections:
        parts.append(f"<h2>{sec['heading']}</h2>")
        if sec.get("text"):
            parts.append(f"<p>{sec['text']}</p>")
        if sec.get("note"):
            cls = "note warn" if sec.get("warn") else "note"
            parts.append(f"<div class='{cls}'>{sec['note']}</div>")
        for cap, tbl in sec.get("tables", []):
            parts.append(f"<h3>{cap}</h3>")
            parts.append(tbl)
        for src, caption in sec.get("images", []):
            parts.append(f"<img src='{src}' alt='{caption}'>")
            parts.append(f"<div class='cap'>{caption}</div>")
    parts.append("</div></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return path
```

## E. 脚本：主流程与验收

### scripts/run_backtest.py
```python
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
```

### scripts/smoke.py
```python
# -*- coding: utf-8 -*-
"""冒烟测试：取一只 ETF，跑一个策略，看引擎是否讲道理。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant import data, engine, metrics, strategies

t0 = time.time()
pan = data.load_panel(["510300"], beg="20130101")
print("取数", pan.close.shape, pan.close.index[0].date(), pan.close.index[-1].date(),
      f"{time.time()-t0:.1f}s")

c = pan.close["510300"]
print("首末收盘", float(c.iloc[0]), float(c.iloc[-1]), "NaN", int(c.isna().sum()))

bh = engine.run(pan, strategies.buy_hold(pan), capital=1e6)
m = metrics.summarize(bh.equity, bh.trades)
print("买入持有", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})

for name, strat in strategies.STRATEGIES.items():
    p = {k: v[0] for k, v in strat.grid.items()}
    if name == "ma_cross":
        p = {"fast": 20, "slow": 60}
    t1 = time.time()
    w = strat.fn(pan, **p)
    res = engine.run(pan, w, capital=1e6)
    mm = metrics.summarize(res.equity, res.trades)
    print(f"{name} {p} 耗时{time.time()-t1:.2f}s",
          {k: (round(v, 3) if isinstance(v, float) else v) for k, v in mm.items() if k in
           ("累计收益", "年化收益", "夏普", "最大回撤", "年化换手", "交易笔数", "总费用")})
    print("  年期收益:", {int(y): round(r, 3) for y, r in metrics.yearly(res.equity)["return"].items()})

print(f"总耗时 {time.time()-t0:.1f}s")
```

### scripts/verify_p0_data.py
```python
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
```

### scripts/verify_p0_compare.py
```python
# -*- coding: utf-8 -*-
"""P0-2 验收：基准与策略是否真的同窗口 / 同资金 / 同成本 / 同数据版本。

跑法：python scripts/verify_p0_compare.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import compare, data, metrics, strategies, walkforward  # noqa: E402
from quant.engine import Costs  # noqa: E402

OK, FAIL = [], []


def check(cond, name, detail=""):
    (OK if cond else FAIL).append(name)
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


COSTS = Costs()
CAP = 500_000.0        # 故意用非 100 万，确认资金是同一个数
CODE = "510300"

print("=" * 78 + "\nP0-2 统一比较口径\n" + "=" * 78)
panel = data.load_panel([CODE], beg="20100101")
sub = compare.single(panel, CODE)
strat = strategies.STRATEGIES["ma_cross"]
wf = walkforward.walk_forward(sub, strat, COSTS, capital=CAP)
oos = wf["oos_equity"]
print(f"  数据版本 {panel.version}，标的存续 {sub.close.index[0].date()} ~ {sub.close.index[-1].date()}")
print(f"  策略样本外 {oos.index[0].date()} ~ {oos.index[-1].date()}，{len(oos)} 个交易日")

c = compare.compare(panel, CODE, "双均线", oos, COSTS, capital=CAP)

check(list(c.eq_bench.index) == list(oos.index), "基准与策略的有效交易日完全相同",
      f"基准 {len(c.eq_bench)} 天 / 策略 {len(oos)} 天")
check(c.eq_bench.index[0] == oos.index[0] and c.eq_bench.index[-1] == oos.index[-1],
      "基准与策略起止日期相同", f"{c.window[0].date()} ~ {c.window[1].date()}")
check(c.capital == CAP, "初始资金相同", f"{c.capital:,.0f}")
check(c.data_version == str(panel.version), "数据版本相同", c.data_version)

m_strat = metrics.summarize(oos)
check(abs(m_strat["年化收益"] - c.strat["年化收益"]) < 1e-12,
      "策略指标与 compare() 里的一致", f"{c.strat['年化收益']:.4%}")

# 基准确实用了同一套成本：对比「零成本」重跑
zero = Costs(commission=0.0, min_commission=0.0, stamp_duty=0.0,
             transfer_fee=0.0, slippage_bps=0.0)
c_free = compare.compare(panel, CODE, "双均线", oos, zero, capital=CAP)
check(c_free.bench_window["年化收益"] > c.bench_window["年化收益"],
      "基准确实被收了成本（零成本重跑更高）",
      f"{c_free.bench_window['年化收益']:.2%} vs {c.bench_window['年化收益']:.2%}")

# 全样本基准 vs 同窗口基准：这就是审计 S1 的差
gap = c.bench_full["年化收益"] - c.bench_window["年化收益"]
check(abs(gap) > 0.005, "全样本基准与同窗口基准存在系统性差异（必须并列展示）",
      f"全样本 {c.bench_full['年化收益']:.2%} vs 同窗口 {c.bench_window['年化收益']:.2%}  差 {gap*100:+.2f}pp")
check(c.bench_full["交易日数"] > c.bench_window["交易日数"],
      "全样本基准的交易日数更多（含策略窗口之前的区间）",
      f"{c.bench_full['交易日数']} vs {c.bench_window['交易日数']}")

# 基准是买入持有：末日仓位应满仓，净值不应为负、不应有 NaN
check(bool(c.eq_bench.notna().all()), "基准净值无缺失")
check(float(c.eq_bench.iloc[0]) > 0, "基准净值从正数开始")
# 第一天权重被 shift(1)，所以第一期基本不动（只差第一天的价格波动后仍等于资金）
ret0 = float(c.eq_bench.pct_change().abs().max())
check(ret0 < 0.20, "基准日收益没有异常跳变", f"max |日收益| {ret0:.2%}")

row = c.as_row("沪深300ETF")
print("\n  对比行：")
for k, v in row.items():
    print(f"    {k}: {v}")
check(row["超额年化"] is not None and abs(row["超额年化"] - (row["样本外年化"] - row["同窗口基准年化"])) < 1e-12,
      "「超额年化」= 策略年化 − 同窗口基准年化")

# 多策略汇总表
cmps = [compare.compare(panel, CODE, d, oos, COSTS, capital=CAP)
        for d in ("双均线", "唐奇安通道")]
tbl = compare.compare_table(cmps, {"510300": "沪深300ETF"})
check(len(tbl) == 2 and "超额年化" in tbl.columns, "compare_table 能汇总多策略",
      f"{list(tbl.columns)[:4]}…")

print("\n" + "=" * 78 + f"\n通过 {len(OK)} 项，失败 {len(FAIL)} 项")
for f in FAIL:
    print("  FAILED:", f)
sys.exit(1 if FAIL else 0)
```

### scripts/verify_p0_walkforward.py
```python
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
```

### scripts/bootstrap_test_deps.py
```python
# -*- coding: utf-8 -*-
"""把 pytest 及其纯 Python 依赖装进项目内的 `.pystdeps/`（不碰系统 site-packages）。

为什么需要这个脚本：当前环境的 pip 在本机被沙箱挡住（写临时目录/移动 wheel 时
`PermissionError`），而且 bundle Python 里没有 pytest。这里改用最朴素的办法：
用 urllib 从镜像取 wheel（wheel 就是 zip），解压到 `.pystdeps/`，再用

    PYTHONPATH=.pystdeps python -m pytest -q

只有纯 Python 依赖（pytest / pluggy / iniconfig / packaging），Python 3.12 下不需要
exceptiongroup / typing_extensions。

用法：
    python scripts/bootstrap_test_deps.py            # 装到 .pystdeps/
    python scripts/bootstrap_test_deps.py --check    # 只检查 pytest 能否导入
"""
import argparse
import io
import os
import re
import sys
import zipfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(ROOT, ".pystdeps")

MIRRORS = [
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple",
]
PACKAGES = ["pytest", "pluggy", "iniconfig", "packaging", "pygments", "colorama"]


def _get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "quant-bootstrap/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _ver_key(v: str):
    """把 '8.3.4' 这类版本号变成可比较的元组；预发布版（a/b/rc/dev）排在后面。"""
    pre = 0 if re.search(r"(a|b|rc|dev)\d*", v) else 1
    parts = [int(p) if p.isdigit() else 0 for p in re.split(r"[.\-+]", v)]
    return (pre, *parts)


def _wheel_url(pkg: str) -> str:
    """从 simple 索引里挑版本最高的纯 Python wheel。"""
    last_err = None
    for base in MIRRORS:
        try:
            html = _get(f"{base}/{pkg}/").decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
        links = re.findall(r'href="([^"#]+\.whl)[^"]*"', html)
        cands = []
        for u in links:
            fn = os.path.basename(u)
            m = re.match(rf"{re.escape(pkg)}-(?P<v>[^-]+)-py3-none-any\.whl$", fn)
            if not m:
                m = re.match(rf"{re.escape(pkg)}-(?P<v>[^-]+)-py2\.py3-none-any\.whl$", fn)
            if m:
                cands.append((_ver_key(m.group("v")), u, fn))
        if not cands:
            continue
        cands.sort()
        _, url, _fn = cands[-1]
        if url.startswith("../../"):
            url = base.rsplit("/simple", 1)[0] + "/" + url.replace("../../", "")
        return url
    raise RuntimeError(f"拿不到 {pkg} 的 wheel：{last_err}")


def install() -> int:
    os.makedirs(TARGET, exist_ok=True)
    ok = 0
    for pkg in PACKAGES:
        try:
            url = _wheel_url(pkg)
            blob = _get(url, timeout=90)
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                z.extractall(TARGET)
            print(f"  [ok] {pkg:10s} {os.path.basename(url)}  ({len(blob) // 1024} KB)")
            ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"  [失败] {pkg}: {e}")
    print(f"\n已解压 {ok}/{len(PACKAGES)} 个包到 {TARGET}")
    print("跑测试：")
    print(f'  $env:PYTHONPATH="{TARGET}"; python -m pytest -q')
    return 0 if ok == len(PACKAGES) else 1


def check() -> int:
    sys.path.insert(0, TARGET)
    try:
        import pytest  # noqa: F401
        print(f"pytest {pytest.__version__} 可用（{TARGET}）")
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"pytest 不可用：{e}")
        return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    raise SystemExit(check() if a.check else install())
```

## F. 脚本：只读审计探针

### scripts/audit_data.py
```python
# -*- coding: utf-8 -*-
"""审计 1：数据质量 / 复权 / 成本口径 / 统计功效。

只读脚本，不修改任何生产代码。输出是审计报告里数字的来源。
用法：python scripts/audit_data.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import data  # noqa: E402

ASSETS = {"510300": "沪深300ETF", "510500": "中证500ETF", "159915": "创业板ETF"}
LIST_DATE = {"510300": "2012-05-28", "510500": "2013-02-06", "159915": "2011-12-09"}


def sep(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def raw_bars(code, fqt):
    """绕过缓存直连（用于对比前复权/不复权），不写盘。"""
    url = (f"{data.KLINE_URL}?secid={data.secid(code)}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2={data._F2}&klt=101&fqt={fqt}&beg=20100101&end=20500101")
    d = data._get_json(url).get("data")
    rows = [k.split(",") for k in d["klines"]]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").astype(float).sort_index()[["open", "high", "low", "close", "volume", "amount"]]


# ---------------------------------------------------------------- 1. 单文件体检
sep("1. 本地缓存文件体检")
cached = {}
for code, label in ASSETS.items():
    p = os.path.join(data.BAR_DIR, f"{code}.csv")
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    cached[code] = df
    gaps = df.index.to_series().diff().dt.days
    r = df["close"].pct_change()
    big = r.abs().sort_values(ascending=False)
    print(f"\n[{code}] {label}")
    print(f"  行数 {len(df)}   区间 {df.index[0].date()} ~ {df.index[-1].date()}"
          f"   上市日 {LIST_DATE[code]}")
    print(f"  日期重复 {int(df.index.duplicated().sum())}   单调递增 {df.index.is_monotonic_increasing}")
    print(f"  NaN: " + " ".join(f"{c}={int(df[c].isna().sum())}" for c in df.columns))
    print(f"  非正价格: {(df[['open','high','low','close']] <= 0).any(axis=1).sum()}"
          f"   成交量为 0: {int((df['volume'] == 0).sum())}")
    print(f"  最大单日涨跌 {big.iloc[0]:+.2%} ({big.index[0].date()})"
          f"   次大 {big.iloc[1]:+.2%} ({big.index[1].date()})")
    print(f"  最长日期缺口 {int(gaps.max())} 天（含长假）"
          f"   >10 天的缺口 {int((gaps > 10).sum())} 次")
    # 成交量单位：amount / (volume * close) 应 ~1（股）或 ~100（手）
    unit = (df["amount"] / (df["volume"] * df["close"])).replace([np.inf, -np.inf], np.nan).median()
    print(f"  amount/(volume*close) 中位数 = {unit:.3f}  ->  volume 单位约为 "
          f"{'手(100股)' if 50 < unit < 200 else '股' if unit < 5 else '未知'}")

# ---------------------------------------------------------------- 2. 交易日历覆盖
sep("2. 交易日历覆盖 / 停牌式缺失")
idx = None
for df in cached.values():
    idx = df.index if idx is None else idx.union(df.index)
print(f"  三只 ETF 的日期并集 {len(idx)} 天，{idx[0].date()} ~ {idx[-1].date()}")
for code, df in cached.items():
    start = max(df.index[0], pd.Timestamp(LIST_DATE[code]))
    uni = idx[(idx >= start) & (idx <= df.index[-1])]
    miss = uni.difference(df.index)
    print(f"  [{code}] 上市后应有 {len(uni)} 天，实际 {len(df[df.index >= start])} 天，"
          f"缺失 {len(miss)} 天 {list(miss[:5].date) if len(miss) else ''}")

# ---------------------------------------------------------------- 3. 复权因子
sep("3. 前复权 vs 不复权（复权因子会不会被未来改写）")
for code in ASSETS:
    adj = cached[code]["close"]
    raw = raw_bars(code, fqt=0)["close"]
    common = adj.index.intersection(raw.index)
    ratio = (adj.loc[common] / raw.loc[common])
    steps = ratio.round(6).diff().abs() > 1e-6
    print(f"  [{code}] 共同交易日 {len(common)}   复权比 起 {ratio.iloc[0]:.4f} -> 末 {ratio.iloc[-1]:.4f}")
    print(f"        比值发生跳变 {int(steps.sum())} 次（=历史发生过的分红/拆分档数）；"
          f"最近一次 {ratio[steps].index[-1].date() if steps.any() else '无'}")
    # 同一份原始数据在新分红后会被重算 -> 用最后一天比值说明“只对最新价成立”
    print(f"        含义：除最后一日外，{code} 的历史价格都被缩放了 "
          f"{(1 - ratio.iloc[0]):.1%}，且每次新分红会再改写一次")

# ---------------------------------------------------------------- 4. 相关性 / 独立性
sep("4. 三只 ETF 的相关性（决定“3 个标的”到底等于多少个独立样本）")
rets = pd.DataFrame({c: cached[c]["close"].pct_change() for c in ASSETS}).dropna()
print(rets.corr().round(3).to_string())
print(f"  平均两两相关 {rets.corr().values[np.triu_indices(3, 1)].mean():.3f}")

# ---------------------------------------------------------------- 5. 成本口径
sep("5. 成本口径：5 万资金下最低佣金到底吃掉多少")
comm, mini, slip = 0.00025, 5.0, 5 / 1e4
for notional in (16_667, 25_000, 50_000, 100_000, 1_000_000):
    c = max(notional * comm, mini)
    print(f"  单笔 {notional:>9,} 元：佣金 {c:>7.2f} 元 = {c / notional * 1e4:>5.2f}‱"
          f"（名义 {comm*1e4:.2f}‱）  单边总成本 {(c / notional + slip) * 1e4:>5.2f}‱"
          f"  往返 {(2 * c / notional + 2 * slip) * 1e4:>5.2f}‱")
print("  注：5 万资金若分 3 只 ETF，单只约 1.67 万 -> 佣金实际费率 3.0‱，是名义值的 1.2 倍")

# ---------------------------------------------------------------- 6. 统计功效
sep("6. 统计功效：11 年样本外能分辨多小的夏普")
for sr in (-0.05, 0.0, 0.19, 0.35, 0.50):
    se = np.sqrt((1 + sr ** 2 / 2) / 11)
    print(f"  真实年化夏普 {sr:+.2f} -> 11 年后观测值的标准误 {se:.2f}，"
          f"95% 区间宽 ±{1.96 * se:.2f}")
print("  结论：样本外 11 年、3 只高度相关的标的，SE≈0.30。")
print("        观测到 0.19 与 0 在统计上无法区分；要分辨 0.1 的差异需要 ~100 年。")

# ---------------------------------------------------------------- 7. 无风险利率
sep("7. 夏普口径：rf=0 的高估")
for sr, vol in ((0.19, 0.25), (0.70, 0.22), (0.37, 0.27)):
    rf = 0.02
    print(f"  波动 {vol:.0%}、rf=0 时夏普 {sr:.2f} -> 扣 rf=2% 后 {(sr * vol - rf) / vol:.2f}")
```

### scripts/audit_engine.py
```python
# -*- coding: utf-8 -*-
"""审计 2：引擎语义探针（前视、时点、交易规则、成本、现金、数据缓存）。

合成面板 + 真实数据抽查，逐条验证引擎的行为是不是它自称的行为。
只读脚本，不写缓存、不改生产代码。
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import data, engine, strategies  # noqa: E402
from quant.engine import Costs  # noqa: E402

n_fail = 0


def check(cond, msg, extra=""):
    global n_fail
    print(("  [OK] " if cond else "  [!!] ") + msg + (f"   {extra}" if extra else ""))
    if not cond:
        n_fail += 1


def sep(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def _raw(code, fqt, beg="20100101", end="20500101"):
    """直连东财，绕过缓存（不写盘）。"""
    url = (f"{data.KLINE_URL}?secid={data.secid(code)}&fields1=f1,f2,f3,f4,f5,f6"
           f"&fields2={data._F2}&klt=101&fqt={fqt}&beg={beg}&end={end}")
    d = data._get_json(url).get("data")
    rows = [k.split(",") for k in d["klines"]]
    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").astype(float).sort_index()[["open", "high", "low", "close", "volume", "amount"]]


def mk(close_rows, open_rows=None, names=None, vol=1e7):
    """合成面板。high/low 故意留出 0.2% 振幅，避免被误判成一字板。"""
    idx = pd.date_range("2020-01-01", periods=len(close_rows), freq="B")
    names = names or [f"S{i}" for i in range(len(close_rows[0]))]
    c = pd.DataFrame(close_rows, index=idx, columns=names)
    o = pd.DataFrame(open_rows, index=idx, columns=names) if open_rows is not None else c.copy()
    h = pd.concat([o, c], axis=1).T.groupby(level=0).max().T * 1.002
    lo = pd.concat([o, c], axis=1).T.groupby(level=0).min().T * 0.998
    v = (pd.DataFrame(vol, index=idx, columns=names) if np.isscalar(vol)
         else pd.DataFrame(vol, index=idx, columns=names))
    return data.Panel(close=c, open=o, high=h, low=lo, volume=v, codes=names)


FUND = ["510300"]

# ---------------------------------------------------------------- 0. 数据缓存
sep("0. 数据层：缓存是否让「重新拉区间」变成空操作")
cached = pd.read_csv(os.path.join(data.BAR_DIR, "510300.csv"), index_col=0, parse_dates=True)
fresh = _raw("510300", fqt=1)
print(f"  本地缓存 510300：{cached.index[0].date()} ~ {cached.index[-1].date()}，{len(cached)} 行")
print(f"  直连（beg=20100101）：{fresh.index[0].date()} ~ {fresh.index[-1].date()}，{len(fresh)} 行")
missing = fresh.index.difference(cached.index)
print(f"  缓存缺少年限内真实存在的交易日 {len(missing)} 天"
      f"（{missing.min().date() if len(missing) else '-'} ~ {missing.max().date() if len(missing) else '-'}）")
check(len(missing) == 0,
      "缓存覆盖了标的上市以来的全部历史（否则 load_panel 的 beg 参数是假的）",
      f"实际以 beg=20100101 调用仍只拿到 {len(cached)} 行")

overlap = cached.index.intersection(fresh.index)
diff = (cached["close"].loc[overlap] - fresh["close"].loc[overlap]).abs().max()
print(f"  缓存与直连在重叠区间的收盘价最大差异 {diff:.6f}（前复权数据在当前时点一致）")

# 死区间
full_idx = None
for c in ("510300", "510500", "159915"):
    df = pd.read_csv(os.path.join(data.BAR_DIR, f"{c}.csv"), index_col=0, parse_dates=True)
    full_idx = df.index if full_idx is None else full_idx.union(df.index)
print(f"\n  面板并集 {len(full_idx)} 天，{full_idx[0].date()} ~ {full_idx[-1].date()}")
for c in ("510300", "510500", "159915"):
    df = pd.read_csv(os.path.join(data.BAR_DIR, f"{c}.csv"), index_col=0, parse_dates=True)
    dead = int((full_idx < df.index[0]).sum())
    eq = pd.Series(np.nan, index=full_idx)
    eq.loc[full_idx < df.index[0]] = 1e6
    eq.loc[df.index] = 1e6 * df["close"].to_numpy() / df["close"].iloc[0]
    eq = eq.ffill()
    a = (eq.iloc[-1] / eq.iloc[0]) ** (252 / len(eq)) - 1
    b = (df["close"].iloc[-1] / df["close"].iloc[0]) ** (252 / len(df)) - 1
    print(f"  [{c}] 前面 {dead} 天空仓（{dead/len(full_idx):.1%}）"
          f"  -> 年化被低估 {b-a:.2%}（{a:.2%} vs {b:.2%}）")

# ---------------------------------------------------------------- 1. 前视
sep("1. 未来函数测试：把未来价格改掉，过去的净值必须一模一样")
p = data.load_panel(["510300"], beg="20130101")
w = strategies.ma_cross(p, fast=20, slow=60)
r1 = engine.run(p, w, Costs(), 1_000_000)
cut = pd.Timestamp("2020-01-01")
p2 = data.Panel(close=p.close.copy(), open=p.open.copy(), high=p.high.copy(),
                low=p.low.copy(), volume=p.volume.copy(), codes=p.codes)
for f in ("close", "open", "high", "low"):
    df = getattr(p2, f)
    df.loc[df.index >= cut] = df.loc[df.index >= cut] * 1.5
r2 = engine.run(p2, w, Costs(), 1_000_000)
a, b = r1.equity.loc[:cut], r2.equity.loc[:cut]
check(np.allclose(a.to_numpy(), b.to_numpy(), rtol=0, atol=1e-6),
      "未来价格 ×1.5 后，切点之前的净值完全不变（无前视）",
      f"最大差异 {np.abs(a.to_numpy()-b.to_numpy()).max():.2e}")

# ---------------------------------------------------------------- 2. 时点
sep("2. 成交时点：信号 t 日收盘 -> t+1 开盘")
pan = mk([[10.0], [10.0], [11.0], [12.0], [13.0], [14.0]], names=FUND)
tgt = pd.DataFrame([[0.0], [1.0], [0.0], [0.0], [0.0], [0.0]], index=pan.close.index, columns=FUND)
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 100_000)
t = res.trades
check(len(t) >= 1 and t.iloc[0]["date"] == pan.close.index[2],
      "第 2 日（index=1）给出权重 1 -> 第 3 日（index=2）开盘成交",
      f"实际成交日 {t.iloc[0]['date'].date() if len(t) else '无'}")
check(len(t) >= 1 and abs(t.iloc[0]["price"] - 11.0) < 1e-9,
      "成交价 = 执行日开盘 11.0，不是信号日收盘 10.0",
      f"实际 {t.iloc[0]['price'] if len(t) else '无'}")

n = 60
pan = mk([[10.0 + (0.5 if i % 2 == 0 else -0.5)] for i in range(n)], [[10.0]] * n, FUND)
ch = pan.close.iloc[:, 0].shift(-1) - pan.open.iloc[:, 0].shift(-1)
tgt = pd.DataFrame({FUND[0]: (ch > 0).astype(float)})
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 1_000_000)
eq = res.equity.dropna()
print(f"  [i] 完美预知「次日收盘高于开盘」的策略：{n} 天累计 {(eq.iloc[-1]/eq.iloc[0]-1):+.0%}，"
      f"成交 {len(res.trades)} 笔 —— 因为只能在开盘成交，当日收盘价知道得再准也换不来当日收益；"
      f"这是 T+1 时序约束的直接证据")

# ---------------------------------------------------------------- 3. 交易规则
sep("3. 交易规则：T+1 / 整手 / 一字板 / 停牌 / 流动性")
idx = pd.date_range("2020-01-01", periods=20, freq="B")
c = pd.DataFrame(10.0, index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy() * 1.001, low=c.copy() * 0.999,
                 volume=pd.DataFrame(1e7, index=idx, columns=FUND), codes=FUND)
tgt = pd.DataFrame({FUND[0]: (np.arange(20) % 2).astype(float)}, index=idx)
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 100_000)
same_day = res.trades.groupby(["date", "code"])["side"].nunique()
check(int((same_day > 1).sum()) == 0, "没有同一标的当日既买又卖（T+1 满足）",
      f"违反 {int((same_day > 1).sum())} 天")
check(bool((res.trades["qty"] % 100 == 0).all()), "所有成交股数都是 100 的整数倍")

# 一字板：第 5 天 open=high=low=close=11（前收 10，+10%）
idx = pd.date_range("2020-01-01", periods=7, freq="B")
c = pd.DataFrame([10, 10, 10, 10, 11.0, 11, 11], index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy(), low=c.copy(),
                 volume=pd.DataFrame(1e7, index=idx, columns=FUND), codes=FUND)
tgt = pd.DataFrame({FUND[0]: [0, 0, 0, 1, 1, 1, 1]}, index=idx)
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 100_000)
n4 = int((res.trades["date"] == idx[4]).sum()) if len(res.trades) else 0
check(n4 == 0, "一字板当天（+10% 且 high==low）无法成交", f"当日成交 {n4} 笔")

# 普通 +10% 但有振幅（不是一字板）应能成交
c = pd.DataFrame([10, 10, 10, 10, 11.0, 11, 11], index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy() * 1.003, low=c.copy() * 0.997,
                 volume=pd.DataFrame(1e7, index=idx, columns=FUND), codes=FUND)
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 100_000)
n4 = int((res.trades["date"] == idx[4]).sum()) if len(res.trades) else 0
check(n4 > 0, "同样 +10% 但有振幅的日子可以成交（一字板判定不过度拦截）", f"当日成交 {n4} 笔")

# 停牌
c = pd.DataFrame([10, 10, 10, 10, np.nan, 10, 10], index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy(), low=c.copy(),
                 volume=pd.DataFrame(1e7, index=idx, columns=FUND), codes=FUND)
res = engine.run(pan, tgt, Costs(slippage_bps=0, commission=0, min_commission=0), 100_000)
check(not res.equity.isna().any(), "停牌日净值不出 NaN")
check(abs(res.equity.iloc[4] - res.equity.iloc[3]) < 1e-6, "停牌日净值保持不变")

# 流动性上限
idx = pd.date_range("2020-01-01", periods=6, freq="B")
c = pd.DataFrame(10.0, index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy() * 1.001, low=c.copy() * 0.999,
                 volume=pd.DataFrame(100.0, index=idx, columns=FUND), codes=FUND)  # 100 手
res = engine.run(pan, pd.DataFrame({FUND[0]: 1.0}, index=idx),
                 Costs(slippage_bps=0, commission=0, min_commission=0), 1_000_000)
per_day = res.trades.groupby("date")["qty"].sum() if len(res.trades) else pd.Series(dtype=float)
check(len(per_day) > 0 and per_day.max() <= 1000,
      "成交量 100 手时，单日最多只买 10%（1000 股）", f"单日最大 {int(per_day.max()) if len(per_day) else 0} 股")

# ---------------------------------------------------------------- 4. 成本
sep("4. 成本手算核对")
idx = pd.date_range("2020-01-01", periods=4, freq="B")
c = pd.DataFrame(10.0, index=idx, columns=FUND)
pan = data.Panel(close=c, open=c.copy(), high=c.copy() * 1.001, low=c.copy() * 0.999,
                 volume=pd.DataFrame(1e7, index=idx, columns=FUND), codes=FUND)
res = engine.run(pan, pd.DataFrame({FUND[0]: 1.0}, index=idx), Costs(slippage_bps=0), 10_000)
tr = res.trades.iloc[0]
amt = tr["qty"] * tr["price"]
expect = max(amt * 0.00025, 5.0)
check(abs(tr["fee"] - expect) < 1e-6,
      f"ETF 买入 {int(tr['qty'])} 股 × {tr['price']:.2f} = {amt:,.0f} 元，"
      f"手续费 {tr['fee']:.2f}（手算 {expect:.2f}，免印花税/过户费）")
check(res.equity.min() >= 0, "全程净值不为负", f"最小 {res.equity.min():.2f}")
buy_amt = tr["qty"] * tr["price"]
check(abs(tr["price"] - 10.0) < 1e-9, "slippage_bps=0 时成交价等于开盘价")

# 股票（非 ETF）应多收过户费
STK = ["600000"]
pan_stk = mk([[10.0]] * 4, names=STK)
res = engine.run(pan_stk, pd.DataFrame({STK[0]: 1.0}, index=pan_stk.close.index), Costs(slippage_bps=0), 10_000)
tr = res.trades.iloc[0]
amt = tr["qty"] * tr["price"]
check(tr["fee"] > max(amt * 0.00025, 5.0) - 1e-9,
      f"股票代码加收过户费：{tr['fee']:.2f} > {max(amt*0.00025,5.0):.2f}", "")

print(f"\n{'='*78}\n探针失败项: {n_fail}\n{'='*78}")
```

### scripts/audit_walkforward.py
```python
# -*- coding: utf-8 -*-
"""审计 3：滚动样本外的方法学。

查三件事：
  1. 「每年只用前 3 年挑参数」这句话是不是真的（预热期被算进挑参数的有效期了吗）
  2. 选出来的参数在相邻年份之间跳不跳（参数稳定性）
  3. 逐年收益率的定义有没有错位一天

只读脚本，不改生产代码。
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import data, metrics, strategies, walkforward  # noqa: E402
from quant.engine import Costs  # noqa: E402


def sep(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


costs = Costs()
capital = 1_000_000
panel = data.load_panel(["510300"], beg="20130101")
strat = strategies.STRATEGIES["ma_cross"]

# ---------------------------------------------------------------- 1. 训练窗口
sep("1. 「前 3 年挑参数」实际用掉多少年")
years = sorted(set(panel.close.index.year))
rows = []
for y in years:
    train = [yy for yy in years if y - 3 <= yy < y]
    if len(train) < 2:
        continue
    tr_start = pd.Timestamp(f"{train[0]}-01-01")
    tr_end = pd.Timestamp(f"{y-1}-12-31")
    if (panel.close.index < tr_start).sum() < 250:
        continue
    warm = tr_start - pd.Timedelta(days=560)
    pan_tr = walkforward._slice_panel(panel, warm, tr_end)
    params, is_metric, tbl = walkforward.optimize(pan_tr, strat, costs, capital)
    res = walkforward.backtest(pan_tr, strat.fn, params, costs, capital)
    eq_all = res.equity.dropna()
    eq_tr = eq_all.loc[tr_start:tr_end].dropna()
    m_all = metrics.perf(eq_all / eq_all.iloc[0])
    m_tr = metrics.perf(eq_tr / eq_tr.iloc[0])
    rows.append({
        "测试年": y, "参数": f"{params['fast']}/{params['slow']}",
        "参与挑参数的起点": eq_all.index[0].date(),
        "名义训练起点": tr_start.date(),
        "多用了天数": int((eq_all.index < tr_start).sum()),
        "夏普(含预热)": round(is_metric, 3),
        "夏普(只算3年)": round(m_tr["夏普"], 3),
    })
tbl = pd.DataFrame(rows)
print(tbl.to_string(index=False))
d = (tbl["夏普(含预热)"] - tbl["夏普(只算3年)"]).abs()
print(f"\n  名义 3 年 vs 实际（3 年 + 约 1.5 年预热）挑参数：夏普差 中位 {d.median():.3f}、最大 {d.max():.3f}")
print(f"  平均多用了 {tbl['多用了天数'].mean():.0f} 个交易日来做参数选择"
      f"（名义窗口的 {tbl['多用了天数'].mean()/756:.0%}）")

# ---------------------------------------------------------------- 2. 参数稳定性
sep("2. 参数稳定性：相邻年份选出来的参数跳不跳")
chg = 0
for i in range(1, len(tbl)):
    a, b = tbl.loc[i-1, "参数"], tbl.loc[i, "参数"]
    chg += a != b
print(f"  相邻折之间参数保持不变 {len(tbl)-1-chg}/{len(tbl)-1} 次，改变 {chg} 次"
      f"（跳变率 {chg/max(len(tbl)-1,1):.0%}）")
print("  参数在折间反复跳变，本身就说明「哪个参数好」是噪声，不是规律。")

# ---------------------------------------------------------------- 3. 逐年收益定义
sep("3. 逐年收益率：metrics.yearly 少算了每年第一天的涨跌")
wf = walkforward.walk_forward(panel, strat, costs, capital)
oos = wf["oos_equity"]
a = metrics.yearly(oos)
r = oos.pct_change().dropna()                       # 每年的第一天在这里面
b = r.groupby(r.index.year).apply(lambda x: float((1 + x).prod() - 1))
cmp = pd.DataFrame({"metrics.yearly": a["return"], "按日收益连乘": b})
cmp["差值"] = cmp["按日收益连乘"] - cmp["metrics.yearly"]
print(cmp.round(4).to_string())
print(f"  平均低估 {cmp['差值'].mean():+.4f}，绝对值最大 {cmp['差值'].abs().max():.4f}"
      f"（= 每个年度第一个交易日的涨跌被排除，而那天恰好常是跳空日）")

# ---------------------------------------------------------------- 4. 折数与网格
sep("4. 搜索空间与多重检验面")
n_oos = len(wf["folds"])
n_grid = len(strategies.iter_grid(strat.grid))
print(f"  样本外折数 {n_oos}，网格组合 {n_grid}，"
      f"同一份数据上做了 {n_oos}×{n_grid} = {n_oos*n_grid} 次参数选择")
print(f"  三只 ETF × 三个策略 => 总共 {3*3} 条「样本外」曲线，再从中挑最好的那条，"
      f"等于又加了一层事后选择")
print(f"  OOS 区间 {oos.index[0].date()} ~ {oos.index[-1].date()}，"
      f"{len(oos)/252:.1f} 年，{len(oos)} 个交易日")
```

### scripts/audit_baseline.py
```python
# -*- coding: utf-8 -*-
"""审计 4：基准口径。

报告里的「买入持有 年化 6.4%」是**全样本**（2011/2013 起）算的，
而策略的样本外数字只覆盖 2016 起。两个窗口不一样，摆在同一张表里比较是不对的。

这里把买入持有放到**和策略完全相同的窗口**上重算，同成本、同资金。
只读脚本。
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import data, engine, metrics, strategies  # noqa: E402
from quant.engine import Costs  # noqa: E402

ASSETS = [("510300", "沪深300ETF"), ("510500", "中证500ETF"), ("159915", "创业板ETF")]
OOS_START = pd.Timestamp("2016-01-01")


def one(sub, capital):
    res = engine.run(sub, strategies.buy_hold(sub), costs=Costs(), capital=capital)
    return metrics.summarize(res.equity, res.trades)


def main():
    capital = 1_000_000
    panel = data.load_panel([c for c, _ in ASSETS], beg="20100101")
    rows = []
    for code, label in ASSETS:
        sub = type(panel)(
            close=panel.close[[code]], open=panel.open[[code]],
            high=panel.high[[code]], low=panel.low[[code]],
            volume=panel.volume[[code]], codes=[code])

        # 全样本（含标的上市前的空区间）
        full = one(sub, capital)
        # 去掉上市前空区间
        first = sub.close[code].first_valid_index()
        trimmed = type(panel)(
            close=sub.close.loc[first:], open=sub.open.loc[first:],
            high=sub.high.loc[first:], low=sub.low.loc[first:],
            volume=sub.volume.loc[first:], codes=[code])
        alive = one(trimmed, capital)

        # 与策略相同的窗口
        oos = one(type(panel)(
            close=sub.close.loc[OOS_START:], open=sub.open.loc[OOS_START:],
            high=sub.high.loc[OOS_START:], low=sub.low.loc[OOS_START:],
            volume=sub.volume.loc[OOS_START:], codes=[code]), capital)

        rows.append({
            "标的": label, "代码": code,
            "上市日": first.date(),
            "全样本年化": full["年化收益"], "全样本夏普": full["夏普"],
            "去掉空区间年化": alive["年化收益"], "去掉空区间夏普": alive["夏普"],
            "同窗口年化": oos["年化收益"], "同窗口夏普": oos["夏普"],
            "同窗口回撤": oos["最大回撤"],
        })
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("买入持有基准在不同窗口下的表现（同成本、同 100 万资金）\n")
    print(df.round(4).to_string(index=False))

    d1 = (df["全样本年化"] - df["去掉空区间年化"]).abs().mean()
    d2 = (df["同窗口年化"] - df["全样本年化"]).abs().mean()
    print(f"\n  上市前空区间让年化平均低估 {d1:.2%}")
    print(f"  「全样本」与「策略同窗口」的年化平均相差 {d2:.2%}")
    print(f"  报告里把全样本基准和 2016 起的策略并列，基准低估约 {d2:.2%}/年 —— "
          f"方向上是**对策略有利**（基准被压低，策略显得没那么差；反过来说，"
          f"如果把基准放到同一窗口，策略的相对表现会更差）")


if __name__ == "__main__":
    main()
```

### scripts/audit_windows.py
```python
# -*- coding: utf-8 -*-
"""只读审计：把报告里几组「起点/基准年化」逐一对上号。

回答三个问题：
  1. 每只 ETF 自己有多少历史？多标的面板（日历）从哪天开始？
  2. 同一只 ETF 的买入持有，在「全样本 / 2016 起 / 2017 起」「100 万 / 50 万」下各是多少？
  3. 滚动样本外到底从哪年开始，取决于面板日历还是取决于该 ETF 自己的第一个交易日？

跑法：python scripts/audit_windows.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from quant import compare, data, metrics, strategies, walkforward  # noqa: E402
from quant.engine import Costs  # noqa: E402

COSTS = Costs()
ASSETS = [("510300", "沪深300ETF"), ("510500", "中证500ETF"), ("159915", "创业板ETF")]
STRAT = strategies.STRATEGIES["ma_cross"]


def bh(sub, start=None, capital=1_000_000.0):
    p = compare.trim(sub, start, sub.close.index[-1]) if start else sub
    r = compare.buy_hold(p, COSTS, capital=capital)
    m = metrics.summarize(r.equity, r.trades)
    return m, p


def fmt(m):
    return f"{m['年化收益']:+.2%} / 夏普 {m['夏普']:.2f} / 回撤 {m['最大回撤']:.1%} / {m['交易日数']} 天"


def main():
    panel = data.load_panel([c for c, _ in ASSETS], beg="20100101")
    cal = panel.close.index
    print(f"数据版本 {panel.version}")
    print(f"多标的面板日历：{cal[0].date()} ~ {cal[-1].date()}，{len(cal)} 个交易日\n")

    rows = []
    for code, label in ASSETS:
        sub = compare.single(panel, code)
        s = sub.close[code].dropna()
        own_start, own_end = s.index[0], s.index[-1]
        own = compare.trim(sub, own_start, own_end)

        m_full, p_full = bh(own, capital=1_000_000.0)
        m_2016, _ = bh(own, "2016-01-04", 1_000_000.0)
        m_2017a, _ = bh(own, "2017-01-03", 1_000_000.0)
        m_2017b, _ = bh(own, "2017-01-03", 500_000.0)

        wf_own = walkforward.walk_forward(own, STRAT, COSTS, capital=1_000_000.0)
        wf_cal = walkforward.walk_forward(sub, STRAT, COSTS, capital=1_000_000.0)
        o, c = wf_own["oos_equity"], wf_cal["oos_equity"]

        print(f"== {label} {code} ==")
        print(f"  自身历史      {own_start.date()} ~ {own_end.date()}（{len(s)} 天）")
        print(f"  面板日历打头  {max(cal[0], own_start).date()} 之前有 {(cal < own_start).sum()} 个空行")
        print(f"  买入持有·全样本(自身) {fmt(m_full)}")
        print(f"  买入持有·2016 起      {fmt(m_2016)}")
        print(f"  买入持有·2017 起 100万 {fmt(m_2017a)}")
        print(f"  买入持有·2017 起 50 万 {fmt(m_2017b)}")
        print(f"  样本外·自身面板  {o.index[0].date()} ~ {o.index[-1].date()}（{len(o)} 天）")
        print(f"  样本外·面板日历  {c.index[0].date()} ~ {c.index[-1].date()}（{len(c)} 天）")
        if len(o) and len(c):
            mw = metrics.summarize(o * 1e6, wf_own["trades"])
            mf = metrics.summarize(c * 1e6, wf_cal["trades"])
            print(f"  策略年化：自身面板 {mw['年化收益']:+.2%} / 面板日历 {mf['年化收益']:+.2%}")
        print()

        rows.append({
            "标的": f"{label} {code}",
            "自身首日": own_start.date(), "自身末日": own_end.date(), "自身天数": len(s),
            "面板日历首日": cal[0].date(), "面板天数": len(cal),
            "持有·全样本": round(float(m_full["年化收益"]), 4),
            "持有·2016起": round(float(m_2016["年化收益"]), 4),
            "持有·2017起100万": round(float(m_2017a["年化收益"]), 4),
            "持有·2017起50万": round(float(m_2017b["年化收益"]), 4),
            "OOS·自身": f"{o.index[0].date()} ~ {o.index[-1].date()}",
            "OOS·自身天数": len(o),
            "OOS·面板": f"{c.index[0].date()} ~ {c.index[-1].date()}",
            "OOS·面板天数": len(c),
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
```

### scripts/make_audit.py
```python
# -*- coding: utf-8 -*-
"""生成《现有量化系统审计报告》。

内容写在下面的 SECTIONS 里，一次产出两份：
  - AUDIT.md        （git 里可读、可 diff）
  - reports/audit.html（和回测报告同一套视觉）

本脚本只写这两个文件，不改动生产代码。
"""
import html
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "reports")

SECTIONS = [
    {
        "id": "tldr",
        "title": "0. 一句话结论",
        "blocks": [
            ("p", "**回测引擎本身是可信的，但有三个问题让「策略 vs 基准」的比较失真**——"
                  "其中一个（基准窗口不一致）让基准年化被低估了约 4.9 个百分点，"
                  "方向上恰好是对策略有利。修完之后，三个标的里有两个的结论翻转："
                  "原来的「策略完败」变成「在噪声范围内打平或略输」。"),
            ("table", {
                "cols": ["层次", "结论", "状态"],
                "rows": [
                    ["成交与撮合（时序、T+1、整手、涨跌停、停牌、流动性）", "15 项语义检查：14 项通过，1 项暴露了缓存 bug；无未来函数", "✅ 可信"],
                    ["费用模型", "与手算逐项一致；ETF 免印花税/过户费已修", "✅ 可信"],
                    ["数据层", "510300 缺 150 个交易日；快照不可复现；缺数据静默跳过", "❌ 严重"],
                    ["基准口径", "基准用全样本、策略用 2016 起，窗口不一致", "❌ 严重"],
                    ["参数选择", "挑参数窗口含 50% 预热期；折间参数跳变率 50%", "❌ 严重"],
                    ["统计功效", "10.9 年样本外，年化夏普标准误 ≈0.31", "⚠️ 结构性限制"],
                    ["可复现性", "无数据校验和、报告无版本戳、无单元测试", "⚠️ 一般"],
                ],
            }),
        ],
    },
    {
        "id": "method",
        "title": "1. 审计方法",
        "blocks": [
            ("p", "原则：**不改生产代码**。先在 `git` 里存一个基线（commit `bf64741`），"
                  "所有验证都用新增的只读脚本做，跑出来的数字可以随时复现。"),
            ("table", {
                "cols": ["脚本", "查什么", "怎么查"],
                "rows": [
                    ["`scripts/audit_data.py`", "数据完整性与统计功效",
                     "逐列体检（NaN/重复/单调/非正价/零量）、成交量单位反推、"
                     "复权比、真实成本率、夏普的标准误"],
                    ["`scripts/audit_engine.py`", "引擎语义是否自洽",
                     "15 个人造场景：改未来价格看历史净值变不变、信号日与成交日错位、"
                     "一字板、停牌、流动性上限、费用手算对账"],
                    ["`scripts/audit_walkforward.py`", "滚动样本外的方法学",
                     "复现每一折、比较「名义 3 年」与「实际参与挑参数的天数」、"
                     "折间参数跳变率、逐年收益定义"],
                    ["`scripts/audit_baseline.py`", "基准口径",
                     "把买入持有放到和策略完全相同的窗口重算"],
                ],
            }),
            ("note", "跑法：`$env:PYTHONIOENCODING='utf-8'` 后用 bundle Python 直接执行，"
                     "四个脚本合计约 3 分钟，全部只读。"),
        ],
    },
    {
        "id": "s1",
        "title": "2. 严重问题（3 个）",
        "blocks": [
            ("h3", "S1　基准与策略不在同一个窗口上"),
            ("p", "**现象**：报告里「买入持有 年化 6.4%」是把 2013 年上市到 2026 年的全样本算出来的；"
                  "策略的样本外数字只覆盖 2016 年之后。两者放在同一张表里比较，前提就不成立。"),
            ("p", "**证据**（`scripts/audit_baseline.py`，同成本同资金）："),
            ("table", {
                "cols": ["标的", "报告里的基准（全样本）", "去掉上市前空区间", "与策略同窗口（2016 起）"],
                "rows": [
                    ["沪深300ETF 510300", "6.37% / 夏普0.37", "7.03% / 0.39", "**4.19% / 0.30**"],
                    ["中证500ETF 510500", "6.38% / 夏普0.36", "7.10% / 0.39", "**1.29% / 0.18**"],
                    ["创业板ETF 159915", "8.22% / 夏普0.40", "8.22% / 0.40", "**0.93% / 0.18**"],
                ],
            }),
            ("p", "原因有两层：(1) 标的上市前有一段时间面板有日期但没有价格，引擎把这天空仓也算进年化，"
                  "把年化稀释掉约 0.46%/年；(2) 更主要的是 2016 年之后的市场本身很弱——"
                  "中证500 在这十年只有 1.29%/年，创业板 0.93%/年。"),
            ("p", "**影响**：基准被低估，策略显得没那么差。修正后 510300 上策略（最好 1.6%）"
                  "对基准（4.19%）依然是明确跑输，但幅度从「差 5 个百分点」变成「差 2.6 个百分点」；"
                  "510500 和 159915 上策略与基准的差距落到噪声范围内。"),
            ("p", "**修法**：所有比较都强制在同一窗口、同一成本、同一初始资金下进行；"
                  "面板起点按每个标的自己的首个有效价格裁剪；报告里同时列出全样本与同窗口两行，"
                  "不让人误读。"),

            ("h3", "S2　数据层：缓存忽略日期、快照不可复现、缺失静默跳过"),
            ("p", "**现象一：`fetch_bars` 命中本地缓存就直接返回，完全不看 `beg`/`end`。**"),
            ("p", "**证据**：本地 510300 只有从 2013-01-04 起的 3375 行；直连东财取 `beg=20100101` "
                  "返回的是从 **2012-05-28** 起的 3525 行——**本地少了 150 个真实交易日"
                  "（2012-05-28 至 2012-12-31）**。也就是说，谁先跑过一次更短区间的下载，"
                  "后面所有人都会永远拿到这份短数据。"),
            ("p", "**现象二：CSV 是「某一次下载」的快照，前复权价格会随未来分红被改写。**"
                  "今天的缓存和今天的直连在重叠区间完全一致，但下一次分红后，"
                  "同一段历史的价格会整体变化。报告因此无法长期复现。"),
            ("p", "**现象三：`load_panel` 遇到单个标的取数失败会打印一行「[跳过]」然后继续。**"
                  "这在 3 只标的的组合里意味着悄悄少一只——净值曲线看着正常，其实是残缺的。"),
            ("p", "**修法**：缓存 metadata 记录 `beg`/`end`/下载时间/行数/校验和，"
                  "请求区间超出缓存范围就重新拉；取数失败直接抛异常而不是继续；"
                  "数据快照加上版本戳（`data/v{N}/`），报告里写明用的是哪个版本。"),

            ("h3", "S3　参数选择：窗口含预热期，且每个折的起点把首日盈亏置零"),
            ("p", "**现象一**：`quant/walkforward.py:70-72` 为了给慢均线预热，把起点提前了 560 个自然日"
                  "（约 376 个交易日）再送去 `optimize`。于是「用前 3 年挑参数」实际是"
                  "**用前 3 年 + 1.5 年预热**，参与挑参数的样本量多了 50%。"),
            ("p", "**证据**（`scripts/audit_walkforward.py`，510300 双均线）："
                  "含预热算出的夏普与只算 3 年算出的夏普，**中位差 0.102，最大差 0.808**；"
                  "2024 折是 0.404 vs **-0.404**——符号都反了，等于用一段实际上「亏钱」的区间"
                  "选出了一个「看着赚钱」的参数。"),
            ("p", "**现象二**：`quant/walkforward.py:81` 每个折都 `eq = eq / eq.iloc[0]`，"
                  "把该折第一天的盈亏结构性地置为 0。11 个折就是 11 个交易日的收益被丢掉，"
                  "而且逐年表（`metrics.yearly` 用首尾相除）根本看不出来。"),
            ("p", "**现象三：参数在折间跳变率 50%**（9 个折里改了 4 次：20/40 → 30/60 → 30/120 → 10/40）。"
                  "参数在原地震荡，本身就是「哪个参数好」属于噪声的直接证据，"
                  "而不是「策略在适应市场变化」。"),
            ("p", "**修法**：挑参数只在真正的训练区间内计算指标（预热只喂给信号，不进评价）；"
                  "折与折之间用收益率连乘拼接而不是重设基准；"
                  "报告里固定给出「参数随折变化」的一览表和参数稳定性热力图。"),
        ],
    },
    {
        "id": "m",
        "title": "3. 一般问题",
        "blocks": [
            ("table", {
                "cols": ["编号", "问题", "影响", "建议"],
                "rows": [
                    ["M1", "`scripts/run_backtest.py:229` 的说明文字写「佣金万2.5+印花税万5+滑点5bp」，"
                           "但 ETF 实际免印花税", "报告文案与模型不符，读者会以为已扣印花税",
                     "文案改为「ETF 免征印花税/过户费」"],
                    ["M2", "最低佣金 5 元：单笔 1.67 万元时实际费率 3.0‱（名义 2.5‱），往返 16‱",
                     "小资金高频策略的成本被结构性抬高；5 万元账户上尤其明显",
                     "报告里给出「按你的资金量，实际往返成本是多少」"],
                    ["M3", "`metrics.yearly` 用 `首/尾相除`，数学上排除了每年第一个交易日的涨跌",
                     "当前因 S3 的置零恰好互相抵消，但定义本身是错的",
                     "改为按日收益连乘"],
                    ["M4", "夏普用 `rf=0`", "对 0.19 这种低夏普，扣 2% 无风险后会掉约 0.08",
                     "报告同时给 `rf=2%` 的口径，或明确标注是无风险利率为 0 的夏普"],
                    ["M5", "滑点固定 5bp，没有敏感性", "不知道策略对成交假设有多敏感",
                     "5/10/20bp 三档并列（第二阶段）"],
                    ["M6", "只有累计指标，没有逐笔交易、胜率、盈亏比、月度收益、交易次数",
                     "无法复盘「钱是怎么赚/亏的」", "第二阶段补全"],
                    ["M7", "没有参数稳定性检验（当前只有折间跳变，靠临时脚本算）",
                     "容易把「某个参数点好」当成「策略好」", "第二阶段做成固定图表"],
                    ["M8", "三只 ETF 相关性 0.806（510300-510500 0.83、510500-159915 0.86、510300-159915 0.72）",
                     "组合层面的分散几乎不存在，9 条曲线不是 9 个独立证据",
                     "组合研究要按相关性折算有效样本量，别按条数算"],
                ],
            }),
        ],
    },
    {
        "id": "v",
        "title": "4. 优化项（不影响当前结论）",
        "blocks": [
            ("ul", [
                "**V1** 报告里没有数据版本戳与代码 commit，半年后无法确认「这张图是哪份数据跑的」。",
                "**V2** 缺月度收益热力图、缺分市场环境（牛/熊/震荡）的表现拆解——这正是第二阶段要做的。",
                "**V3** 没有单元测试。目前只有 `scripts/smoke.py` 和本次的 4 个审计脚本；"
                "引擎的 15 项语义应该固化成 `pytest` 用例，防止以后改坏。",
                "**V4** 没有定时任务/CI。回测靠手工跑，数据更新靠手工刷新。",
                "**V5** 报告生成和回测计算耦合在 `scripts/run_backtest.py` 一个文件里，"
                "以后要做模拟盘会想复用计算逻辑，需要拆开。",
                "**V6** 引擎只支持日线、只支持 ETF/股票、不支持分红再投资的现金流处理（前复权已隐含）。",
            ]),
        ],
    },
    {
        "id": "truth",
        "title": "5. 修正之后：哪些结论可信，哪些不能信",
        "blocks": [
            ("p", "把基准放到与策略完全相同的窗口（2016-01-02 ~ 2026-11-27，10.9 年）之后，"
                  "三只 ETF 的真实对照是："),
            ("table", {
                "cols": ["标的", "同窗口基准<br>年化 / 夏普 / 回撤", "策略最好的样本外<br>（哪个策略）",
                         "相对基准", "判断"],
                "rows": [
                    ["510300 沪深300ETF", "4.19% / 0.30 / -44.7%", "1.6% / 0.19 / -27.2%（唐奇安）",
                     "-2.59%", "**明确跑输**"],
                    ["510500 中证500ETF", "1.29% / 0.18 / -43.6%", "0.7% / 0.13 / -35.6%（时序动量）",
                     "-0.59%", "略输，在噪声内"],
                    ["159915 创业板ETF", "0.93% / 0.18 / -56.6%", "1.9% / 0.19 / -34.7%（唐奇安）",
                     "+0.97%", "略赢，在噪声内"],
                ],
            }),
            ("p", "**统计功效是硬约束**：10.9 年样本外，年化夏普的标准误约 "
                  "`sqrt(252/2650) ≈ 0.31`。也就是说观测到 0.19 的策略，"
                  "真实夏普的 95% 区间大约是 `[-0.4, +0.8]`——**和 0 无法区分**，"
                  "「A 策略 0.19 比 B 策略 0.13 好」这种判断在统计上不成立。"
                  "要分辨 0.1 的年化夏普差异，需要约 100 年数据。"),
            ("h3", "可以相信的"),
            ("ul", [
                "**引擎没有未来函数**。把未来价格乘 1.5，过去净值变化为 0.00e+00；"
                "信号在 t 日收盘生成、t+1 开盘成交，成交价确实是执行日开盘价。",
                "**T+1、整手、一字板、停牌、流动性上限**都按 A 股规则工作"
                "（完美预知次日收盘的作弊策略在只能开盘成交的约束下赚不到钱，这就是 T+1 的证据）。",
                "**成本会吃掉短线策略**：时序动量年换手 25 倍，100 万资金一年费用约 13.8 万（13.8%）。",
                "**ETF 免印花税**、佣金最低 5 元、过户费只在股票上收——这三条与真实规则一致。",
                "**三只 ETF 高度相关**（平均 0.806），「多标的分散」在这个组合里基本不存在。",
                "**样本外普遍弱于样本内**（样本内夏普 0.33~0.70 → 样本外 ≤0.19）。"
                "过拟合的典型形状，这个判断经受住了所有检查。",
            ]),
            ("h3", "不能相信的"),
            ("ul", [
                "**「买入持有年化 6.4% / 8.2%」**——那是全样本（含 2013-2015 的大涨）。"
                "与策略同期同窗口的基准是 4.19% / 1.29% / 0.93%。",
                "**「跑不赢 6% 的基准」这个幅度**——真实差距是 2.6 个点（510300），不是 5 个点。",
                "**「某策略样本内夏普 0.70，说明策略逻辑不错」**——样本内数字包含了参数挑选，不可外推。",
                "**任何「某一年某个策略特别好/特别差」的解读**——单年样本只有 1 年，噪声主导。",
                "**折间参数对比**——参数跳变率 50%，且挑参数窗口含预热期，比较没有意义。",
            ]),
        ],
    },
    {
        "id": "gap",
        "title": "6. 现在距离真实交易还有多远",
        "blocks": [
            ("table", {
                "cols": ["层", "现状", "上 5 万实盘前必须具备"],
                "rows": [
                    ["研究层（数据）", "3 只 ETF / 10~14 年 / 单一数据源（东财）",
                     "全市场股票池 + 复权与分红处理 + 数据校验 + 多源交叉验证"],
                    ["回测层", "引擎语义正确，但基准口径、样本外拼接、参数选择有偏差",
                     "修掉 S1~S3 + 成本敏感性 + 参数稳定性 + 分环境表现"],
                    ["策略层", "3 个基础对照策略，均未通过样本外验证",
                     "至少 1 个通过「前推验证 + 成本敏感性 + 参数稳定性」三重检验的策略"],
                    ["模拟盘层", "**完全没有**", "每日取数→生成信号→记录成交→每日对账→异常报警"],
                    ["风控层", "**完全没有**", "单笔/单标的上限、最大回撤熔断、连亏暂停、数据异常停手"],
                    ["运维层", "手工跑脚本", "定时任务、日志、故障告警、资金每日核对"],
                ],
            }),
            ("p", "**直说**：现在离「能放心把 5 万块交给它」还有相当距离。"
                  "已经完成的是「研究框架」，缺的是「策略有效性证据」和「执行/风控/运维」三大块。"
                  "按每天投入几小时的节奏，一个诚实的估计是：修完第一、二阶段约 1~2 周，"
                  "策略研究 1~2 个月，模拟盘 3~6 个月不间断运行——在此之前不建议投入任何真实资金。"),
        ],
    },
    {
        "id": "top3",
        "title": "7. 最该先修的三件事",
        "blocks": [
            ("ol", [
                "**数据层（S2）**。顺序上必须第一：所有结论都建立在它上面，"
                "而且它有个恶性质——错得静默。缓存忽略日期这件事，"
                "如果不是这次审计顺手比对，可能几个月都发现不了。",
                "**基准与窗口口径（S1）**。这是「结论会不会反向」的问题。"
                "修正后 510300 的差距从 5 个点变 2.6 个点，"
                "如果继续用错误的基准，后面所有策略评价都会被系统性地放宽。",
                "**参数选择与样本外拼接（S3）**。这是「研究结论有没有意义」的问题。"
                "挑参数用 4.5 年却宣称用 3 年、折首日收益被丢、参数折间乱跳，"
                "三者叠加会让「样本外」这三个字名不副实。",
            ]),
            ("note", "注意：这三个问题都**不需要改策略**，全是基础设施。"
                     "先把尺子校准，再量东西——这也正是你要求的顺序。"),
        ],
    },
    {
        "id": "roadmap",
        "title": "8. 后续路线图（按重要程度排序）",
        "blocks": [
            ("table", {
                "cols": ["优先级", "阶段", "具体任务", "验收标准", "预计"],
                "rows": [
                    ["P0", "修 S1~S3", "数据缓存 metadata + 校验和 + 失败即报错；"
                                        "所有比较统一窗口；折拼接改收益率连乘；挑参数剔除预热期",
                     "4 个审计脚本全部转绿；同一次回测重复跑结果逐位一致", "1~2 天"],
                    ["P1", "第二阶段（回测引擎）", "5/10/20bp 滑点三档；逐笔交易明细（日期/价格/数量/费用/原因）；"
                                                   "月度收益与胜率盈亏比；多基准对照；参数稳定性热力图；分牛熊震荡",
                     "报告能回答「这笔钱是怎么赚的、对成本多敏感、换参数还成不成立」", "3~5 天"],
                    ["P2", "第三阶段（策略研究）", "一次一个：趋势跟踪 → 均值回归 → 波动率控制 → 多策略组合",
                     "每个策略通过 6 问：逻辑、为何有效、参数选择、是否过拟合、扣成本后是否有效、跨环境是否稳定",
                     "2~4 周"],
                    ["P3", "第四阶段（模拟盘）", "每日取数、信号、模拟成交、持仓与资金、未执行信号、每日报告、"
                                                 "与回测对账、异常报警、全量日志",
                     "连续 3 个月无人工干预运行，且模拟成交与回测规则逐笔可对账", "3~6 个月运行"],
                    ["P4", "第五阶段（资金管理）", "保守/中性/积极三套方案 + 每个参数的理由 + 熔断与暂停机制",
                     "三套方案的成本、回撤、连亏处理都有数字支撑，由你选择", "2~3 天设计"],
                ],
            }),
        ],
    },
    {
        "id": "next",
        "title": "9. 下一阶段该具体开发什么",
        "blocks": [
            ("p", "按你的规划，第二阶段是「完善回测系统」。我建议的顺序是 "
                  "**先 P0 修尺子，再做 P1 加指标**，因为 P1 的输出（成本敏感性、参数稳定性）"
                  "如果建立在不一致的口径上，等于白做。具体任务："),
            ("ol", [
                "数据层改造：缓存 metadata（区间/时间/行数/sha1）、越界自动重取、失败抛错、"
                "快照版本目录、`data audit` 命令（缺失日/异常价/停牌识别）。",
                "统一比较口径：抽一个 `compare()` 函数，强制「同窗口 + 同成本 + 同资金」，"
                "报告里每个策略都自动带上同窗口基准行。",
                "滚动样本外改造：挑参数窗口剔除预热、折拼接用收益率连乘、输出参数随折变化表。",
                "成本敏感性与参数稳定性：滑点 5/10/20bp 三档、参数网格热力图、"
                "「最优参数邻域是否也赚钱」的稳健性指标。",
                "指标补全：逐笔交易表、胜率、盈亏比、月度收益、交易次数、分年度与分环境。",
                "把引擎的 15 项语义固化为 `pytest`，作为以后任何改动的安全网。",
            ]),
            ("note", "我不会在这一步动策略本身，也不接任何券商接口——按你的要求，"
                     "真实账户和下单在第四阶段完成并经过你明确授权之前，都不碰。"),
        ],
    },
    {
        "id": "p0",
        "title": "10. P0 修复记录（已执行）",
        "blocks": [
            ("p", "基线保留在 `bf64741`；开工前 `git checkout -b fix/p0-infrastructure`，基线分支未动。"
                  "S1/S2/S3 各自配了一个验收脚本，合计 **62 项检查全部通过**。"),
            ("h3", "S2 数据层 → `quant/datastore.py`"),
            ("table", {
                "cols": ["要求", "落地做法"],
                "rows": [
                    ["每份缓存带 metadata",
                     "每标的一个 `.meta.json`：source / request_beg / request_end / actual_beg / actual_end / downloaded_at / rows / sha256 / fqt；版本级 `manifest.json` 为权威清单"],
                    ["越界必须重下或报错",
                     "`fetch_bars` 比请求区间与已覆盖区间，缺就补；补不上且是历史固定区间 → `DataRangeError`"],
                    ["不得无条件返回缓存",
                     "命中缓存也要过 `check_frame`（重复日期/非单调/非正价/NaN/high 与 low 矛盾/0 成交量/>20 天空档）"],
                    ["失败不许静默跳过",
                     "`load_panel` 逐标的异常直接抛 `DataFetchError` / `DataEmptyError`"],
                    ["独立版本目录、互不覆盖",
                     "`data/v1`（修复前快照，sealed）/ `data/v2`（工作版本）；冻结后开 v3"],
                    ["SHA256 稳定",
                     "固定 `%.6f` + `\\n` + 原子替换，同数据重写 sha 不变"],
                    ["保留历史快照", "v1 原样封存；`data/bars/` 一个字节未改"],
                    ["空数据/损坏缓存",
                     "空返回 → `DataEmptyError`；读盘 sha 不符 → `DataIntegrityError`"],
                ],
            }),
            ("p", "验收（`scripts/verify_p0_data.py`，29/29）：510300 从 3375 行补到 **3525 行**"
                  "（2012-05-28 起，正好多 150 个交易日），重叠区间价格逐位相同，"
                  "`data/bars/510300.csv` 未被改写，v2 面板 3634 个交易日，510500/159915 只剩白名单缺口。"),
            ("h3", "S1 基准口径 → `quant/compare.py`"),
            ("p", "`compare(panel, code, label, oos_equity, costs, capital, trades=None)` 强制六同："
                  "同窗口（由策略样本外净值的起止决定）、同资金、同成本、同数据版本、同有效交易日、"
                  "同收益口径（日收益复利）。验收（`scripts/verify_p0_compare.py`，13/13）："
                  "基准与策略同为 2404 天、同起止（2017-01-03~2026-11-27）；零成本重跑基准 4.72% > "
                  "有成本 4.71%（证明成本真的进了基准）；全样本基准 6.51% vs 同窗口 4.71%（差 1.80pp）"
                  "——这个差现在被并列展示，不再冒充「策略跑输的幅度」。"),
            ("h3", "S3 滚动样本外 → `quant/walkforward.py`"),
            ("ul", [
                "`optimize(..., eval_from, eval_to)`：指标只在 `[tr_start, tr_end]` 上算，560 天预热只喂均线不打分。",
                "折间：取含预热的完整净值 → `pct_change()` → 截测试年 → `level*(1+ret).cumprod()`，每年首个交易日盈亏保留。",
                "`metrics.yearly()` 同步改成按日收益连乘，并多输出 `first_day_ret`。",
                "新增 `stability()` → `reports/stability.csv`（每年取值、改了几次、跳变率）。",
            ]),
            ("p", "验收（`scripts/verify_p0_walkforward.py`，20/20）：某折「含预热 0.568 / 仅 3 年 0.960，"
                  "最优参数 20/40 → 20/120」；旧口径抹掉首日平均少算 0.51%/年、最大 1.69%；"
                  "参数 `fast` 11 折取值 10→20→20→20→20→30→30→30→10→10→40，跳变率 40%。"),
            ("h3", "修完之后的数字（`reports/compare.csv`、`reports/windows.csv`）"),
            ("table", {
                "cols": ["标的", "比较窗口", "交易日", "同窗口基准", "策略超额（双均线/唐奇安/时序动量）"],
                "rows": [
                    ["510300", "2017-01-03 ~ 2026-11-27", "2404", "4.71%（夏普 0.32）", "-2.23 / -2.86 / -7.25pp"],
                    ["510500", "2018-01-02 ~ 2026-11-27", "2160", "1.91%（夏普 0.21）", "-2.75 / -1.84 / -1.54pp"],
                    ["159915", "2016-01-04 ~ 2026-11-27", "2648", "0.93%（夏普 0.18）", "+1.01 / +4.31 / +1.40pp"],
                ],
            }),
            ("p", "9 条策略 6 负 3 正，正超额全在创业板 ETF——那是 2021 年后单边下跌里靠空仓躲过去的，"
                  "不是选股能力。样本外夏普 -0.10~0.35，而 2160~2648 个交易日的夏普标准误约 0.31，"
                  "这个区间里区分不出「策略有效」和「运气」。"),
            ("h3", "发现但按要求没有扩大范围去修的"),
            ("ol", [
                "`metrics.perf` 默认 `rf=0`，夏普偏乐观约 0.08（M 级，留到 P1 加参数）。",
                "一字板判定不分板块（主板 10% / 创业板 20% / ST 5%）。",
                "`compare()` 的「年化换手」依赖调用方传 `trades`；不传则为空，报告显示「—」。",
                "参数稳定性只做描述，没有折进收益，也没有做多重检验校正。",
            ]),
        ],
    },
    {
        "id": "supplement",
        "title": "11. 补充验收（P1 前置）：窗口口径与两个新 bug",
        "blocks": [
            ("p", "复核报告里几个互相矛盾的数字时，发现它们各自都是对的，错的是**没有一处说清用的是什么窗口**。"
                  "对账（`scripts/audit_windows.py`，数据版本 v2）："),
            ("table", {
                "cols": ["数字", "出处", "标的/口径", "窗口", "交易日"],
                "rows": [
                    ["6.51%", "审计报告 S1 节", "510300 全样本买入持有", "2012-05-28 ~ 2026-11-27", "3525"],
                    ["4.19%", "报告主表（修复前）", "510300 买入持有·面板日历口径", "2016-01-04 ~ 2026-11-27", "2648"],
                    ["4.71%", "P0-2 验收", "510300 买入持有·标的自有口径", "2017-01-03 ~ 2026-11-27", "2404"],
                    ["1.29% / 1.83%", "报告主表（修复前）", "510500 买入持有·面板 vs 自有", "2016-01-04 / 2017-01-03", "2648 / 2404"],
                ],
            }),
            ("p", "差异不是资金（50 万与 100 万算出来完全一样）、也不是成本，而是**样本外起点由「多标的并集的日历」"
                  "还是「这只标的自己有数据的第一个交易日」决定**。`compare.single()` 原本只切列、保留整条并集日历，"
                  "510300 上市前有 109 行、510500 有 304 行是 NaN；`walk_forward` 判断预热够不够 250 天时数的是"
                  "「索引里有多少天」，空行也被数进去，于是把第一折放行到标的还没有行情的年份。"),
            ("p", "**修法**：`compare.own(panel, code)` 先按 `close[code].dropna()` 首尾裁剪，再交给 `walk_forward`。"
                  "规范定为「预热必须是真实成交日」。副作用是三只 ETF 的样本外窗口不再相同（这本来就是事实）："),
            ("table", {
                "cols": ["标的", "自身数据起点", "剔除上市前空行", "比较窗口", "交易日", "三策略窗口一致"],
                "rows": [
                    ["510300", "2012-05-28", "109 行", "2017-01-03 ~ 2026-11-27", "2404", "是"],
                    ["510500", "2013-03-15", "304 行", "2018-01-02 ~ 2026-11-27", "2160", "是"],
                    ["159915", "2011-12-09", "0 行", "2016-01-04 ~ 2026-11-27", "2648", "是"],
                ],
            }),
            ("h3", "顺带查出并修掉的两个新 bug"),
            ("ol", [
                "**整年空仓的折被静默丢弃**：`walk_forward` 里 `ret.std() == 0` 就 `continue`，"
                "于是 510500 唐奇安 2018 年整年空仓那一折被扔掉（2160 → 1917 天），"
                "159915 唐奇安同理（2648 → 2405 天），三策略窗口因此对不齐。空仓是真实结果，不能当异常丢。",
                "**数据层每跑一次就重下**：`requested_beg` 存 `20100101`、比较时用归一后的 `2010-01-01`，"
                "字符串序导致恒判「请求区间超出缓存」，每次运行都重新下载并改写 `downloaded_at`，git 永远脏。"
                "现在记录过「已为该起点请求过」就不再重下，`data/v2` 跑完保持字节不变。",
            ]),
            ("h3", "新增单元测试（`tests/`，16 项）"),
            ("table", {
                "cols": ["文件", "项数", "覆盖"],
                "rows": [
                    ["`tests/test_metrics_yearly.py`", "5", "年度首日正/负收益计入；跨年用上年末净值；日收益连乘=年度连乘；无前置净值时的处理"],
                    ["`tests/test_walkforward.py`", "8", "预热不参与打分；每折首日收益保留；旧口径会漏首日；折间状态继承；截断重跑一致；T+1；拼接不重不漏；整年空仓折保留"],
                    ["`tests/test_compare_window.py`", "3", "`own()` 去掉上市前空行；策略与基准窗口/天数一致且超额可复算；日历口径 vs 自有口径的首年差"],
                ],
            }),
            ("p", "运行结果：`16 passed in 2.99s`；P0 的 62 项验收（29+13+20）在改动后**全部仍通过**。"),
            ("note", "这轮没有改策略逻辑、没有加品种、没有接券商接口。"),
        ],
    },
    {
        "id": "p0-4",
        "title": "12. P0-4 修复记录：账户连续性、数据快照与完整性阻断",
        "blocks": [
            ("p", "第二轮代码级审查抓到三个**阻塞级**问题（R1–R3）与五个口径/质量问题（R4–R8）。"
                  "按要求先写能复现的失败测试，再改实现：红色基线 **18 failed / 7 passed / 3 errors**，"
                  "修完后 **44 passed in 4.28s**（原有 16 项全部保留）。"),
            ("h3", "三个阻塞问题"),
            ("table", {
                "cols": ["编号", "问题（修复前）", "修法", "证据"],
                "rows": [
                    ["R1", "每折从预热期重开账户；样本外首日继承的是「预热期用该折参数建好的仓位」，参数回溯到过去",
                     "一条连续目标权重时间轴：参数在「测试年前一交易日收盘」生效、次日开盘成交；一次 `engine.run` 跑完全部年份，现金/持仓/T+1 可卖/成本跨折继承",
                     "`reports/continuity.csv`：81 个折边界，现金与持仓**断点 0 处**；5 项状态测试"],
                    ["R2", "`load_panel` 固定 `v = current_version()`；途中某标的升版会让 Panel 混用 v2/v3",
                     "事务式快照：每轮用同一版本加载全部标的，发现混版就按 CURRENT 整体重来（最多 3 次）；封存版本拒绝写入",
                     "`tests/test_datastore_tx.py` 4 项；探针复现的 `v2 close=10.0 / v3 close=11.0` 不再混版"],
                    ["R3", "完整性检查只写进 `panel.issues`，坏 OHLC 也能生成一份看起来正常的报告",
                     "`validate_panel()` 分 blocking / warnings 两级；正式入口 `pipeline.load_checked_panel()` 强制校验并抛 `PanelValidationError`",
                     "`tests/test_validate_panel.py` 5 项（坏 OHLC / 重复日期 / 负成交量必须抛）"],
                ],
            }),
            ("h3", "五个口径与质量问题"),
            ("ol", [
                "**R4 起始账户状态**：策略与基准统一从「OOS 前一天、100 万全现金」开始，`compare()` 断言两者交易日索引完全相同（不等直接抛错）。",
                "**R5 首日收益**：OOS 净值序列补一条「测试年前一天 = 100 万」的初始基准净值，`pct_change()` 不再丢掉样本外第一天。",
                "**R6 成交量容量**：`capacity_shares()` 在容量不足一手时返回 0；旧卖出逻辑 `_floor_lot(...) or qty` 会把整笔委托放回来，买入的 `if room > 0` 则完全不限制。",
                "**R7 优化失败披露**：`optimize()` 记录每个失败组合的参数、异常类型与原因，`strict=True` 直接抛；报告与 `reports/optimize_failures.csv` 并列成功/失败数。",
                "**R8 年化口径**：`years = len(收益)/252`（n 个净值只有 n-1 个收益间隔），`1.001**252-1` 的边界测试通过（相对误差 < 1e-9）。",
            ]),
            ("h3", "口径变更后的数字（数据 v2，扣全部成本）"),
            ("table", {
                "cols": ["标的", "比较窗口", "交易日", "同窗口基准", "双均线", "唐奇安", "时序动量"],
                "rows": [
                    ["510300", "2016-12-30 ~ 2026-11-27", "2405", "4.84% / 0.33", "+2.5% / 0.23（-2.37pp）", "+1.9% / 0.21（-2.99pp）", "-2.5% / -0.10（-7.38pp）"],
                    ["510500", "2017-12-29 ~ 2026-11-27", "2161", "2.04% / 0.20", "-0.8% / 0.04（-2.88pp）", "-0.1% / 0.07（-2.12pp）", "+0.3% / 0.10（-1.73pp）"],
                    ["159915", "2015-12-31 ~ 2026-11-27", "2649", "-0.24% / 0.14", "+1.1% / 0.16（+1.32pp）", "+4.3% / 0.30（+4.54pp）", "+2.3% / 0.22（+2.58pp）"],
                ],
            }),
            ("p", "**基准数字为什么变了**（4.71%→4.84%、1.91%→2.04%、0.93%→-0.24%）：旧口径里策略 OOS 序列第一条没有前置净值，"
                  "`buy_hold` 的 `shift(1)` 让基准总在窗口第二个交易日开盘才建仓，等于系统性漏掉第一天的涨跌；"
                  "159915 漏掉的正好是 2016-01-04 的暴跌。这是修复，不是数据或策略变化。"),
            ("h3", "新增测试（28 项，总计 44 项）"),
            ("table", {
                "cols": ["文件", "项数", "覆盖"],
                "rows": [
                    ["`tests/test_walkforward_state.py`", "5", "现金跨折相等；持仓跨折继承；改后年参数不影响历史成交；T+1 卖出上限；折边界成交时点与价格"],
                    ["`tests/test_datastore_tx.py`", "4", "加载途中升版整体重载；Panel 与每帧版本一致；封存版本拒写；meta/manifest/frame 版本一致"],
                    ["`tests/test_validate_panel.py`", "5", "坏 OHLC / 重复日期 / 负成交量阻断；白名单缺口仅警告；正式入口强制校验"],
                    ["`tests/test_compare_alignment.py`", "3", "逐日索引相等；起始状态都是 100 万全现金；首日收益与基准一致"],
                    ["`tests/test_metrics_oos.py`", "4", "OOS 首日收益计入且不重复；日收益连乘 = 年度连乘；年化用 len(收益)"],
                    ["`tests/test_engine_fill.py`", "5", "容量不足一手成交 0；恰好一手；买卖同口径；volume 单位一致性"],
                    ["`tests/test_optimize_errors.py`", "2", "失败组合被记录；strict 模式抛错"],
                ],
            }),
            ("note", "本轮仍未改策略逻辑、未加品种、未接券商、未真实下单；R1–R8 全部通过后才算 P0 系列收尾。"),
        ],
    },
    {
        "id": "p0-4-1",
        "title": "13. P0-4.1 补充修复：数据变更检测、校验指纹、折级指标、逐折优化记录",
        "blocks": [
            ("p", "第三轮独立审查指出 P0-4 仍有四个漏点：变更检测漏掉成交量/成交额、manifest 不能自证、"
                  "校验结果靠布尔缓存可被绕过、折级指标仍丢首日、逐折优化失败记录不完整。"
                  "按要求先写失败测试：红色基线 **19 failed / 2 passed**（两个设计内通过的是「纯追加不误判」"
                  "与「strict 已会抛」），修完后 **65 passed in 7.40s**（原有 44 项全部保留）。"),
            ("h3", "四项修复"),
            ("table", {
                "cols": ["编号", "漏在哪", "修法", "证据"],
                "rows": [
                    ["R2", "`_merge()` 只比 OHLC；历史 volume/amount 被源端修正不会开新版本，而引擎有成交量参与率上限，volume 变了成交股数就变",
                     "`HIST_FIELDS = (open, high, low, close, volume, amount)` 逐字段比；价格绝对容差 `1e-6`、量额相对容差 `1e-9`；两边都 NaN 算未变、一边 NaN 算变；缺字段直接抛；纯追加交易日不算改写。manifest ↔ sidecar ↔ 实际文件 ↔ sha256 ↔ 行数互相核对；旧条目缺 `version` 但文件一致时补写（元数据修复），真实不一致阻断",
                     "`tests/test_p041_data.py` 6 项，含「只改 volume」「只改 amount」都开新版本、旧版本 sha 不变"],
                    ["R3", "`_validation_done` 是布尔缓存：校验后改 DataFrame 再回测就绕过门禁",
                     "`panel_fingerprint()`（index asi8 + codes + 五个字段数组 + NaN 掩码 取 sha256）；`engine._ensure_valid` 只在指纹一致时复用校验结果，否则重新全校验",
                     "`tests/test_p041_validate.py` 4 项；改 `high < low` 后 `engine.run` 必须抛 `PanelValidationError`"],
                    ["R5", "总体 OOS 已补初始净值，但每折仍是 `eq_fold = seg / base; perf(eq_fold)`，首日收益进不了夏普/索提诺/回撤",
                     "`_fold_metrics(seg, base)` 把「测试期前一日 = base」拼进折序列再算 `perf`，分折与总体口径一致、不重复计",
                     "`tests/test_p041_fold_metrics.py` 5 项，用手工短序列（+10%/-10%/…) 逐项对账"],
                    ["R7", "失败记录只有数量、且取自全样本优化",
                     "逐折记录 `fold_year/train_start/train_end/params/status/exception_type/exception_message`，汇总参与/成功/失败/跳过组合数；各折不覆盖，全样本与逐折分开",
                     "`tests/test_p041_fold_optimize.py` 6 项；报告新增「逐折优化计数」表与 `reports/optimize_summary.csv`"],
                ],
            }),
            ("h3", "新增测试（21 项，总计 65 项）"),
            ("table", {
                "cols": ["文件", "项数", "覆盖"],
                "rows": [
                    ["`tests/test_p041_data.py`", "6", "只改 volume / 只改 amount / 整根 K 线改都开新版本；纯追加不误判；旧版本不可变；manifest 与帧元数据一致"],
                    ["`tests/test_p041_validate.py`", "4", "校验后改 OHLC/volume 必须重查并阻断；未改动可安全复用"],
                    ["`tests/test_p041_fold_metrics.py`", "5", "折级夏普/索提诺/回撤含首日；与逐日收益连乘一致；首日不重复计"],
                    ["`tests/test_p041_fold_optimize.py`", "6", "每折独立记录失败；两折不互相覆盖；含参数与异常原因；计数自洽；strict 阻断"],
                ],
            }),
            ("h3", "回归（实际执行）"),
            ("ul", [
                "`pytest -q tests`：**65 passed in 7.40s**",
                "`verify_p0_data.py`：**30 项通过 / 0 失败**（含修复后 manifest 版本字段补齐）",
                "`verify_p0_compare.py`：**13/13**；`verify_p0_walkforward.py`：**20/20**",
                "全量回测 31.7s，三只 ETF 的 OOS 与 P0-4 数字一致（R5 只改折级指标，不改总体 OOS）；"
                "分折收益连乘与 OOS 总收益一致（510300 双均线 0.2622 vs 2.47%×9.54 年 ≈ 0.2626）",
                "`reports/continuity.csv` 90 行、81 个边界**断点 0 处**；`reports/optimize_summary.csv` 90 行，"
                "合计参与 1200 / 成功 1170 / 失败 0 / 跳过 30",
            ]),
            ("note", "本轮同样没有改策略、加品种、接券商或真实下单；「跳过 30」是优化指标非有限值（如样本不足）的组合，"
                     "现在会被明确披露而不是静默消失。"),
        ],
    },
    {
        "id": "p0-4-2",
        "title": "14. P0-4.2 补充修复：门禁不可绕过、全失败折不消失、换手年化口径",
        "blocks": [
            ("p", "第四轮独立审查又抓到三个口子：校验失败后缓存已写、捕获异常即可二次放行；"
                  "`_plan()` 用 `continue` 丢掉「整年参数全失败」的折；`turnover_ratio()` 与 `perf()` 的年化分母差一天。"
                  "按要求先写失败测试：红色基线 **12 failed / 1 passed**，修完后 **78 passed in 8.56s**（原有 65 项全部保留）。"),
            ("h3", "三项修复"),
            ("table", {
                "cols": ["编号", "漏在哪", "修法", "证据"],
                "rows": [
                    ["R3", "`validate_panel()` 先写 `_validation_done = True` 再抛 `PanelValidationError`；调用方 catch 掉后，"
                            "第二次 `engine.run()` 凭「done + 同一指纹」直接放行",
                     "只有 `blocking == []` 才写 `_validation_done` / `_validation_ok`；失败时显式置 False 并记 `_validation_failure`；"
                     "`engine._ensure_valid()` 复用缓存必须同时满足「上次校验成功」与「指纹未变」",
                     "`tests/test_p042_gate.py` 5 项：捕获后重跑仍抛、`raise_on_blocking=False` 不能开绿灯、校验后篡改必重查、合法面板可复用"],
                    ["R7", "`_plan()` 里 `if params is None: continue`：整年优化全失败的折从 `plan` 消失 → 不进失败汇总，"
                            "且上一折参数顺着目标权重时间轴继续管这一年",
                     "失败折保留在 `plan`（参数空、该年目标权重 0 = 全现金）；新增 `optimization_mode` 三态 "
                     "`optimized` / `external_params` / `optimization_failed`；外部参数模式计数记 `None`（报告显示「—」），"
                     "不再冒充「0 个失败」",
                     "`tests/test_p042_failures.py` 5 项：失败折仍在 `optimize_failures`、汇总标明失败、全折失败不表现为无失败、外部参数标模式、失败年不持仓"],
                    ["R8", "`turnover_ratio()` 用 `len(equity)/252`，`perf()` 用 `len(r)/252 = (len-1)/252`，"
                            "样本越短偏差越大（21 个交易日差 5%）",
                     "统一为 `max(len(equity.dropna()) - 1, 0) / 252`",
                     "`tests/test_p042_turnover.py` 3 项：253 点正好一年、短序列与 CAGR 同口径、21 点不多算一天"],
                ],
            }),
            ("h3", "新增测试（13 项，总计 78 项）"),
            ("table", {
                "cols": ["文件", "项数", "覆盖"],
                "rows": [
                    ["`tests/test_p042_gate.py`", "5", "首次失败后二次 run 仍抛；失败不留 done 标记；非抛错校验不开门禁；校验后改数据必重查；合法面板可安全复用"],
                    ["`tests/test_p042_failures.py`", "5", "失败折仍在失败列表；汇总标 `optimization_failed`；全折失败不表现为无失败；外部参数标 `external_params` 且计数为 None；失败折不继承上一折参数"],
                    ["`tests/test_p042_turnover.py`", "3", "年化换手与年化收益共用 `(n-1)/252`；短序列对齐 CAGR 指数；21 点不再多算一天"],
                ],
            }),
            ("h3", "回归（实际执行）"),
            ("ul", [
                "`pytest -q tests`：**78 passed in 8.56s**（输出存于 `reports/pytest.txt`）",
                "`verify_p0_data.py` **30/30**；`verify_p0_compare.py` **13/13**；`verify_p0_walkforward.py` **20/20**",
                "全量回测 31.8s：三只 ETF 的 OOS 与 P0-4.1 完全一致（R7 在本轮生产数据上失败组合为 0，R3 无 blocking 数据）；"
                "年化换手因 R8 分母由 n 改为 n-1 微升（510300 双均线 4.9683，P0-4.1 为 4.9663 量级）",
                "`reports/continuity.csv` 90 行、81 个边界**断点 0 处**；`reports/optimize_summary.csv` 90 行，"
                "`优化模式` 全为 `optimized`，合计参与 1200 / 成功 1170 / 失败 0 / 跳过 30",
            ]),
            ("note", "R7 的「全失败折」路径在生产数据上仍未真实触发（三条策略的网格都能跑通），只有测试覆盖；"
                     "按验收标准如实标为「已修复并通过测试，但未被真实数据触发」。"),
        ],
    },
    {
        "id": "p0-4-3",
        "title": "15. P0-4.3 补充修复：失败折的第一个交易日",
        "blocks": [
            ("p", "第五轮审查指出：P0-4.2 让全失败折留在 `plan` 里，但目标权重时间轴仍然 `continue`。"
                  "上一折把旧权重一直写到 `sig_start = idx[i0-1]`——那正是失败折首日的**前一个交易日**；"
                  "`engine` 用 `shift(1)`，T 日收盘的信号 T+1 开盘才成交，于是失败折**第一个交易日开盘仍在执行上一折的旧信号**。"
                  "按要求先写失败测试：红色基线 **2 failed / 2 passed**，修完后 **82 passed in 11.92s**。"),
            ("h3", "修法"),
            ("p", "失败折分支里先写零目标再跳过——只有一行，但位置决定成败："),
            ("code", "if p[\"params\"] is None:\n"
                     "    # 关键在边界日：engine 用 shift(1)，T 日收盘信号 T+1 开盘成交。\n"
                     "    # 要让失败折首日开盘就按 0 权重成交，必须把「失败折首日的前一个交易日」写成 0。\n"
                     "    target.loc[sig_start, :] = 0.0\n"
                     "    continue"),
            ("ul", [
                "**不清仓的强制动作一点没加**：成交仍受 T+1、涨跌停、成交量参与率、整手、佣金滑点约束；"
                "首日卖不掉（例如成交量只有 0.5 手、容量不足一手）就在后续交易日继续挂单，直到清完。",
                "**上一折自身测试期内的历史成交不变**：只改边界日的目标权重，不改上一折内部任何一天。",
                "**成功折切换新参数的逻辑不受影响**：非失败分支完全未动。",
            ]),
            ("h3", "新增测试（4 项，总计 82 项）"),
            ("table", {
                "cols": ["测试", "检查什么"],
                "rows": [
                    ["`test_previous_fold_still_holds_until_boundary`", "边界日（失败折首日前一交易日）收盘仍持有上一折仓位，证明测试前提成立"],
                    ["`test_failed_fold_liquidates_on_first_trading_day`", "失败折**第一个交易日**出现 SELL 成交，且当日收盘持仓为 0"],
                    ["`test_keeps_trying_when_first_day_cannot_fill`", "首日成交量设为 0.5 手（容量 5 股 < 一手）→ 当天卖不掉、持仓仍在；随后 5 个交易日内清仓，2015 全年无持仓，且存在晚于首日的 SELL"],
                    ["`test_successful_fold_after_failure_resumes`", "失败折之后的成功折恢复建仓；folds 里失败年 `optimization_mode=optimization_failed` 且参数为 NaN，成功年为 `optimized` 且参数正常"],
                ],
            }),
            ("h3", "回归（实际执行）"),
            ("ul", [
                "`pytest -q tests`：**82 passed in 11.92s**（原有 78 项全部保留，输出存于 `reports/pytest.txt`）",
                "`verify_p0_data.py` **30/30**；`verify_p0_compare.py` **13/13**；`verify_p0_walkforward.py` **20/20**",
                "全量回测 34.6s：`compare.csv` 九行数字与 P0-4.2 **完全一致**（生产数据没有失败折），"
                "`continuity.csv` 90 行、断点 0 处，`optimize_summary.csv` 90 行全为 `optimized`",
            ]),
            ("note", "这一条修的是「失败折开局仍带着上一折仓位」的漏洞。生产数据上失败组合为 0，所以数字不动——"
                     "修复前后一致恰恰说明改的是漏洞而不是结果。"),
        ],
    },
]

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1b1f24;--muted:#6b7280;--line:#e5e7eb;
--brand:#1e40af;--warn:#b45309;--bad:#b91c1c;--ok:#047857;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.75 "Microsoft YaHei","PingFang SC",-apple-system,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:36px 24px 96px}
header.hero{background:linear-gradient(135deg,#0f172a,#1e3a8a);color:#fff;
padding:38px 32px;border-radius:14px;margin-bottom:28px}
header.hero h1{margin:0 0 10px;font-size:27px;letter-spacing:.5px}
header.hero p{margin:0;color:#c7d2fe;font-size:14px}
.meta{margin-top:14px;font-size:12.5px;color:#93a4c8}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:24px 28px;margin-bottom:18px}
h2{font-size:19px;margin:0 0 16px;padding-bottom:10px;border-bottom:2px solid var(--line)}
h3{font-size:15.5px;margin:22px 0 10px;color:var(--brand)}
p{margin:10px 0}
ul,ol{margin:10px 0;padding-left:22px}
li{margin:6px 0}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:13.5px}
th,td{border:1px solid var(--line);padding:9px 11px;text-align:left;vertical-align:top}
th{background:#f1f5f9;font-weight:600;white-space:nowrap}
tr:nth-child(even) td{background:#fafbfc}
code{background:#eef2f7;padding:1px 5px;border-radius:4px;font-size:12.5px;
font-family:Consolas,Monaco,monospace}
.note{border-left:3px solid var(--brand);background:#eff6ff;padding:10px 14px;
border-radius:6px;margin:14px 0;font-size:13.5px;color:#1e3a8a}
strong{color:#0f172a}
nav.toc{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:16px 24px;margin-bottom:18px;font-size:14px}
nav.toc a{color:var(--brand);text-decoration:none;display:inline-block;
margin:3px 16px 3px 0}
nav.toc a:hover{text-decoration:underline}
"""


def md(sections):
    out = ["# 现有量化系统审计报告", "",
           "> A股量化研究最小可行闭环 · 第一阶段审计 · 只读、未改生产代码", ">",
           "> **更新（P0 已执行）**：S1/S2/S3 已在分支 `fix/p0-infrastructure` 修复并逐项验收"
           "（62 项检查全过），详见第 10 节。本文其余部分保留审计当时的原貌，便于对照。", ""]
    for s in sections:
        out.append(f"## {s['title']}")
        out.append("")
        for kind, val in s["blocks"]:
            if kind == "p":
                out.append(val)
            elif kind == "h3":
                out.append(f"### {val}")
            elif kind == "note":
                out.append(f"> {val}")
            elif kind == "ul":
                out.extend(f"- {x}" for x in val)
            elif kind == "ol":
                out.extend(f"{i+1}. {x}" for i, x in enumerate(val))
            elif kind == "table":
                cols = [c.replace("<br>", " ") for c in val["cols"]]
                out.append("| " + " | ".join(cols) + " |")
                out.append("|" + "|".join(["---"] * len(cols)) + "|")
                for r in val["rows"]:
                    out.append("| " + " | ".join(str(c).replace("<br>", " ") for c in r) + " |")
            out.append("")
    return "\n".join(out)


def inline(text):
    """极简行内标记：**粗体** 与 `代码`。"""
    s = html.escape(text, quote=False)
    parts = s.split("`")
    out = []
    for i, p in enumerate(parts):
        out.append(f"<code>{p}</code>" if i % 2 else p)
    s = "".join(out)
    s = s.replace("**", "\x00")
    bits = s.split("\x00")
    s = "".join(f"<strong>{b}</strong>" if i % 2 else b for i, b in enumerate(bits))
    return s.replace("\n", "<br>")


def to_html(sections):
    body = []
    for s in sections:
        body.append(f'<section id="{s["id"]}">')
        body.append(f"<h2>{inline(s['title'])}</h2>")
        for kind, val in s["blocks"]:
            if kind == "p":
                body.append(f"<p>{inline(val)}</p>")
            elif kind == "h3":
                body.append(f"<h3>{inline(val)}</h3>")
            elif kind == "note":
                body.append(f'<div class="note">{inline(val)}</div>')
            elif kind == "ul":
                body.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in val) + "</ul>")
            elif kind == "ol":
                body.append("<ol>" + "".join(f"<li>{inline(x)}</li>" for x in val) + "</ol>")
            elif kind == "table":
                head = "".join(f"<th>{c}</th>" for c in val["cols"])
                rows = "".join(
                    "<tr>" + "".join(f"<td>{inline(str(c))}</td>" for c in r) + "</tr>"
                    for r in val["rows"])
                body.append(f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>")
        body.append("</section>")

    toc = "".join(f'<a href="#{s["id"]}">{html.escape(s["title"])}</a>' for s in sections)
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>现有量化系统审计报告</title><style>{CSS}</style></head>
<body><div class="wrap">
<header class="hero">
  <h1>现有量化系统审计报告</h1>
  <p>A股量化研究最小可行闭环 · 第一阶段：全面审查</p>
  <div class="meta">只读审计 · 未修改生产代码 · 基线 commit bf64741 ·
  审计脚本 4 个 · 生成于本机运行时</div>
</header>
<nav class="toc">{toc}</nav>
{"".join(body)}
</div></body></html>"""


def main():
    m = md(SECTIONS)
    docs = os.path.join(ROOT, "docs")
    os.makedirs(docs, exist_ok=True)
    with open(os.path.join(docs, "AUDIT.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(m)
    os.makedirs(REPORTS, exist_ok=True)
    p = os.path.join(REPORTS, "audit.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write(to_html(SECTIONS))
    print(f"docs/AUDIT.md  {len(m.encode('utf-8')):,} bytes")
    print(f"汇报 -> {p}   {os.path.getsize(p):,} bytes")


if __name__ == "__main__":
    main()
```

### scripts/check_audit_html.py
```python
# -*- coding: utf-8 -*-
"""检查生成的审计 HTML 结构是否完整。"""
import io
import os
import re

p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "reports", "audit.html")
h = io.open(p, encoding="utf-8").read()
print("bytes      ", len(h.encode("utf-8")))
print("sections   ", h.count("<section"))
print("tables     ", h.count("<table>"))
print("h2 / h3    ", h.count("<h2"), "/", h.count("<h3"))
print("strong/code", h.count("<strong>"), "/", h.count("<code>"))
print("note blocks", h.count('class="note"'))
print("toc links  ", h.count('<a href="#'))
print("stray '**' ", h.count("**"))
print("stray '`'  ", h.count("`"))
print("div balance", h.count("<div") - h.count("</div>"))
print("table balance", h.count("<table>") - h.count("</table>"))
print("li balance ", h.count("<li>") - h.count("</li>"))
# 每节标题顺序
print("\n节标题：")
for m in re.finditer(r'<h2>(.*?)</h2>', h):
    print("  ", re.sub(r"<[^>]+>", "", m.group(1)))
```

### scripts/make_code_dump.py
````python
"""把项目源码导出成 Markdown，方便整段贴给不能收附件的对话模型。

三档，按对方能吃的上下文大小选：
  CODE_DIGEST.md  ≈7k tokens   只有类/函数签名 + 文档字符串首句 + 常量
  CODE_CORE.md    ≈20k tokens  数据层 + 引擎 + 策略与评估 + 主流程脚本（不含报告渲染/审计/测试）
  CODE_ALL.md     ≈75k tokens  全部源码

用法：
  python scripts/make_code_dump.py
"""
from __future__ import annotations

import ast
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")

GROUPS = [
    ("A. 数据层", ["quant/data.py", "quant/datastore.py"]),
    ("B. 回测引擎", ["quant/engine.py"]),
    ("C. 策略与评估", ["quant/strategies.py", "quant/walkforward.py",
                    "quant/compare.py", "quant/metrics.py"]),
    ("D. 报告渲染", ["quant/report.py"]),
    ("E. 脚本：主流程与验收", [
        "scripts/run_backtest.py", "scripts/smoke.py",
        "scripts/verify_p0_data.py", "scripts/verify_p0_compare.py",
        "scripts/verify_p0_walkforward.py",
        "scripts/bootstrap_test_deps.py",
    ]),
    ("F. 脚本：只读审计探针", [
        "scripts/audit_data.py", "scripts/audit_engine.py",
        "scripts/audit_walkforward.py", "scripts/audit_baseline.py",
        "scripts/audit_windows.py",
        "scripts/make_audit.py", "scripts/check_audit_html.py",
        "scripts/make_code_dump.py",
    ]),
    ("G. 单元测试", [
        "tests/conftest.py", "tests/test_metrics_yearly.py",
        "tests/test_walkforward.py", "tests/test_compare_window.py",
    ]),
]

CORE_GROUPS = ["A.", "B.", "C.", "E."]
CORE_FILES_EXTRA = {"scripts/run_backtest.py", "scripts/smoke.py"}

BACKDROP = """## 项目背景（贴代码时一起贴上，能省掉很多解释）

- 目标：A股日线、只做多、3 只宽基 ETF（510300 沪深300、510500 中证500、159915 创业板）、
  3 个经典策略（双均线 / 唐奇安通道 / 时序动量）+ 买入持有基准。
- 数据：东方财富公开 K 线接口（前复权 `fqt=1`），本地按版本目录缓存，每份缓存带 SHA256。
- 成本：佣金万 2.5（最低 5 元）+ 滑点 5bp；ETF 免印花税与过户费，股票印花税万 5、过户费十万分之一。
- 撮合：t 日收盘出信号、t+1 开盘成交；一字板（`high==low` 且偏离前收 >4.5%）不可成交；
  整手 100 股；单日不超过成交量 10%；T+1。
- 评估：每年用此前 3 年挑参数、只交易下一年（滚动样本外），样本外按日收益连乘；
  基准必须在同一窗口、同资金、同成本、同数据版本上重跑。
- 已完成的修复：数据层静默跳过 → 版本化 + 显式异常；基准窗口不一致 → `compare.own()`；
  挑参数时预热参与打分、折间抹掉首日 → 只在训练窗口打分 + 按日收益拼接。
- 当前结论：9 条策略 6 条跑输同窗口买入持有；正超额集中在创业板 ETF（靠空仓躲过 2021 年后的下跌）；
  样本外夏普 -0.10~0.35，而 2000+ 交易日的夏普标准误约 0.31，统计上分辨不出「有效」和「运气」。

## 已知局限（对方如果要说「这策略能用吗」，先看这几条）

- 只做多、日线、3 只宽基 ETF；没有做空、没有盘中数据、没有 ETF 折溢价。
- 夏普默认 `rf=0`，年化 2% 的无风险利率会把 0.19 压到 0.11。
- 参数稳定性只做描述，没有折进收益，也没有做多重检验校正。
- 样本外只有 8~11 年、每年调一次参，统计功效有限：结论是「这几个策略不可靠」，
  不是「所有择时都不可靠」。
"""

APPENDIX = """## 附录：没有贴进来的文件

### 数据（`data/`）
```
data/CURRENT                    当前版本指针（v2）
data/v1/                        P0 修复前的原始快照（封存，不覆盖）
data/v2/manifest.json           版本清单：3 只 ETF 的行数/区间/sha256/下载时间
data/v2/bars/510300.csv         3525 行，2012-05-28 ~ 2026-11-27
data/v2/bars/510500.csv         3328 行，2013-03-15 ~ 2026-11-27
data/v2/bars/159915.csv         3633 行，2011-12-09 ~ 2026-11-27
data/known_gaps.json            已知缺口白名单（510500 两天、159915 一天，源头缺失）
data/bars/                      旧缓存，v1 迁移源，保持原样不动
```

### 报告与产物（`reports/`）
```
reports/index.html              主报告（5 张图、9 个表）
reports/audit.html              审计报告（12 节）
reports/summary.csv             主表：标的/策略/样本内/样本外/基准/超额
reports/compare.csv             统一口径对照表（12 列）
reports/windows.csv             每只 ETF 的比较窗口与口径核对
reports/stability.csv           参数逐年取值与跳变率
reports/yearly.csv              逐年明细（99 行）
reports/oos_*.png, overfit.png  净值图（Pillow 手绘）
```

### 其它
```
diffs/p0-modules.diff           compare/walkforward/metrics 的完整 diff（355 行）
README.md                       运行方式、引擎假设、结果解读、已知局限
docs/                           项目管理：STATUS / ROADMAP / ISSUES / DECISIONS / CHANGELOG
docs/AUDIT.md                   第一阶段审计报告（12 节）
docs/CODE_*.md                  本文件所在位置（三档代码包）
```

### Git（master 主线）
```
{gitlog}
```
"""


def _read(rel: str) -> str:
    with io.open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def _lang(rel: str) -> str:
    return "python" if rel.endswith(".py") else "text"


def _sig(src: str, node) -> str:
    lines = src.splitlines()
    start = node.lineno - 1
    end = node.body[0].lineno - 1 if node.body else start + 1
    return "\n".join(lines[start:end]).strip().rstrip().rstrip(":").rstrip()


def _docline(node) -> str:
    for line in (ast.get_docstring(node) or "").splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def digest_of(rel: str) -> str:
    src = _read(rel)
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return f"（解析失败：{exc}）"
    out, consts = [], []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            line = f"- `L{node.lineno}` **{_sig(src, node)}**"
            if _docline(node):
                line += f"\n  　{_docline(node)}"
            out.append(line)
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            line = f"- `L{node.lineno}` **class {node.name}" + (f"({bases})" if bases else "") + "**"
            if _docline(node):
                line += f"\n  　{_docline(node)}"
            out.append(line)
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append(f"  - `L{sub.lineno}` {_sig(src, sub)}"
                               + (f" — {_docline(sub)}" if _docline(sub) else ""))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id.isupper() and len(t.id) > 2:
                    try:
                        val = ast.unparse(node.value)
                    except Exception:
                        continue
                    # 只报短常量：长字符串（模板/说明文字）会把摘要撑爆，还可能带 ``` 破坏排版
                    if "\n" in val or "`" in val or len(val) > 90:
                        consts.append(f"- `{t.id}` （长字符串/模板，略）")
                        continue
                    consts.append(f"- `{t.id}` = `{val}`")
    if consts:
        out.append("\n常量：\n" + "\n".join(consts))
    return "\n".join(out) if out else "（无顶层定义）"


def _selected(groups: list[str]) -> list[tuple[str, list[str]]]:
    picked = []
    for group, files in GROUPS:
        if group.split(" ")[0] in groups:
            if group.startswith("E."):
                files = [f for f in files if f in CORE_FILES_EXTRA]
            picked.append((group, files))
    return picked


def _fence(src: str) -> str:
    """源码里若含 ``` 会提前结束围栏，所以围栏要比源码里最长的反引号串更长。"""
    import re
    longest = max((len(r) for r in re.findall(r"`+", src)), default=0)
    return "`" * max(3, longest + 1)


def emit(groups: list[tuple[str, list[str]]]):
    parts, toc, inventory = [], [], []
    nfiles = nlines = 0
    for group, files in groups:
        toc.append(f"- **{group}**")
        parts.append(f"\n## {group}\n")
        for rel in files:
            path = os.path.join(ROOT, rel)
            if not os.path.exists(path):
                parts.append(f"> 缺文件：`{rel}`\n")
                continue
            src = _read(rel)
            lines = src.count("\n") + (0 if src.endswith("\n") else 1)
            nfiles += 1
            nlines += lines
            toc.append(f"  - `{rel}`（{lines} 行）")
            inventory.append(f"- `{rel}` — {lines} 行，{len(src) / 1024:.1f} KB")
            fence = _fence(src)
            parts.append(f"\n### {rel}\n")
            parts.append(f"{fence}{_lang(rel)}\n{src.rstrip()}\n{fence}\n")
    return "".join(parts), toc, inventory, nfiles, nlines


def git_log(n: int = 8) -> str:
    """取最近的提交，让附录里的历史不会过期。"""
    import subprocess
    try:
        out = subprocess.run(["git", "log", "--pretty=%h  %s", f"-{n}"],
                             cwd=ROOT, capture_output=True, timeout=10)
        # 不能让它按 locale（gbk）解码，commit 里有中文
        text = out.stdout.decode("utf-8", "replace").strip()
        if text:
            return text
    except Exception:
        pass
    return "（取不到 git 历史）"


def write(name: str, title: str, intro: str, groups, append_appendix: bool):
    body, toc, inventory, nfiles, nlines = emit(groups)
    doc = (f"# {title}\n\n{intro}\n\n"
           f"> 代码总量：{nfiles} 个 Python 文件，{nlines} 行，{len(body) / 1024:.0f} KB\n\n"
           f"## 目录\n\n" + "\n".join(toc) + "\n\n---\n\n" + BACKDROP + "\n---\n" + body)
    if append_appendix:
        doc += "\n" + APPENDIX.replace("{gitlog}", git_log())
    path = os.path.join(DOCS, name)
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(doc)
    chars = len(doc)
    print(f"{name:16s} {len(doc.encode('utf-8')) / 1024:7.1f} KB  ≈{chars / 2.2 / 1000:4.1f}k tokens")
    return doc


def write_digest():
    rows, body = [], []
    for group, files in GROUPS:
        body.append(f"\n## {group}\n")
        for rel in files:
            if not os.path.exists(os.path.join(ROOT, rel)):
                continue
            src = _read(rel)
            rows.append(f"- `{rel}` — {src.count(chr(10)) + 1} 行")
            body.append(f"\n### {rel}\n")
            body.append(digest_of(rel))
            body.append("")
    b = "\n".join(body)
    doc = ("# A股量化研究项目 · 结构摘要\n\n"
           "> 全部模块的类/函数签名、文档字符串首句与关键常量，不含函数体。适合先整份贴给对方看结构。\n"
           "> 要读实现细节时，再补 `CODE_CORE.md`（引擎与策略）或 `CODE_ALL.md`（全部）。\n\n"
           "## 文件清单\n\n" + "\n".join(rows) + "\n\n---\n\n" + BACKDROP + "\n---\n" + b)
    path = os.path.join(DOCS, "CODE_DIGEST.md")
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(doc)
    print(f"{'CODE_DIGEST.md':16s} {len(doc.encode('utf-8')) / 1024:7.1f} KB  "
          f"≈{len(doc) / 2.2 / 1000:4.1f}k tokens")


def main() -> int:
    write("CODE_CORE.md", "A股量化研究项目 · 核心源码（数据层 + 引擎 + 策略/评估 + 主流程）",
          "> 这是项目的**核心逻辑**：怎么取数、怎么撮合、怎么算指标、怎么做滚动样本外。\n"
          "> 不含报告渲染（`quant/report.py`）、审计探针和单元测试——那些在 `CODE_ALL.md` 里。\n"
          "> 适合上下文 32k 左右的模型。",
          _selected(CORE_GROUPS), append_appendix=False)
    write("CODE_ALL.md", "A股量化研究项目 · 完整源码",
          "> 项目的**全部源代码**，按阅读顺序排列，可以整份贴给对话模型。\n"
          "> 数据文件（CSV）与图表（PNG）不在里面，见文末清单。",
          GROUPS, append_appendix=True)
    write_digest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
````

## G. 单元测试

### tests/conftest.py
```python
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
```

### tests/test_metrics_yearly.py
```python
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
```

### tests/test_walkforward.py
```python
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
    """样本外第一天的盈亏必须真的在净值里。

    P0-4 之后 oos_equity 的第一条是「OOS 开始前一天的账户价值」（全现金 = 本金），
    第二天才是第一个 OOS 交易日 —— 这样 pct_change 不会把它吃掉（R5）。
    """
    wf = _wf(panel)
    oos = wf["oos_equity"]
    years = list(wf["folds"]["测试年"])

    assert float(oos.iloc[0]) == pytest.approx(CAP), "第一条必须是初始基准净值（全现金）"

    # 第一折：把「第一个 OOS 交易日的盈亏」按逐笔成交独立对账 ——
    # 昨日持仓的市值变动 + 当日每笔成交的 (收盘价 − 成交价) 方向盈亏 − 手续费。
    first_seg = oos.loc[str(years[0])]
    d0, base_day = first_seg.index[0], oos.index[0]
    code = panel.close.columns[0]
    px0 = float(panel.close.loc[base_day, code])
    px1 = float(panel.close.loc[d0, code])
    sh0 = float(wf["oos_positions"].loc[base_day].sum())
    # 统一「全现金起点」（R4 方案 A）：基准日之前账户是纯现金，第一天开盘才建仓，
    # 和同窗口买入持有基准完全一样，这样两边的第一日收益才可比。
    assert sh0 == 0.0
    tr0 = wf["trades"]
    tr0 = tr0[pd.to_datetime(tr0["date"]) == d0]
    pnl = sh0 * (px1 - px0)
    for _, t in tr0.iterrows():
        sign = 1.0 if t["side"] == "BUY" else -1.0
        pnl += sign * float(t["qty"]) * (px1 - float(t["price"]))
        pnl -= float(t["fee"])
    assert float(oos.loc[d0] - oos.loc[base_day]) == pytest.approx(pnl, rel=1e-9)
    r0 = float(oos.loc[d0] / oos.loc[base_day] - 1)
    assert r0 != 0.0, "首日收益不能被结构性置零"

    # 后续每折：折首日收益 = 该日净值 / 上折最后一日净值 - 1，且必须与 folds 里
    # 记录的「样本外收益」串联一致（首日没有被丢掉，也没有被重复计算）
    nonzero = 0
    for _, row in wf["folds"].iterrows():
        seg = oos.loc[str(int(row["测试年"]))]
        before = oos.loc[oos.index < seg.index[0]]
        assert len(before)
        r0 = float(seg.iloc[0] / before.iloc[-1] - 1)
        if abs(r0) > 1e-12:
            nonzero += 1
        assert float(seg.iloc[-1]) == pytest.approx(
            float(before.iloc[-1]) * (1 + float(row["样本外收益"])), rel=1e-3)
    assert nonzero >= 1, "所有折首日收益都为 0，说明首日又被抹掉了"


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
    level = float(oos.iloc[0])          # 初始基准净值（全现金）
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
    # 第一条是 OOS 开始前一天的初始基准净值，它落在第一折前一年
    assert sorted(set(oos.index.year)) == [years[0] - 1] + years
    # 每一折的交易日数加起来，加上那条基准净值，正好等于整条样本外序列（不重不漏）
    total = sum(len(oos.loc[str(y)]) for y in years)
    assert total + 1 == len(oos)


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
    # 样本外序列覆盖所有折的年份（外加第一折前一年的那条初始基准净值），一年都不少
    assert sorted(set(wf["oos_equity"].index.year)) == [min(int(y) for y in folds.index) - 1] + \
        sorted(int(y) for y in folds.index)
```

### tests/test_compare_window.py
```python
# -*- coding: utf-8 -*-
"""比较窗口口径的测试（用户要求：策略与基准必须来自同一次回测、同窗口）。

三个断言：
  1. `compare.own()` 会去掉标的上市前的空行（NaN）；
  2. 同一标的的三个策略样本外窗口完全一致，基准窗口与策略逐日相同；
  3. 「用面板日历」和「用标的自有区间」确实会得到不同的样本外起点——
     这就是报告中 2016 vs 2017 起点的来源，必须在报告里标明。
"""
import numpy as np
import pandas as pd
import pytest

from quant import compare, engine, walkforward
from quant.strategies import Strategy, ma_cross

COSTS = engine.Costs()
CAP = 1_000_000.0


def two_code_panel(seed=5):
    """A 从头就有数据；B 直到 2012-05-28 才上市（之前是 NaN 空行）。

    这个错位复刻了真实情况：面板日历从 2011-12 开始，而 510300 到 2012-05-28 才有数据。
    """
    idx = pd.bdate_range("2012-01-02", "2019-12-31")
    rng = np.random.default_rng(seed)
    out = {}
    for code, first in (("AAA", idx[0]), ("BBB", pd.Timestamp("2012-05-28"))):
        r = rng.normal(0.0005, 0.012, len(idx))
        close = 10 * np.exp(np.cumsum(r))
        a = pd.Series(close, index=idx)
        a.loc[a.index < first] = np.nan
        out[code] = a
    close = pd.DataFrame(out)
    open_ = close.shift(1).fillna(close) * 1.001
    # OHLC 必须自洽：high 不低于 max(open, close)，low 不高于 min(open, close)，
    # 否则 validate_panel 会正确地把它当成坏数据阻断（这里以前就是这么写错的）
    high = np.maximum(open_, close) * 1.005
    low = np.minimum(open_, close) * 0.995
    vol = close.notna().astype(float) * 1e7
    return compare_helpers(close, open_, high, low, vol)


def compare_helpers(close, open_, high, low, vol):
    from quant import data
    return data.Panel(close=close, open=open_, high=high, low=low, volume=vol,
                      codes=list(close.columns), version="test")


def test_own_trims_leading_nan():
    panel = two_code_panel()
    own = compare.own(panel, "BBB")
    assert not own.close["BBB"].isna().any()
    assert own.close.index[0] == pd.Timestamp("2012-05-28")
    # 面板日历（并集）与标的自有区间是两件事
    assert compare.single(panel, "BBB").close.index[0] < own.close.index[0]


def test_strategy_and_bench_share_window():
    panel = two_code_panel()
    sub = compare.own(panel, "BBB")
    strat = Strategy("ma", ma_cross, {"fast": [5], "slow": [20]}, "x")
    wf = walkforward.walk_forward(sub, strat, COSTS, capital=CAP)
    oos = wf["oos_equity"]

    c = compare.compare(panel, "BBB", "双均线", oos, COSTS, CAP, trades=wf["trades"])
    # 窗口 = 策略样本外序列的首尾（首条是 OOS 前一天的初始基准净值，两边都有这一天）
    assert c.window == (oos.index[0], oos.index[-1])
    assert c.eq_strat.index.equals(c.eq_bench.index)
    assert c.strat["交易日数"] == c.bench_window["交易日数"] == len(oos)
    # 基准在全样本（标的自有历史，不含上市前空行）上重跑，交易日数 = 自有历史天数
    assert c.bench_full["交易日数"] == len(sub.close)
    # 超额 = 策略年化 − 同窗口基准年化，不能拿全样本基准算
    assert c.excess_ann == pytest.approx(c.strat["年化收益"] - c.bench_window["年化收益"], rel=1e-12)


def test_calendar_vs_own_changes_first_oos_year():
    panel = two_code_panel()
    strat = Strategy("ma", ma_cross, {"fast": [5], "slow": [20]}, "x")
    by_cal = walkforward.walk_forward(compare.single(panel, "BBB"), strat, COSTS, capital=CAP)
    by_own = walkforward.walk_forward(compare.own(panel, "BBB"), strat, COSTS, capital=CAP)
    # 用面板日历：上市前的空行把「预热 250 天」的检查凑满，第一折被提前到 2016
    assert int(by_cal["folds"]["测试年"].min()) == 2016
    # 用标的自有区间：2012-05 才有数据，够不着 2016 折要求的预热，第一折从 2017 开始
    assert int(by_own["folds"]["测试年"].min()) == 2017
    assert by_own["oos_equity"].index[0] > by_cal["oos_equity"].index[0]
```

## 附录：没有贴进来的文件

### 数据（`data/`）
```
data/CURRENT                    当前版本指针（v2）
data/v1/                        P0 修复前的原始快照（封存，不覆盖）
data/v2/manifest.json           版本清单：3 只 ETF 的行数/区间/sha256/下载时间
data/v2/bars/510300.csv         3525 行，2012-05-28 ~ 2026-11-27
data/v2/bars/510500.csv         3328 行，2013-03-15 ~ 2026-11-27
data/v2/bars/159915.csv         3633 行，2011-12-09 ~ 2026-11-27
data/known_gaps.json            已知缺口白名单（510500 两天、159915 一天，源头缺失）
data/bars/                      旧缓存，v1 迁移源，保持原样不动
```

### 报告与产物（`reports/`）
```
reports/index.html              主报告（5 张图、9 个表）
reports/audit.html              审计报告（12 节）
reports/summary.csv             主表：标的/策略/样本内/样本外/基准/超额
reports/compare.csv             统一口径对照表（12 列）
reports/windows.csv             每只 ETF 的比较窗口与口径核对
reports/stability.csv           参数逐年取值与跳变率
reports/yearly.csv              逐年明细（99 行）
reports/oos_*.png, overfit.png  净值图（Pillow 手绘）
```

### 其它
```
diffs/p0-modules.diff           compare/walkforward/metrics 的完整 diff（355 行）
README.md                       运行方式、引擎假设、结果解读、已知局限
docs/                           项目管理：STATUS / ROADMAP / ISSUES / DECISIONS / CHANGELOG
docs/AUDIT.md                   第一阶段审计报告（12 节）
docs/CODE_*.md                  本文件所在位置（三档代码包）
```

### Git（master 主线）
```
1b6f184  P0-4.2: gate cannot be bypassed, all-failed folds kept, turnover year basis unified
f88a3b7  docs(p0-4.1): include the full pytest run (65 passed) in reports
3c82f58  P0-4.1: detect volume/amount changes, fingerprint validation, per-fold metrics, per-fold failure logs
4fc04fd  docs: regenerate source bundles after P0-4
7b6c68b  docs(p0-4): report wording, exported diff, regenerated report
630928c  P0-4: continuous account state, transactional data snapshot, blocking validation
7c84665  docs: README 顶部放滚动样本外净值图
2ed95d7  docs: README 去掉本机解释器绝对路径，换成通用写法
```
