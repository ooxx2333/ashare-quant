# A股量化研究项目 · 核心源码（数据层 + 引擎 + 策略/评估 + 主流程）

> 这是项目的**核心逻辑**：怎么取数、怎么撮合、怎么算指标、怎么做滚动样本外。
> 不含报告渲染（`quant/report.py`）、审计探针和单元测试——那些在 `CODE_ALL.md` 里。
> 适合上下文 32k 左右的模型。

> 代码总量：9 个 Python 文件，2323 行，87 KB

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
- **E. 脚本：主流程与验收**
  - `scripts/run_backtest.py`（422 行）
  - `scripts/smoke.py`（36 行）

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
