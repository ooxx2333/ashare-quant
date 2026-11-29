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


def _merge(old: pd.DataFrame | None, new: pd.DataFrame, code: str) -> tuple[pd.DataFrame, list]:
    """合并新旧数据，返回 (合并结果, 被改写的日期列表)。

    被改写 = 同一个交易日，新旧价格差超过 PRICE_TOL（前复权重算的典型信号）。
    """
    if old is None or not len(old):
        return new.sort_index(), []
    both = old.index.intersection(new.index)
    changed = []
    if len(both):
        a = old.loc[both, ["open", "high", "low", "close"]]
        b = new.loc[both, ["open", "high", "low", "close"]]
        diff = (a - b).abs() > PRICE_TOL
        if diff.to_numpy().any():
            changed = [str(d.date()) for d in both[diff.any(axis=1)]]
    merged = pd.concat([old, new])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged, changed


def fetch_bars(code: str, beg: str = "20100101", end: str = "20500101",
               fqt: int = 1, sid: str | None = None, refresh: bool = False,
               version: str | None = None, verify: bool = True) -> pd.DataFrame:
    """取日线，返回**该版本内该标的的全部**数据（不是只返回请求区间）。

    规则：
      - 缓存覆盖请求区间 -> 直接用（仍校验 sha）；
      - 缓存不覆盖 -> 下载「缓存∪请求」的并集并合并；
      - 合并时发现历史价格被改写（分红/拆分）-> 自动开新版本，旧版本保留；
      - 任何失败都抛 DataError 的子类，绝不返回残缺数据。
    """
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
        return have

    dl_beg = _compact(min(_norm_date(beg) or "", (meta or {}).get("data_beg", "")) or beg)
    dl_end = _compact(max(_norm_date(end) or "", (meta or {}).get("data_end", "")) or end)
    new = _download(code, dl_beg, dl_end, fqt=fqt, sid=sid)
    merged, changed = _merge(have, new, code)

    target = v
    if changed:
        # 历史价格被改写：绝不能就地覆盖，开新版本继承旧数据再写
        target = _new_version(v, f"前复权重算：{code} 有 {len(changed)} 个交易日价格变化")
        _seal(v)
        _set_current(target)
        have2 = load_frame(target, code, verify=False) if os.path.exists(csv_path(target, code)) else None
        merged, _ = _merge(have2, new, code)

    _write_version_frame(target, code, merged, beg, end,
                         note=f"改写 {len(changed)} 天" if changed else "")
    if target != v:
        return load_frame(target, code, verify=verify)
    return merged


def _write_version_frame(v: str, code: str, df: pd.DataFrame, beg: str, end: str, note: str = ""):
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


def load_panel(codes, beg: str = "20100101", end: str = "20500101",
               refresh: bool = False, version: str | None = None) -> Panel:
    """把多个标的拼成对齐面板。

    与旧实现的区别：**任何一个标的失败就抛异常**，不再打印「[跳过]」继续。
    """
    v = version or current_version()
    frames, metas, errors = {}, {}, []
    for c in codes:
        sid = None
        if isinstance(c, (tuple, list)):
            c, sid = c
        code = str(c).zfill(6)
        try:
            frames[code] = fetch_bars(code, beg=beg, end=end, sid=sid,
                                      refresh=refresh, version=v)
            metas[code] = read_meta(v, code)
        except DataError as exc:
            errors.append(f"{code}: {exc}")
    if errors:
        raise DataError("取数失败，拒绝用残缺数据继续：\n  " + "\n  ".join(errors))
    if not frames:
        raise DataError("一个标的都没取到")

    names = list(frames)
    out = {}
    for f in ("open", "high", "low", "close", "volume"):
        out[f] = pd.DataFrame({n: frames[n][f] for n in names}).sort_index()
    idx = out["close"].dropna(how="all").index
    panel = Panel(codes=names, version=v, meta=metas,
                  **{k: v_.reindex(idx) for k, v_ in out.items()})
    panel.issues = {c: check_frame(frames[c], c) for c in names}
    panel.issues.update({f"missing:{k}": val for k, val in _panel_missing(panel).items()})
    return panel
