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
