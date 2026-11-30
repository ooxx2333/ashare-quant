# -*- coding: utf-8 -*-
"""P0-4.1 / R2：历史数据比较必须覆盖 volume 与 amount，manifest 必须能自证。

这些测试都走真实的「下载 -> 合并 -> 版本管理 -> 落盘」流程，不单测字段比较函数：
改历史成交量如果被当成「同一条数据」，回测的成交量参与率就会变，结果便不可复现。
"""
import os

import numpy as np
import pandas as pd
import pytest

DATES = pd.bdate_range("2021-01-04", "2021-06-30")
LONG = pd.bdate_range("2021-01-04", "2021-09-30")


def full_frame(dates=LONG, base=10.0, step=0.1, volume=1000.0):
    """按日期顺序生成一份自洽的 OHLCV+amount；同一日期在不同切片里取值相同。"""
    idx = pd.DatetimeIndex(dates)
    px = base + np.arange(len(idx)) * step
    return pd.DataFrame({
        "open": px, "high": px + 0.05, "low": px - 0.05, "close": px + 0.02,
        "volume": np.full(len(idx), float(volume)),
        "amount": px * float(volume) * 100.0,
    }, index=idx)


def seed_legacy(ds, frame=None):
    f = full_frame().loc[DATES] if frame is None else frame
    for code in ("000001", "000002"):
        g = f.copy()
        g.to_csv(os.path.join(ds.LEGACY_BAR_DIR, f"{code}.csv"),
                 encoding="utf-8", float_format="%.6f", lineterminator="\n")
    ds.current_version()          # 触发 bootstrap：旧数据冻结成 v1，可写的是 v2


def install(monkeypatch, ds, frame_fn):
    def dl(code, beg, end, fqt=1, sid=None):
        return frame_fn(code)
    monkeypatch.setattr(ds, "_download", dl)


def load(ds):
    return ds.load_panel(["000001", "000002"], beg="20210101", end="20210630",
                         refresh=True)


def test_volume_change_triggers_new_version(store, monkeypatch):
    """只改历史成交量、OHLC 完全不动，也必须开新版本。"""
    ds = store
    seed_legacy(ds)
    assert ds.current_version() == "v2"
    before_bytes = open(ds.csv_path("v2", "000001"), "rb").read()
    before_sha = ds._sha256_file(ds.csv_path("v2", "000001"))

    def frame(_code):
        f = full_frame().loc[DATES].copy()
        f.loc[f.index[10:13], "volume"] += 500.0
        return f
    install(monkeypatch, ds, frame)

    panel = load(ds)

    assert ds.current_version() == "v3", "历史成交量被改写必须开新版本"
    assert panel.version == "v3"
    assert ds.load_frame("v3", "000001")["volume"].iloc[10] == 1500.0
    # 旧版本一个字节都不能动
    assert open(ds.csv_path("v2", "000001"), "rb").read() == before_bytes
    assert ds._sha256_file(ds.csv_path("v2", "000001")) == before_sha


def test_amount_change_triggers_new_version(store, monkeypatch):
    """只改成交额（volume 与 OHLC 不动）同样要开新版本。"""
    ds = store
    seed_legacy(ds)
    before = open(ds.csv_path("v2", "000002"), "rb").read()

    def frame(_code):
        f = full_frame().loc[DATES].copy()
        f.loc[f.index[3:6], "amount"] *= 1.5
        return f
    install(monkeypatch, ds, frame)

    panel = load(ds)
    assert ds.current_version() == "v3"
    assert panel.version == "v3"
    assert open(ds.csv_path("v2", "000002"), "rb").read() == before


def test_ohlc_change_still_triggers_new_version(store, monkeypatch):
    """价格改动原来就会触发，这条是回归保护（不能被新逻辑弄坏）。"""
    ds = store
    seed_legacy(ds)

    def frame(_code):
        f = full_frame().loc[DATES].copy()
        for c in ("open", "high", "low", "close"):
            f.loc[f.index[0], c] += 0.5        # 整根 K 线上移，保持自洽
        return f
    install(monkeypatch, ds, frame)

    panel = load(ds)
    assert ds.current_version() == "v3"
    assert panel.version == "v3"


def test_append_new_dates_does_not_trigger_false_rewrite(store, monkeypatch):
    """只是多了新的交易日（历史值不变）不该被当成历史改写。"""
    ds = store
    seed_legacy(ds)
    install(monkeypatch, ds, lambda _code: full_frame())   # 覆盖到 9-30

    panel = load(ds)
    assert ds.current_version() == "v2", "纯追加不应开新版本"
    assert panel.version == "v2"
    got = ds.load_frame("v2", "000001")
    assert got.index.max() == LONG[-1]
    pd.testing.assert_frame_equal(got.loc[DATES], full_frame().loc[DATES],
                                  check_freq=False)


def test_old_version_immutable_after_upgrade(store, monkeypatch):
    """升级后：v2 封存、文件与 sha 不变、v3 接管 CURRENT。"""
    ds = store
    seed_legacy(ds)
    v2_files = {c: open(ds.csv_path("v2", c), "rb").read() for c in ("000001", "000002")}
    v2_meta = {c: ds.read_meta("v2", c) for c in ("000001", "000002")}

    def frame(_code):
        f = full_frame().loc[DATES].copy()
        f.loc[f.index[20], "volume"] *= 2
        return f
    install(monkeypatch, ds, frame)
    load(ds)

    assert ds.current_version() == "v3"
    assert ds.read_manifest("v2")["sealed"] is True
    for c in ("000001", "000002"):
        assert open(ds.csv_path("v2", c), "rb").read() == v2_files[c]
        assert ds.read_meta("v2", c)["sha256"] == v2_meta[c]["sha256"]
    with pytest.raises(ds.DataIntegrityError):
        ds._write_version_frame("v2", "000001", full_frame().loc[DATES], "20210101", "20210630")


def test_manifest_frame_metadata_consistency(store, monkeypatch):
    """manifest / metadata / 实际文件 / sha256 / 行数必须互相能对上；对不上要阻断。"""
    ds = store
    seed_legacy(ds)
    install(monkeypatch, ds, lambda _code: full_frame().loc[DATES])
    panel = load(ds)
    v = panel.version

    m = ds.read_manifest(v)
    assert m["version"] == v
    for code in panel.codes:
        meta = ds.read_meta(v, code)
        frame = ds.load_frame(v, code)
        entry = m["codes"][code]
        assert entry["rows"] == meta["rows"] == len(frame)
        assert entry["sha256"] == meta["sha256"] == ds._sha256_file(ds.csv_path(v, code))
        assert entry["version"] == meta["version"] == v

    # manifest 与实际文件不一致 -> 正式回测入口必须阻断
    bad = ds.read_manifest(v)
    bad["codes"]["000001"]["rows"] = int(bad["codes"]["000001"]["rows"]) + 1
    ds.write_manifest(v, bad)
    with pytest.raises(ds.DataIntegrityError):
        ds.validate_panel(panel, raise_on_blocking=True)
