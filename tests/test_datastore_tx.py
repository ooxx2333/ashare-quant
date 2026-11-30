# -*- coding: utf-8 -*-
"""R2：多标的数据加载必须是事务式快照（不许新旧版本混用）。"""
import os

import numpy as np
import pandas as pd
import pytest

from conftest import _frame

DATES = pd.bdate_range("2021-01-04", "2021-06-30")
BASE = {"000001": 10.0, "000002": 20.0}


def seed_legacy(ds):
    for code, base in BASE.items():
        _frame(DATES, base=base).to_csv(
            os.path.join(ds.LEGACY_BAR_DIR, f"{code}.csv"),
            encoding="utf-8", float_format="%.6f", lineterminator="\n")


def install_download(monkeypatch, ds, changed=()):
    def dl(code, beg, end, fqt=1, sid=None):
        base = BASE[code] + (1.0 if code in changed else 0.0)
        return _frame(DATES, base=base)
    monkeypatch.setattr(ds, "_download", dl)


def test_load_panel_version_upgrade_reloads_all_symbols(store, monkeypatch):
    ds = store
    seed_legacy(ds)
    assert ds.current_version() == "v2"
    install_download(monkeypatch, ds, changed={"000001"})

    panel = ds.load_panel(["000001", "000002"], beg="20210101", end="20210630", refresh=True)

    v_now = ds.current_version()
    assert v_now == "v3", f"000001 历史价格被改写应当开新版本，实际 {v_now}"
    assert panel.version == v_now, "Panel 必须整体标成新版本"
    for code in ("000001", "000002"):
        want = ds.load_frame(v_now, code)["close"]
        got = panel.close[code].dropna()
        pd.testing.assert_series_equal(got, want, check_names=False)


def test_panel_version_matches_all_frames(store, monkeypatch):
    ds = store
    seed_legacy(ds)
    install_download(monkeypatch, ds, changed=())
    panel = ds.load_panel(["000001", "000002"], beg="20210101", end="20210630", refresh=True)
    v = panel.version
    for code in panel.codes:
        assert ds.read_meta(v, code)["version"] == v
        assert ds.read_manifest(v)["codes"][code]["version"] == v


def test_sealed_version_rejects_write(store):
    ds = store
    seed_legacy(ds)
    ds.current_version()          # 触发 bootstrap：v1 sealed
    assert ds.read_manifest("v1")["sealed"] is True
    with pytest.raises(ds.DataIntegrityError):
        ds._write_version_frame("v1", "000001", _frame(DATES, base=99.0),
                                "20210101", "20210630")
    # 显式请求历史（已封存）版本并发起下载，必须报错而不是悄悄写进旧版本
    with pytest.raises(ds.DataIntegrityError):
        ds.fetch_bars("000001", beg="20210101", end="20210630",
                      version="v1", refresh=True)


def test_manifest_metadata_frame_version_consistency(store, monkeypatch):
    ds = store
    seed_legacy(ds)
    install_download(monkeypatch, ds, changed={"000001"})
    panel = ds.load_panel(["000001", "000002"], beg="20210101", end="20210630", refresh=True)
    v = panel.version
    m = ds.read_manifest(v)
    assert m["version"] == v
    for code in panel.codes:
        meta = ds.read_meta(v, code)
        assert meta["version"] == v
        assert meta["rows"] == len(ds.load_frame(v, code))
        assert ds._sha256_file(ds.csv_path(v, code)) == meta["sha256"]
