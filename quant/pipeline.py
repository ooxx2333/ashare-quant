# -*- coding: utf-8 -*-
"""正式回测的唯一数据入口（P0-4 / R3）。

`load_panel` 只管把数据拼成面板；这里多做一步 `validate_panel`：
Blocking 问题直接抛 `PanelValidationError`，绝不让「看起来正常但数据是错的」面板
流进策略、更不允许生成报告。
"""
from __future__ import annotations

from .datastore import (DataError, DataFetchError, DataIntegrityError,  # noqa: F401
                        Panel, PanelValidationError, load_panel, validate_panel)


def load_checked_panel(codes, beg: str = "20100101", end: str = "20500101",
                       refresh: bool = False, version: str | None = None) -> Panel:
    """加载 + 校验。校验不过就抛异常，不做任何降级。"""
    panel = load_panel(codes, beg=beg, end=end, refresh=refresh, version=version)
    validate_panel(panel, raise_on_blocking=True)
    return panel
