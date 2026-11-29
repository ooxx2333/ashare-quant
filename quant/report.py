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
