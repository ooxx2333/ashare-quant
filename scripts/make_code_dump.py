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
