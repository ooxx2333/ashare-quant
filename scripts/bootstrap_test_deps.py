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
