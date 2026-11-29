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
