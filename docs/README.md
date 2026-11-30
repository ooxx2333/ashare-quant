# 文档与项目管理

代码、结论、决策都在同一个 git 仓库里——不是为了让仓库好看，而是因为**结论会变**：
半年前说「这个策略跑输」，今天可能因为修了一个基准口径就变成「打平」。能 diff、能回滚、能指出
「这个数字是哪次提交之后变的」，比记住结论重要。

| 文件 | 作用 | 什么时候看 |
|---|---|---|
| [STATUS.md](STATUS.md) | 当前状态一页纸：做到哪、数字多少、下一步 | 每次开工前 |
| [ROADMAP.md](ROADMAP.md) | 五阶段路线图，每阶段有验收标准 | 规划时 |
| [ISSUES.md](ISSUES.md) | 问题台账：严重 / 一般 / 优化，带状态与修复 commit | 改代码前 |
| [DECISIONS.md](DECISIONS.md) | 决策记录（ADR）：选了什么、为什么、代价是什么 | 想推翻某个设计时 |
| [CHANGELOG.md](CHANGELOG.md) | 按提交的变更史，与 `git log` 对齐 | 回溯「什么时候变的」 |
| [AUDIT.md](AUDIT.md) | 第一阶段审计报告（12 节，24 KB） | 想知道哪里不可信时 |
| [CODE_ALL.md](CODE_ALL.md) | 全部源码（≈79k tokens），贴给外部模型 | 搬去问别人时 |
| [CODE_CORE.md](CODE_CORE.md) | 核心源码（≈28k tokens） | 32k 上下文 |
| [CODE_DIGEST.md](CODE_DIGEST.md) | 函数签名摘要（≈8k tokens） | 免费版模型 |

## 工作约定

1. **主线是 `master`**，改动走 `fix/xxx`、`feat/xxx` 分支，验收通过再合并。
2. **一次提交只做一件事**，message 用「范围: 做了什么」；提交信息里不写「优化」「调整」这种没有信息量的词。
3. **数字必须能复现**：报告里的每个数都要指向一个脚本 + 一个数据版本（`data/vN`）。说不出来源的数字不许进报告。
4. **审计发现的问题进台账**，不擅自扩大修改范围；要扩大，先在 ISSUES.md 里加一条并说明理由。
5. **每个阶段结束更新 STATUS.md 和 CHANGELOG.md**，让「当时怎么想的」有据可查。
6. **GitHub 优先**（见 ADR-014）：每轮结束必须 commit + 推功能分支，聊天里说的话 GitHub 上看不到就不算交付。

## 一轮工作的标准动作

```
# 1. 在功能分支上干活（不要动 master）
git checkout -b fix/xxxx        # 或 git checkout fix/xxxx

# 2. 测试真的跑过（没跑就不许说通过）
$env:PYTHONPATH="<proj>\.pystdeps"
python -m pytest -q tests -p no:cacheprovider

# 3. 提交（代码 + 测试 + 报告 + 必要文档，一起进）
git add -A && git commit -F .tmp_commit_msg.txt && rm .tmp_commit_msg.txt

# 4. 推到功能分支（沙箱里要带 askpass/openssl/proxy 三件套，见 ADR-014）
git push origin fix/xxxx

# 5. 交付时给三样东西：分支链接、commit hash、完整 diff
```

审查以**远端 commit** 为基准，不以聊天里的描述为基准。


## 版本与产物

- 远端仓库：`https://github.com/ooxx2333/ashare-quant`（私有），主线 `master`。
- 代码版本：`quant/`（引擎与评估）、`scripts/`（主流程与验收）、`tests/`（单元测试）。
- 数据版本：`data/v1`（审计前原始快照，封存）、`data/v2`（当前）；`data/CURRENT` 是指针。
- 报告：`reports/index.html`（主报告）、`reports/audit.html`（审计）、若干 CSV。
- 代码包：本目录下三个 `CODE_*.md`，由 `scripts/make_code_dump.py` 生成，改完代码要重跑。
