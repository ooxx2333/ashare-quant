# CHANGELOG

按提交记录，与 `git log` 对齐。时间均为本地时区（Asia/Shanghai）。
每条都写「为什么」而不只是「改了什么」——半年后回来看，动机比 diff 重要。

## 2026-12-06

### （研究基准 v1）封存
- **为什么封存**：用户逐项复核 `dc74e30` 后给出「执行逻辑与冻结协议一致、核心判定无明显错误、
  倾向通过并建议封存」。封存的意义不是「结论正确」，而是**把规则与结果钉死**——不再改阈值、
  不再复用这段样本、不把三个 B 级「优化」成 A 级。
- **新增 `research/V1-SEAL.md`**：审查结论、冻结对象与 SHA256（协议 / CSV / HTML / RESULTS）、
  五条冻结规则、三条证据边界（复现与测试证据来自执行方、历史样本非完全未触碰）、解封条件。
- **新增 `research/NEXT-PHASE-DESIGN.md`（提案，未授权）**：把下一阶段的问题重新表述为
  「证据积累速度」而不是「策略数量」——`n_eff ≈ k/(1+(k−1)ρ)`，三只 ETF 相关性 0.806，
  横截面扩标的几乎无增益；建议 A 前瞻纸面跟踪 + B 组序贯检验 + C 最小经济意义 δ 三态判定，
  D 低相关资产族暂缓。留三个待用户拍板的问题（δ 取值、跟踪范围、是否序贯）。
- `docs/ROADMAP.md` P1 → ✅ 已封存（标签 `v1-sealed`），新增 P1-N 行；`docs/STATUS.md` 补审查结论与证据边界。
- **未合并 master**：审查通过不构成合并授权。

### （研究基准 v1）27 格实验执行
- **为什么现在才跑**：协议 v1 到 v1.2.1 经过四轮审查（单侧 MDE、bootstrap 降级、10bp 口径、
  Holm 个体阶梯、渐近正态 p 值），把「研究问题、检验、成本假设、判定规则」全部冻结之后，
  才开始产生第一个正式结果——先定尺子再量东西，而不是量完再挑尺子。
- **新增 `scripts/baseline_v1.py`（纯统计层）与 `scripts/run_baseline_v1.py`（执行层）**：
  月度算术主动收益、Bartlett HAC（L = floor(4·(n/100)^(2/9))）、单侧 p = 1−Φ(t_HAC)、
  完整 Holm 阶梯、IID 与 HAC 两套 MDE、bootstrap 年化算术区间（只做区间、不参与判定）、
  A/B/C 分级。**只读调用 `quant/`，未修改引擎、未扩网格、未加策略。**
- **冻结窗口的一个执行细节**：协议把样本端点冻在 2026-11-27，而本地 `v2` 快照在写作时已自然增长到
  2026-12-04。脚本显式把面板截断到冻结末端（`WINDOW_END`），否则 n 会多一个月、与冻结的 MDE 表对不上。
  同时把 `data/v2` 恢复成冻结快照，重跑后 `reports/baseline_v1.csv` 逐字节相同——可复现性有实证。
- **结果**：9 格 5bp 主档 Holm 校正后 **0 格被拒绝**，A 级 0 格、B 级 3 格（都是创业板三策略，
  10bp 方向为正）、C 级 6 格。HAC 实际 MDE 中位数 13.4%/年，远大于多数观测效应。
- `tests/test_baseline_v1.py` 17 项（Holm 评审反例、单侧 MDE、HAC 单侧 p、CAGR 方向、
  A/B/C 全分类、bootstrap 不参与定级、三份报告数字一致），全量测试 82 → 99 项。
- 报告里主动披露「符号背离」：创业板/双均线的 CAGR 差 +1.32% 但月度算术均值 −0.12%/月（t=−0.20），
  说明几何收益被波动拖累——按协议不能用 CAGR 差为正来算赢。

## 2026-11-30

### （P0-4.3）失败折的首日边界
- **R7 最后一段缝隙**：P0-4.2 让失败折留在 `plan` 里，但目标权重时间轴仍然 `continue`，
  于是上一折把旧权重一直写到 `sig_start = idx[i0-1]`（失败折首日的**前一个交易日**）。
  `engine` 用 `shift(1)`，T 日收盘的信号 T+1 开盘才成交——失败折第一个交易日开盘照样按旧参数
  建仓或持仓，等于「优化全失败」这一年开局还带着上一折的仓位。
- 修法只有一行：失败折分支先 `target.loc[sig_start, :] = 0.0` 再 `continue`。边界日收盘产生零目标，
  失败折首日开盘按 T+1 清仓；不清仓的强制动作一点没加，成交仍受 T+1、涨跌停、成交量、整手、费用约束，
  首日卖不掉（比如成交量 0.5 手）就会在后续交易日继续挂单；上一折在自己测试期内的历史成交不受影响。
- `tests/test_p043_boundary.py` 4 项，先红后绿（红色基线 2 failed / 2 passed）。测试特意覆盖
  「首日成交量只有 0.5 手卖不掉」和「失败折之后成功折恢复建仓且参数切换正常」。
- 生产数据上零影响：本轮 9 条策略没有失败折（`optimize_summary.csv` 全是 `optimized`），
  修复前后 `compare.csv` 数字完全一致——这正是「修的是漏洞不是结果」应有的样子。
- 测试从 78 项增到 82 项。

### （P0-4.2）门禁不可绕过、全失败折不消失、换手年化口径对齐
- **R3 校验失败仍开绿灯**：`validate_panel()` 先把 `_validation_done = True` 再抛异常，调用方
  catch 掉之后第二次 `engine.run()` 凭「done + 同一指纹」直接放行。→ 只有 `blocking == []`
  才写 `_validation_done/_validation_ok`；失败时显式置 False 并记 `_validation_failure`；
  `_ensure_valid()` 复用缓存必须同时满足「上次成功」且「指纹一致」。
- **R7 全失败折静默消失**：`_plan()` 里 `if params is None: continue` 让整整一年的失败在
  汇总里一笔勾销，而且上一折参数会顺着目标权重时间轴继续管这一年。→ 失败折照样进 `plan`，
  参数留空、该年目标权重为 0（全现金），`optimize_failures`/`optimize_summary`/折表都有记录，
  并新增 `optimization_mode`（`optimized` / `external_params` / `optimization_failed`）。
  外部指定参数时计数记 `None`（显示「—」），不再冒充「0 个失败」。
- **R8 换手年化多算一天**：`turnover_ratio()` 用 `len(equity)/252`，`perf()` 用 `len(r)/252`。
  → 统一成 `max(len(equity.dropna()) - 1, 0) / 252`；21 个交易日这种短序列以前会差 5%。
- 测试从 65 项增到 78 项，先红后绿（红色基线 12 failed / 1 passed）。

### （P0-4.1）数据变更检测、校验指纹、折级指标与逐折优化记录
- **R2 变更检测漏字段**：`_merge()` 只比 OHLC，历史 volume/amount 被源端修正不会开新版本；而引擎有
  成交量参与率上限，volume 一变成交股数就变。→ `HIST_FIELDS` 六字段逐字段比，价格绝对容差 1e-6、
  量额相对容差 1e-9；缺字段直接抛错；纯追加交易日不算改写。
- **R2 manifest 自证**：manifest ↔ sidecar ↔ 实际文件 ↔ sha256 ↔ 行数 互相核对；旧条目缺 `version`
  但文件一致时补写元数据（不阻断），真实不一致才阻断。
- **R3 校验可被绕过**：布尔缓存 `_validation_done` 在 DataFrame 被改后仍然放行。→ 改用 `panel_fingerprint()`
  数据指纹，指纹不一致就重新校验。
- **R5 折级指标丢首日**：总体 OOS 已补初始净值，但每折仍是 `seg/base`。→ `_fold_metrics(seg, base)`
  把「测试期前一日 = base」并入折序列，分折夏普/索提诺/回撤与总体口径一致。
- **R7 失败记录不完整**：逐折记录参数/异常类型/原因与参与-成功-失败-跳过计数，全样本与逐折分开，
  各折不覆盖；报告新增「逐折优化计数」表与 `reports/optimize_summary.csv`。
- 测试从 44 项增到 65 项，先红后绿（红色基线 19 failed / 2 passed）。

### （P0-4）P0-4: 连续账户状态机 / 事务式数据快照 / 数据完整性阻断 / 统一全现金起点
- **R1 折间状态不连续**：旧实现每折 `backtest(pan_te, ..., capital)` 从预热期重开账户，样本外首日继承的是
  「预热期用该折参数建好的仓位」——参数回溯到了过去。改成一条连续目标权重时间轴 + 一次 `engine.run`，
  现金/持仓/T+1 可卖/成本跨折继承；`reports/continuity.csv` 81 个边界断点 0。
- **R2 版本混用**：`load_panel` 途中某标的升版会让 Panel 混 v2/v3。改成事务式：每轮固定版本加载，
  混版就整体按 CURRENT 重来（最多 3 次），封存版本拒绝写入。
- **R3 校验不阻断**：`validate_panel()` 分 blocking/warnings，正式入口 `pipeline.load_checked_panel()` 强制校验。
- **R4/R5 口径**：统一「全现金 100 万起点」+ 索引相等断言 + OOS 前一条初始净值。基准年化因此从
  4.71%/1.91%/0.93% 变为 4.84%/2.04%/-0.24%（旧口径让基准总在窗口第二天建仓）。
- **R6/R7/R8**：成交量容量不足一手成交 0；优化失败记录并披露；年化用 `len(收益)/252`。
- 测试从 16 项增到 44 项，先红后绿（红色基线 18 failed / 7 passed / 3 errors）。

### `e4f5336` docs: 把源码导出成三档 Markdown，方便贴给外部模型
- 免费版对话模型吃不下附件和全文；按 8k / 28k / 79k tokens 三档导出（`CODE_DIGEST/CORE/ALL.md`）。
- 三份都自带「项目背景」与「已知局限」，单独贴也能被读懂。生成器 `scripts/make_code_dump.py`。

### `eb76dfe` P0 supplement: 自有窗口口径、保留整年空仓折、数据缓存稳定、pytest
- **窗口口径**：报告主表基准 4.19%、验收 4.71%、全样本 6.51% 三个数字互相矛盾。对账后确认都对，
  错的是没说窗口：`single()` 保留并集日历，上市前 NaN 空行把「预热 250 天」的检查凑满。
  → `compare.own()` 按标的自身有效区间裁剪。副作用：三只 ETF 窗口不同（2017/2018/2016 起），新增 `reports/windows.csv` 逐项核对。
- **整年空仓折**：`ret.std() == 0` 就 `continue`，510500 唐奇安 2018 年整年空仓被丢掉（2160→1917 天）。
  空仓是真实结果，不能当异常。
- **数据缓存**：`requested_beg` 未归一，每跑一次都重下、`downloaded_at` 每次变。修完 `data/v2` 保持字节不变。
- **测试**：项目内 `.pystdeps` 装 pytest 9.2.0（pip 被沙箱挡），新增 16 项单元测试。

### `df5495f` chore: `.gitattributes` 禁止换行符转换
- 本地 `core.autocrlf=true` 会把 checkout 的 CSV 改成 CRLF，导致 SHA256 与 manifest 不符、
  `verify=True` 直接抛 `DataIntegrityError`。设 `* -text`。

### `23fb7a5` P0: 数据层版本化 / 基准同窗口 / 滚动样本外修复
- S2 → `quant/datastore.py`：`data/v1..vN`、metadata、SHA256、区间自动补齐、显式异常、完整性检查。
  原有 `data/bars/` 冻结为 v1，复制出可写的 v2。510300 补齐到 3525 行（正好 150 个交易日）。
- S1 → `quant/compare.py`：同窗口/同资金/同成本/同数据版本/同有效交易日重跑基准。
- S3 → `quant/walkforward.py`：`optimize(eval_from/eval_to)` 只在训练窗口打分；折间按日收益连乘。
- 验收脚本 3 个，共 62 项。

## 2026-11-29

### `b47765a` docs: README 置顶「三处已知偏差」并指向 AUDIT.md
- 审计结论不能只躺在报告里，README 第一屏就要让人看见「哪些数字不可信」。

### `5283138` 第一阶段审计报告
- 4 个只读探针（`scripts/audit_data.py` / `audit_engine.py` / `audit_walkforward.py` / `audit_baseline.py`），
  产出 `AUDIT.md`（10 节）与 `reports/audit.html`。
- 结论：引擎无未来函数；数据层、基准口径、参数选择三处严重问题；统计功效不足是结构性限制。

### `bf64741` baseline: 审计前的原始版本
- 冻结起点。后续所有改动都能和它 diff。
