# 问题台账

三级：**S**（严重，会让结论反向，必须先修）· **M**（一般，影响精度但不改结论）· **V**（优化项， backlog）。
每条都要写「证据」——说不清怎么发现的，就不算问题。完整描述见 [AUDIT.md](AUDIT.md)。

## S 级

| 编号 | 问题 | 证据 | 状态 | 修复 |
|---|---|---|---|---|
| S1 | 基准用全样本、策略只用样本外，窗口不一致 | 基准 6.51%（3525 天）vs 同窗口 4.71%（2404 天），差 1.80pp，方向对策略有利 | ✅ 已关闭 | `quant/compare.py`（`23fb7a5`），13 项验收 |
| S2 | 缓存命中无条件返回，510300 少 150 个交易日；单标的失败静默跳过 | 本地 3375 行 vs 直连 3525 行；`except: print("[跳过]")` 继续跑 | ✅ 已关闭 | `quant/datastore.py`（`23fb7a5`），29 项验收 |
| S3 | 挑参数时 560 天预热参与打分；折间抹掉每年首日收益 | 某折含预热 0.568 / 仅 3 年 0.960，最优参数 20/40 → 20/120；抹首日平均少算 0.51%/年、最大 1.69% | ✅ 已关闭 | `quant/walkforward.py` + `metrics.yearly`（`23fb7a5`），20 项验收 |

## P0 期间新发现（用户批准范围内一并修）

| 编号 | 问题 | 证据 | 状态 | 修复 |
|---|---|---|---|---|
| P0-A | 样本外起点被「面板日历」提前，用了标的还没行情的年份 | 510300 报告 2016 起、验收 2017 起；510500 同理（2016 vs 2018） | ✅ 已关闭 | `compare.own()`（`eb76dfe`），3 项测试 |
| P0-B | 整年空仓的折被静默丢弃 | 510500 唐奇安 2160 → 1917 天、159915 2648 → 2405 天，三策略窗口对不齐 | ✅ 已关闭 | `walk_forward` 只判样本数（`eb76dfe`），1 项测试 |
| P0-C | 数据层每次运行都重新下载 | `requested_beg="20100101"` 与 `"2010-01-01"` 字符串比较恒为真，`downloaded_at` 每次变、git 永远脏 | ✅ 已关闭 | `fetch_bars` 归一比较（`eb76dfe`） |

## P0-4 级（第二轮代码审查，阻塞项必修）

| 编号 | 问题 | 证据 | 状态 | 修复 |
|---|---|---|---|---|
| R1 | 折间账户状态不连续：每折从预热期重新开账户，样本外首日继承「预热期用该折参数建好的仓位」 | 旧 `walk_forward` 每折 `backtest(pan_te, ..., capital)`；买入持有首笔成交在 2012、首个样本外日在 2016 | ✅ 已关闭 | 连续账户状态机 + 一条目标权重时间轴（`fix/p0-4-backtest-integrity`），5 项测试；`continuity.csv` 81 边界断点 0 |
| R2 | 多标的数据版本可能混用：`load_panel` 固定 `v = current_version()`，途中升版则 Panel 混 v2/v3 | 探针复现 `panel.version=v2 / CURRENT=v3 / A: 10.0 vs 11.0` | ✅ 已关闭 | 事务式加载 + 混版整体重载（最多 3 次）+ 封存版本拒写，4 项测试 |
| R3 | 完整性检查只记录不阻断；`load_frame` 只验 SHA256 与行数 | 旧 `load_panel` 只写 `panel.issues`，坏 OHLC 也能生成报告 | ✅ 已关闭 | `validate_panel()` 分 blocking/warnings + `pipeline.load_checked_panel()` 强制校验，5 项测试 |
| R4 | 策略与基准起始账户状态不一致 | 策略 OOS 开始时可能已有持仓，基准从现金开始 | ✅ 已关闭 | 统一「全现金起点」+ 逐日索引相等断言（ADR-010），3 项测试 |
| R5 | OOS 首日收益在年度指标中可能遗漏 | OOS 序列第一条没有前置净值，`pct_change()` 丢掉首日 | ✅ 已关闭 | OOS 序列加「测试年前一天」初始基准净值，4 项测试 |
| R6 | 成交量容量不足一手时仍可能按整笔委托成交 | 卖出 `_floor_lot(...) or qty`；买入 `if room > 0` 不限制 | ✅ 已关闭 | `capacity_shares()` + 买卖同口径，5 项测试 |
| R7 | 参数优化吞异常 | `except Exception: continue` 让失败组合静默消失 | ✅ 已关闭 | 记录 `failures` + `strict` 模式 + 报告披露，2 项测试 |
| R8 | 年化用 `len(净值)/252`，收益间隔实际是 `len-1` | 253 个净值点被当成 253 个收益间隔 | ✅ 已关闭 | `years = len(r)/252`，边界测试 |

## P0-4.1 级（第三轮独立审查，同一分支补充修）

| 编号 | 问题 | 证据 | 状态 | 修复 |
|---|---|---|---|---|
| R2.1 | 变更检测只看 OHLC：历史 volume/amount 被源端修正不会开新版本，而引擎有成交量参与率上限 | `_merge()` 只比 `["open","high","low","close"]` | ✅ 已关闭 | `_changed_fields()` 覆盖 6 个字段（价格绝对容差 1e-6、量额相对容差 1e-9、NaN/缺失处理）；`tests/test_p041_data.py` 6 项 |
| R2.2 | manifest 不能自证：只有版本号，行数/SHA256/实际文件不互相印证 | 旧 `_check_manifest_consistency` 只比 `entry["version"]` | ✅ 已关闭 | 逐标的核对 manifest ↔ sidecar ↔ 实际文件 ↔ sha256 ↔ 行数；旧条目缺 `version` 但文件一致时补写（元数据修复），真实不一致阻断；`test_manifest_frame_metadata_consistency` |
| R3.1 | 校验结果用布尔缓存，校验后改 DataFrame 可绕过门禁 | `if getattr(panel,"_validation_done",False): return` | ✅ 已关闭 | `panel_fingerprint()`（索引+标的+五字段+NaN 掩码）比对，指纹变了重新校验；`tests/test_p041_validate.py` 4 项，其中改 high<low 后 `engine.run` 必须抛 |
| R5.1 | 每折指标仍丢首日收益（总体 OOS 已修，折级没修） | 折循环 `eq_fold = seg / base; metrics.perf(eq_fold)` | ✅ 已关闭 | `_fold_metrics(seg, base)` 把「测试期前一日 = base」并入折序列；`tests/test_p041_fold_metrics.py` 5 项手工短序列对账 |
| R7.1 | 失败记录不完整、且 `optimize_failures` 取全样本而非逐折 | 旧实现只有计数 | ✅ 已关闭 | 逐折记录 `fold_year/train_start/train_end/params/status/exception_type/exception_message`，汇总参与/成功/失败/跳过，全样本与逐折分离；`tests/test_p041_fold_optimize.py` 6 项；`reports/optimize_summary.csv` |

## P0-4.2 级（第四轮独立审查，同一分支补充修）

| 编号 | 问题 | 证据 | 状态 | 修复 |
|---|---|---|---|---|
| R3.2 | 校验失败仍留下「已通过」缓存，catch 掉异常后二次 `engine.run()` 直接放行 | `validate_panel()` 先写 `_validation_done=True` 再抛 `PanelValidationError`；`_ensure_valid()` 只看 done+指纹 | ✅ 已关闭 | 仅 `blocking == []` 才写 `_validation_done/_validation_ok`；失败置 False + `_validation_failure`；`_ensure_valid` 要求「上次成功」且「指纹一致」；`tests/test_p042_gate.py` 5 项（含捕获后重跑仍抛、`raise_on_blocking=False` 不开绿灯、校验后篡改重校验） |
| R7.2 | 全部参数组合失败的折被 `continue` 掉：不进失败汇总，且上一折参数会静默延续进这一年 | `_plan()` 里 `if params is None: continue` | ✅ 已关闭 | 失败折保留在 `plan`（参数空、该年目标权重 0）；`optimization_mode` 三态（`optimized`/`external_params`/`optimization_failed`）；外部参数计数记 `None`（显示「—」）不再冒充 0 失败；`tests/test_p042_failures.py` 5 项。证据边界：**已修复并通过针对性测试，但尚未被真实数据触发**（生产数据失败组合为 0） |
| R8.2 | 年化换手与年化收益口径不一致 | `turnover_ratio()` 用 `len(equity)/252`，`perf()` 用 `len(r)/252` | ✅ 已关闭 | 统一 `max(len(equity.dropna()) - 1, 0) / 252`；`tests/test_p042_turnover.py` 3 项（253 点=1 年、短序列与 CAGR 同口径、21 点不算多一天） |


## P0-4.3 级（第五轮独立审查，同一分支补充修）

| 编号 | 问题 | 证据 | 状态 | 修复 |
|---|---|---|---|---|
| R7.3 | 失败折虽然留在 `plan` 里，但目标权重时间轴仍 `continue`：上一折把旧权重写到 `sig_start = idx[i0-1]`（失败折首日前一交易日），`engine` 的 `shift(1)` 让失败折**第一个交易日开盘继续按旧参数建/持仓** | `walk_forward()` 目标循环里 `if p["params"] is None: continue` | ✅ 已关闭 | 失败折分支改为 `target.loc[sig_start, :] = 0.0` 后再 `continue`——边界日（失败折首日前一交易日）收盘即产生零目标，于是失败折首日开盘按 T+1 清仓；不强行清仓，成交仍受 T+1/涨跌停/成交量/整手/费用约束；上一折自身测试期内的历史成交不变。`tests/test_p043_boundary.py` 4 项（边界日仍持仓、首日有 SELL 且收盘零仓、首日成交量 0.5 手卖不掉则后续继续清仓、失败折之后成功折恢复建仓且参数切换正常）。证据边界：**已修复并通过针对性测试，但尚未被真实数据触发** |


## M 级（未修，不影响当前结论）

| 编号 | 问题 | 影响 | 计划 |
|---|---|---|---|
| M1 | 夏普默认 `rf=0` | 年化 2% 无风险利率会把 0.19 的夏普压到 0.11（高估约 0.08） | P1 加 `rf` 参数 |
| M2 | 一字板判定不分板块 | 主板 10% / 创业板科创板 20% / ST 5%，现在统一用「价格卡死 + 偏离 4.5%」近似 | P1 |
| M3 | 冲击成本线性 | 固定滑点 + 10% 成交量上限，对大资金偏乐观 | P1 做 5/10/20bp 三档敏感性 |
| M4 | 每日只估一次收盘价、不看盘中 | 停牌复牌、盘中触及涨跌停无法建模 | 暂不修（日线框架的限制） |
| M5 | ETF 折溢价未建模 | 溢价买入、折价卖出会有额外损益 | P3 模拟盘时再看 |
| M6 | 「年化换手」依赖调用方传 `trades` | 不传则显示「—」，容易误读成 0 | 已用 `verify` 约束；P1 改成必填 |
| M7 | 参数稳定性只做描述 | 没有折进收益，也没有做多重检验校正 | P1 参数热力图 |
| M8 | 9 条曲线事后挑最好 | 本身带选择偏差 | P2 用「预注册」流程，先写假设再看数字 |

其余 M 项（数据缺口白名单以外的异常、报告无版本戳等）见 [AUDIT.md](AUDIT.md) 第 3 节。

## V 级（优化，暂不做）

- 分年度/分市场环境（牛/熊/震荡）拆解收益。
- 多策略组合与仓位分配。
- 交易成本按成交额分档（25,000 元以下佣金实际 3.00‱，往返 16.00‱）。
- 报告中把「数据版本 + 生成时间 + 脚本 hash」打成版本戳。

## 提新问题的格式

```
编号：自动递增（S/M/V + 数字）
现象：一句话
证据：哪个脚本、哪个数字、哪次提交之后出现
影响：会不会改结论
修法：打算怎么修，代价是什么
状态：open / in-progress / closed(commit)
```
