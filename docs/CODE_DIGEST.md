# A股量化研究项目 · 结构摘要

> 全部模块的类/函数签名、文档字符串首句与关键常量，不含函数体。适合先整份贴给对方看结构。
> 要读实现细节时，再补 `CODE_CORE.md`（引擎与策略）或 `CODE_ALL.md`（全部）。

## 文件清单

- `quant/data.py` — 71 行
- `quant/datastore.py` — 886 行
- `quant/engine.py` — 235 行
- `quant/strategies.py` — 100 行
- `quant/walkforward.py` — 332 行
- `quant/compare.py` — 157 行
- `quant/metrics.py` — 86 行
- `quant/report.py` — 264 行
- `scripts/run_backtest.py` — 423 行
- `scripts/smoke.py` — 37 行
- `scripts/verify_p0_data.py` — 218 行
- `scripts/verify_p0_compare.py` — 92 行
- `scripts/verify_p0_walkforward.py` — 154 行
- `scripts/bootstrap_test_deps.py` — 111 行
- `scripts/audit_data.py` — 121 行
- `scripts/audit_engine.py` — 211 行
- `scripts/audit_walkforward.py` — 101 行
- `scripts/audit_baseline.py` — 80 行
- `scripts/audit_windows.py` — 95 行
- `scripts/make_audit.py` — 724 行
- `scripts/check_audit_html.py` — 26 行
- `scripts/make_code_dump.py` — 290 行
- `tests/conftest.py` — 103 行
- `tests/test_metrics_yearly.py` — 95 行
- `tests/test_walkforward.py` — 219 行
- `tests/test_compare_window.py` — 88 行

---

## 项目背景（贴代码时一起贴上，能省掉很多解释）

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

---

## A. 数据层


### quant/data.py

- `L50` **def fetch_universe(page_size: int = 100, max_pages: int = 60) -> pd.DataFrame**
  　全A 快照（当前时点）。注意：这是"今天"的名单，用它回测会有幸存者偏差。


### quant/datastore.py

- `L52` **class DataError(RuntimeError)**
  　数据层所有异常的基类。
- `L56` **class DataFetchError(DataError)**
  　网络/接口层面失败。
- `L60` **class DataEmptyError(DataError)**
  　接口正常返回但没有 K 线（停牌退市、代码错误）。
- `L64` **class DataIntegrityError(DataError)**
  　缓存损坏，或与 metadata 的 sha256 不符。
- `L68` **class DataRangeError(DataError)**
  　请求区间无法被缓存覆盖，且补齐失败。
- `L74` **def _now() -> str**
- `L78` **def _sha256_file(path: str) -> str**
- `L86` **def _get_json(url: str, timeout: int = 25, retries: int = 4) -> dict**
- `L99` **def secid(code: str, market: int | None = None) -> str**
  　6 位代码 -> 东财 secid。market: 1=沪 0=深。
- `L109` **def _atomic_write_text(path: str, text: str) -> None**
- `L116` **def _atomic_write_csv(df: pd.DataFrame, path: str) -> None**
- `L128` **def list_versions() -> list[str]**
- `L136` **def version_dir(v: str) -> str**
- `L140` **def bars_dir(v: str) -> str**
- `L144` **def manifest_path(v: str) -> str**
- `L148` **def read_manifest(v: str) -> dict**
- `L156` **def write_manifest(v: str, m: dict) -> None**
- `L160` **def _set_current(v: str) -> None**
- `L164` **def current_version() -> str**
  　当前工作版本。首次调用时把旧 data/bars 冻结成 v1，并复制出可写的 v2。
- `L173` **def _new_version(parent: str | None, reason: str, sealed: bool = False) -> str**
- `L193` **def _seal(v: str) -> None**
- `L201` **def _bootstrap() -> str**
  　把旧的 data/bars 冻结为 v1（只读快照），再复制出 v2 作为工作版本。
- `L235` **def meta_path(v: str, code: str) -> str**
- `L239` **def csv_path(v: str, code: str) -> str**
- `L243` **def _meta_from_frame(code, df, path, v, requested_beg, requested_end, note="") -> dict**
- `L262` **def read_meta(v: str, code: str) -> dict | None**
- `L274` **def _record(v: str, meta: dict) -> None**
- `L282` **def load_frame(v: str, code: str, verify: bool = True) -> pd.DataFrame**
  　读某个版本的缓存，并按 metadata 校验 sha256 与行数。
- `L302` **def _download(code: str, beg: str, end: str, fqt: int = 1, sid: str | None = None) -> pd.DataFrame**
- `L322` **def _changed_fields(old: pd.DataFrame, new: pd.DataFrame, code: str = "") -> dict**
  　逐个字段找出被改写的交易日：{字段: [日期, ...]}。
- `L360` **def _describe_change(detail: dict) -> str**
  　把 {字段: [日期]} 说成人话，例如「close 3 天、volume 2 天」。
- `L367` **def _merge(old: pd.DataFrame | None, new: pd.DataFrame,
           code: str) -> tuple[pd.DataFrame, list, dict]**
  　合并新旧数据，返回 (合并结果, 被改写的日期列表, {字段: 日期列表})。
- `L383` **def fetch_bars(code: str, beg: str = "20100101", end: str = "20500101",
               fqt: int = 1, sid: str | None = None, refresh: bool = False,
               version: str | None = None, verify: bool = True,
               allow_new_version: bool = True) -> pd.DataFrame**
  　取日线，返回**该版本内该标的的全部**数据（不是只返回请求区间）。
- `L403` **def _fetch_bars_core(code: str, beg: str, end: str, fqt: int = 1, sid: str | None = None,
                     refresh: bool = False, version: str | None = None,
                     verify: bool = True, allow_new_version: bool = True,
                     merge_into: str | None = None)**
  　返回 (数据, 数据实际来自哪个版本)。load_panel 靠第二个返回值做事务式校验。
- `L466` **def _write_version_frame(v: str, code: str, df: pd.DataFrame, beg: str, end: str, note: str = "")**
- `L477` **def _norm_date(s: str) -> str**
- `L489` **def _compact(s: str) -> str**
- `L497` **class Panel**
  　多标的对齐面板。所有字段 index=交易日, columns=代码。
  - `L510` def dates(self) -> pd.DatetimeIndex
  - `L513` def returns(self) -> pd.DataFrame
- `L517` **def check_frame(df: pd.DataFrame, code: str = "") -> list[str]**
  　单标的完整性检查，返回问题描述列表（空列表 = 干净）。
- `L552` **def known_gaps() -> dict**
  　已知行情缺口白名单（data/known_gaps.json）。缺了列表外的新日期要当问题看。
- `L562` **def _panel_missing(panel: Panel) -> dict**
  　以所有标的日期的并集为参照，找每个标的在自己存续期内的缺失日。
- `L590` **def _frames_to_panel(frames: dict, v: str) -> Panel**
- `L600` **def load_panel(codes, beg: str = "20100101", end: str = "20500101",
               refresh: bool = False, version: str | None = None,
               max_reloads: int = 3) -> Panel**
  　把多个标的拼成对齐面板。
- `L661` **class PanelValidationError(DataIntegrityError)**
  　面板存在必须阻断回测的问题。
- `L665` **def _check_panel_frame(panel: Panel, code: str) -> tuple[list, list]**
  　返回 (blocking, warnings)。分类原则：错的数据会算错钱 → blocking；已知缺口 → warning。
- `L726` **def panel_fingerprint(panel: Panel) -> str**
  　Panel 内容指纹（P0-4.1 / R3）。
- `L748` **def _count_rows(path: str) -> int**
- `L753` **def _check_manifest_consistency(panel: Panel, v: str) -> list**
  　manifest / sidecar metadata / 实际 CSV / sha256 / 行数 必须互相印证。
- `L823` **def validate_panel(panel: Panel, raise_on_blocking: bool = True) -> dict**
  　统一的数据质量分级入口。

常量：
- `KLINE_URL` = `'https://push2his.eastmoney.com/api/qt/stock/kline/get'`
- `CLIST_URL` = `'https://push2.eastmoney.com/api/qt/clist/get'`
- `SOURCE` = `'eastmoney:kline:klt=101'`
- `_F2` = `'f51,f52,f53,f54,f55,f56,f57'`
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `DATA_ROOT` = `os.path.join(ROOT, 'data')`
- `LEGACY_BAR_DIR` = `os.path.join(DATA_ROOT, 'bars')`
- `CURRENT_FILE` = `os.path.join(DATA_ROOT, 'CURRENT')`
- `PRICE_TOL` = `1e-06`
- `VOLUME_TOL` = `1e-09`
- `AMOUNT_TOL` = `1e-09`
- `HIST_FIELDS` = `('open', 'high', 'low', 'close', 'volume', 'amount')`
- `_VERSION_RE` = `re.compile('^v(\\d+)$')`


## B. 回测引擎


### quant/engine.py

- `L27` **class Costs**
  - `L36` def buy_cost(self, amount: float, code: str = "") -> float
  - `L42` def sell_cost(self, amount: float, code: str = "") -> float
- `L49` **def is_fund(code: str) -> bool**
  　ETF/LOF：免印花税、免过户费。沪市 5 开头，深市 15/16/18 开头。
- `L56` **class AccountState**
  　账户状态快照。跨折继承靠它：现金、持仓、可卖数量、成本价、最近有效价。
  - `L65` def flat(cls, n_codes: int, cash: float) -> "AccountState"
  - `L70` def copy(self) -> "AccountState"
  - `L74` def value(self, prices: np.ndarray) -> float
- `L79` **class Result**
- `L88` **def _floor_lot(x: np.ndarray | float, lot: int) -> np.ndarray | int**
- `L97` **def capacity_shares(volume_hands: float, costs: Costs) -> int**
  　当日能成交的股数上限。东财 volume 字段单位是「手」=100 股。
- `L107` **def _ensure_valid(panel) -> None**
  　正式回测入口的数据质量闸门：有 blocking 问题直接抛异常（R3）。
- `L126` **def run(panel, target: pd.DataFrame, costs: Costs | None = None,
        capital: float = 1_000_000.0, state: AccountState | None = None) -> Result**
  　target: index=交易日, columns=代码, 值=目标权重(0~1)，剩余为现金。


## C. 策略与评估


### quant/strategies.py

- `L19` **class Strategy**
- `L26` **def _long_only(panel, long_signal: pd.DataFrame, scale: pd.DataFrame | None = None) -> pd.DataFrame**
  　把布尔信号转成权重；scale 给定时按比例缩放仓位。
- `L35` **def ma_cross(panel, fast: int, slow: int, vol_target: float = 0.0) -> pd.DataFrame**
  　快线上穿慢线持有，下穿空仓。vol_target>0 时按 20 日实现波动率缩放仓位。
- `L49` **def donchian(panel, entry: int, exit_: int) -> pd.DataFrame**
  　收盘突破 entry 日最高价开仓，跌破 exit 日最低价平仓。
- `L68` **def ts_momentum(panel, lookback: int, skip: int = 0) -> pd.DataFrame**
  　过去 lookback 日（跳过最近 skip 日）收益为正则持有。
- `L77` **def buy_hold(panel) -> pd.DataFrame**
- `L81` **def iter_grid(grid: dict) -> list[dict]**

常量：
- `STRATEGIES` （长字符串/模板，略）


### quant/walkforward.py

- `L26` **def _slice_panel(panel, start, end)**
- `L35` **def backtest(panel, strat_fn, params, costs, capital=1_000_000.0, state=None)**
- `L40` **def _metrics_between(equity: pd.Series, start, end) -> dict**
  　只在 [start, end] 上算指标；预热区间的盈亏不计入。
- `L48` **def _fold_metrics(seg: pd.Series, base: float) -> dict**
  　分折指标（P0-4.1 / R5）：把「测试期前一日净值」作为起点接进序列。
- `L62` **def optimize(panel, strat: Strategy, costs, capital=1_000_000.0, metric="夏普",
             eval_from=None, eval_to=None, strict: bool = False)**
  　样本内按指标挑最优参数。
- `L112` **def stability(folds: pd.DataFrame, grid: dict) -> pd.DataFrame**
  　参数稳定性：每个参数在折间取过哪些值、改了几次。
- `L133` **def _plan(panel, strat, costs, capital, train_years, min_train_years,
          params_for_year, strict)**
  　先决定每折用哪组参数、哪一段是测试期。这些决策只用测试年开始之前的数据。
- `L215` **def walk_forward(panel, strat: Strategy, costs, capital=1_000_000.0,
                 train_years=3, min_train_years=2, params_for_year=None,
                 strict: bool = False)**
  　逐年滚动的**连续账户**回测。

常量：
- `WARM_DAYS` = `560`


### quant/compare.py

- `L21` **def single(panel, code: str)**
  　从多标的面板里切出单标的子面板（保留 version/meta，便于报告标注数据版本）。
- `L30` **def trim(panel, start, end)**
  　按日期切片，返回同类型 Panel。
- `L40` **def own(panel, code: str)**
  　切出单标的，并把面板裁剪到该标的真正有行情的区间（去掉上市前的空行）。
- `L55` **def buy_hold(panel, costs, capital: float = 1_000_000.0)**
  　在给定面板上做买入持有（同一套成本、整手、T+1、成交量约束）。
- `L61` **class Comparison**
  - `L74` def excess_ann(self)
  - `L79` def excess_sharpe(self)
  - `L84` def excess_dd(self)
  - `L88` def as_row(self, name: str = "") -> dict
- `L109` **def compare(panel, code: str, label: str, oos_equity: pd.Series,
            costs, capital: float = 1_000_000.0, trades=None) -> Comparison**
  　把「策略样本外」和「同窗口买入持有」放在同一把尺子上量。
- `L154` **def compare_table(comparisons, names: dict | None = None) -> pd.DataFrame**


### quant/metrics.py

- `L11` **def drawdown(equity: pd.Series) -> pd.Series**
- `L16` **def perf(equity: pd.Series, rf: float = 0.0) -> dict**
- `L46` **def yearly(equity: pd.Series) -> pd.DataFrame**
  　逐年收益。用**日收益连乘**，不再用 g.iloc[-1]/g.iloc[0]-1
- `L61` **def turnover_ratio(trades: pd.DataFrame, equity: pd.Series) -> float**
  　年化换手 = 年化双边成交额 / 平均净值。
- `L79` **def summarize(equity: pd.Series, trades: pd.DataFrame | None = None) -> dict**

常量：
- `TRADING_DAYS` = `252`


## D. 报告渲染


### quant/report.py

- `L25` **def _font(size: int)**
- `L35` **def _hex(c: str)**
- `L43` **def line_chart(path, series: dict, title: str = "", subtitle: str = "",
               width: int = 1240, height: int = 560, log: bool = True,
               drawdown_panel: pd.Series | None = None)**
  　series: {label: 净值序列}（都从 1.0 起）。SS=2 超采样抗锯齿。
- `L173` **def b64img(path: str) -> str**
- `L178` **def fmt_pct(x, nd=2)**
- `L184` **def fmt_num(x, nd=2)**
- `L190` **def table_html(df: pd.DataFrame, pct_cols=(), num_cols=(), int_cols=()) -> str**
- `L212` **def html_report(path: str, title: str, sections: list[dict], meta: dict | None = None)**
  　sections: [{heading, text?, tables?: [(caption, html)], images?: [(src, caption)]}]

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `OUT_DIR` = `os.path.join(ROOT, 'reports')`
- `_FONT_CANDIDATES` （长字符串/模板，略）
- `PALETTE` = `['#2563eb', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6', '#0ea5e9', '#64748b']`


## E. 脚本：主流程与验收


### scripts/run_backtest.py

- `L36` **def norm(s: pd.Series) -> pd.Series**
- `L41` **def _num(v)**
  　P0-4.2 / R7：外部参数模式下没跑优化，计数是 None —— 显示成「—」而不是 0。
- `L53` **def align_norm(d: dict) -> dict**
  　把多条净值线对齐到共同区间，并在区间起点重新归一到 1.0。
- `L68` **def main()**

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `ASSETS` = `[('510300', '沪深300ETF'), ('510500', '中证500ETF'), ('159915', '创业板ETF')]`


### scripts/smoke.py

（无顶层定义）


### scripts/verify_p0_data.py

- `L25` **def check(cond, name, detail="")**
- `L30` **def fake_frame(dates, base=10.0, shift=0.0)**
- `L78` **def dl_full(code, beg, end, fqt=1, sid=None)**
- `L114` **def dl_shift(code, beg, end, fqt=1, sid=None)**
- `L131` **def dl_empty(code, beg, end, fqt=1, sid=None)**

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`


### scripts/verify_p0_compare.py

- `L20` **def check(cond, name, detail="")**

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `COSTS` = `Costs()`
- `CAP` = `500000.0`
- `CODE` = `'510300'`


### scripts/verify_p0_walkforward.py

- `L26` **def check(cond, name, detail="")**

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `COSTS` = `Costs()`
- `CAP` = `1000000.0`
- `CODE` = `'510300'`


### scripts/bootstrap_test_deps.py

- `L35` **def _get(url: str, timeout: int = 30) -> bytes**
- `L41` **def _ver_key(v: str)**
  　把 '8.3.4' 这类版本号变成可比较的元组；预发布版（a/b/rc/dev）排在后面。
- `L48` **def _wheel_url(pkg: str) -> str**
  　从 simple 索引里挑版本最高的纯 Python wheel。
- `L76` **def install() -> int**
- `L95` **def check() -> int**

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `TARGET` = `os.path.join(ROOT, '.pystdeps')`
- `MIRRORS` = `['https://pypi.tuna.tsinghua.edu.cn/simple', 'https://mirrors.aliyun.com/pypi/simple']`
- `PACKAGES` = `['pytest', 'pluggy', 'iniconfig', 'packaging', 'pygments', 'colorama']`


## F. 脚本：只读审计探针


### scripts/audit_data.py

- `L22` **def sep(t)**
- `L26` **def raw_bars(code, fqt)**
  　绕过缓存直连（用于对比前复权/不复权），不写盘。

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `ASSETS` = `{'510300': '沪深300ETF', '510500': '中证500ETF', '159915': '创业板ETF'}`
- `LIST_DATE` = `{'510300': '2012-05-28', '510500': '2013-02-06', '159915': '2011-12-09'}`


### scripts/audit_engine.py

- `L22` **def check(cond, msg, extra="")**
- `L29` **def sep(t)**
- `L33` **def _raw(code, fqt, beg="20100101", end="20500101")**
  　直连东财，绕过缓存（不写盘）。
- `L44` **def mk(close_rows, open_rows=None, names=None, vol=1e7)**
  　合成面板。high/low 故意留出 0.2% 振幅，避免被误判成一字板。

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `FUND` = `['510300']`
- `STK` = `['600000']`


### scripts/audit_walkforward.py

- `L24` **def sep(t)**

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`


### scripts/audit_baseline.py

- `L25` **def one(sub, capital)**
- `L30` **def main()**

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `ASSETS` = `[('510300', '沪深300ETF'), ('510500', '中证500ETF'), ('159915', '创业板ETF')]`
- `OOS_START` = `pd.Timestamp('2016-01-01')`


### scripts/audit_windows.py

- `L27` **def bh(sub, start=None, capital=1_000_000.0)**
- `L34` **def fmt(m)**
- `L38` **def main()**

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `COSTS` = `Costs()`
- `ASSETS` = `[('510300', '沪深300ETF'), ('510500', '中证500ETF'), ('159915', '创业板ETF')]`
- `STRAT` = `strategies.STRATEGIES['ma_cross']`


### scripts/make_audit.py

- `L624` **def md(sections)**
- `L653` **def inline(text)**
  　极简行内标记：**粗体** 与 `代码`。
- `L667` **def to_html(sections)**
- `L708` **def main()**

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `REPORTS` = `os.path.join(ROOT, 'reports')`
- `SECTIONS` （长字符串/模板，略）
- `CSS` （长字符串/模板，略）


### scripts/check_audit_html.py

（无顶层定义）


### scripts/make_code_dump.py

- `L115` **def _read(rel: str) -> str**
- `L120` **def _lang(rel: str) -> str**
- `L124` **def _sig(src: str, node) -> str**
- `L131` **def _docline(node) -> str**
- `L139` **def digest_of(rel: str) -> str**
- `L180` **def _selected(groups: list[str]) -> list[tuple[str, list[str]]]**
- `L190` **def _fence(src: str) -> str**
  　源码里若含 ``` 会提前结束围栏，所以围栏要比源码里最长的反引号串更长。
- `L197` **def emit(groups: list[tuple[str, list[str]]])**
- `L220` **def git_log(n: int = 8) -> str**
  　取最近的提交，让附录里的历史不会过期。
- `L235` **def write(name: str, title: str, intro: str, groups, append_appendix: bool)**
- `L250` **def write_digest()**
- `L274` **def main() -> int**

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`
- `DOCS` = `os.path.join(ROOT, 'docs')`
- `GROUPS` （长字符串/模板，略）
- `CORE_GROUPS` = `['A.', 'B.', 'C.', 'E.']`
- `CORE_FILES_EXTRA` = `{'scripts/run_backtest.py', 'scripts/smoke.py'}`
- `BACKDROP` （长字符串/模板，略）
- `APPENDIX` （长字符串/模板，略）


## G. 单元测试


### tests/conftest.py

- `L19` **def make_panel(start="2012-01-02", end="2020-12-31", seed=11, drift=0.0005, vol=0.010)**
  　构造一只「像样」的合成标的：工作日日历、随机游走收盘价、开盘带跳空。
- `L41` **def make_panel_multi(codes=("AAA", "BBB"), start="2015-01-05", end="2019-12-31",
                     seed=7, vol=0.010, volume=1e7)**
  　多标的合成面板。第 k 只标的用略高的漂移，保证相关性不为 1。
- `L62` **def flat_panel(n=12, price=10.0, volume=1e6, start="2021-01-04", code="AAA")**
  　价格恒定的面板：用来单测成交量约束 / 成交价规则，涨跌不影响判断。
- `L72` **def panel()**
- `L76` **def _frame(dates, base=10.0, step=0.1)**
- `L85` **def store()**
  　独立的临时数据仓库：把 datastore 的三个路径指到项目内的 .tmp_test 下。

常量：
- `ROOT` = `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))`


### tests/test_metrics_yearly.py

- `L15` **def eq_from(pairs)**
  　用 (日期, 净值) 列表造一条净值曲线。
- `L21` **def test_first_day_positive_return_is_counted()**
  　年度第一个交易日上涨 10%，必须算进这一年的收益。
- `L36` **def test_first_day_negative_return_is_counted()**
  　年度第一个交易日下跌 10%，同样必须计入（不能因为是负数就被忽略）。
- `L49` **def test_cross_year_uses_previous_year_close()**
  　跨年首日收益必须以上一年的最后净值为基准，而不是当年自己的第一个值。
- `L63` **def test_yearly_product_equals_total()**
  　日收益连乘 == 年度收益连乘 == 首尾净值之比（三条路径必须一致）。
- `L78` **def test_series_first_day_without_prior_nav()**
  　全序列第一天没有前置净值：该日不产生收益（等价 0 起点），


### tests/test_walkforward.py

- `L22` **def _wf(panel, strat=None)**
- `L28` **def test_warmup_does_not_score(panel)**
  　每折的「样本内夏普」必须等于：同一份 [预热+训练] 数据跑出来、但只在训练窗口上算的夏普。
- `L60` **def test_first_oos_day_return_kept(panel)**
  　样本外第一天的盈亏必须真的在净值里。
- `L109` **def test_old_style_renormalisation_would_lose_first_day(panel)**
  　对照实验：旧口径 eq/eq.iloc[0] 拼接会漏掉首日，新口径不会。
- `L127` **def test_fold_state_is_inherited(panel)**
  　净值水平逐折继承：最终净值 = 首折起点 × 各次日收益连乘。
- `L150` **def test_later_data_does_not_rewrite_past(panel)**
  　把数据截断到 2018 年底重跑，2018 年及以前的样本外净值必须逐点相同。
- `L160` **def test_no_trade_before_its_signal_and_only_t_plus_1(panel)**
  　T+1：第 i 日收盘给的权重，只允许在第 i+1 日开盘成交；信号日当天不能成交。
- `L177` **def test_concat_has_no_gaps_or_duplicates(panel)**
- `L191` **def test_flat_year_fold_is_kept(panel)**
  　整年空仓（日收益全为 0）也是一折，必须保留：否则不同策略的窗口对不齐。

常量：
- `COSTS` = `engine.Costs()`
- `CAP` = `1000000.0`


### tests/test_compare_window.py

- `L21` **def two_code_panel(seed=5)**
  　A 从头就有数据；B 直到 2012-05-28 才上市（之前是 NaN 空行）。
- `L45` **def compare_helpers(close, open_, high, low, vol)**
- `L51` **def test_own_trims_leading_nan()**
- `L60` **def test_strategy_and_bench_share_window()**
- `L78` **def test_calendar_vs_own_changes_first_oos_year()**

常量：
- `COSTS` = `engine.Costs()`
- `CAP` = `1000000.0`
