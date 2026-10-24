# AlphaGPT-Binance

使用币安 BTCUSDT、ETHUSDT、BNBUSDT 现货及 USDT 本位永续合约行情训练和评估可解释的因子组合。训练仅支持 NVIDIA CUDA。

当前版本提供行情下载、因果特征、GPU 因子权重训练、时间隔离回测和研究看板。合约执行使用 NautilusTrader，已验证本地历史成交回放，并提供测试网节点构建函数；默认不连接账户，不启动实盘。公开行情不需要 API Key。

## 当前结果

快速导航：[安装](#环境与安装) · [现货训练](#训练与回测) · [合约与执行](#u-本位与-nautilustrader) · [看板](#研究看板) · [测试](#验证) · [研究记录](research/README.md)。

已保存的公开行情和实验报告可以直接使用。按下文安装依赖后，运行 `python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501`，浏览器打开 `http://127.0.0.1:8501`；侧栏切换市场。请使用虚拟环境中的 Python，训练在另一个终端运行。

U 本位新增两轮训练（128 / 512 代）。验证排名最高的研究候选，在 NautilusTrader 2026 年历史回放中的净收益分别为 **+13.13% / +12.30%**，各产生 256 笔成交，资金费已扣除，无拒单、期末无持仓。它们的验证评分仍低于现金，正式选择均为空仓；不能把探索区间的正收益当作验证通过。详见 [合约与执行报告](research/usdm_results.md)。

第三轮加入 `weight_decay=0.02`，完成 512 代训练，按原验证规则选中第 64 代 flow 因子组（阈值 0.25、种子 11）。验证评分 **+0.001176**，四个验证段均盈利；选中模型在 NautilusTrader 探索回放净收益 **+13.31%**，264 笔成交，日均约 **0.89 次单边交易**，无拒单且期末全部平仓。向量回测最大回撤 **10.69%**，双倍成本净收益 **+10.29%**；六个交易起始偏移均盈利（+4.64% 至 +13.37%）。这是刚超过现金门槛的研究模型，验证优势很薄，尚未前向验证。[锁定结果](research/usdm_v3_regularized/futures_report.json) · [事件回放](research/usdm_v3_nautilus_selected/execution_report.json) · [敏感性](research/usdm_v3_regularized/diagnostics.json)。

最新每日交易实验已完成：7 组因子、3 个种子、128/512/1536 代检查点，共评估 16,515,072 个权重样本。所有组的验证分数均低于现金，最终模型选择空仓，收益为 0，不计作盈利策略。各组锁定候选在 2026 年探索区间收益为 −2.36% 至 −17.19%，日均单边仓位变化约 0.39–0.55 次，尚未达到每日约一次且扣费盈利的目标。详见 [每日实验记录](research/daily_1536_verified/summary.md)。下表保留此前每七天调仓模型的结果。

经过 8 轮优化，找到扣费后为正的因子组合，并在同一 GPU 上重新训练复现。扩展数据覆盖 2021 年至 2026 年 10 月，每个品种包含 12,726 根四小时 K 线。最终模型使用 2021–2023 年训练、2024–2025 年四个半年段选参，2026 年 1 月至 10 月 22 日为已反复查看的探索区间。

| 2026 年探索回测指标 | 结果 |
|---|---:|
| 组合净收益 | **+5.91%** |
| 10,000 USDT 初始资金 PnL | **+590.90 USDT** |
| 最大回撤 | 13.30% |
| 买入持有净收益 | -14.51% |
| 双倍交易成本下净收益 | +4.33% |
| 延迟一根 K 线执行 | +5.27% |

BTC 为 −0.21%，ETH 为 −0.96%，BNB 为 +18.90%；组合收益主要由 BNB 贡献。四个验证段分别为 +53.42%、+7.23%、+14.38%、+18.86%。

**这是探索性正 PnL，尚不能据此认定策略稳定盈利。** 42 种调仓起始偏移只有 21 种盈利，中位数 +0.18%；把持仓周期改为 6 天或 8 天，收益分别为 −1.22% 和 −4.84%。原始失败实验和本轮全部尝试均保留。详见 [最终研究报告](research/balanced_confirmed/report.md)、[敏感性结果](research/balanced_confirmed/robustness.json) 和 [实验记录](research/README.md)。

## 环境与安装

已验证：Windows、Python 3.14、RTX 5060 Ti 16 GB、PyTorch 2.9.1+cu130。需要兼容的 NVIDIA 驱动；训练在 CUDA 不可用时直接报错。

在仓库根目录运行 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1+cu130 --index-url https://mirrors.nju.edu.cn/pytorch/whl/cu130 --extra-index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
```

南京大学镜像已实测下载成功。CUDA wheel 备用索引为 `https://mirror.sjtu.edu.cn/pytorch-wheels/cu130`。普通依赖可使用清华 PyPI 镜像。

## 下载行情

```powershell
.\.venv\Scripts\python.exe -m data_pipeline.run_pipeline --start 2023-01-01 --end 2026-10-23
```

- 使用币安官方 `https://data-api.binance.vision` 的公开 `/api/v3/klines` 接口。
- `--end` 是 UTC 排他上限；省略时获取截至最新已收盘四小时 K 线的数据。
- 文件保存为 `data/binance/<symbol>_4h.json`。仓库附带首次实验使用的公开行情快照。
- 下载完成并验证全部品种后才写入文件。数据读取拒绝重复、缺口、错序、未收盘 K 线、无效 OHLCV 和时间轴不一致。
- `data/binance_extended/` 保存新增的 2021 年起数据。少量历史 K 线提前收盘；只接受收盘时间落在所属四小时区间内、且整个区间已经结束的记录。

重新下载扩展历史可使用 `--start 2021-01-01 --end 2026-10-23 --data-dir data/binance_extended`。实验文件记录数据哈希，重新下载后应核对哈希再比较结果。

## 训练与回测

每日交易研究使用独立入口，比较 7 组因子、3 个种子和 128/512/1536 轮 CEM 训练检查点。每天决策一次，组合日均单边仓位变化以 1 次为辅助目标，不强制平仓再开仓。训练计入成本，最终用四小时回测核算；实际频率与目标分别报告。

```powershell
.\.venv\Scripts\python.exe -m model_core.daily --checkpoints 128 512 1536 --population 512 --output-dir research/daily_new_run
```

新增因子及消融依据见 [六篇论文研究](research/papers_daily_factors.md)。输出增加 `progress.json`、`training_history.csv`、`candidates.json` 和分组锁定参数。中文看板提供策略表现、训练与消融、因子研究、实验档案四页；训练进度自动刷新，完成后点击“刷新实验”加载结果。日级训练评分采用日末回撤，最终评估采用四小时回撤。

```powershell
.\.venv\Scripts\python.exe -m model_core.adaptive --family balanced --data-dir data/binance_extended --output-dir research/my_run
```

输出目录必须不存在，以保留此前实验记录。训练和候选收益计算使用 CUDA FP64，不提供 CPU 训练回退。历史岭回归基线仍可通过 `python -m model_core.engine --output-dir research/baseline_run` 复现。

### 特征与模型选择

10 个特征包括 1/4/12/30 日动量、4/12/30 日均线偏离、短期反转、量价压力和主动买入压力。滚动计算只使用当时已知的收盘数据，标准化参数只在训练集拟合。

最终模型将标准化后的 10 个因子线性加权，加上偏置；得分大于 0 时持有对应现货，否则持有现金。标准化只拟合 2024 年前的数据，标准化特征截断在 ±5。

采用交叉熵优化方法（CEM）直接训练扣费后收益：每轮 256 个权重候选，取前 32 个更新分布，共 24 轮。将训练数据分成六个半年段，每段按 `log(净值) − 0.5 × 最大回撤` 评分，优化这些分数的均值与最差值之和，减少单轮上涨行情对训练的支配。

比较 1、3、7、12 天持仓周期及 3 个固定随机种子，共 12 组训练设置。四个验证段按 `min(log净值) + mean(log净值) − 0.5 × max(回撤)` 选参，若都不优于现金则空仓。最终选择 7 天、随机种子 11；先保存参数，再评估 2026 年。模型文件记录精确权重、标准化参数和数据哈希。

其他已测试方法保留在 `--family ridge|rules|risk|online|per_asset|policy`，相应运行命令见实验记录。

### 资金与成本

- 现货做多或持有现金，无杠杆；三个品种各获得初始资本的三分之一，独立复利。
- 信号在 K 线收盘后确定，下根开盘交易；最终模型每 42 根四小时 K 线（7 天）更新仓位。
- 计入每边 10 bp 手续费和 2 bp 滑点，包括首次建仓和最终平仓；另报告双倍成本结果。
- 标签不跨入验证集，回测分割边界清空仓位。买入持有基准采用相同起止区间与成本。

成本是研究假设，未使用账户实际费率或盘口冲击测量。2026 年测试结果已经查看；后续使用同一区间优化只能视为探索，还需要新的前向模拟验证。

### 输出文件

| 文件 | 内容 |
|---|---|
| `protocol.json` | 搜索前写入的参数空间、数据与源码 SHA256、运行环境 |
| `selected_model.json` | 验证集选出的模型、特征顺序、标准化参数和数据 SHA256 |
| `report.json` | 候选成绩、探索回测指标、月度收益、成本与敏感性结果 |
| `report.md` | 可直接阅读的研究结论 |
| `test_equity.csv` | 测试期组合与各品种净值、仓位及基准 |
| `robustness.json` | 权重策略的调仓偏移、执行延迟、相邻周期和阈值敏感性 |

## 研究看板

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt --index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

看板兼容新旧 `research/*/report.json`，默认打开最新结果，展示净值、回撤、成本压力、品种收益、验证排名、锁定模型及执行敏感性。

侧栏“市场”可切换到 U 本位合约，查看多空实验、候选验证分数和 NautilusTrader 执行记录。

## U 本位与 NautilusTrader

合约历史独立保存在 `data/binance_usdm`，包括成交 K 线、标记价 K 线、资金费率和合约交易规则。下载使用币安公开 `fapi` 接口，默认拒绝覆盖已有目录。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-execution.txt --index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
.\.venv\Scripts\python.exe -m data_pipeline.futures --data-dir data/binance_usdm_new
.\.venv\Scripts\python.exe -m model_core.futures --data-dir data/binance_usdm_new --generations 512 --population 128 --output-dir research/usdm_new
.\.venv\Scripts\python.exe -m execution.nautilus --data-dir data/binance_usdm_new --targets research/usdm_new/execution_targets.csv --output-dir research/usdm_new_execution
```

合约策略支持多、空、现金，固定每天决策一次，方向不变时保持合约数量。每币分配初始资本的三分之一，每次开仓名义金额为该份资金的 50%；不增加杠杆。每边成本假设 7 bp（手续费 5 bp、滑点代理 2 bp），按持仓方向计入资金费。以标记价区间极值检查 1% 维持保证金假设，触线按该币资金全部损失并停止交易处理；这是保守研究近似，不是币安分档强平引擎。

每段奖励为 `log(净值) − 0.5×最大回撤 + 0.1×max(log净值,0)×min(日均交易,1) − 0.02×max(日均交易−1.5,0)`，总评分取各段均值加最差值。活跃奖励只在扣费盈利时生效且封顶，亏损候选不能靠刷交易次数胜过现金。新增已公布资金费因子，继续比较去重、资金流和相关性筛选因子组。

`execution.export_targets` 可从锁定参数重算历史目标；默认导出选中策略，显式 `--candidate` 仅导出尚未通过门槛的研究候选用于审计。它不会发送订单。`execution.nautilus` 在 NautilusTrader 1.231.0 的本地保证金账户中处理目标数量，检查名义限额、数量步长和最小金额；反手先发 reduce-only 平仓，拒单后停止该策略追单。资金费由模拟模块记入账户。输出成交、持仓、账户 CSV 和执行报告。

`execution.nautilus.build_testnet_node(strategies)` 只构建 Binance USDT_FUTURES / TESTNET 节点，不调用 `run()`。当前交付验证的是历史回放；实时因子更新、在线推理与恢复流程尚未接通，因此不要把历史目标 CSV 用作在线交易信号。测试网凭据由 NautilusTrader 环境变量机制读取，不写入代码或报告。

执行回放使用历史开盘价合成事件而非逐笔订单簿，当前交易规则也不等于历史规则。早期每币 3,100 条资金费记录缺少结算标记价，使用同刻标记价 K 线开盘价估算；缺失费率不会补零。资金费事件在边界交易前结算，毫秒级发布延迟归并到结算小时。相关官方依据见 [合约研究报告](research/usdm_results.md)。

## 正则化调优与候选审计

`--weight-decay` 仅在合约训练目标中减去该系数乘因子权重平方均值，偏置不受惩罚；验证仍使用相同扣费奖励，不降低现金门槛。默认 0 保留前两轮行为。第三轮使用 0.02：

```powershell
$env:OMP_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m model_core.futures --generations 512 --population 128 --weight-decay 0.02 --output-dir research/usdm_regularized_new
.\.venv\Scripts\python.exe -m execution.nautilus --targets research/usdm_regularized_new/execution_targets.csv --output-dir research/usdm_regularized_execution_new
```

导出验证排名最高但未必通过现金门槛的研究候选，只用于历史审计：

```powershell
.\.venv\Scripts\python.exe -m execution.export_targets --experiment research/usdm_regularized_new --output research/usdm_regularized_new/candidate_targets.csv --candidate
.\.venv\Scripts\python.exe -m execution.nautilus --targets research/usdm_regularized_new/candidate_targets.csv --output-dir research/usdm_regularized_candidate_execution_new
```

合约输出包括 `protocol.json`（预算与数据/源码哈希）、`candidates.json`（所有检查点）、`selected_model.json`（验证选择）、`futures_report.json`（报告）、`execution_targets.csv`（10,000 USDT 初始资金对应的历史目标）。执行目录含 `fills.csv`、`positions.csv`、`account.csv` 和 `execution_report.json`。

## 验证

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

40 项测试覆盖因果特征、数据完整性、下一根开盘收益对齐、进出场成本、持仓与回撤、CUDA 批量评分、未来数据隔离、止损状态、每日收益聚合、因子筛选、合约多空资金费、保证金保护、正则化参数校验、NautilusTrader 成交金额和两种市场看板。无 CUDA 环境会跳过 GPU 测试，训练入口仍拒绝 CPU 回退；未安装可选依赖时跳过相应集成测试。

## 常见问题

- **CUDA 不可用**：先运行安装章节的 CUDA 检查，确认使用 `.venv` 中的 Python 和 CUDA 版 PyTorch；训练不会自动切换 CPU。
- **输出目录已存在**：换一个新目录名。程序拒绝覆盖历史实验，便于追溯失败尝试。
- **下载不完整或费率缺失**：修复网络后下载到新目录；不要用零费率或填补 K 线绕过校验。只有 `manifest.json` 标记完整的合约数据可训练。
- **NautilusTrader 导入错误**：安装 `requirements-execution.txt` 中的 1.231.0；不要直接照搬 2.x latest 文档的 API。
- **看板仍显示旧实验**：点击刷新；合约实验在侧栏的“U 本位合约”页面。仅完整报告会显示。
- **有正收益候选却选空仓**：正式选择由 2024–2025 年验证评分决定，探索期盈利不会覆盖验证规则。
- **资金费与执行收益存在近似**：费用假设、历史标记价缺失处理、合约舍入、合成成交事件和保证金模型限制见合约章节。所有历史结果不代表已完成在线验证。

`.env`、虚拟环境、运行日志和缓存由 Git 忽略；公开行情、锁定参数、失败实验和结果报告保留。不要把账户密钥写入配置或研究文件。

## 仓库结构

```text
AlphaGPT-Binance/
├── data_pipeline/       币安公开行情下载
├── model_core/          因子、CUDA 拟合、数据校验与回测
├── dashboard/           Streamlit 研究看板
├── execution/           NautilusTrader 执行、资金费结算与目标导出
├── tests/               数据、资金计算与 GPU 回归测试
├── data/binance/        首轮研究的公开行情快照
├── data/binance_extended/ 2021 年起的完整研究快照
├── data/binance_usdm/   U 本位成交价、标记价、资金费和合约规则
├── research/            可追溯的实验产物
├── requirements.txt
├── requirements-optional.txt  看板依赖
├── requirements-execution.txt 固定版本 NautilusTrader
├── requirements-optional.txt
└── LICENSE
```

旧链上交易、钱包、数据库、其他数据源和跨市场实验已移除。本项目基于 [imbue-bit/AlphaGPT](https://github.com/imbue-bit/AlphaGPT) 改造，保留原始 Apache-2.0 [许可证](LICENSE)。
