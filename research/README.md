# 实验记录

BTCUSDT / ETHUSDT / BNBUSDT，四小时现货做多或现金，无杠杆。每边手续费 10 bp、滑点 2 bp，包含首次建仓和最终平仓。三个品种初始各占三分之一，独立复利。以下均使用同一 2026 年 1 月至 10 月 22 日收益区间。

## 全部尝试

最新 [夏普与年交易次数目标实验](sharpe_target.md)完成 5 组 CUDA 训练。12 小时因子组合训练期的 NautilusTrader UTC 夏普为 2.46，2022 / 2023 年分别完成 431 / 402 次往返；验证期夏普 1.81、探索期 0.84，未达到样本外夏普目标。

第三轮 U 本位正则化训练已按原验证门槛选出非空仓模型：第 64 代 flow 因子组，验证评分 +0.001176，NautilusTrader 探索收益 +13.31%，264 笔成交，日均约 0.89 次。四个半年验证段与六个探索时点偏移均盈利，但优势较薄且尚未前向验证。[完整记录](usdm_results.md)。

最新 [U 本位合约实验与 NautilusTrader 执行](usdm_results.md)独立于下面的现货实验。两轮合约研究候选在事件引擎探索回放为 +13.13% / +12.30%，日均约 0.86 次单边交易；验证分数仍低于现金，正式模型均为空仓。

| 记录 | 方法 | 2026 组合收益 | 最大回撤 | 双倍成本收益 |
|---|---|---:|---:|---:|
| [初始基线](binance_20261023/report.md) | 固定窗口岭回归 | −26.06% | 40.50% | −32.66% |
| [v1](adaptive_v1/report.md) | 按月重训岭回归、趋势过滤 | −5.75% | 16.08% | −6.35% |
| [v2](adaptive_v2/report.md) | 单因子、方向、阈值及周期搜索 | −3.48% | 21.21% | −5.28% |
| [v3](adaptive_v3/report.md) | 入场/退出阈值及收盘跟踪止损 | −10.98% | 20.37% | −12.10% |
| [v4](adaptive_v4/report.md) | 按月选择历史表现好的因子 | 0.00% | 0.00% | 0.00% |
| [v5](adaptive_v5/report.md) | 各品种分别选择验证期最优因子 | −5.71% | 32.84% | −8.19% |
| [v6](adaptive_v6/report.md) | 2023 年直接优化收益的线性组合 | −2.87% | 27.43% | −6.44% |
| [v7](adaptive_v7/report.md) | 将训练数据扩展至 2021–2023 年 | −21.99% | 48.29% | −22.92% |
| [v8](adaptive_v8/report.md) | 六个半年训练段均衡评分 | **+5.91%** | **13.30%** | **+4.33%** |
| [复跑确认](balanced_confirmed/report.md) | v8 同参数重新训练并检查执行敏感性 | **+5.91%** | **13.30%** | **+4.33%** |

v4 的验证分数全部不如现金，因此选中空仓；0 PnL 不计为找到盈利策略。v8 与复跑确认的权重、验证成绩和完整净值/仓位 CSV 完全一致。所有失败记录保留。

## 搜索与数据隔离

新增 [每日交易实验](daily_1536_verified/summary.md)：7 组因子、3 个种子，每组训练到 1536 代，128/512/1536 代各保留一个验证候选，共 63 个检查点。512 个样本/代，总计 16,515,072 个权重样本。所有分组验证分数低于现金，最终空仓；各组探索收益均为负。更长训练未产生通过验证的每日盈利模型。`daily_1536` 保留了 Windows 文件占用导致中断的首次运行，`daily_1536_verified` 为修复原子写入重试后的完整运行。

2026 年已经被多轮研究查看，不能再作为未见样本。每一轮内部使用 2024–2025 年四个半年段选择设置，但方法本身是根据此前研究结果继续调整的，存在多重尝试及过拟合风险。

- v1：108 个候选设置，按月只使用已结束的历史标签拟合，留出标签所需的时间间隔。
- v2：768 个候选；v3：180 个候选。
- v4：768 个因子策略组成候选池，比较 24 个按月选择配置。每次选择只看此前已实现的收益。
- v5：768 个候选分别在三个品种上评估，组成一个等额初始资金组合。
- v6–v8：每组配置每轮 256 个权重候选、24 轮、32 个精英；4 个持仓周期乘 3 个随机种子，12 组训练设置在验证期选出一个。
- v8：训练前拟合标准化参数；每个半年段按 `log(净值) − 0.5 × 最大回撤` 评分，优化六段分数的均值加最差值。2021 年第一段从特征预热结束的 1 月 31 日开始。
- 最终验证选择规则为 `min(log净值) + mean(log净值) − 0.5 × max(回撤)`；先保存选择，再评估 2026 年。敏感性检验不更换选择。

原始快照 `data/binance/` 每个品种有 8,346 根 K 线；扩展快照 `data/binance_extended/` 有 12,726 根，原始 2023 年起记录保持不变。扩展快照包含币安接口返回的少量提前收盘历史记录；时间戳必须落在所属四小时区间内，且整个区间已经结束。时间轴仍要求连续，禁止填补缺口或使用未收盘 K 线。

数据 SHA256、搜索协议和选中模型均随实验保存。`balanced_confirmed/protocol.json` 还保存源码 SHA256、PyTorch 版本与 GPU 型号。

## 复现

在仓库根目录使用已安装 CUDA 版 PyTorch 的 Python 环境。以下输出目录必须尚不存在：

```powershell
.\.venv\Scripts\python.exe -m model_core.adaptive --family ridge --output-dir research/reproduce_v1
.\.venv\Scripts\python.exe -m model_core.adaptive --family rules --output-dir research/reproduce_v2
.\.venv\Scripts\python.exe -m model_core.adaptive --family risk --output-dir research/reproduce_v3
.\.venv\Scripts\python.exe -m model_core.adaptive --family online --output-dir research/reproduce_v4
.\.venv\Scripts\python.exe -m model_core.adaptive --family per_asset --output-dir research/reproduce_v5
.\.venv\Scripts\python.exe -m model_core.adaptive --family policy --output-dir research/reproduce_v6
.\.venv\Scripts\python.exe -m model_core.adaptive --family policy --data-dir data/binance_extended --output-dir research/reproduce_v7
.\.venv\Scripts\python.exe -m model_core.adaptive --family balanced --data-dir data/binance_extended --output-dir research/reproduce_v8
```

## 当前限制

最终组合 BTC 为 −0.21%、ETH 为 −0.96%、BNB 为 +18.90%，盈利集中在 BNB。42 个调仓起始偏移中 21 个盈利，中位数 +0.18%；6 天和 8 天持仓周期的结果均为负。完整 [执行敏感性结果](balanced_confirmed/robustness.json) 包含所有偏移，不能只取其中最好的时点。

尚未进行实盘、盘口冲击校准或新的前向模拟。下一步有效证据应来自参数冻结后新增的行情，不能把反复优化同一区间当作稳定盈利证明。
