# AlphaGPT-Binance

使用币安 BTCUSDT、ETHUSDT、BNBUSDT 现货行情训练和评估可解释的因子组合。训练仅支持 NVIDIA CUDA。

当前版本提供行情下载、因果特征、GPU 岭回归、时间隔离回测和研究看板。它是研究工具，不含账户连接或实盘下单功能。公开行情不需要 API Key。

## 当前结果

首轮实验覆盖 2023 年至 2026 年 10 月，每个品种包含 8,346 根四小时 K 线。2023–2024 年用于训练，2025 年用于选择模型，2026 年用于留出测试。

| 留出测试指标 | 结果 |
|---|---:|
| 组合净收益 | -26.06% |
| 最大回撤 | 40.50% |
| 买入持有净收益 | -14.51% |
| 双倍交易成本下净收益 | -32.66% |

**尚未找到通过该测试的正 PnL 因子组合。** 失败实验完整保存在 [研究报告](research/binance_20261023/report.md)，包含模型参数、数据校验和、验证排名及测试净值。该结果不能作为上线依据。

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

## 训练与回测

```powershell
.\.venv\Scripts\python.exe -m model_core.engine --output-dir research/my_run
```

输出目录必须不存在，以保留此前实验记录。训练使用 CUDA FP64 求解岭回归；当前不使用 Transformer 或 BF16 神经网络训练。

### 特征与模型选择

10 个特征包括 1/4/12/30 日动量、4/12/30 日均线偏离、短期反转、量价压力和主动买入压力。滚动计算只使用当时已知的收盘数据，标准化参数只在训练集拟合。

拟合 1、4、12 日收益预测，比较 4 个正则强度和 3 个信号阈值；加入动量、趋势组合及现金候选，共 42 个候选。按照验证集 `log(净值) - 0.5 × 最大回撤` 选择一个模型，先保存参数，再计算测试表现。

### 资金与成本

- 现货做多或持有现金，无杠杆；三个品种各获得初始资本的三分之一，独立复利。
- 信号在 K 线收盘后确定，下根开盘交易，每 6 根四小时 K 线更新仓位。
- 计入每边 10 bp 手续费和 2 bp 滑点，包括首次建仓和最终平仓；另报告双倍成本结果。
- 标签不跨入验证集，回测分割边界清空仓位。买入持有基准采用相同起止区间与成本。

成本是研究假设，未使用账户实际费率或盘口冲击测量。2026 年测试结果已经查看；后续使用同一区间优化只能视为探索，还需要新的前向模拟验证。

### 输出文件

| 文件 | 内容 |
|---|---|
| `selected_model.json` | 验证集选出的模型、特征顺序、标准化参数和数据 SHA256 |
| `report.json` | 候选成绩、测试指标、月度收益、环境与成本假设 |
| `report.md` | 可直接阅读的研究结论 |
| `test_equity.csv` | 测试期组合与各品种净值、仓位及基准 |

## 研究看板

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt --index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

看板读取 `research/*/report.json`，展示测试净值、回撤、成本压力结果、品种收益、验证排名和锁定模型。

## 验证

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

13 项测试覆盖因果特征、数据完整性、下一根开盘收益对齐、进出场成本、持仓与回撤、CUDA 拟合和未来数据隔离。无 CUDA 环境会跳过 GPU 测试，训练入口仍拒绝 CPU 回退。看板已通过 Streamlit AppTest 检查。

## 仓库结构

```text
AlphaGPT-Binance/
├── data_pipeline/       币安公开行情下载
├── model_core/          因子、CUDA 拟合、数据校验与回测
├── dashboard/           Streamlit 研究看板
├── tests/               数据、资金计算与 GPU 回归测试
├── data/binance/        首轮研究的公开行情快照
├── research/            可追溯的实验产物
├── requirements.txt
├── requirements-optional.txt
└── LICENSE
```

旧链上交易、钱包、数据库、其他数据源和跨市场实验已移除。本项目基于 [imbue-bit/AlphaGPT](https://github.com/imbue-bit/AlphaGPT) 改造，保留原始 Apache-2.0 [许可证](LICENSE)。
