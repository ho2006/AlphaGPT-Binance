# 每日交易因子与训练实验依据

研究日期：2026-10-23。范围：币安 BTCUSDT、ETHUSDT、BNBUSDT 现货，4h 已收盘 K 线，CUDA 训练。本文提出待验证的实现方案，不把论文结果当成本项目的盈利证明。2026 年数据已参与多轮探索，后续结果继续标为探索回测。

## 可直接执行的选择

先保留日、周、月三个尺度的趋势信息，删除完全重复的反转列，再分别加入短期反转、成交量加权主动买卖不平衡、波动状态。每日决策间隔固定为 6 根 4h K 线，真实换手另行统计。增加训练步数时同时保存验证曲线和较早检查点，不以最后一步默认优于前面步骤。

现有 `reversal_1d = -momentum_1d`，在线性模型中没有增加信息；同时保留会改变正则化效果，不能用增加这一列证明发现了新因子。建议先做删除消融，保留老模型作为可复现基线。该判断来自当前 `model_core/factors.py` 的公式和线性代数，而非论文结论。

## 六篇一手论文

| 论文 | 已核查的结论 | 在本项目中的用法和边界 |
|---|---|---|
| Liu、Tsyvinski，*Risks and Returns of Cryptocurrency*，2018 工作论文，2021 RFS | 作者在 BTC、XRP、ETH 的历史样本中发现时间序列动量及投资者关注度的预测关系。[NBER 原文](https://www.nber.org/system/files/working_papers/w24877/w24877.pdf)、[作者出版记录](https://economics.yale.edu/people/aleh-tsyvinski/papers) | 保留多个时间尺度的动量作为基线。当前没有关注度数据，不用成交量冒充关注度；该样本不能证明 BNB 或 2026 年仍有相同效应。NBER 全文直接抓取被拒，本次核查其可检索摘要及作者出版记录，未复核全文回归表。 |
| Wen、Bouri、Xu、Zhao，*Intraday Return Predictability in the Cryptocurrency Markets: Momentum, Reversal, or Both*，2022 | BTC 2013-03 至 2020-05 的高频样本同时出现日内动量和反转；关系随跳跃、流动性等条件改变，并检验其他活跃币种。[出版方原文页面](https://www.sciencedirect.com/science/article/pii/S1062940822000833)、[作者工作稿](https://papers.ssrn.com/sol3/Delivery.cfm/SSRN_ID4135239_code2537556.pdf?abstractid=4080253&mirid=1) | 加入 4h/12h 反转与量价交互，比较单一趋势模型。原研究以更细粒度数据研究特定小时之间的关系；4h 聚合无法复刻其小时对，以下公式是新实验。此次核查出版方摘要和可检索章节片段，未取得全文表格。 |
| Hansen、Kim、Kimbrough，*Periodicity in Cryptocurrency Volatility and Liquidity*，2021 工作论文 | Binance、Coinbase Pro 等交易场所的 BTC/ETH 成交量与波动率有日、周及小时内周期性。[作者全文](https://arxiv.org/html/2109.12142v2)、[版本记录](https://arxiv.org/abs/2109.12142) | 用过去同一 UTC 4h 时段的成交量作为异常量基准，报告六个每日决策时点的敏感性。周期性是波动/成交量结论，不是“某时刻买入必赚”的方向信号；4h 无法检验小时内模式。 |
| Cont、Kukanov、Stoikov，*The Price Impact of Order Book Events*，2011 工作稿，2014 Journal of Financial Econometrics | 50 只美股的短时价格变化与最佳买卖盘订单流不平衡有关；普通成交量关系更噪声化。[作者全文](https://arxiv.org/pdf/1011.6402)、[论文记录](https://arxiv.org/abs/1011.6402) | 当前只能构造主动成交不平衡，不能重建含限价单和撤单的 OFI。它是微观结构动机，不是 crypto 收益预测的已验证结论；原论文主要解释同期冲击，不保证次日可预测。 |
| Lim、Zohren、Roberts，*Enhancing Time Series Momentum Strategies Using Deep Neural Networks*，2019 | 直接优化策略收益/Sharpe，并将换手成本纳入训练。其 88 个连续期货合约实验不是加密现货；文中展示成本会显著改变网络结果。[作者全文](https://arxiv.org/html/1904.04912v2) | 借鉴“收益目标必须含交易成本”，不搬用其盈利幅度。增加步数要保留验证选择：原研究也采用验证集、早停及 dropout，未主张训练越久越好。 |
| Bailey、Borwein、López de Prado、Zhu，*The Probability of Backtest Overfitting*，2015 修订稿，2017 发表 | 提出 PBO 与 CSCV，讨论从大量历史候选中挑选赢家造成的过拟合，以及普通保留集在反复选择中的局限。[作者全文](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)、[机构论文记录](https://escholarship.org/uc/item/4w1110bb) | 保存全部候选、失败实验和验证表现；反复看过的 2026 数据不能重新命名为未见测试集。本文未实现 PBO，不能据此宣称模型已通过其检验。 |

## 因子公式与时间约定

下列公式是为本仓库设计的工程假设，除明确说明外，不是对上述论文策略的逐项复现。所有特征在第 `t` 根 K 线收盘后计算，最早在 `O[t+1]` 成交；预测一天持有收益时标签为 `O[t+7] / O[t+1] - 1`。训练与验证之间按标签结束时间清除跨边界样本。

记 `O,H,L,C` 为 OHLC，`V` 为基础币成交量，`Q` 为报价币成交额，`B` 为主动买入基础币量，`BQ` 为主动买入报价币额，`N` 为成交笔数。Binance Kline 返回这些字段；它没有提供每次最优买卖盘变动或撤单事件。[Binance 官方 Kline 字段](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market)

定义 `r[t] = log(C[t]/C[t-1])`，`S_w(x,t) = sum(x[t-w+1:t+1])`。定义严格滞后的波动基准 `sigma[t] = max(std(r[t-180:t], ddof=1), 1e-5)`。分母为零的成交量窗口输出缺失值，不反向填充；除明确给出中性值的退化价格区间外，缺失样本不交易。任何标准化均只用当前训练折拟合，之后冻结；极值裁剪阈值亦只由训练折确定。

| 建议名称 | 精确公式 | 检验问题 |
|---|---|---|
| `reversal_4h` | `-r[t] / sigma[t]` | 最近期冲击是否在下一天部分回补？ |
| `reversal_12h` | `-S_3(r,t) / (sqrt(3)*sigma[t])` | 聚合半天是否比单根 K 线稳定？先与 4h 版本二选一消融。 |
| `momentum_7d` | `S_42(r,t) / (sqrt(42)*sigma[t])` | 在已有 1d 和 30d 之间保留一个周尺度，减少相近趋势窗口。 |
| `taker_imbalance_1d` | `(2*S_6(B,t)-S_6(V,t)) / S_6(V,t)` | 相比现有六个单根买量比例的简单均值，用真实成交量加权是否更好？ |
| `quote_imbalance_1d` | `(2*S_6(BQ,t)-S_6(Q,t)) / S_6(Q,t)` | 主动成交按报价币加权的替代版本；与 base 版本高度近似，先比较替换，不默认同时加入。 |
| `relative_volume_4h` | `log(Q[t] / mean(Q[t-6*j] for j in 1..30))` | 当前成交额相对过去 30 天同一 UTC 时段是否异常？本基准不含当前根。 |
| `volume_return_interaction` | `(r[t]/sigma[t]) * clip(relative_volume_4h[t], -2, 2)` | 放量与低量上涨是否具有不同延续/反转倾向？系数方向由训练决定。 |
| `range_1d` | `sqrt(mean(log(H[s]/L[s])^2 for s in t-5..t)) / sigma[t]` | 已实现日内波动状态能否过滤高成本、不稳定信号？只是状态特征，不规定上涨方向。 |
| `downside_share_4d` | `S_24(min(r,0)^2,t) / S_24(r^2,t)`；分母为零时设 `0.5` | 区分同样波动率下的上行、下行主导状态。 |
| `close_location_1d` | `mean((2*C[s]-H[s]-L[s])/(H[s]-L[s]) for s in t-5..t)`；单根 `H=L` 时该项设 `0` | 收盘位置能否区分持续买压与上影线冲击？它不是订单簿信息。 |

优先只新增 `reversal_4h`、`taker_imbalance_1d`、`relative_volume_4h`、`range_1d`、`downside_share_4d`。其余是明确排队的替代消融，避免一次把所有衍生列堆进模型。成交笔数 `N` 可留作数据质量检查，暂不增加平均单笔金额因子；真实点差、资金费率、链上指标和完整 OFI 都需要当前数据之外的来源。

## 每日频率与成本

“每日评估一次”和“每日成交一次”必须分别显示。以 6 根 K 线为一个决策间隔，可以每日改变仓位，也可以继续持仓；它不保证产生订单。现有三个独立资产策略的订单数应按 `sum(abs(position[t]-position[t-1]))` 统计，首次建仓及回测末端清仓也应计入，但不要把合成末端清仓当作日常交易活跃度。组合全部币种的单边订单/天、每币单边订单/天、完整回合数和持仓比例分别报告。

当前模型每边成本 `c=0.0012`，来自本项目配置，并非所有币安用户的实时费率。若每天完成一次全仓买入及卖出，精确毛收益盈亏平衡为 `1/(1-c)^2 - 1 ≈ 0.24043%`，即约 24.04 bp；成本加倍时约 48.17 bp。这个门槛是按当前乘法扣费逻辑推导，不是收益预测。

为鼓励接近日均一次的真实成交，可在开发阶段给“组合单边订单/天接近 1”一个小的辅助约束，但主目标保持扣费后的收益和回撤。不要通过每天强制卖出再买入相同仓位制造交易数。对于连续仓位模型，同时报告绝对换手与超过最小变动阈值的订单数，避免用很多微小仓位变化冒充有意义的交易。阈值必须事先固定。

可微训练目标的一个本地简化是 `net[t] = position[t]*forward_return[t] - c*abs(position[t]-position[t-1])`，在连续时间片段上优化净收益或净 Sharpe，并加权惩罚回撤/高波动。它借鉴成本正则化思想，最后仍用仓库的逐步乘法扣费回测核算；不能用近似训练损失替代真实回测。该训练思路源自 [Lim 等第 VI-A 节](https://arxiv.org/html/1904.04912v2#S6.SS1)。

## 固定预算的消融与加长训练

| 实验 | 因子与训练改动 | 必须保持相同 |
|---|---|---|
| A0 | 原有 10 因子，改为每日决策 | 数据区间、手续费、滑点、验证折、六个时点偏移 |
| A1 | 删除完全重复的 `reversal_1d`，保留其他原因子 | 同 A0，用于测正则化与冗余影响 |
| A2 | A1 加 `reversal_4h`，另跑 `reversal_12h` 替代 | 训练预算和随机种子 |
| A3 | A2 的 `taker_pressure` 替换为 `taker_imbalance_1d` | 单次只替换这一组 |
| A4 | A3 加 `relative_volume_4h`；再单独比较量价交互 | 同一训练预算，不多扫窗口 |
| A5 | A3 加 `range_1d` 与 `downside_share_4d` | 用于区分波动状态贡献和量价贡献 |
| A6 | 对验证表现稳定的 A3/A4/A5 删去一个高度相关趋势组 | 相关性只能用训练集计算；记录删掉的列 |

对于现有闭式 ridge，重复拟合相同输入不存在有意义的“更多梯度步数”。若增加真正的 CUDA 梯度训练，建议先用线性或很小的 MLP 仓位头；固定随机种子 `7,17,29`，比较 `500/1500/3000` 优化步，在相同模型与样本下保存验证曲线。这个步数网格是工程预算，论文没有证明它适合三种币。先运行短预算筛选因子组，再给少数候选长预算；保持训练数据有序或用连续片段，不能随机打乱后计算相邻仓位换手。

选模先看多个历史验证折的扣费结果、最差折、每币收益、真实日均交易数和成本加倍表现，再看累计收益。分别保存六种 UTC 4h 决策偏移结果和跨种子分布，不根据 2026 结果选择“最好时刻”。记录总搜索次数，展示失败模型；加长训练和反复选参都增加研究自由度，需独立前向数据才能检验最终策略。该多重选择风险由 [Bailey 等](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf) 讨论；这里的前向流程是本项目的实施建议。

本文件仅完成论文研究与实验定义，未新增模型、运行训练或验证上述新因子的盈利能力。完整 OFI、分钟级论文策略、真实交易费率与实盘成交质量未复现。
