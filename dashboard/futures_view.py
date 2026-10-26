import json

import pandas as pd
import streamlit as st


def render(root):
    st.title("U 本位合约研究")
    paths = sorted((root / "research").glob("*/futures_report.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not paths:
        st.info("暂无完整合约实验，训练完成后刷新。")
        return
    names = {path.parent.name: path for path in paths}
    name = st.sidebar.selectbox("合约实验", list(names))
    path = names[name]
    report = json.loads(path.read_text(encoding="utf-8"))
    result = report["exploration_2026"]
    st.caption("BTC / ETH / BNB · USDT 永续 · 多 / 空 / 现金 · 每日决策 · 每币初始资金的 50% 名义仓位")
    if report["selected"].get("cash"):
        st.warning("验证未超过现金：选中策略为空仓。研究候选的正探索收益不代表通过验证。")
    columns = st.columns(4)
    columns[0].metric("选中策略净收益", f"{result['net_return'][0]:+.2%}")
    columns[1].metric("最大回撤", f"{result['max_drawdown'][0]:.2%}")
    columns[2].metric("日均单边交易", f"{result['daily_trade_rate'][0]:.2f}")
    columns[3].metric("双倍成本收益", f"{report['double_cost']['net_return'][0]:+.2%}")
    if "daily_sharpe" in result:
        st.caption(f"24 小时收益年化夏普 {result['daily_sharpe'][0]:.3f} · 年化完整往返 {result['annual_round_trips'][0]:.1f} 次 · 年化单边成交 {result['annual_one_way_trades'][0]:.1f} 笔。短于整年的样本按 365 天折算。")
    st.subheader("选中策略净值")
    curve = pd.read_csv(path.parent / "execution_targets.csv", parse_dates=["execution_time"])
    st.line_chart(curve.set_index("execution_time")[["equity"]])
    st.subheader("验证候选")
    candidates = json.loads((path.parent / "candidates.json").read_text(encoding="utf-8"))
    st.dataframe(pd.DataFrame(candidates)[["group", "threshold", "seed", "step", "train_score", "score", "daily_trade_rate"]].sort_values("score", ascending=False), hide_index=True, width="stretch")
    st.subheader("NautilusTrader 执行记录")
    executions = sorted((root / "research").glob("*/execution_report.json"))
    if executions:
        rows = []
        for execution in executions:
            record = json.loads(execution.read_text(encoding="utf-8"))
            rows.append({"实验": execution.parent.name, "成交数": record["fills"], "净收益": record["net_return"], "资金费 PnL": record["funding_pnl"], "未平仓": record["open_positions"], "拒单或风险错误": len(record["failures"])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("执行回放采用历史开盘价生成事件，当前合约数量规则，7 bp 成本含滑点代理；不等于订单簿成交或交易所强平仿真。标记价缺失的早期资金费结算使用同刻标记价 K 线开盘价估算。")
    with st.expander("奖励与风险假设"):
        st.json(report["protocol"])
