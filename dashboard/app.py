import json
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "ridge": "滚动岭回归", "rules": "单因子搜索", "risk": "阈值与止损",
    "online": "动态因子选择", "per_asset": "分品种选参", "policy": "收益优化",
    "balanced": "半年均衡训练", "daily": "每日交易研究",
}
COLORS = ["#FF9D28", "#47D7AC", "#69A9FF", "#DDA6ED"]


def load_reports():
    reports, errors = {}, []
    paths = sorted((ROOT / "research").glob("*/report.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in paths:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            adaptive = "exploration_2026" in report
            selected = report["selected"]
            reports[path.parent.name] = {
                "path": path, "raw": report, "selected": selected,
                "result": report["exploration_2026"] if adaptive else report["test"],
                "baseline": report["buy_hold"] if adaptive else report["test_buy_and_hold"],
                "stress": report["double_cost"] if adaptive else report["test_double_cost"],
                "symbols": selected["symbols"], "family": selected.get("family", "历史基线"),
            }
        except (OSError, ValueError, KeyError) as error:
            errors.append(f"{path.parent.name}: {error}")
    return reports, errors


@st.fragment(run_every="3s")
def training_status():
    paths = sorted((ROOT / "research").glob("*/progress.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not paths:
        st.caption("训练状态 · 暂无运行中的每日训练任务；下方可查看已完成实验。")
        return
    try:
        progress = json.loads(paths[0].read_text(encoding="utf-8"))
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(progress.get("updated_at", datetime.fromtimestamp(paths[0].stat().st_mtime, timezone.utc).isoformat()))).total_seconds()
        state = progress["status"]
        labels = {"training": "CUDA 训练中", "validating": "验证中", "complete": "训练完成", "failed": "训练失败"}
        text = f"{labels.get(state, state)} · {paths[0].parent.name} · {progress.get('feature_group', '')} · 种子 {progress.get('seed', '—')}"
        st.progress(min(1.0, max(0.0, progress.get("fraction", progress.get("completed", 0) / max(1, progress.get("total", 1))))), text=text)
        if "completed" in progress:
            st.caption(f"已完成 {progress['completed']} / {progress['total']} 组模型")
        else:
            st.caption(f"迭代 {progress.get('generation', 0):,} / {progress.get('generations', 0):,} · 已评估 {progress.get('evaluations', 0):,} 组权重 · 耗时 {progress.get('elapsed_seconds', 0):.1f} 秒")
        if state in ("training", "validating") and age > 120:
            st.warning("训练进度超过两分钟未更新，请检查训练进程或日志。")
        if state == "failed":
            st.error(progress.get("error", "训练未完成；已有实验记录仍可查看。"))
    except (OSError, ValueError, KeyError) as error:
        st.warning(f"无法读取训练状态：{error}")


def line_chart(frame, value, title, height=320):
    chart = alt.Chart(frame).mark_line(strokeWidth=2).encode(
        x=alt.X("时间:T", title=None),
        y=alt.Y(f"{value}:Q", title=title, scale=alt.Scale(zero=False)),
        color=alt.Color("序列:N", scale=alt.Scale(range=COLORS), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("时间:T"), "序列:N", alt.Tooltip(f"{value}:Q", format=".4f")],
    ).properties(height=height).interactive()
    st.altair_chart(chart, width="stretch")


st.set_page_config(page_title="AlphaGPT | 研究终端", layout="wide", initial_sidebar_state="expanded")
from dashboard.terminal import theme
from dashboard.workbench import orderflow_results, render as render_workbench

theme()
st.sidebar.title("AlphaGPT")
st.sidebar.caption("BINANCE RESEARCH TERMINAL")
page = st.sidebar.radio("工作区", ["训练工作台", "订单流研究", "历史回测"], key="workspace")
st.sidebar.divider()
if page == "训练工作台":
    render_workbench(ROOT)
    st.stop()
if page == "订单流研究":
    orderflow_results(ROOT)
    st.stop()
market = st.sidebar.radio("市场", ["现货", "U 本位合约"])
if market == "U 本位合约":
    from dashboard.futures_view import render

    render(ROOT)
    st.stop()
reports, errors = load_reports()
with st.sidebar:
    if st.button("刷新实验", width="stretch"):
        st.rerun()
    if not reports:
        st.info("暂无完整报告。运行 README 中的训练命令后刷新。")
        st.stop()
    experiment = st.selectbox("研究实验", list(reports))
    capital = st.number_input("模拟初始资金 / USDT", min_value=100.0, value=10000.0, step=1000.0)
    st.divider()
    st.write("BTC / ETH / BNB")
    st.caption("4 小时行情 · CUDA 训练\n\n单边成本 12 bp · 现货做多 / 现金")
    st.caption("组合日均单边交易 = 三币种仓位变化次数之和 ÷ 天数。一次完整买卖计两次。")
item = reports[experiment]
raw, selected, result = item["raw"], item["selected"], item["result"]
st.title("币安因子研究")
st.caption(f"{LABELS.get(item['family'], item['family'])} · {experiment} · {len(reports)} 份完整实验")
training_status()
if errors:
    with st.expander(f"{len(errors)} 份报告读取异常"):
        st.write(errors)
try:
    curve = pd.read_csv(item["path"].parent / "test_equity.csv", parse_dates=["signal_time", "return_end_time"])
except (OSError, ValueError) as error:
    st.error(f"净值文件无法读取：{error}。请重新生成该实验报告。")
    st.stop()
days = len(curve) / 6
rate = result["one_way_trades"] / days
st.caption(f"探索区间 {curve['signal_time'].iloc[0]:%Y-%m-%d} — {curve['return_end_time'].iloc[-1]:%Y-%m-%d} UTC · 2026 年已反复用于研究，不能作为新的独立留出集。")
metrics = st.columns(4)
metrics[0].metric("扣费后净收益", f"{result['net_return']:+.2%}", f"{result['net_return'] * capital:+,.2f} USDT", delta_color="off")
metrics[1].metric("最大回撤", f"{result['max_drawdown']:.2%}")
metrics[2].metric("组合日均单边交易", f"{rate:.2f}", f"共 {result['one_way_trades']:.0f} 次", delta_color="off")
metrics[3].metric("双倍成本净收益", f"{item['stress']['net_return']:+.2%}")
performance, training, factors, archive = st.tabs(["策略表现", "训练与消融", "因子研究", "实验档案"])
with performance:
    st.subheader("组合净值")
    plot = curve[["return_end_time", "equity", "buy_hold_equity"]].rename(columns={"return_end_time": "时间", "equity": "策略", "buy_hold_equity": "买入持有"})
    plot = plot.set_index("时间").resample("1D").last().dropna().reset_index()
    line_chart(plot.melt("时间", var_name="序列", value_name="净值"), "净值", "起始净值 = 1")
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("月度收益")
        monthly = curve.set_index("return_end_time")["equity"].resample("ME").last()
        monthly = (monthly / monthly.shift(1, fill_value=1) - 1).rename("收益").reset_index()
        monthly["月份"] = monthly["return_end_time"].dt.strftime("%Y-%m")
        chart = alt.Chart(monthly).mark_bar().encode(x=alt.X("月份:N", title=None), y=alt.Y("收益:Q", axis=alt.Axis(format="%")), color=alt.condition(alt.datum.收益 >= 0, alt.value(COLORS[1]), alt.value("#E89A95")), tooltip=["月份", alt.Tooltip("收益", format=".2%")]).properties(height=220)
        st.altair_chart(chart, width="stretch")
    with right:
        st.subheader("品种表现")
        assets = pd.DataFrame({"品种": item["symbols"], "净收益": result["asset_returns"], "盈利 / USDT": [value * capital / 3 for value in result["asset_returns"]]})
        st.dataframe(assets, hide_index=True, column_config={"净收益": st.column_config.NumberColumn(format="percent"), "盈利 / USDT": st.column_config.NumberColumn(format="%.2f")}, width="stretch")
        st.caption(f"持仓时间占比 {result['exposure']:.1%} · 日收益 Sharpe {result['daily_sharpe']:.2f}。各币种使用等额初始资金，独立复利。")
    st.subheader("仓位与交易记录")
    position_columns = [f"{symbol}_position" for symbol in item["symbols"]]
    positions = curve[position_columns].copy()
    positions.columns = item["symbols"]
    changes = positions.diff().fillna(positions.iloc[0])
    events = []
    for i, row in changes.iterrows():
        for symbol, change in row.items():
            if change:
                events.append({"成交时间 UTC": curve.loc[i, "signal_time"] + pd.Timedelta(hours=4), "品种": symbol, "动作": "买入" if change > 0 else "卖出", "类型": "信号调仓"})
    for symbol, position in positions.iloc[-1].items():
        if position:
            events.append({"成交时间 UTC": curve["return_end_time"].iloc[-1], "品种": symbol, "动作": "卖出", "类型": "期末平仓"})
    if events:
        st.dataframe(pd.DataFrame(events).sort_values("成交时间 UTC", ascending=False), hide_index=True, height=260, width="stretch")
    else:
        st.info("该实验选中现金，区间内没有交易。")
    st.download_button("下载净值与仓位 CSV", curve.to_csv(index=False).encode("utf-8-sig"), file_name=f"{experiment}_equity.csv", mime="text/csv")
with training:
    st.subheader("验证表现与因子消融")
    folds = selected.get("validation", {}).get("folds", [])
    if folds:
        st.dataframe(pd.DataFrame([{"验证段": label, "净收益": fold["net_return"], "回撤": fold["max_drawdown"]} for label, fold in zip(("2024 H1", "2024 H2", "2025 H1", "2025 H2"), folds)]), hide_index=True, column_config={"净收益": st.column_config.NumberColumn(format="percent"), "回撤": st.column_config.NumberColumn(format="percent")}, width="stretch")
    if "ablations" in raw:
        st.dataframe(pd.DataFrame(raw["ablations"]), hide_index=True, width="stretch")
    history_path = item["path"].parent / "training_history.csv"
    if history_path.exists():
        history = pd.read_csv(history_path)
        chart = alt.Chart(history).mark_line().encode(x=alt.X("generation:Q", title="迭代步数"), y=alt.Y("best_fitness:Q", title="训练目标分数"), color=alt.Color("trial:N", title="训练配置"), tooltip=["trial", "generation", "best_fitness"]).properties(height=300)
        st.altair_chart(chart, width="stretch")
    else:
        st.caption("该历史实验未保存逐步训练曲线；新的每日训练会记录步数和候选评分。")
    diagnostics = raw.get("robustness")
    if diagnostics:
        st.subheader("执行时点敏感性")
        st.caption(f"{diagnostics['phase_positive_count']}/{len(diagnostics['phase_offsets'])} 个偏移盈利 · 中位收益 {diagnostics['phase_median_return']:+.2%} · 延迟 4 小时后 {diagnostics['one_bar_execution_delay']['net_return']:+.2%}")
        st.bar_chart(pd.DataFrame(diagnostics["phase_offsets"]).set_index("offset_bars"), color=COLORS[0], height=200)
    with st.expander("搜索配置与锁定参数"):
        st.json(raw.get("protocol", raw.get("assumptions", {})))
        st.json(selected, expanded=False)
with factors:
    st.subheader("当前因子组合")
    config = selected.get("config", selected.get("parameters", {}))
    names = selected.get("features", [])
    weights = config.get("weights", [])
    if len(weights) == len(names) + 1:
        frame = pd.DataFrame({"因子": names, "标准化权重": weights[:-1]})
        st.dataframe(frame, hide_index=True, width="stretch")
        st.caption(f"偏置 {weights[-1]:.4f}。权重反映标准化后的线性得分，不等于因子独立贡献或因果关系。")
    else:
        st.write(names)
        st.caption("该模型使用规则或动态选择，精确参数见训练页。")
    paper_path = ROOT / "research" / "papers_daily_factors.md"
    if paper_path.exists():
        st.markdown(paper_path.read_text(encoding="utf-8"))
    else:
        st.info("论文研究正在整理，完成后会显示来源、公式与增减因子依据。")
with archive:
    st.subheader("全部实验对比")
    rows = []
    for name, record in reports.items():
        outcome = record["result"]
        rows.append({"实验": name, "方法": LABELS.get(record["family"], record["family"]), "净收益": outcome["net_return"], "最大回撤": outcome["max_drawdown"], "双倍成本收益": record["stress"]["net_return"], "单边交易数": outcome["one_way_trades"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={key: st.column_config.NumberColumn(format="percent") for key in ("净收益", "最大回撤", "双倍成本收益")}, width="stretch")
    st.download_button("下载当前实验报告", json.dumps(raw, indent=2, ensure_ascii=False), file_name=f"{experiment}_report.json", mime="application/json")
st.caption("研究回测 · 不连接账户、不下单。所有展示值来自已保存的实验记录。")
