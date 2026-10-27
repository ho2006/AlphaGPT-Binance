import json
from datetime import date, datetime, timedelta, timezone

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import jobs
from dashboard.terminal import masthead


STATUS = {"starting": "准备中", "running": "运行中", "completed": "已完成", "failed": "失败", "cancelled": "已停止", "interrupted": "意外中断", "orphaned": "等待后台退出"}


def datasets(root):
    rows = {}
    for path in sorted((root / "data").glob("*/manifest.json"), reverse=True):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            if item.get("market") == "binance_usdm" and item.get("complete"):
                rows[path.parent.name] = item
        except (OSError, ValueError):
            continue
    return rows


def flow_inventory(root):
    database = root / "data" / "orderflow.duckdb"
    if not database.exists():
        return [], "尚未导入订单流，先在数据面板选择日期并更新。"
    try:
        import duckdb

        with duckdb.connect(str(database), read_only=True) as con:
            rows = con.execute("SELECT symbol,min(day),max(day),count(*),sum(rows) FROM imports GROUP BY symbol ORDER BY symbol").fetchall()
        return rows, None
    except Exception:
        return [], "订单流数据库正在被占用或无法读取；等待数据任务完成后刷新。"


def begin(kind, params, title):
    try:
        job = jobs.launch(kind, params, title)
        st.session_state["job_log_selection"] = job["id"]
        st.session_state["job_notice"] = f"已启动 {title}。可在任务监控中查看进度。"
        st.rerun()
    except Exception as error:
        st.error(f"启动失败：{error}")


@st.fragment(run_every="2s")
def monitor():
    active = jobs.active_job()
    rows = jobs.history()
    st.subheader("任务监控")
    if not rows:
        st.info("队列空闲。提交左上方训练表单或更新数据后，进度和日志会显示在这里。")
        return
    names = {row["id"]: row for row in rows}
    selected = st.selectbox("任务记录", list(names), format_func=lambda key: f"{STATUS.get(names[key]['status'], names[key]['status'])} · {names[key]['title']} · {key}", key="job_log_selection")
    job = names[selected]
    a, b = st.columns([5, 1])
    a.caption(f"{STATUS.get(job['status'], job['status'])} · 创建于 {job['created_at'][:19].replace('T', ' ')} UTC · 每 2 秒刷新")
    if active and active.get("id") == selected and active.get("status") != "orphaned":
        if b.button("停止任务", key="stop_job", width="stretch"):
            jobs.cancel(selected)
            st.warning("已请求停止。已提交的数据保留，未完成实验不会显示为成功。")
    if job.get("error"):
        st.error(job["error"])
    fraction = 1.0 if job["status"] == "completed" else 0.0
    detail = STATUS.get(job["status"], job["status"])
    if job.get("output"):
        from pathlib import Path

        progress_path = Path(job["output"]) / "progress.json"
        if progress_path.exists():
            try:
                value = json.loads(progress_path.read_text(encoding="utf-8"))
                fraction = value.get("fraction", value.get("completed", 0) / max(1, value.get("total", 1)))
                detail += f" · {value.get('latest', value.get('feature_group', ''))}"
                if "completed" in value:
                    detail += f" · {value['completed']} / {value['total']} 组"
            except (ValueError, OSError):
                pass
    st.progress(min(1.0, max(0.0, fraction)), text=detail)
    log = jobs.log_tail(selected)
    st.code(log or "任务已启动，等待首条输出…", language="text")
    if job["status"] == "completed" and job["kind"].endswith("train"):
        st.success(f"实验已保存：{job['output_name']}。在侧栏进入对应研究页面查看。")
    with st.expander("任务参数与历史"):
        st.json(job["params"])
        st.dataframe(pd.DataFrame([{"任务": x["title"], "状态": STATUS.get(x["status"], x["status"]), "时间 UTC": x["created_at"][:19], "输出": x.get("output_name")} for x in rows]), hide_index=True, width="stretch")


def render(root):
    masthead("AlphaGPT / 训练工作台")
    busy = jobs.active_job()
    inventory, issue = flow_inventory(root)
    available = datasets(root)
    today = datetime.now(timezone.utc).date()
    first = max(row[1] for row in inventory) if len(inventory) == 3 else today - timedelta(days=28)
    end = min(row[2] for row in inventory) + timedelta(days=1) if len(inventory) == 3 else today
    coverage_days = max(0, (end-first).days) if len(inventory) == 3 else None
    validation = first + timedelta(days=(end-first).days//2)
    test = validation + timedelta(days=(end-validation).days//2)
    summary = st.columns(4)
    summary[0].metric("任务队列", "运行中" if busy else "空闲")
    summary[1].metric("已入库成交", f"{sum(row[4] for row in inventory)/1000000:.2f} M" if inventory else "—")
    summary[2].metric("共同日期跨度", str(coverage_days) + " 天" if coverage_days is not None else "—")
    summary[3].metric("合约数据快照", str(len(available)))
    if coverage_days is not None and coverage_days < 10:
        st.warning("订单流共同日期跨度不足 10 天，请先补充数据，再划分训练、验证和探索区间。")
    if st.session_state.get("job_notice"):
        st.success(st.session_state.pop("job_notice"))
    if busy:
        st.info(f"{busy.get('title', '后台任务')} 正在运行。完成后点击“刷新状态”创建下一项任务。")
    if st.button("刷新状态", key="refresh_workspace"):
        st.rerun()
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.subheader("启动新的训练")
        family = st.radio("训练方式", ["订单流 + 循环推理", "合约因子搜索"], horizontal=True, key="train_family")
        with st.form("launch_training"):
            source = st.selectbox("合约训练数据", list(available), disabled=not available)
            if family == "订单流 + 循环推理":
                c1, c2 = st.columns(2)
                train_start = c1.date_input("训练开始 · UTC", first, key="train_start")
                validation_start = c2.date_input("验证开始 · UTC", validation, key="validation_start")
                test_start = c1.date_input("探索开始 · UTC", test, key="test_start")
                train_end = c2.date_input("结束日期 · 不含当日", end, key="train_end")
                epochs = c1.number_input("训练轮数", min_value=1, max_value=2000, value=40, step=20)
                seed_count = c2.selectbox("随机种子数量", [3, 1], format_func=lambda n: f"{n} 个种子 / {n*8} 组模型")
                window = c1.selectbox("订单流窗口 / 分钟", [15, 30, 60, 120, 240], index=2)
                hold = c2.selectbox("决策间隔 / 小时", [4, 12, 24], index=1)
                st.caption("对照：原因子 / 订单流 / 融合线性 / GRU / 循环 1、2、4 轮 / 四层模型。验证选参后再计算探索收益。")
            else:
                c1, c2 = st.columns(2)
                generations = c1.number_input("搜索代数", min_value=16, max_value=2048, value=512, step=64)
                population = c2.selectbox("每代候选数", [64, 128, 256, 512], index=1)
                hold = c1.selectbox("决策间隔 / 小时", [4, 12, 24], index=1)
                st.caption("优化扣费夏普，固定 2021–2023 训练、2024–2025 验证，2026 探索；数据需覆盖这些区间。")
            submitted = st.form_submit_button("启动 CUDA 训练", type="primary", width="stretch", disabled=bool(busy) or not available)
        if submitted:
            if family == "订单流 + 循环推理":
                params = {"dataset": source, "start": str(train_start), "validation_start": str(validation_start), "test_start": str(test_start), "end": str(train_end), "epochs": epochs, "seeds": [11, 29, 47][:seed_count], "window": window, "hold": hold//4}
                begin("orderflow_train", params, "订单流与循环模型训练")
            else:
                begin("futures_train", {"dataset": source, "generations": generations, "population": population, "hold": hold//4}, "合约因子 CUDA 搜索")
    with right:
        st.subheader("更新训练数据")
        mode = st.radio("数据类型", ["订单流增量", "合约新快照"], horizontal=True, key="data_mode")
        with st.form("update_data"):
            default_start = end if inventory and end < today else today-timedelta(days=7)
            begin_date = st.date_input("下载开始 · UTC", default_start if mode == "订单流增量" else date(2021, 1, 1), key="download_start_" + mode)
            end_date = st.date_input("下载结束 · 不含当日", today, key="download_end_" + mode)
            if mode == "订单流增量":
                st.caption("BTC / ETH / BNB 聚合成交。校验官方归档，跳过已提交日期，写入 DuckDB。")
            else:
                st.caption("创建新的四小时价格、标记价及资金费快照。完成后可在训练表单选择；已有快照保留。")
            update = st.form_submit_button("更新数据", width="stretch", disabled=bool(busy))
        if update:
            begin("orderflow_data" if mode == "订单流增量" else "futures_data", {"start": str(begin_date), "end": str(end_date)}, mode)
        if issue:
            st.caption(issue)
        if inventory:
            st.dataframe(pd.DataFrame([{"品种": symbol.replace("USDT", ""), "最近日期": str(last), "天数": days, "成交 / 百万": round(count/1000000, 2)} for symbol, _, last, days, count in inventory]), hide_index=True, width="stretch")
        if available:
            latest = available.get(source, next(iter(available.values())))
            st.caption(f"所选合约快照：{pd.to_datetime(latest['start_ms'], unit='ms', utc=True):%Y-%m-%d} → {pd.to_datetime(latest['end_ms'], unit='ms', utc=True):%Y-%m-%d} UTC（不含结束时点）")
    st.divider()
    monitor()
    st.html('<div class="terminal-foot">本地研究工作台 · 一次运行一个任务 · 所有训练输出写入新实验目录 · 交易指标来自历史回放</div>')


def orderflow_results(root):
    masthead("AlphaGPT / 订单流研究")
    paths = sorted((root / "research").glob("*/orderflow_report.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not paths:
        st.info("暂无订单流训练结果。进入训练工作台启动第一轮实验。")
        return
    names = {path.parent.name: path for path in paths}
    name = st.selectbox("订单流实验", list(names))
    try:
        report = json.loads(names[name].read_text(encoding="utf-8"))
        result, protocol = report["selected_exploration"], report["protocol"]
        curve = pd.read_csv(names[name].parent / "execution_targets.csv", parse_dates=["execution_time"])
    except (OSError, ValueError, KeyError) as error:
        st.error(f"实验尚未完整或无法读取：{error}")
        return
    st.caption(f"{protocol['test_start']} → {protocol['end_exclusive']} UTC · 探索数据 · {report['selected']['candidate']} · {'选择现金' if report['selected']['cash'] else '研究候选'}")
    columns = st.columns(4)
    for col, label, value in zip(columns, ["探索净收益", "最大回撤", "完整往返", "双倍成本收益"], [f"{result['net_return'][0]:+.2%}", f"{result['max_drawdown'][0]:.2%}", str(result['round_trips'][0]), f"{report['double_cost']['net_return'][0]:+.2%}"]):
        col.metric(label, value)
    st.caption("短样本夏普和年化频率不能说明全年达标。下方模型在同一探索区间比较，正式选择只使用验证结果。")
    st.subheader("组合净值")
    chart = alt.Chart(curve).mark_line(color="#ff9d28", strokeWidth=2).encode(x=alt.X("execution_time:T", title="UTC"), y=alt.Y("equity:Q", title="组合净值", scale=alt.Scale(zero=False)), tooltip=["execution_time:T", alt.Tooltip("equity:Q", format=".4f")]).properties(height=260)
    st.altair_chart(chart, width="stretch")
    st.subheader("模型对照")
    rows = [{"模型": x["id"], "循环轮数": x["cycles"], "验证收益": x["validation"]["net_return"][0], "探索收益": x["exploration"]["net_return"][0], "往返": x["exploration"]["round_trips"][0], "参数量": x["parameters"]} for x in report["candidates"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={key: st.column_config.NumberColumn(format="percent") for key in ("验证收益", "探索收益")})
    st.download_button("下载实验报告", json.dumps(report, ensure_ascii=False, indent=2), file_name=f"{name}.json", mime="application/json")
