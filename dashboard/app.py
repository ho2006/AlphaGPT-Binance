import json
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="Binance Factor Research", layout="wide")
st.title("Binance Factor Research")
root = Path(__file__).resolve().parents[1]
reports = sorted((root / "research").glob("*/report.json"))
if not reports:
    st.info("Run python -m model_core.engine to generate a research report.")
    st.stop()
selected = st.selectbox("Experiment", reports, format_func=lambda path: path.parent.name)
report = json.loads(selected.read_text(encoding="utf-8"))
st.caption(f"BTC / ETH / BNB · 4h spot · CUDA · {report['selected']['name']}")
a, b, c, d = st.columns(4)
a.metric("Test net return", f"{report['test']['net_return']:.2%}")
b.metric("Test max drawdown", f"{report['test']['max_drawdown']:.2%}")
c.metric("Buy and hold", f"{report['test_buy_and_hold']['net_return']:.2%}")
d.metric("Double-cost return", f"{report['test_double_cost']['net_return']:.2%}")
st.caption("2023–2024 training / 2025 validation / 2026 held-out test. Costs: 10 bp fees + 2 bp slippage per side.")
curve = pd.read_csv(selected.parent / "test_equity.csv", parse_dates=["return_end_time"])
st.line_chart(curve.set_index("return_end_time")[["equity", "buy_hold_equity"]])
st.subheader("Test asset returns")
st.dataframe(pd.DataFrame({"symbol": report["symbols"], "net_return": report["test"]["asset_returns"]}), hide_index=True)
st.subheader("Validation selection")
st.dataframe(pd.DataFrame([{"name": row["name"], **{key: row["validation"][key] for key in ("net_return", "max_drawdown", "fitness")}} for row in report["candidates_train_validation"]]).sort_values("fitness", ascending=False), hide_index=True)
st.subheader("Locked model")
st.json(report["selected"])
st.caption("Research backtest only. No live orders or account access. Historical PnL does not establish future profitability.")
