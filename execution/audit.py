import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model_core.config import ROOT, SYMBOLS
from model_core.daily import save_json
from model_core.futures import load_futures


def audit(directory, execution, targets):
    data, arrays = load_futures(directory)
    schedule = pd.read_csv(targets, parse_dates=["execution_time"])
    dates = pd.DatetimeIndex(schedule.execution_time)
    rows = (data.dates + pd.Timedelta(hours=4)).get_indexer(dates)
    if (rows < 0).any() or not (np.diff(rows) == 1).all():
        raise ValueError("Audit targets must match contiguous market history")
    fills = pd.read_csv(execution / "fills.csv")
    grouped = {}
    for _, fill in fills.iterrows():
        timestamp = pd.Timestamp(fill.ts_last).floor("4h")
        grouped.setdefault(timestamp, []).append(fill)
    quantity = np.zeros(3)
    cash, closed, curve = 10000.0, 0, []
    closed_by_year = {}
    end_dates = list(dates) + [dates[-1] + pd.Timedelta(hours=4)]
    for index, date in enumerate(end_dates):
        if index:
            cash -= float(quantity @ arrays[2][rows[index - 1]])
        prices = arrays[0][rows[index]] if index < len(rows) else arrays[1][rows[-1]]
        for fill in grouped.pop(date, []):
            symbol = str(fill.instrument_id).split("-PERP")[0]
            asset = SYMBOLS.index(symbol)
            delta = float(fill.filled_qty) * (1 if fill.side == "BUY" else -1)
            previous = quantity[asset]
            quantity[asset] += delta
            if abs(quantity[asset]) < 1e-10:
                quantity[asset] = 0
            if previous and (not quantity[asset] or previous * quantity[asset] < 0):
                closed += 1
                closed_by_year[str(date.year)] = closed_by_year.get(str(date.year), 0) + 1
            commissions = sum(float(value.split()[0]) for value in ast.literal_eval(fill.commissions))
            cash -= delta * float(fill.avg_px) + commissions
        curve.append(cash + float(quantity @ prices))
    if grouped or np.any(quantity):
        raise ValueError("Unprocessed fills or unclosed positions in audit")
    reported = json.loads((execution / "execution_report.json").read_text(encoding="utf-8"))
    if abs(curve[-1] - reported["final_balance"]) > 0.05:
        raise ValueError("Independent equity does not reconcile with NautilusTrader balance")
    equity = pd.Series(curve, index=end_dates, name="equity")
    daily = equity.resample("1D").last()
    returns = daily / daily.shift(1, fill_value=10000) - 1
    deviation = returns.std(ddof=0)
    sharpe = float(returns.mean() / deviation * np.sqrt(365)) if deviation > 1e-12 else 0.0
    years = (end_dates[-1] - end_dates[0]).total_seconds() / (365 * 86400)
    result = {"daily_sharpe_utc": sharpe, "risk_free_rate": 0, "annualization_days": 365, "complete_round_trips": closed, "annual_round_trips": closed / years, "fills": len(fills), "annual_fills": len(fills) / years, "net_return": curve[-1] / 10000 - 1, "target_passed": sharpe > 2 and closed / years > 300, "fully_observed_calendar_year": years >= 1, "years_observed": years, "balance_reconciled": True}
    complete_years = [year for year in range(end_dates[0].year, end_dates[-1].year + 1) if end_dates[0] <= pd.Timestamp(f"{year}-01-01", tz="UTC") and end_dates[-1] >= pd.Timestamp(f"{year + 1}-01-01", tz="UTC")]
    result.update({"calendar_year_round_trips": closed_by_year, "complete_calendar_years": complete_years, "fully_observed_calendar_year": bool(complete_years)})
    save_json(execution / "audited_metrics.json", result)
    equity.to_csv(execution / "audited_equity.csv", index_label="time")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "binance_usdm")
    parser.add_argument("--execution", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.data_dir, args.execution, args.targets)))
