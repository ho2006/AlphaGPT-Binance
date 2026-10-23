import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .backtest import backtest, summarize
from .config import DATA_DIR, FEATURE_NAMES, ROOT, SYMBOLS
from .data_loader import load_data


def fit_ridge(design, target, strength):
    if design.device.type != "cuda":
        raise RuntimeError("Training requires CUDA")
    if not torch.isfinite(design).all() or not torch.isfinite(target).all() or strength <= 0:
        raise ValueError("Invalid ridge training inputs")
    gram = design.T @ design / len(target)
    rhs = design.T @ target / len(target)
    penalty = torch.eye(gram.shape[0], device=design.device, dtype=design.dtype) * strength
    penalty[-1, -1] = 0
    return torch.linalg.solve(gram + penalty, rhs)


def build_candidates(data, train_end):
    x = torch.tensor(data.features, dtype=torch.float64, device="cuda")
    mean = x[:train_end].mean(dim=(0, 1))
    std = x[:train_end].std(dim=(0, 1)).clamp_min(1e-6)
    z = ((x - mean) / std).clamp(-5, 5)
    z = torch.cat((z, torch.ones_like(z[..., :1])), dim=-1)
    candidates = []
    for horizon in (6, 24, 72):
        end = train_end - horizon - 1
        locations = data.indices[:end]
        target = data.opens[locations + 1 + horizon] / data.opens[locations + 1] - 1
        y = torch.tensor(target, dtype=torch.float64, device="cuda").reshape(-1)
        design = z[:end].reshape(-1, z.shape[-1])
        for strength in (0.01, 0.1, 1.0, 10.0):
            weights = fit_ridge(design, y, strength)
            prediction = z @ weights
            scale = prediction[:end].std().clamp_min(1e-6)
            prediction = prediction / scale
            for threshold in (0.0, 0.5, 1.0):
                candidates.append({
                    "name": f"ridge_h{horizon}_l{strength}_t{threshold}",
                    "prediction": prediction,
                    "threshold": threshold,
                    "parameters": {"weights": weights.tolist(), "prediction_scale": scale.item(), "horizon": horizon, "ridge": strength},
                })
    for i, window in enumerate((6, 24, 72, 180)):
        candidates.append({"name": f"momentum_{window}", "prediction": x[..., i], "threshold": 0.0, "parameters": {"feature": FEATURE_NAMES[i]}})
    candidates.append({"name": "trend_combination", "prediction": x[..., 4:7].mean(dim=-1), "threshold": 0.0, "parameters": {"features": list(FEATURE_NAMES[4:7]), "weights": [1 / 3] * 3}})
    candidates.append({"name": "cash", "prediction": torch.zeros_like(x[..., 0]), "threshold": 0.0, "parameters": {}})
    return candidates, mean, std


def write_report(report, directory):
    test = report["test"]
    rows = [
        "# Binance CUDA factor research",
        "",
        f"Data: {report['data_start']} to {report['data_end']} (UTC signal timestamps).",
        f"Selected on validation only: {report['selected']['name']}.",
        "",
        "| Metric | Held-out test |",
        "|---|---:|",
        f"| Net return | {test['net_return']:.2%} |",
        f"| Maximum drawdown | {test['max_drawdown']:.2%} |",
        f"| Daily Sharpe (365 days) | {test['daily_sharpe']:.3f} |",
        f"| PnL on 10,000 USDT | {report['test_pnl_usdt']:+.2f} USDT |",
        f"| Buy and hold return | {report['test_buy_and_hold']['net_return']:.2%} |",
        f"| Double-cost return | {report['test_double_cost']['net_return']:.2%} |",
        "",
        "| Symbol | Test net return |",
        "|---|---:|",
    ]
    rows.extend(f"| {symbol} | {value:.2%} |" for symbol, value in zip(SYMBOLS, test["asset_returns"]))
    rows.extend([
        "",
        "Spot long/cash only, no leverage. Three independent sleeves start with equal capital.",
        "Signals use closed candles; entry at next open; daily decisions held for six 4h bars.",
        "Assumed one-way fee 10 bp plus slippage 2 bp, including final liquidation.",
        "2023–2024 training, 2025 validation, 2026 held out. One boundary bar is purged.",
        "42 candidates were compared on validation; test outcomes did not choose parameters.",
        "The cash candidate can win. Positive backtest PnL is not a guarantee of future profit.",
        "No account-specific fees, market-impact calibration, live order execution or forward paper trading were tested.",
        "",
    ])
    (directory / "report.md").write_text("\n".join(rows), encoding="utf-8")


def run(data_dir, output_dir):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch is required")
    if output_dir.exists():
        raise FileExistsError("Use a new output directory to preserve the prior experiment")
    started = time.perf_counter()
    data = load_data(data_dir)
    dates = data.dates
    train_end = int(dates.searchsorted(pd.Timestamp("2025-01-01", tz="UTC")))
    validation_end = int(dates.searchsorted(pd.Timestamp("2026-01-01", tz="UTC")))
    if min(train_end, validation_end - train_end, len(dates) - validation_end) < 180:
        raise ValueError("Each split must contain at least 180 bars")
    candidates, mean, std = build_candidates(data, train_end)
    returns = torch.tensor(data.returns, dtype=torch.float64, device="cuda")
    selection = []
    for candidate in candidates:
        prediction, threshold = candidate["prediction"], candidate["threshold"]
        train = backtest(prediction[:train_end - 1], returns[:train_end - 1], threshold)
        validation = backtest(prediction[train_end:validation_end - 1], returns[train_end:validation_end - 1], threshold)
        selection.append({"name": candidate["name"], "train": summarize(train), "validation": summarize(validation)})
    best = max(range(len(candidates)), key=lambda i: selection[i]["validation"]["fitness"])
    chosen = candidates[best]
    lock = {
        "name": chosen["name"], "parameters": chosen["parameters"], "threshold": chosen["threshold"],
        "mean": mean.tolist(), "std": std.tolist(), "features": list(FEATURE_NAMES), "symbols": SYMBOLS,
        "rebalance_bars": 6, "selection": "maximum validation log equity minus half max drawdown",
        "candidate_count": len(candidates), "data_sha256": data.hashes,
    }
    output_dir.mkdir(parents=True)
    model_path = output_dir / "selected_model.json"
    model_path.write_text(json.dumps(lock, indent=2, allow_nan=False), encoding="utf-8")
    prediction = chosen["prediction"][validation_end:]
    test_returns = returns[validation_end:]
    test = backtest(prediction, test_returns, chosen["threshold"])
    stress = backtest(prediction, test_returns, chosen["threshold"], cost=0.0024)
    baseline = backtest(torch.ones_like(test_returns), test_returns)
    curve = pd.DataFrame({
        "signal_time": dates[validation_end:],
        "return_end_time": dates[validation_end:] + pd.Timedelta(hours=8),
        "equity": test["equity"].cpu().numpy(),
        "buy_hold_equity": baseline["equity"].cpu().numpy(),
    })
    for i, symbol in enumerate(SYMBOLS):
        curve[f"{symbol}_equity"] = test["asset_equity"][:, i].cpu().numpy()
        curve[f"{symbol}_position"] = test["position"][:, i].cpu().numpy()
    curve.to_csv(output_dir / "test_equity.csv", index=False)
    monthly = curve.set_index("return_end_time")["equity"].resample("ME").last()
    monthly_return = monthly / monthly.shift(1, fill_value=1.0) - 1
    report = {
        "symbols": SYMBOLS, "source": "Binance Spot /api/v3/klines", "sha256": data.hashes,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "data_start": str(dates[0]), "data_end": str(dates[-1]), "raw_rows_per_symbol": data.raw_rows,
        "rows_per_symbol_after_warmup": len(dates),
        "split": {"train_last_signal": str(dates[train_end - 2]), "validation_first_signal": str(dates[train_end]), "validation_last_signal": str(dates[validation_end - 2]), "test_first_signal": str(dates[validation_end])},
        "assumptions": {"market": "spot long/cash, no leverage", "allocation": "three independent equal-initial-capital sleeves", "one_way_fee_bps": 10, "one_way_slippage_bps": 2, "initial_capital_usdt": 10000},
        "selected": lock, "selected_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "candidates_train_validation": selection,
        "test": summarize(test), "test_double_cost": summarize(stress), "test_buy_and_hold": summarize(baseline),
        "test_monthly_returns": {str(key): value for key, value in monthly_return.items()},
        "test_pnl_usdt": test["net_return"].item() * 10000,
        "passed_positive_test_pnl": bool(test["net_return"].item() > 0),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    write_report(report, output_dir)
    print(json.dumps({key: report[key] for key in ("test", "test_double_cost", "test_buy_and_hold", "test_pnl_usdt", "elapsed_seconds")}, indent=2))
    print("Selected:", chosen["name"])
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research" / "binance_20261023")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
