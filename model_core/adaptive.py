import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .backtest import backtest, summarize
from .config import DATA_DIR, FEATURE_NAMES, ROOT, SYMBOLS
from .data_loader import load_data
from .engine import fit_ridge


@torch.no_grad()
def rolling_predictions(data, window_days, horizon, strength):
    features = torch.tensor(data.features, dtype=torch.float64, device="cuda")
    prediction = torch.zeros(features.shape[:2], dtype=torch.float64, device="cuda")
    snapshots = []
    months = data.dates.strftime("%Y-%m")
    boundaries = np.r_[0, np.flatnonzero(months[1:] != months[:-1]) + 1, len(months)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        end = int(start - horizon - 1)
        begin = max(0, end - window_days * 6)
        if end - begin < 180:
            continue
        train = features[begin:end]
        mean = train.mean(dim=(0, 1))
        std = train.std(dim=(0, 1)).clamp_min(1e-6)
        design = ((train - mean) / std).clamp(-5, 5)
        design = torch.cat((design, torch.ones_like(design[..., :1])), dim=-1).reshape(-1, len(FEATURE_NAMES) + 1)
        locations = data.indices[begin:end]
        target = data.opens[locations + horizon + 1] / data.opens[locations + 1] - 1
        target = torch.tensor(target, dtype=torch.float64, device="cuda").reshape(-1)
        weights = fit_ridge(design, target, strength)
        future = ((features[start:stop] - mean) / std).clamp(-5, 5)
        future = torch.cat((future, torch.ones_like(future[..., :1])), dim=-1)
        prediction[start:stop] = future @ weights
        snapshots.append({"first_signal": str(data.dates[start]), "train_start": str(data.dates[begin]), "train_last_signal": str(data.dates[end - 1]), "last_label_end": str(data.dates[end - 1] + pd.Timedelta(hours=4 * (horizon + 1))), "weights": weights.tolist(), "mean": mean.tolist(), "std": std.tolist()})
    return prediction, snapshots


def validation_folds(dates):
    limits = [pd.Timestamp(date, tz="UTC") for date in ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01")]
    return [(int(dates.searchsorted(a)), int(dates.searchsorted(b)) - 1) for a, b in zip(limits[:-1], limits[1:])]


def assess(prediction, returns, folds, threshold, hold):
    scores = [summarize(backtest(prediction[a:b], returns[a:b], threshold, hold)) for a, b in folds]
    growth = [np.log1p(score["net_return"]) for score in scores]
    objective = min(growth) + np.mean(growth) - 0.5 * max(score["max_drawdown"] for score in scores)
    return {"score": float(objective), "positive_folds": sum(score["net_return"] > 0 for score in scores), "folds": scores}


def rule_candidates(data):
    x = torch.tensor(data.features, dtype=torch.float64, device="cuda")
    for feature in (0, 1, 2, 3, 4, 5, 6, 8):
        for direction, threshold, hold, gate in itertools.product((-1, 1), (0.0, 0.5, 1.0, 1.5), (6, 18, 42, 72), (None, 3, 6)):
            prediction = direction * x[..., feature]
            if gate is not None:
                prediction = prediction.masked_fill(x[..., gate] <= 0, -10.0)
            config = {"feature": FEATURE_NAMES[feature], "direction": direction, "threshold": threshold, "horizon": hold, "gate": FEATURE_NAMES[gate] if gate is not None else None}
            yield config, prediction, []


def ridge_candidates(data, grid):
    trend = torch.tensor(data.features[..., 6] > 0, device="cuda")
    for window, horizon, ridge in itertools.product(grid["window_days"], grid["horizon"], grid["ridge"]):
        base, snapshots = rolling_predictions(data, window, horizon, ridge)
        for multiple, filtered in itertools.product(grid["round_trip_cost_multiple"], grid["positive_trend_filter"]):
            prediction = base.masked_fill(~trend, 0.0) if filtered else base
            config = {"window_days": window, "horizon": horizon, "ridge": ridge, "threshold": 0.0024 * multiple, "trend_filter": filtered}
            yield config, prediction, snapshots


def risk_positions(scores, closes, opens, entry, exit_level, stop, entry_interval):
    active = np.zeros(scores.shape[1:], dtype=bool)
    entering = active.copy()
    peak = np.zeros(scores.shape[1:])
    cooldown = np.zeros(scores.shape[1:], dtype=int)
    result = np.zeros(scores.shape, dtype=bool)
    for t in range(len(scores)):
        peak = np.where(entering, np.maximum(opens[t], closes[t]), np.maximum(peak, closes[t]))
        stopped = active & (closes[t] <= peak * (1 - stop))
        cooldown = np.where(stopped, entry_interval, np.maximum(0, cooldown - 1))
        retained = active & ~stopped & (scores[t] > exit_level)
        buy = ~active & (scores[t] > entry) & (t % entry_interval == 0) & (cooldown == 0)
        entering = buy
        active = retained | buy
        result[t] = active
    return result


def risk_candidates(data):
    settings = list(itertools.product(((0, -1), (1, -1), (4, -1), (3, 1), (6, 1)), (0.5, 1.0, 1.5), (-0.5, 0.0), (0.05, 0.1, 0.2), (6, 18)))
    scores = np.stack([direction * data.features[..., feature] for (feature, direction), _, _, _, _ in settings], axis=1)
    entry = np.array([setting[1] for setting in settings])[:, None]
    exit_level = np.array([setting[2] for setting in settings])[:, None]
    stop = np.array([setting[3] for setting in settings])[:, None]
    interval = np.array([setting[4] for setting in settings])[:, None]
    positions = np.zeros(scores.shape, dtype=bool)
    segments = validation_folds(data.dates) + [(int(data.dates.searchsorted(pd.Timestamp("2026-01-01", tz="UTC"))), len(data.dates))]
    for a, b in segments:
        positions[a:b] = risk_positions(scores[a:b], data.closes[a:b, None, :], data.opens[data.indices[a:b], None, :], entry, exit_level, stop, interval)
    for i, ((feature, direction), entry_level, exit_value, stop_value, cadence) in enumerate(settings):
        config = {"feature": FEATURE_NAMES[feature], "direction": direction, "entry": entry_level, "exit": exit_value, "stop": stop_value, "entry_interval": cadence, "threshold": 0.5, "horizon": 1}
        yield config, torch.tensor(positions[:, i], dtype=torch.float64, device="cuda"), []


@torch.no_grad()
def online_predictions(dates, positions, returns, window_days, top_k, drawdown_penalty):
    if positions.device.type != "cuda" or returns.device.type != "cuda":
        raise RuntimeError("CUDA training is required")
    prediction = torch.zeros_like(returns)
    snapshots = []
    months = dates.strftime("%Y-%m")
    boundaries = np.r_[0, np.flatnonzero(months[1:] != months[:-1]) + 1, len(months)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        end = int(start - 1)
        begin = max(0, end - window_days * 6)
        if end - begin < 180:
            continue
        train = positions[begin:end]
        previous = torch.cat((torch.zeros_like(train[:1]), train[:-1]))
        growth = (1 - 0.0012 * (train - previous).abs()) * (1 + train * returns[begin:end, None, :])
        growth[-1] *= 1 - 0.0012 * train[-1]
        equity = growth.cumprod(dim=0)
        peaks = torch.cat((torch.ones_like(equity[:1]), equity)).cummax(dim=0).values[1:]
        drawdown = (1 - equity / peaks).max(dim=0).values
        score = equity[-1].log() - drawdown_penalty * drawdown
        values, selected = score.topk(top_k, dim=0)
        assets = torch.arange(returns.shape[1], device="cuda")
        votes = positions[start:stop, selected, assets]
        prediction[start:stop] = (votes * (values > 0)).mean(dim=1)
        snapshots.append({"first_signal": str(dates[start]), "train_start": str(dates[begin]), "last_label_end": str(dates[end - 1] + pd.Timedelta(hours=8)), "experts": selected.tolist(), "scores": values.tolist()})
    return prediction, snapshots


def online_candidates(data):
    returns = torch.tensor(data.returns, dtype=torch.float64, device="cuda")
    experts = []
    positions = []
    for config, prediction, _ in rule_candidates(data):
        experts.append(config)
        positions.append(backtest(prediction, returns, config["threshold"], config["horizon"])["position"])
    positions = torch.stack(positions, dim=1)
    for window, top_k, penalty in itertools.product((60, 120, 240, 360), (1, 3, 5), (0.0, 0.5)):
        prediction, snapshots = online_predictions(data.dates, positions, returns, window, top_k, penalty)
        config = {"window_days": window, "top_k": top_k, "drawdown_penalty": penalty, "threshold": 0.5, "horizon": 1}
        yield config, prediction, {"experts": experts, "fits": snapshots}


def per_asset_candidates(data):
    returns = torch.tensor(data.returns, dtype=torch.float64, device="cuda")
    folds = validation_folds(data.dates)
    selected = [{"cash": True, "score": 0.0} for _ in SYMBOLS]
    positions = torch.zeros_like(returns)
    start = int(data.dates.searchsorted(pd.Timestamp("2026-01-01", tz="UTC")))
    for config, prediction, _ in rule_candidates(data):
        for asset in range(len(SYMBOLS)):
            metrics = assess(prediction[:, asset:asset + 1], returns[:, asset:asset + 1], folds, config["threshold"], config["horizon"])
            if metrics["score"] <= selected[asset]["score"]:
                continue
            selected[asset] = {"config": config, **metrics}
            for a, b in folds + [(start, len(returns))]:
                positions[a:b, asset:asset + 1] = backtest(prediction[a:b, asset:asset + 1], returns[a:b, asset:asset + 1], config["threshold"], config["horizon"])["position"]
    yield {"assets": selected, "threshold": 0.5, "horizon": 1}, positions, []


def population_fitness(prediction, returns, hold, cost=0.0012):
    positions = (prediction[::hold] > 0).to(torch.float64).repeat_interleave(hold, dim=0)[:len(returns)]
    previous = torch.cat((torch.zeros_like(positions[:1]), positions[:-1]))
    growth = (1 - cost * (positions - previous).abs()) * (1 + positions * returns[:, None, :])
    growth[-1] *= 1 - cost * positions[-1]
    equity = growth.cumprod(dim=0).mean(dim=-1)
    peak = torch.cat((torch.ones_like(equity[:1]), equity)).cummax(dim=0).values[1:]
    return equity[-1].log() - 0.5 * (1 - equity / peak).max(dim=0).values


@torch.no_grad()
def policy_candidates(data, balanced=False):
    features = torch.tensor(data.features, dtype=torch.float64, device="cuda")
    returns = torch.tensor(data.returns, dtype=torch.float64, device="cuda")
    end = int(data.dates.searchsorted(pd.Timestamp("2024-01-01", tz="UTC"))) - 1
    mean = features[:end].mean(dim=(0, 1))
    std = features[:end].std(dim=(0, 1)).clamp_min(1e-6)
    design = ((features - mean) / std).clamp(-5, 5)
    design = torch.cat((design, torch.ones_like(design[..., :1])), dim=-1)
    limits = pd.date_range(f"{data.dates[0].year}-01-01", "2024-01-01", freq="6MS", tz="UTC")
    boundaries = [0] + [int(data.dates.searchsorted(date)) for date in limits if data.dates[0] < date < pd.Timestamp("2024-01-01", tz="UTC")] + [end + 1]
    for hold, seed in itertools.product((6, 18, 42, 72), (11, 29, 47)):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        center = torch.zeros(len(FEATURE_NAMES) + 1, dtype=torch.float64, device="cuda")
        spread = torch.ones_like(center)
        best_score = -float("inf")
        best_weights = center.clone()
        for _ in range(24):
            weights = center + spread * torch.randn(256, len(center), dtype=torch.float64, device="cuda", generator=generator)
            weights[0] = best_weights
            prediction = torch.einsum("taf,pf->tpa", design[:end], weights)
            scores = population_fitness(prediction, returns[:end], hold)
            if balanced:
                folds = torch.stack([population_fitness(prediction[a:b - 1], returns[a:b - 1], hold) for a, b in zip(boundaries[:-1], boundaries[1:])])
                scores = folds.mean(dim=0) + folds.min(dim=0).values
            elite = weights[scores.topk(32).indices]
            center = 0.3 * center + 0.7 * elite.mean(dim=0)
            spread = (0.3 * spread + 0.7 * elite.std(dim=0)).clamp_min(0.05)
            winner = int(scores.argmax())
            if scores[winner].item() > best_score:
                best_score = scores[winner].item()
                best_weights = weights[winner].clone()
        config = {"weights": best_weights.tolist(), "mean": mean.tolist(), "std": std.tolist(), "seed": seed, "train_fitness": best_score, "threshold": 0.0, "horizon": hold}
        yield config, design @ best_weights, []


def policy_diagnostics(prediction, returns, hold):
    phases = []
    for offset in range(hold):
        position = torch.zeros_like(prediction)
        position[offset:] = (prediction[offset::hold] > 0).double().repeat_interleave(hold, dim=0)[:len(prediction) - offset]
        result = backtest(position, returns, threshold=0.5, hold=1)
        phases.append({"offset_bars": offset, "net_return": result["net_return"].item()})
    original = backtest(prediction, returns, hold=hold)
    delayed = torch.cat((torch.zeros_like(prediction[:1]), original["position"][:-1]))
    return {
        "purpose": "Sensitivity only; these outcomes do not change the selected parameters",
        "phase_offsets": phases,
        "phase_positive_count": sum(row["net_return"] > 0 for row in phases),
        "phase_median_return": float(np.median([row["net_return"] for row in phases])),
        "one_bar_execution_delay": summarize(backtest(delayed, returns, threshold=0.5, hold=1)),
        "neighbor_holds": [{"hold": neighbor, **summarize(backtest(prediction, returns, hold=neighbor))} for neighbor in (max(1, hold - 6), hold, hold + 6)],
        "threshold_sensitivity": [{"threshold": threshold, **summarize(backtest(prediction, returns, threshold=threshold, hold=hold))} for threshold in (-0.25, 0.0, 0.25)],
    }


def write_adaptive_report(report, directory):
    result = report["exploration_2026"]
    rows = [
        "# Binance CUDA 自适应因子实验", "",
        "2026 年区间已在多轮开发中查看，本结果属于探索性回测，不是新的未见样本测试。", "",
        "| 指标 | 结果 |", "|---|---:|",
        f"| 扣费后组合收益 | {result['net_return']:.2%} |",
        f"| 10,000 USDT 初始资金 PnL | {report['pnl_on_10000_usdt']:+.2f} USDT |",
        f"| 最大回撤 | {result['max_drawdown']:.2%} |",
        f"| 日收益 Sharpe | {result['daily_sharpe']:.3f} |",
        f"| 双倍成本收益 | {report['double_cost']['net_return']:.2%} |",
        f"| 买入持有收益 | {report['buy_hold']['net_return']:.2%} |", "",
        "| 品种 | 净收益 |", "|---|---:|",
    ]
    rows.extend(f"| {symbol} | {value:.2%} |" for symbol, value in zip(SYMBOLS, result["asset_returns"]))
    rows.extend(["", "| 验证段 | 净收益 |", "|---|---:|"])
    rows.extend(f"| {name} | {fold['net_return']:.2%} |" for name, fold in zip(("2024 H1", "2024 H2", "2025 H1", "2025 H2"), report["selected"]["validation"].get("folds", [])))
    rows.extend(["", "现货做多或现金，无杠杆；三个品种初始等额，各自复利。单边成本 12 bp，包含首次建仓和最终平仓。", "信号使用已收盘 K 线，下根开盘成交；分段边界隔离一根 K 线，防止标签跨期。", "参数与验证成绩见 selected_model.json；候选、数据哈希与实验协议见 report.json / protocol.json。"])
    if "robustness" in report:
        diagnostics = report["robustness"]
        rows.extend(["", f"延迟一根 K 线执行：{diagnostics['one_bar_execution_delay']['net_return']:.2%}。",
                     f"调仓起始偏移：{diagnostics['phase_positive_count']}/{len(diagnostics['phase_offsets'])} 盈利，中位数 {diagnostics['phase_median_return']:.2%}。",
                     "收益对调仓时点敏感。敏感性结果仅用于披露，没有用于更换已锁定参数。完整结果见 robustness.json。"])
    rows.extend(["", "未进行实盘或新的前向模拟；多轮搜索增加过拟合风险，正回测 PnL 不代表未来盈利。", ""])
    (directory / "report.md").write_text("\n".join(rows), encoding="utf-8")


def run(data_dir, output_dir, family="ridge"):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training is required")
    if output_dir.exists():
        raise FileExistsError("Use a fresh output directory")
    data = load_data(data_dir)
    folds = validation_folds(data.dates)
    start = int(data.dates.searchsorted(pd.Timestamp("2026-01-01", tz="UTC")))
    if min(folds[0][0], len(data.dates) - start, *(b - a for a, b in folds)) < 180:
        raise ValueError("Training, every validation fold and exploration need at least 180 bars")
    output_dir.mkdir(parents=True)
    grid = {"window_days": [180, 360], "horizon": [6, 24, 72], "ridge": [0.1, 1.0, 10.0], "round_trip_cost_multiple": [0.0, 1.0, 2.0], "positive_trend_filter": [False, True]}
    if family == "rules":
        grid = {"features": [FEATURE_NAMES[i] for i in (0, 1, 2, 3, 4, 5, 6, 8)], "direction": [-1, 1], "threshold": [0.0, 0.5, 1.0, 1.5], "hold": [6, 18, 42, 72], "gates": [None, FEATURE_NAMES[3], FEATURE_NAMES[6]]}
    elif family == "risk":
        grid = {"features_and_direction": [[0, -1], [1, -1], [4, -1], [3, 1], [6, 1]], "entry": [0.5, 1.0, 1.5], "exit": [-0.5, 0.0], "trailing_stop": [0.05, 0.1, 0.2], "entry_interval": [6, 18]}
    elif family == "online":
        grid = {"window_days": [60, 120, 240, 360], "top_k": [1, 3, 5], "drawdown_penalty": [0.0, 0.5], "experts": "rule_candidates"}
    elif family == "per_asset":
        grid = {"experts": "rule_candidates", "selection": "separate validation winner for each asset"}
    elif family in ("policy", "balanced"):
        grid = {"training": "available history before 2024", "optimizer": "cross entropy method", "population": 256, "generations": 24, "elite": 32, "hold": [6, 18, 42, 72], "seed": [11, 29, 47]}
        grid["balanced_training_folds"] = family == "balanced"
    protocol = {"grid": grid, "validation": "2024H1, 2024H2, 2025H1, 2025H2", "selection": "min fold log return + mean fold log return - 0.5 max drawdown", "exploration": "2026 was already inspected and is not a new holdout", "one_way_cost": 0.0012, "data_sha256": data.hashes}
    protocol.update({"family": family, "data_start": str(data.dates[0]), "data_end": str(data.dates[-1]), "raw_rows_per_symbol": data.raw_rows, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT / "model_core").glob("*.py"))}})
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    started = time.perf_counter()
    returns = torch.tensor(data.returns, dtype=torch.float64, device="cuda")
    rows = []
    best = None
    best_score = 0.0
    candidates = {"rules": lambda: rule_candidates(data), "risk": lambda: risk_candidates(data), "online": lambda: online_candidates(data), "per_asset": lambda: per_asset_candidates(data), "policy": lambda: policy_candidates(data), "balanced": lambda: policy_candidates(data, balanced=True), "ridge": lambda: ridge_candidates(data, grid)}[family]()
    for index, (config, prediction, snapshots) in enumerate(candidates):
        metrics = assess(prediction, returns, folds, config["threshold"], config["horizon"])
        rows.append({"config": config, **metrics})
        if metrics["score"] > best_score:
            best_score = metrics["score"]
            best = (config, prediction.clone(), snapshots, metrics)
        if index % 100 == 0:
            print(f"candidates={index + 1} best_validation={best_score:.4f}", flush=True)
    if best is None:
        best = ({"cash": True}, torch.zeros_like(returns), [], {"score": 0.0})
    config, prediction, snapshots, metrics = best
    lock = {"family": family, "config": config, "validation": metrics, "monthly_fits": snapshots, "features": FEATURE_NAMES, "symbols": SYMBOLS, "data_sha256": data.hashes}
    (output_dir / "selected_model.json").write_text(json.dumps(lock, indent=2, allow_nan=False), encoding="utf-8")
    hold = config.get("horizon", 6)
    threshold = config.get("threshold", 0.0)
    test = backtest(prediction[start:], returns[start:], threshold, hold)
    stress = backtest(prediction[start:], returns[start:], threshold, hold, cost=0.0024)
    baseline = backtest(torch.ones_like(returns[start:]), returns[start:])
    curve = pd.DataFrame({"signal_time": data.dates[start:], "return_end_time": data.dates[start:] + pd.Timedelta(hours=8), "equity": test["equity"].cpu().numpy(), "buy_hold_equity": baseline["equity"].cpu().numpy()})
    for i, symbol in enumerate(SYMBOLS):
        curve[f"{symbol}_equity"] = test["asset_equity"][:, i].cpu().numpy()
        curve[f"{symbol}_position"] = test["position"][:, i].cpu().numpy()
    curve.to_csv(output_dir / "test_equity.csv", index=False)
    report = {"protocol": protocol, "selected": lock, "candidates": rows, "exploration_2026": summarize(test), "double_cost": summarize(stress), "buy_hold": summarize(baseline), "pnl_on_10000_usdt": test["net_return"].item() * 10000, "elapsed_seconds": time.perf_counter() - started}
    monthly = curve.set_index("return_end_time")["equity"].resample("ME").last()
    report["monthly_returns"] = {str(date): value for date, value in (monthly / monthly.shift(1, fill_value=1.0) - 1).items()}
    report["selected_model_sha256"] = hashlib.sha256((output_dir / "selected_model.json").read_bytes()).hexdigest()
    if "weights" in config:
        report["robustness"] = policy_diagnostics(prediction[start:], returns[start:], hold)
        (output_dir / "robustness.json").write_text(json.dumps(report["robustness"], indent=2, allow_nan=False), encoding="utf-8")
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    write_adaptive_report(report, output_dir)
    print(json.dumps({key: report[key] for key in ("exploration_2026", "double_cost", "pnl_on_10000_usdt", "elapsed_seconds")}, indent=2))
    print("Selected:", config)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research" / "adaptive_v1")
    parser.add_argument("--family", choices=("ridge", "rules", "risk", "online", "per_asset", "policy", "balanced"), default="ridge")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.family)
