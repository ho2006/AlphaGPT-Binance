import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .adaptive import policy_diagnostics, validation_folds, write_adaptive_report
from .backtest import backtest, summarize
from .config import FEATURE_NAMES, ROOT, SYMBOLS
from .data_loader import load_data


DEDUP = tuple(name for name in FEATURE_NAMES if name != "reversal_1d")
FLOW = tuple(name for name in DEDUP if name != "taker_pressure") + ("reversal_4h", "taker_imbalance_1d")
GROUPS = {
    "baseline": FEATURE_NAMES,
    "dedup": DEDUP,
    "reversal": DEDUP + ("reversal_4h",),
    "flow": FLOW,
    "volume": FLOW + ("relative_volume_4h", "volume_return_interaction"),
    "risk": FLOW + ("range_1d", "downside_share_4d"),
    "compact": FLOW + ("relative_volume_4h", "volume_return_interaction", "range_1d", "downside_share_4d"),
}


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


def training_folds(dates):
    start = dates[0].ceil("D")
    limits = [start] + list(pd.date_range(f"{start.year}-07-01", "2024-01-01", freq="6MS", tz="UTC"))
    limits = sorted(set(date for date in limits if date >= start))
    return [(int(dates.searchsorted(a)), int(dates.searchsorted(b)) - 1) for a, b in zip(limits[:-1], limits[1:])]


def choose_features(data, group, train_end):
    names = list(GROUPS[group])
    if group == "compact":
        train = data.features[:train_end].reshape(-1, len(data.feature_names))
        names = [name for name in names if train[:, data.feature_names.index(name)].std() > 1e-6]
        correlation = np.atleast_2d(np.corrcoef(train[:, [data.feature_names.index(name) for name in names]], rowvar=False))
        retained = []
        for index, name in enumerate(names):
            if all(abs(correlation[index, names.index(other)]) < 0.92 for other in retained):
                retained.append(name)
        names = retained
    return names


def pack_days(design, returns, folds, phases=(0, 2, 4)):
    designs, outcomes, durations = [], [], []
    for a, b in folds:
        for phase in phases:
            daily_design = design[a + phase:b:6]
            bars = returns[a + phase:b]
            padding = (-len(bars)) % 6
            gross = torch.cat((1 + bars, torch.ones(padding, bars.shape[-1], device=bars.device, dtype=bars.dtype)))
            daily_return = gross.reshape(-1, 6, bars.shape[-1]).prod(dim=1) - 1
            designs.append(daily_design)
            outcomes.append(daily_return)
            durations.append(len(bars) / 6)
    size = max(len(value) for value in designs)
    padded_designs = [torch.cat((value, value[-1:].expand(size - len(value), -1, -1))) for value in designs]
    padded_returns = [torch.cat((value, torch.zeros(size - len(value), value.shape[-1], device=value.device, dtype=value.dtype))) for value in outcomes]
    return torch.stack(padded_designs), torch.stack(padded_returns), returns.new_tensor(durations)


def daily_population(design, returns, durations, weights, target_trades=1.0, activity_weight=0.15, phases=3):
    if design.device.type != "cuda":
        raise RuntimeError("CUDA training is required")
    prediction = torch.einsum("sdaf,pf->sdpa", design, weights)
    positions = (prediction > 0).to(torch.float64)
    previous = torch.cat((torch.zeros_like(positions[:, :1]), positions[:, :-1]), dim=1)
    turnover = (positions - previous).abs()
    growth = (1 - 0.0012 * turnover) * (1 + positions * returns[:, :, None, :])
    growth[:, -1] *= 1 - 0.0012 * positions[:, -1]
    equity = growth.cumprod(dim=1).mean(dim=-1)
    peaks = torch.cat((torch.ones_like(equity[:, :1]), equity), dim=1).cummax(dim=1).values[:, 1:]
    fitness = equity[:, -1].log() - 0.5 * (1 - equity / peaks).amax(dim=1)
    rate = turnover.sum(dim=(1, 3)) / durations[:, None]
    folds = fitness.reshape(-1, phases, len(weights)).mean(dim=1)
    objective = folds.mean(dim=0) + folds.min(dim=0).values
    return objective - activity_weight * (rate - target_trades).abs().mean(dim=0), rate.mean(dim=0)


def assess_daily(prediction, returns, folds, target_trades):
    details = []
    for a, b in folds:
        phases = []
        for offset in range(6):
            result = backtest(prediction[a + offset:b], returns[a + offset:b], hold=6)
            summary = summarize(result)
            summary["daily_trade_rate"] = (result["one_way_trades"] - result["position"][-1].sum()).item() / ((b - a - offset) / 6)
            phases.append(summary)
        details.append(phases)
    growth = np.array([[np.log1p(value["net_return"]) for value in fold] for fold in details])
    drawdowns = np.array([[value["max_drawdown"] for value in fold] for fold in details])
    rates = np.array([[value["daily_trade_rate"] for value in fold] for fold in details])
    score = growth.mean() + growth.mean(axis=1).min() - 0.5 * drawdowns.mean(axis=1).max() - 0.15 * np.abs(rates - target_trades).mean()
    return {"score": float(score), "positive_folds": int((growth.mean(axis=1) > 0).sum()), "folds": [fold[0] for fold in details], "all_phases": details, "daily_trade_rate": float(rates.mean())}


@torch.no_grad()
def fit_checkpoints(design, returns, folds, seed, checkpoints, population, target_trades, progress):
    packed_design, packed_returns, durations = pack_days(design, returns, folds)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    center = torch.zeros(design.shape[-1], dtype=torch.float64, device="cuda")
    spread = torch.ones_like(center)
    best_weights = center.clone()
    best_score = -float("inf")
    best_rate = 0.0
    for generation in range(1, max(checkpoints) + 1):
        weights = center + spread * torch.randn(population, len(center), dtype=torch.float64, device="cuda", generator=generator)
        weights[0] = best_weights
        scores, rates = daily_population(packed_design, packed_returns, durations, weights, target_trades)
        elite = weights[scores.topk(max(4, population // 8)).indices]
        center = 0.3 * center + 0.7 * elite.mean(dim=0)
        spread = (0.3 * spread + 0.7 * elite.std(dim=0)).clamp_min(0.025)
        winner = int(scores.argmax())
        if scores[winner].item() > best_score:
            best_score = scores[winner].item()
            best_weights = weights[winner].clone()
            best_rate = rates[winner].item()
        if generation == 1 or generation % 16 == 0 or generation in checkpoints:
            progress(generation, best_score, best_rate)
        if generation in checkpoints:
            yield generation, best_weights.clone(), best_score, best_rate


def run(data_dir, output_dir, checkpoints=(128, 512, 1536), population=512, groups=tuple(GROUPS), seeds=(11, 29, 47), target_trades=1.0):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training is required")
    if output_dir.exists():
        raise FileExistsError("Use a fresh experiment directory")
    if not checkpoints or min(checkpoints) < 1 or population < 32 or not groups or not seeds or not np.isfinite(target_trades) or not 0 < target_trades <= 3:
        raise ValueError("Invalid training budget or trade target")
    if any(group not in GROUPS for group in groups):
        raise ValueError("Unknown factor group")
    data = load_data(data_dir, daily_features=True)
    train = training_folds(data.dates)
    validation = validation_folds(data.dates)
    test_start = int(data.dates.searchsorted(pd.Timestamp("2026-01-01", tz="UTC")))
    if not train or min(*(b - a for a, b in train + validation), len(data.dates) - test_start) < 180:
        raise ValueError("Each training, validation and exploration segment needs 180 bars")
    output_dir.mkdir(parents=True)
    started = time.perf_counter()
    state = {"status": "training", "generation": 0, "generations": max(checkpoints), "fraction": 0.0, "evaluations": 0}
    protocol = {
        "family": "daily", "training": "2021-2023; six half-year folds", "validation": "2024H1, 2024H2, 2025H1, 2025H2; all six UTC phases",
        "exploration": "2026 was already inspected; all outcomes remain exploratory", "optimizer": "CUDA FP64 cross entropy method",
        "checkpoints": list(checkpoints), "population": population, "seeds": list(seeds), "groups": list(groups),
        "rebalance_bars": 6, "training_phases": [0, 2, 4], "target_daily_one_way_trades": target_trades,
        "activity_penalty": 0.15, "activity_definition": "portfolio position changes including entry but excluding synthetic final liquidation",
        "training_objective": "mean plus worst half-year daily log-equity-minus-half-drawdown, phase averaged, minus activity-distance penalty",
        "selection": "phase-averaged validation mean log return + worst fold mean log return - 0.5 worst fold mean 4h drawdown - 0.15 activity distance; cash if score <= 0",
        "one_way_cost": 0.0012, "data_sha256": data.hashes, "data_start": str(data.dates[0]), "data_end": str(data.dates[-1]),
        "raw_rows_per_symbol": data.raw_rows, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT / "model_core").glob("*.py"))},
    }
    save_json(output_dir / "protocol.json", protocol)
    returns = torch.tensor(data.returns, dtype=torch.float64, device="cuda")
    all_features = torch.tensor(data.features, dtype=torch.float64, device="cuda")
    train_end = int(data.dates.searchsorted(pd.Timestamp("2024-01-01", tz="UTC"))) - 1
    candidates, history, winners = [], [], {}
    total_trials = len(groups) * len(seeds)
    completed = 0
    best = None

    def update_progress(generation, score, rate):
        state.update({"generation": generation, "fraction": (completed + generation / max(checkpoints)) / total_trials, "evaluations": (completed * max(checkpoints) + generation) * population, "updated_at": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.perf_counter() - started})
        history.append({"trial": f"{state['feature_group']}/{state['seed']}", "generation": generation, "best_fitness": score, "daily_trade_rate": rate})
        save_json(output_dir / "progress.json", state)

    try:
        for group in groups:
            names = choose_features(data, group, train_end)
            x = all_features[..., [data.feature_names.index(name) for name in names]]
            mean = x[:train_end].mean(dim=(0, 1))
            std = x[:train_end].std(dim=(0, 1)).clamp_min(1e-6)
            z = ((x - mean) / std).clamp(-5, 5)
            design = torch.cat((z, torch.ones_like(z[..., :1])), dim=-1)
            for seed in seeds:
                state.update({"status": "training", "feature_group": group, "seed": seed})
                for generation, weights, fitness, rate in fit_checkpoints(design, returns, train, seed, checkpoints, population, target_trades, update_progress):
                    prediction = design @ weights
                    metrics = assess_daily(prediction, returns, validation, target_trades)
                    config = {"feature_group": group, "features": names, "weights": weights.tolist(), "mean": mean.tolist(), "std": std.tolist(), "seed": seed, "generations": generation, "train_fitness": fitness, "train_daily_trade_rate": rate, "threshold": 0.0, "horizon": 6}
                    row = {"config": config, **metrics}
                    candidates.append(row)
                    if group not in winners or metrics["score"] > winners[group][0]["score"]:
                        winners[group] = (row, prediction.clone())
                    if best is None or metrics["score"] > best[0]["score"]:
                        best = (row, prediction.clone())
                    print(f"{group} seed={seed} steps={generation} train={fitness:.4f} val={metrics['score']:.4f} trades/day={metrics['daily_trade_rate']:.2f}", flush=True)
                completed += 1
                pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
                save_json(output_dir / "candidates.json", candidates)
        row, prediction = best
        active_candidate = row
        if row["score"] <= 0:
            prediction = torch.zeros_like(returns)
            row = {"config": {"cash": True, "threshold": 0.0, "horizon": 6}, "score": 0.0, "positive_folds": 0, "folds": []}
        selected = {"family": "daily", "config": row["config"], "features": row["config"].get("features", []), "symbols": SYMBOLS, "validation": {key: value for key, value in row.items() if key != "config"}, "data_sha256": data.hashes}
        save_json(output_dir / "selected_model.json", selected)
        save_json(output_dir / "locked_group_models.json", {group: value[0] for group, value in winners.items()})
        test = backtest(prediction[test_start:], returns[test_start:], hold=6)
        stress = backtest(prediction[test_start:], returns[test_start:], hold=6, cost=0.0024)
        baseline = backtest(torch.ones_like(returns[test_start:]), returns[test_start:])
        curve = pd.DataFrame({"signal_time": data.dates[test_start:], "return_end_time": data.dates[test_start:] + pd.Timedelta(hours=8), "equity": test["equity"].cpu().numpy(), "buy_hold_equity": baseline["equity"].cpu().numpy()})
        for i, symbol in enumerate(SYMBOLS):
            curve[f"{symbol}_equity"] = test["asset_equity"][:, i].cpu().numpy()
            curve[f"{symbol}_position"] = test["position"][:, i].cpu().numpy()
        curve.to_csv(output_dir / "test_equity.csv", index=False)
        ablations = []
        for group, (candidate, scores) in winners.items():
            outcome = backtest(scores[test_start:], returns[test_start:], hold=6)
            ablations.append({"因子组": group, "因子数": len(candidate["config"]["features"]), "选中步数": candidate["config"]["generations"], "验证分数": candidate["score"], "验证日均交易": candidate["daily_trade_rate"], "探索收益": outcome["net_return"].item(), "探索日均交易": (outcome["one_way_trades"] - outcome["position"][-1].sum()).item() / ((len(returns) - test_start) / 6)})
        summary = summarize(test)
        summary["daily_trade_rate"] = (test["one_way_trades"] - test["position"][-1].sum()).item() / ((len(returns) - test_start) / 6)
        report = {"protocol": protocol, "selected": selected, "best_active_candidate": active_candidate, "candidates": candidates, "ablations": ablations, "exploration_2026": summary, "double_cost": summarize(stress), "buy_hold": summarize(baseline), "pnl_on_10000_usdt": test["net_return"].item() * 10000, "elapsed_seconds": time.perf_counter() - started}
        report["robustness"] = policy_diagnostics(prediction[test_start:], returns[test_start:], 6)
        report["selected_model_sha256"] = hashlib.sha256((output_dir / "selected_model.json").read_bytes()).hexdigest()
        save_json(output_dir / "robustness.json", report["robustness"])
        save_json(output_dir / "report.json", report)
        write_adaptive_report(report, output_dir)
        state.update({"status": "complete", "fraction": 1.0, "updated_at": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.perf_counter() - started})
        save_json(output_dir / "progress.json", state)
        print(json.dumps({"selected": selected["config"], "result": summary, "double_cost": report["double_cost"]["net_return"], "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False), flush=True)
        return report
    except Exception as error:
        state.update({"status": "failed", "error": str(error), "updated_at": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.perf_counter() - started})
        save_json(output_dir / "progress.json", state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "binance_extended")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research" / "daily_research")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[128, 512, 1536])
    parser.add_argument("--population", type=int, default=512)
    parser.add_argument("--groups", nargs="+", choices=tuple(GROUPS), default=list(GROUPS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    parser.add_argument("--target-trades", type=float, default=1.0)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, tuple(args.checkpoints), args.population, tuple(args.groups), tuple(args.seeds), args.target_trades)
