import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .adaptive import validation_folds
from .config import INTERVAL_MS, ROOT, SYMBOLS
from .daily import choose_features, save_json, training_folds
from .data_loader import load_data, validate_rows


def load_futures(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("market") != "binance_usdm" or manifest.get("complete") is not True:
        raise ValueError("Complete U-margined futures dataset required")
    data = load_data(directory, daily_features=True)
    funding, lows, highs, carry = [], [], [], []
    starts = data.dates.as_unit("ms").asi8 + INTERVAL_MS
    for symbol in SYMBOLS:
        mark_path = directory / f"{symbol}_mark_4h.json"
        mark_payload = mark_path.read_bytes()
        data.hashes[f"{symbol}_mark"] = hashlib.sha256(mark_payload).hexdigest()
        mark = validate_rows(json.loads(mark_payload), symbol, manifest["end_ms"])
        path = directory / f"{symbol}_funding.json"
        payload = path.read_bytes()
        data.hashes[f"{symbol}_funding"] = hashlib.sha256(payload).hexdigest()
        rows = pd.DataFrame(json.loads(payload))
        times = pd.to_numeric(rows.fundingTime).to_numpy(dtype=np.int64)
        times = np.where(times % 3_600_000 < 60_000, times // 3_600_000 * 3_600_000, times)
        rates = pd.to_numeric(rows.fundingRate).to_numpy(dtype=float)
        marks = pd.to_numeric(rows.markPrice).to_numpy(dtype=float, copy=True)
        missing = ~np.isfinite(marks)
        replacement = mark.open.reindex(pd.to_datetime(times[missing], unit="ms", utc=True)).to_numpy()
        marks[missing] = replacement
        if len(times) < 2 or (np.diff(times) <= 0).any() or not np.isfinite(rates).all() or not np.isfinite(marks).all() or (marks <= 0).any():
            raise ValueError("Invalid funding events")
        if times[0] > starts[0] or times[-1] < starts[-1] - 8 * 3_600_000 or (np.diff(times) > 8 * 3_600_000 + 60_000).any():
            raise ValueError("Funding coverage gap; never fill missing funding with zero")
        cumulative = np.r_[0.0, np.cumsum(rates * marks)]
        left = np.searchsorted(times, starts, side="right")
        right = np.searchsorted(times, starts + INTERVAL_MS, side="right")
        funding.append(cumulative[right] - cumulative[left])
        known = np.searchsorted(times, starts - 1, side="right") - 1
        if (known < 0).any():
            raise ValueError("No funding known at signal time")
        carry.append(rates[known] * 1000)
        expected = data.dates + pd.Timedelta(hours=4)
        if not mark.index[data.indices + 1].equals(expected):
            raise ValueError("Mark and trade timestamps differ")
        lows.append(mark.low.to_numpy()[data.indices + 1])
        highs.append(mark.high.to_numpy()[data.indices + 1])
    data.features = np.concatenate((data.features, np.stack(carry, axis=1)[..., None]), axis=-1)
    data.feature_names += ("known_funding",)
    relative_names = ("momentum_1d", "momentum_4d", "reversal_4h", "taker_imbalance_1d")
    relative = data.features[..., [data.feature_names.index(name) for name in relative_names]]
    relative = relative - relative.mean(axis=1, keepdims=True)
    data.features = np.concatenate((data.features, relative), axis=-1)
    data.feature_names += tuple("relative_" + name for name in relative_names)
    arrays = (data.opens[data.indices + 1], data.opens[data.indices + 2], np.stack(funding, axis=1), np.stack(lows, axis=1), np.stack(highs, axis=1))
    return data, arrays


def simulate(scores, market, hold=6, threshold=0.5, allocation=0.5, cost=0.0007):
    if scores.ndim == 2:
        scores = scores[:, None, :]
    if scores.ndim != 3 or not len(scores) or hold < 1 or not 0 < allocation <= 1 or not 0 <= cost < 0.01 or not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid futures simulation settings")
    if not torch.isfinite(scores).all() or any(value.shape != (len(scores), scores.shape[-1]) or not torch.isfinite(value).all() for value in market):
        raise ValueError("Invalid futures simulation inputs")
    entry, exit_price, funding, low, high = (value[:, None, :] for value in market)
    if (entry <= 0).any() or (exit_price <= 0).any() or (low <= 0).any() or (high < low).any():
        raise ValueError("Invalid futures prices")
    decision = scores[::hold]
    position = ((decision > threshold).double() - (decision < -threshold).double()).repeat_interleave(hold, dim=0)[:len(scores)]
    previous = torch.cat((torch.zeros_like(position[:1]), position[:-1]))
    changes = position != previous
    index = torch.arange(len(scores), device=scores.device)[:, None, None].expand_as(position)
    last_change = torch.where(changes, index, 0).cummax(dim=0).values
    entry_at_change = entry.expand_as(position).gather(0, last_change)
    quantity = position * allocation / entry_at_change
    prior_quantity = torch.cat((torch.zeros_like(quantity[:1]), quantity[:-1]))
    fees = (quantity - prior_quantity).abs() * entry * cost
    pnl = quantity * (exit_price - entry) - quantity * funding - fees
    equity = 1 + pnl.cumsum(dim=0)
    before = torch.cat((torch.ones_like(equity[:1]), equity[:-1]))
    adverse = torch.where(quantity >= 0, low, high)
    worst = before + quantity * (adverse - entry) - fees - (quantity * funding).clamp_min(0)
    breached = (worst <= quantity.abs() * adverse * 0.01).cummax(dim=0).values
    equity = torch.where(breached, 0.0, equity)
    quantity = torch.where(breached, 0.0, quantity)
    position = torch.where(breached, 0.0, position)
    equity[-1] = (equity[-1] - quantity[-1].abs() * exit_price[-1] * cost).clamp_min(0)
    portfolio = equity.mean(dim=-1)
    peak = torch.cat((torch.ones_like(portfolio[:1]), portfolio)).cummax(dim=0).values[1:]
    drawdown = (1 - portfolio / peak).amax(dim=0)
    trades = (position - torch.cat((torch.zeros_like(position[:1]), position[:-1]))).abs().sum(dim=(0, 2))
    rate = trades / (len(scores) / 6)
    growth = portfolio[-1].clamp_min(1e-12).log()
    activity = 0.1 * growth.clamp_min(0) * rate.clamp(max=1)
    reward = growth - 0.5 * drawdown + activity - 0.02 * (rate - 1.5).clamp_min(0)
    daily = portfolio[5::6]
    if len(scores) % 6:
        daily = torch.cat((daily, portfolio[-1:]))
    daily_returns = daily / torch.cat((torch.ones_like(daily[:1]), daily[:-1])) - 1
    deviation = daily_returns.std(dim=0, unbiased=False) if len(daily) else torch.zeros_like(growth)
    sharpe = torch.where(deviation > 1e-12, daily_returns.mean(dim=0) / deviation.clamp_min(1e-12) * np.sqrt(365), 0.0) if len(daily) else torch.zeros_like(growth)
    prior_position = torch.cat((torch.zeros_like(position[:1]), position[:-1]))
    round_trips = ((prior_position != 0) & (position != prior_position)).sum(dim=(0, 2)) + (position[-1] != 0).sum(dim=-1)
    annual_round_trips = round_trips * (365 * 6 / len(scores))
    annual_one_way = (trades + position[-1].abs().sum(dim=-1)) * (365 * 6 / len(scores))
    return {"reward": reward, "daily_sharpe": sharpe, "annual_round_trips": annual_round_trips, "annual_one_way_trades": annual_one_way, "round_trips": round_trips, "net_return": portfolio[-1] - 1, "max_drawdown": drawdown, "daily_trade_rate": rate, "liquidations": breached[-1].sum(dim=-1), "equity": portfolio, "quantity": quantity, "position": position, "asset_equity": equity}


def metrics(result):
    return {key: value.detach().cpu().tolist() for key, value in result.items() if key not in ("equity", "quantity", "position", "asset_equity", "reward")}


def fold_scores(design, market, weights, folds, threshold, objective="return", hold=6):
    rewards, rates = [], []
    for start, stop in folds:
        outcome = simulate((design[start:stop] @ weights.T).transpose(1, 2), tuple(value[start:stop] for value in market), threshold=threshold, hold=hold)
        reward = outcome["reward"]
        if objective == "sharpe":
            reward = outcome["daily_sharpe"].clamp(-10, 10) - 0.5 * outcome["max_drawdown"] - 2 * (1 - outcome["annual_round_trips"] / 300).clamp_min(0) - 10 * outcome["liquidations"]
        rewards.append(reward)
        rates.append(outcome["daily_trade_rate"])
    stacked = torch.stack(rewards)
    return stacked.mean(dim=0) + stacked.min(dim=0).values, torch.stack(rates).mean(dim=0)


@torch.no_grad()
def run(directory, output, generations=256, population=128, weight_decay=0.0, objective="return", hold=6, groups=("dedup", "flow", "compact")):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training is required")
    if generations < 1 or population < 32 or not np.isfinite(weight_decay) or weight_decay < 0 or objective not in ("return", "sharpe") or hold not in (1, 3, 6) or not groups or any(group not in ("dedup", "flow", "compact", "relative") for group in groups):
        raise ValueError("Invalid training budget")
    if output.exists():
        raise FileExistsError("Use a fresh experiment directory")
    data, arrays = load_futures(directory)
    train, validation = training_folds(data.dates), validation_folds(data.dates)
    test_start = int(data.dates.searchsorted(pd.Timestamp("2026-01-01", tz="UTC")))
    if not train or min([b - a for a, b in train + validation] + [len(data.dates) - test_start]) < 180:
        raise ValueError("Insufficient futures history")
    output.mkdir(parents=True)
    started = time.perf_counter()
    market = tuple(torch.tensor(value, device="cuda", dtype=torch.float64) for value in arrays)
    protocol = {"family": "usdm", "generations": generations, "population": population, "market": "binance_usdm", "training": "2021-2023", "validation": "2024-2025", "exploration": "2026 previously inspected", "allocation": 0.5, "cost": 0.0007, "maintenance_margin_assumption": 0.01, "reward": "log_equity - 0.5*DD + 0.1*max(log_equity,0)*min(trades/day,1) - 0.02*max(trades/day-1.5,0)", "data_sha256": data.hashes, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    protocol["weight_decay"] = weight_decay
    protocol["groups"] = list(groups)
    protocol.update({"objective": objective, "hold": hold, "sharpe_definition": "zero risk-free rate; nonoverlapping 24h equity returns plus final partial day; population standard deviation; sqrt(365)", "target": "daily Sharpe > 2 and annualized completed round trips > 300", "sharpe_training_reward": "clipped_sharpe - 0.5*DD - 2*max(1-annual_round_trips/300,0) - 10*liquidations"})
    protocol["training_penalty"] = "weight_decay * mean(square(weights excluding bias)); validation reward unchanged"
    save_json(output / "protocol.json", protocol)
    candidates, best = [], None
    configurations = [(group, threshold, seed) for group in groups for threshold in (0.25, 0.75) for seed in (11, 29)]
    for trial, (group, threshold, seed) in enumerate(configurations):
        names = (["relative_momentum_1d", "relative_momentum_4d", "relative_reversal_4h", "relative_taker_imbalance_1d", "relative_volume_4h"] if group == "relative" else choose_features(data, group, train[-1][1])) + ["known_funding"]
        x = torch.tensor(data.features[..., [data.feature_names.index(name) for name in names]], device="cuda", dtype=torch.float64)
        mean, std = x[:train[-1][1]].mean(dim=(0, 1)), x[:train[-1][1]].std(dim=(0, 1)).clamp_min(1e-6)
        design = torch.cat((((x - mean) / std).clamp(-5, 5), torch.ones_like(x[..., :1])), dim=-1)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        center, spread = torch.zeros(design.shape[-1], device="cuda", dtype=torch.float64), torch.ones(design.shape[-1], device="cuda", dtype=torch.float64)
        winner_weights, winner_score = center.clone(), -float("inf")
        for step in range(1, generations + 1):
            weights = center + spread * torch.randn(population, len(center), generator=generator, device="cuda", dtype=torch.float64)
            weights[0] = winner_weights
            scores, rates = fold_scores(design, market, weights, train, threshold, objective, hold)
            scores = scores - weight_decay * weights[:, :-1].square().mean(dim=1)
            elite = weights[scores.topk(population // 8).indices]
            center = 0.3 * center + 0.7 * elite.mean(dim=0)
            spread = (0.3 * spread + 0.7 * elite.std(dim=0)).clamp_min(0.025)
            index = int(scores.argmax())
            if scores[index].item() > winner_score:
                winner_score, winner_weights = scores[index].item(), weights[index].clone()
            if step % 16 == 0 or step == generations:
                save_json(output / "progress.json", {"status": "training", "generation": step, "generations": generations, "feature_group": group, "seed": seed, "fraction": (trial + step / generations) / len(configurations), "evaluations": (trial * generations + step) * population, "updated_at": pd.Timestamp.now(tz="UTC").isoformat()})
            if step in (min(64, generations), generations):
                validation_score, rate = fold_scores(design, market, winner_weights[None], validation, threshold, objective, hold)
                row = {"group": group, "threshold": threshold, "seed": seed, "step": step, "train_score": winner_score, "score": validation_score.item(), "daily_trade_rate": rate.item(), "features": names, "mean": mean.tolist(), "std": std.tolist(), "weights": winner_weights.tolist()}
                row["hold"] = hold
                a, b = validation[0][0], validation[-1][1]
                pooled = simulate((design[a:b] @ winner_weights), tuple(value[a:b] for value in market), threshold=threshold, hold=hold)
                row["validation_metrics"] = metrics(pooled)
                row["target_passed"] = bool((pooled["daily_sharpe"] > 2).item() and (pooled["annual_round_trips"] > 300).item() and pooled["liquidations"].item() == 0)
                candidates.append(row)
                rank = (row["target_passed"], row["score"]) if objective == "sharpe" else (row["score"],)
                best_rank = ((best[0]["target_passed"], best[0]["score"]) if objective == "sharpe" else (best[0]["score"],)) if best is not None else None
                if best is None or rank > best_rank:
                    best = (row, (design @ winner_weights).clone())
        print(f"{group} threshold={threshold} seed={seed}: validation={validation_score.item():.4f}, trades/day={rate.item():.2f}", flush=True)
        save_json(output / "candidates.json", candidates)
    selected, prediction = best
    active = selected.copy()
    if selected["score"] <= 0:
        selected = {"cash": True, "score": 0, "threshold": 0.5}
        prediction.zero_()
    save_json(output / "selected_model.json", {"market": "binance_usdm", "config": selected, "data_sha256": data.hashes, "allocation": 0.5, "hold": hold})
    outcome = simulate(prediction[test_start:], tuple(value[test_start:] for value in market), threshold=selected["threshold"], hold=hold)
    stress = simulate(prediction[test_start:], tuple(value[test_start:] for value in market), threshold=selected["threshold"], hold=hold, cost=0.0014)
    report = {"protocol": protocol, "selected": selected, "best_active_candidate": active, "exploration_2026": metrics(outcome), "double_cost": metrics(stress), "elapsed_seconds": time.perf_counter() - started}
    report["exploration_target_passed"] = bool(outcome["daily_sharpe"].item() > 2 and outcome["annual_round_trips"].item() > 300 and outcome["liquidations"].item() == 0)
    save_json(output / "futures_report.json", report)
    curve = pd.DataFrame({"execution_time": data.dates[test_start:] + pd.Timedelta(hours=4), "equity": outcome["equity"][:, 0].cpu().numpy()})
    for i, symbol in enumerate(SYMBOLS):
        curve[f"{symbol}_quantity"] = outcome["quantity"][:, 0, i].cpu().numpy() * (10000 / 3)
    curve.to_csv(output / "execution_targets.csv", index=False)
    save_json(output / "progress.json", {"status": "complete", "fraction": 1, "updated_at": pd.Timestamp.now(tz="UTC").isoformat(), "elapsed_seconds": time.perf_counter() - started})
    print(json.dumps(report["exploration_2026"]), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "binance_usdm")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research" / "usdm_v1")
    parser.add_argument("--generations", type=int, default=256)
    parser.add_argument("--population", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--objective", choices=("return", "sharpe"), default="return")
    parser.add_argument("--hold", type=int, choices=(1, 3, 6), default=6)
    parser.add_argument("--groups", nargs="+", choices=("dedup", "flow", "compact", "relative"), default=["dedup", "flow", "compact"])
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.generations, args.population, args.weight_decay, args.objective, args.hold, tuple(args.groups))
