import argparse
import hashlib
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import INTERVAL_MS, ROOT, SYMBOLS
from .daily import save_json
from .futures import load_futures, metrics, simulate


FLOW_NAMES = ("signed_base_ratio", "signed_quote_ratio", "log_quote_volume", "log_agg_count", "minute_return", "minute_range", "trade_size_dispersion")


def minute_features(frame):
    volume = frame.quote_volume.to_numpy()
    count = frame.agg_count.to_numpy()
    values = np.column_stack((
        frame.signed_base / frame.base_volume,
        frame.signed_quote / volume,
        np.log1p(volume), np.log1p(count),
        np.log(frame.close / frame.open) * 100,
        np.log(frame.high / frame.low) * 100,
        np.log1p(frame.quote_square.to_numpy() * count / volume ** 2),
    ))
    if not np.isfinite(values).all() or (volume <= 0).any() or (count <= 0).any():
        raise ValueError("Invalid minute flow features")
    return values


def flow_windows(frame, decision_ms, window):
    times = frame.time_ms.to_numpy(dtype=np.int64)
    if len(times) < window or (np.diff(times) != 60000).any():
        raise ValueError("Missing, duplicate or unordered minutes; no zero filling")
    right = np.searchsorted(times, decision_ms, side="left")
    indices = right[:, None] - np.arange(window, 0, -1)[None, :]
    if (indices < 0).any() or (indices >= len(times)).any():
        raise ValueError("Insufficient causal order-flow history")
    if not np.array_equal(times[indices], decision_ms[:, None] - np.arange(window, 0, -1)[None, :] * 60000):
        raise ValueError("Flow windows must end strictly before execution")
    return minute_features(frame)[indices]


def load_inputs(database, directory, start, end, window):
    data, market = load_futures(directory)
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    if start >= end or start.hour or end.hour or window < 1 or window > 240:
        raise ValueError("Use UTC date boundaries and a 1..240 minute window")
    decisions = data.dates + pd.Timedelta(hours=4)
    indices = np.flatnonzero((decisions >= start + pd.Timedelta(minutes=window)) & (decisions < end))
    if len(indices) < 60 or (np.diff(indices) != 1).any() or decisions[indices[-1]] + pd.Timedelta(hours=4) != end:
        raise ValueError("Insufficient contiguous overlap with futures data")
    dates = decisions[indices]
    sequences, provenance = [], []
    with duckdb.connect(str(database), read_only=True) as con:
        for symbol in SYMBOLS:
            imports = con.execute("SELECT day,sha256,rows FROM imports WHERE symbol=? AND day>=? AND day<? ORDER BY day", [symbol, start.date(), end.date()]).fetchall()
            expected = list(pd.date_range(start, end, freq="D", inclusive="left").date)
            if [row[0] for row in imports] != expected:
                raise ValueError(f"Missing committed archive days: {symbol}")
            provenance.extend({"symbol": symbol, "day": str(day), "sha256": digest, "rows": rows} for day, digest, rows in imports)
            frame = con.execute("SELECT * FROM flow_1m WHERE symbol=? AND time_ms>=? AND time_ms<? ORDER BY time_ms", [symbol, start.value // 1000000, end.value // 1000000]).df()
            sequences.append(flow_windows(frame, dates.as_unit("ms").asi8, window))
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    slow, flow, arrays = data.features[indices], np.stack(sequences, axis=1), tuple(value[indices] for value in market)
    consumed = hashlib.sha256()
    for values in (dates.as_unit("ms").asi8, slow, flow, *arrays):
        consumed.update(np.ascontiguousarray(values).tobytes())
    return dates, slow, flow, arrays, {"archives": provenance, "orderflow_sha256": fingerprint, "consumed_arrays_sha256": consumed.hexdigest(), "futures_sha256": data.hashes, "slow_features": list(data.feature_names)}


def split_indices(dates, validation_start, test_start, horizon):
    a, b = (int(dates.searchsorted(pd.Timestamp(value, tz="UTC"))) for value in (validation_start, test_start))
    if min(a - horizon + 1, b - a, len(dates) - b) < 12:
        raise ValueError("Each split needs at least 12 four-hour observations")
    if dates[a] != pd.Timestamp(validation_start, tz="UTC") or dates[b] != pd.Timestamp(test_start, tz="UTC"):
        raise ValueError("Split boundaries must match observed execution timestamps")
    return a, b, np.arange(a - horizon + 1)


class FlowModel(nn.Module):
    def __init__(self, slow_dim, flow_dim, kind, hidden=16, cycles=1):
        super().__init__()
        self.kind, self.cycles = kind, cycles
        if kind not in ("slow", "flow", "mixed", "gru", "recursive", "deep") or cycles not in (1, 2, 4):
            raise ValueError("Invalid model family or recursion budget")
        if kind in ("slow", "flow", "mixed"):
            width = slow_dim if kind == "slow" else flow_dim if kind == "flow" else slow_dim + flow_dim
            self.head = nn.Linear(width, 1)
        else:
            self.encoder = nn.GRU(flow_dim, hidden, batch_first=True)
            self.context = nn.Linear(hidden + slow_dim, hidden)
            if kind == "recursive":
                self.update = nn.Linear(hidden * 2, hidden)
            elif kind == "deep":
                self.updates = nn.ModuleList(nn.Linear(hidden * 2, hidden) for _ in range(cycles))
            self.head = nn.Linear(hidden, 1)

    def forward(self, slow, flow):
        if self.kind == "slow":
            value = slow
        elif self.kind == "flow":
            value = flow.mean(dim=1)
        elif self.kind == "mixed":
            value = torch.cat((slow, flow.mean(dim=1)), dim=-1)
        else:
            _, state = self.encoder(flow)
            context = torch.tanh(self.context(torch.cat((slow, state[-1]), dim=-1)))
            value = context
            if self.kind in ("recursive", "deep"):
                value = torch.zeros_like(context)
                for cycle in range(self.cycles):
                    layer = self.update if self.kind == "recursive" else self.updates[cycle]
                    value = torch.tanh(layer(torch.cat((context, value), dim=-1)))
        return self.head(value).squeeze(-1)


def normalized_inputs(slow, flow, train_stop):
    statistics = {}
    result = []
    for name, values, axes in (("slow", slow, (0, 1)), ("flow", flow, (0, 1, 2))):
        mean = values[:train_stop].mean(axis=axes)
        std = values[:train_stop].std(axis=axes).clip(1e-6)
        statistics[name] = {"mean": mean.tolist(), "std": std.tolist()}
        result.append(torch.tensor(np.clip((values - mean) / std, -5, 5), dtype=torch.float32, device="cuda"))
    return result, statistics


def score_result(result):
    if result["liquidations"].item() or result["net_return"].item() <= 0:
        return -1e6
    return result["daily_sharpe"].item() - 0.5 * result["max_drawdown"].item()


def write_targets(path, dates, outcome):
    if outcome["liquidations"].item():
        raise ValueError("Liquidated candidate cannot be exported")
    frame = pd.DataFrame({"execution_time": dates, "equity": outcome["equity"][:, 0].cpu().numpy()})
    for asset, symbol in enumerate(SYMBOLS):
        frame[f"{symbol}_quantity"] = outcome["quantity"][:, 0, asset].cpu().numpy() * (10000 / len(SYMBOLS))
    frame.to_csv(path, index=False)


def run(database, directory, output, start, validation_start, test_start, end, epochs=40, seeds=(11, 29, 47), window=60, hold=3):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training is required")
    if epochs < 1 or not seeds or hold not in (1, 3, 6):
        raise ValueError("Invalid training budget")
    if output.exists():
        raise FileExistsError("Use a fresh order-flow experiment directory")
    dates, slow, flow, arrays, provenance = load_inputs(database, directory, start, end, window)
    a, b, train_indices = split_indices(dates, validation_start, test_start, hold)
    output.mkdir(parents=True)
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    tensors, normalization = normalized_inputs(slow, flow, int(train_indices[-1]) + 1)
    xs, xf = tensors
    target = np.zeros_like(arrays[0])
    for i in train_indices:
        target[i] = (arrays[1][i + hold - 1] - arrays[0][i] - arrays[2][i:i + hold].sum(axis=0)) / arrays[0][i] * 100
    labels = torch.tensor(target[train_indices].reshape(-1), device="cuda", dtype=torch.float32)
    market = tuple(torch.tensor(value, device="cuda", dtype=torch.float64) for value in arrays)
    variants = [(kind, 1) for kind in ("slow", "flow", "mixed", "gru")] + [("recursive", k) for k in (1, 2, 4)] + [("deep", 4)]
    protocol = {"family": "orderflow_pilot", "device": torch.cuda.get_device_name(), "duckdb": duckdb.__version__, "start": start, "validation_start": validation_start, "test_start": test_start, "end_exclusive": end, "window_minutes": window, "hold_bars": hold, "epochs": epochs, "seeds": list(seeds), "variants": variants, "thresholds": [0.0014, 0.0028, 0.0056], "allocation": 0.5, "cost_per_side": 0.0007, "training_samples_per_asset": len(train_indices), "validation_bars": b-a, "exploration_bars": len(dates)-b, "loss": "Huber on forward return less signed funding, percentage units; fixed epochs", "selection": "positive validation net return, no liquidation, then Sharpe minus 0.5 drawdown; otherwise cash", "limitations": "Short previously inspected market period; no independent alpha claim; no L2 or queue simulation; deep4 has similar update count, not measured compute matching", "provenance": provenance, "normalization": normalization, "flow_features": FLOW_NAMES, "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ("model_core/orderflow.py", "data_pipeline/orderflow.py", "model_core/futures.py", "model_core/factors.py")}}
    save_json(output / "protocol.json", protocol)
    candidates, predictions = [], {}
    train_slow = xs[train_indices].flatten(0, 1)
    train_flow = xf[train_indices].flatten(0, 1)
    all_slow, all_flow = xs.flatten(0, 1), xf.flatten(0, 1)
    for kind, cycles in variants:
        for seed in seeds:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = FlowModel(xs.shape[-1], xf.shape[-1], kind, cycles=cycles).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
            torch.cuda.synchronize()
            model_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            for epoch in range(epochs):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.smooth_l1_loss(model(train_slow, train_flow), labels)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                prediction = torch.cat([model(all_slow[i:i+256], all_flow[i:i+256]) for i in range(0, len(all_slow), 256)]).reshape(len(dates), len(SYMBOLS)).double() / 100
            torch.cuda.synchronize()
            name = f"{kind}_k{cycles}_seed{seed}"
            torch.save({"state_dict": model.state_dict(), "kind": kind, "cycles": cycles, "hidden": 16, "slow_dim": xs.shape[-1], "flow_dim": xf.shape[-1]}, output / f"{name}.pt")
            choices = []
            for threshold in protocol["thresholds"]:
                outcome = simulate(prediction[a:b], tuple(value[a:b] for value in market), hold=hold, threshold=threshold)
                choices.append((score_result(outcome), threshold, metrics(outcome)))
            score, threshold, result = max(choices, key=lambda item: item[0])
            row = {"id": name, "kind": kind, "cycles": cycles, "seed": seed, "threshold": threshold, "validation_score": score, "validation": result, "threshold_trials": [{"score": value[0], "threshold": value[1], "metrics": value[2]} for value in choices], "parameters": sum(p.numel() for p in model.parameters()), "training_loss": loss.item(), "elapsed_seconds": time.perf_counter()-model_started, "peak_cuda_bytes": torch.cuda.max_memory_allocated()}
            candidates.append(row)
            predictions[name] = prediction.detach()
            save_json(output / "progress.json", {"status": "training", "completed": len(candidates), "total": len(variants)*len(seeds), "latest": name})
            save_json(output / "candidates.json", candidates)
            print(f"{name}: validation return={result['net_return'][0]:+.4%}, Sharpe={result['daily_sharpe'][0]:.3f}", flush=True)
    best = max(candidates, key=lambda row: row["validation_score"])
    cash = best["validation_score"] <= 0
    selected = {"cash": cash, "candidate": best["id"], "threshold": best["threshold"], "hold": hold, "orderflow_sha256": provenance["orderflow_sha256"], "checkpoint": None if cash else best["id"] + ".pt", "research_only": True}
    save_json(output / "selected_model.json", selected)
    for row in candidates:
        prediction = predictions[row["id"]][b:]
        result = simulate(prediction, tuple(value[b:] for value in market), hold=hold, threshold=row["threshold"])
        row["exploration"] = metrics(result)
    chosen = torch.zeros_like(predictions[best["id"]][b:]) if cash else predictions[best["id"]][b:]
    result = simulate(chosen, tuple(value[b:] for value in market), hold=hold, threshold=best["threshold"])
    stress = simulate(chosen, tuple(value[b:] for value in market), hold=hold, threshold=best["threshold"], cost=0.0014)
    write_targets(output / "execution_targets.csv", dates[b:], result)
    active = simulate(predictions[best["id"]][b:], tuple(value[b:] for value in market), hold=hold, threshold=best["threshold"])
    if not active["liquidations"].item():
        write_targets(output / "research_candidate_targets.csv", dates[b:], active)
    report = {"protocol": protocol, "selected": selected, "selected_exploration": metrics(result), "double_cost": metrics(stress), "candidates": candidates, "elapsed_seconds": time.perf_counter()-started}
    save_json(output / "orderflow_report.json", report)
    rows = ["# 订单流与循环推理试验", "", f"训练 {start} 至 {validation_start}；验证至 {test_start}；探索至 {end}（UTC 排他）。", "", "短样本管线试验，市场区间曾被查看，不作为独立盈利证据。", "", f"正式选择：{'现金' if cash else best['id']}。探索净收益 {result['net_return'].item():+.2%}。", "", "| 模型 | 验证净收益 | 验证夏普 | 探索净收益 | 探索夏普 | 探索完整往返 |", "|---|---:|---:|---:|---:|---:|"]
    for row in candidates:
        v, e = row["validation"], row["exploration"]
        rows.append(f"| {row['id']} | {v['net_return'][0]:+.2%} | {v['daily_sharpe'][0]:.2f} | {e['net_return'][0]:+.2%} | {e['daily_sharpe'][0]:.2f} | {e['round_trips'][0]} |")
    (output / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    save_json(output / "progress.json", {"status": "complete", "completed": len(candidates), "total": len(candidates)})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=ROOT / "data" / "orderflow.duckdb")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "binance_usdm")
    parser.add_argument("--output-dir", type=Path, required=True)
    for name in ("start", "validation-start", "test-start", "end"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--hold", type=int, choices=[1, 3, 6], default=3)
    args = parser.parse_args()
    result = run(args.database, args.data_dir, args.output_dir, args.start, args.validation_start, args.test_start, args.end, args.epochs, tuple(args.seeds), args.window, args.hold)
    print(json.dumps(result["selected_exploration"]))
