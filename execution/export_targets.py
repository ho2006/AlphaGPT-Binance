import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from model_core.config import ROOT, SYMBOLS
from model_core.daily import save_json
from model_core.futures import load_futures, metrics, simulate


@torch.no_grad()
def export(directory, experiment, output, candidate=False):
    if output.exists():
        raise FileExistsError("Use a fresh target path")
    data, arrays = load_futures(directory)
    model = json.loads((experiment / "selected_model.json").read_text(encoding="utf-8"))
    if model["data_sha256"] != data.hashes:
        raise ValueError("Execution data differs from locked model data")
    config = model["config"]
    if candidate:
        config = json.loads((experiment / "futures_report.json").read_text(encoding="utf-8"))["best_active_candidate"]
    market = tuple(torch.tensor(value, dtype=torch.float64) for value in arrays)
    if config.get("cash"):
        prediction = torch.zeros_like(market[0])
    else:
        x = torch.tensor(data.features[..., [data.feature_names.index(name) for name in config["features"]]], dtype=torch.float64)
        x = ((x - torch.tensor(config["mean"], dtype=torch.float64)) / torch.tensor(config["std"], dtype=torch.float64)).clamp(-5, 5)
        design = torch.cat((x, torch.ones_like(x[..., :1])), dim=-1)
        prediction = design @ torch.tensor(config["weights"], dtype=torch.float64)
    start = int(data.dates.searchsorted(pd.Timestamp("2026-01-01", tz="UTC")))
    outcome = simulate(prediction[start:], tuple(value[start:] for value in market), threshold=config["threshold"], hold=model.get("hold", 6))
    if outcome["liquidations"].item():
        raise ValueError("Liquidated research candidate cannot be exported to execution")
    curve = pd.DataFrame({"execution_time": data.dates[start:] + pd.Timedelta(hours=4), "equity": outcome["equity"][:, 0].numpy()})
    for i, symbol in enumerate(SYMBOLS):
        curve[f"{symbol}_quantity"] = outcome["quantity"][:, 0, i].numpy() * (10000 / 3)
    output.parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(output, index=False)
    save_json(output.with_suffix(".json"), {"research_candidate_only": candidate, "source": str(experiment), "result": metrics(outcome)})
    return metrics(outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "binance_usdm")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    print(export(args.data_dir, args.experiment, args.output, args.candidate))
