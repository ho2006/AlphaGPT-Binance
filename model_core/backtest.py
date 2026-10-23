import math

import torch


def backtest(prediction, returns, threshold=0.0, hold=6, cost=0.0012):
    if prediction.shape != returns.shape or returns.ndim != 2 or not len(returns):
        raise ValueError("Prediction and returns must be nonempty [time, assets] arrays")
    if not isinstance(hold, int) or hold < 1 or not math.isfinite(cost) or not 0 <= cost < 1 or not math.isfinite(threshold):
        raise ValueError("Invalid holding period, threshold or costs")
    if not torch.isfinite(prediction).all() or not torch.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("Nonfinite inputs or invalid returns")
    decisions = (prediction[::hold] > threshold).to(torch.float64)
    position = decisions.repeat_interleave(hold, dim=0)[:len(returns)]
    previous = torch.cat((torch.zeros_like(position[:1]), position[:-1]))
    turnover = (position - previous).abs()
    growth = (1 - cost * turnover) * (1 + position * returns)
    growth[-1] *= 1 - cost * position[-1]
    equity = growth.cumprod(dim=0)
    portfolio = equity.mean(dim=1)
    peak = torch.cat((portfolio.new_ones(1), portfolio)).cummax(dim=0).values[1:]
    drawdown = (1 - portfolio / peak).max()
    pnl = portfolio[-1] - 1
    daily_equity = portfolio[5::6]
    daily_returns = daily_equity / torch.cat((portfolio.new_ones(1), daily_equity[:-1])) - 1 if len(daily_equity) else portfolio.new_zeros(1)
    sharpe = daily_returns.mean() / daily_returns.std(unbiased=False).clamp_min(1e-12) * math.sqrt(365)
    return {
        "net_return": pnl,
        "max_drawdown": drawdown,
        "daily_sharpe": sharpe,
        "fitness": torch.log(portfolio[-1]) - drawdown * 0.5,
        "asset_returns": equity[-1] - 1,
        "one_way_trades": turnover.sum() + position[-1].sum(),
        "exposure": position.mean(),
        "equity": portfolio,
        "asset_equity": equity,
        "position": position,
    }


def summarize(result):
    return {key: value.detach().cpu().tolist() for key, value in result.items() if key not in ("equity", "asset_equity", "position")}
