"""Curated economic seed Factor library for Binance USD-M perpetual futures."""

from __future__ import annotations

from collections.abc import Collection

from alphagpt_binance.factors.ast import CANONICAL_FIELDS, FactorSpec, parse_factor

SEED_FACTOR_CATEGORIES: tuple[str, ...] = (
    "trend_momentum",
    "short_term_reversal",
    "volatility",
    "volume_imbalance",
    "funding_carry",
    "basis_premium",
    "open_interest",
)

_SEED_DEFINITIONS: tuple[tuple[str, str, str, str], ...] = (
    # Multi-horizon trend & momentum
    (
        "momentum_24h",
        "trend_momentum",
        "cs_rank(ts_pct_change(close, 24))",
        "Cross-sectional rank of 24-hour perpetual contract price momentum.",
    ),
    (
        "momentum_72h",
        "trend_momentum",
        "cs_rank(ts_pct_change(close, 72))",
        "Cross-sectional rank of 72-hour perpetual contract price momentum.",
    ),
    (
        "momentum_168h",
        "trend_momentum",
        "cs_rank(ts_pct_change(close, 168))",
        "Cross-sectional rank of 7-day perpetual contract price momentum.",
    ),
    (
        "ema_trend_24_168",
        "trend_momentum",
        "cs_rank(safe_div(ts_ema(close, 24), ts_ema(close, 168)))",
        "Cross-sectional rank of 24-hour to 168-hour EMA trend ratio.",
    ),
    # Short-term reversal
    (
        "reversal_4h",
        "short_term_reversal",
        "cs_rank(mul(-1.0, ts_pct_change(close, 4)))",
        "Cross-sectional rank of inverted 4-hour short-term return overreaction.",
    ),
    (
        "reversal_12h",
        "short_term_reversal",
        "cs_rank(mul(-1.0, ts_pct_change(close, 12)))",
        "Cross-sectional rank of inverted 12-hour short-term return mean reversion.",
    ),
    # Realized & downside volatility
    (
        "realized_vol_72h",
        "volatility",
        "cs_rank(ts_std(ts_pct_change(close, 1), 72))",
        "Cross-sectional rank of 72-hour realized 1-hour return volatility.",
    ),
    (
        "downside_vol_72h",
        "volatility",
        "ts_mean(clip(ts_pct_change(close, 1), -1.0, 0.0), 72)",
        "72-hour target-zero downside semi-deviation over negative 1-hour returns.",
    ),
    (
        "return_skew_72h",
        "volatility",
        "cs_rank(ts_skew(ts_pct_change(close, 1), 72))",
        "Cross-sectional rank of 72-hour 1-hour return skewness capturing downside tail asymmetry.",
    ),
    # Volume-price & taker buy/sell imbalance
    (
        "volume_surge_72h",
        "volume_imbalance",
        "cs_rank(ts_zscore(log1p(quote_volume), 72))",
        "Cross-sectional rank of 72-hour log quote-volume expansion z-score.",
    ),
    (
        "volume_price_corr_48h",
        "volume_imbalance",
        "cs_rank(ts_corr(ts_pct_change(close, 1), log1p(quote_volume), 48))",
        "Cross-sectional rank of 48-hour 1-hour return and log quote-volume correlation.",
    ),
    (
        "taker_buy_imbalance_24h",
        "volume_imbalance",
        "cs_rank(ts_mean(safe_div(taker_buy_quote_volume, quote_volume), 24))",
        "Cross-sectional rank of 24-hour aggressive taker buy share of quote volume.",
    ),
    (
        "taker_ratio_zscore_48h",
        "volume_imbalance",
        "cs_rank(ts_zscore(log1p(taker_buy_sell_vol_ratio), 48))",
        "Cross-sectional rank of 48-hour derivative taker buy/sell volume ratio innovation.",
    ),
    # Funding Settlement carry
    (
        "funding_carry_24h",
        "funding_carry",
        "cs_rank(mul(-1.0, ts_mean(funding_rate, 24)))",
        "Cross-sectional rank of 24-hour contrarian Funding Settlement carry.",
    ),
    (
        "funding_carry_72h",
        "funding_carry",
        "cs_rank(mul(-1.0, ts_mean(funding_rate, 72)))",
        "Cross-sectional rank of 72-hour smoothed Funding Settlement carry.",
    ),
    # Mark/index price basis & perpetual premium
    (
        "mark_index_basis_zscore_72h",
        "basis_premium",
        "cs_rank(ts_zscore(safe_div(mark_close, index_close), 72))",
        "Cross-sectional rank of 72-hour z-score of the mark-to-index price basis ratio.",
    ),
    (
        "premium_carry_24h",
        "basis_premium",
        "cs_rank(mul(-1.0, ts_mean(premium_close, 24)))",
        "Cross-sectional rank of 24-hour contrarian perpetual premium index carry.",
    ),
    # Open interest growth, volume-OI divergence, & price-OI divergence
    (
        "oi_growth_24h",
        "open_interest",
        "cs_rank(ts_pct_change(open_interest_value, 24))",
        "Cross-sectional rank of 24-hour open interest notional value growth.",
    ),
    (
        "oi_growth_72h",
        "open_interest",
        "cs_rank(ts_pct_change(open_interest, 72))",
        "Cross-sectional rank of 72-hour open interest contract count growth.",
    ),
    (
        "volume_oi_divergence_24h",
        "open_interest",
        "sub(cs_rank(ts_pct_change(quote_volume, 24)), "
        "cs_rank(ts_pct_change(open_interest_value, 24)))",
        "24-hour cross-sectional quote-volume growth rank minus open interest growth rank.",
    ),
    (
        "price_oi_divergence_24h",
        "open_interest",
        "sub(cs_rank(ts_pct_change(close, 24)), cs_rank(ts_pct_change(open_interest_value, 24)))",
        "24-hour cross-sectional price momentum rank minus open interest notional growth rank.",
    ),
    (
        "price_oi_corr_48h",
        "open_interest",
        "cs_rank(ts_corr(ts_pct_change(close, 1), ts_pct_change(open_interest_value, 1), 48))",
        "Cross-sectional rank of 48-hour 1-hour return vs open interest notional correlation.",
    ),
)

SEED_FACTORS: tuple[FactorSpec, ...] = tuple(
    FactorSpec(
        name=name,
        category=category,
        expr=parse_factor(expr_text, allowed_fields=CANONICAL_FIELDS),
        description=description,
    )
    for name, category, expr_text, description in _SEED_DEFINITIONS
)

_SEED_BY_NAME: dict[str, FactorSpec] = {spec.name: spec for spec in SEED_FACTORS}
_VALID_CATEGORIES: frozenset[str] = frozenset(SEED_FACTOR_CATEGORIES)


def get_seed_factors(categories: Collection[str] | None = None) -> tuple[FactorSpec, ...]:
    """Return curated seed FactorSpecs, optionally filtered by economic category."""
    if categories is None:
        return SEED_FACTORS
    requested = frozenset(categories)
    unknown = sorted(requested - _VALID_CATEGORIES)
    if unknown:
        raise ValueError(
            f"Unknown seed Factor category: {', '.join(unknown)} "
            f"(valid: {', '.join(SEED_FACTOR_CATEGORIES)})"
        )
    return tuple(spec for spec in SEED_FACTORS if spec.category in requested)


def get_seed_factor(name: str) -> FactorSpec:
    """Look up a single curated seed FactorSpec by name."""
    spec = _SEED_BY_NAME.get(name)
    if spec is None:
        raise KeyError(f"Unknown seed Factor: {name!r}")
    return spec
