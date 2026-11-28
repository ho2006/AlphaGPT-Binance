"""Typed configuration and JSON serialization for Factor Portfolio and Risk Envelope."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from alphagpt_binance.factors import (
    CANONICAL_FIELDS,
    FactorSpec,
    format_factor,
    get_seed_factor,
    parse_factor,
)

ScoreNormalization = Literal["cs_zscore", "cs_demean", "none"]
PORTFOLIO_SCHEMA_VERSION: int = 1


class PortfolioError(RuntimeError):
    """Base error for Factor Portfolio configuration and construction."""


@dataclass(frozen=True, slots=True)
class FactorWeight:
    """One weighted causal Factor inside a Factor Portfolio."""

    factor: FactorSpec
    weight: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.weight) or self.weight == 0.0:
            raise ValueError(f"Factor weight must be finite and non-zero, got {self.weight!r}")
        object.__setattr__(self, "weight", float(self.weight))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.factor.name,
            "category": self.factor.category,
            "expr": format_factor(self.factor.expr),
            "description": self.factor.description,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FactorWeight:
        if not isinstance(payload, dict):
            raise PortfolioError("FactorWeight payload must be a JSON object")
        weight_raw = payload.get("weight")
        if not isinstance(weight_raw, (int, float)) or isinstance(weight_raw, bool):
            raise PortfolioError(f"Invalid FactorWeight weight: {weight_raw!r}")

        seed_name = payload.get("seed")
        if seed_name is not None:
            if not isinstance(seed_name, str) or not seed_name.strip():
                raise PortfolioError(f"Invalid seed Factor name: {seed_name!r}")
            spec = get_seed_factor(seed_name.strip())
            return cls(factor=spec, weight=float(weight_raw))

        name = payload.get("name")
        expr_text = payload.get("expr")
        if not isinstance(name, str) or not name.strip():
            raise PortfolioError(f"Missing or invalid Factor name: {name!r}")
        if not isinstance(expr_text, str) or not expr_text.strip():
            raise PortfolioError(f"Missing or invalid Factor expression for {name!r}")
        category = str(payload.get("category", "custom"))
        description = str(payload.get("description", ""))
        expr = parse_factor(expr_text, allowed_fields=CANONICAL_FIELDS)
        spec = FactorSpec(
            name=name.strip(),
            category=category,
            expr=expr,
            description=description,
        )
        return cls(factor=spec, weight=float(weight_raw))


@dataclass(frozen=True, slots=True)
class MacroOffsetConfig:
    """Independently toggleable low-frequency causal macro Net Exposure offset."""

    enabled: bool = False
    max_net_exposure: float = 0.25
    lookback_bars: int = 168
    reference_symbol: str | None = "BTCUSDT"
    scale_return: float = 0.15

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_net_exposure) or self.max_net_exposure < 0.0:
            raise ValueError(
                f"macro_offset.max_net_exposure must be >= 0, got {self.max_net_exposure}"
            )
        if self.lookback_bars < 1:
            raise ValueError(f"macro_offset.lookback_bars must be >= 1, got {self.lookback_bars}")
        if not math.isfinite(self.scale_return) or self.scale_return <= 0.0:
            raise ValueError(f"macro_offset.scale_return must be > 0, got {self.scale_return}")
        if self.reference_symbol is not None:
            cleaned = self.reference_symbol.strip().upper()
            object.__setattr__(self, "reference_symbol", cleaned if cleaned else None)
        object.__setattr__(self, "max_net_exposure", float(self.max_net_exposure))
        object.__setattr__(self, "scale_return", float(self.scale_return))

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_net_exposure": self.max_net_exposure,
            "lookback_bars": self.lookback_bars,
            "reference_symbol": self.reference_symbol,
            "scale_return": self.scale_return,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MacroOffsetConfig:
        if not isinstance(payload, dict):
            raise PortfolioError("macro_offset payload must be a JSON object")
        return cls(
            enabled=bool(payload.get("enabled", False)),
            max_net_exposure=float(payload.get("max_net_exposure", 0.25)),
            lookback_bars=int(payload.get("lookback_bars", 168)),
            reference_symbol=(
                None
                if payload.get("reference_symbol") is None
                else str(payload["reference_symbol"])
            ),
            scale_return=float(payload.get("scale_return", 0.15)),
        )


@dataclass(frozen=True, slots=True)
class RiskEnvelopeConfig:
    """Hard pre-trade and portfolio-level Risk Envelope constraints."""

    base_gross_leverage: float = 1.0
    max_gross_leverage: float = 2.0
    max_single_exposure: float = 0.20
    max_net_exposure: float = 0.05
    no_trade_band: float = 0.02
    target_annual_volatility: float | None = 0.30
    vol_lookback_bars: int = 168
    vol_min_observations: int = 24
    vol_scale_min: float = 0.25
    vol_scale_max: float = 2.0
    annualization_hours: float = 8760.0
    drawdown_half_threshold: float = 0.15
    drawdown_kill_threshold: float = 0.25
    min_active_contracts: int = 2
    score_normalization: ScoreNormalization = "cs_zscore"
    score_clip: float | None = 3.0
    macro_offset: MacroOffsetConfig = field(default_factory=MacroOffsetConfig)

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_gross_leverage) or self.max_gross_leverage <= 0.0:
            raise ValueError(f"max_gross_leverage must be > 0, got {self.max_gross_leverage}")
        if not math.isfinite(self.base_gross_leverage) or not (
            0.0 < self.base_gross_leverage <= self.max_gross_leverage
        ):
            raise ValueError(
                f"base_gross_leverage ({self.base_gross_leverage}) must lie in "
                f"(0, max_gross_leverage={self.max_gross_leverage}]"
            )
        if not math.isfinite(self.max_single_exposure) or self.max_single_exposure <= 0.0:
            raise ValueError(f"max_single_exposure must be > 0, got {self.max_single_exposure}")
        if not math.isfinite(self.max_net_exposure) or self.max_net_exposure < 0.0:
            raise ValueError(f"max_net_exposure must be >= 0, got {self.max_net_exposure}")
        if not math.isfinite(self.no_trade_band) or self.no_trade_band < 0.0:
            raise ValueError(f"no_trade_band must be >= 0, got {self.no_trade_band}")
        if self.target_annual_volatility is not None and (
            not math.isfinite(self.target_annual_volatility) or self.target_annual_volatility <= 0.0
        ):
            raise ValueError(
                f"target_annual_volatility must be > 0 or None, got {self.target_annual_volatility}"
            )
        if self.vol_lookback_bars < 2:
            raise ValueError(f"vol_lookback_bars must be >= 2, got {self.vol_lookback_bars}")
        if self.vol_min_observations < 2 or self.vol_min_observations > self.vol_lookback_bars:
            raise ValueError(
                f"vol_min_observations ({self.vol_min_observations}) must lie in "
                f"[2, vol_lookback_bars={self.vol_lookback_bars}]"
            )
        if (
            not math.isfinite(self.vol_scale_min)
            or not math.isfinite(self.vol_scale_max)
            or self.vol_scale_min <= 0.0
            or self.vol_scale_max < self.vol_scale_min
        ):
            raise ValueError(
                f"Invalid vol scale bounds: [{self.vol_scale_min}, {self.vol_scale_max}]"
            )
        if not math.isfinite(self.annualization_hours) or self.annualization_hours <= 0.0:
            raise ValueError(f"annualization_hours must be > 0, got {self.annualization_hours}")
        if not (0.0 < self.drawdown_half_threshold < self.drawdown_kill_threshold <= 1.0):
            raise ValueError(
                "Drawdown bounds must satisfy "
                "0 < drawdown_half_threshold < drawdown_kill_threshold <= 1"
            )
        if self.min_active_contracts < 2:
            raise ValueError(
                f"min_active_contracts must be >= 2 for long-short construction, "
                f"got {self.min_active_contracts}"
            )
        if self.score_normalization not in ("cs_zscore", "cs_demean", "none"):
            raise ValueError(f"Unsupported score_normalization: {self.score_normalization!r}")
        if self.score_clip is not None and (
            not math.isfinite(self.score_clip) or self.score_clip <= 0.0
        ):
            raise ValueError(f"score_clip must be > 0 or None, got {self.score_clip}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_gross_leverage": self.base_gross_leverage,
            "max_gross_leverage": self.max_gross_leverage,
            "max_single_exposure": self.max_single_exposure,
            "max_net_exposure": self.max_net_exposure,
            "no_trade_band": self.no_trade_band,
            "target_annual_volatility": self.target_annual_volatility,
            "vol_lookback_bars": self.vol_lookback_bars,
            "vol_min_observations": self.vol_min_observations,
            "vol_scale_min": self.vol_scale_min,
            "vol_scale_max": self.vol_scale_max,
            "annualization_hours": self.annualization_hours,
            "drawdown_half_threshold": self.drawdown_half_threshold,
            "drawdown_kill_threshold": self.drawdown_kill_threshold,
            "min_active_contracts": self.min_active_contracts,
            "score_normalization": self.score_normalization,
            "score_clip": self.score_clip,
            "macro_offset": self.macro_offset.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RiskEnvelopeConfig:
        if not isinstance(payload, dict):
            raise PortfolioError("risk_envelope payload must be a JSON object")
        macro_raw = payload.get("macro_offset")
        macro_cfg = (
            MacroOffsetConfig.from_dict(macro_raw) if macro_raw is not None else MacroOffsetConfig()
        )
        target_vol_raw = payload.get("target_annual_volatility", 0.30)
        score_clip_raw = payload.get("score_clip", 3.0)
        norm_raw = str(payload.get("score_normalization", "cs_zscore"))
        norm: ScoreNormalization
        if norm_raw == "cs_zscore":
            norm = "cs_zscore"
        elif norm_raw == "cs_demean":
            norm = "cs_demean"
        elif norm_raw == "none":
            norm = "none"
        else:
            raise PortfolioError(f"Unsupported score_normalization: {norm_raw!r}")
        return cls(
            base_gross_leverage=float(payload.get("base_gross_leverage", 1.0)),
            max_gross_leverage=float(payload.get("max_gross_leverage", 2.0)),
            max_single_exposure=float(payload.get("max_single_exposure", 0.20)),
            max_net_exposure=float(payload.get("max_net_exposure", 0.05)),
            no_trade_band=float(payload.get("no_trade_band", 0.02)),
            target_annual_volatility=None if target_vol_raw is None else float(target_vol_raw),
            vol_lookback_bars=int(payload.get("vol_lookback_bars", 168)),
            vol_min_observations=int(payload.get("vol_min_observations", 24)),
            vol_scale_min=float(payload.get("vol_scale_min", 0.25)),
            vol_scale_max=float(payload.get("vol_scale_max", 2.0)),
            annualization_hours=float(payload.get("annualization_hours", 8760.0)),
            drawdown_half_threshold=float(payload.get("drawdown_half_threshold", 0.15)),
            drawdown_kill_threshold=float(payload.get("drawdown_kill_threshold", 0.25)),
            min_active_contracts=int(payload.get("min_active_contracts", 2)),
            score_normalization=norm,
            score_clip=None if score_clip_raw is None else float(score_clip_raw),
            macro_offset=macro_cfg,
        )


@dataclass(frozen=True, slots=True)
class FactorPortfolioConfig:
    """Locked, serializable configuration for an interpretable Factor Portfolio."""

    name: str
    factors: tuple[FactorWeight, ...]
    risk_envelope: RiskEnvelopeConfig = field(default_factory=RiskEnvelopeConfig)
    rebalance_cadence_hours: int = 1
    description: str = ""

    def __post_init__(self) -> None:
        cleaned = self.name.strip()
        if not cleaned:
            raise ValueError("FactorPortfolioConfig.name must be non-empty")
        if not self.factors:
            raise ValueError("FactorPortfolioConfig requires at least one FactorWeight")
        names = [fw.factor.name for fw in self.factors]
        if len(set(names)) != len(names):
            raise ValueError("FactorPortfolioConfig contains duplicate Factor names")
        if self.rebalance_cadence_hours < 1 or 24 % self.rebalance_cadence_hours != 0:
            raise ValueError(
                "rebalance_cadence_hours must divide 24 evenly (e.g. 1, 4, 8), "
                f"got {self.rebalance_cadence_hours}"
            )
        object.__setattr__(self, "name", cleaned)
        object.__setattr__(self, "factors", tuple(self.factors))

    @property
    def factor_names(self) -> tuple[str, ...]:
        return tuple(fw.factor.name for fw in self.factors)

    @property
    def factor_specs(self) -> tuple[FactorSpec, ...]:
        return tuple(fw.factor for fw in self.factors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PORTFOLIO_SCHEMA_VERSION,
            "name": self.name,
            "description": self.description,
            "rebalance_cadence_hours": self.rebalance_cadence_hours,
            "factors": [fw.to_dict() for fw in self.factors],
            "risk_envelope": self.risk_envelope.to_dict(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FactorPortfolioConfig:
        if not isinstance(payload, dict):
            raise PortfolioError("FactorPortfolioConfig payload must be a JSON object")
        version = payload.get("schema_version", PORTFOLIO_SCHEMA_VERSION)
        if version != PORTFOLIO_SCHEMA_VERSION:
            raise PortfolioError(
                f"Unsupported FactorPortfolioConfig schema_version {version!r}; "
                f"expected {PORTFOLIO_SCHEMA_VERSION}"
            )
        raw_factors = payload.get("factors")
        if not isinstance(raw_factors, list) or not raw_factors:
            raise PortfolioError("FactorPortfolioConfig requires a non-empty 'factors' list")
        factors = tuple(FactorWeight.from_dict(item) for item in raw_factors)
        risk_raw = payload.get("risk_envelope")
        risk_cfg = (
            RiskEnvelopeConfig.from_dict(risk_raw) if risk_raw is not None else RiskEnvelopeConfig()
        )
        return cls(
            name=str(payload.get("name", "")),
            factors=factors,
            risk_envelope=risk_cfg,
            rebalance_cadence_hours=int(payload.get("rebalance_cadence_hours", 1)),
            description=str(payload.get("description", "")),
        )

    @classmethod
    def from_json(cls, raw_json: str) -> FactorPortfolioConfig:
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise PortfolioError(f"Invalid FactorPortfolioConfig JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise PortfolioError("FactorPortfolioConfig JSON root must be an object")
        return cls.from_dict(payload)


def load_portfolio_config(path: Path | str) -> FactorPortfolioConfig:
    """Load and validate a locked FactorPortfolioConfig JSON file from disk."""
    file_path = Path(path)
    if not file_path.is_file():
        raise PortfolioError(f"Factor Portfolio config file not found: {file_path}")
    return FactorPortfolioConfig.from_json(file_path.read_text(encoding="utf-8"))
