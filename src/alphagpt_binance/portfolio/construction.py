"""Pure-CPU cross-sectional Factor Portfolio construction, Risk Envelope, and attribution."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from alphagpt_binance.factors.ast import EPS
from alphagpt_binance.portfolio.config import (
    FactorPortfolioConfig,
    MacroOffsetConfig,
    PortfolioError,
)


@dataclass(frozen=True, slots=True)
class BarAttribution:
    """Exact per-Decision-Bar marginal Factor attribution for scores and target exposures."""

    decision_bar_ms: int
    symbols: tuple[str, ...]
    factor_names: tuple[str, ...]
    composite_scores: Mapping[str, float]
    raw_target_exposures: Mapping[str, float]
    target_exposures: Mapping[str, float]
    factor_score_contributions: Mapping[str, Mapping[str, float]]
    factor_exposure_contributions: Mapping[str, Mapping[str, float]]
    macro_offset_exposures: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class PortfolioDecision:
    """Risk-Envelope-validated target exposures and diagnostics for one Decision Bar."""

    decision_bar_ms: int
    target_exposures: Mapping[str, float]
    raw_target_exposures: Mapping[str, float]
    suppressed_symbols: tuple[str, ...]
    force_flattened_symbols: tuple[str, ...]
    gross_leverage: float
    net_exposure: float
    max_single_exposure: float
    vol_scale: float
    lagged_annual_volatility: float | None
    macro_offset_applied: float
    drawdown: float
    drawdown_scale: float
    kill_switch_triggered: bool
    attribution: BarAttribution


def compute_lagged_annual_volatility(
    returns: Sequence[float] | npt.NDArray[np.float64],
    *,
    lookback_bars: int = 168,
    min_observations: int = 24,
    annualization_hours: float = 8760.0,
) -> float | None:
    """Compute strictly causal lagged annualized volatility from closed bar returns."""
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        return None
    window = arr[-lookback_bars:]
    finite = window[np.isfinite(window)]
    if finite.size < min_observations:
        return None
    std = float(np.std(finite, ddof=1))
    if not math.isfinite(std) or std <= EPS:
        return None
    return std * math.sqrt(annualization_hours)


def compute_causal_macro_offset(
    reference_prices: Sequence[float] | npt.NDArray[np.float64],
    config: MacroOffsetConfig,
) -> float:
    """Compute a bounded, strictly causal low-frequency macro Net Exposure offset."""
    if not config.enabled or config.max_net_exposure <= 0.0:
        return 0.0
    prices = np.asarray(reference_prices, dtype=np.float64)
    if prices.ndim != 1 or prices.size <= config.lookback_bars:
        return 0.0
    latest = float(prices[-1])
    past = float(prices[-1 - config.lookback_bars])
    if not (math.isfinite(latest) and math.isfinite(past) and latest > 0.0 and past > 0.0):
        return 0.0
    ret = (latest / past) - 1.0
    raw = math.tanh(ret / config.scale_return) * config.max_net_exposure
    return float(max(-config.max_net_exposure, min(config.max_net_exposure, raw)))


def _extract_symbol_bool_vector(
    symbols: tuple[str, ...],
    values: Mapping[str, bool] | npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    if isinstance(values, np.ndarray):
        arr = np.asarray(values, dtype=bool)
        if arr.shape != (len(symbols),):
            raise PortfolioError(
                f"universe_mask shape {arr.shape} does not match symbol count {len(symbols)}"
            )
        return arr.copy()
    return np.array([bool(values.get(sym, False)) for sym in symbols], dtype=bool)


def _extract_symbol_float_vector(
    symbols: tuple[str, ...],
    values: Mapping[str, float] | npt.NDArray[np.float64],
    *,
    default: float,
    label: str,
) -> npt.NDArray[np.float64]:
    if isinstance(values, np.ndarray):
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (len(symbols),):
            raise PortfolioError(
                f"{label} shape {arr.shape} does not match symbol count {len(symbols)}"
            )
        return arr.copy()
    return np.array([float(values.get(sym, default)) for sym in symbols], dtype=np.float64)


def _water_fill_positive(
    scores: npt.NDArray[np.float64],
    *,
    total: float,
    cap: float,
) -> npt.NDArray[np.float64]:
    """Allocate `total >= 0` across positive `scores` subject to `0 <= w_i <= cap`."""
    n = scores.size
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or total <= EPS or cap <= EPS:
        return out

    max_capacity = n * cap
    target = min(total, max_capacity)
    remaining = target
    free = np.ones(n, dtype=bool)

    for _ in range(n + 1):
        free_idx = np.flatnonzero(free)
        if free_idx.size == 0 or remaining <= 1e-15:
            break
        free_scores = scores[free_idx]
        score_sum = float(np.sum(free_scores))
        if score_sum <= 1e-15:
            alloc = np.full(free_idx.size, remaining / free_idx.size, dtype=np.float64)
        else:
            alloc = remaining * (free_scores / score_sum)
        over = alloc > cap + 1e-15
        if not bool(np.any(over)):
            out[free_idx] = np.minimum(alloc, cap)
            remaining = 0.0
            break
        capped_idx = free_idx[over]
        out[capped_idx] = cap
        free[capped_idx] = False
        remaining = max(0.0, target - float(np.sum(out)))

    return out


def _project_box_sum(
    values: npt.NDArray[np.float64],
    *,
    target_sum: float,
    cap: float,
) -> npt.NDArray[np.float64]:
    """Project `values` onto `{x : |x_i| <= cap, sum(x) == target_sum}` via monotone shift."""
    n = values.size
    if n == 0 or cap <= EPS:
        return np.zeros(n, dtype=np.float64)
    max_sum = n * cap
    feasible_sum = max(-max_sum, min(max_sum, target_sum))

    lo = float(np.min(values)) - cap - 1.0
    hi = float(np.max(values)) + cap + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        clipped_sum = float(np.sum(np.clip(values - mid, -cap, cap)))
        if abs(clipped_sum - feasible_sum) <= 1e-14:
            lo = hi = mid
            break
        if clipped_sum > feasible_sum:
            lo = mid
        else:
            hi = mid
    shift = 0.5 * (lo + hi)
    return np.clip(values - shift, -cap, cap)


def _freeze_mapping(data: dict[str, float]) -> Mapping[str, float]:
    return MappingProxyType(data)


def _freeze_nested_mapping(data: dict[str, dict[str, float]]) -> Mapping[str, Mapping[str, float]]:
    return MappingProxyType({k: MappingProxyType(v) for k, v in data.items()})


class FactorPortfolioEngine:
    """Pure-CPU cross-sectional Factor Portfolio constructor and Risk Envelope enforcer."""

    def __init__(self, config: FactorPortfolioConfig) -> None:
        self._config = config
        self._kill_switch_triggered = False
        self._carried_factor_exposures: dict[str, dict[str, float]] = {}
        self._carried_macro_exposures: dict[str, float] = {}

    @property
    def config(self) -> FactorPortfolioConfig:
        return self._config

    @property
    def kill_switch_triggered(self) -> bool:
        return self._kill_switch_triggered

    def latch_kill_switch(self) -> None:
        """Latch the drawdown Kill-Switch (e.g. when carrying state across fold boundaries)."""
        self._kill_switch_triggered = True

    def reset_kill_switch(self) -> None:
        """Explicitly clear a latched drawdown Kill-Switch after operator review."""
        self._kill_switch_triggered = False

    def export_state(self) -> dict[str, object]:
        """Export carried Factor attribution and Kill-Switch latch state for persistence."""
        return {
            "kill_switch_triggered": bool(self._kill_switch_triggered),
            "carried_factor_exposures": {
                sym: {fname: float(val) for fname, val in fmap.items()}
                for sym, fmap in self._carried_factor_exposures.items()
            },
            "carried_macro_exposures": {
                sym: float(val) for sym, val in self._carried_macro_exposures.items()
            },
        }

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore carried Factor attribution and Kill-Switch latch state across restarts."""
        self._kill_switch_triggered = bool(state.get("kill_switch_triggered", False))
        raw_factors = state.get("carried_factor_exposures")
        self._carried_factor_exposures = {}
        if isinstance(raw_factors, Mapping):
            for sym, fmap in raw_factors.items():
                if isinstance(fmap, Mapping):
                    self._carried_factor_exposures[str(sym).strip().upper()] = {
                        str(fname): float(val) for fname, val in fmap.items()
                    }
        raw_macro = state.get("carried_macro_exposures")
        self._carried_macro_exposures = {}
        if isinstance(raw_macro, Mapping):
            for sym, val in raw_macro.items():
                self._carried_macro_exposures[str(sym).strip().upper()] = float(val)

    def _normalize_factor_cross_section(
        self,
        raw_vals: npt.NDArray[np.float64],
        eligible_mask: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.float64]:
        risk = self._config.risk_envelope
        out = np.full(raw_vals.size, np.nan, dtype=np.float64)
        valid = eligible_mask & np.isfinite(raw_vals)
        if not bool(np.any(valid)):
            return out

        vals = raw_vals[valid]
        if risk.score_normalization == "cs_zscore":
            mean = float(np.mean(vals))
            centered = vals - mean
            std = float(np.std(centered, ddof=0))
            normed = centered / std if std > EPS else np.zeros_like(centered)
        elif risk.score_normalization == "cs_demean":
            normed = vals - float(np.mean(vals))
        else:
            normed = vals.copy()

        if risk.score_clip is not None:
            normed = np.clip(normed, -risk.score_clip, risk.score_clip)
        out[valid] = normed
        return out

    def _apply_no_trade_band(
        self,
        *,
        symbols: tuple[str, ...],
        raw_target: npt.NDArray[np.float64],
        current: npt.NDArray[np.float64],
        eligible_mask: npt.NDArray[np.bool_],
        force_flatten_set: frozenset[str],
        effective_gross_cap: float,
        effective_single_cap: float,
        effective_max_net: float,
        bypass_all: bool,
    ) -> tuple[npt.NDArray[np.float64], tuple[str, ...]]:
        band = self._config.risk_envelope.no_trade_band
        if bypass_all or band <= 0.0:
            return raw_target.copy(), ()

        target = raw_target.copy()
        suppressed_indices: list[int] = []

        for idx, sym in enumerate(symbols):
            if sym in force_flatten_set or not bool(eligible_mask[idx]):
                continue
            cur_val = float(current[idx])
            if not math.isfinite(cur_val):
                continue
            if abs(cur_val) > effective_single_cap + 1e-12:
                continue
            if abs(float(raw_target[idx]) - cur_val) < band:
                target[idx] = cur_val
                suppressed_indices.append(idx)

        # Release suppressed contracts if carrying them would breach portfolio Risk Envelope caps.
        while suppressed_indices:
            gross = float(np.sum(np.abs(target)))
            net = float(np.sum(target))
            gross_excess = gross - (effective_gross_cap + 1e-9)
            net_excess = abs(net) - (effective_max_net + 1e-9)
            if gross_excess <= 0.0 and net_excess <= 0.0:
                break

            best_pos = 0
            best_score = -math.inf
            for pos, idx in enumerate(suppressed_indices):
                old_val = float(target[idx])
                new_val = float(raw_target[idx])
                score = 0.0
                if gross_excess > 0.0:
                    score += abs(old_val) - abs(new_val)
                if net_excess > 0.0:
                    new_net = net - old_val + new_val
                    score += abs(net) - abs(new_net)
                if score > best_score or (
                    abs(score - best_score) <= 1e-15
                    and abs(old_val - new_val)
                    > abs(
                        float(target[suppressed_indices[best_pos]])
                        - float(raw_target[suppressed_indices[best_pos]])
                    )
                ):
                    best_score = score
                    best_pos = pos

            released_idx = suppressed_indices.pop(best_pos)
            target[released_idx] = raw_target[released_idx]

        suppressed_names = tuple(symbols[idx] for idx in suppressed_indices)
        return target, suppressed_names

    def decide_bar(
        self,
        *,
        decision_bar_ms: int,
        symbols: Sequence[str],
        universe_mask: Mapping[str, bool] | npt.NDArray[np.bool_],
        factor_values: Mapping[str, Mapping[str, float] | npt.NDArray[np.float64]],
        current_exposures: Mapping[str, float] | npt.NDArray[np.float64],
        drawdown: float,
        force_flatten_symbols: Collection[str] = (),
        lagged_annual_volatility: float | None = None,
        macro_offset_signal: float | None = None,
    ) -> PortfolioDecision:
        """Evaluate Factor scores and enforce the hard Risk Envelope for one Decision Bar."""
        norm_symbols = tuple(sym.strip().upper() for sym in symbols)
        if not norm_symbols or len(set(norm_symbols)) != len(norm_symbols):
            raise PortfolioError("symbols must be a non-empty sequence of unique contract names")

        risk = self._config.risk_envelope
        factor_names = self._config.factor_names
        n_syms = len(norm_symbols)
        n_factors = len(factor_names)

        if not math.isfinite(drawdown) or drawdown < 0.0:
            raise PortfolioError(f"drawdown must be finite and >= 0, got {drawdown!r}")

        mask_arr = _extract_symbol_bool_vector(norm_symbols, universe_mask)
        cur_arr = _extract_symbol_float_vector(
            norm_symbols, current_exposures, default=0.0, label="current_exposures"
        )
        force_set = frozenset(sym.strip().upper() for sym in force_flatten_symbols if sym.strip())
        eligible_mask = mask_arr.copy()
        for idx, sym in enumerate(norm_symbols):
            if sym in force_set:
                eligible_mask[idx] = False

        # Step 1: Cross-sectional Factor normalization + missing-value weight renormalization.
        z_matrix = np.full((n_factors, n_syms), np.nan, dtype=np.float64)
        weights = np.array([fw.weight for fw in self._config.factors], dtype=np.float64)
        for k, fname in enumerate(factor_names):
            if fname not in factor_values:
                raise PortfolioError(f"Missing Factor values for {fname!r}")
            raw_vec = _extract_symbol_float_vector(
                norm_symbols,
                factor_values[fname],
                default=math.nan,
                label=f"factor_values[{fname!r}]",
            )
            z_matrix[k] = self._normalize_factor_cross_section(raw_vec, eligible_mask)

        score_contrib_matrix = np.zeros((n_factors, n_syms), dtype=np.float64)
        composite_scores = np.full(n_syms, np.nan, dtype=np.float64)

        for i in range(n_syms):
            if not bool(eligible_mask[i]):
                continue
            valid_k = np.isfinite(z_matrix[:, i])
            if not bool(np.any(valid_k)):
                continue
            abs_weight_sum = float(np.sum(np.abs(weights[valid_k])))
            if abs_weight_sum <= EPS:
                continue
            renorm_w = weights[valid_k] / abs_weight_sum
            contribs = renorm_w * z_matrix[valid_k, i]
            score_contrib_matrix[valid_k, i] = contribs
            composite_scores[i] = float(np.sum(contribs))

        # Step 2: Drawdown brake & Kill-Switch latch.
        if drawdown >= risk.drawdown_kill_threshold:
            self._kill_switch_triggered = True
        if self._kill_switch_triggered:
            drawdown_scale = 0.0
        elif drawdown >= risk.drawdown_half_threshold:
            drawdown_scale = 0.5
        else:
            drawdown_scale = 1.0

        # Step 3: Lagged volatility target scaling.
        if (
            risk.target_annual_volatility is not None
            and lagged_annual_volatility is not None
            and math.isfinite(lagged_annual_volatility)
            and lagged_annual_volatility > EPS
        ):
            raw_vol_scale = risk.target_annual_volatility / lagged_annual_volatility
            vol_scale = float(min(max(raw_vol_scale, risk.vol_scale_min), risk.vol_scale_max))
        else:
            vol_scale = 1.0

        effective_gross_cap = (
            min(risk.base_gross_leverage * vol_scale, risk.max_gross_leverage) * drawdown_scale
        )
        effective_single_cap = risk.max_single_exposure * drawdown_scale

        # Step 4: Cross-sectional dollar-neutral allocation + optional macro Net Exposure offset.
        scored_mask = eligible_mask & np.isfinite(composite_scores)
        scored_idx = np.flatnonzero(scored_mask)

        raw_target = np.zeros(n_syms, dtype=np.float64)
        raw_factor_exp = np.zeros((n_factors, n_syms), dtype=np.float64)
        raw_macro_exp = np.zeros(n_syms, dtype=np.float64)
        macro_offset_applied = 0.0

        if (
            not self._kill_switch_triggered
            and effective_gross_cap > EPS
            and effective_single_cap > EPS
            and scored_idx.size >= risk.min_active_contracts
        ):
            active_scores = composite_scores[scored_idx]
            mean_score = float(np.mean(active_scores))
            demeaned_scores = active_scores - mean_score

            # Demeaned per-factor contributions sum identically to demeaned_scores.
            active_score_contribs = score_contrib_matrix[:, scored_idx]
            demeaned_contribs = active_score_contribs - np.mean(
                active_score_contribs, axis=1, keepdims=True
            )

            pos_local = np.flatnonzero(demeaned_scores > EPS)
            neg_local = np.flatnonzero(demeaned_scores < -EPS)

            dn_active = np.zeros(scored_idx.size, dtype=np.float64)
            if pos_local.size > 0 and neg_local.size > 0:
                side_gross = min(
                    0.5 * effective_gross_cap,
                    pos_local.size * effective_single_cap,
                    neg_local.size * effective_single_cap,
                )
                dn_active[pos_local] = _water_fill_positive(
                    demeaned_scores[pos_local],
                    total=side_gross,
                    cap=effective_single_cap,
                )
                dn_active[neg_local] = -_water_fill_positive(
                    -demeaned_scores[neg_local],
                    total=side_gross,
                    cap=effective_single_cap,
                )

            if risk.macro_offset.enabled and risk.macro_offset.max_net_exposure > 0.0:
                raw_signal = 0.0 if macro_offset_signal is None else float(macro_offset_signal)
                if not math.isfinite(raw_signal):
                    raw_signal = 0.0
                max_net = risk.macro_offset.max_net_exposure * drawdown_scale
                desired_net = max(-max_net, min(max_net, raw_signal))
                desired_net = max(-effective_gross_cap, min(effective_gross_cap, desired_net))

                if abs(desired_net) > EPS:
                    shifted = dn_active + (desired_net / scored_idx.size)
                    projected = _project_box_sum(
                        shifted,
                        target_sum=desired_net,
                        cap=effective_single_cap,
                    )
                    proj_gross = float(np.sum(np.abs(projected)))
                    gross_scale = (
                        effective_gross_cap / proj_gross
                        if proj_gross > effective_gross_cap + 1e-12
                        else 1.0
                    )
                    final_active = projected * gross_scale
                    factor_part = dn_active * gross_scale
                    macro_part = final_active - factor_part
                    macro_offset_applied = float(np.sum(macro_part))
                else:
                    final_active = dn_active
                    factor_part = dn_active
                    macro_part = np.zeros(scored_idx.size, dtype=np.float64)
            else:
                final_active = dn_active
                factor_part = dn_active
                macro_part = np.zeros(scored_idx.size, dtype=np.float64)

            raw_target[scored_idx] = final_active
            raw_macro_exp[scored_idx] = macro_part

            for local_pos, sym_idx in enumerate(scored_idx):
                denom = float(demeaned_scores[local_pos])
                f_exp = float(factor_part[local_pos])
                if abs(denom) > EPS and abs(f_exp) > 0.0:
                    mult = f_exp / denom
                    raw_factor_exp[:, sym_idx] = mult * demeaned_contribs[:, local_pos]
                else:
                    raw_factor_exp[:, sym_idx] = 0.0

        # Step 5: Apply No-Trade Band with hard Risk Envelope safety release.
        effective_max_net = (
            min(risk.macro_offset.max_net_exposure * drawdown_scale, effective_gross_cap)
            if risk.macro_offset.enabled
            else min(risk.max_net_exposure * drawdown_scale, effective_gross_cap)
        )
        final_target, suppressed_symbols = self._apply_no_trade_band(
            symbols=norm_symbols,
            raw_target=raw_target,
            current=cur_arr,
            eligible_mask=eligible_mask,
            force_flatten_set=force_set,
            effective_gross_cap=effective_gross_cap,
            effective_single_cap=effective_single_cap,
            effective_max_net=effective_max_net,
            bypass_all=self._kill_switch_triggered,
        )
        suppressed_set = frozenset(suppressed_symbols)

        # Step 6: Build exact final per-Factor exposure attribution (carrying suppressed legs).
        final_factor_exp = raw_factor_exp.copy()
        final_macro_exp = raw_macro_exp.copy()
        abs_weights = np.abs(weights)
        abs_weight_total = float(np.sum(abs_weights))

        for idx, sym in enumerate(norm_symbols):
            if sym in suppressed_set:
                target_val = float(final_target[idx])
                carried_factors = self._carried_factor_exposures.get(sym)
                carried_macro = self._carried_macro_exposures.get(sym, 0.0)
                if abs(target_val) <= EPS:
                    final_factor_exp[:, idx] = 0.0
                    final_macro_exp[idx] = 0.0
                elif (
                    carried_factors is not None
                    and abs(sum(carried_factors.values()) + carried_macro) > EPS
                ):
                    prev_total = sum(carried_factors.values()) + carried_macro
                    ratio = target_val / prev_total
                    for k, fname in enumerate(factor_names):
                        final_factor_exp[k, idx] = carried_factors.get(fname, 0.0) * ratio
                    final_macro_exp[idx] = carried_macro * ratio
                else:
                    raw_total = float(np.sum(raw_factor_exp[:, idx])) + float(raw_macro_exp[idx])
                    if abs(raw_total) > EPS:
                        ratio = target_val / raw_total
                        final_factor_exp[:, idx] = raw_factor_exp[:, idx] * ratio
                        final_macro_exp[idx] = raw_macro_exp[idx] * ratio
                    else:
                        final_factor_exp[:, idx] = target_val * (abs_weights / abs_weight_total)
                        final_macro_exp[idx] = 0.0

            # Persist carried attribution for future No-Trade Band continuity.
            self._carried_factor_exposures[sym] = {
                fname: float(final_factor_exp[k, idx]) for k, fname in enumerate(factor_names)
            }
            self._carried_macro_exposures[sym] = float(final_macro_exp[idx])

        macro_offset_applied = float(np.sum(final_macro_exp))

        force_flattened = tuple(
            sym
            for idx, sym in enumerate(norm_symbols)
            if (sym in force_set or not bool(mask_arr[idx]) or self._kill_switch_triggered)
            and abs(float(cur_arr[idx])) > 0.0
        )

        target_map = {sym: float(final_target[i]) for i, sym in enumerate(norm_symbols)}
        raw_target_map = {sym: float(raw_target[i]) for i, sym in enumerate(norm_symbols)}
        composite_map = {sym: float(composite_scores[i]) for i, sym in enumerate(norm_symbols)}
        macro_map = {sym: float(final_macro_exp[i]) for i, sym in enumerate(norm_symbols)}

        score_contrib_map = {
            fname: {sym: float(score_contrib_matrix[k, i]) for i, sym in enumerate(norm_symbols)}
            for k, fname in enumerate(factor_names)
        }
        exposure_contrib_map = {
            fname: {sym: float(final_factor_exp[k, i]) for i, sym in enumerate(norm_symbols)}
            for k, fname in enumerate(factor_names)
        }

        attribution = BarAttribution(
            decision_bar_ms=decision_bar_ms,
            symbols=norm_symbols,
            factor_names=factor_names,
            composite_scores=_freeze_mapping(composite_map),
            raw_target_exposures=_freeze_mapping(raw_target_map),
            target_exposures=_freeze_mapping(target_map),
            factor_score_contributions=_freeze_nested_mapping(score_contrib_map),
            factor_exposure_contributions=_freeze_nested_mapping(exposure_contrib_map),
            macro_offset_exposures=_freeze_mapping(macro_map),
        )

        gross_lev = float(np.sum(np.abs(final_target)))
        net_exp = float(np.sum(final_target))
        max_single = float(np.max(np.abs(final_target))) if n_syms > 0 else 0.0

        return PortfolioDecision(
            decision_bar_ms=decision_bar_ms,
            target_exposures=attribution.target_exposures,
            raw_target_exposures=attribution.raw_target_exposures,
            suppressed_symbols=suppressed_symbols,
            force_flattened_symbols=force_flattened,
            gross_leverage=gross_lev,
            net_exposure=net_exp,
            max_single_exposure=max_single,
            vol_scale=vol_scale,
            lagged_annual_volatility=lagged_annual_volatility,
            macro_offset_applied=macro_offset_applied,
            drawdown=float(drawdown),
            drawdown_scale=drawdown_scale,
            kill_switch_triggered=self._kill_switch_triggered,
            attribution=attribution,
        )

    def attribute_held_bar(
        self,
        *,
        decision_bar_ms: int,
        symbols: Sequence[str],
        universe_mask: Mapping[str, bool] | npt.NDArray[np.bool_],
        factor_values: Mapping[str, Mapping[str, float] | npt.NDArray[np.float64]],
        current_exposures: Mapping[str, float] | npt.NDArray[np.float64],
    ) -> BarAttribution:
        """Record causal score and carried exposure attribution on a non-rebalance Decision Bar."""
        norm_symbols = tuple(sym.strip().upper() for sym in symbols)
        if not norm_symbols or len(set(norm_symbols)) != len(norm_symbols):
            raise PortfolioError("symbols must be a non-empty sequence of unique contract names")

        factor_names = self._config.factor_names
        n_syms = len(norm_symbols)
        n_factors = len(factor_names)

        mask_arr = _extract_symbol_bool_vector(norm_symbols, universe_mask)
        cur_arr = _extract_symbol_float_vector(
            norm_symbols, current_exposures, default=0.0, label="current_exposures"
        )
        weights = np.array([fw.weight for fw in self._config.factors], dtype=np.float64)
        abs_weights = np.abs(weights)
        abs_weight_total = float(np.sum(abs_weights))

        z_matrix = np.full((n_factors, n_syms), np.nan, dtype=np.float64)
        for k, fname in enumerate(factor_names):
            if fname not in factor_values:
                raise PortfolioError(f"Missing Factor values for {fname!r}")
            raw_vec = _extract_symbol_float_vector(
                norm_symbols,
                factor_values[fname],
                default=math.nan,
                label=f"factor_values[{fname!r}]",
            )
            z_matrix[k] = self._normalize_factor_cross_section(raw_vec, mask_arr)

        score_contrib_matrix = np.zeros((n_factors, n_syms), dtype=np.float64)
        composite_scores = np.full(n_syms, np.nan, dtype=np.float64)
        for i in range(n_syms):
            if not bool(mask_arr[i]):
                continue
            valid_k = np.isfinite(z_matrix[:, i])
            if not bool(np.any(valid_k)):
                continue
            w_sum = float(np.sum(np.abs(weights[valid_k])))
            if w_sum <= EPS:
                continue
            contribs = (weights[valid_k] / w_sum) * z_matrix[valid_k, i]
            score_contrib_matrix[valid_k, i] = contribs
            composite_scores[i] = float(np.sum(contribs))

        held_factor_exp = np.zeros((n_factors, n_syms), dtype=np.float64)
        held_macro_exp = np.zeros(n_syms, dtype=np.float64)
        for idx, sym in enumerate(norm_symbols):
            cur_val = float(cur_arr[idx])
            if abs(cur_val) <= EPS:
                continue
            carried_factors = self._carried_factor_exposures.get(sym)
            carried_macro = self._carried_macro_exposures.get(sym, 0.0)
            if (
                carried_factors is not None
                and abs(sum(carried_factors.values()) + carried_macro) > EPS
            ):
                prev_total = sum(carried_factors.values()) + carried_macro
                ratio = cur_val / prev_total
                for k, fname in enumerate(factor_names):
                    held_factor_exp[k, idx] = carried_factors.get(fname, 0.0) * ratio
                held_macro_exp[idx] = carried_macro * ratio
            else:
                held_factor_exp[:, idx] = cur_val * (abs_weights / abs_weight_total)
                held_macro_exp[idx] = 0.0

        cur_map = {sym: float(cur_arr[i]) for i, sym in enumerate(norm_symbols)}
        composite_map = {sym: float(composite_scores[i]) for i, sym in enumerate(norm_symbols)}
        macro_map = {sym: float(held_macro_exp[i]) for i, sym in enumerate(norm_symbols)}
        score_contrib_map = {
            fname: {sym: float(score_contrib_matrix[k, i]) for i, sym in enumerate(norm_symbols)}
            for k, fname in enumerate(factor_names)
        }
        exposure_contrib_map = {
            fname: {sym: float(held_factor_exp[k, i]) for i, sym in enumerate(norm_symbols)}
            for k, fname in enumerate(factor_names)
        }

        return BarAttribution(
            decision_bar_ms=decision_bar_ms,
            symbols=norm_symbols,
            factor_names=factor_names,
            composite_scores=_freeze_mapping(composite_map),
            raw_target_exposures=_freeze_mapping(cur_map),
            target_exposures=_freeze_mapping(cur_map),
            factor_score_contributions=_freeze_nested_mapping(score_contrib_map),
            factor_exposure_contributions=_freeze_nested_mapping(exposure_contrib_map),
            macro_offset_exposures=_freeze_mapping(macro_map),
        )
