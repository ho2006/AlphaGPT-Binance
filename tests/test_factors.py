"""Behavior, causality, Universe/NaN isolation, and CPU/CUDA parity tests for causal Factors."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphagpt_binance.data import (
    ContractSpec,
    ParquetMarketStore,
    UniverseConfig,
    build_dynamic_universe,
)
from alphagpt_binance.data.store import FUNDING_RATES_SCHEMA
from alphagpt_binance.factors import (
    AST_SCHEMA_VERSION,
    CANONICAL_FIELDS,
    MAX_AST_DEPTH,
    OPERATOR_SPECS,
    SEED_FACTOR_CATEGORIES,
    SEED_FACTORS,
    ConstNode,
    FactorDepthError,
    FactorEvaluationError,
    FactorPanel,
    FactorSyntaxError,
    FactorValidationError,
    FieldNode,
    OpNode,
    evaluate_factor_catalog,
    evaluate_factor_cpu,
    evaluate_factors_cpu,
    factor_from_dict,
    factor_from_json,
    factor_to_dict,
    factor_to_json,
    format_factor,
    get_seed_factor,
    get_seed_factors,
    load_factor_panel,
    parse_factor,
)


def test_operator_catalog_contains_expected_strictly_causal_primitives() -> None:
    expected_ops = {
        "ts_mean",
        "ts_std",
        "ts_zscore",
        "ts_delta",
        "ts_pct_change",
        "ts_rank",
        "ts_ema",
        "ts_corr",
        "ts_skew",
        "cs_rank",
        "cs_zscore",
        "cs_demean",
        "add",
        "sub",
        "mul",
        "safe_div",
        "abs",
        "sign",
        "log1p",
        "clip",
    }
    assert set(OPERATOR_SPECS) == expected_ops
    assert MAX_AST_DEPTH == 3
    assert AST_SCHEMA_VERSION == 1
    assert {"close", "quote_volume", "funding_rate", "open_interest_value", "mark_close"}.issubset(
        CANONICAL_FIELDS
    )


@pytest.mark.parametrize(
    ("expr_text", "expected_depth"),
    [
        ("close", 0),
        ("-1.5", 0),
        ("ts_mean(close, 24)", 1),
        ("ts_std(close, 24)", 1),
        ("ts_zscore(close, 24)", 1),
        ("ts_delta(close, 6)", 1),
        ("ts_pct_change(close, 12)", 1),
        ("ts_rank(close, 16)", 1),
        ("ts_ema(close, 24)", 1),
        ("ts_corr(close, volume, 48)", 1),
        ("ts_skew(close, 24)", 1),
        ("cs_rank(close)", 1),
        ("cs_zscore(close)", 1),
        ("cs_demean(close)", 1),
        ("add(close, open)", 1),
        ("sub(mark_close, index_close)", 1),
        ("mul(-1.0, funding_rate)", 1),
        ("safe_div(taker_buy_quote_volume, quote_volume)", 1),
        ("abs(premium_close)", 1),
        ("sign(funding_rate)", 1),
        ("log1p(quote_volume)", 1),
        ("clip(funding_rate, -0.05, 0.05)", 1),
        ("cs_rank(ts_pct_change(close, 24))", 2),
        ("cs_rank(safe_div(ts_ema(close, 24), ts_ema(close, 168)))", 3),
        ("ts_std(clip(ts_pct_change(close, 1), -1.0, 0.0), 72)", 3),
        (
            "sub(cs_rank(ts_pct_change(close, 24)), "
            "cs_rank(ts_pct_change(open_interest_value, 24)))",
            3,
        ),
        ("cs_zscore(ts_corr(ts_pct_change(close, 1), log1p(quote_volume), 48))", 3),
    ],
)
def test_valid_factor_ast_round_trips_losslessly_across_text_and_json(
    expr_text: str,
    expected_depth: int,
) -> None:
    node = parse_factor(expr_text)
    assert node.depth == expected_depth
    assert node.depth <= MAX_AST_DEPTH

    canonical_text = format_factor(node)
    reparsed_from_text = parse_factor(canonical_text)
    assert reparsed_from_text == node
    assert hash(reparsed_from_text) == hash(node)
    assert format_factor(reparsed_from_text) == canonical_text

    encoded_json = factor_to_json(node)
    reparsed_from_json = factor_from_json(encoded_json)
    assert reparsed_from_json == node
    assert factor_from_dict(factor_to_dict(node)) == node
    assert json.loads(encoded_json)["schema_version"] == AST_SCHEMA_VERSION


@pytest.mark.parametrize(
    "invalid_expr",
    [
        "future_shift(close, -1)",
        "ts_lead(close, 1)",
        "rolling_max(close, 24)",
        "cs_rank(unknown_op(close))",
    ],
)
def test_illegal_operator_rejected_at_parse_and_json_deserialization(invalid_expr: str) -> None:
    with pytest.raises(FactorValidationError, match="Unsupported operator"):
        parse_factor(invalid_expr)

    bad_payload = {
        "schema_version": AST_SCHEMA_VERSION,
        "ast": {
            "kind": "op",
            "op": "future_shift",
            "args": [{"kind": "field", "name": "close"}],
            "params": {"window": 1},
        },
    }
    with pytest.raises(FactorValidationError, match="Unsupported operator"):
        factor_from_dict(bad_payload)


@pytest.mark.parametrize(
    "deep_expr",
    [
        "cs_rank(cs_zscore(ts_mean(ts_pct_change(close, 24), 12)))",
        "abs(cs_rank(safe_div(ts_ema(close, 12), ts_ema(close, 48))))",
        "cs_demean(ts_std(clip(ts_pct_change(close, 1), -1.0, 0.0), 24))",
    ],
)
def test_expression_exceeding_max_depth_rejected_at_parse_and_json_load(deep_expr: str) -> None:
    with pytest.raises(FactorDepthError, match="depth"):
        parse_factor(deep_expr)

    deep_json = json.dumps(
        {
            "schema_version": AST_SCHEMA_VERSION,
            "ast": {
                "kind": "op",
                "op": "abs",
                "args": [
                    {
                        "kind": "op",
                        "op": "cs_rank",
                        "args": [
                            {
                                "kind": "op",
                                "op": "ts_mean",
                                "args": [
                                    {
                                        "kind": "op",
                                        "op": "ts_pct_change",
                                        "args": [{"kind": "field", "name": "close"}],
                                        "params": {"window": 24},
                                    }
                                ],
                                "params": {"window": 12},
                            }
                        ],
                        "params": {},
                    }
                ],
                "params": {},
            },
        }
    )
    with pytest.raises(FactorDepthError, match="depth"):
        factor_from_json(deep_json)


@pytest.mark.parametrize(
    ("bad_expr", "exc_type"),
    [
        ("", FactorSyntaxError),
        ("ts_mean(close, )", FactorSyntaxError),
        ("ts_mean(close 24)", FactorSyntaxError),
        ("cs_rank(close))", FactorSyntaxError),
        ("ts_mean(close, 0)", FactorValidationError),
        ("ts_mean(close, -5)", FactorValidationError),
        ("ts_mean(close, 2.5)", FactorValidationError),
        ("ts_std(close, 1)", FactorValidationError),
        ("ts_zscore(close, 1)", FactorValidationError),
        ("ts_rank(close, 1)", FactorValidationError),
        ("ts_corr(close, volume, 1)", FactorValidationError),
        ("ts_skew(close, 2)", FactorValidationError),
        ("cs_rank(close, 24)", FactorValidationError),
        ("add(close)", FactorValidationError),
        ("clip(close, 2.0, -2.0)", FactorValidationError),
        ("clip(close, 1.0)", FactorValidationError),
    ],
)
def test_malformed_syntax_and_invalid_operator_arguments_rejected(
    bad_expr: str,
    exc_type: type[Exception],
) -> None:
    with pytest.raises(exc_type):
        parse_factor(bad_expr)


def test_direct_ast_construction_enforces_invariants_and_reports_metadata() -> None:
    with pytest.raises(FactorValidationError):
        ConstNode(float("nan"))
    with pytest.raises(FactorValidationError):
        ConstNode(float("inf"))
    with pytest.raises(FactorValidationError):
        FieldNode("bad field!")
    with pytest.raises(FactorValidationError):
        OpNode("ts_mean", (FieldNode("close"),), (("window", True),))

    expr = parse_factor("  cs_rank(safe_div(ts_ema(close, 24), ts_ema(close, 168))) \n")
    assert expr == parse_factor("cs_rank(safe_div(ts_ema(close, 24), ts_ema(close, 168)))")
    assert parse_factor(" close ") == FieldNode("close")
    assert expr.referenced_fields() == frozenset({"close"})
    assert expr.node_count == 6
    assert expr.operator_count == 4

    with pytest.raises(FactorSyntaxError):
        parse_factor("   \t\n ")
    with pytest.raises(FactorValidationError, match="schema_version"):
        factor_from_dict(
            {
                "schema_version": 1.0,
                "ast": {"kind": "field", "name": "close"},
            }
        )

    with pytest.raises(FactorValidationError, match="field"):
        parse_factor("cs_rank(nonexistent_field)", allowed_fields=CANONICAL_FIELDS)


_ALL_OPERATOR_EXPRS: tuple[str, ...] = (
    "close",
    "-2.5",
    "ts_mean(close, 8)",
    "ts_std(close, 8)",
    "ts_zscore(close, 8)",
    "ts_delta(close, 5)",
    "ts_pct_change(close, 5)",
    "ts_rank(close, 8)",
    "ts_ema(close, 10)",
    "ts_corr(close, quote_volume, 8)",
    "ts_skew(close, 8)",
    "cs_rank(close)",
    "cs_zscore(close)",
    "cs_demean(close)",
    "add(close, open)",
    "sub(mark_close, index_close)",
    "mul(-1.0, funding_rate)",
    "safe_div(taker_buy_quote_volume, quote_volume)",
    "abs(funding_rate)",
    "sign(funding_rate)",
    "log1p(funding_rate)",
    "clip(funding_rate, -0.0002, 0.0002)",
    "cs_rank(safe_div(ts_ema(close, 6), ts_ema(close, 18)))",
    "ts_mean(clip(ts_pct_change(close, 1), -1.0, 0.0), 12)",
    "cs_zscore(ts_corr(ts_pct_change(close, 1), log1p(quote_volume), 10))",
)


HOUR_MS = 3_600_000


def _make_panel(
    fields: dict[str, np.ndarray],
    *,
    universe_mask: np.ndarray | None = None,
    symbols: tuple[str, ...] | None = None,
) -> FactorPanel:
    first = next(iter(fields.values()))
    t_len, n_syms = first.shape
    bars = np.arange(1, t_len + 1, dtype=np.int64) * HOUR_MS
    syms = symbols if symbols is not None else tuple(f"SYM{i}USDT" for i in range(n_syms))
    mask = (
        np.ones((t_len, n_syms), dtype=bool)
        if universe_mask is None
        else np.asarray(universe_mask, dtype=bool)
    )
    return FactorPanel(
        decision_bars_ms=bars,
        symbols=syms,
        fields={k: np.asarray(v, dtype=np.float64) for k, v in fields.items()},
        universe_mask=mask,
    )


def _assert_allclose_nan(actual: np.ndarray, expected: np.ndarray, *, atol: float = 1e-12) -> None:
    assert actual.shape == expected.shape
    actual_nan = np.isnan(actual)
    expected_nan = np.isnan(expected)
    assert np.array_equal(actual_nan, expected_nan), (
        f"NaN mask mismatch:\nactual={actual}\nexpected={expected}"
    )
    finite = ~expected_nan
    if np.any(finite):
        np.testing.assert_allclose(actual[finite], expected[finite], rtol=0.0, atol=atol)


def test_cpu_time_series_operators_match_worked_numerical_examples() -> None:
    x = np.array(
        [
            [10.0, 2.0],
            [20.0, 2.0],
            [30.0, 2.0],
            [math.nan, 2.0],
            [50.0, 8.0],
            [20.0, 5.0],
        ],
        dtype=np.float64,
    )
    y = np.array(
        [
            [1.0, 10.0],
            [2.0, 8.0],
            [3.0, 6.0],
            [4.0, 4.0],
            [5.0, 2.0],
            [2.0, 5.0],
        ],
        dtype=np.float64,
    )
    panel = _make_panel({"close": x, "volume": y})

    # ts_mean(close, 3)
    expected_mean = np.array(
        [
            [math.nan, math.nan],
            [math.nan, math.nan],
            [20.0, 2.0],
            [math.nan, 2.0],
            [math.nan, 4.0],
            [math.nan, 5.0],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("ts_mean(close, 3)", panel), expected_mean)

    # ts_std(close, 3): sample std (ddof=1)
    expected_std = np.array(
        [
            [math.nan, math.nan],
            [math.nan, math.nan],
            [10.0, 0.0],
            [math.nan, 0.0],
            [math.nan, math.sqrt(12.0)],
            [math.nan, 3.0],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("ts_std(close, 3)", panel), expected_std)

    # ts_zscore(close, 3): finite constant window -> 0.0, NaN window -> NaN
    expected_z = np.array(
        [
            [math.nan, math.nan],
            [math.nan, math.nan],
            [1.0, 0.0],
            [math.nan, 0.0],
            [math.nan, (8.0 - 4.0) / math.sqrt(12.0)],
            [math.nan, 0.0],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("ts_zscore(close, 3)", panel), expected_z)

    # ts_delta(close, 2)
    expected_delta = np.array(
        [
            [math.nan, math.nan],
            [math.nan, math.nan],
            [20.0, 0.0],
            [math.nan, 0.0],
            [20.0, 6.0],
            [math.nan, 3.0],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("ts_delta(close, 2)", panel), expected_delta)

    # ts_pct_change(close, 1)
    expected_pct = np.array(
        [
            [math.nan, math.nan],
            [1.0, 0.0],
            [0.5, 0.0],
            [math.nan, 0.0],
            [math.nan, 3.0],
            [-0.6, -0.375],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("ts_pct_change(close, 1)", panel), expected_pct)

    # ts_rank(close, 3): mid-rank in [0, 1]
    expected_rank = np.array(
        [
            [math.nan, math.nan],
            [math.nan, math.nan],
            [1.0, 0.5],
            [math.nan, 0.5],
            [math.nan, 1.0],
            [math.nan, 0.5],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("ts_rank(close, 3)", panel), expected_rank)

    # ts_ema(close, 3): alpha = 0.5, resets cleanly after NaN without zero-filling
    expected_ema = np.array(
        [
            [10.0, 2.0],
            [15.0, 2.0],
            [22.5, 2.0],
            [math.nan, 2.0],
            [50.0, 5.0],
            [35.0, 5.0],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("ts_ema(close, 3)", panel), expected_ema)

    # ts_corr(close, volume, 3):
    # col 0 t=2: [10,20,30] vs [1,2,3] -> +1.0
    # col 1 t=4: [2,2,8] vs [6,4,2] -> -12 / sqrt(24 * 8) = -sqrt(3)/2
    # col 1 t=5: [2,8,5] vs [4,2,5] -> -6 / sqrt(18 * 14/3) = -sqrt(21)/7
    expected_corr = np.array(
        [
            [math.nan, math.nan],
            [math.nan, math.nan],
            [1.0, math.nan],
            [math.nan, math.nan],
            [math.nan, -math.sqrt(3.0) / 2.0],
            [math.nan, -math.sqrt(21.0) / 7.0],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("ts_corr(close, volume, 3)", panel), expected_corr)

    # ts_skew(close, 3): [10,20,30] -> 0.0; [2,2,2] -> 0.0; [2,2,8] -> +sqrt(3); [2,8,5] -> 0.0
    expected_skew = np.array(
        [
            [math.nan, math.nan],
            [math.nan, math.nan],
            [0.0, 0.0],
            [math.nan, 0.0],
            [math.nan, math.sqrt(3.0)],
            [math.nan, 0.0],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("ts_skew(close, 3)", panel), expected_skew)

    # Window longer than panel returns all NaN without crashing
    too_long = evaluate_factor_cpu("ts_mean(close, 24)", panel)
    assert np.all(np.isnan(too_long))


def test_cpu_cross_sectional_and_elementwise_operators_match_worked_examples() -> None:
    x = np.array(
        [
            [10.0, 20.0, 30.0, 999.0],
            [5.0, 2.0, 5.0, math.nan],
            [7.0, 7.0, 7.0, 100.0],
            [4.0, math.nan, math.nan, 100.0],
        ],
        dtype=np.float64,
    )
    y = np.array(
        [
            [2.0, 0.0, -5.0, 1.0],
            [math.nan, 2.0, 2.0, 1.0],
            [1.0, -1.0, 0.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
        ],
        dtype=np.float64,
    )
    mask = np.array(
        [
            [True, True, True, False],
            [True, True, True, True],
            [True, True, True, False],
            [True, True, True, False],
        ],
        dtype=bool,
    )
    panel = _make_panel({"close": x, "volume": y}, universe_mask=mask)

    # cs_rank: centered mid-rank in [-1, 1], out-of-universe & <2 valid rows -> NaN
    expected_cs_rank = np.array(
        [
            [-1.0, 0.0, 1.0, math.nan],
            [0.5, -1.0, 0.5, math.nan],
            [0.0, 0.0, 0.0, math.nan],
            [math.nan, math.nan, math.nan, math.nan],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("cs_rank(close)", panel), expected_cs_rank)

    # cs_zscore: sample std across valid in-universe contracts only
    expected_cs_z = np.array(
        [
            [-1.0, 0.0, 1.0, math.nan],
            [1.0 / math.sqrt(3.0), -2.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), math.nan],
            [0.0, 0.0, 0.0, math.nan],
            [math.nan, math.nan, math.nan, math.nan],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("cs_zscore(close)", panel), expected_cs_z)

    # cs_demean: subtract mean of valid in-universe contracts only
    expected_cs_dm = np.array(
        [
            [-10.0, 0.0, 10.0, math.nan],
            [1.0, -2.0, 1.0, math.nan],
            [0.0, 0.0, 0.0, math.nan],
            [math.nan, math.nan, math.nan, math.nan],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("cs_demean(close)", panel), expected_cs_dm)

    # Elementwise ops: safe_div never returns inf or 0 on zero denominator; signed log1p; clip
    expected_div = np.array(
        [
            [5.0, math.nan, -6.0, math.nan],
            [math.nan, 1.0, 2.5, math.nan],
            [7.0, -7.0, math.nan, math.nan],
            [2.0, math.nan, math.nan, math.nan],
        ]
    )
    _assert_allclose_nan(evaluate_factor_cpu("safe_div(close, volume)", panel), expected_div)

    elem_panel = _make_panel(
        {
            "close": np.array([[math.e - 1.0, -(math.e - 1.0), 0.0, math.nan]]),
            "volume": np.array([[2.0, -3.0, 5.0, 1.0]]),
        }
    )
    _assert_allclose_nan(
        evaluate_factor_cpu("log1p(close)", elem_panel),
        np.array([[1.0, -1.0, 0.0, math.nan]]),
    )
    _assert_allclose_nan(
        evaluate_factor_cpu("abs(volume)", elem_panel),
        np.array([[2.0, 3.0, 5.0, 1.0]]),
    )
    _assert_allclose_nan(
        evaluate_factor_cpu("sign(volume)", elem_panel),
        np.array([[1.0, -1.0, 1.0, 1.0]]),
    )
    _assert_allclose_nan(
        evaluate_factor_cpu("clip(volume, -1.5, 3.0)", elem_panel),
        np.array([[2.0, -1.5, 3.0, 1.0]]),
    )
    _assert_allclose_nan(
        evaluate_factor_cpu("add(close, volume)", elem_panel),
        np.array([[math.e + 1.0, -(math.e - 1.0) - 3.0, 5.0, math.nan]]),
    )
    _assert_allclose_nan(
        evaluate_factor_cpu("sub(volume, close)", elem_panel),
        np.array([[2.0 - (math.e - 1.0), -3.0 + (math.e - 1.0), 5.0, math.nan]]),
    )
    _assert_allclose_nan(
        evaluate_factor_cpu("mul(volume, 2.0)", elem_panel),
        np.array([[4.0, -6.0, 10.0, 2.0]]),
    )


def test_universe_exclusion_and_nan_never_pollute_in_universe_contracts_or_zero_fill() -> None:
    rng = np.random.default_rng(7)
    t_len, n_syms = 48, 6
    base_close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(t_len, n_syms)), axis=0))
    base_vol = np.exp(rng.uniform(8.0, 12.0, size=(t_len, n_syms)))
    # Contract 4 has missing derivative metric on bars 10..20
    base_oi = np.exp(rng.uniform(10.0, 14.0, size=(t_len, n_syms)))
    base_oi[10:21, 4] = math.nan

    mask = np.ones((t_len, n_syms), dtype=bool)
    # Contract 3 enters Universe only at bar 30 (was out-of-universe for bars 0..29)
    mask[:30, 3] = False
    # Contract 5 is permanently out of Universe
    mask[:, 5] = False

    panel_a = _make_panel(
        {"close": base_close, "quote_volume": base_vol, "open_interest_value": base_oi},
        universe_mask=mask,
    )

    # Violently perturb out-of-universe contract 5 and pre-entry bars of contract 3
    close_b = base_close.copy()
    vol_b = base_vol.copy()
    oi_b = base_oi.copy()
    close_b[:, 5] = 1e12
    vol_b[:, 5] = 1e15
    oi_b[:, 5] = -1e12

    panel_b = _make_panel(
        {"close": close_b, "quote_volume": vol_b, "open_interest_value": oi_b},
        universe_mask=mask,
    )

    exprs = [
        "cs_rank(ts_pct_change(close, 12))",
        "cs_zscore(ts_pct_change(close, 12))",
        "cs_demean(ts_pct_change(close, 12))",
        "cs_rank(ts_pct_change(open_interest_value, 6))",
        "cs_zscore(ts_corr(ts_pct_change(close, 1), log1p(quote_volume), 12))",
        "ts_std(clip(ts_pct_change(close, 1), -1.0, 0.0), 12)",
    ]
    batch_a = evaluate_factors_cpu(exprs, panel_a)
    batch_b = evaluate_factors_cpu(exprs, panel_b)
    assert batch_a.shape == (len(exprs), t_len, n_syms)

    for idx, expr_str in enumerate(exprs):
        out_a = batch_a[idx]
        out_b = batch_b[idx]
        # Out-of-universe contract 5 and pre-entry contract 3 must always be NaN
        assert np.all(np.isnan(out_a[:, 5])), expr_str
        assert np.all(np.isnan(out_a[:30, 3])), expr_str
        # In-universe contracts are bit-for-bit unaffected by out-of-universe perturbations
        assert np.array_equal(out_a[:, :5], out_b[:, :5], equal_nan=True), expr_str

    # Newly entered contract 3 at bar 30 has valid 12h momentum immediately using its prior bars
    mom_a = batch_a[0]
    assert np.isfinite(mom_a[30, 3])
    # Missing OI on contract 4 during bars 10..20 remains NaN (never zero-filled)
    oi_growth = batch_a[3]
    assert np.all(np.isnan(oi_growth[10:21, 4]))
    assert np.all(np.isfinite(oi_growth[10:21, :3]))


def test_prefix_invariance_holds_bit_for_bit_across_all_20_operators_and_composites() -> None:
    panel_orig = _make_full_synthetic_usdm_panel(t_len=64, n_syms=6, seed=42)
    t_cut = 35

    fields_mut = {k: v.copy() for k, v in panel_orig.fields.items()}
    for arr in fields_mut.values():
        arr[t_cut + 1 :, :] = arr[t_cut + 1 :, :] * -999.0 + 12345.0
        arr[t_cut + 2, 0] = math.nan
    mask_mut = panel_orig.universe_mask.copy()
    mask_mut[t_cut + 1 :, :] = ~mask_mut[t_cut + 1 :, :]

    panel_mut = FactorPanel(
        decision_bars_ms=panel_orig.decision_bars_ms,
        symbols=panel_orig.symbols,
        fields=fields_mut,
        universe_mask=mask_mut,
    )

    res_orig = evaluate_factors_cpu(_ALL_OPERATOR_EXPRS, panel_orig)
    res_mut = evaluate_factors_cpu(_ALL_OPERATOR_EXPRS, panel_mut)

    for idx, expr_str in enumerate(_ALL_OPERATOR_EXPRS):
        assert np.array_equal(
            res_orig[idx, : t_cut + 1, :],
            res_mut[idx, : t_cut + 1, :],
            equal_nan=True,
        ), f"Prefix invariance violated for {expr_str}"


def test_constant_real_price_series_with_non_power_of_two_windows_have_exact_zero_dispersion() -> (
    None
):
    t_len, n_syms = 96, 35
    const_px = np.full((t_len, n_syms), 95_123.45, dtype=np.float64)
    const_px[:, 1] = 3_000.12
    varying_vol = np.linspace(100.0, 200.0, t_len)[:, None] * np.ones((1, n_syms))
    panel = _make_panel({"close": const_px, "quote_volume": varying_vol})

    # Time-series dispersion on strictly constant 95123.45 / 3000.12 over non-power-of-2 window=72
    ts_std_out = evaluate_factor_cpu("ts_std(close, 72)", panel)
    ts_z_out = evaluate_factor_cpu("ts_zscore(close, 72)", panel)
    ts_skew_out = evaluate_factor_cpu("ts_skew(close, 72)", panel)
    ts_corr_out = evaluate_factor_cpu("ts_corr(close, quote_volume, 72)", panel)

    np.testing.assert_array_equal(ts_std_out[71:, :], 0.0)
    np.testing.assert_array_equal(ts_z_out[71:, :], 0.0)
    np.testing.assert_array_equal(ts_skew_out[71:, :], 0.0)
    assert np.all(np.isnan(ts_corr_out[71:, :]))

    # Cross-sectional zscore on 35 identical contracts at 95123.45 (non-power-of-2 count)
    all_equal_panel = _make_panel({"close": np.full((8, 35), 95_123.45, dtype=np.float64)})
    cs_z_out = evaluate_factor_cpu("cs_zscore(close)", all_equal_panel)
    np.testing.assert_array_equal(cs_z_out, 0.0)


def test_load_factor_panel_from_parquet_store_aligns_bars_universe_and_funding_causally(
    tmp_path: Path,
) -> None:
    store = ParquetMarketStore(tmp_path / "usdm_store")
    start_ms = int(datetime(2025, 1, 1, 0, 0, tzinfo=UTC).timestamp() * 1000)
    hours = 24 * 40  # 40 days so contracts satisfy 30d min listing & weekly rebalance
    opens = start_ms + np.arange(hours, dtype=np.int64) * HOUR_MS
    closes = opens + HOUR_MS - 1
    decisions = opens + HOUR_MS

    def _bars(sym: str, base_px: float, qvol: float, oi_missing_before: int) -> pd.DataFrame:
        trend = np.linspace(1.0, 1.2, hours)
        px = base_px * trend
        qv = np.full(hours, qvol, dtype=np.float64)
        vol = qv / px
        oi = np.where(np.arange(hours) < oi_missing_before, math.nan, 1_000_000.0 * trend)
        nan_col = np.full(hours, math.nan, dtype=np.float64)
        return pd.DataFrame(
            {
                "symbol": [sym] * hours,
                "open_time_ms": opens,
                "close_time_ms": closes,
                "decision_bar_ms": decisions,
                "open": px,
                "high": px * 1.01,
                "low": px * 0.99,
                "close": px,
                "volume": vol,
                "quote_volume": qv,
                "trade_count": np.full(hours, 100, dtype=np.int64),
                "taker_buy_volume": vol * 0.55,
                "taker_buy_quote_volume": qv * 0.55,
                "mark_open": px * 1.0005,
                "mark_high": px * 1.0105,
                "mark_low": px * 0.9905,
                "mark_close": px * 1.0005,
                "index_open": px,
                "index_high": px * 1.01,
                "index_low": px * 0.99,
                "index_close": px,
                "premium_open": np.full(hours, 0.0005, dtype=np.float64),
                "premium_high": np.full(hours, 0.0006, dtype=np.float64),
                "premium_low": np.full(hours, 0.0004, dtype=np.float64),
                "premium_close": np.full(hours, 0.0005, dtype=np.float64),
                "open_interest": oi,
                "open_interest_value": oi * px,
                "top_trader_account_ls_ratio": nan_col,
                "top_trader_position_ls_ratio": nan_col,
                "global_account_ls_ratio": nan_col,
                "taker_buy_sell_vol_ratio": nan_col,
                "metrics_sample_count": np.where(
                    np.arange(hours) < oi_missing_before, 0, 12
                ).astype(np.int32),
            }
        )

    def _funding(sym: str, rate_step: float) -> pd.DataFrame:
        # 8-hour Funding Settlements starting at start_ms + 8h (first 7 bars have no prior funding)
        times = [start_ms + h * HOUR_MS for h in range(8, hours + 1, 8)]
        return pd.DataFrame(
            {
                "symbol": [sym] * len(times),
                "funding_time_ms": np.array(times, dtype=np.int64),
                "funding_rate": np.array(
                    [rate_step * (idx + 1) for idx in range(len(times))], dtype=np.float64
                ),
                "funding_interval_hours": np.full(len(times), 8, dtype=np.int32),
            }
        )

    specs = [
        ContractSpec(
            symbol=sym,
            pair=sym,
            contract_type="PERPETUAL",
            status="TRADING",
            base_asset=sym.removesuffix("USDT"),
            quote_asset="USDT",
            margin_asset="USDT",
            onboard_date_ms=start_ms - 40 * 24 * HOUR_MS,
            delivery_date_ms=4_133_404_800_000,
            price_precision=2,
            quantity_precision=3,
            tick_size=0.01,
            step_size=0.001,
            min_qty=0.001,
            min_notional=5.0,
            maint_margin_percent=2.5,
            required_margin_percent=5.0,
            funding_interval_hours=8,
            metadata_source="test",
            synced_at_ms=start_ms,
        )
        for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    ]

    with store.transaction() as tx:
        tx.prepare_symbol_partitions(
            symbol="BTCUSDT",
            bars_frame=_bars("BTCUSDT", 50000.0, 1e8, oi_missing_before=0),
            funding_frame=_funding("BTCUSDT", 0.0001),
        )
        tx.prepare_symbol_partitions(
            symbol="ETHUSDT",
            bars_frame=_bars("ETHUSDT", 3000.0, 5e7, oi_missing_before=800),
            funding_frame=_funding("ETHUSDT", 0.0002),
        )
        tx.prepare_symbol_partitions(
            symbol="SOLUSDT",
            bars_frame=_bars("SOLUSDT", 150.0, 1e7, oi_missing_before=0),
            funding_frame=pd.DataFrame(columns=FUNDING_RATES_SCHEMA.names),
        )
        tx.prepare_metadata(contracts=specs, brackets=[], manifest={"test": True})
        tx.commit()

    universe = build_dynamic_universe(
        store,
        UniverseConfig(
            frequency="weekly",
            enter_rank=2,
            exit_rank=2,
            min_listing_days=30,
            volume_lookback_days=30,
        ),
    )
    panel = load_factor_panel(store, universe=universe)

    assert panel.symbols == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    assert panel.shape == (hours, 3)
    assert np.array_equal(panel.universe_mask, universe.tradable_mask.to_numpy(dtype=bool))

    # Missing OI in ETHUSDT bars < 800 remains NaN (never zero-filled)
    assert np.all(np.isnan(panel.get_field("open_interest")[:800, 1]))
    assert np.all(np.isfinite(panel.get_field("open_interest")[800:, 1]))

    # First 7 Decision Bars (1h..7h) precede the first 8h Funding Settlement -> NaN
    btc_funding = panel.get_field("funding_rate")[:, 0]
    assert np.all(np.isnan(btc_funding[:7]))
    # Decision Bar at +8h (index 7) observes the 8h Funding Settlement (0.0001) and holds until +15h
    np.testing.assert_allclose(btc_funding[7:15], 0.0001, rtol=0.0, atol=0.0)
    # Decision Bar at +16h (index 15) observes the 16h Funding Settlement (0.0002)
    assert btc_funding[15] == pytest.approx(0.0002)
    # SOLUSDT has no funding rows -> all NaN (never zero-filled)
    assert np.all(np.isnan(panel.get_field("funding_rate")[:, 2]))

    # Missing panel field raises FactorEvaluationError clearly
    small_panel = _make_panel({"close": np.ones((4, 2), dtype=np.float64)})
    with pytest.raises(FactorEvaluationError, match="open_interest"):
        evaluate_factor_cpu("ts_pct_change(open_interest, 2)", small_panel)


def _make_full_synthetic_usdm_panel(
    *,
    t_len: int = 240,
    n_syms: int = 6,
    seed: int = 123,
) -> FactorPanel:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0002, 0.012, size=(t_len, n_syms))
    close = 100.0 * np.exp(np.cumsum(returns, axis=0))
    open_px = np.vstack([close[:1] * 0.999, close[:-1]])
    high = np.maximum(open_px, close) * (1.0 + rng.uniform(0.001, 0.015, size=(t_len, n_syms)))
    low = np.minimum(open_px, close) * (1.0 - rng.uniform(0.001, 0.015, size=(t_len, n_syms)))
    quote_vol = np.exp(rng.uniform(13.0, 17.0, size=(t_len, n_syms)))
    vol = quote_vol / close
    buy_share = rng.uniform(0.35, 0.65, size=(t_len, n_syms))
    taker_buy_qvol = quote_vol * buy_share
    taker_buy_vol = vol * buy_share
    trade_count = rng.integers(500, 15_000, size=(t_len, n_syms)).astype(np.float64)

    premium = rng.normal(0.0002, 0.0008, size=(t_len, n_syms))
    index_close = close / (1.0 + premium)
    mark_close = index_close * (1.0 + premium * 1.05)

    oi_val = np.exp(np.cumsum(rng.normal(0.0005, 0.02, size=(t_len, n_syms)), axis=0) + 16.0)
    oi = oi_val / close
    ls_ratio = np.exp(rng.normal(0.0, 0.15, size=(t_len, n_syms)))
    taker_ratio = buy_share / np.maximum(1.0 - buy_share, 0.05)
    funding = rng.normal(0.0001, 0.00025, size=(t_len, n_syms))

    # Realistic missing early derivative metrics on one contract (never zero-filled)
    oi[:60, 4] = math.nan
    oi_val[:60, 4] = math.nan
    taker_ratio[:60, 4] = math.nan

    mask = np.ones((t_len, n_syms), dtype=bool)
    mask[:, 5] = False  # contract 5 is outside Universe throughout
    mask[:40, 3] = False  # contract 3 enters Universe at bar 40

    fields: dict[str, np.ndarray] = {
        "open": open_px,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
        "quote_volume": quote_vol,
        "trade_count": trade_count,
        "taker_buy_volume": taker_buy_vol,
        "taker_buy_quote_volume": taker_buy_qvol,
        "mark_open": open_px * (1.0 + premium),
        "mark_high": high * (1.0 + premium),
        "mark_low": low * (1.0 + premium),
        "mark_close": mark_close,
        "index_open": open_px,
        "index_high": high,
        "index_low": low,
        "index_close": index_close,
        "premium_open": premium,
        "premium_high": premium + 0.0001,
        "premium_low": premium - 0.0001,
        "premium_close": premium,
        "open_interest": oi,
        "open_interest_value": oi_val,
        "top_trader_account_ls_ratio": ls_ratio,
        "top_trader_position_ls_ratio": ls_ratio * 1.02,
        "global_account_ls_ratio": ls_ratio * 0.98,
        "taker_buy_sell_vol_ratio": taker_ratio,
        "funding_rate": funding,
    }
    return _make_panel(fields, universe_mask=mask)


def test_seed_factor_catalog_covers_all_economic_themes_and_round_trips_losslessly() -> None:
    expected_categories = {
        "trend_momentum",
        "short_term_reversal",
        "volatility",
        "volume_imbalance",
        "funding_carry",
        "basis_premium",
        "open_interest",
    }
    assert set(SEED_FACTOR_CATEGORIES) == expected_categories
    names = [spec.name for spec in SEED_FACTORS]
    assert len(names) == len(set(names))
    assert len(SEED_FACTORS) >= 15

    observed_categories = {spec.category for spec in SEED_FACTORS}
    assert observed_categories == expected_categories

    # Explicit coverage check for realized & downside volatility, basis/premium, vol/price-OI div
    assert "downside_vol_72h" in names
    assert "realized_vol_72h" in names
    assert "funding_carry_24h" in names
    assert "mark_index_basis_zscore_72h" in names
    assert "premium_carry_24h" in names
    assert "oi_growth_24h" in names
    assert "volume_oi_divergence_24h" in names
    assert "price_oi_divergence_24h" in names

    # Downside volatility captures steady crashes (-2%/h -> -0.02) rather than reporting 0.0
    t_steps = np.arange(80, dtype=np.float64)
    crash_and_rally = np.column_stack([100.0 * (0.98**t_steps), 100.0 * (1.02**t_steps)])
    downside_out = evaluate_factor_cpu(
        get_seed_factor("downside_vol_72h").expr,
        _make_panel({"close": crash_and_rally}),
    )
    assert downside_out[-1, 0] == pytest.approx(-0.02, abs=1e-12)
    assert downside_out[-1, 1] == pytest.approx(0.0, abs=1e-12)

    for spec in SEED_FACTORS:
        assert spec.expr.depth <= MAX_AST_DEPTH
        assert spec.expr.referenced_fields().issubset(CANONICAL_FIELDS)
        assert parse_factor(format_factor(spec.expr), allowed_fields=CANONICAL_FIELDS) == spec.expr
        assert factor_from_json(factor_to_json(spec.expr), allowed_fields=CANONICAL_FIELDS) == (
            spec.expr
        )
        assert get_seed_factor(spec.name) == spec

    filtered = get_seed_factors(categories={"funding_carry", "open_interest"})
    assert len(filtered) >= 4
    assert {spec.category for spec in filtered} == {"funding_carry", "open_interest"}

    with pytest.raises(KeyError):
        get_seed_factor("does_not_exist")
    with pytest.raises(ValueError, match="category"):
        get_seed_factors(categories={"unknown_category"})


def test_all_seed_factors_satisfy_prefix_invariance_and_universe_nan_isolation() -> None:
    panel_orig = _make_full_synthetic_usdm_panel(t_len=240, n_syms=6, seed=99)
    t_cut = 195

    mut_fields = {name: arr.copy() for name, arr in panel_orig.fields.items()}
    for arr in mut_fields.values():
        arr[t_cut + 1 :, :] = arr[t_cut + 1 :, :] * 50.0 + 999.0
    mut_mask = panel_orig.universe_mask.copy()
    mut_mask[t_cut + 1 :, :] = ~mut_mask[t_cut + 1 :, :]
    panel_future_mut = FactorPanel(
        decision_bars_ms=panel_orig.decision_bars_ms,
        symbols=panel_orig.symbols,
        fields=mut_fields,
        universe_mask=mut_mask,
    )

    # Also perturb permanently out-of-universe contract 5 across all Decision Bars
    oou_fields = {name: arr.copy() for name, arr in panel_orig.fields.items()}
    for arr in oou_fields.values():
        arr[:, 5] = 1e9
    panel_oou_mut = FactorPanel(
        decision_bars_ms=panel_orig.decision_bars_ms,
        symbols=panel_orig.symbols,
        fields=oou_fields,
        universe_mask=panel_orig.universe_mask,
    )

    out_orig = evaluate_factor_catalog(SEED_FACTORS, panel_orig)
    out_future_mut = evaluate_factor_catalog(SEED_FACTORS, panel_future_mut)
    out_oou_mut = evaluate_factor_catalog(SEED_FACTORS, panel_oou_mut)

    for spec in SEED_FACTORS:
        arr_orig = out_orig[spec.name]
        arr_future = out_future_mut[spec.name]
        arr_oou = out_oou_mut[spec.name]

        # Strict bit-for-bit prefix invariance at all Decision Bars <= t_cut
        assert np.array_equal(
            arr_orig[: t_cut + 1, :],
            arr_future[: t_cut + 1, :],
            equal_nan=True,
        ), f"Seed Factor {spec.name} violated prefix invariance"

        # Out-of-universe contract 5 is always NaN and never pollutes in-universe contracts
        assert np.all(np.isnan(arr_orig[:, 5])), spec.name
        assert np.array_equal(arr_orig[:, :5], arr_oou[:, :5], equal_nan=True), spec.name

        # After warmup (bar 200+), in-universe contracts with valid inputs have finite signals
        assert np.all(np.isfinite(arr_orig[200:, :5])), f"Unexpected NaN in {spec.name} post-warmup"

    # Derivative-dependent seed Factors must keep missing early OI/taker bars as NaN (never 0)
    assert np.all(np.isnan(out_orig["oi_growth_24h"][:60, 4]))
    assert np.all(np.isnan(out_orig["taker_ratio_zscore_48h"][:60, 4]))


def test_cuda_module_fails_gracefully_without_torch_and_cpu_factors_keep_working(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alphagpt_binance.factors import cuda as factor_cuda

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name == "torch" else real_find_spec(name, package),
    )
    monkeypatch.setitem(sys.modules, "torch", None)

    assert factor_cuda.torch_backend_available() is False
    assert factor_cuda.cuda_backend_available() is False

    panel = _make_full_synthetic_usdm_panel(t_len=80, n_syms=6, seed=7)
    with pytest.raises(RuntimeError, match=r"https://download\.pytorch\.org/whl/cu128"):
        factor_cuda.evaluate_factor_cuda("cs_rank(ts_pct_change(close, 6))", panel)
    with pytest.raises(RuntimeError, match=r"\[research\]"):
        factor_cuda.evaluate_factors_cuda(["cs_rank(close)"], panel)

    # Pure-CPU evaluation of all operators and seeds continues without PyTorch
    cpu_out = evaluate_factors_cpu(_ALL_OPERATOR_EXPRS, panel)
    assert cpu_out.shape == (len(_ALL_OPERATOR_EXPRS), 80, 6)
    assert np.any(np.isfinite(cpu_out))


def _build_parity_panel() -> FactorPanel:
    base = _make_full_synthetic_usdm_panel(t_len=240, n_syms=6, seed=314)
    fields = {k: v.copy() for k, v in base.fields.items()}
    # Inject edge cases: real-price non-power-of-2 constant stretch, ties, 0 denom, and NaN islands
    fields["close"][120:200, 0] = 95_123.45
    fields["close"][185, 1] = 95_123.45
    fields["quote_volume"][192, 2] = 0.0
    fields["funding_rate"][180:200, 1] = 0.0001
    fields["funding_rate"][180:200, 2] = 0.0001
    fields["close"][100:103, 2] = math.nan
    return FactorPanel(
        decision_bars_ms=base.decision_bars_ms,
        symbols=base.symbols,
        fields=fields,
        universe_mask=base.universe_mask,
    )


def _assert_backend_parity(device: str) -> None:
    from alphagpt_binance.factors.cuda import evaluate_factor_cuda, evaluate_factors_cuda

    panel = _build_parity_panel()
    all_exprs = [
        *_ALL_OPERATOR_EXPRS,
        "ts_zscore(close, 72)",
        "ts_skew(close, 72)",
        "ts_corr(close, quote_volume, 72)",
        *(spec.expr for spec in SEED_FACTORS),
    ]

    cpu_batch = evaluate_factors_cpu(all_exprs, panel)
    torch_batch = evaluate_factors_cuda(all_exprs, panel, device=device)

    assert cpu_batch.shape == torch_batch.shape
    for idx in range(len(all_exprs)):
        _assert_allclose_nan(torch_batch[idx], cpu_batch[idx], atol=1e-10)

    single_expr = "cs_rank(safe_div(ts_ema(close, 24), ts_ema(close, 168)))"
    single_cpu = evaluate_factor_cpu(single_expr, panel)
    single_torch = evaluate_factor_cuda(single_expr, panel, device=device)
    _assert_allclose_nan(single_torch, single_cpu, atol=1e-10)


def test_torch_cpu_fp64_parity_matches_numpy_within_1e_10() -> None:
    from alphagpt_binance.factors.cuda import torch_backend_available

    if not torch_backend_available():
        pytest.skip("Optional PyTorch [research] dependency is not installed")
    _assert_backend_parity("cpu")


def test_cuda_pytorch_fp64_parity_matches_numpy_within_1e_10() -> None:
    from alphagpt_binance.factors.cuda import cuda_backend_available

    if not cuda_backend_available():
        pytest.skip("NVIDIA CUDA PyTorch runtime is not available on this host")
    _assert_backend_parity("cuda")
