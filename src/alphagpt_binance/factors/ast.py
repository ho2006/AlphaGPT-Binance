"""Strictly causal, typed Factor AST grammar and lossless text/JSON serialization."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from alphagpt_binance.data.store import BARS_1H_SCHEMA

MAX_AST_DEPTH: int = 3
AST_SCHEMA_VERSION: int = 1
EPS: float = 1e-12

_METADATA_BAR_COLUMNS: frozenset[str] = frozenset(
    {
        "symbol",
        "open_time_ms",
        "close_time_ms",
        "decision_bar_ms",
        "metrics_sample_count",
    }
)

CANONICAL_FIELDS: frozenset[str] = frozenset(
    {
        *(field.name for field in BARS_1H_SCHEMA if field.name not in _METADATA_BAR_COLUMNS),
        "funding_rate",
    }
)

OperatorCategory = Literal["ts", "cs", "elementwise"]

_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<LPAREN>\() |
        (?P<RPAREN>\)) |
        (?P<COMMA>,) |
        (?P<NUMBER>[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?) |
        (?P<IDENT>[a-zA-Z_][a-zA-Z0-9_]*) |
        (?P<MISMATCH>.)
    )
    """,
    re.VERBOSE,
)
_INT_LITERAL_RE = re.compile(r"^[+-]?\d+$")


class FactorError(ValueError):
    """Base error for causal Factor AST parsing, validation, and evaluation."""


class FactorSyntaxError(FactorError):
    """Raised when a Factor expression string or JSON document is syntactically invalid."""


class FactorValidationError(FactorError):
    """Raised when a Factor AST violates allowlist, arity, parameter, or field rules."""


class FactorDepthError(FactorValidationError):
    """Raised when a Factor AST exceeds the maximum permitted tree depth."""


class FactorEvaluationError(FactorError):
    """Raised when evaluating a Factor AST against a panel fails."""


@dataclass(frozen=True, slots=True)
class OperatorSpec:
    """Metadata and argument signature for one allowlisted strictly causal operator."""

    name: str
    category: OperatorCategory
    arity: int
    param_names: tuple[str, ...] = ()
    min_window: int | None = None


_OPERATOR_LIST: tuple[OperatorSpec, ...] = (
    # Strictly causal time-series operators (9)
    OperatorSpec("ts_mean", "ts", 1, ("window",), min_window=1),
    OperatorSpec("ts_std", "ts", 1, ("window",), min_window=2),
    OperatorSpec("ts_zscore", "ts", 1, ("window",), min_window=2),
    OperatorSpec("ts_delta", "ts", 1, ("window",), min_window=1),
    OperatorSpec("ts_pct_change", "ts", 1, ("window",), min_window=1),
    OperatorSpec("ts_rank", "ts", 1, ("window",), min_window=2),
    OperatorSpec("ts_ema", "ts", 1, ("window",), min_window=1),
    OperatorSpec("ts_corr", "ts", 2, ("window",), min_window=2),
    OperatorSpec("ts_skew", "ts", 1, ("window",), min_window=3),
    # Universe-masked cross-sectional operators (3)
    OperatorSpec("cs_rank", "cs", 1),
    OperatorSpec("cs_zscore", "cs", 1),
    OperatorSpec("cs_demean", "cs", 1),
    # Safe elementwise algebraic operators (8)
    OperatorSpec("add", "elementwise", 2),
    OperatorSpec("sub", "elementwise", 2),
    OperatorSpec("mul", "elementwise", 2),
    OperatorSpec("safe_div", "elementwise", 2),
    OperatorSpec("abs", "elementwise", 1),
    OperatorSpec("sign", "elementwise", 1),
    OperatorSpec("log1p", "elementwise", 1),
    OperatorSpec("clip", "elementwise", 1, ("lower", "upper")),
)

OPERATOR_SPECS: Mapping[str, OperatorSpec] = {spec.name: spec for spec in _OPERATOR_LIST}


def _normalize_float(value: int | float, *, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FactorValidationError(f"{context} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise FactorValidationError(f"{context} must be finite, got {value!r}")
    if out == 0.0:
        return 0.0
    return out


def _normalize_int(value: Any, *, context: str, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FactorValidationError(f"{context} must be an integer, got {value!r}")
    if value < min_value:
        raise FactorValidationError(f"{context} must be >= {min_value}, got {value}")
    return value


def _format_float(value: float) -> str:
    return repr(0.0 if value == 0.0 else value)


@dataclass(frozen=True, slots=True)
class FieldNode:
    """Leaf node referencing a single aligned contract market data field."""

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _IDENT_RE.match(self.name):
            raise FactorValidationError(f"Invalid field identifier: {self.name!r}")
        if self.name in OPERATOR_SPECS:
            raise FactorValidationError(
                f"Operator name {self.name!r} cannot be used as a bare field identifier"
            )

    @property
    def depth(self) -> int:
        return 0

    @property
    def node_count(self) -> int:
        return 1

    @property
    def operator_count(self) -> int:
        return 0

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.name})

    def parsimony_score(self) -> float:
        return 0.1

    def to_expr(self) -> str:
        return format_factor(self)

    def to_dict(self) -> dict[str, Any]:
        return factor_to_dict(self)

    def to_json(self) -> str:
        return factor_to_json(self)


@dataclass(frozen=True, slots=True)
class ConstNode:
    """Leaf node representing a finite scalar floating-point constant."""

    value: float

    def __post_init__(self) -> None:
        normalized = _normalize_float(self.value, context="ConstNode value")
        object.__setattr__(self, "value", normalized)

    @property
    def depth(self) -> int:
        return 0

    @property
    def node_count(self) -> int:
        return 1

    @property
    def operator_count(self) -> int:
        return 0

    def referenced_fields(self) -> frozenset[str]:
        return frozenset()

    def parsimony_score(self) -> float:
        return 0.1

    def to_expr(self) -> str:
        return format_factor(self)

    def to_dict(self) -> dict[str, Any]:
        return factor_to_dict(self)

    def to_json(self) -> str:
        return factor_to_json(self)


@dataclass(frozen=True, slots=True)
class OpNode:
    """Internal AST node applying one allowlisted causal operator to child expressions."""

    op: str
    args: tuple[FactorNode, ...]
    params: tuple[tuple[str, int | float], ...] = ()

    def __post_init__(self) -> None:
        spec = OPERATOR_SPECS.get(self.op)
        if spec is None:
            raise FactorValidationError(f"Unsupported operator: {self.op!r}")

        if not isinstance(self.args, tuple):
            raise FactorValidationError(f"Operator {self.op!r} args must be a tuple")
        if len(self.args) != spec.arity:
            raise FactorValidationError(
                f"Operator {self.op!r} expects {spec.arity} expression argument(s), "
                f"got {len(self.args)}"
            )
        for arg in self.args:
            if not isinstance(arg, (FieldNode, ConstNode, OpNode)):
                raise FactorValidationError(
                    f"Operator {self.op!r} received invalid AST child: {arg!r}"
                )

        if not isinstance(self.params, tuple):
            raise FactorValidationError(f"Operator {self.op!r} params must be a tuple of pairs")
        raw_params: dict[str, Any] = {}
        for item in self.params:
            if not isinstance(item, tuple) or len(item) != 2:
                raise FactorValidationError(f"Malformed parameter entry on {self.op!r}: {item!r}")
            key, val = item
            if not isinstance(key, str) or key in raw_params:
                raise FactorValidationError(
                    f"Invalid or duplicate parameter {key!r} on {self.op!r}"
                )
            raw_params[key] = val

        expected_keys = set(spec.param_names)
        if set(raw_params) != expected_keys:
            raise FactorValidationError(
                f"Operator {self.op!r} expects parameters {spec.param_names}, "
                f"got {tuple(sorted(raw_params))}"
            )

        canonical_params: list[tuple[str, int | float]] = []
        if spec.min_window is not None:
            window = _normalize_int(
                raw_params["window"],
                context=f"{self.op} window",
                min_value=spec.min_window,
            )
            canonical_params.append(("window", window))
        elif self.op == "clip":
            lower = _normalize_float(raw_params["lower"], context="clip lower")
            upper = _normalize_float(raw_params["upper"], context="clip upper")
            if lower > upper:
                raise FactorValidationError(
                    f"clip lower bound ({lower}) must not exceed upper bound ({upper})"
                )
            canonical_params.append(("lower", lower))
            canonical_params.append(("upper", upper))

        object.__setattr__(self, "params", tuple(canonical_params))

        computed_depth = 1 + max(arg.depth for arg in self.args)
        if computed_depth > MAX_AST_DEPTH:
            raise FactorDepthError(
                f"Factor AST depth {computed_depth} exceeds maximum allowed depth {MAX_AST_DEPTH}"
            )

    @property
    def depth(self) -> int:
        return 1 + max(arg.depth for arg in self.args)

    @property
    def node_count(self) -> int:
        return 1 + sum(arg.node_count for arg in self.args)

    @property
    def operator_count(self) -> int:
        return 1 + sum(arg.operator_count for arg in self.args)

    @property
    def params_dict(self) -> dict[str, int | float]:
        return dict(self.params)

    def get_int_param(self, name: str) -> int:
        for key, value in self.params:
            if key == name and isinstance(value, int) and not isinstance(value, bool):
                return value
        raise FactorValidationError(f"Missing integer parameter {name!r} on operator {self.op!r}")

    def get_float_param(self, name: str) -> float:
        for key, value in self.params:
            if key == name and isinstance(value, float):
                return value
        raise FactorValidationError(f"Missing float parameter {name!r} on operator {self.op!r}")

    def referenced_fields(self) -> frozenset[str]:
        fields: set[str] = set()
        for arg in self.args:
            fields.update(arg.referenced_fields())
        return frozenset(fields)

    def parsimony_score(self) -> float:
        return float(self.operator_count) + 0.5 * float(self.depth) + 0.1 * float(self.node_count)

    def to_expr(self) -> str:
        return format_factor(self)

    def to_dict(self) -> dict[str, Any]:
        return factor_to_dict(self)

    def to_json(self) -> str:
        return factor_to_json(self)


FactorNode = FieldNode | ConstNode | OpNode


@dataclass(frozen=True, slots=True)
class FactorSpec:
    """Named, documented Factor expression suitable for seed catalogs and portfolios."""

    name: str
    expr: FactorNode
    category: str
    description: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _IDENT_RE.match(self.name):
            raise FactorValidationError(f"Invalid FactorSpec name: {self.name!r}")
        if not isinstance(self.expr, (FieldNode, ConstNode, OpNode)):
            raise FactorValidationError("FactorSpec expr must be a valid FactorNode")
        if not self.category.strip():
            raise FactorValidationError("FactorSpec category must be non-empty")
        if not self.description.strip():
            raise FactorValidationError("FactorSpec description must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "factor": factor_to_dict(self.expr),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _validate_allowed_fields(
    node: FactorNode,
    allowed_fields: Collection[str] | None,
) -> None:
    if allowed_fields is None:
        return
    allowed_set = frozenset(allowed_fields)
    unknown = sorted(node.referenced_fields() - allowed_set)
    if unknown:
        raise FactorValidationError(
            f"Unsupported market data field(s) in Factor expression: {', '.join(unknown)}"
        )


def format_factor(node: FactorNode) -> str:
    """Serialize a Factor AST into its canonical human-readable expression string."""
    if isinstance(node, FieldNode):
        return node.name
    if isinstance(node, ConstNode):
        return _format_float(node.value)
    rendered_parts: list[str] = [format_factor(arg) for arg in node.args]
    for _key, val in node.params:
        if isinstance(val, int) and not isinstance(val, bool):
            rendered_parts.append(str(val))
        else:
            rendered_parts.append(_format_float(float(val)))
    return f"{node.op}({', '.join(rendered_parts)})"


def _node_to_dict(node: FactorNode) -> dict[str, Any]:
    if isinstance(node, FieldNode):
        return {"kind": "field", "name": node.name}
    if isinstance(node, ConstNode):
        return {"kind": "const", "value": node.value}
    return {
        "kind": "op",
        "op": node.op,
        "args": [_node_to_dict(arg) for arg in node.args],
        "params": dict(node.params),
    }


def factor_to_dict(node: FactorNode) -> dict[str, Any]:
    """Serialize a Factor AST into a versioned JSON-compatible dictionary."""
    return {
        "schema_version": AST_SCHEMA_VERSION,
        "expr": format_factor(node),
        "ast": _node_to_dict(node),
    }


def factor_to_json(node: FactorNode) -> str:
    """Serialize a Factor AST into a canonical JSON string."""
    return json.dumps(factor_to_dict(node), sort_keys=True)


def _node_from_dict(raw: Any) -> FactorNode:
    if not isinstance(raw, Mapping):
        raise FactorSyntaxError(f"AST node must be a JSON object, got {type(raw).__name__}")
    kind = raw.get("kind")
    if kind == "field":
        name = raw.get("name")
        if not isinstance(name, str):
            raise FactorValidationError(f"Field node 'name' must be a string, got {name!r}")
        return FieldNode(name=name)
    if kind == "const":
        if "value" not in raw:
            raise FactorValidationError("Const node missing required 'value'")
        return ConstNode(value=raw["value"])
    if kind == "op":
        op_name = raw.get("op")
        if not isinstance(op_name, str):
            raise FactorValidationError(f"Op node 'op' must be a string, got {op_name!r}")
        raw_args = raw.get("args")
        if not isinstance(raw_args, list):
            raise FactorValidationError(f"Op node {op_name!r} 'args' must be a list")
        args = tuple(_node_from_dict(item) for item in raw_args)
        raw_params = raw.get("params", {})
        if not isinstance(raw_params, Mapping):
            raise FactorValidationError(f"Op node {op_name!r} 'params' must be a mapping")
        params_tuple: list[tuple[str, int | float]] = []
        for key, val in raw_params.items():
            if not isinstance(key, str):
                raise FactorValidationError(
                    f"Op node {op_name!r} parameter key must be a string, got {key!r}"
                )
            params_tuple.append((key, val))
        return OpNode(op=op_name, args=args, params=tuple(params_tuple))
    raise FactorValidationError(f"Unsupported AST node kind: {kind!r}")


def factor_from_dict(
    payload: Mapping[str, Any],
    *,
    allowed_fields: Collection[str] | None = None,
) -> FactorNode:
    """Deserialize and strictly validate a Factor AST from a versioned dictionary."""
    if not isinstance(payload, Mapping):
        raise FactorSyntaxError("Factor payload must be a mapping")
    version = payload.get("schema_version")
    if isinstance(version, bool) or version != AST_SCHEMA_VERSION:
        raise FactorValidationError(
            f"Unsupported Factor AST schema_version: {version!r} (expected {AST_SCHEMA_VERSION})"
        )
    if "ast" not in payload:
        raise FactorSyntaxError("Factor payload missing required 'ast' object")
    node = _node_from_dict(payload["ast"])
    if "expr" in payload and payload["expr"] is not None:
        expr_text = payload["expr"]
        if not isinstance(expr_text, str):
            raise FactorSyntaxError("Optional 'expr' field must be a string")
        reparsed = parse_factor(expr_text, allowed_fields=allowed_fields)
        if reparsed != node:
            raise FactorValidationError(
                f"Serialized 'expr' ({expr_text!r}) does not match 'ast' ({format_factor(node)!r})"
            )
    _validate_allowed_fields(node, allowed_fields)
    return node


def factor_from_json(
    raw: str,
    *,
    allowed_fields: Collection[str] | None = None,
) -> FactorNode:
    """Deserialize and strictly validate a Factor AST from a JSON string."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FactorSyntaxError(f"Invalid Factor JSON: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise FactorSyntaxError("Factor JSON root must be an object")
    return factor_from_dict(parsed, allowed_fields=allowed_fields)


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str
    text: str
    pos: int


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    idx = 0
    length = len(text)
    while idx < length:
        match = _TOKEN_RE.match(text, idx)
        if match is None:
            break
        kind = match.lastgroup
        if kind is None:
            break
        raw = match.group(kind)
        if kind == "MISMATCH":
            raise FactorSyntaxError(f"Unexpected character {raw!r} at position {match.start(kind)}")
        tokens.append(_Token(kind=kind, text=raw, pos=match.start(kind)))
        idx = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _consume(self, expected_kind: str | None = None) -> _Token:
        tok = self._peek()
        if tok is None:
            raise FactorSyntaxError("Unexpected end of Factor expression")
        if expected_kind is not None and tok.kind != expected_kind:
            raise FactorSyntaxError(
                f"Expected {expected_kind} at position {tok.pos}, got {tok.text!r}"
            )
        self._pos += 1
        return tok

    def parse(self) -> FactorNode:
        if not self._tokens:
            raise FactorSyntaxError("Factor expression cannot be empty")
        node = self._parse_expr()
        trailing = self._peek()
        if trailing is not None:
            raise FactorSyntaxError(
                f"Unexpected trailing token {trailing.text!r} at position {trailing.pos}"
            )
        return node

    def _parse_expr(self) -> FactorNode:
        tok = self._peek()
        if tok is None:
            raise FactorSyntaxError("Unexpected end of Factor expression")
        if tok.kind == "NUMBER":
            self._consume("NUMBER")
            return ConstNode(value=float(tok.text))
        if tok.kind == "IDENT":
            ident = self._consume("IDENT")
            next_tok = self._peek()
            if next_tok is not None and next_tok.kind == "LPAREN":
                return self._parse_call(ident)
            return FieldNode(name=ident.text)
        raise FactorSyntaxError(f"Unexpected token {tok.text!r} at position {tok.pos}")

    def _parse_call(self, ident: _Token) -> OpNode:
        op_name = ident.text
        spec = OPERATOR_SPECS.get(op_name)
        if spec is None:
            raise FactorValidationError(f"Unsupported operator: {op_name!r}")

        self._consume("LPAREN")
        raw_items: list[tuple[FactorNode, _Token | None]] = []
        next_tok = self._peek()
        if next_tok is not None and next_tok.kind != "RPAREN":
            while True:
                arg_start = self._peek()
                if arg_start is None:
                    raise FactorSyntaxError(f"Unterminated argument list for operator {op_name!r}")
                if arg_start.kind == "NUMBER":
                    num_tok = self._consume("NUMBER")
                    raw_items.append((ConstNode(value=float(num_tok.text)), num_tok))
                else:
                    raw_items.append((self._parse_expr(), None))
                sep = self._peek()
                if sep is not None and sep.kind == "COMMA":
                    self._consume("COMMA")
                    continue
                break
        self._consume("RPAREN")

        total_expected = spec.arity + len(spec.param_names)
        if len(raw_items) != total_expected:
            raise FactorValidationError(
                f"Operator {op_name!r} expects {total_expected} argument(s) "
                f"({spec.arity} expression(s) + {len(spec.param_names)} parameter(s)), "
                f"got {len(raw_items)}"
            )

        expr_args = tuple(item[0] for item in raw_items[: spec.arity])
        param_items = raw_items[spec.arity :]
        parsed_params: list[tuple[str, int | float]] = []

        for param_name, (node_val, param_tok) in zip(spec.param_names, param_items, strict=True):
            if param_tok is None or not isinstance(node_val, ConstNode):
                raise FactorValidationError(
                    f"Operator {op_name!r} parameter {param_name!r} must be a numeric literal"
                )
            if param_name == "window":
                if not _INT_LITERAL_RE.match(param_tok.text):
                    raise FactorValidationError(
                        f"Operator {op_name!r} window must be an integer literal, "
                        f"got {param_tok.text!r}"
                    )
                parsed_params.append((param_name, int(param_tok.text)))
            else:
                parsed_params.append((param_name, node_val.value))

        return OpNode(op=op_name, args=expr_args, params=tuple(parsed_params))


def parse_factor(
    text: str,
    *,
    allowed_fields: Collection[str] | None = None,
) -> FactorNode:
    """Parse and strictly validate a human-readable Factor expression string."""
    if not isinstance(text, str):
        raise FactorSyntaxError(f"Factor expression must be a string, got {type(text).__name__}")
    tokens = _tokenize(text)
    node = _Parser(tokens).parse()
    _validate_allowed_fields(node, allowed_fields)
    return node
