# -*- coding: utf-8 -*-
"""7-Tier Temporal Field Governance, Sparse Post-IPO Rolling Guards & Causal AST Checker."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Literal
import numpy as np

TemporalTier = Literal[
    "T1_DAILY_EOD",
    "T2_INTRADAY_CUTOFF",
    "T3_PIT_FILING_STAMPED",
    "T4_STATIC_LISTING_META",
    "T5_UNLAGGED_BROADCAST_HAZARD",
    "T6_PARTIAL_HISTORY_NAN_WINDOW",
    "T7_CORRUPTED_VENDOR_QUARANTINE",
]

QUARANTINED_TIERS: set[str] = {
    "T5_UNLAGGED_BROADCAST_HAZARD",
    "T6_PARTIAL_HISTORY_NAN_WINDOW",
    "T7_CORRUPTED_VENDOR_QUARANTINE",
}


@dataclass(frozen=True)
class FieldSpec:
    name: str
    tier: TemporalTier
    valid_from: str = "2016-01-04"
    cutoff_clock_bjt: str = "15:00:00"
    note: str = ""


class TemporalFieldManifest:
    """Enforces temporal cutoff compatibility and blocks quarantined vendor/unlagged columns."""

    def __init__(self, specs: list[FieldSpec]) -> None:
        self._specs: dict[str, FieldSpec] = {s.name: s for s in specs}

    @classmethod
    def default_ashare_manifest(cls) -> "TemporalFieldManifest":
        return cls(
            [
                FieldSpec("open", "T1_DAILY_EOD"),
                FieldSpec("high", "T1_DAILY_EOD"),
                FieldSpec("low", "T1_DAILY_EOD"),
                FieldSpec("close", "T1_DAILY_EOD"),
                FieldSpec("vwap", "T1_DAILY_EOD"),
                FieldSpec("volume", "T1_DAILY_EOD"),
                FieldSpec("amount", "T1_DAILY_EOD"),
                FieldSpec("float_mcap", "T1_DAILY_EOD"),
                FieldSpec("ret1", "T1_DAILY_EOD"),
                FieldSpec("auction_0925_imb", "T2_INTRADAY_CUTOFF", cutoff_clock_bjt="09:25:05"),
                FieldSpec("lob_1430_ofi", "T2_INTRADAY_CUTOFF", cutoff_clock_bjt="14:30:00"),
                FieldSpec("pit_roe_ttm", "T3_PIT_FILING_STAMPED", cutoff_clock_bjt="08:30:00"),
                FieldSpec("pit_sue_surprise", "T3_PIT_FILING_STAMPED", cutoff_clock_bjt="08:30:00"),
                FieldSpec("list_date", "T4_STATIC_LISTING_META", cutoff_clock_bjt="00:00:00"),
                FieldSpec("ctx_sentiment_unlagged", "T5_UNLAGGED_BROADCAST_HAZARD", note="Same-day EOD aggregate without _lag1"),
                FieldSpec("post2024_alt_metric", "T6_PARTIAL_HISTORY_NAN_WINDOW", valid_from="2024-03-01", note="100% NaN before 2024-03"),
                FieldSpec("vendor_concept_overwrite", "T7_CORRUPTED_VENDOR_QUARANTINE", note="Retroactive tag overwrite"),
            ]
        )

    def allowed_fields(self, decision_clock_bjt: str = "15:00:00", train_start: str = "2016-01-04") -> set[str]:
        ok: set[str] = set()
        for name, sp in self._specs.items():
            if sp.tier in QUARANTINED_TIERS:
                continue
            if sp.valid_from > train_start:
                continue
            if sp.cutoff_clock_bjt <= decision_clock_bjt:
                ok.add(name)
        return ok

    def audit_panel_coverage(self, panel: np.ndarray, field_name: str, max_nan_share: float = 0.45) -> tuple[bool, str]:
        if field_name not in self._specs:
            return False, f"Unregistered field `{field_name}`"
        sp = self._specs[field_name]
        if sp.tier in QUARANTINED_TIERS:
            return False, f"Field `{field_name}` belongs to quarantined tier `{sp.tier}`"
        nan_share = float(np.isnan(panel).mean())
        if nan_share > max_nan_share:
            return False, f"Field `{field_name}` NaN share {nan_share:.1%} exceeds {max_nan_share:.1%} threshold"
        return True, "OK"


def ts_max_safe(x: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    """Rolling maximum over `[t-window+1 .. t]` requiring `>= min_periods` finite observations.

    Prevents newly listed post-IPO or post-suspension equities with 1 valid bar from emitting
    spurious extreme ratios.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    min_p = min_periods if min_periods is not None else max(2, (window + 1) // 2)
    arr = np.asarray(x, dtype=np.float64)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        lo = max(0, t - window + 1)
        sl = arr[lo : t + 1]
        valid_cnt = np.sum(np.isfinite(sl), axis=0)
        with np.errstate(all="ignore"):
            mx = np.nanmax(np.where(np.isfinite(sl), sl, -np.inf), axis=0)
        mx = np.where((valid_cnt >= min_p) & np.isfinite(mx), mx, np.nan)
        out[t] = mx
    return out


def ts_min_safe(x: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    """Rolling minimum over `[t-window+1 .. t]` requiring `>= min_periods` finite observations."""
    if window <= 0:
        raise ValueError("window must be positive")
    min_p = min_periods if min_periods is not None else max(2, (window + 1) // 2)
    arr = np.asarray(x, dtype=np.float64)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        lo = max(0, t - window + 1)
        sl = arr[lo : t + 1]
        valid_cnt = np.sum(np.isfinite(sl), axis=0)
        with np.errstate(all="ignore"):
            mn = np.nanmin(np.where(np.isfinite(sl), sl, np.inf), axis=0)
        mn = np.where((valid_cnt >= min_p) & np.isfinite(mn), mn, np.nan)
        out[t] = mn
    return out


FORBIDDEN_FUTURE_CALLS = {"shift_neg", "lead", "future", "ref_fwd", "full_sample_zscore", "global_pca"}
WINDOWED_OPS = {"DELAY", "DELTA", "TS_MEAN", "TS_STD", "TS_ZSCORE", "TS_MAX", "TS_MIN", "TS_CORR"}
KNOWN_CAUSAL_OPS = WINDOWED_OPS | {
    "CS_ZSCORE", "CS_RANK", "SAFE_DIV", "LOG", "LOG1P", "ABS", "SIGN", "SQRT", "WHERE", "CLIP", "MAX", "MIN",
}


def verify_causal_factor_ast(expr: str, allowed_fields: set[str] | None = None) -> tuple[bool, str]:
    """Static AST checker rejecting negative delays, global scalers, and quarantined/intraday-violating fields."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                return False, "Attribute/method calls are disallowed in causal factor expressions"
            fn = node.func.id
            if fn.lower() in FORBIDDEN_FUTURE_CALLS:
                return False, f"Forbidden non-causal operator: `{fn}`"
            if fn not in KNOWN_CAUSAL_OPS:
                return False, f"Unknown operator: `{fn}`"
            if fn in WINDOWED_OPS:
                win_arg = node.args[2] if (fn == "TS_CORR" and len(node.args) >= 3) else (node.args[1] if len(node.args) >= 2 else None)
                if win_arg is None:
                    return False, f"Missing lookback window in `{fn}`"
                if isinstance(win_arg, ast.UnaryOp) and isinstance(win_arg.op, ast.USub):
                    return False, f"Negative lookback window (future leak) in `{fn}`"
                if isinstance(win_arg, ast.Constant) and isinstance(win_arg.value, (int, float)) and win_arg.value <= 0:
                    return False, f"Non-positive lookback window `{win_arg.value}` in `{fn}`"
        elif isinstance(node, ast.Name) and allowed_fields is not None:
            nm = node.id
            if nm not in KNOWN_CAUSAL_OPS and nm not in allowed_fields:
                return False, f"Quarantined or cutoff-violating field: `{nm}`"
    return True, "OK"
