# -*- coding: utf-8 -*-
"""Zero-Lookahead Functional Perturbation Assertions, Backfill Audit & Purged Walk-Forward."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator
import numpy as np


def assert_zero_future_perturbation(
    signal_fn: Callable[[np.ndarray], np.ndarray],
    panel: np.ndarray,
    checkpoints: list[int] | None = None,
    *,
    atol: float = 1e-12,
    seed: int = 42,
) -> dict[str, float]:
    """Verify `future_diff == 0.0`: mutating rows `> t` must never alter signal output on `[0 .. t]`."""
    arr = np.asarray(panel, dtype=np.float64)
    T = arr.shape[0]
    base_out = np.asarray(signal_fn(arr.copy()), dtype=np.float64)
    pts = checkpoints if checkpoints is not None else [T // 4, T // 2, (3 * T) // 4]
    rng = np.random.default_rng(seed)
    max_diff = 0.0

    for t in pts:
        if t < 1 or t >= T - 1:
            continue
        mutated = arr.copy()
        mutated[t + 1 :] = mutated[t + 1 :] * rng.uniform(0.2, 4.5, size=mutated[t + 1 :].shape) + rng.normal(
            0.0, 50.0, size=mutated[t + 1 :].shape
        )
        pert_out = np.asarray(signal_fn(mutated), dtype=np.float64)
        a = base_out[: t + 1]
        b = pert_out[: t + 1]
        nan_mismatch = np.isnan(a) ^ np.isnan(b)
        if np.any(nan_mismatch):
            raise AssertionError(f"Lookahead leak at t={t}: NaN mask changed when future rows > {t} were perturbed!")
        valid = ~np.isnan(a)
        diff = float(np.max(np.abs(a[valid] - b[valid]))) if np.any(valid) else 0.0
        max_diff = max(max_diff, diff)
        if diff > atol:
            raise AssertionError(f"Lookahead leak at t={t}: future_diff={diff:.3e} > atol={atol:.1e}")
    return {"future_diff": max_diff, "checkpoints_verified": float(len(pts))}


def assert_prefix_truncation_invariance(
    signal_fn: Callable[[np.ndarray], np.ndarray],
    panel: np.ndarray,
    cutoff_t: int,
    *,
    atol: float = 1e-12,
) -> float:
    """Verify full-panel evaluation at `cutoff_t` equals truncated-prefix evaluation `panel[:cutoff_t+1]`."""
    arr = np.asarray(panel, dtype=np.float64)
    full_row = np.asarray(signal_fn(arr.copy()), dtype=np.float64)[cutoff_t]
    pref_row = np.asarray(signal_fn(arr[: cutoff_t + 1].copy()), dtype=np.float64)[cutoff_t]
    if np.any(np.isnan(full_row) ^ np.isnan(pref_row)):
        raise AssertionError(f"Prefix truncation NaN mismatch at t={cutoff_t}")
    valid = ~np.isnan(full_row)
    diff = float(np.max(np.abs(full_row[valid] - pref_row[valid]))) if np.any(valid) else 0.0
    if diff > atol:
        raise AssertionError(f"Prefix truncation invariance violated at t={cutoff_t}: diff={diff:.3e}")
    return diff


@dataclass(frozen=True)
class TagRecord:
    ticker: str
    concept_tag: str
    decision_ts: str
    effective_event_ts: str
    exchange_pub_ts: str


def audit_dual_timestamp_tag_backfill(records: list[TagRecord]) -> dict[str, object]:
    """Detect vendor concept/index-membership retroactive backfill (`exchange_pub_ts > decision_ts`)."""
    leaks: list[TagRecord] = []
    clean: list[TagRecord] = []
    for rec in records:
        if rec.exchange_pub_ts > rec.decision_ts:
            leaks.append(rec)
        else:
            clean.append(rec)
    return {
        "total_records": len(records),
        "clean_pit_count": len(clean),
        "backfill_leak_count": len(leaks),
        "leak_share": round(len(leaks) / max(len(records), 1), 4),
        "leaked_tickers": [r.ticker for r in leaks],
    }


class PurgedWalkForwardSplitter:
    """Expanding or rolling walk-forward splitter with label-horizon purge + embargo gap."""

    def __init__(
        self,
        n_splits: int = 5,
        label_horizon_bars: int = 5,
        embargo_bars: int = 5,
        min_train_bars: int = 120,
        expanding: bool = True,
    ) -> None:
        if n_splits < 2 or label_horizon_bars < 1 or embargo_bars < 0:
            raise ValueError("Invalid PurgedWalkForwardSplitter parameters")
        self.n_splits = n_splits
        self.label_horizon_bars = label_horizon_bars
        self.embargo_bars = embargo_bars
        self.min_train_bars = min_train_bars
        self.expanding = expanding

    def split(self, n_samples: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        gap = self.label_horizon_bars + self.embargo_bars
        usable_oos = n_samples - self.min_train_bars - gap
        if usable_oos < self.n_splits * 5:
            raise ValueError(f"n_samples={n_samples} too short for {self.n_splits} purged splits")
        fold_len = usable_oos // self.n_splits
        for k in range(self.n_splits):
            test_start = self.min_train_bars + gap + k * fold_len
            test_end = n_samples if k == self.n_splits - 1 else (test_start + fold_len)
            train_end_excl = test_start - gap
            train_start = 0 if self.expanding else max(0, train_end_excl - self.min_train_bars)
            yield np.arange(train_start, train_end_excl, dtype=np.int64), np.arange(test_start, test_end, dtype=np.int64)
