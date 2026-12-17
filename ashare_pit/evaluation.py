# -*- coding: utf-8 -*-
"""Tie-Aware Mid-Rank Cross-Sectional RankIC, Discrete Collapse Gate & Limit-Lock Bias Audit."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def daily_ic_tie_aware(
    signal: np.ndarray,
    fwd_ret: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    min_cross_section: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute daily cross-sectional Pearson IC and tie-aware mid-rank Spearman RankIC.

    Unlike naive `np.argsort(np.argsort(x))`, which assigns arbitrary ticker-index-ordered ranks to
    zero-inflated discrete ties (e.g., auction imbalance = 0 or limit-up count = 0), average mid-ranks
    guarantee exact invariance under column (ticker) permutations.
    """
    sig = np.asarray(signal, dtype=np.float64)
    ret = np.asarray(fwd_ret, dtype=np.float64)
    if sig.shape != ret.shape or sig.ndim != 2:
        raise ValueError("signal and fwd_ret must be matching 2D (T, N) panels")
    T, N = sig.shape
    mask = np.ones((T, N), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)

    pearson_ic = np.full(T, np.nan, dtype=np.float64)
    rank_ic = np.full(T, np.nan, dtype=np.float64)

    for t in range(T):
        ok = mask[t] & np.isfinite(sig[t]) & np.isfinite(ret[t])
        if int(np.sum(ok)) < min_cross_section:
            continue
        s = sig[t, ok]
        r = ret[t, ok]
        if np.std(s) < 1e-12 or np.std(r) < 1e-12:
            pearson_ic[t] = 0.0
            rank_ic[t] = 0.0
            continue
        pearson_ic[t] = float(np.corrcoef(s, r)[0, 1])
        rs = rankdata(s, method="average")
        rr = rankdata(r, method="average")
        if np.std(rs) < 1e-12 or np.std(rr) < 1e-12:
            rank_ic[t] = 0.0
        else:
            rank_ic[t] = float(np.corrcoef(rs, rr)[0, 1])
    return pearson_ic, rank_ic


def modal_tie_share_gate(
    signal: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    max_modal_tie_share: float = 0.25,
) -> dict[str, object]:
    """Audit cross-sectional discrete tie collapse (`modal_value_share < 25%` gate)."""
    sig = np.asarray(signal, dtype=np.float64)
    T, N = sig.shape
    mask = np.ones((T, N), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    shares: list[float] = []

    for t in range(T):
        ok = mask[t] & np.isfinite(sig[t])
        vals = sig[t, ok]
        if len(vals) < 10:
            continue
        _, counts = np.unique(np.round(vals, 10), return_counts=True)
        shares.append(float(np.max(counts)) / float(len(vals)))

    avg_share = float(np.mean(shares)) if shares else 1.0
    p95_share = float(np.quantile(shares, 0.95)) if shares else 1.0
    passed = avg_share <= max_modal_tie_share
    return {
        "passed": passed,
        "mean_modal_tie_share": round(avg_share, 4),
        "p95_modal_tie_share": round(p95_share, 4),
        "threshold": max_modal_tie_share,
    }


def decompose_limit_lock_ic_bias(
    signal: np.ndarray,
    fwd_ret: np.ndarray,
    buy_locked: np.ndarray,
    sell_locked: np.ndarray,
) -> dict[str, float]:
    """Quantify paper RankIC inflation caused by untradable limit-up/limit-down locked equities."""
    all_mask = np.isfinite(signal) & np.isfinite(fwd_ret)
    exec_mask = all_mask & (~np.asarray(buy_locked, dtype=bool)) & (~np.asarray(sell_locked, dtype=bool))
    _, ric_paper = daily_ic_tie_aware(signal, fwd_ret, all_mask)
    _, ric_exec = daily_ic_tie_aware(signal, fwd_ret, exec_mask)
    m_paper = float(np.nanmean(ric_paper))
    m_exec = float(np.nanmean(ric_exec))
    return {
        "paper_mean_rank_ic": round(m_paper, 5),
        "executable_mean_rank_ic": round(m_exec, 5),
        "limit_lock_ic_inflation": round(m_paper - m_exec, 5),
        "paper_icir_ann": round(m_paper / (float(np.nanstd(ric_paper, ddof=1)) + 1e-12) * np.sqrt(242.0), 3),
        "executable_icir_ann": round(m_exec / (float(np.nanstd(ric_exec, ddof=1)) + 1e-12) * np.sqrt(242.0), 3),
    }
