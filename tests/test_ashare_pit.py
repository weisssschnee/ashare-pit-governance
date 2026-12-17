# -*- coding: utf-8 -*-
"""Test suite for ashare-pit-governance."""
from __future__ import annotations

import numpy as np
import pytest

from ashare_pit import (
    PurgedWalkForwardSplitter,
    StatefulCallToContinuousBook,
    TemporalFieldManifest,
    assert_prefix_truncation_invariance,
    assert_zero_future_perturbation,
    audit_dual_timestamp_tag_backfill,
    compute_cffex_hedged_excess,
    daily_ic_tie_aware,
    decompose_limit_lock_ic_bias,
    evaluate_roll_bounce_tca,
    fwl_weighted_orthogonalize,
    kritzman_absorption_ratio,
    modal_tie_share_gate,
    optimize_no_trade_band_semivariance,
    rmt_denoise_covariance,
    simulate_ashare_tradable_book,
    ts_max_safe,
    ts_min_safe,
    verify_causal_factor_ast,
)
from ashare_pit.assertions import TagRecord
from ashare_pit.microstructure import AuctionOrder


def test_manifest_and_causal_ast_gate() -> None:
    m = TemporalFieldManifest.default_ashare_manifest()
    allow_0930 = m.allowed_fields(decision_clock_bjt="09:30:00")
    assert "auction_0925_imb" in allow_0930
    assert "lob_1430_ofi" not in allow_0930
    assert "ctx_sentiment_unlagged" not in allow_0930

    assert verify_causal_factor_ast("CS_ZSCORE(DELAY(auction_0925_imb, 3))", allow_0930)[0] is True
    assert verify_causal_factor_ast("DELAY(auction_0925_imb, -1)", allow_0930)[0] is False
    assert verify_causal_factor_ast("CS_ZSCORE(lob_1430_ofi)", allow_0930)[0] is False


def test_sparse_post_ipo_rolling_window_guard() -> None:
    x = np.full((10, 2), np.nan)
    x[9, 0] = 100.0
    x[5:10, 1] = [1.0, 2.0, 5.0, 3.0, 4.0]
    mx = ts_max_safe(x, 6)
    mn = ts_min_safe(x, 6)
    assert np.isnan(mx[9, 0])
    assert mx[9, 1] == 5.0 and mn[9, 1] == 1.0


def test_zero_future_perturbation_catches_leaky_centering() -> None:
    rng = np.random.default_rng(3)
    panel = rng.lognormal(0.0, 0.2, size=(120, 30))

    def clean_fn(p: np.ndarray) -> np.ndarray:
        out = np.full_like(p, np.nan)
        out[3:] = p[3:] / p[:-3] - 1.0
        return out

    def leaky_fn(p: np.ndarray) -> np.ndarray:
        return p - np.mean(p, axis=0, keepdims=True)

    res = assert_zero_future_perturbation(clean_fn, panel)
    assert res["future_diff"] == 0.0
    assert assert_prefix_truncation_invariance(clean_fn, panel, 60) == 0.0
    with pytest.raises(AssertionError):
        assert_zero_future_perturbation(leaky_fn, panel)


def test_dual_timestamp_backfill_and_purged_walk_forward() -> None:
    recs = [
        TagRecord("000001.SZ", "AI_Index", "2025-05-10", "2025-03-31", "2025-04-25"),
        TagRecord("300750.SZ", "AI_Index", "2025-05-10", "2025-01-01", "2025-08-19"),
    ]
    aud = audit_dual_timestamp_tag_backfill(recs)
    assert aud["backfill_leak_count"] == 1 and aud["leaked_tickers"] == ["300750.SZ"]

    sp = PurgedWalkForwardSplitter(n_splits=4, label_horizon_bars=5, embargo_bars=3, min_train_bars=60)
    folds = list(sp.split(240))
    assert len(folds) == 4
    for tr, te in folds:
        assert int(te[0] - tr[-1]) > 8


def test_tie_aware_rank_ic_permutation_invariance_and_modal_gate() -> None:
    rng = np.random.default_rng(7)
    s = np.zeros((6, 240))
    s[:, 120:] = rng.normal(size=(6, 120))
    r = rng.normal(scale=0.02, size=(6, 240))
    perm = rng.permutation(240)
    _, ric1 = daily_ic_tie_aware(s, r)
    _, ric2 = daily_ic_tie_aware(s[:, perm], r[:, perm])
    assert np.allclose(ric1, ric2, atol=1e-12)

    gate = modal_tie_share_gate(s, max_modal_tie_share=0.25)
    assert gate["passed"] is False and gate["mean_modal_tie_share"] >= 0.50


def test_auction_0920_cancel_lock_and_roll_bounce_falsification() -> None:
    book = StatefulCallToContinuousBook(tick_size=0.01)
    book.submit(AuctionOrder("b1", "BUY", 1020, 5000, 100.0))
    assert book.cancel("b1", 180.0) is True
    book.submit(AuctionOrder("b2", "BUY", 1015, 6000, 310.0))
    assert book.cancel("b2", 350.0) is False
    book.submit(AuctionOrder("s1", "SELL", 1010, 4000, 320.0))
    u = book.uncross_at_0925(1000)
    assert u["matched_qty"] == 4000 and u["continuous_book_orders"] == 1

    tca = evaluate_roll_bounce_tca()
    assert tca["roll_lag1_autocorr"] < -0.2
    assert tca["naive_last_price_sharpe"] > 5.0 and tca["latency_buffered_net_sharpe"] < 0.0


def test_sell_lock_freezes_turnover_and_cffex_basis_drag() -> None:
    rng = np.random.default_rng(19)
    T, N = 25, 300
    sig = rng.normal(size=(T, N))
    rf = rng.normal(scale=0.01, size=(T, N))
    tr = np.ones((T, N), dtype=bool)
    bb = np.zeros((T, N), dtype=bool)
    sb = np.ones((T, N), dtype=bool)
    res = simulate_ashare_tradable_book(sig, rf, tr, bb, sb, rng.normal(size=(T, N)), topk=80, n_drop_band=10)
    assert res["avg_one_way_turnover_pct"] == 0.0

    mn = compute_cffex_hedged_excess(np.full(242, 0.0005), np.full(242, 0.0001), annualized_futures_discount_pct=-6.0)
    assert mn["annualized_basis_drag_pct"] == 6.0


def test_fwl_rmt_and_fista_no_trade_band() -> None:
    rng = np.random.default_rng(31)
    N, T = 90, 180
    styles = rng.normal(size=(N, 3))
    ind = np.eye(5)[rng.integers(0, 5, size=N)][:, :-1]
    caps = rng.lognormal(size=N)
    raw = 1.2 * styles[:, 0] - 0.8 * ind[:, 0] + rng.normal(size=N)
    orth, max_exp = fwl_weighted_orthogonalize(raw, styles, ind, caps)
    assert max_exp < 1e-10

    rets = rng.normal(scale=0.015, size=(T, N))
    cov, stats = rmt_denoise_covariance(rets)
    assert stats["denoised_corr_cond"] < stats["raw_corr_cond"]
    assert 0.0 < kritzman_absorption_ratio(cov, 5) <= 1.0

    w0 = np.ones(N) / N
    _, s_lo = optimize_no_trade_band_semivariance(0.002 * orth, rets, w0, turnover_kappa=0.0, max_weight=0.05)
    _, s_hi = optimize_no_trade_band_semivariance(0.002 * orth, rets, w0, turnover_kappa=0.005, max_weight=0.05)
    assert s_hi["one_way_turnover"] < s_lo["one_way_turnover"]
    assert s_hi["no_trade_pinned_share"] > s_lo["no_trade_pinned_share"]
