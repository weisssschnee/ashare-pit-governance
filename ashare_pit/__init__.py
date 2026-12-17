# -*- coding: utf-8 -*-
"""Institutional China A-Share Point-in-Time Governance, Microstructure TCA & Portfolio Engine."""
from ashare_pit.assertions import (
    PurgedWalkForwardSplitter,
    assert_prefix_truncation_invariance,
    assert_zero_future_perturbation,
    audit_dual_timestamp_tag_backfill,
)
from ashare_pit.evaluation import (
    daily_ic_tie_aware,
    decompose_limit_lock_ic_bias,
    modal_tie_share_gate,
)
from ashare_pit.manifest import (
    FieldSpec,
    TemporalFieldManifest,
    ts_max_safe,
    ts_min_safe,
    verify_causal_factor_ast,
)
from ashare_pit.microstructure import (
    AuctionOrder,
    StatefulCallToContinuousBook,
    compute_cffex_hedged_excess,
    evaluate_roll_bounce_tca,
    simulate_ashare_tradable_book,
)
from ashare_pit.portfolio import (
    fwl_weighted_orthogonalize,
    kritzman_absorption_ratio,
    optimize_no_trade_band_semivariance,
    rmt_denoise_covariance,
)

__all__ = [
    "AuctionOrder",
    "FieldSpec",
    "PurgedWalkForwardSplitter",
    "StatefulCallToContinuousBook",
    "TemporalFieldManifest",
    "assert_prefix_truncation_invariance",
    "assert_zero_future_perturbation",
    "audit_dual_timestamp_tag_backfill",
    "compute_cffex_hedged_excess",
    "daily_ic_tie_aware",
    "decompose_limit_lock_ic_bias",
    "evaluate_roll_bounce_tca",
    "fwl_weighted_orthogonalize",
    "kritzman_absorption_ratio",
    "modal_tie_share_gate",
    "optimize_no_trade_band_semivariance",
    "rmt_denoise_covariance",
    "simulate_ashare_tradable_book",
    "ts_max_safe",
    "ts_min_safe",
    "verify_causal_factor_ast",
]
__version__ = "1.2.0"
