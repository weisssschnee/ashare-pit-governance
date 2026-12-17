# -*- coding: utf-8 -*-
"""Reproducible China A-Share Governance, Microstructure & Portfolio Diagnostic Benchmark."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ashare_pit import (
    AuctionOrder,
    StatefulCallToContinuousBook,
    TemporalFieldManifest,
    assert_zero_future_perturbation,
    daily_ic_tie_aware,
    decompose_limit_lock_ic_bias,
    evaluate_roll_bounce_tca,
    fwl_weighted_orthogonalize,
    optimize_no_trade_band_semivariance,
    rmt_denoise_covariance,
    simulate_ashare_tradable_book,
    verify_causal_factor_ast,
)


def run_benchmark(generate_chart: bool = True) -> dict[str, object]:
    rng = np.random.default_rng(2026)

    # 1. Causal AST + Zero-Future Perturbation Proof
    manifest = TemporalFieldManifest.default_ashare_manifest()
    allowed_1430 = manifest.allowed_fields(decision_clock_bjt="14:30:00")
    ok_clean, _ = verify_causal_factor_ast("CS_ZSCORE(SAFE_DIV(lob_1430_ofi, DELAY(volume, 5)))", allowed_1430)
    ok_hazard, hazard_msg = verify_causal_factor_ast("CS_ZSCORE(ctx_sentiment_unlagged)", allowed_1430)

    panel = rng.lognormal(0.0, 0.25, size=(160, 80))

    def causal_reversal(px: np.ndarray) -> np.ndarray:
        out = np.full_like(px, np.nan)
        out[5:] = -(px[5:] / px[:-5] - 1.0)
        return out

    pit_proof = assert_zero_future_perturbation(causal_reversal, panel)

    # 2. Limit-Lock RankIC Inflation & Roll Bid-Ask Bounce Mirage
    T, N = 180, 400
    true_alpha = rng.normal(0.0, 1.0, size=(T, N))
    buy_locked = true_alpha > 1.85   # Strongest tail signals hit +10%/+20% limit-up before entry
    sell_locked = true_alpha < -1.95
    fwd_ret = 0.0045 * true_alpha + np.where(buy_locked, 0.022, 0.0) + rng.normal(0.0, 0.022, size=(T, N))
    ic_decomp = decompose_limit_lock_ic_bias(true_alpha, fwd_ret, buy_locked, sell_locked)
    roll_tca = evaluate_roll_bounce_tca()

    # 3. Call-to-Continuous 09:15 -> 09:30 Auction Spoof & Uncrossing
    lob = StatefulCallToContinuousBook(tick_size=0.01)
    lob.submit(AuctionOrder("spoof_b1", "BUY", 1050, 80000, ts_sec_from_0915=120.0))
    lob.cancel("spoof_b1", ts_sec_from_0915=240.0)  # Allowed before 09:20
    lob.submit(AuctionOrder("real_b1", "BUY", 1012, 35000, ts_sec_from_0915=315.0))
    lob.cancel("real_b1", ts_sec_from_0915=410.0)   # Rejected after 09:20!
    lob.submit(AuctionOrder("real_s1", "SELL", 1010, 28000, ts_sec_from_0915=340.0))
    auction_res = lob.uncross_at_0925(prev_close_ticks=1000)

    # 4. Weighted FWL + Marchenko-Pastur RMT + FISTA No-Trade Band Frontier
    N_p, T_p = 120, 240
    styles = rng.normal(0.0, 1.0, size=(N_p, 4))
    ind_idx = rng.integers(0, 8, size=N_p)
    ind_dum = np.eye(8)[ind_idx][:, :-1]
    caps = rng.lognormal(0.0, 1.0, size=N_p)
    raw_sig = 0.7 * styles[:, 0] - 0.5 * ind_dum[:, 0] + rng.normal(0.0, 1.0, size=N_p)
    orth_alpha, max_exp = fwl_weighted_orthogonalize(raw_sig, styles, ind_dum, caps)

    factors = rng.normal(0.0, 0.014, size=(T_p, 4))
    loadings = rng.normal(0.0, 0.8, size=(4, N_p))
    scen_ret = factors @ loadings + rng.normal(0.0, 0.018, size=(T_p, N_p))
    _, rmt_stats = rmt_denoise_covariance(scen_ret)

    w_prev = np.ones(N_p) / N_p
    kappas = [0.0, 0.0006, 0.0012, 0.0020, 0.0032, 0.0048]
    frontier: list[dict[str, float]] = []
    for kp in kappas:
        w_opt, st = optimize_no_trade_band_semivariance(0.0025 * orth_alpha, scen_ret, w_prev, turnover_kappa=kp, max_weight=0.04)
        net_ev_bps = float((0.0025 * orth_alpha) @ w_opt - 0.0014 * st["one_way_turnover"]) * 1e4
        frontier.append({"kappa_bps": round(kp * 1e4, 1), "turnover_pct": round(st["one_way_turnover"] * 100.0, 2), "pinned_pct": round(st["no_trade_pinned_share"] * 100.0, 1), "net_alpha_bps": round(net_ev_bps, 2)})

    trad_book = simulate_ashare_tradable_book(
        true_alpha, fwd_ret, np.ones((T, N), dtype=bool), buy_locked, sell_locked, rng.normal(size=(T, N)), topk=100, n_drop_band=12
    )

    report = {
        "ast_clean_accepted": ok_clean,
        "ast_unlagged_blocked": (not ok_hazard),
        "ast_block_reason": hazard_msg,
        "pit_future_diff": pit_proof["future_diff"],
        "limit_lock_ic_audit": ic_decomp,
        "roll_bounce_tca": roll_tca,
        "auction_0925_uncross": auction_res,
        "fwl_max_style_sector_leak": max_exp,
        "rmt_covariance_audit": rmt_stats,
        "tradable_book_summary": trad_book,
        "no_trade_band_frontier": frontier,
    }
    (REPO_ROOT / "benchmarks" / "latest_ashare_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if generate_chart:
        _plot_diagnostics(ic_decomp, roll_tca, rmt_stats, frontier, scen_ret)
    return report


def _plot_diagnostics(ic_d: dict, roll_d: dict, rmt_d: dict, frontier: list[dict], scen_ret: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=160)
    fig.patch.set_facecolor("#0d1117")
    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.tick_params(colors="#c9d1d9")

    # Panel 1: Limit-Lock RankIC Inflation
    ax1 = axes[0, 0]
    cats = ["Paper All-Stock\nRankIC", "Limit-Lock Executable\nRankIC"]
    vals = [ic_d["paper_mean_rank_ic"], ic_d["executable_mean_rank_ic"]]
    bars = ax1.bar(cats, vals, color=["#f59e0b", "#10b981"], width=0.45)
    ax1.set_title("1. T+1 Limit-Lock RankIC Truncation Audit", color="#f0f6fc", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Mean Cross-Sectional RankIC", color="#e6edf3")
    ax1.set_ylim(0, max(vals) * 1.32)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", color="#f0f6fc", fontweight="bold")

    # Panel 2: Roll Bid-Ask Bounce Mirage vs Latency-Buffered TCA
    ax2 = axes[0, 1]
    tca_cats = ["Naive Last-Trade\nFill (bps/trade)", "Latency-Buffered +2 Tick\nCross-Spread (bps/trade)"]
    tca_vals = [roll_d["mean_naive_bps_per_trade"], roll_d["mean_realistic_bps_per_trade"]]
    cols = ["#ef4444" if v < 0 else "#38bdf8" for v in tca_vals]
    b2 = ax2.bar(tca_cats, tca_vals, color=["#60a5fa", "#ef4444"], width=0.45)
    ax2.axhline(0.0, color="#8b949e", linestyle="--", linewidth=1)
    ax2.set_title("2. Roll (1984) Bid-Ask Bounce Mirage Falsification", color="#f0f6fc", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Expected PnL (bps / trade)", color="#e6edf3")
    for b, v in zip(b2, tca_vals):
        off = 0.6 if v >= 0 else -1.5
        ax2.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f} bps", ha="center", color="#f0f6fc", fontweight="bold")

    # Panel 3: Marchenko-Pastur Eigenvalue Spectrum
    ax3 = axes[1, 0]
    Zc = (scen_ret - scen_ret.mean(0)) / (scen_ret.std(0, ddof=1) + 1e-12)
    raw_ev = np.sort(np.linalg.eigvalsh((Zc.T @ Zc) / (scen_ret.shape[0] - 1)))[::-1]
    clean_cov, _ = rmt_denoise_covariance(scen_ret)
    d = np.sqrt(np.diag(clean_cov))
    clean_ev = np.sort(np.linalg.eigvalsh(clean_cov / np.outer(d, d)))[::-1]
    ax3.plot(raw_ev[:40], label=f"Sample Eigenvalues (Cond={rmt_d['raw_corr_cond']})", color="#f97316", lw=2)
    ax3.plot(clean_ev[:40], label=f"RMT Denoised (Cond={rmt_d['denoised_corr_cond']})", color="#10b981", lw=2.2)
    ax3.axhline(rmt_d["mp_upper_edge"], color="#38bdf8", ls="--", lw=1.3, label=f"MP Bulk Edge ({rmt_d['mp_upper_edge']})")
    ax3.set_title("3. Marchenko-Pastur Spectral Covariance Denoising", color="#f0f6fc", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Eigenvalue Rank (Top 40)", color="#e6edf3")
    ax3.set_ylabel("Correlation Eigenvalue", color="#e6edf3")
    ax3.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.5)

    # Panel 4: FISTA L1 No-Trade Band Turnover vs Pinned Coordinates
    ax4 = axes[1, 1]
    kps = [r["kappa_bps"] for r in frontier]
    turns = [r["turnover_pct"] for r in frontier]
    pins = [r["pinned_pct"] for r in frontier]
    ax4.plot(kps, turns, marker="o", color="#38bdf8", lw=2.2, label="One-Way Turnover (%)")
    ax4.plot(kps, pins, marker="s", color="#a855f7", lw=2.2, label="Pinned in No-Trade Band (%)")
    ax4.set_title("4. Proximal FISTA L1 No-Trade Band Sparsity", color="#f0f6fc", fontsize=11, fontweight="bold")
    ax4.set_xlabel("L1 Penalty Threshold kappa (bps)", color="#e6edf3")
    ax4.set_ylabel("Percentage (%)", color="#e6edf3")
    ax4.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.5)

    plt.tight_layout()
    assets = REPO_ROOT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    fig.savefig(assets / "ashare_governance_diagnostics.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(run_benchmark(generate_chart=True), indent=2))
