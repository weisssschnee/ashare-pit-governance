# A-Share PIT Governance & Microstructure TCA (`ashare-pit-governance`)

**Institutional China A-Share Point-in-Time Data Governance, Order-Book Microstructure Falsification & Turnover-Penalized Portfolio Engine**  
*7-Tier Temporal Field Manifest · `future_diff == 0.0` Causal Assertions · Tie-Aware Mid-Rank `RankIC` · `09:15 -> 09:30` Call-to-Continuous LOB · `T+1` Limit-Lock & Post-`2023-08-28` Asymmetric Stamp-Duty Simulator · Cap-Weighted `FWL` · `Marchenko-Pastur` RMT · Proximal FISTA $L_1$ `No-Trade Band` Semivariance Optimizer*

![A-Share Governance Diagnostics](assets/ashare_governance_diagnostics.png)

## Why This Engine Exists (为什么需要机构级 A 股防穿越与微观结构审计底座)

Paper Sharpe ratios above `3.0` in China A-share cross-sectional research frequently collapse in live execution due to five structural illusions:

1. **Unlagged Same-Day Broadcast & Vendor Tag Backfill (未滞后广播与概念标签回填穿越):** Referencing unlagged EOD sentiment/breadth columns intraday or consuming vendor concept/index tags without dual `(event_ts, exchange_pub_ts)` gating silently injects future information.
2. **Arbitrary Tie-Breaking Bias on Discrete Signals (离散零膨胀信号的排序打破平局偏差):** Naive `np.argsort(np.argsort(x))` assigns ticker-code-ordered ranks across 30%–50% zero-tied stocks (e.g., auction imbalance or limit-touch counts), manufacturing spurious `RankIC` sensitive to column ordering.
3. **`T+1` Limit-Up / Limit-Down Truncation Bias (涨跌停锁死导致的纸面 `RankIC` 虚高):** Right-tail breakout stocks locked at `+10% / +20%` cannot be bought, while limit-down holdings cannot be sold (`T+1` + liquidity freeze), inflating unconstrained all-stock `RankIC` far above executable returns.
4. **Roll (1984) Bid-Ask Bounce & `09:20` Auction Spoofing (盘口跳动幻觉与集合竞价撤单诱多):** Evaluating tick-level reversal at last-trade prices without latency-buffered mid-price execution (`+100 ms / +2 ticks`) harvests synthetic bid-ask bounce (`Cov(ΔP_t, ΔP_{t-1}) = -s^2/4`).
5. **Sequential Demeaning Leakage & Unpenalized Rebalance Churn (分步中性化残差泄露与换手磨损):** Sequential industry demeaning followed by style regression leaks sector exposure back into alpha; unconstrained quadratic optimizers churn micro-positions across the `5 bps` asymmetric sell stamp duty (`2023-08-28` regime).

`ashare-pit-governance` provides a self-contained, zero-proprietary-signal `NumPy` / `SciPy` audit and portfolio construction suite enforcing all five physical constraints.

## Core Modules (五大核心工程模块)

| Module | Engineering Invariants & Algorithms |
| :--- | :--- |
| `ashare_pit.manifest` | **7-Tier Temporal Schema** (`T1_DAILY_EOD` .. `T7_CORRUPTED_VENDOR_QUARANTINE`), post-IPO sparse-NaN rolling guards (`ts_max_safe`, `ts_min_safe`), and static AST causal checker (`verify_causal_factor_ast`). |
| `ashare_pit.assertions` | **Functional Perturbation Gate** (`future_diff == 0.0` at `1e-12`), prefix-truncation invariance, dual-timestamp concept-tag backfill auditor, and `PurgedWalkForwardSplitter` (horizon purge + embargo). |
| `ashare_pit.evaluation` | **Tie-Aware Mid-Rank `RankIC`** (`daily_ic_tie_aware`, provably invariant under column permutation), modal tie-share `< 25%` discrete collapse gate, and paper-vs-executable limit-lock `RankIC` decomposer. |
| `ashare_pit.microstructure` | **Stateful `09:15 -> 09:30` Call-to-Continuous LOB** (`09:20` cancel lock & `09:25` uncrossing carryover), Roll bounce vs latency-buffered TCA, size-quintile stratified `Top-150` `T+1` tradable book (`5 bps` sell stamp tax), and CFFEX `IC/IM` basis drag accounting. |
| `ashare_pit.portfolio` | **Single-Step Cap-Weighted `FWL`** (`\|\|X^T W r\|\|_\infty < 10^{-10}`), **Marchenko-Pastur `RMT`** bulk eigenvalue clipping + Kritzman Absorption Ratio, and **Proximal FISTA Mean-Semivariance + $L_1$ `No-Trade Band`** optimizer. |

## Quick Start

```bash
pip install -e ".[dev]"

# 1. Run full unit & mathematical invariant test suite
pytest -q

# 2. Reproduce the 4-panel microstructure & portfolio audit + diagnostic figure
python benchmarks/run_ashare_audit.py
```

## Minimal Example

```python
import numpy as np
from ashare_pit import (
    TemporalFieldManifest,
    assert_zero_future_perturbation,
    fwl_weighted_orthogonalize,
    optimize_no_trade_band_semivariance,
    verify_causal_factor_ast,
)

# 1. Block intraday access to unlagged EOD broadcast fields at 14:30 BJT
manifest = TemporalFieldManifest.default_ashare_manifest()
allowed = manifest.allowed_fields(decision_clock_bjt="14:30:00")
ok, reason = verify_causal_factor_ast("CS_ZSCORE(ctx_sentiment_unlagged)", allowed)
assert not ok  # Blocked: T5_UNLAGGED_BROADCAST_HAZARD

# 2. Prove zero lookahead via future-row perturbation (future_diff == 0.0)
prices = np.random.default_rng(0).lognormal(0.0, 0.2, size=(120, 50))
assert_zero_future_perturbation(
    lambda px: np.vstack([np.full((5, px.shape[1]), np.nan), -(px[5:] / px[:-5] - 1.0)]),
    prices,
)

# 3. Joint cap-weighted FWL orthogonalization + FISTA L1 No-Trade Band optimization
rng = np.random.default_rng(7)
orth_alpha, leak = fwl_weighted_orthogonalize(
    raw_alpha=rng.normal(size=80),
    style_exposures=rng.normal(size=(80, 4)),
    industry_dummies=np.eye(6)[rng.integers(0, 6, size=80)][:, :-1],
    cap_weights=rng.lognormal(size=80),
)
assert leak < 1e-10

w_opt, stats = optimize_no_trade_band_semivariance(
    alpha=0.002 * orth_alpha,
    scenario_returns=rng.normal(scale=0.016, size=(200, 80)),
    w_prev=np.ones(80) / 80.0,
    turnover_kappa=0.0020,
    max_weight=0.04,
)
print(stats)  # {'one_way_turnover': ..., 'no_trade_pinned_share': ..., 'weight_sum': 1.0}
```

## License

MIT License.
