# -*- coding: utf-8 -*-
"""China A-Share Call-to-Continuous LOB, Roll Bounce TCA, T+1 Limit-Lock Book & CFFEX Basis Accounting."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class AuctionOrder:
    order_id: str
    side: str  # "BUY" or "SELL"
    price_ticks: int
    qty: int
    ts_sec_from_0915: float


class StatefulCallToContinuousBook:
    """Stateful A-share `09:15 -> 09:30` Call-to-Continuous Order Book simulator.

    Enforces exchange rules:
    - `09:15:00 <= t < 09:20:00` (`0..300s`): Orders accepted; cancellations allowed (spoofing probe window).
    - `09:20:00 <= t <= 09:25:00` (`300..600s`): Orders accepted; cancellations strictly rejected!
    - `09:25:00`: Maximum-volume uncrossing determines opening price; unmatched resting orders carry
      directly into the `09:30` continuous limit order book without state reset.
    """

    def __init__(self, tick_size: float = 0.01) -> None:
        self.tick_size = tick_size
        self._orders: dict[str, AuctionOrder] = {}
        self.rejected_cancels_after_0920: int = 0

    def submit(self, order: AuctionOrder) -> None:
        if order.qty <= 0 or order.side not in ("BUY", "SELL"):
            raise ValueError("Invalid AuctionOrder")
        self._orders[order.order_id] = order

    def cancel(self, order_id: str, ts_sec_from_0915: float) -> bool:
        if ts_sec_from_0915 >= 300.0:
            self.rejected_cancels_after_0920 += 1
            return False
        return self._orders.pop(order_id, None) is not None

    def uncross_at_0925(self, prev_close_ticks: int) -> dict[str, object]:
        buys = [o for o in self._orders.values() if o.side == "BUY"]
        sells = [o for o in self._orders.values() if o.side == "SELL"]
        prices = sorted({o.price_ticks for o in self._orders.values()})
        if not buys or not sells or not prices:
            return {"open_price": prev_close_ticks * self.tick_size, "matched_qty": 0, "continuous_book_orders": len(self._orders)}

        best_px = prev_close_ticks
        best_vol = -1
        best_imb = 10**18
        for p in prices:
            b_cum = sum(o.qty for o in buys if o.price_ticks >= p)
            s_cum = sum(o.qty for o in sells if o.price_ticks <= p)
            vol = min(b_cum, s_cum)
            imb = abs(b_cum - s_cum)
            if (vol > best_vol) or (vol == best_vol and imb < best_imb) or (
                vol == best_vol and imb == best_imb and abs(p - prev_close_ticks) < abs(best_px - prev_close_ticks)
            ):
                best_vol = vol
                best_imb = imb
                best_px = p

        rem_buy = best_vol
        rem_sell = best_vol
        survivors: dict[str, AuctionOrder] = {}
        for o in sorted(buys, key=lambda x: (-x.price_ticks, x.ts_sec_from_0915)):
            if o.price_ticks >= best_px and rem_buy > 0:
                fill = min(o.qty, rem_buy)
                rem_buy -= fill
                left = o.qty - fill
                if left > 0:
                    survivors[o.order_id] = AuctionOrder(o.order_id, o.side, o.price_ticks, left, o.ts_sec_from_0915)
            else:
                survivors[o.order_id] = o

        for o in sorted(sells, key=lambda x: (x.price_ticks, x.ts_sec_from_0915)):
            if o.price_ticks <= best_px and rem_sell > 0:
                fill = min(o.qty, rem_sell)
                rem_sell -= fill
                left = o.qty - fill
                if left > 0:
                    survivors[o.order_id] = AuctionOrder(o.order_id, o.side, o.price_ticks, left, o.ts_sec_from_0915)
            else:
                survivors[o.order_id] = o

        self._orders = survivors
        best_bid = max((o.price_ticks for o in survivors.values() if o.side == "BUY"), default=best_px - 1)
        best_ask = min((o.price_ticks for o in survivors.values() if o.side == "SELL"), default=best_px + 1)
        return {
            "open_price": round(best_px * self.tick_size, 4),
            "matched_qty": int(best_vol),
            "continuous_book_orders": len(survivors),
            "opening_bid_0930": round(best_bid * self.tick_size, 4),
            "opening_ask_0930": round(best_ask * self.tick_size, 4),
            "rejected_cancels_after_0920": self.rejected_cancels_after_0920,
        }


def evaluate_roll_bounce_tca(
    n_ticks: int = 8000,
    half_spread_bps: float = 6.0,
    fundamental_vol_bps: float = 2.2,
    latency_ticks: int = 2,
    seed: int = 11,
) -> dict[str, float]:
    """Demonstrate Roll (1984) last-trade reversal mirage vs latency-buffered mid-price execution TCA."""
    rng = np.random.default_rng(seed)
    innovations = rng.normal(0.0, fundamental_vol_bps * 1e-4, size=n_ticks)
    mid = 100.0 * np.exp(np.cumsum(innovations))
    signs = rng.choice([-1.0, 1.0], size=n_ticks)
    spread = mid * (half_spread_bps * 1e-4)
    trade_px = mid + signs * spread

    last_ret = np.diff(trade_px) / trade_px[:-1]
    sig = -last_ret[:-latency_ticks - 1]

    # Naive paper backtest fills instantaneously at last trade price t
    naive_fwd = (trade_px[2 : -latency_ticks] - trade_px[1 : -latency_ticks - 1]) / trade_px[1 : -latency_ticks - 1]
    naive_pnl = np.sign(sig) * naive_fwd

    # Realistic latency-buffered fill crosses half-spread at t + latency_ticks
    entry_mid = mid[1 + latency_ticks : -1]
    exit_mid = mid[2 + latency_ticks :]
    mid_fwd = (exit_mid - entry_mid) / entry_mid
    exec_pnl = np.sign(sig) * mid_fwd - (2.0 * half_spread_bps * 1e-4)

    return {
        "roll_lag1_autocorr": round(float(np.corrcoef(last_ret[:-1], last_ret[1:])[0, 1]), 4),
        "naive_last_price_sharpe": round(float(naive_pnl.mean() / (naive_pnl.std(ddof=1) + 1e-12) * math.sqrt(252 * 240)), 2),
        "latency_buffered_net_sharpe": round(float(exec_pnl.mean() / (exec_pnl.std(ddof=1) + 1e-12) * math.sqrt(252 * 240)), 2),
        "mean_naive_bps_per_trade": round(float(naive_pnl.mean() * 1e4), 3),
        "mean_realistic_bps_per_trade": round(float(exec_pnl.mean() * 1e4), 3),
    }


def simulate_ashare_tradable_book(
    signal: np.ndarray,
    fwd_ret: np.ndarray,
    tradable_mask: np.ndarray,
    buy_locked: np.ndarray,
    sell_locked: np.ndarray,
    size_z: np.ndarray | None = None,
    *,
    topk: int = 150,
    n_drop_band: int = 15,
    stratified_quintiles: bool = True,
    buy_commission_bps: float = 2.0,
    sell_commission_bps: float = 2.0,
    sell_stamp_duty_bps: float = 5.0,  # Post-2023-08-28 A-share 5 bps asymmetric sell-only stamp tax
    impact_slippage_bps: float = 5.0,
) -> dict[str, float]:
    """Simulate a `T+1` China A-share long book with bilateral limit-locks & asymmetric stamp duty."""
    sig = np.asarray(signal, dtype=np.float64)
    r_fwd = np.asarray(fwd_ret, dtype=np.float64)
    trad = np.asarray(tradable_mask, dtype=bool)
    b_lock = np.asarray(buy_locked, dtype=bool)
    s_lock = np.asarray(sell_locked, dtype=bool)
    T, N = sig.shape

    buy_cost = (buy_commission_bps + impact_slippage_bps) * 1e-4
    sell_cost = (sell_commission_bps + sell_stamp_duty_bps + impact_slippage_bps) * 1e-4

    holdings: set[int] = set()
    daily_excess: list[float] = []
    daily_gross: list[float] = []
    one_way_turns: list[float] = []

    for t in range(T):
        locked_hold = {i for i in holdings if s_lock[t, i] or (not trad[t, i])}
        sellable_hold = [i for i in holdings if i not in locked_hold]
        elig = trad[t] & np.isfinite(sig[t]) & np.isfinite(r_fwd[t])
        if int(np.sum(elig)) < max(topk, 40):
            continue

        if stratified_quintiles and size_z is not None:
            elig_idx = np.where(elig & np.isfinite(size_z[t]))[0]
            if len(elig_idx) < max(topk, 40):
                continue
            qs = np.quantile(size_z[t, elig_idx], [0.2, 0.4, 0.6, 0.8])
            bucket_of = np.digitize(size_z[t], qs)
            bench_ret = float(np.mean([r_fwd[t, elig_idx[bucket_of[elig_idx] == b]].mean() for b in range(5)]))
            eff_score = np.full(N, -1e30, dtype=np.float64)
            for b in range(5):
                b_idx = elig_idx[bucket_of[elig_idx] == b]
                if len(b_idx) > 3:
                    order = np.argsort(np.argsort(sig[t, b_idx])).astype(np.float64)
                    eff_score[b_idx] = order / max(len(b_idx) - 1.0, 1.0)
        else:
            bucket_of = np.zeros(N, dtype=np.int64)
            bench_ret = float(r_fwd[t, elig].mean())
            eff_score = np.where(elig, sig[t], -1e30)

        sellable_hold.sort(key=lambda i: eff_score[i])
        drop_cnt = min(len(sellable_hold), n_drop_band)
        sold_set = set(sellable_hold[:drop_cnt])
        kept = locked_hold | set(sellable_hold[drop_cnt:])

        bought_set: set[int] = set()
        if len(kept) < topk:
            buy_elig = elig & (~b_lock[t])
            if stratified_quintiles and size_z is not None:
                per_q = topk // 5
                for b in range(5):
                    cur_b = sum(1 for i in kept if bucket_of[i] == b)
                    want_b = max(0, per_q - cur_b)
                    if want_b <= 0:
                        continue
                    cands = np.where(buy_elig & (bucket_of == b))[0]
                    cands = cands[np.argsort(-eff_score[cands])]
                    for idx_i in cands:
                        ii = int(idx_i)
                        if ii not in kept and ii not in bought_set and len(kept) + len(bought_set) < topk:
                            bought_set.add(ii)
                            want_b -= 1
                            if want_b <= 0:
                                break
            else:
                cands = np.argsort(-np.where(buy_elig, eff_score, -1e30))
                for idx_i in cands:
                    ii = int(idx_i)
                    if not buy_elig[ii]:
                        break
                    if ii not in kept and ii not in bought_set:
                        bought_set.add(ii)
                        if len(kept) + len(bought_set) >= topk:
                            break

        prev_n = len(holdings)
        holdings = kept | bought_set
        if not holdings:
            continue

        h_rets = [float(r_fwd[t, i]) if np.isfinite(r_fwd[t, i]) else 0.0 for i in holdings]
        port_gross = float(np.mean(h_rets))
        daily_gross.append(port_gross)
        if prev_n == 0:
            cost = buy_cost
        else:
            b_frac = len(bought_set) / float(topk)
            s_frac = len(sold_set) / float(topk)
            cost = b_frac * buy_cost + s_frac * sell_cost
            one_way_turns.append(0.5 * (b_frac + s_frac))

        daily_excess.append(port_gross - bench_ret - cost)

    ex = np.asarray(daily_excess, dtype=np.float64)
    if len(ex) < 10:
        return {"net_excess_arr_pct": 0.0, "net_ir": 0.0, "max_dd_pct": 0.0, "avg_one_way_turnover_pct": 0.0}
    nav = np.cumprod(1.0 + ex)
    peak = np.maximum.accumulate(nav)
    mdd = float(np.min(nav / peak - 1.0))
    ann_ex = float(nav[-1] ** (242.0 / len(ex)) - 1.0)
    ir = float(ex.mean() / (ex.std(ddof=1) + 1e-12) * math.sqrt(242.0))
    return {
        "net_excess_arr_pct": round(ann_ex * 100.0, 2),
        "net_ir": round(ir, 3),
        "max_dd_pct": round(mdd * 100.0, 2),
        "avg_one_way_turnover_pct": round(float(np.mean(one_way_turns)) * 100.0, 2) if one_way_turns else 0.0,
    }


def compute_cffex_hedged_excess(
    daily_long_returns: np.ndarray,
    daily_index_returns: np.ndarray,
    annualized_futures_discount_pct: float = -4.5,
    roll_interval_days: int = 20,
    roll_slippage_bps: float = 3.0,
) -> dict[str, float]:
    """Account for CFFEX `IC/IM` short-futures negative basis drag and monthly roll slippage."""
    r_long = np.asarray(daily_long_returns, dtype=np.float64)
    r_idx = np.asarray(daily_index_returns, dtype=np.float64)
    T = len(r_long)
    daily_basis_drag = abs(annualized_futures_discount_pct) * 0.01 / 242.0 if annualized_futures_discount_pct < 0 else -annualized_futures_discount_pct * 0.01 / 242.0
    roll_cost = np.zeros(T, dtype=np.float64)
    roll_cost[roll_interval_days - 1 :: roll_interval_days] = roll_slippage_bps * 1e-4

    net_mn = r_long - r_idx - daily_basis_drag - roll_cost
    nav = np.cumprod(1.0 + net_mn)
    arr = float(nav[-1] ** (242.0 / max(T, 1)) - 1.0)
    sharpe = float(net_mn.mean() / (net_mn.std(ddof=1) + 1e-12) * math.sqrt(242.0))
    return {
        "market_neutral_net_arr_pct": round(arr * 100.0, 2),
        "market_neutral_sharpe": round(sharpe, 3),
        "annualized_basis_drag_pct": round(daily_basis_drag * 242.0 * 100.0, 2),
    }
