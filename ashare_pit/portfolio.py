# -*- coding: utf-8 -*-
"""Weighted FWL Orthogonalizer, Marchenko-Pastur RMT Denoiser & FISTA L1 No-Trade-Band Optimizer."""
from __future__ import annotations

import numpy as np


def fwl_weighted_orthogonalize(
    raw_alpha: np.ndarray,
    style_exposures: np.ndarray,
    industry_dummies: np.ndarray,
    cap_weights: np.ndarray | None = None,
    ridge: float = 1e-13,
) -> tuple[np.ndarray, float]:
    """Single-step cap-weighted Frisch-Waugh-Lovell projection eliminating joint style+industry leakage.

    Sequential demeaning by industry followed by sequential OLS on style factors re-introduces industry
    exposure whenever styles and sectors are non-orthogonal. Joint WLS projection solves:
        `beta* = (X^T W X + ridge I)^(-1) X^T W g`,  `r = g - X beta*`
    and standardizes `r` to cap-weighted zero mean and unit variance.
    """
    g = np.asarray(raw_alpha, dtype=np.float64).reshape(-1)
    N = g.shape[0]
    X = np.column_stack([np.ones(N), np.asarray(style_exposures, dtype=np.float64), np.asarray(industry_dummies, dtype=np.float64)])
    w = np.ones(N, dtype=np.float64) / N if cap_weights is None else np.asarray(cap_weights, dtype=np.float64).reshape(-1)
    w = np.clip(w, 1e-12, None)
    w = w / np.sum(w)

    WX = X * w[:, None]
    gram = X.T @ WX + ridge * np.eye(X.shape[1])
    beta = np.linalg.solve(gram, WX.T @ g)
    resid = g - X @ beta
    w_std = float(np.sqrt(np.sum(w * (resid ** 2))))
    if w_std > 1e-12:
        resid = resid / w_std
    max_exposure = float(np.max(np.abs(WX.T @ resid)))
    return resid, max_exposure


def rmt_denoise_covariance(returns: np.ndarray, shrink_alpha: float = 0.05) -> tuple[np.ndarray, dict[str, float]]:
    """Denoise sample covariance via Marchenko-Pastur bulk eigenvalue clipping + trace-preserving rescale."""
    R = np.asarray(returns, dtype=np.float64)
    T, N = R.shape
    q = float(N) / float(max(T, 1))
    Xc = R - np.mean(R, axis=0, keepdims=True)
    std = np.std(Xc, axis=0, ddof=1)
    std_safe = np.where(std > 1e-12, std, 1.0)
    Z = Xc / std_safe[None, :]
    corr = (Z.T @ Z) / float(max(T - 1, 1))
    corr = 0.5 * (corr + corr.T)

    evals, evecs = np.linalg.eigh(corr)
    lambda_plus = (1.0 + np.sqrt(q)) ** 2
    noise_mask = evals <= lambda_plus
    clipped = evals.copy()
    if np.any(noise_mask):
        clipped[noise_mask] = float(np.mean(evals[noise_mask]))
    clipped = np.clip(clipped, 1e-6, None)
    clipped *= float(N) / float(np.sum(clipped))

    corr_clean = evecs @ np.diag(clipped) @ evecs.T
    d_inv = 1.0 / np.sqrt(np.clip(np.diag(corr_clean), 1e-12, None))
    corr_clean = corr_clean * np.outer(d_inv, d_inv)
    corr_clean = (1.0 - shrink_alpha) * corr_clean + shrink_alpha * np.eye(N)
    cov_clean = corr_clean * np.outer(std_safe, std_safe)
    cov_clean = 0.5 * (cov_clean + cov_clean.T)

    raw_cond = float(np.max(evals) / max(float(np.min(evals)), 1e-12))
    clean_evals = np.linalg.eigvalsh(corr_clean)
    clean_cond = float(np.max(clean_evals) / max(float(np.min(clean_evals)), 1e-12))
    return cov_clean, {
        "aspect_ratio_q": round(q, 4),
        "mp_upper_edge": round(float(lambda_plus), 4),
        "signal_eigenvalues_kept": float(np.sum(~noise_mask)),
        "raw_corr_cond": round(raw_cond, 2),
        "denoised_corr_cond": round(clean_cond, 2),
    }


def kritzman_absorption_ratio(cov: np.ndarray, n_components: int = 5) -> float:
    """Fraction of total asset variance absorbed by the top `n_components` eigenvectors."""
    evals = np.linalg.eigvalsh(0.5 * (cov + cov.T))
    evals = np.clip(evals, 0.0, None)
    k = max(1, min(n_components, len(evals)))
    return float(np.sum(evals[-k:]) / max(float(np.sum(evals)), 1e-12))


def _prox_l1_capped_simplex(z: np.ndarray, w0: np.ndarray, tau: float, max_weight: float) -> np.ndarray:
    """Exact joint proximal operator of `tau * ||w - w0||_1 + I_{0 <= w <= max_weight, sum(w) == 1}` via dual bisection."""
    lo = float(np.min(z) - tau - 1.0)
    hi = float(np.max(z) + tau + 1.0)
    for _ in range(72):
        nu = 0.5 * (lo + hi)
        d = (z - nu) - w0
        soft = w0 + np.sign(d) * np.maximum(np.abs(d) - tau, 0.0)
        w = np.clip(soft, 0.0, max_weight)
        if float(np.sum(w)) > 1.0:
            lo = nu
        else:
            hi = nu
    nu = 0.5 * (lo + hi)
    d = (z - nu) - w0
    return np.clip(w0 + np.sign(d) * np.maximum(np.abs(d) - tau, 0.0), 0.0, max_weight)


def optimize_no_trade_band_semivariance(
    alpha: np.ndarray,
    scenario_returns: np.ndarray,
    w_prev: np.ndarray,
    *,
    risk_aversion: float = 8.0,
    turnover_kappa: float = 0.0018,
    max_weight: float = 0.05,
    max_iter: int = 450,
    tol: float = 1e-8,
) -> tuple[np.ndarray, dict[str, float]]:
    """Solve proximal $L_1$ turnover-penalized mean-downside-semivariance portfolio optimization:

        `min_{w in C}  -alpha^T w + (gamma / 2T) sum_t max(0, -r_t^T w)^2 + kappa ||w - w_prev||_1`

    First-order optimality induces an exact `No-Trade Band`: coordinates whose marginal risk-adjusted
    alpha falls inside `[-kappa, +kappa]` remain pinned strictly at `w_prev_i` (`|w_i - w_prev_i| == 0`).
    """
    mu = np.asarray(alpha, dtype=np.float64).reshape(-1)
    R = np.asarray(scenario_returns, dtype=np.float64)
    w0 = np.asarray(w_prev, dtype=np.float64).reshape(-1)
    T, N = R.shape
    if max_weight * N < 1.0:
        raise ValueError("max_weight * N must be >= 1.0 for simplex feasibility")

    lip = risk_aversion * float(np.linalg.norm(R, ord=2) ** 2) / float(max(T, 1)) + 1e-4
    step = 1.0 / lip

    w = _prox_l1_capped_simplex(w0.copy(), w0, 0.0, max_weight)
    y = w.copy()
    t_acc = 1.0

    for _ in range(max_iter):
        port_r = R @ y
        downside = np.minimum(0.0, port_r)
        grad_semi = (R.T @ downside) / float(max(T, 1))
        grad = -mu + risk_aversion * grad_semi

        z = y - step * grad
        w_next = _prox_l1_capped_simplex(z, w0, step * turnover_kappa, max_weight)

        if float(np.linalg.norm(w_next - w)) < tol:
            w = w_next
            break
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_acc * t_acc))
        y = w_next + ((t_acc - 1.0) / t_next) * (w_next - w)
        w = w_next
        t_acc = t_next

    pinned_share = float(np.mean(np.abs(w - w0) < 1e-6))
    one_way_turn = 0.5 * float(np.sum(np.abs(w - w0)))
    return w, {
        "one_way_turnover": round(one_way_turn, 5),
        "no_trade_pinned_share": round(pinned_share, 4),
        "weight_sum": round(float(np.sum(w)), 6),
        "max_position_weight": round(float(np.max(w)), 5),
    }
