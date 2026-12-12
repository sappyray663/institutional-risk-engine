import time
import numpy as np
from scipy.stats import norm

def ledoit_wolf(X):
    X = X - X.mean(0)
    T, N = X.shape
    S = X.T @ X / T
    target = np.trace(S) / N * np.eye(N)
    d2 = ((S - target) ** 2).sum()
    b2 = (((X**2).sum(1) ** 2).mean() - (S**2).sum()) / T
    k = float(np.clip(b2 / d2, 0, 1)) if d2 > 0 else 0.0
    return k * target + (1 - k) * S, k

def safe_cholesky(cov):
    """Return (L, used_fallback). Floors eigenvalues if ill-conditioned or not PD."""
    w, V = np.linalg.eigh(cov)
    floor = max(w.max() * 1e-10, 1e-16)
    bad = bool(w.min() < floor)
    if bad:
        cov = (V * np.maximum(w, floor)) @ V.T
    return np.linalg.cholesky(cov), bad

def simulate(mu_log, L, w, horizon, paths, seed, antithetic):
    """Buy-and-hold GBM. mu_log is the daily log drift (mu - sigma^2/2). Returns (returns, max drawdowns)."""
    rng = np.random.default_rng(seed)
    n = len(w)
    cum = np.zeros((paths, n))
    peak, mdd = np.ones(paths), np.zeros(paths)
    half = (paths + 1) // 2
    for _ in range(horizon):
        if antithetic:
            z = rng.standard_normal((half, n))
            z = np.vstack([z, -z])[:paths]
        else:
            z = rng.standard_normal((paths, n))
        cum += mu_log + z @ L.T
        value = 1 + np.expm1(cum) @ w
        peak = np.maximum(peak, value)
        mdd = np.maximum(mdd, 1 - value / peak)
    return value - 1, mdd

def std_error(r, antithetic):
    if antithetic:  # pairs are dependent, so average each pair first
        half = (len(r) + 1) // 2
        r = (r[:len(r) - half] + r[half:]) / 2
    return float(r.std(ddof=1) / np.sqrt(len(r)))

def var_cvar(returns, c):
    loss = -returns
    var = np.quantile(loss, c)
    tail = loss[loss > var]
    return float(var), float(tail.mean() if tail.size else var)

def parametric(mu, cov, w, horizon, c):
    m, sd = horizon * (w @ mu), np.sqrt(horizon * (w @ cov @ w))
    z = norm.ppf(c)
    return float(z * sd - m), float(sd * norm.pdf(z) / (1 - c) - m)

def run(prices, weights, horizon_days, num_paths, confidence_levels, seed, antithetic,
        portfolio_value, risk_free_rate, **_):
    start = time.perf_counter()
    tickers = list(weights)
    missing = set(tickers) - set(prices.columns)
    if missing:
        raise ValueError(f"Unknown tickers: {sorted(missing)}")
    P = prices[tickers].to_numpy(float)
    w = np.array([weights[t] for t in tickers])
    simple, logr = P[1:] / P[:-1] - 1, np.diff(np.log(P), axis=0)
    cov_log, shrink = ledoit_wolf(logr)
    cov, _k = ledoit_wolf(simple)
    L, fallback = safe_cholesky(cov_log)
    sim, mdd = simulate(logr.mean(0), L, w, horizon_days, num_paths, seed, antithetic)
    hist = (P[horizon_days:] / P[:-horizon_days] - 1) @ w  # overlapping windows

    def money(pair):
        return {"var_pct": pair[0], "cvar_pct": pair[1],
                "var": pair[0] * portfolio_value, "cvar": pair[1] * portfolio_value}

    risk = {str(c): {"monte_carlo": money(var_cvar(sim, c)),
                     "historical": money(var_cvar(hist, c)),
                     "parametric": money(parametric(simple.mean(0), cov, w, horizon_days, c))}
            for c in confidence_levels}
    daily = simple @ w
    curve = np.concatenate([[1], np.cumprod(1 + daily)])
    vol = daily.std(ddof=1) * np.sqrt(252)
    sigma = np.sqrt(w @ cov @ w)
    marginal = cov @ w / sigma if sigma > 0 else np.zeros_like(w)
    contrib = [{"ticker": t, "weight": float(wi), "marginal": float(m * np.sqrt(252)),
                "component": float(wi * m * np.sqrt(252)),
                "pct": float(wi * m / sigma) if sigma > 0 else 0.0}
               for t, wi, m in zip(tickers, w, marginal)]
    counts, edges = np.histogram(sim * portfolio_value, bins=60)
    se = {"used": std_error(sim, antithetic)}
    if antithetic:
        plain, _m = simulate(logr.mean(0), L, w, horizon_days, num_paths, seed, False)
        se["plain_mc"] = std_error(plain, False)
    return {
        "risk": risk,
        "stats": {"annualized_return": float(curve[-1] ** (252 / len(daily)) - 1),
                  "annualized_volatility": float(vol),
                  "sharpe": float((daily.mean() * 252 - risk_free_rate) / vol) if vol > 0 else None,
                  "historical_max_drawdown": float((1 - curve / np.maximum.accumulate(curve)).max()),
                  "simulated_median_max_drawdown": float(np.median(mdd))},
        "risk_contribution": contrib,
        "correlation": np.corrcoef(simple, rowvar=False).reshape(len(w), len(w)).tolist(),
        "histogram": {"counts": counts.tolist(), "edges": edges.tolist()},
        "standard_error_of_mean": se,
        "metadata": {"seed": seed, "num_paths": num_paths, "horizon_days": horizon_days,
                     "confidence_levels": confidence_levels, "method": "gbm_cholesky",
                     "antithetic": antithetic, "shrinkage": shrink, "cholesky_fallback": fallback,
                     "execution_time_ms": (time.perf_counter() - start) * 1000},
    }
