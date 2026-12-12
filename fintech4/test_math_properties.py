import numpy as np
from app.data_loader import sample_prices
from app.risk_engine import run, safe_cholesky

ARGS = dict(weights={"SPY": .6, "IEF": .4}, horizon_days=10, num_paths=20000,
            confidence_levels=[.95, .99, .999], seed=1, antithetic=True,
            portfolio_value=1e6, risk_free_rate=.04)

def test_monotonic_and_cvar_exceeds_var():
    risk = run(sample_prices(), **ARGS)["risk"]
    for method in ("monte_carlo", "historical", "parametric"):
        v = [risk[c][method]["var"] for c in risk]
        assert v == sorted(v)
        assert all(risk[c][method]["cvar"] >= risk[c][method]["var"] for c in risk)

def test_seed_determinism():
    a, b = (run(sample_prices(), **ARGS) for _ in range(2))
    assert a["risk"] == b["risk"]

def test_antithetic_reduces_mean_error():
    se = run(sample_prices(), **ARGS)["standard_error_of_mean"]
    assert se["used"] < se["plain_mc"]

def test_contributions_sum_to_one():
    assert np.isclose(sum(r["pct"] for r in run(sample_prices(), **ARGS)["risk_contribution"]), 1)

def test_singular_covariance_fallback():
    L, used = safe_cholesky(np.ones((3, 3)) * 1e-4)
    assert used and np.allclose(L @ L.T, 1e-4)
