import numpy as np
from .data_loader import ASSETS
from .risk_engine import ledoit_wolf, parametric

def _preset(shocks, vol, corr):
    return {"shocks": dict(zip(ASSETS, shocks)), "vol_multiplier": vol, "correlation_spike": corr}

# Rounded, illustrative peak-to-trough style shocks; calibrate before real use.
PRESETS = {
    "2008_gfc": _preset([-.50,-.50,-.57,.25,.15,.05,-.45,.10], 2.5, .4),
    "2020_covid": _preset([-.34,-.28,-.34,.15,.06,-.03,-.30,.04], 3.0, .5),
    "2022_rates": _preset([-.25,-.35,-.27,-.33,-.16,-.01,.20,.15], 1.5, .25),
}

def stress(prices, weights, horizon_days, confidence_levels, portfolio_value, custom):
    t = list(weights)
    w = np.array([weights[k] for k in t])
    P = prices[t].to_numpy(float)
    R = P[1:] / P[:-1] - 1
    cov, _ = ledoit_wolf(R)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    out = {}
    for name, s in {**PRESETS, **custom}.items():
        lam = s["correlation_spike"]
        stressed = ((1 - lam) * corr + lam) * np.outer(sd, sd) * s["vol_multiplier"] ** 2
        impact = {k: weights[k] * s["shocks"].get(k, 0.0) * portfolio_value for k in t}
        delta = {}
        for c in confidence_levels:
            base = parametric(R.mean(0), cov, w, horizon_days, c)
            new = parametric(R.mean(0), stressed, w, horizon_days, c)
            delta[str(c)] = {"base_var": base[0] * portfolio_value, "stressed_var": new[0] * portfolio_value,
                             "base_cvar": base[1] * portfolio_value, "stressed_cvar": new[1] * portfolio_value}
        out[name] = {"pnl": sum(impact.values()), "tail_risk": delta,
                     "worst_holdings": sorted(impact.items(), key=lambda x: x[1])[:3],
                     "unshocked": [k for k in t if k not in s["shocks"]]}
    return out
