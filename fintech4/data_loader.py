import io
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from urllib.request import Request, urlopen
import numpy as np
import pandas as pd

# ticker: (annual return, annual vol, loadings on equity, rates, commodity)
ASSETS = {"SPY": (.09,.17,.92,0,0), "QQQ": (.12,.23,.88,0,0), "EFA": (.06,.18,.82,0,.15),
          "TLT": (.035,.14,-.25,.90,0), "IEF": (.03,.07,-.20,.92,0), "GLD": (.05,.15,0,.30,.55),
          "DBC": (.04,.19,.30,-.15,.80), "UUP": (.015,.07,-.20,-.25,-.35)}

def sample_prices(days=1260, seed=7):
    """Synthetic, fat-tailed (Student-t, df=6) factor-model prices."""
    rng = np.random.default_rng(seed)
    a = np.array(list(ASSETS.values()))
    mu, vol, B = a[:, 0], a[:, 1], a[:, 2:]
    idio = np.sqrt(1 - (B**2).sum(1))
    z = rng.standard_normal((days, 3)) @ B.T + rng.standard_normal((days, len(a))) * idio
    z *= np.sqrt(4 / rng.chisquare(6, (days, 1)))  # unit-variance t
    r = (mu - vol**2 / 2) / 252 + z * vol / np.sqrt(252)
    p = 100 * np.exp(np.vstack([np.zeros(len(a)), r.cumsum(0)]))
    return pd.DataFrame(p, columns=list(ASSETS))

def load_csv(text):
    """Wide CSV: first column date, one price column per ticker."""
    df = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True).sort_index().dropna()
    if len(df) < 60 or not np.isfinite(df.to_numpy(float)).all() or (df <= 0).any().any():
        raise ValueError("Need at least 60 rows of finite, positive prices")
    return df

def _closes(symbol):
    """Daily closes from Yahoo Finance's chart API (no key; unofficial, may be delayed)."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}?range=5y&interval=1d"
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as r:
        res = json.load(r)["chart"]["result"][0]
    ind = res["indicators"]
    values = ind.get("adjclose", [{}])[0].get("adjclose") or ind["quote"][0]["close"]
    days = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("Asia/Kolkata").date
    s = pd.Series(values, index=days, dtype=float, name=symbol)
    return s[~s.index.duplicated(keep="last")].dropna()

def nse_prices(tickers):
    with ThreadPoolExecutor(8) as pool:
        df = pd.concat(list(pool.map(_closes, tickers)), axis=1).sort_index().dropna()
    if len(df) < 252:
        raise ValueError("Less than one year of shared price history")
    return df
