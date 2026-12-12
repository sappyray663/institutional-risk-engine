import time
from pathlib import Path
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from . import risk_engine
from .benchmarks import benchmark
from .data_loader import load_csv, nse_prices, sample_prices
from .models import BenchmarkRequest, SimulateRequest, StressRequest
from .stress import stress

app = FastAPI(title="Portfolio VaR Engine")

def prices_for(req):
    try:
        if req.source == "nse":
            df = nse_prices(list(req.weights))
        else:
            df = load_csv(req.prices_csv) if req.prices_csv else sample_prices()
    except Exception as e:
        raise HTTPException(422, f"Bad price data: {e}")
    missing = set(req.weights) - set(df.columns)
    if missing:
        raise HTTPException(422, f"Unknown tickers: {sorted(missing)}")
    return df

@app.get("/api/v1/health")
def health():
    return {"status": "ok"}

@app.post("/api/v1/risk/simulate")
def simulate(req: SimulateRequest):
    return risk_engine.run(prices_for(req), **req.model_dump(exclude={"prices_csv"}))

@app.post("/api/v1/risk/stress-test")
def stress_test(req: StressRequest):
    start = time.perf_counter()
    result = stress(prices_for(req), req.weights, req.horizon_days, req.confidence_levels,
                    req.portfolio_value, {k: v.model_dump() for k, v in req.custom.items()})
    return {"scenarios": result, "metadata": {
        "seed": None, "num_paths": 0, "horizon_days": req.horizon_days,
        "confidence_levels": req.confidence_levels, "method": "shock_plus_parametric",
        "execution_time_ms": (time.perf_counter() - start) * 1000}}

@app.post("/api/v1/risk/benchmark")
def run_benchmark(req: BenchmarkRequest):
    return benchmark(req.path_counts, req.horizon_days, req.seed)

@app.get("/")
def dashboard():
    return FileResponse(Path(__file__).parents[1] / "public" / "index.html")

@app.get("/api/v1/prices")
def prices(tickers: str, response: Response):
    names = list(dict.fromkeys(t.strip().upper() for t in tickers.split(",") if t.strip()))
    if not 1 <= len(names) <= 50:
        raise HTTPException(422, "Enter 1 to 50 symbols")
    try:
        df = nse_prices(names)
    except Exception as e:
        raise HTTPException(502, f"Price download failed: {e}")
    response.headers["Cache-Control"] = "s-maxage=60"
    return {"tickers": names, "prices": df.to_numpy().tolist(), "as_of": str(df.index[-1].date())}
