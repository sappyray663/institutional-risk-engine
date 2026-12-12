# Nifty Portfolio VaR Engine

FastAPI backend (`app/`) and dashboard (`public/index.html`) with daily NSE data from Yahoo Finance.

## Deploy on Vercel
1. Push these files to the root of a GitHub repository.
2. On vercel.com choose Add New > Project, import the repository and press Deploy. No settings or keys are needed.

## Run locally
    pip install -r requirements-dev.txt
    uvicorn app.main:app --reload     # http://localhost:8000, API docs at /docs
    pytest

## Notes
- Yahoo's chart API is unofficial: it can be delayed, change or rate-limit cloud servers.
- The dashboard computes risk in the browser; the Python API offers the same analysis at /api/v1/risk/*.
- Crisis shocks and the synthetic fallback data are illustrative. Losses are positive numbers.
- Ledoit-Wolf shrinkage, Cholesky with fallback, GBM, antithetic variates, buy-and-hold paths.
- Not included: WebSocket, Parquet upload, React.
