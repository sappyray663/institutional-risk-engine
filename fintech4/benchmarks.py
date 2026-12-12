import math, os, random, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
from .data_loader import sample_prices
from .risk_engine import ledoit_wolf, safe_cholesky, simulate

def naive(mu, L, w, horizon, paths, seed):
    rng = random.Random(seed)
    n, out = len(w), []
    for _ in range(paths):
        cum = [0.0] * n
        for _ in range(horizon):
            z = [rng.gauss(0, 1) for _ in range(n)]
            for i in range(n):
                cum[i] += mu[i] + sum(L[i][j] * z[j] for j in range(i + 1))
        out.append(sum(w[i] * math.expm1(cum[i]) for i in range(n)))
    return out

def _batch(args):
    return simulate(*args)[0]

def benchmark(path_counts=(5000, 25000, 50000, 100000), horizon=10, seed=42, workers=None):
    X = np.diff(np.log(sample_prices().to_numpy()), axis=0)
    mu, L = X.mean(0), safe_cholesky(ledoit_wolf(X)[0])[0]
    n = len(mu)
    w = np.full(n, 1 / n)
    workers = workers or min(4, os.cpu_count() or 1)
    rows = []
    # Vercel functions cannot start process pools, so use threads there
    Pool = ThreadPoolExecutor if os.environ.get("VERCEL") else ProcessPoolExecutor
    with Pool(workers) as pool:
        for m in path_counts:
            seeds = np.random.SeedSequence(seed).spawn(workers)
            jobs = [(mu, L, w, horizon, len(c), s, False)
                    for c, s in zip(np.array_split(np.arange(m), workers), seeds)]
            runs = {"naive": lambda: naive(mu.tolist(), L.tolist(), w.tolist(), horizon, m, seed),
                    "vectorized": lambda: simulate(mu, L, w, horizon, m, seed, False),
                    "parallel": lambda: np.concatenate(list(pool.map(_batch, jobs)))}
            ms = {}
            for name, fn in runs.items():
                t = time.perf_counter(); fn(); ms[name] = (time.perf_counter() - t) * 1000
            rows += [{"method": k, "num_paths": m, "execution_time_ms": v,
                      "sims_per_sec": m / v * 1000, "speedup": ms["naive"] / v} for k, v in ms.items()]
    return {"results": rows, "metadata": {"seed": seed, "horizon_days": horizon, "workers": workers, "parallel_backend": Pool.__name__}}

if __name__ == "__main__":
    for r in benchmark()["results"]:
        print(f"{r['num_paths']:>7} {r['method']:<11}{r['execution_time_ms']:>10.1f} ms "
              f"{r['sims_per_sec']:>12,.0f}/s {r['speedup']:>7.1f}x")
