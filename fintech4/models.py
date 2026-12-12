from typing import Annotated, Literal
from pydantic import BaseModel, Field, model_validator

Confidence = Annotated[float, Field(gt=0.5, lt=1)]

class Portfolio(BaseModel):
    weights: dict[str, Annotated[float, Field(allow_inf_nan=False)]] = Field(min_length=1, max_length=50)
    source: Literal["sample", "nse"] = "sample"
    long_only: bool = True
    max_gross: float = Field(2.0, gt=0)
    horizon_days: int = Field(1, ge=1, le=59)
    confidence_levels: list[Confidence] = [0.95, 0.99, 0.999]
    portfolio_value: float = Field(1_000_000, gt=0)
    prices_csv: str | None = Field(None, max_length=5_000_000)

    @model_validator(mode="after")
    def check_weights(self):
        v = self.weights.values()
        if self.long_only and (min(v) < 0 or abs(sum(v) - 1) > 1e-6):
            raise ValueError("Long-only weights must be non-negative and sum to 1")
        if sum(map(abs, v)) > self.max_gross + 1e-9:
            raise ValueError("Gross exposure exceeds max_gross")
        return self

class SimulateRequest(Portfolio):
    num_paths: int = Field(50_000, ge=1000, le=200_000)
    seed: int = Field(42, ge=0)
    antithetic: bool = True
    risk_free_rate: float = 0.04

class Scenario(BaseModel):
    shocks: dict[str, Annotated[float, Field(ge=-1)]]
    vol_multiplier: float = Field(1, gt=0, le=10)
    correlation_spike: float = Field(0, ge=0, le=1)

class StressRequest(Portfolio):
    custom: dict[str, Scenario] = {}

class BenchmarkRequest(BaseModel):
    path_counts: list[Annotated[int, Field(ge=100, le=100_000)]] = Field([5000, 25000], min_length=1, max_length=4)
    horizon_days: int = Field(10, ge=1, le=21)
    seed: int = Field(42, ge=0)
