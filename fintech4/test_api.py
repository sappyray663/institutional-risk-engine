from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_endpoints():
    assert client.get("/api/v1/health").json() == {"status": "ok"}
    body = {"weights": {"SPY": .6, "IEF": .4}, "num_paths": 2000}
    assert client.post("/api/v1/risk/simulate", json=body).status_code == 200
    assert client.post("/api/v1/risk/stress-test", json={"weights": body["weights"]}).status_code == 200

def test_rejects_bad_input():
    for weights in ({"SPY": .5}, {"NOPE": 1.0}):
        assert client.post("/api/v1/risk/simulate", json={"weights": weights}).status_code == 422
