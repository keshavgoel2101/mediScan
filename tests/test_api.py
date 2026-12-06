import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")

from mediscan import api
from mediscan.predict import DEFAULT_ARTIFACT

pytestmark = pytest.mark.skipif(not DEFAULT_ARTIFACT.exists(), reason="no trained artifact")
client = fastapi_testclient.TestClient(api.app)


def test_health_has_disclaimer():
    assert "not a medical device" in client.get("/health").json()["disclaimer"]


def test_predict_valid():
    r = client.post("/predict", json={"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"]})
    assert r.status_code == 200
    body = r.json()
    assert "Fungal infection" in [p["disease"] for p in body["predictions"][:3]]
    assert body["disclaimer"]


def test_predict_empty_and_bad_k():
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"text": "cough", "k": 0}).status_code == 422


def test_symptoms_list():
    assert "itching" in client.get("/symptoms").json()["symptoms"]
