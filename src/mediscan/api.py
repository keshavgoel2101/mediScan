"""FastAPI wrapper around Predictor.  uvicorn mediscan.api:app --reload"""

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mediscan.constants import DISCLAIMER
from mediscan.predict import Predictor

app = FastAPI(title="mediScan", description=DISCLAIMER)


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor.load()


class PredictRequest(BaseModel):
    symptoms: list[str] | None = None
    text: str | None = None
    k: int = Field(5, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "disclaimer": DISCLAIMER}


@app.get("/symptoms")
def symptoms():
    return {"symptoms": get_predictor().symptoms, "disclaimer": DISCLAIMER}


@app.post("/predict")
def predict(req: PredictRequest):
    if req.symptoms is None and req.text is None:
        raise HTTPException(422, "Provide 'symptoms' or 'text'.")
    query = req.text if req.text is not None else req.symptoms
    return get_predictor().predict_topk(query, k=req.k).to_dict()
