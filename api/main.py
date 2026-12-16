"""FastAPI backend for the medical claim classifier."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.models.predictor import predict

DISCLAIMER = "Automated prediction from text patterns, not a medical fact-check."

app = FastAPI(title="Medical Misinformation Detection API")


class ClaimRequest(BaseModel):
    claim: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_claim(request: ClaimRequest):
    try:
        result = predict(request.claim)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return {**result, "disclaimer": DISCLAIMER}