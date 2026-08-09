from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import predict_service as svc
from schemas import (
    BatchPredictionRequest,
    CompareRequest,
    CompareResult,
    ModelInfo,
    PredictionRequest,
    PredictionResult,
    PropertyInput,
    SimilarProperty,
    SimilarRequest,
)

app = FastAPI(
    title="House Price Prediction API",
    description="Receive property data, standardize features, run the ML model, and return price insights.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _service_error(exc: svc.PredictionServiceError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models", response_model=list[ModelInfo])
def models() -> list[ModelInfo]:
    try:
        return svc.list_models()
    except svc.PredictionServiceError as exc:
        raise _service_error(exc) from exc


@app.get("/neighborhoods")
def neighborhoods() -> dict[str, list[str]]:
    try:
        return {"neighborhoods": svc.get_valid_neighborhoods()}
    except svc.PredictionServiceError as exc:
        raise _service_error(exc) from exc


@app.post("/validate")
def validate(property_input: PropertyInput) -> dict[str, list[str] | bool]:
    errors = svc.validate_property(property_input)
    return {"valid": len(errors) == 0, "errors": errors}


@app.post("/predict", response_model=PredictionResult)
def predict(request: PredictionRequest) -> PredictionResult:
    try:
        return svc.predict(request.property, model_name=request.model_name)
    except svc.PredictionServiceError as exc:
        raise _service_error(exc) from exc


@app.post("/predict/batch", response_model=list[PredictionResult])
def predict_batch(request: BatchPredictionRequest) -> list[PredictionResult]:
    try:
        return svc.predict_batch(request.properties, model_name=request.model_name)
    except svc.PredictionServiceError as exc:
        raise _service_error(exc) from exc


@app.post("/compare", response_model=CompareResult)
def compare(request: CompareRequest) -> CompareResult:
    try:
        return svc.compare_properties(request.properties, model_name=request.model_name)
    except svc.PredictionServiceError as exc:
        raise _service_error(exc) from exc


@app.post("/similar", response_model=list[SimilarProperty])
def similar(request: SimilarRequest) -> list[SimilarProperty]:
    try:
        return svc.similar_properties(
            request.property,
            model_name=request.model_name,
            top_k=request.top_k,
        )
    except svc.PredictionServiceError as exc:
        raise _service_error(exc) from exc


@app.post("/compare/models", response_model=list[PredictionResult])
def compare_models(property_input: PropertyInput) -> list[PredictionResult]:
    try:
        return svc.compare_models(property_input)
    except svc.PredictionServiceError as exc:
        raise _service_error(exc) from exc
