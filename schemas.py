from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


KitchenQuality = Literal["Ex", "Gd", "TA", "Fa", "Po"]
PriceAssessment = Literal["low", "reasonable", "high"]


class PropertyInput(BaseModel):
    """User-facing property fields mapped to Ames Housing features."""

    living_area: float = Field(..., ge=300, le=6000, description="Living area in square feet")
    lot_area: float | None = Field(None, ge=1300, le=250000, description="Lot area in square feet")
    bedrooms: int = Field(..., ge=0, le=8)
    full_baths: int = Field(..., ge=0, le=4)
    half_baths: int = Field(0, ge=0, le=3)
    floors: int = Field(1, ge=1, le=3, description="Number of above-ground floors")
    year_built: int = Field(..., ge=1872, le=2025)
    overall_quality: int = Field(..., ge=1, le=10, description="Overall material/finish quality")
    overall_condition: int = Field(..., ge=1, le=10, description="Overall physical condition")
    basement_area: float = Field(0, ge=0, le=6110)
    garage_cars: int = Field(0, ge=0, le=4)
    neighborhood: str = Field(..., min_length=1, max_length=60)
    kitchen_quality: KitchenQuality = "TA"
    first_floor_area: float | None = Field(None, ge=300, le=4000)

    @field_validator("neighborhood")
    @classmethod
    def normalize_neighborhood(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Neighborhood cannot be empty.")
        return cleaned


class PredictionRequest(BaseModel):
    property: PropertyInput
    model_name: str | None = None


class BatchPredictionRequest(BaseModel):
    properties: list[PropertyInput] = Field(..., min_length=1, max_length=100)
    model_name: str | None = None


class CompareRequest(BaseModel):
    properties: list[PropertyInput] = Field(..., min_length=2, max_length=3)
    model_name: str | None = None


class SimilarRequest(BaseModel):
    property: PropertyInput
    model_name: str | None = None
    top_k: int = Field(5, ge=1, le=20)


class PriceRange(BaseModel):
    low: float
    median: float
    high: float


class PriceFactor(BaseModel):
    feature: str
    label: str
    impact: float
    direction: Literal["up", "down"]


class PredictionResult(BaseModel):
    predicted_price: float
    price_per_sqm: float
    price_per_sqft: float
    reference_range: PriceRange
    reference_price: float
    assessment: PriceAssessment
    assessment_label: str
    model_name: str
    factors: list[PriceFactor]


class CompareResult(BaseModel):
    properties: list[PredictionResult]
    best_value_index: int
    summary: str


class SimilarProperty(BaseModel):
    neighborhood: str | None = None
    living_area: float | None = None
    overall_quality: int | None = None
    year_built: int | None = None
    sale_price: float | None = None
    distance: float | None = None


class ModelInfo(BaseModel):
    name: str
    rmse: float
    r2: float
    is_default: bool
