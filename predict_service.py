from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from schemas import (
    CompareResult,
    ModelInfo,
    PredictionResult,
    PriceFactor,
    PriceRange,
    PropertyInput,
    SimilarProperty,
)


METADATA_PATH = Path("model_metadata.json")
TRAIN_PATH = Path("train.csv")

FEATURE_LABELS = {
    "GrLivArea": "Living area",
    "LotArea": "Lot area",
    "OverallQual": "Overall quality",
    "OverallCond": "Overall condition",
    "YearBuilt": "Year built",
    "GarageCars": "Garage capacity",
    "TotalBsmtSF": "Basement area",
    "1stFlrSF": "First floor area",
    "2ndFlrSF": "Second floor area",
    "FullBath": "Full bathrooms",
    "HalfBath": "Half bathrooms",
    "BedroomAbvGr": "Bedrooms",
    "KitchenQual": "Kitchen quality",
    "Neighborhood": "Neighborhood",
}

KITCHEN_QUALITY_SCORE = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
SQFT_TO_SQM = 0.092903


class PredictionServiceError(Exception):
    pass


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise PredictionServiceError("Model metadata not found. Run `python train.py` first.")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_train_df() -> pd.DataFrame:
    if not TRAIN_PATH.exists():
        raise PredictionServiceError("train.csv not found.")
    return pd.read_csv(TRAIN_PATH)


@lru_cache(maxsize=8)
def load_model(model_name: str):
    metadata = load_metadata()
    if model_name not in metadata["models"]:
        raise PredictionServiceError(f"Unknown model: {model_name}")
    model_path = Path(metadata["models"][model_name]["path"])
    if not model_path.exists():
        raise PredictionServiceError(f"Model file missing: {model_path}")
    return joblib.load(model_path)


def resolve_model_name(model_name: str | None) -> str:
    metadata = load_metadata()
    chosen = model_name or metadata["default_model"]
    if chosen not in metadata["models"]:
        raise PredictionServiceError(f"Unknown model: {chosen}")
    return chosen


def get_valid_neighborhoods() -> list[str]:
    train_df = load_train_df()
    if "Neighborhood" not in train_df.columns:
        return []
    return sorted(train_df["Neighborhood"].dropna().astype(str).unique().tolist())


def validate_property(property_input: PropertyInput) -> list[str]:
    errors: list[str] = []
    neighborhoods = get_valid_neighborhoods()
    if neighborhoods and property_input.neighborhood not in neighborhoods:
        errors.append(
            f"Unknown neighborhood '{property_input.neighborhood}'. "
            f"Choose one of: {', '.join(neighborhoods[:8])}..."
        )

    if property_input.first_floor_area is not None and property_input.first_floor_area > property_input.living_area:
        errors.append("First floor area cannot exceed total living area.")

    if property_input.floors > 1 and property_input.living_area < 500:
        errors.append("Multi-floor homes typically have living area >= 500 sq ft.")

    return errors


def _default_feature_values(train_df: pd.DataFrame, feature_columns: list[str]) -> dict:
    defaults: dict = {}
    for col in feature_columns:
        if col not in train_df.columns:
            defaults[col] = np.nan
            continue
        if pd.api.types.is_numeric_dtype(train_df[col]):
            defaults[col] = float(train_df[col].median())
        else:
            defaults[col] = train_df[col].mode(dropna=True).iloc[0]
    return defaults


def property_to_feature_row(property_input: PropertyInput) -> dict:
    metadata = load_metadata()
    train_df = load_train_df()
    feature_columns = metadata["feature_columns"]
    row = _default_feature_values(train_df, feature_columns)

    first_floor = property_input.first_floor_area
    if first_floor is None:
        if property_input.floors <= 1:
            first_floor = property_input.living_area
        else:
            first_floor = max(property_input.living_area * 0.55, 300)

    second_floor = max(property_input.living_area - first_floor, 0)

    row.update(
        {
            "GrLivArea": property_input.living_area,
            "LotArea": property_input.lot_area if property_input.lot_area is not None else row.get("LotArea"),
            "BedroomAbvGr": property_input.bedrooms,
            "FullBath": property_input.full_baths,
            "HalfBath": property_input.half_baths,
            "OverallQual": property_input.overall_quality,
            "OverallCond": property_input.overall_condition,
            "YearBuilt": property_input.year_built,
            "TotalBsmtSF": property_input.basement_area,
            "GarageCars": property_input.garage_cars,
            "Neighborhood": property_input.neighborhood,
            "KitchenQual": property_input.kitchen_quality,
            "1stFlrSF": first_floor,
            "2ndFlrSF": second_floor,
        }
    )
    return row


def property_to_dataframe(property_input: PropertyInput) -> pd.DataFrame:
    metadata = load_metadata()
    row = property_to_feature_row(property_input)
    return pd.DataFrame([row]).reindex(columns=metadata["feature_columns"])


def _reference_prices(train_df: pd.DataFrame, property_input: PropertyInput) -> pd.Series:
    filtered = train_df.copy()
    if "Neighborhood" in filtered.columns:
        same_area = filtered["Neighborhood"] == property_input.neighborhood
        if same_area.sum() >= 5:
            filtered = filtered[same_area]

    if "GrLivArea" in filtered.columns:
        area = property_input.living_area
        tolerance = max(area * 0.25, 150)
        filtered = filtered[
            (filtered["GrLivArea"] >= area - tolerance) & (filtered["GrLivArea"] <= area + tolerance)
        ]

    if filtered.empty or "SalePrice" not in filtered.columns:
        return train_df["SalePrice"]

    return filtered["SalePrice"]


def _assessment(predicted_price: float, reference_prices: pd.Series) -> tuple[str, str]:
    low = float(reference_prices.quantile(0.25))
    high = float(reference_prices.quantile(0.75))
    median = float(reference_prices.median())

    if predicted_price < low:
        return "low", "Below typical market range"
    if predicted_price > high:
        return "high", "Above typical market range"
    return "reasonable", "Within typical market range"


def _price_factors(model, input_df: pd.DataFrame, train_df: pd.DataFrame) -> list[PriceFactor]:
    metadata = load_metadata()
    row = input_df.iloc[0]
    defaults = _default_feature_values(train_df, metadata["feature_columns"])
    factors: list[PriceFactor] = []

    numeric_candidates = [
        "GrLivArea",
        "OverallQual",
        "OverallCond",
        "YearBuilt",
        "GarageCars",
        "TotalBsmtSF",
        "LotArea",
        "BedroomAbvGr",
        "FullBath",
    ]

    for feature in numeric_candidates:
        if feature not in train_df.columns or feature not in row.index:
            continue
        baseline = defaults.get(feature, train_df[feature].median())
        current = row[feature]
        if pd.isna(current) or pd.isna(baseline):
            continue
        feature_std = float(train_df[feature].std() or 1.0)
        normalized_delta = float((current - baseline) / feature_std)
        if abs(normalized_delta) < 0.05:
            continue
        factors.append(
            PriceFactor(
                feature=feature,
                label=FEATURE_LABELS.get(feature, feature),
                impact=round(normalized_delta, 3),
                direction="up" if normalized_delta > 0 else "down",
            )
        )

    factors.sort(key=lambda item: abs(item.impact), reverse=True)

    if "KitchenQual" in row.index and "KitchenQual" in train_df.columns:
        baseline_kitchen = defaults.get("KitchenQual", "TA")
        current_score = KITCHEN_QUALITY_SCORE.get(str(row["KitchenQual"]), 3)
        baseline_score = KITCHEN_QUALITY_SCORE.get(str(baseline_kitchen), 3)
        delta = current_score - baseline_score
        if delta != 0:
            factors.append(
                PriceFactor(
                    feature="KitchenQual",
                    label=FEATURE_LABELS["KitchenQual"],
                    impact=round(delta * 0.35, 3),
                    direction="up" if delta > 0 else "down",
                )
            )

    if "Neighborhood" in row.index and "Neighborhood" in train_df.columns:
        neighborhood_prices = train_df.groupby("Neighborhood")["SalePrice"].median()
        overall_median = float(train_df["SalePrice"].median())
        current_neighborhood = str(row["Neighborhood"])
        if current_neighborhood in neighborhood_prices.index:
            delta = (float(neighborhood_prices[current_neighborhood]) - overall_median) / overall_median
            if abs(delta) > 0.03:
                factors.append(
                    PriceFactor(
                        feature="Neighborhood",
                        label=FEATURE_LABELS["Neighborhood"],
                        impact=round(delta, 3),
                        direction="up" if delta > 0 else "down",
                    )
                )

    try:
        import shap

        preprocess = model.named_steps["preprocess"]
        estimator = model.named_steps["model"]
        transformed = preprocess.transform(input_df)
        explainer = shap.Explainer(estimator)
        shap_values = explainer(transformed)
        feature_names = preprocess.get_feature_names_out()
        shap_impacts = pd.DataFrame(
            {"feature": feature_names, "impact": shap_values.values[0]}
        ).sort_values("impact", key=np.abs, ascending=False)

        shap_factors: list[PriceFactor] = []
        for _, item in shap_impacts.head(6).iterrows():
            impact = float(item["impact"])
            shap_factors.append(
                PriceFactor(
                    feature=str(item["feature"]),
                    label=str(item["feature"]),
                    impact=round(impact, 2),
                    direction="up" if impact > 0 else "down",
                )
            )
        if shap_factors:
            return shap_factors
    except Exception:
        pass

    return factors[:6]


def predict(property_input: PropertyInput, model_name: str | None = None) -> PredictionResult:
    validation_errors = validate_property(property_input)
    if validation_errors:
        raise PredictionServiceError("; ".join(validation_errors))

    resolved_model = resolve_model_name(model_name)
    model = load_model(resolved_model)
    train_df = load_train_df()
    input_df = property_to_dataframe(property_input)
    predicted_price = float(model.predict(input_df)[0])

    living_area_sqm = max(property_input.living_area * SQFT_TO_SQM, 1.0)
    reference_prices = _reference_prices(train_df, property_input)
    assessment, assessment_label = _assessment(predicted_price, reference_prices)

    return PredictionResult(
        predicted_price=round(predicted_price, 2),
        price_per_sqft=round(predicted_price / max(property_input.living_area, 1), 2),
        price_per_sqm=round(predicted_price / living_area_sqm, 2),
        reference_range=PriceRange(
            low=round(float(reference_prices.quantile(0.25)), 2),
            median=round(float(reference_prices.median()), 2),
            high=round(float(reference_prices.quantile(0.75)), 2),
        ),
        reference_price=round(float(reference_prices.median()), 2),
        assessment=assessment,
        assessment_label=assessment_label,
        model_name=resolved_model,
        factors=_price_factors(model, input_df, train_df),
    )


def predict_batch(properties: list[PropertyInput], model_name: str | None = None) -> list[PredictionResult]:
    return [predict(item, model_name=model_name) for item in properties]


def compare_properties(properties: list[PropertyInput], model_name: str | None = None) -> CompareResult:
    results = predict_batch(properties, model_name=model_name)
    price_per_sqm = [item.price_per_sqm for item in results]
    best_value_index = int(np.argmin(price_per_sqm))
    highest = max(results, key=lambda item: item.predicted_price)
    lowest = min(results, key=lambda item: item.predicted_price)
    summary = (
        f"Property {best_value_index + 1} offers the best price per m². "
        f"Price spread: {lowest.predicted_price:,.0f} – {highest.predicted_price:,.0f} USD."
    )
    return CompareResult(properties=results, best_value_index=best_value_index, summary=summary)


def similar_properties(
    property_input: PropertyInput,
    model_name: str | None = None,
    top_k: int = 5,
) -> list[SimilarProperty]:
    resolved_model = resolve_model_name(model_name)
    model = load_model(resolved_model)
    train_df = load_train_df()
    input_df = property_to_dataframe(property_input)

    preprocess = model.named_steps["preprocess"]
    source_x = train_df.drop(columns=["SalePrice"], errors="ignore")
    source_matrix = preprocess.transform(source_x)
    query_matrix = preprocess.transform(input_df)

    n_neighbors = min(top_k, len(train_df))
    knn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
    knn.fit(source_matrix)
    distances, indices = knn.kneighbors(query_matrix)

    items: list[SimilarProperty] = []
    for idx, distance in zip(indices[0], distances[0]):
        row = train_df.iloc[int(idx)]
        items.append(
            SimilarProperty(
                neighborhood=str(row["Neighborhood"]) if "Neighborhood" in row else None,
                living_area=float(row["GrLivArea"]) if "GrLivArea" in row else None,
                overall_quality=int(row["OverallQual"]) if "OverallQual" in row else None,
                year_built=int(row["YearBuilt"]) if "YearBuilt" in row else None,
                sale_price=float(row["SalePrice"]) if "SalePrice" in row else None,
                distance=round(float(distance), 4),
            )
        )
    return items


def compare_models(property_input: PropertyInput) -> list[PredictionResult]:
    metadata = load_metadata()
    return [predict(property_input, model_name=name) for name in metadata["models"].keys()]


def list_models() -> list[ModelInfo]:
    metadata = load_metadata()
    default_model = metadata["default_model"]
    return [
        ModelInfo(
            name=name,
            rmse=float(info["rmse"]),
            r2=float(info["r2"]),
            is_default=name == default_model,
        )
        for name, info in metadata["models"].items()
    ]


def get_form_bounds() -> dict[str, tuple[float, float, float]]:
    train_df = load_train_df()
    defaults = {
        "living_area": (500.0, 5600.0, 1500.0),
        "lot_area": (1300.0, 220000.0, 9600.0),
        "bedrooms": (0.0, 8.0, 3.0),
        "full_baths": (0.0, 4.0, 2.0),
        "half_baths": (0.0, 3.0, 0.0),
        "floors": (1.0, 3.0, 1.0),
        "year_built": (1872.0, 2025.0, 2000.0),
        "overall_quality": (1.0, 10.0, 6.0),
        "overall_condition": (1.0, 10.0, 5.0),
        "basement_area": (0.0, 6110.0, 990.0),
        "garage_cars": (0.0, 4.0, 2.0),
        "first_floor_area": (300.0, 4000.0, 1100.0),
    }
    mapping = {
        "living_area": "GrLivArea",
        "lot_area": "LotArea",
        "bedrooms": "BedroomAbvGr",
        "full_baths": "FullBath",
        "half_baths": "HalfBath",
        "year_built": "YearBuilt",
        "overall_quality": "OverallQual",
        "overall_condition": "OverallCond",
        "basement_area": "TotalBsmtSF",
        "garage_cars": "GarageCars",
        "first_floor_area": "1stFlrSF",
    }
    for key, column in mapping.items():
        if column in train_df.columns and pd.api.types.is_numeric_dtype(train_df[column]):
            col_min = float(train_df[column].min())
            col_max = float(train_df[column].max())
            _, _, default_value = defaults[key]
            bounded_default = max(col_min, min(default_value, col_max))
            defaults[key] = (col_min, col_max, bounded_default)
    return defaults
