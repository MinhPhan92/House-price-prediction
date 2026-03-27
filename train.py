from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


TRAIN_DATA_PATH = Path("train.csv")
MODEL_DIR = Path("artifacts/models")
METADATA_PATH = Path("model_metadata.json")
TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"


def build_preprocess(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def build_models():
    return {
        "xgboost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),
        "linear_regression": LinearRegression(),
    }


def main() -> None:
    if not TRAIN_DATA_PATH.exists():
        raise FileNotFoundError("Khong tim thay train.csv")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_DATA_PATH)
    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])
    if TARGET_COLUMN not in df.columns:
        raise ValueError("Khong tim thay cot muc tieu SalePrice trong train.csv")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocess = build_preprocess(X_train)
    all_metrics = {}

    for model_name, estimator in build_models().items():
        pipeline = Pipeline(steps=[("preprocess", preprocess), ("model", estimator)])
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))

        model_path = MODEL_DIR / f"{model_name}.joblib"
        joblib.dump(pipeline, model_path)
        all_metrics[model_name] = {"rmse": round(rmse, 4), "r2": round(r2, 6), "path": str(model_path)}
        print(f"{model_name}: RMSE={rmse:.4f} | R2={r2:.6f} | {model_path}")

    best_model = max(all_metrics.items(), key=lambda item: item[1]["r2"])[0]
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "target_column": TARGET_COLUMN,
        "feature_columns": X.columns.tolist(),
        "n_train_rows": int(X_train.shape[0]),
        "n_test_rows": int(X_test.shape[0]),
        "models": all_metrics,
        "default_model": best_model,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Default model: {best_model}")
    print(f"Saved metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()
