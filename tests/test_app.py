from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from train import main as train_main


METADATA_PATH = Path("model_metadata.json")


def ensure_artifacts():
    if not METADATA_PATH.exists():
        train_main()


def test_model_can_load():
    ensure_artifacts()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    default_model = metadata["default_model"]
    model = joblib.load(metadata["models"][default_model]["path"])
    assert model is not None


def test_dummy_data_prediction_is_numeric():
    ensure_artifacts()

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    required_features = metadata["feature_columns"]

    sample = pd.DataFrame([{col: np.nan for col in required_features}])
    sample["GrLivArea"] = 1500
    sample["OverallQual"] = 6
    sample["YearBuilt"] = 2000
    sample["GarageCars"] = 2
    sample["TotalBsmtSF"] = 900
    sample["1stFlrSF"] = 1000
    sample["FullBath"] = 2
    sample["KitchenQual"] = "TA"
    sample["Neighborhood"] = "CollgCr"

    default_model = metadata["default_model"]
    model = joblib.load(metadata["models"][default_model]["path"])
    pred = model.predict(sample)[0]
    assert isinstance(float(pred), float)
