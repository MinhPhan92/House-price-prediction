# House Price Prediction

Ung dung du doan gia nha bang Streamlit + XGBoost Pipeline.

## Huong dan chay nhanh

1. Cai dependency:

```bash
pip install -r requirements.txt
```

2. Train model va tao artifact:

```bash
python train.py
```

3. Chay app:

```bash
streamlit run app.py
```

## Files chinh

- `train.py`: train da mo hinh (`XGBoost`, `RandomForest`, `LinearRegression`) voi pipeline preprocessing.
- `app.py`: giao dien Streamlit da mo rong (map, what-if, SHAP, dashboard, history, auth, PDF report).
- `model_metadata.json`: thong tin model (ngay train, RMSE, R2, feature schema).
- `tests/test_app.py`: smoke tests cho model load va predict.
- `scripts/crawl_data_selenium.py`: script crawl du lieu gia nha bang Selenium.

## Test

```bash
pytest -q
```

## Docker

```bash
docker build -t house-price-app .
docker run -p 8501:8501 house-price-app
```
