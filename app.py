from __future__ import annotations

from datetime import datetime
from io import BytesIO
import hashlib
import json
from pathlib import Path
import sqlite3

from fpdf import FPDF
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydeck as pdk
from sklearn.neighbors import NearestNeighbors
import streamlit as st


METADATA_PATH = Path("model_metadata.json")
TRAIN_PATH = Path("train.csv")
DB_PATH = Path("app_data.db")


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users(
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_history(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            model_name TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            prediction REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    return conn


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def register_user(conn: sqlite3.Connection, username: str, password: str) -> tuple[bool, str]:
    username = username.strip()
    if not username or not password:
        return False, "Username va password khong duoc rong."
    exists = conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone()
    if exists:
        return False, "Username da ton tai."
    conn.execute(
        "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
        (username, hash_password(password), datetime.utcnow().isoformat()),
    )
    conn.commit()
    return True, "Dang ky thanh cong."


def login_user(conn: sqlite3.Connection, username: str, password: str) -> bool:
    row = conn.execute("SELECT password_hash FROM users WHERE username=?", (username,)).fetchone()
    return bool(row and row[0] == hash_password(password))


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        st.error("Khong tim thay metadata. Vui long chay `python train.py`.")
        st.stop()
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def load_model(metadata: dict, model_name: str):
    model_path = Path(metadata["models"][model_name]["path"])
    if not model_path.exists():
        st.error(f"Khong tim thay model file: {model_path}. Vui long chay `python train.py`.")
        st.stop()
    return joblib.load(model_path)


def get_slider_bounds(train_df: pd.DataFrame) -> dict:
    defaults = {
        "GrLivArea": (500, 5000, 1500),
        "OverallQual": (1, 10, 5),
        "YearBuilt": (1900, 2023, 2000),
        "GarageCars": (0, 4, 2),
        "TotalBsmtSF": (0, 3000, 1000),
        "1stFlrSF": (300, 3000, 1000),
        "FullBath": (0, 4, 2),
        "Latitude": (41.45, 42.10, 41.90),
        "Longitude": (-93.85, -93.35, -93.62),
    }
    for col, (_, _, default_v) in defaults.items():
        if col in train_df.columns and pd.api.types.is_numeric_dtype(train_df[col]):
            col_min = float(train_df[col].min())
            col_max = float(train_df[col].max())
            bounded_default = max(col_min, min(default_v, col_max))
            defaults[col] = (col_min, col_max, bounded_default)
    return defaults


def build_input_form(train_df: pd.DataFrame, bounds: dict) -> dict:
    data = {}
    data["GrLivArea"] = st.slider("Dien tich nha (GrLivArea)", *bounds["GrLivArea"])
    data["OverallQual"] = st.slider("Chat luong tong the", *bounds["OverallQual"])
    data["YearBuilt"] = st.slider("Nam xay dung", *bounds["YearBuilt"])
    data["GarageCars"] = st.slider("So xe trong garage", *bounds["GarageCars"])
    data["TotalBsmtSF"] = st.slider("Tong dien tich tang ham", *bounds["TotalBsmtSF"])
    data["1stFlrSF"] = st.slider("Dien tich tang 1", *bounds["1stFlrSF"])
    data["FullBath"] = st.slider("So phong tam", *bounds["FullBath"])

    if "KitchenQual" in train_df.columns:
        kitchen_opts = sorted(train_df["KitchenQual"].dropna().astype(str).unique().tolist())
        data["KitchenQual"] = st.selectbox("Chat luong bep", kitchen_opts)
    if "Neighborhood" in train_df.columns:
        neigh_opts = sorted(train_df["Neighborhood"].dropna().astype(str).unique().tolist())
        data["Neighborhood"] = st.selectbox("Khu dan cu", neigh_opts)

    st.markdown("### Chon vi tri tren ban do")
    lat = st.slider("Latitude", *bounds["Latitude"])
    lon = st.slider("Longitude", *bounds["Longitude"])
    data["Latitude"] = lat
    data["Longitude"] = lon
    map_df = pd.DataFrame({"lat": [lat], "lon": [lon]})
    st.pydeck_chart(
        pdk.Deck(
            map_style="mapbox://styles/mapbox/light-v9",
            initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=10, pitch=0),
            layers=[
                pdk.Layer(
                    "ScatterplotLayer",
                    data=map_df,
                    get_position="[lon, lat]",
                    get_radius=150,
                    get_fill_color=[220, 30, 30, 180],
                )
            ],
        )
    )
    return data


def record_history(conn: sqlite3.Connection, username: str, model_name: str, payload: dict, prediction: float):
    conn.execute(
        """
        INSERT INTO prediction_history(username, model_name, payload_json, prediction, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (username, model_name, json.dumps(payload), float(prediction), datetime.utcnow().isoformat()),
    )
    conn.commit()


def make_pdf_report(input_payload: dict, prediction: float, model_name: str, delta: float | None) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "House Price Prediction Report", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.cell(0, 8, f"Model: {model_name}", ln=True)
    pdf.cell(0, 8, f"Prediction: {prediction:,.0f} USD", ln=True)
    if delta is not None:
        pdf.cell(0, 8, f"What-if delta: {delta:,.0f} USD", ln=True)
    pdf.ln(4)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Input Features", ln=True)
    pdf.set_font("Arial", size=10)
    for key, value in input_payload.items():
        pdf.cell(0, 7, f"- {key}: {value}", ln=True)
    return bytes(pdf.output(dest="S"))


def explain_with_shap(model, input_df: pd.DataFrame) -> pd.DataFrame | None:
    try:
        import shap
    except Exception:
        st.warning("Chua cai SHAP. Vui long them `shap` vao requirements de xem giai thich.")
        return None

    preprocess = model.named_steps["preprocess"]
    estimator = model.named_steps["model"]
    transformed = preprocess.transform(input_df)
    explainer = shap.Explainer(estimator)
    shap_values = explainer(transformed)
    feature_names = preprocess.get_feature_names_out()
    impacts = pd.DataFrame(
        {"feature": feature_names, "impact": shap_values.values[0]}
    ).sort_values("impact", key=np.abs, ascending=False)
    return impacts.head(12)


def similar_properties(model, train_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    preprocess = model.named_steps["preprocess"]
    source_x = train_df.drop(columns=["SalePrice"], errors="ignore")
    source_matrix = preprocess.transform(source_x)
    query_matrix = preprocess.transform(target_df)
    knn = NearestNeighbors(n_neighbors=5, metric="euclidean")
    knn.fit(source_matrix)
    _, idx = knn.kneighbors(query_matrix)
    cols = [c for c in ["Neighborhood", "GrLivArea", "OverallQual", "YearBuilt", "SalePrice"] if c in train_df.columns]
    return train_df.iloc[idx[0]][cols]


def market_dashboard(train_df: pd.DataFrame):
    st.markdown("### Dashboard thi truong")
    col1, col2 = st.columns(2)
    if {"Neighborhood", "SalePrice"}.issubset(train_df.columns):
        with col1:
            top_area = (
                train_df.groupby("Neighborhood", as_index=False)["SalePrice"]
                .mean()
                .sort_values("SalePrice", ascending=False)
                .head(10)
            )
            st.bar_chart(top_area.set_index("Neighborhood"))
    if {"YearBuilt", "SalePrice"}.issubset(train_df.columns):
        with col2:
            trend = train_df.groupby("YearBuilt", as_index=False)["SalePrice"].mean()
            st.line_chart(trend.set_index("YearBuilt"))
    if {"GrLivArea", "SalePrice"}.issubset(train_df.columns):
        fig, ax = plt.subplots()
        ax.scatter(train_df["GrLivArea"], train_df["SalePrice"], alpha=0.2)
        ax.set_xlabel("GrLivArea")
        ax.set_ylabel("SalePrice")
        ax.set_title("Tuong quan Dien tich vs Gia")
        st.pyplot(fig)


def auth_panel(conn: sqlite3.Connection):
    st.sidebar.markdown("## Authentication")
    mode = st.sidebar.radio("Mode", ["Login", "Register"])
    username = st.sidebar.text_input("Username")
    password = st.sidebar.text_input("Password", type="password")

    if mode == "Register":
        if st.sidebar.button("Register"):
            ok, msg = register_user(conn, username, password)
            (st.sidebar.success if ok else st.sidebar.error)(msg)
        return None

    if st.sidebar.button("Login"):
        if login_user(conn, username, password):
            st.session_state["auth_user"] = username
            st.sidebar.success("Login thanh cong.")
        else:
            st.sidebar.error("Sai thong tin dang nhap.")
    if st.sidebar.button("Logout"):
        st.session_state.pop("auth_user", None)
    return st.session_state.get("auth_user")


def main():
    st.set_page_config(page_title="House Price AI", layout="wide")
    st.title("House Price Prediction - Advanced")

    metadata = load_metadata()
    train_df = pd.read_csv(TRAIN_PATH)
    model_name = st.sidebar.selectbox("Chon model", list(metadata["models"].keys()), index=list(metadata["models"].keys()).index(metadata["default_model"]))
    model = load_model(metadata, model_name)
    conn = get_db()
    username = auth_panel(conn)

    st.sidebar.markdown("## Model Status")
    st.sidebar.write(f"Default: {metadata['default_model']}")
    st.sidebar.write(f"Train time: {metadata['trained_at']}")
    st.sidebar.write(f"R2: {metadata['models'][model_name]['r2']}")
    st.sidebar.write(f"RMSE: {metadata['models'][model_name]['rmse']}")

    tabs = st.tabs(["Predict", "What-if", "Explain", "Model Compare", "Dashboard", "History"])
    bounds = get_slider_bounds(train_df)
    required_features = metadata["feature_columns"]

    with tabs[0]:
        st.subheader("Du doan theo input")
        payload = build_input_form(train_df, bounds)
        input_df = pd.DataFrame([payload]).reindex(columns=required_features, fill_value=np.nan)
        if st.button("Predict", key="predict_btn"):
            pred = float(model.predict(input_df)[0])
            st.success(f"Gia du doan: {pred:,.0f} USD")
            if username:
                record_history(conn, username, model_name, payload, pred)

            similar_df = similar_properties(model, train_df, input_df)
            st.markdown("### Top 5 nha tuong tu")
            st.dataframe(similar_df, use_container_width=True)

            pdf_bytes = make_pdf_report(payload, pred, model_name, None)
            st.download_button("Download Report (PDF)", pdf_bytes, "prediction_report.pdf", "application/pdf")

        st.markdown("### Batch CSV")
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            if not set(required_features).issubset(batch_df.columns):
                missing_cols = sorted(set(required_features) - set(batch_df.columns))
                st.error(f"CSV thieu cot: {', '.join(missing_cols[:20])}")
            else:
                preds = model.predict(batch_df)
                batch_df["PredictedPrice"] = preds
                st.dataframe(batch_df.head(), use_container_width=True)
                fig, ax = plt.subplots()
                ax.hist(preds, bins=20, edgecolor="black")
                ax.set_title("Phan phoi gia du doan")
                st.pyplot(fig)
                st.download_button(
                    "Download CSV Result",
                    batch_df.to_csv(index=False).encode("utf-8"),
                    "house_prediction.csv",
                    "text/csv",
                )

    with tabs[1]:
        st.subheader("What-if Analysis")
        base_payload = build_input_form(train_df, bounds)
        changed_payload = dict(base_payload)
        changed_payload["TotalBsmtSF"] = st.slider("Tang/Giam dien tich tang ham", *bounds["TotalBsmtSF"], key="whatif_bsmt")
        base_df = pd.DataFrame([base_payload]).reindex(columns=required_features, fill_value=np.nan)
        changed_df = pd.DataFrame([changed_payload]).reindex(columns=required_features, fill_value=np.nan)
        if st.button("So sanh 2 kich ban"):
            p1 = float(model.predict(base_df)[0])
            p2 = float(model.predict(changed_df)[0])
            delta = p2 - p1
            st.write(f"Kich ban goc: {p1:,.0f} USD")
            st.write(f"Kich ban moi: {p2:,.0f} USD")
            st.metric("Chenh lech", f"{delta:,.0f} USD")
            st.download_button(
                "Download What-if Report",
                make_pdf_report(changed_payload, p2, model_name, delta),
                "what_if_report.pdf",
                "application/pdf",
            )

    with tabs[2]:
        st.subheader("Model Explainability (SHAP)")
        explain_payload = build_input_form(train_df, bounds)
        explain_df = pd.DataFrame([explain_payload]).reindex(columns=required_features, fill_value=np.nan)
        if st.button("Giai thich du doan"):
            impacts = explain_with_shap(model, explain_df)
            if impacts is not None:
                st.dataframe(impacts, use_container_width=True)
                fig, ax = plt.subplots()
                top = impacts.head(10).iloc[::-1]
                ax.barh(top["feature"], top["impact"])
                ax.set_title("Top SHAP impact")
                st.pyplot(fig)

    with tabs[3]:
        st.subheader("So sanh da mo hinh")
        table = pd.DataFrame.from_dict(metadata["models"], orient="index")
        st.dataframe(table[["r2", "rmse"]].sort_values("r2", ascending=False), use_container_width=True)

    with tabs[4]:
        market_dashboard(train_df)

    with tabs[5]:
        st.subheader("Lich su du doan")
        if not username:
            st.warning("Vui long login de xem lich su.")
        else:
            hist = pd.read_sql_query(
                "SELECT model_name, prediction, created_at, payload_json FROM prediction_history WHERE username=? ORDER BY id DESC LIMIT 50",
                conn,
                params=(username,),
            )
            st.dataframe(hist, use_container_width=True)


if __name__ == "__main__":
    main()
