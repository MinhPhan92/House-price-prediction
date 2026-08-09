from __future__ import annotations

from datetime import datetime
from io import BytesIO
import hashlib
import json
from pathlib import Path
import sqlite3

from fpdf import FPDF
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import predict_service as svc
from schemas import PredictionResult, PropertyInput


METADATA_PATH = Path("model_metadata.json")
TRAIN_PATH = Path("train.csv")
DB_PATH = Path("app_data.db")

ASSESSMENT_COLORS = {
    "low": "#1f77b4",
    "reasonable": "#2ca02c",
    "high": "#d62728",
}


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
        return False, "Username and password cannot be empty."
    exists = conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone()
    if exists:
        return False, "Username already exists."
    conn.execute(
        "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
        (username, hash_password(password), datetime.utcnow().isoformat()),
    )
    conn.commit()
    return True, "Registration successful."


def login_user(conn: sqlite3.Connection, username: str, password: str) -> bool:
    row = conn.execute("SELECT password_hash FROM users WHERE username=?", (username,)).fetchone()
    return bool(row and row[0] == hash_password(password))


def record_history(conn: sqlite3.Connection, username: str, model_name: str, payload: dict, prediction: float):
    conn.execute(
        """
        INSERT INTO prediction_history(username, model_name, payload_json, prediction, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (username, model_name, json.dumps(payload), float(prediction), datetime.utcnow().isoformat()),
    )
    conn.commit()


def make_pdf_report(property_input: PropertyInput, result: PredictionResult) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "House Price Prediction Report", ln=True)
    pdf.set_font("Arial", size=11)
    pdf.cell(0, 8, f"Model: {result.model_name}", ln=True)
    pdf.cell(0, 8, f"Predicted price: {result.predicted_price:,.0f} USD", ln=True)
    pdf.cell(0, 8, f"Price per m2: {result.price_per_sqm:,.0f} USD", ln=True)
    pdf.cell(0, 8, f"Assessment: {result.assessment_label}", ln=True)
    pdf.ln(4)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Property details", ln=True)
    pdf.set_font("Arial", size=10)
    for key, value in property_input.model_dump().items():
        pdf.cell(0, 7, f"- {key}: {value}", ln=True)
    return bytes(pdf.output(dest="S"))


def build_property_form(key_prefix: str = "") -> PropertyInput | None:
    bounds = svc.get_form_bounds()
    neighborhoods = svc.get_valid_neighborhoods()
    kitchen_options = ["Ex", "Gd", "TA", "Fa", "Po"]

    st.markdown("#### Basic information")
    col1, col2, col3 = st.columns(3)
    with col1:
        living_area = st.number_input(
            "Living area (sq ft)",
            min_value=int(bounds["living_area"][0]),
            max_value=int(bounds["living_area"][1]),
            value=int(bounds["living_area"][2]),
            key=f"{key_prefix}living_area",
        )
        bedrooms = st.number_input(
            "Bedrooms",
            min_value=int(bounds["bedrooms"][0]),
            max_value=int(bounds["bedrooms"][1]),
            value=int(bounds["bedrooms"][2]),
            key=f"{key_prefix}bedrooms",
        )
        year_built = st.number_input(
            "Year built",
            min_value=int(bounds["year_built"][0]),
            max_value=int(bounds["year_built"][1]),
            value=int(bounds["year_built"][2]),
            key=f"{key_prefix}year_built",
        )
    with col2:
        full_baths = st.number_input(
            "Full bathrooms",
            min_value=int(bounds["full_baths"][0]),
            max_value=int(bounds["full_baths"][1]),
            value=int(bounds["full_baths"][2]),
            key=f"{key_prefix}full_baths",
        )
        half_baths = st.number_input(
            "Half bathrooms",
            min_value=int(bounds["half_baths"][0]),
            max_value=int(bounds["half_baths"][1]),
            value=int(bounds["half_baths"][2]),
            key=f"{key_prefix}half_baths",
        )
        floors = st.number_input(
            "Number of floors",
            min_value=int(bounds["floors"][0]),
            max_value=int(bounds["floors"][1]),
            value=int(bounds["floors"][2]),
            key=f"{key_prefix}floors",
        )
    with col3:
        overall_quality = st.slider(
            "Overall quality (1-10)",
            int(bounds["overall_quality"][0]),
            int(bounds["overall_quality"][1]),
            int(bounds["overall_quality"][2]),
            key=f"{key_prefix}overall_quality",
        )
        overall_condition = st.slider(
            "Overall condition (1-10)",
            int(bounds["overall_condition"][0]),
            int(bounds["overall_condition"][1]),
            int(bounds["overall_condition"][2]),
            key=f"{key_prefix}overall_condition",
        )
        neighborhood = st.selectbox(
            "Location / neighborhood",
            neighborhoods,
            key=f"{key_prefix}neighborhood",
        )

    with st.expander("Advanced details", expanded=False):
        adv1, adv2, adv3 = st.columns(3)
        with adv1:
            lot_area = st.number_input(
                "Lot area (sq ft)",
                min_value=int(bounds["lot_area"][0]),
                max_value=int(bounds["lot_area"][1]),
                value=int(bounds["lot_area"][2]),
                key=f"{key_prefix}lot_area",
            )
            basement_area = st.number_input(
                "Basement area (sq ft)",
                min_value=int(bounds["basement_area"][0]),
                max_value=int(bounds["basement_area"][1]),
                value=int(bounds["basement_area"][2]),
                key=f"{key_prefix}basement_area",
            )
        with adv2:
            garage_cars = st.number_input(
                "Garage cars",
                min_value=int(bounds["garage_cars"][0]),
                max_value=int(bounds["garage_cars"][1]),
                value=int(bounds["garage_cars"][2]),
                key=f"{key_prefix}garage_cars",
            )
            kitchen_quality = st.selectbox(
                "Kitchen quality",
                kitchen_options,
                index=kitchen_options.index("TA"),
                key=f"{key_prefix}kitchen_quality",
            )
        with adv3:
            use_custom_first_floor = st.checkbox(
                "Specify first floor area manually",
                key=f"{key_prefix}custom_first_floor",
            )
            first_floor_area = None
            if use_custom_first_floor:
                first_floor_area = st.number_input(
                    "First floor area (sq ft)",
                    min_value=int(bounds["first_floor_area"][0]),
                    max_value=int(bounds["first_floor_area"][1]),
                    value=int(bounds["first_floor_area"][2]),
                    key=f"{key_prefix}first_floor_area",
                )

    property_input = PropertyInput(
        living_area=float(living_area),
        lot_area=float(lot_area),
        bedrooms=int(bedrooms),
        full_baths=int(full_baths),
        half_baths=int(half_baths),
        floors=int(floors),
        year_built=int(year_built),
        overall_quality=int(overall_quality),
        overall_condition=int(overall_condition),
        basement_area=float(basement_area),
        garage_cars=int(garage_cars),
        neighborhood=neighborhood,
        kitchen_quality=kitchen_quality,
        first_floor_area=float(first_floor_area) if use_custom_first_floor else None,
    )

    validation_errors = svc.validate_property(property_input)
    if validation_errors:
        for error in validation_errors:
            st.error(error)
        return None
    return property_input


def render_prediction_result(
    property_input: PropertyInput,
    result: PredictionResult,
    train_df: pd.DataFrame,
    show_similar: bool = True,
):
    st.markdown("### Prediction result")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Predicted price", f"${result.predicted_price:,.0f}")
    metric_cols[1].metric("Price per m²", f"${result.price_per_sqm:,.0f}")
    metric_cols[2].metric("Reference price", f"${result.reference_price:,.0f}")
    metric_cols[3].metric(
        "Assessment",
        result.assessment_label,
        delta=result.assessment.upper(),
    )

    st.markdown(
        f"<div style='padding:12px;border-left:6px solid {ASSESSMENT_COLORS[result.assessment]};"
        f"background:#f8f9fa;margin-bottom:16px;'>"
        f"<strong>Price assessment:</strong> {result.assessment_label}. "
        f"Typical range for similar homes: "
        f"${result.reference_range.low:,.0f} – ${result.reference_range.high:,.0f}."
        f"</div>",
        unsafe_allow_html=True,
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(
            ["Predicted", "Reference median", "Range low", "Range high"],
            [
                result.predicted_price,
                result.reference_range.median,
                result.reference_range.low,
                result.reference_range.high,
            ],
            color=["#ff7f0e", "#2ca02c", "#aec7e8", "#aec7e8"],
        )
        ax.set_title("Predicted price vs reference range")
        ax.set_xlabel("USD")
        st.pyplot(fig)

    with chart_col2:
        if result.factors:
            factor_df = pd.DataFrame([factor.model_dump() for factor in result.factors[:6]])
            fig, ax = plt.subplots(figsize=(6, 4))
            colors = ["#2ca02c" if direction == "up" else "#d62728" for direction in factor_df["direction"]]
            ax.barh(factor_df["label"], factor_df["impact"], color=colors)
            ax.set_title("Factors influencing price")
            ax.set_xlabel("Relative impact")
            st.pyplot(fig)
        else:
            st.info("No strong factor deviations detected for this property.")

    if show_similar:
        similar_items = svc.similar_properties(property_input, model_name=result.model_name)
        st.markdown("### Similar properties")
        similar_df = pd.DataFrame([item.model_dump() for item in similar_items])
        st.dataframe(similar_df, use_container_width=True)

    if {"Neighborhood", "SalePrice"}.issubset(train_df.columns):
        area_prices = train_df.groupby("Neighborhood")["SalePrice"].median().sort_values(ascending=False).head(10)
        st.markdown("### Neighborhood reference")
        st.bar_chart(area_prices)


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
            st.sidebar.success("Login successful.")
        else:
            st.sidebar.error("Invalid credentials.")
    if st.sidebar.button("Logout"):
        st.session_state.pop("auth_user", None)
    return st.session_state.get("auth_user")


def market_dashboard(train_df: pd.DataFrame):
    st.markdown("### Market dashboard")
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
        ax.set_xlabel("Living area (sq ft)")
        ax.set_ylabel("Sale price")
        ax.set_title("Area vs price")
        st.pyplot(fig)


def main():
    st.set_page_config(page_title="House Price AI", layout="wide")
    st.title("House Price Prediction")
    st.caption("Input → API-ready validation → ML model → Result → Compare & recommend")

    metadata = svc.load_metadata()
    train_df = svc.load_train_df()
    conn = get_db()
    username = auth_panel(conn)

    model_name = st.sidebar.selectbox(
        "Model",
        list(metadata["models"].keys()),
        index=list(metadata["models"].keys()).index(metadata["default_model"]),
    )
    st.sidebar.markdown("## Model status")
    st.sidebar.write(f"Default: {metadata['default_model']}")
    st.sidebar.write(f"Trained at: {metadata['trained_at']}")
    st.sidebar.write(f"R²: {metadata['models'][model_name]['r2']}")
    st.sidebar.write(f"RMSE: {metadata['models'][model_name]['rmse']}")
    st.sidebar.markdown("## API")
    st.sidebar.code("uvicorn api:app --reload --port 8000")

    tabs = st.tabs(["Predict", "Compare", "Recommend", "Model Compare", "Dashboard", "History"])

    with tabs[0]:
        st.subheader("Property information")
        property_input = build_property_form("predict_")
        if property_input and st.button("Predict price", type="primary"):
            try:
                result = svc.predict(property_input, model_name=model_name)
                render_prediction_result(property_input, result, train_df)
                if username:
                    record_history(
                        conn,
                        username,
                        result.model_name,
                        property_input.model_dump(),
                        result.predicted_price,
                    )
                st.download_button(
                    "Download report (PDF)",
                    make_pdf_report(property_input, result),
                    "prediction_report.pdf",
                    "application/pdf",
                )
            except svc.PredictionServiceError as exc:
                st.error(str(exc))

        st.markdown("### Batch CSV")
        uploaded_file = st.file_uploader("Upload CSV with model feature columns", type=["csv"])
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            required_features = metadata["feature_columns"]
            if not set(required_features).issubset(batch_df.columns):
                missing_cols = sorted(set(required_features) - set(batch_df.columns))
                st.error(f"CSV missing columns: {', '.join(missing_cols[:20])}")
            else:
                model = svc.load_model(model_name)
                preds = model.predict(batch_df)
                batch_df["PredictedPrice"] = preds
                st.dataframe(batch_df.head(), use_container_width=True)
                fig, ax = plt.subplots()
                ax.hist(preds, bins=20, edgecolor="black")
                ax.set_title("Predicted price distribution")
                st.pyplot(fig)
                st.download_button(
                    "Download CSV result",
                    batch_df.to_csv(index=False).encode("utf-8"),
                    "house_prediction.csv",
                    "text/csv",
                )

    with tabs[1]:
        st.subheader("Compare 2–3 properties")
        compare_count = st.radio("Number of properties", [2, 3], horizontal=True)
        compare_inputs: list[PropertyInput] = []
        for idx in range(compare_count):
            st.markdown(f"#### Property {idx + 1}")
            item = build_property_form(f"compare_{idx}_")
            if item:
                compare_inputs.append(item)

        if len(compare_inputs) == compare_count and st.button("Compare properties"):
            comparison = svc.compare_properties(compare_inputs, model_name=model_name)
            st.success(comparison.summary)

            rows = []
            for idx, result in enumerate(comparison.properties):
                rows.append(
                    {
                        "Property": f"Property {idx + 1}",
                        "Predicted price": result.predicted_price,
                        "Price per m²": result.price_per_sqm,
                        "Assessment": result.assessment_label,
                        "Reference price": result.reference_price,
                    }
                )
            compare_df = pd.DataFrame(rows)
            st.dataframe(compare_df, use_container_width=True)

            fig, ax = plt.subplots()
            ax.bar(compare_df["Property"], compare_df["Predicted price"], color="#1f77b4")
            ax.set_ylabel("USD")
            ax.set_title("Predicted price comparison")
            st.pyplot(fig)

    with tabs[2]:
        st.subheader("Recommendations")
        recommend_input = build_property_form("recommend_")
        budget = st.number_input("Maximum budget (USD)", min_value=50000, max_value=1000000, value=250000, step=5000)
        if recommend_input and st.button("Find recommendations"):
            result = svc.predict(recommend_input, model_name=model_name)
            similar_items = svc.similar_properties(recommend_input, model_name=model_name, top_k=10)
            filtered = [item for item in similar_items if item.sale_price is not None and item.sale_price <= budget]
            st.markdown(f"Predicted price for your input: **${result.predicted_price:,.0f}**")
            st.markdown(f"Assessment: **{result.assessment_label}**")
            if filtered:
                st.markdown("### Recommended similar listings within budget")
                st.dataframe(pd.DataFrame([item.model_dump() for item in filtered]), use_container_width=True)
            else:
                st.warning("No similar training listings found within the selected budget.")

    with tabs[3]:
        st.subheader("Compare all models")
        model_input = build_property_form("model_compare_")
        if model_input and st.button("Run all models"):
            model_results = svc.compare_models(model_input)
            rows = [
                {
                    "Model": item.model_name,
                    "Predicted price": item.predicted_price,
                    "Price per m²": item.price_per_sqm,
                    "Assessment": item.assessment_label,
                }
                for item in model_results
            ]
            result_df = pd.DataFrame(rows).sort_values("Predicted price")
            st.dataframe(result_df, use_container_width=True)

            metadata_table = pd.DataFrame.from_dict(metadata["models"], orient="index")
            st.markdown("### Training metrics")
            st.dataframe(metadata_table[["r2", "rmse"]].sort_values("r2", ascending=False), use_container_width=True)

    with tabs[4]:
        market_dashboard(train_df)

    with tabs[5]:
        st.subheader("Prediction history")
        if not username:
            st.warning("Please log in to view history.")
        else:
            hist = pd.read_sql_query(
                """
                SELECT model_name, prediction, created_at, payload_json
                FROM prediction_history
                WHERE username=?
                ORDER BY id DESC
                LIMIT 50
                """,
                conn,
                params=(username,),
            )
            st.dataframe(hist, use_container_width=True)


if __name__ == "__main__":
    main()
