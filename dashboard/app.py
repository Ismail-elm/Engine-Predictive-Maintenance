import os

import streamlit as st
import requests
import pandas as pd

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

# --- Page configuration ---
st.set_page_config(
    page_title="Engine Predictive Maintenance",
    page_icon="🔧",
    layout="centered"
)

st.title("🔧 Engine Predictive Maintenance")
st.write(
    "Upload a CSV file containing **at least 30 consecutive cycles** "
    "of one engine (columns: `time_in_cycles`, `op_setting_1/2/3`, `sensor_1` to `sensor_21`) "
    "to estimate how many cycles it has left before failure (RUL)."
)

st.divider()

# --- Form ---
uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success(f"File loaded: **{uploaded_file.name}** ({len(df)} rows)")
        with st.expander("Data preview"):
            st.dataframe(df.head(10))
    except Exception as e:
        st.error(f"Could not read the CSV file: {e}")
        df = None
else:
    df = None

st.divider()

# --- Prediction button ---
predict_clicked = st.button("🔍 Predict cycles before failure", type="primary")

if predict_clicked:
    if df is None:
        st.warning("⚠️ Please upload a valid CSV file before running the prediction.")
    else:
        # Check the expected columns before sending (clearer than a 422 error from the API)
        expected_cols = (
            ["time_in_cycles", "op_setting_1", "op_setting_2", "op_setting_3"]
            + [f"sensor_{i}" for i in range(1, 22)]
        )
        missing_cols = [c for c in expected_cols if c not in df.columns]

        if missing_cols:
            st.error(
                "❌ Missing columns in the CSV file: "
                + ", ".join(missing_cols)
            )
        elif len(df) < 30:
            st.error(
                f"❌ The file only contains {len(df)} cycle(s), "
                "at least 30 are needed to make a prediction."
            )
        else:
            json_dict = df.to_dict(orient="records")
            payload = {"sequence": json_dict}

            with st.spinner("Predicting..."):
                try:
                    response = requests.post(API_URL, json=payload, timeout=10)
                except requests.exceptions.ConnectionError:
                    st.error(
                        "❌ Could not reach the API. "
                        "Make sure it is running (`uvicorn api:app --reload`)."
                    )
                    response = None
                except requests.exceptions.Timeout:
                    st.error("❌ The API did not respond in time (timeout).")
                    response = None

            if response is not None:
                if response.status_code == 200:
                    result = response.json()
                    prediction = result["prediction"]

                    st.subheader("Result")
                    st.metric(label="Estimated cycles before failure (RUL)", value=f"{prediction:.0f}")

                    # Color code based on urgency
                    if prediction < 30:
                        st.error(
                            "🔴 **Urgent maintenance recommended**: "
                            "the engine is close to its estimated end of life."
                        )
                    elif prediction < 80:
                        st.warning(
                            "🟠 **Close monitoring recommended**: "
                            "plan a maintenance operation soon."
                        )
                    else:
                        st.success(
                            "🟢 **Healthy engine**: "
                            "no immediate action needed."
                        )

                    st.caption(
                        "Note: the model was trained with a RUL capped at 140 cycles, because wear "
                        "is not visible earlier. Its predictions level off at around 125 cycles, "
                        "so a value close to this level means \"little visible wear\", not an exact count."
                    )

                else:
                    # Try to get the error detail returned by the API (HTTPException)
                    try:
                        detail = response.json().get("detail", "No detail provided by the API.")
                    except Exception:
                        detail = response.text

                    st.error(f"❌ API error ({response.status_code}): {detail}")