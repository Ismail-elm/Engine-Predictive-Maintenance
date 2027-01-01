"""Streamlit demo: choose an example engine or upload a CSV file to get its predicted RUL.

Start the API first (uvicorn api:app, from the api folder), then: streamlit run dashboard/app.py
Online (RUN_WITHOUT_API is set), there is no API server: the demo calls its functions directly.
"""
import os
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
GITHUB_URL = "https://github.com/Ismail-elm/Engine-Predictive-Maintenance"
DATASET_URL = "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data"

# Engines of the official test set, with their actual RUL
EXAMPLES = {
    73: {"label": "🟢 Healthy engine", "actual_rul": 131},
    98: {"label": "🟠 Engine to monitor", "actual_rul": 59},
    34: {"label": "🔴 Engine close to failure", "actual_rul": 7},
}
COLUMNS = (
    ["time_in_cycles", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
MIN_CYCLES = 30

# Status thresholds, in cycles
URGENT = 30
MONITORING = 80


def ask_api(route, records):
    """Sends the cycles to the API and returns its answer, or shows the error."""
    try:
        response = requests.post(f"{API_URL}/{route}", json={"sequence": records}, timeout=60)
    except requests.RequestException:
        st.error("The API is not responding. Start it from the api folder with: uvicorn api:app")
        st.stop()
    if not response.ok:
        st.error(f"API error ({response.status_code}). Check the values of the file.")
        st.stop()
    return response.json()


@st.cache_data(show_spinner=False, max_entries=20)
def run_here(route, records):
    """Online: runs the functions of the API without a server."""
    from api import api  # only here: slow to import, and useless when the API server is running

    function = {"predict-history": api.predict_history, "explain": api.explain}[route]
    return function(api.InputData(sequence=records))


ask = run_here if os.getenv("RUN_WITHOUT_API") else ask_api


def choose_example(unit):
    """Keeps the chosen example and removes the uploaded file."""
    st.session_state.example = unit
    st.session_state.upload_id = st.session_state.get("upload_id", 0) + 1  # new key: empty uploader


def forget_example():
    """An uploaded file replaces the example."""
    st.session_state.example = None


def read_csv(file):
    """Reads an uploaded file, or explains what is wrong with it."""
    try:
        df = pd.read_csv(file)
    except Exception:
        st.error("This file could not be read as a CSV file.")
        st.stop()
    missing = [column for column in COLUMNS if column not in df.columns]
    if missing:
        st.error("Missing columns: " + ", ".join(missing))
        st.stop()
    df = df[COLUMNS].apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any():
        st.error("Some values are missing or are not numbers.")
        st.stop()
    if len(df) < MIN_CYCLES:
        st.error(f"This file contains {len(df)} cycles. At least {MIN_CYCLES} are needed.")
        st.stop()
    return df


def rul_chart(history):
    """Predicted RUL at each cycle, over the three status zones."""
    top = max(150, history["prediction"].max() + 10)
    zones = pd.DataFrame({
        "low": [0, URGENT, MONITORING],
        "high": [URGENT, MONITORING, top],
        "color": ["#d03b3b", "#fab219", "#0ca30c"],
        "label": ["Urgent", "To monitor", "Healthy"],
    })
    y_scale = alt.Scale(domain=[0, top], nice=False)
    bands = alt.Chart(zones).mark_rect(opacity=0.13).encode(
        y=alt.Y("low:Q", scale=y_scale, title="Predicted RUL (cycles)"),
        y2="high:Q",
        color=alt.Color("color:N", scale=None),
    )
    labels = alt.Chart(zones).mark_text(align="left", baseline="bottom", dy=-4, color="gray").encode(
        x=alt.value(8), y=alt.Y("low:Q", scale=y_scale), text="label:N",
    )
    line = alt.Chart(history).mark_line(color="#2a78d6", strokeWidth=2).encode(
        x=alt.X("cycle:Q", scale=alt.Scale(zero=False, nice=False), title="Cycle"),
        y=alt.Y("prediction:Q", scale=y_scale),
    )
    hover = alt.Chart(history).mark_circle(size=250, opacity=0).encode(
        x="cycle:Q",
        y=alt.Y("prediction:Q", scale=y_scale),
        tooltip=[
            alt.Tooltip("cycle:Q", title="Cycle"),
            alt.Tooltip("prediction:Q", title="Predicted RUL", format=".0f"),
        ],
    )
    return (bands + labels + line + hover).properties(height=320)


def shap_chart(contributions):
    """The strongest effects on the prediction, in cycles."""
    base = alt.Chart(contributions).encode(
        y=alt.Y("name:N", sort=list(contributions["name"]), title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("contribution:Q", title="Effect on the predicted RUL (cycles)", scale=alt.Scale(padding=30),
                axis=alt.Axis(grid=False, tickCount=6)),
        tooltip=[
            alt.Tooltip("name:N", title="Measurement"),
            alt.Tooltip("contribution:Q", title="Effect (cycles)", format="+.1f"),
        ],
    )
    bars = base.mark_bar(height=16, cornerRadius=3).encode(
        color=alt.condition("datum.contribution < 0", alt.value("#e34948"), alt.value("#2a78d6")),
    )
    text = {"baseline": "middle", "color": "gray"}
    value = alt.Text("contribution:Q", format="+.0f")
    left = base.transform_filter("datum.contribution < 0").mark_text(align="right", dx=-5, **text).encode(text=value)
    right = base.transform_filter("datum.contribution >= 0").mark_text(align="left", dx=5, **text).encode(text=value)
    return (bars + left + right).properties(height=320)


def show_result(prediction, history, actual_rul):
    """Predicted RUL, status, then the evolution of the prediction."""
    left, right = st.columns(2)
    left.metric("Predicted remaining useful life", f"{prediction:.0f} cycles")
    if actual_rul is not None:
        right.metric("Actual remaining useful life", f"{actual_rul} cycles",
                     help="Known for the example engines only. The model has never seen them.")

    if prediction < URGENT:
        st.error("🔴 **Urgent maintenance**: the engine is close to its estimated end of life.")
    elif prediction < MONITORING:
        st.warning("🟠 **To monitor**: plan a maintenance operation.")
    else:
        st.success("🟢 **Healthy engine**: no immediate action needed.")

    # One prediction per cycle, if the engine has more than 30 cycles
    if len(history) > 1:
        st.markdown("**How the prediction evolved**")
        st.altair_chart(rul_chart(history), width="stretch")
    st.caption(
        "The model was trained with a RUL capped at 140 cycles, because wear is barely visible earlier. "
        "A prediction close to this level means \"little visible wear\", not an exact count."
    )


def show_explanation(explanation):
    """The measurements that moved the prediction the most."""
    contributions = pd.DataFrame(explanation["contributions"])
    contributions = contributions.sort_values("contribution", key=abs, ascending=False)
    first = contributions.iloc[0]
    verb = "lowers" if first["contribution"] < 0 else "raises"
    st.write(
        f"The model starts from an average prediction of **{explanation['base_value']:.0f} cycles**. "
        f"Each measurement then lowers it (red) or raises it (blue). The strongest effect comes from "
        f"**{first['name']}**, which {verb} it by about **{abs(first['contribution']):.0f} cycles**."
    )
    st.altair_chart(shap_chart(contributions.head(8)), width="stretch")
    st.caption(
        "The 8 strongest effects, estimated with SHAP. They explain the model, not the physical cause of the wear. "
        "HPC / LPC: high / low-pressure compressor. HPT / LPT: high / low-pressure turbine."
    )


st.set_page_config(page_title="Engine Predictive Maintenance", page_icon="🔧")
st.title("Engine Predictive Maintenance")
st.write(
    "How many cycles does an aircraft engine have left before it fails? "
    "An LSTM reads its last 30 cycles of sensor data and estimates its **remaining useful life (RUL)**."
)

st.subheader("1. Choose an engine")
for column, (unit, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    column.button(example["label"], key=f"engine_{unit}", on_click=choose_example, args=(unit,), width="stretch")

with st.expander("Or use your own CSV file"):
    st.write(
        f"One row per cycle, at least {MIN_CYCLES} consecutive cycles of a single engine. "
        "The model only knows engines of the FD001 dataset."
    )
    st.download_button("Download an example file", (EXAMPLES_DIR / "engine_34.csv").read_bytes(), "engine_34.csv", "text/csv")
    file = st.file_uploader(
        "CSV file", type=["csv"], key=f"upload_{st.session_state.get('upload_id', 0)}", on_change=forget_example,
    )

unit = st.session_state.get("example")
if file is not None or unit is not None:
    if file is not None:
        engine, actual_rul = read_csv(file), None
    else:
        engine, actual_rul = pd.read_csv(EXAMPLES_DIR / f"engine_{unit}.csv"), EXAMPLES[unit]["actual_rul"]
    records = engine.to_dict(orient="records")

    st.subheader("2. Result")
    with st.spinner("Predicting... The first prediction takes longer, because the model has to be loaded."):
        history = pd.DataFrame(ask("predict-history", records)["history"])
    show_result(history["prediction"].iloc[-1], history, actual_rul)

    st.subheader("3. Why this prediction?")
    with st.spinner("Explaining the prediction..."):
        explanation = ask("explain", records)
    show_explanation(explanation)

st.divider()
st.caption(f"[Code on GitHub]({GITHUB_URL}) · Data: [NASA C-MAPSS]({DATASET_URL}), subset FD001")
