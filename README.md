# Engine Predictive Maintenance

**How many cycles does an aircraft engine have left before it fails?**
An LSTM reads the last 30 cycles of sensor data and predicts the Remaining Useful Life (RUL).

[![Try the online demo](https://img.shields.io/badge/Try_the_online_demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://engine-predictive-maintenance-ylqqq5w6sp5mqcngfar3fz.streamlit.app/)

Three example engines included, nothing to install.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.138-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.58-FF4B4B?logo=streamlit&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

## Results

| LSTM, official test set | RMSE, actual RUL | RMSE, capped RUL |
|:---|:---:|:---:|
| Last cycle of each engine | **16.2 cycles** | 16.2 cycles |
| All cycles | 44.3 cycles | 19.9 cycles |

<p align="center"><img src="assets/predictions.png" width="520" alt="LSTM predictions versus actual RUL"></p>

> The plot shows one prediction per engine at its last recorded cycle, on the 100 official test engines. The red line is a perfect prediction for a RUL capped at 140 cycles. Over 8 trainings with different random seeds, the last-cycle RMSE is 16.4 ± 1.2 cycles.

## The signal

![Sensor degradation of engine 1](assets/degradation.png)

<p align="center"><img src="assets/wear.png" width="620" alt="Average sensor wear as failure approaches"></p>

> Wear is barely visible more than 140 cycles before failure, so the model is trained with a RUL capped at 140. The cap was compared with 90, 110, 125 and no cap on the validation engines.

## Explainability

<p align="center"><img src="assets/shap.png" width="680" alt="Most important sensors according to SHAP"></p>

> SHAP values of the LSTM on the 100 test engines. The most important sensor is at the outlet of the high-pressure compressor, the component that degrades in FD001.

## Pipeline

```mermaid
flowchart LR
    A[(NASA C-MAPSS<br/>FD001)] --> B[01<br/>Exploration]
    B --> C[02<br/>Preprocessing]
    C --> D[03<br/>Modeling]
    D --> E[04<br/>Evaluation]
    D --> X[05<br/>Explainability]
    D --> F{{LSTM + scaler}}
    D -.-> M[(MLflow<br/>tracking)]
    F --> G
    subgraph Docker Compose
        G[FastAPI<br/>/predict-history, /explain] <--> H[Streamlit<br/>demo]
    end
    I[/CSV, 30+ cycles/] --> H
```

```mermaid
flowchart LR
    T[(Training file<br/>100 engines)] -->|80 engines| TR[Train]
    T -->|20 engines| V[Validation<br/>early stopping, RUL cap,<br/>Optuna tuning]
    O[(Official test file<br/>100 other engines)] --> TE[Final evaluation]
```

## Demo

<p align="center"><img src="assets/demo.png" width="620" alt="Demo: predicted RUL, evolution of the prediction and SHAP explanation"></p>

[Open the demo](https://engine-predictive-maintenance-ylqqq5w6sp5mqcngfar3fz.streamlit.app/) and choose one of the three engines from the official test set, or upload your own CSV file. If the app is asleep, wake it up with the button on the page.

| Predicted RUL | Status |
|:---:|:---|
| under 30 cycles | 🔴 Urgent maintenance |
| 30 to 79 cycles | 🟠 Close monitoring |
| 80 cycles or more | 🟢 Healthy engine |

## Quick start

```bash
docker compose up --build
```

Open the demo at [localhost:8501](http://localhost:8501) and choose an engine.

<details>
<summary>Without Docker</summary>

```bash
python -m venv venv
venv\Scripts\activate        # Windows (Linux / macOS: source venv/bin/activate)
pip install -r requirements.txt
```

```bash
# Terminal 1: API
cd api
uvicorn api:app --reload
```

```bash
# Terminal 2: demo
streamlit run dashboard/app.py
```

</details>

## Development

| Task | Command |
|:---|:---|
| Run the tests | `python -m pytest` |
| Compare the MLflow runs | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |

To retrain everything, run the notebooks in order, from `01` to `05`.

## Structure

```text
├── api/          FastAPI service
├── assets/       README figures
├── dashboard/    Streamlit demo
├── data/raw/     NASA C-MAPSS FD001 files
├── examples/     Engines of the demo
├── models/       LSTM, scaler and SHAP reference
├── notebooks/    01 exploration → 05 explainability
├── src/          Preprocessing functions
├── streamlit_cloud/  Online demo
├── tests/        Automated tests
└── compose.yaml  API + demo
```

## Data

[NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), subset FD001.
