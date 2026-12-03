<div align="center">

# 🌾 Climate-Smart Agriculture Risk & Yield Prediction System

### Academic demonstration for crop-yield prediction, climate risk, and document-grounded agricultural guidance

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-EB6E00?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-9C27B0)](https://shap.readthedocs.io/)
[![Made with ❤️ in India](https://img.shields.io/badge/Made%20with%20❤️%20in-India-FF9933)](https://github.com/AmiNilay/Crop-Yield-Prediction-System)

**Eight supported crops** · temporary review-year labels · Streamlit + FastAPI · XGBoost + ChromaDB RAG

[Quick Start](#-quick-start) · [Public Deployment](#public-deployment) · [API Docs](#-api-documentation) · [Dashboard](#-dashboard)

![Dashboard Preview](docs/screenshots/tab1_prediction.jpg)

</div>

---

> **Temporary review-data notice:** The review copies and included held-out test split are for demonstration only. Year labels from 1997–2014 were shifted forward by eight years; these are **not genuine or verified 2005–2022 historical observations**. In `india_crop_production_district.csv`, 562 records originally labeled 2015 remain labeled 2015 because 2015 was outside the mapping. All non-year values and row counts were preserved. See [the dataset note](docs/TEMPORARY_REVIEW_DATASET.md).

## 📖 Table of Contents

<details>
<summary>Click to expand</summary>

- [🎯 What It Does](#-what-it-does)
- [✨ Highlights](#-highlights)
- [🏗️ Architecture](#️-architecture)
- [🚀 Key Features](#-key-features)
- [📊 Model Performance](#-model-performance)
- [🛠️ Tech Stack](#️-tech-stack)
- [📁 Project Structure](#-project-structure)
- [⚡ Quick Start](#-quick-start)
- [🌐 Public Deployment](#public-deployment)
- [🔌 API Documentation](#-api-documentation)
- [🖥️ Dashboard](#️-dashboard)
- [📚 Data Sources](#-data-sources-and-attribution)
- [📈 Model and Data Notes](#model-and-data-notes)
- [💡 What I Learned](#-what-i-learned)
- [🗺️ Roadmap](#️-roadmap)
- [🔧 Troubleshooting](#-troubleshooting)
- [🤝 Contributing](#-contributing)
- [📜 License and Attribution](#-license-and-attribution)

</details>

---

## 🎯 What It Does

Predicts crop yield (**Quintals per Hectare**) for Indian agriculture based on:

| Input | Source |
|-------|--------|
| 🌱 Crop, State, Season, Year, Farm area | User selection |
| 🌡️ Weather (historical OR forecast) | NASA POWER / Open-Meteo |
| 💧 Irrigation coverage (%) | Agriculture Census 2015-16 |
| 🧪 NPK fertilizer consumption (kg/ha) | Ministry of Agriculture |

Farmers can override state averages with their **actual farm values** for personalized predictions.

Predictions are served through:
- 🖥️ **Interactive Streamlit dashboard** (5 tabs, dark theme)
- 🔌 **FastAPI REST API** (18 endpoints, Swagger docs)
- 🧠 **Full SHAP explainability** (waterfall + feature importance)
- 📚 **AI Agricultural Assistant** grounded in local PDFs with page citations

The optional RAG assistant uses Google's Gemini Embedding 2 API with
persistent ChromaDB storage. It can explain retrieved agricultural guidance
alongside verified ML prediction context without replacing the XGBoost model.
See the [RAG setup guide](docs/RAG_SETUP_GUIDE.md) for complete instructions.

---

## ✨ Highlights

<table>
<tr>
<td width="33%" align="center">

### 🌡️ Dual Weather Modes
Historical baseline (NASA POWER 3-yr avg) **or** next-season forecast (Open-Meteo ECMWF SEAS5 ensemble, 51 members)

</td>
<td width="33%" align="center">

### 👨‍🌾 Farmer Personalization
Users override state-average irrigation % and NPK kg/ha with their actual farm values. Source badges show provenance.

</td>
<td width="33%" align="center">

### 🧠 Full Explainability
SHAP waterfall + feature importance + prediction breakdown. Every prediction is auditable.

</td>
</tr>
<tr>
<td width="33%" align="center">

### ⚠️ Risk Alerts
ICAR-threshold-based drought, flood, heat, and humidity alerts across all 33 states.

</td>
<td width="33%" align="center">

### 📊 Current Model Metrics
The included model metadata reports R² = 0.9015 on a held-out test split. Review-year labels are temporary demo labels.

</td>
<td width="33%" align="center">

### 🎓 Academic Demo
Free-tier hosting and API quotas can change. RAG responses require a separately configured Groq API key.

</td>
</tr>
</table>

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                                  │
├──────────────┬──────────────┬──────────────┬────────────────────────┤
│  Kaggle CSV  │  NASA POWER  │  Open-Meteo  │  Agri Census + MoCF   │
│  50K rows    │  Historical  │  Forecast    │  Irrigation + NPK     │
└──────┬───────┴──────┬───────┴──────┬───────┴───────────┬────────────┘
       │              │              │                   │
       └──────────────┴──────────────┴───────────────────┘
                              │
                    ┌─────────▼─────────┐
                    │  Data Ingestion   │
                    │  + Cleaning       │
                    │  + Enrichment     │
                    └─────────┬─────────┘
                              │
                    ┌─────────▼─────────┐
                    │  Preprocessor     │
                    │  OHE + Scaler     │
                    │  ColumnTransformer│
                    └─────────┬─────────┘
                              │
                    ┌─────────▼─────────┐
                    │  XGBoost Model    │
                    │  52 features →    │
                    │  yield prediction │
                    └────────┬──────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
    ┌─────────▼───┐  ┌──────▼──────┐  ┌───▼──────────┐
    │  Streamlit  │  │  FastAPI    │  │  SHAP        │
    │  Dashboard  │  │  REST API   │  │  Explainer   │
    │  port 8501  │  │  port 8000  │  │  in-app      │
    └─────────────┘  └─────────────┘  └──────────────┘
```

---

## 🚀 Key Features

### 🤖 ML Pipeline
- **XGBoost Regression** using the included trained model; 29,945 supported-crop rows in its recorded train/test split
- **52 encoded model features** (categorical one-hot + numerical scaling)
- **Stratified train/test split** (80/20, seed=42) preserving crop distribution
- **Native XGBoost format** (JSON + UBJSON) for reliable SHAP compatibility

### 🌦️ Weather Integration
- **Historical baseline** — NASA POWER Agroclimatology API, rolling 3-year averages per state (temperature, rainfall, humidity, solar radiation)
- **Next-season forecast** — Open-Meteo Seasonal Forecast API (ECMWF SEAS5 ensemble, 51 members, 180-day horizon)
- **Forecast confidence** — ensemble standard deviation, coverage percentage, horizon warnings
- **Delta comparison** — shows how forecast weather differs from 3-year average

### 👨‍🌾 Farmer Personalization
- **Override controls** — farmers input actual irrigation coverage % and NPK kg/ha
- **State defaults preserved** — overrides are optional; state averages remain the fallback
- **Source badges** — dashboard shows whether each value is "your input" or "state default"

### ⚠️ Risk Assessment
- **ICAR-based thresholds** — drought, flood, heat stress, humidity detection across all 33 states
- **State-level risk badges** — Critical / High / Moderate / Low / Optimal with contextual alerts

### 🧠 Explainability
- **SHAP waterfall plots** — per-prediction feature contribution visualization
- **Feature importance** — absolute SHAP values ranked as interactive bar charts
- **Prediction breakdown** — baseline + SHAP contribution = final yield

### 🖥️ Dashboard (Streamlit)
- **4-tab layout** — Prediction / SHAP Explainability / Data Insights / Model Info
- **Weather source toggle** — Historical (NASA POWER) vs Forecast (Open-Meteo)
- **Dynamic gauge scaling** — per-crop ranges for the eight supported crops
- **Custom dark theme** — DM Serif Display + Source Serif 4 typography, deep green/gold palette

### 🔌 REST API (FastAPI)
- **18 endpoints** — prediction, reference data, weather, forecast, risk, and RAG assistant
- **Swagger UI** — auto-generated interactive docs at `/docs`
- **Pydantic validation** — type checking, range validation, optional farmer override fields
- **Forecast mode** — `POST /api/v1/predict?forecast=true` for next-season predictions

---

## 📊 Model Performance

The current artifact metrics are recorded in [`models/model_metadata.json`](models/model_metadata.json):

| Metric | Held-out test result |
|--------|----------------------|
| R² | 0.9015 |
| RMSE | 16.3426 q/ha |
| MAE | 7.9751 q/ha |
| MAPE | 39.96% |
| Test rows | 5,989 |
| Encoded features | 52 |

These are the model's recorded evaluation results, not a guarantee of field
performance. The included `data/processed/test.csv` preserves the held-out
split for the dashboard's evaluation views. The dashboard supports Rice,
Jowar, Maize, Wheat, Urad Gram, Moong (Green Gram), Onion, and Potato only.

---

## 🛠️ Tech Stack

<div align="center">

| Layer | Technology |
|:-----:|:----------:|
| **ML** | XGBoost · scikit-learn · SHAP |
| **Dashboard** | Streamlit · Plotly |
| **API** | FastAPI · Pydantic · Uvicorn |
| **Data** | Pandas · NumPy |
| **External APIs** | NASA POWER · Open-Meteo |
| **Deployment** | Render API + Streamlit Community Cloud (manual configuration) |

</div>

---

## 📁 Project Structure

<details>
<summary><b>Click to expand directory tree</b></summary>

```
crop-yield-prediction/
├── api/                          # FastAPI REST serving layer
│   └── main.py
├── dashboard/
│   └── app.py                    # Streamlit dashboard
├── rag/                          # PDF retrieval and Groq-compatible generation
├── knowledge_base/documents/    # Six PDFs are included; add more as needed
├── vector_db/                    # Generated locally; excluded from Git
├── data/
│   ├── review_2005_2022/         # Four temporary review CSV copies
│   ├── processed/test.csv        # Existing held-out split for evaluation views
│   └── review_dataset_manifest.json
├── models/
│   ├── model.json
│   ├── preprocessor.pkl
│   ├── feature_schema.json
│   └── model_metadata.json
├── notebooks/
│   └── ...                       # Exploration and evaluation notebooks
├── scripts/
│   ├── ingest_documents.py       # Build/update the RAG knowledge base
│   └── ...                       # Dataset and model utilities
├── src/
│   └── ...                       # Prediction, weather, risk, and data components
├── README.md
├── requirements.txt
├── .env.example                  # Empty/local configuration template
└── setup.py
```

</details>

---

## ⚡ Quick Start

### Prerequisites
- Python 3.11
- Git

### 1️⃣ Installation

```bash
# Clone your published repository
git clone https://github.com/YOUR-OWNER/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY

# Create and activate virtual environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

# Install dependencies and project package
pip install -r requirements.txt
pip install -e .

# Optional: create a local environment file and add your LLM_API_KEY and GEMINI_API_KEY
# Windows PowerShell: Copy-Item .env.example .env
# macOS/Linux: cp .env.example .env
```

The four model artifacts and review CSVs are included; **do not retrain** for a
normal run. The API requires `GEMINI_API_KEY` at startup for RAG embeddings;
set `LLM_API_KEY` as well to enable answer generation. Regenerate the ChromaDB
embeddings with:

```bash
python scripts/ingest_documents.py
```

### 2️⃣ Launch

<table>
<tr>
<td>

**🖥️ Dashboard**
```bash
streamlit run dashboard/app.py
# Opens at http://localhost:8501
```

</td>
<td>

**🔌 API**
```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
# Swagger at http://localhost:8000/docs
```

</td>
</tr>
</table>

---

## Public Deployment

This repository is prepared for a **temporary academic demo**, not production
use. No Dockerfile or Render blueprint is present; configure the services
manually as below.

### GitHub publication contents

The root `.gitignore` uses an allowlist for data, models, and documents:

| Include | Purpose |
|---------|---------|
| `models/model.json`, `models/preprocessor.pkl`, `models/feature_schema.json`, `models/model_metadata.json` | Required inference artifacts |
| All four `data/review_2005_2022/*.csv` files and `data/review_dataset_manifest.json` | Temporary review copies and provenance |
| `data/processed/test.csv` | Existing 5,989-row held-out split used by dashboard evaluation views |
| Six `knowledge_base/documents/*.pdf` files and `knowledge_base/documents/README.txt` | Rebuildable RAG source documents |
| Application source, `requirements.txt`, `.env.example`, and documentation | Runtime and setup |

Original raw/backups, other processed data, unneeded model backups, local
`vector_db/`, logs, caches, virtual environments, `.env` files, Streamlit
secrets, and `docs/index.html` are excluded. The HTML page contains a contact
address. The `.env.example` contains configuration names only; supply real
credentials through host secrets.

Before making the repository public, confirm the applicable licenses for the
upstream code and datasets. There is no `LICENSE` file in this workspace, so
do not claim a license until the rightsholder and terms have been verified.

### Render: FastAPI backend

1. Create a **Python web service** from the public repository, using the
   repository root and Python 3.11 runtime.
2. Set **Build Command** to:

   ```bash
   pip install -r requirements.txt && python scripts/ingest_documents.py && python -c 'import os; from pathlib import Path; import chromadb; root=Path.cwd(); pdfs={p.name for p in (root/"knowledge_base"/"documents").glob("*.pdf")}; client=chromadb.PersistentClient(path=str(root/"vector_db")); collection=client.get_collection(name=os.getenv("CHROMA_COLLECTION","agriculture_knowledge")); records=collection.get(include=["metadatas"]).get("metadatas") or []; sources={str(item["source"]) for item in records if item and item.get("source")}; count=collection.count(); assert len(pdfs)==6 and sources==pdfs and count==35, f"RAG index check failed: {len(sources)}/{len(pdfs)} PDFs, {count} chunks"; print(f"Verified {count} chunks from {len(sources)} PDFs")'
   ```

   The ingestion script updates embeddings for existing chunks without
   changing their IDs, text, or metadata. If `vector_db/` is empty, it builds
   the index from the six PDFs. The final check opens that generated collection
   from the same project-root path used by FastAPI and fails unless all six PDF
   sources and the expected 35 chunks are present. Ingestion is not automatic
   at API startup.
3. Set **Start Command** to:

   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port $PORT
   ```

4. Set the health check path to `/api/v1/health` and configure environment variables in Render:

   | Name | Value |
   |------|-------|
   | `DATASET_MODE` | `review` |
   | `LLM_API_KEY` | Your Groq key; add only in Render's secret environment settings |
   | `LLM_BASE_URL` | `https://api.groq.com/openai/v1` |
   | `LLM_MODEL` | `openai/gpt-oss-20b` |
   | `LLM_TIMEOUT_SECONDS` | `30` |
   | `GEMINI_API_KEY` | Gemini Developer API key; add only in Render's secret environment settings |
   | `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` |
   | `GEMINI_EMBEDDING_DIMENSIONS` | `384` |
   | `CHROMA_COLLECTION` | `agriculture_knowledge` |

Render makes configured environment variables available at build time and
runtime. `GEMINI_API_KEY` is required in both environments because the build
script regenerates embeddings for an existing index or creates them from the
PDFs on a clean build. Existing records keep their IDs, text, and metadata;
only their embeddings are updated. The 384-dimensional Gemini vectors match
the existing Chroma collection dimension, and runtime queries use the same
model and dimension configuration. The API fails clearly at startup if
`GEMINI_API_KEY` is missing. RAG no longer loads Sentence Transformers or
PyTorch.

Render's default Hobby build pipeline provides 2 CPUs and 8 GB RAM, so building
this small corpus is reasonable ([pipeline specs](https://render.com/docs/build-pipeline#pipeline-tiers)).
The Free web-service runtime is only 512 MB RAM and 0.1 CPU
([Free-service limits](https://render.com/docs/free#free-web-services));
loading PyTorch and the embedding model for a RAG question may be slow or
exceed its memory. Verify a real chat request after deployment. Free services
have ephemeral filesystems, so rebuild the index on every deploy; do not rely
on runtime modifications surviving restarts or spin-downs.

### Streamlit Community Cloud: dashboard

1. Create an app from the public repository and set **Main file path** to
   `dashboard/app.py`.
2. Use Python 3.11 and the repository-root `requirements.txt`.
3. In the app's **Secrets** settings, add:

   ```toml
   DATASET_MODE = "review"
   RAG_API_URL = "https://<your-render-service>.onrender.com"
   RAG_API_TIMEOUT_SECONDS = "120"
   ```

   The dashboard calls the Render API. Keep `LLM_API_KEY` on the backend; do
   not put it in the dashboard or repository.

### Public-service limitations

The current API has no authentication or rate limiting, and its document
ingestion endpoint is not protected. CORS is permissive. A public deployment
can therefore be abused or consume your Groq quota; restrict access and add
appropriate protections before treating it as a public service. Free hosting
also has resource, sleep, and quota limits that can affect response times.

The largest required file is the district review CSV at about 14.2 MiB. No
required file exceeds GitHub's 25 MiB browser-upload limit, 50 MiB warning
threshold, or 100 MiB hard file-size limit. See
[GitHub's large-file limits](https://docs.github.com/articles/what-is-the-size-limit-for-a-repository).

---

## 🔌 API Documentation

Base URL: `http://localhost:8000`

### 📋 All Endpoints

| Method | Endpoint | Description |
|:------:|----------|-------------|
| `GET` | `/` | Redirect to Swagger UI |
| `GET` | `/docs` | 📖 Interactive API documentation |
| `GET` | `/api/v1/health` | ✅ System health check |
| `GET` | `/api/v1/model/info` | 📊 Full model metadata |
| `GET` | `/api/v1/model/metrics` | 📈 Evaluation metrics |
| `GET` | `/api/v1/crops` | 🌾 List supported crops |
| `GET` | `/api/v1/states` | 🗺️ List supported states |
| `GET` | `/api/v1/seasons` | 🗓️ List supported seasons |
| `GET` | `/api/v1/weather?state=X&year=Y` | 🌡️ Historical weather (NASA POWER) |
| `GET` | `/api/v1/forecast?state=X&season=Y` | 🔮 Seasonal forecast (Open-Meteo) |
| `GET` | `/api/v1/irrigation?state=X` | 💧 Irrigation coverage % |
| `GET` | `/api/v1/fertilizer?state=X` | 🧪 NPK consumption kg/ha |
| `GET` | `/api/v1/fertilizer/all` | 🧪 NPK for all states |
| `GET` | `/api/v1/risk?state=X` | ⚠️ Weather risk assessment |
| `GET` | `/api/v1/risk/all` | ⚠️ Risk for all states |
| `POST` | `/api/v1/predict?forecast=true\|false` | 🎯 Yield prediction |
| `GET` | `/api/v1/rag/health` | 📚 RAG knowledge-base health |
| `POST` | `/api/v1/rag/ingest` | 📚 Ingest PDFs from the knowledge folder |
| `POST` | `/api/v1/rag/chat` | 💬 Grounded agricultural assistant |

### 💻 Example: Predict Yield (Historical Weather)

<details>
<summary><b>Click to view example</b></summary>

**Request:**
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "crop": "RICE",
    "state": "Punjab",
    "season": "KHARIF",
    "crop_year": 2014,
    "area": 500
  }'
```

**Response:**
```json
{
  "predicted_yield": 39.21,
  "crop": "RICE",
  "state": "Punjab",
  "season": "KHARIF",
  "crop_year": 2014,
  "area": 500.0,
  "weather_source": "historical",
  "irrigation_pct": 98.0,
  "irrigation_source": "state-avg",
  "npk_consumption": 214.0,
  "npk_source": "state-avg",
  "model_version": "3.2.0",
  "unit": "Quintal/Hectare"
}
```

</details>

### 💻 Example: Predict with Forecast + Farmer Overrides

<details>
<summary><b>Click to view example</b></summary>

**Request:**
```bash
curl -X POST "http://localhost:8000/api/v1/predict?forecast=true" \
  -H "Content-Type: application/json" \
  -d '{
    "crop": "RICE",
    "state": "Punjab",
    "season": "KHARIF",
    "crop_year": 2014,
    "area": 2.5,
    "irrigation_pct": 80,
    "npk_kg_per_ha": 200
  }'
```

**Response:**
```json
{
  "predicted_yield": 38.74,
  "weather_source": "forecast",
  "irrigation_pct": 80.0,
  "irrigation_source": "user",
  "npk_consumption": 200.0,
  "npk_source": "user",
  "forecast_confidence": "high",
  "forecast_spread": {
    "mean_temperature": 4.61,
    "total_precipitation": 29.7,
    "mean_relative_humidity": 17.8,
    "mean_solar_radiation": 19.07
  },
  "historical_yield": 39.21,
  "yield_delta": -0.47,
  "model_version": "3.2.0"
}
```

</details>

### 💻 Example: Get Seasonal Forecast

<details>
<summary><b>Click to view example</b></summary>

**Request:**
```bash
curl "http://localhost:8000/api/v1/forecast?state=Punjab&season=KHARIF"
```

**Response:**
```json
{
  "state": "Punjab",
  "season": "KHARIF",
  "weather": {
    "mean_temperature": 26.88,
    "total_precipitation": 1660.7,
    "mean_relative_humidity": 77.0,
    "mean_solar_radiation": 17.63
  },
  "forecast_spread": {
    "mean_temperature": 4.61,
    "total_precipitation": 29.7,
    "mean_relative_humidity": 17.8,
    "mean_solar_radiation": 19.07
  },
  "forecast_confidence": "high",
  "coverage_pct": 51.1,
  "forecast_horizon_days": 45,
  "historical_delta": {
    "mean_temperature": 2.47,
    "total_precipitation": 744.96,
    "mean_relative_humidity": 21.81,
    "mean_solar_radiation": 0.91
  },
  "source": "Open-Meteo Seasonal Forecast (ECMWF SEAS5)",
  "attribution": "Weather data by Open-Meteo.com"
}
```

</details>

---

## 🖥️ Dashboard

<div align="center">

### 📱 Four Interactive Tabs

</div>

<table>
<tr>
<td width="50%">

### 1️⃣ Prediction Tab
- Weather source toggle: **Historical** or **Forecast**
- Crop / State / Season / Year selectors
- Farm area input (hectares)
- ✨ **Optional farmer overrides** for irrigation & NPK
- Color-coded gauge with dynamic scaling per crop
- Climate context with confidence intervals
- Weather risk assessment (ICAR thresholds)
- Input summary table with source attribution

![Prediction Tab](docs/screenshots/tab1_prediction.jpg)

</td>
<td width="50%">

### 2️⃣ SHAP Explainability Tab
- **Waterfall plot** — per-feature contribution
- **Feature importance** — ranked bar chart
- Prediction breakdown: baseline + SHAP = final
- Raw SHAP values table with direction labels

![SHAP Tab](docs/screenshots/tab2_shap.jpg)

</td>
</tr>
<tr>
<td width="50%">

### 3️⃣ Data Insights Tab
- Average yield by crop (bar chart)
- Top states by average yield
- Yield trend over years
- Yield distribution histogram
- Weather vs yield scatter plots
- Irrigation coverage by state
- NPK consumption by state
- **Weather risk alerts across all 33 states**
- Feature correlation heatmap

![Data Insights](docs/screenshots/tab3_insights.jpg)

</td>
<td width="50%">

### 4️⃣ Model Info Tab
- RMSE, R², MAE, MAPE metrics
- Per-crop metrics for the eight supported crops
- **Predicted vs Actual scatter** (residual-colored)
- Residual distribution histogram
- Data sources table with licenses
- Feature schema with attribution
- Model file inventory
- Model configuration JSON

![Model Info](docs/screenshots/tab4_model.jpg)

</td>
</tr>
</table>

---

## 📚 Data Sources and Attribution

| Source | Data Provided | License | Attribution |
|--------|--------------|---------|-------------|
| [Kaggle — Crop Production in India](https://www.kaggle.com/datasets/abhinand05/crop-production-in-india) | District-level crop production (50K rows) | Verify current dataset-page terms before redistribution | See source page |
| [NASA POWER Agroclimatology](https://power.larc.nasa.gov/) | Historical weather (temp, rainfall, humidity, solar) | Public Domain | None required |
| [Open-Meteo Seasonal Forecast](https://open-meteo.com/) | Next-season ensemble forecast (ECMWF SEAS5) | **CC-BY 4.0** | **"Weather data by Open-Meteo.com"** ✅ |
| Agriculture Census 2015-16 | State-level irrigation coverage % | Govt of India | None required |
| Dept. of Fertilizers, MoCF | NPK consumption per hectare by state | Govt of India | None required |
| ICAR | Crop-specific risk thresholds | Govt of India | None required |

> 🎯 **Forecast data by [Open-Meteo.com](https://open-meteo.com/) — CC-BY 4.0**

---

## Model and Data Notes

The current model artifact and its evaluation results are described in
`models/model_metadata.json`. The temporary review-year labels are only for a
demonstration; they do not represent a verified update to historical
agricultural observations. See the [review-data note](docs/TEMPORARY_REVIEW_DATASET.md).

---

## 💡 What I Learned

> 🧠 Real lessons from building this project — great interview material.

- 🛰️ Weather sources such as NASA POWER and Open-Meteo can provide useful agricultural context
- ⚖️ **Stratified splits by crop** help preserve crop representation in model evaluation
- 🔌 Public API quotas and free hosting limits should be considered when deploying a demo
- 🔍 SHAP explainability is non-negotiable for agricultural ML — farmers and stakeholders must understand **why** a prediction was made
- 👨‍🌾 Adding **user overrides** transforms an "analyst tool" into a "farmer tool"
- 🔧 Native XGBoost format (JSON/UBJSON) resolves SHAP `base_score` compatibility issues that pickle-based serialization does not handle

---

## 🗺️ Roadmap

- [ ] 📍 District-level predictions (currently state-level)
- [ ] 🌱 Soil health integration (N, P, K, pH from Soil Health Card data)
- [ ] 🛰️ Satellite NDVI via Google Earth Engine
- [ ] 💧 Groundwater levels from CGWB (Central Ground Water Board)
- [ ] 🔄 Multi-crop rotation planning
- [ ] 🌐 Bengali / Hindi localization for dashboard
- [ ] 📱 Mobile-optimized dashboard layout
- [ ] 🤖 Telegram bot for SMS-based predictions (farmer accessibility)

**Contributions welcome!** Open an issue to discuss.

---

## 🔧 Troubleshooting

<details>
<summary><b><code>STACK_GLOBAL requires str</code> when loading preprocessor</b></summary>

The preprocessor was saved with `joblib.dump()` but loaded with `pickle.load()`. Use `joblib.load()` instead. All code paths have been updated in `src/utils/common.py`.

</details>

<details>
<summary><b><code>ValueError: could not convert string to float: '[93.89897]'</code></b></summary>

XGBoost ≥ 2.1 stores `base_score` as a JSON array string. The dashboard's `_fix_xgb_base_score()` function detects and fixes this at load time.

</details>

<details>
<summary><b><code>ModuleNotFoundError: No module named 'api'</code></b></summary>

Use `python -m uvicorn api.main:app` (with `-m` flag) instead of bare `uvicorn api.main:app`.

</details>

<details>
<summary><b>Dashboard shows "Setup required"</b></summary>

Run `python scripts/build_preprocessor.py` to generate `feature_schema.json`. Then clear Streamlit cache: `streamlit cache clear`.

</details>

<details>
<summary><b><code>Found unknown categories in columns during transform</code></b></summary>

The preprocessor's `OneHotEncoder(handle_unknown="ignore")` handles unseen categories as zero vectors. This warning is safe to ignore.

</details>

<details>
<summary><b>NASA POWER API returns empty data</b></summary>

NASA POWER has a 7-day processing lag. If today is Aug 5, requesting Aug 4 will fail. The default rolling window uses `end_date = today - 7 days` to account for this.

</details>

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

After publishing, use the repository's own issue tracker for feature requests and bug reports.

---

## 📜 License and Attribution

This workspace does not contain a `LICENSE` file, so no license is asserted here.
Confirm the upstream code and dataset terms before redistribution, then add the
appropriate license with permission from the relevant rightsholders.

---

## 👤 Author

**Nilay Naha** — [@AmiNilay](https://github.com/AmiNilay)

Project Link: [https://github.com/AmiNilay/Crop-Yield-Prediction-System](https://github.com/AmiNilay/Crop-Yield-Prediction-System)

---

## 🙏 Acknowledgments

- 🛰️ [NASA POWER](https://power.larc.nasa.gov/) for free agroclimatology data
- 🌤️ [Open-Meteo](https://open-meteo.com/) for free seasonal forecast API
- 📊 [Kaggle - Abhinand](https://www.kaggle.com/abhinand05) for the crop production dataset
- 🏛️ Ministry of Agriculture, Government of India for open agricultural data
- 🧠 [SHAP](https://github.com/shap/shap) team for explainability tools

---

<div align="center">

### ⭐ If this project helped you, please give it a star!

**Made with 🌾 for Indian farmers**

[![GitHub stars](https://img.shields.io/github/stars/AmiNilay/Crop-Yield-Prediction-System?style=social)](https://github.com/AmiNilay/Crop-Yield-Prediction-System/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/AmiNilay/Crop-Yield-Prediction-System?style=social)](https://github.com/AmiNilay/Crop-Yield-Prediction-System/network/members)

</div>
