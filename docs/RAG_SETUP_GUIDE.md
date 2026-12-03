# RAG setup guide

This guide adds the local agricultural document assistant without replacing the
existing XGBoost prediction or weather-risk pipeline.

## 1. Install prerequisites

Install Python 3.11, Git, and VS Code. From PowerShell, verify:

```powershell
python --version
git --version
```

Python 3.10+ is supported; Python 3.11 matches `runtime.txt`.

## 2. Clone and enter the repository

```powershell
git clone https://github.com/AmiNilay/Crop-Yield-Prediction-System.git
Set-Location .\Crop-Yield-Prediction-System
```

Run all commands below from the repository root.

## 3. Create and activate a virtual environment

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\activate
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser
RemoteSigned` once, then activate again.

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Embeddings are generated through Google's Gemini Embedding 2 API; no local
Sentence Transformers model download is required.

## 5. Configure environment variables

```powershell
Copy-Item .env.example .env
 notepad .env
```

Set `GEMINI_API_KEY` for the Gemini Developer API (FastAPI startup requires
it) and set `LLM_API_KEY`,
`LLM_BASE_URL`, and `LLM_MODEL` for the Groq-compatible generation endpoint.
`GEMINI_EMBEDDING_MODEL` and `GEMINI_EMBEDDING_DIMENSIONS` configure both
document and query embeddings; `CHROMA_COLLECTION` names the persistent
collection. Never commit `.env`.

## 6. Prepare the existing dataset and model

The repository includes model metadata and inference artifacts. If they are
missing, place the project dataset at `data\raw\crop_production_india.csv` and
run:

```powershell
python -m src.pipeline.train_pipeline
python scripts\rebuild_schema.py
```

Successful execution creates the preprocessor and native XGBoost model files
under `models`. Do not retrain solely to enable RAG.

## 7. Start FastAPI

```powershell
python -m api
```

The project launcher intentionally runs without auto-reload so model state is
shared consistently between startup and requests. Restart the command after
changing `.env` or model files.

Open [http://localhost:8000/docs](http://localhost:8000/docs). The existing
prediction, weather, forecast, and risk endpoints remain available.

## 8. Add PDFs

Copy trusted agricultural PDFs into `knowledge_base\documents`. Only PDF files
are ingested. Keep private documents out of Git.

## 9. Ingest documents

```powershell
python scripts\ingest_documents.py
```

Set `GEMINI_API_KEY` before running the command. Existing chunks have only
their embeddings regenerated; their IDs, text, and metadata are preserved.
When the collection is empty, the PDFs are ingested using the same Gemini
model and dimension settings used for chat queries.

## 10. Verify ChromaDB

```powershell
Invoke-RestMethod http://localhost:8000/api/v1/rag/health
```

The response should contain `status: healthy` and a positive `chunks` count.

## 11. Start the dashboard

In a second terminal from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run dashboard\app.py
```

Open the displayed local URL, normally
[http://localhost:8501](http://localhost:8501).

## 12. Test the application

1. Use the existing **Prediction** tab and verify a yield appears.
2. Review the existing climate-risk assessment without changing its thresholds.
3. Open **AI Agricultural Assistant** and ask a question.
4. Ask a follow-up after generating a prediction; the verified prediction value
   is passed as context, while the LLM is instructed not to recalculate it.
5. Confirm source filenames and page numbers appear below the answer.

The API equivalent is:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/rag/chat `
  -ContentType "application/json" `
  -Body '{"question":"How does rainfall affect rice production?","top_k":4}'
```

## Troubleshooting

- **`LLM_API_KEY is not configured`**: check `.env`, restart FastAPI or
  Streamlit, and confirm the variable name exactly.
- **No PDFs found**: place `.pdf` files directly in
  `knowledge_base\documents`, then rerun ingestion.
- **PDF has no extracted text**: use a text-based PDF or OCR it first; scanned
  image-only PDFs may produce no chunks.
- **ChromaDB initialization failure**: remove only the project-local
  `vector_db` contents and rerun ingestion after confirming file permissions.
- **Model not loaded**: restore the existing files under `models` or follow the
  training commands above.
- **LLM timeout or invalid credentials**: verify provider URL/model and
  `LLM_TIMEOUT_SECONDS`; the ML prediction does not depend on the LLM.

Linux/macOS use `python3`, `source .venv/bin/activate`, and forward slashes in
the equivalent commands.
