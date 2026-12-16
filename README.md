# ExportMate AI – Python FastAPI AI & OCR Microservice

Internal AI and OCR processing microservice for **ExportMate AI**.
Communicates exclusively with the Node.js backend via authenticated `/internal/*` endpoints.

---

## Setup & Local Run

```bash
cd ai-service
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Set INTERNAL_SERVICE_TOKEN (must match Node.js AI_INTERNAL_SERVICE_TOKEN)
uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

---

## Internal Endpoints

- `GET /internal/health` — Service readiness and active OCR/LLM configuration status
- `GET /internal/providers` — Detailed OCR and LLM provider readiness (requires `X-Internal-Service-Token`)
- `POST /internal/process-document` — Downloads authorized document, runs preprocessing, OCR, structured AI extraction, and deterministic validation (requires `X-Internal-Service-Token`)

---

## Running Tests

```bash
pytest -v
```
