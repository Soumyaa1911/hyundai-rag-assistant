# Hyundai Automotive Assistant (RAG)

Live app: https://hyundai-rag-assistant.onrender.com
Test login: (create an account, or add one here)
Note: free hosting may take ~1 minute to wake up and may reset data on restart.

FastAPI + SQLite + BM25 retrieval + Gemini generation, with a single-page responsive UI.

## Architecture
- **Auth**: email/password, bcrypt hashes, JWT (12h). Every `/api/*` route except login/register requires a token.
- **Documents**: PDF upload -> background task extracts text per page (pypdf), splits into ~1000-char overlapping chunks stored in SQLite with page numbers, auto-detects the vehicle model (editable in UI), status `processing -> ready/failed`.
- **Retrieval**: BM25 over chunks. If the question names vehicles (Alcazar, Creta, i20, Aura...), retrieval runs per model so comparisons get balanced evidence; follow-ups inherit models from recent turns.
- **Generation**: Gemini receives only numbered excerpts, with rules to cite `[S#]`, build comparison tables, and say "the uploaded brochures do not specify..." instead of guessing. Sources (document, page, snippet) are shown under every answer.
- Without `GEMINI_API_KEY` the app still runs and returns raw retrieved excerpts.

## Run locally
```
pip install -r requirements.txt
export JWT_SECRET=$(python -c "import secrets;print(secrets.token_hex(32))")
export GEMINI_API_KEY=your-gemini-key
uvicorn app:app --reload
```
Open http://localhost:8000, create an account, upload brochures under **Brochures**, then chat.

## Deploy
Dockerfile included. On Render/Railway/Fly: create a web service from the repo, set `JWT_SECRET` and `GEMINI_API_KEY`, and mount a persistent volume at `/app/data` (SQLite + PDFs live there).

## Known limits / next steps
- Brochure spec tables sometimes extract poorly with pypdf; scanned PDFs need OCR. Swap in embeddings (hybrid search) for better semantic recall.
- Documents are shared by all signed-in users; no rate limiting, email verification or password reset yet.
- Not yet covered by automated tests.
