"""FastAPI backend for lectureLens.

This is the HEAVY process: it loads the embedding model and talks to the
LLM (Groq / Gemini). The Streamlit frontend is a light client that only
talks to this API over HTTP — it never imports ytrag, torch or transformers.

Run it with run.bat (one click), or in its own terminal:
    uv run ytrag serve        # http://127.0.0.1:8000 (API only, no web UI)
"""

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from groq import APIStatusError, RateLimitError
from pydantic import BaseModel, Field

from ytrag import config
from ytrag.answer import answer as answer_question
from ytrag.answer import ask_pdf as ask_pdf_question
from ytrag.answer import flashcards_pdf as make_pdf_flashcards
from ytrag.answer import quiz_pdf as make_pdf_quiz
from ytrag.answer import search_only
from ytrag.answer import summarize_pdf as summarize_pdf_notes
from ytrag.index import stats as index_stats
from ytrag.index import upsert_chunks
from ytrag.pdf import chunk_pdf
from ytrag.reminder import add_reminders_for_pdf, add_revise_tomorrow, list_reminders, mark_done

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = PROJECT_ROOT / "uploads"

LLM_DISABLED_MSG = (
    "LLM is disabled — add GROQ_API_KEY or GEMINI_API_KEY to your .env file "
    "in the project folder, then restart the backend (uv run ytrag serve)."
)


def _require_llm() -> None:
    """Fail fast with a clear 503 when no LLM key is configured.

    Without this, _chat() raises a bare RuntimeError that used to surface
    in the UI as "Explanations are disabled (YTRAG_LLM_BACKEND=none)".
    """
    if config.LLM_BACKEND.lower() == "none":
        raise HTTPException(status_code=503, detail=LLM_DISABLED_MSG)


def _llm_error(exc: RuntimeError) -> HTTPException:
    if config.LLM_BACKEND.lower() == "none":
        return HTTPException(status_code=503, detail=LLM_DISABLED_MSG)
    return HTTPException(status_code=503, detail=str(exc))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the embedding model before accepting traffic.

    Without this the model loads lazily on the first question, so the first
    student to use it waits ~14 seconds staring at a spinner while every
    subsequent search takes one. Better to spend that time at startup, in the
    terminal, where a wait is expected and explained.
    """
    from ytrag.embed import get_embedder

    print("Loading embedding model (first run downloads it)...", flush=True)
    embedder = get_embedder()
    print(f"Ready: {embedder.name} ({embedder.dim}-dim)", flush=True)
    yield


app = FastAPI(title="lectureLens", version="0.3.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)


class PdfAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_CHARS)
    file: str | None = Field(default=None, description="PDF file name, e.g. DSA-Notes.pdf")
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)


class PdfFileRequest(BaseModel):
    file: str = Field(..., min_length=1, description="PDF file name, e.g. DSA-Notes.pdf")


class PdfFlashcardsRequest(BaseModel):
    file: str = Field(..., min_length=1, description="PDF file name, e.g. DSA-Notes.pdf")
    n: int = Field(default=10, ge=1, le=20)


class PdfQuizRequest(BaseModel):
    file: str = Field(..., min_length=1, description="PDF file name, e.g. DSA-Notes.pdf")
    n: int = Field(default=5, ge=1, le=20)
    # Optional: the student's score (0-100) after taking the quiz. If it is
    # below 60, a revise reminder is created for tomorrow.
    score_percent: float | None = Field(default=None, ge=0, le=100)


# A dict of deques is enough for one process on a free tier. Behind more than
# one worker this becomes per-worker, so move it to Redis before it matters.
_HITS: dict[str, deque] = defaultdict(deque)


def _rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = _HITS[client]

    while window and now - window[0] > config.RATE_LIMIT_WINDOW_SECONDS:
        window.popleft()

    if len(window) >= config.RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail=f"Slow down — max {config.RATE_LIMIT_REQUESTS} questions per "
            f"{config.RATE_LIMIT_WINDOW_SECONDS}s.",
        )
    window.append(now)


@app.get("/health")
def health():
    # Booleans only — NEVER return a key value here.
    return {
        "status": "ok",
        "model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
        "llm_backend": config.LLM_BACKEND,
        "llm_configured": bool(config.GROQ_API_KEY or config.GEMINI_API_KEY),
        "groq_configured": bool(config.GROQ_API_KEY),
        "gemini_configured": bool(config.GEMINI_API_KEY),
    }


@app.get("/stats")
def stats():
    info = index_stats()
    info.pop("videos", None)
    return info


@app.post("/search")
def search(payload: AskRequest, request: Request):
    """The main endpoint. No LLM, so no quota, no latency, no hallucination.

    Rate limiting is deliberately not applied here — this costs nothing beyond
    one embedding and one vector query, so there is no reason to ration it.
    """
    return search_only(payload.question, top_k=payload.top_k)


@app.post("/ask")
def ask(payload: AskRequest, request: Request):
    _rate_limit(request)
    _require_llm()
    try:
        return answer_question(payload.question, top_k=payload.top_k)
    except RateLimitError as exc:
        # The LLM provider's own quota, not ours. Surfacing this as a 500 tells
        # the student nothing; they need to know it is temporary and whose
        # limit it is.
        raise HTTPException(
            status_code=429,
            detail="The language model's usage quota is exhausted. "
            "This is a provider limit, not a problem with your question — try again later.",
        )
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Language model error: {exc.status_code}")
    except RuntimeError as exc:
        raise _llm_error(exc)


# ------------------------------------------------------------------
# PDF notes (lectureLens — PDF Notes) + reminders
# ------------------------------------------------------------------
@app.post("/pdf/upload")
def pdf_upload(file: UploadFile = File(...), subject: str = Form("")):
    """Upload a PDF of notes: save it, extract, chunk and index it.

    Returns {"file_name", "chunks", "pages", "reminders": [...]}.
    400 if the file is not a PDF or has no extractable text (scanned PDF).
    This needs embeddings, not the LLM, so it works even with no LLM key.
    """
    file_name = Path(file.filename or "").name
    if not file_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = UPLOADS_DIR / file_name
    save_path.write_bytes(file.file.read())
    try:
        chunks = chunk_pdf(save_path, subject=subject or "")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read this PDF: {exc}")
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No extractable text in this PDF — is it a scanned PDF?",
        )
    count = upsert_chunks(chunks)
    pages = len({c.page_no for c in chunks})
    reminders = add_reminders_for_pdf(file_name)
    return {"file_name": file_name, "chunks": count, "pages": pages, "reminders": reminders}


@app.post("/pdf/ask")
def pdf_ask(payload: PdfAskRequest, request: Request):
    """Ask a question answered ONLY from PDF notes (Hinglish-friendly)."""
    _rate_limit(request)
    _require_llm()
    try:
        return ask_pdf_question(payload.question, file_name=payload.file, top_k=payload.top_k)
    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="The language model's usage quota is exhausted. "
            "This is a provider limit, not a problem with your question — try again later.",
        )
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Language model error: {exc.status_code}")
    except RuntimeError as exc:
        raise _llm_error(exc)


@app.post("/pdf/summarize")
def pdf_summarize(payload: PdfFileRequest, request: Request):
    """Hinglish summary of one indexed PDF."""
    _rate_limit(request)
    _require_llm()
    try:
        return summarize_pdf_notes(payload.file)
    except RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="The language model's usage quota is exhausted. Try again later.",
        )
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Language model error: {exc.status_code}")
    except RuntimeError as exc:
        raise _llm_error(exc)


@app.post("/pdf/quiz")
def pdf_quiz(payload: PdfQuizRequest, request: Request):
    """Make MCQs from one PDF. Send score_percent after taking the quiz;
    a score below 60% creates a revise reminder for tomorrow."""
    _rate_limit(request)
    _require_llm()
    try:
        result = make_pdf_quiz(payload.file, n=payload.n)
    except RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="The language model's usage quota is exhausted. Try again later.",
        )
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Language model error: {exc.status_code}")
    except RuntimeError as exc:
        raise _llm_error(exc)
    if payload.score_percent is not None and payload.score_percent < 60:
        reminder = add_revise_tomorrow(payload.file)
        result["reminder_created"] = reminder is not None
    return result


@app.post("/pdf/flashcards")
def pdf_flashcards(payload: PdfFlashcardsRequest, request: Request):
    """Make flashcards from one PDF — question on the front, answer on the back."""
    _rate_limit(request)
    _require_llm()
    try:
        return make_pdf_flashcards(payload.file, n=payload.n)
    except RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="The language model's usage quota is exhausted. Try again later.",
        )
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Language model error: {exc.status_code}")
    except RuntimeError as exc:
        raise _llm_error(exc)


@app.get("/reminders")
def reminders():
    """Due + upcoming revision reminders, soonest first."""
    return {"reminders": list_reminders(due_only=False)}


@app.post("/reminders/{reminder_id}/done")
def reminder_done(reminder_id: str):
    """Mark a reminder done. Accepts a full id or a prefix, like the CLI."""
    items = list_reminders(due_only=False)
    match = None
    for r in items:
        if r["id"] == reminder_id or r["id"].startswith(reminder_id):
            match = r
            break
    if match is None or not mark_done(match["id"]):
        raise HTTPException(status_code=404, detail=f"No reminder found with ID {reminder_id}")
    return {"ok": True, "id": match["id"], "title": match["title"]}


@app.get("/meta")
def meta():
    from ytrag.transcribe import cached_video_ids, load_transcript

    ids = cached_video_ids()
    seconds = 0.0
    for vid in ids:
        data = load_transcript(vid)
        if data and data.get("segments"):
            seconds += data["segments"][-1]["end"]
    return {"lectures": len(ids), "hours": round(seconds / 3600, 1)}


@app.get("/")
def index():
    # API only — no web UI here. The lectureLens app lives in Streamlit.
    return {
        "app": "lectureLens",
        "status": "ok",
        "frontend": "http://localhost:8501",
        "message": "Open lectureLens at http://localhost:8501 — this backend is API only.",
    }
