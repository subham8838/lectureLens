# lectureLens

**Your personal AI study companion — helping you understand concepts, solve doubts, create personalized learning paths, and learn smarter, one step at a time.**

lectureLens is Sujal's Study Helper Agent. Ask questions in Hinglish or English from your own PDF notes or from a YouTube DSA lecture playlist, get a Hinglish summary, take a quiz, revise with flashcards, and follow a learning path built from your real quiz results.

Made by Sujal.

## What it does

1. **PDF Notes** — upload a PDF of your notes, get a Hinglish summary (8–12 simple points), and ask any question answered ONLY from that PDF. Citations show file + page. If the notes don't cover it, it says "Ye topic tumhare notes me cover nahi hua."
2. **YouTube Ask** — ask from a DSA lecture playlist. The answer comes with timestamps, and the video plays **in the same page** — click a timestamp and the embedded player jumps to that exact second. Source: Padho with Pratyush — DSA Playlist on YouTube (Coder Army / Rohit Negi). That playlist is the *source* of the lectures; the app itself is lectureLens.
3. **Quiz** — MCQs in Hinglish from a PDF, with a score. Below 60% sets a revise reminder for tomorrow.
4. **Flashcards** — 10 flashcards from a PDF, one card at a time, Flip to see the answer.
5. **Learning Path + Weak Topics** — built from your actual quiz answers: the questions you got wrong become your weak topics, with a simple 7-day plan (weakest first, revision, quiz again).
6. **Reminders** — uploading a PDF creates revision reminders for +1, +3 and +7 days.
7. **Home dashboard** — PDFs uploaded, questions asked, last/best quiz score, reminders due today.

## One-click run (Windows)

1. **Unzip correctly.** Extract the zip. If you see `study-helper-agent` inside `study-helper-agent`, open the **inner** folder — the one that contains `streamlit_app.py`. Open ONLY that folder in VS Code.
2. **First time only, one virtual env.** In the VS Code terminal (`Ctrl + \``), in that inner folder:
   ```bash
   uv venv --python 3.11
   uv sync
   ```
   This makes ONE `.venv` folder. Never edit anything inside `.venv`.
3. **Create `.env` — there is NO `.env.example` file anymore, on purpose.** It confused things before (the key was put in the example file, which the backend never reads). Create a new file in the project folder named **exactly `.env`** (not `.env.txt`) with ONE line, no spaces, no quotes:
   ```
   GROQ_API_KEY=your_full_key_here
   ```
   Get a free key at https://console.groq.com/keys — it is shown only once, copy it straight away. The masked key on the Groq website is NOT the full key. Never share the full key in chat.
   (QDRANT_URL / QDRANT_API_KEY are optional — without them the index lives in a local folder `~/.ytrag/qdrant`.)
4. **Double-click `run.bat`.** That is the whole run step: it starts the backend, starts Streamlit, and opens http://localhost:8501 in your browser. No two terminals needed.
   On macOS/Linux, run `./run.sh` instead.
   If you prefer two terminals: Terminal 1 `uv run ytrag serve`, Terminal 2 `uv run streamlit run streamlit_app.py --server.fileWatcherType none`.
5. **Test in this order.** Home → PDF Notes → upload a small PDF → Get Hinglish summary → Ask `stack kya hota hai?` → YouTube Ask → Quiz → Flashcards → Learning Path → Reminders.

## If you see "LLM is disabled"

The backend started with no Groq / Gemini key, so it cannot answer (search still works). Fix: stop everything, put the full key in `.env` as above, check with `uv run ytrag preflight` (it should say `GROQ_API_KEY set — pass`), then double-click `run.bat` again.

## How it works (for the interview / viva)

- **RAG, grounded:** questions are embedded, the closest chunks are retrieved from Qdrant, and the LLM answers ONLY from those chunks, with citations. No hits → refusal, never a guessed answer.
- **Hinglish fix:** the embedding model is English-only, so `stack kya hota hai` used to fail while `What is a stack?` worked. `ytrag/index.py` now strips Hinglish filler words (`kya, hota, hai, batao, samjhao, ka, ki, ke`…) before embedding, so both questions search for the same topic word. `ask_pdf` also retries with a looser distance limit if the first search finds nothing.
- **Split processes:** Streamlit is a light HTTP client only — it never imports `ytrag`, `sentence-transformers`, `torch` or `transformers`. That is the fix for the old `torchvision` tracebacks. The FastAPI backend (`api/main.py`, API only at http://127.0.0.1:8000, `GET /` returns JSON) loads the embedding model and talks to the LLM. `torchvision` is deliberately NOT a dependency.
- **Stack:** Python, FastAPI, Streamlit, Qdrant (local), `all-MiniLM-L6-v2` embeddings, Groq `openai/gpt-oss-120b`, `pypdf` for PDF text, spaced-revision reminders in `~/.ytrag/reminders.json`.

## API (backend, http://127.0.0.1:8000)

`GET /` (JSON only), `/health`, `/meta`, `/stats`, `POST /search`, `POST /ask`, `POST /pdf/upload`, `POST /pdf/ask`, `POST /pdf/summarize`, `POST /pdf/quiz`, `POST /pdf/flashcards`, `GET /reminders`, `POST /reminders/{id}/done`.

CLI equivalents: `uv run ytrag ingest-pdf --file "DSA-Notes.pdf"`, `summarize-pdf`, `ask-pdf`, `quiz-pdf`, `remind`, `remind-done <id>`.

## Files

- `streamlit_app.py` — the whole lectureLens UI (dark, single app, no backend status panel)
- `api/main.py` — FastAPI backend, API only
- `ytrag/pdf.py`, `ytrag/reminder.py`, `ytrag/answer.py`, `ytrag/index.py` — PDF chunking, reminders, grounded answers, Hinglish search fix
- `run.bat` / `run.sh` — one-click run
- `.streamlit/config.toml` — `fileWatcherType = "none"` + dark theme

No real API keys are stored in this repo. `.env` is ignored by `.gitignore` — keep your own `.env` file when you copy this folder to a new PC.
