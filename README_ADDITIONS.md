# LectureLens — Additional Documentation

**Your Personal AI Study Companion**

**Made by Subham**

LectureLens is an AI-powered study assistant that helps students understand complex concepts, solve doubts, and learn more efficiently using their own PDF notes and YouTube DSA lectures.

Ask questions in Hinglish or English, get explanations based on your study material, revise through quizzes and flashcards, and follow a personalized learning path.

---

## Features

### 1. PDF Notes — Ask Questions from Your Notes

- Upload your own PDF notes.
- Generate an 8–12 point Hinglish summary.
- Ask questions directly from uploaded notes.
- Get answers grounded in the PDF content.
- View source citations with PDF filename and page number.
- If the topic is not covered in the notes, LectureLens responds:

  `Ye topic tumhare notes me cover nahi hua.`

### 2. YouTube DSA Playlist — Ask Questions from Lectures

Learn from the **Padho with Pratyush — DSA Playlist (Coder Army / Rohit Negi)**.

- Ask questions about concepts explained in the playlist.
- Get answers based on lecture transcripts.
- Receive source references with video titles and timestamps.
- Jump directly to the relevant explanation using the embedded YouTube player.
- Ask questions in Hinglish or English.

LectureLens processes lecture audio into timestamped transcripts and makes the content searchable using RAG.

### 3. AI Quiz

- Generate multiple-choice questions from uploaded PDF notes.
- Questions are presented in Hinglish.
- Check your answers and track your score.
- If your score is below 60%, a revision reminder is scheduled for the next day.

### 4. AI Flashcards

- Generate 10 flashcards from PDF notes.
- View one flashcard at a time.
- Flip each card to reveal its answer.
- Use flashcards for quick revision.

### 5. Personalized Learning Path

LectureLens uses your actual quiz performance to identify weak topics.

- Incorrect answers help identify topics that need improvement.
- Weak topics are used to create a simple 7-day learning plan.
- Focus your revision on concepts that need more practice.

### 6. Smart Revision Reminders

LectureLens helps you maintain a regular revision schedule.

After uploading a PDF, revision reminders are scheduled for:

- 1 day later
- 3 days later
- 7 days later

You can view pending reminders and mark them as completed.

### 7. Home Dashboard

Track your learning activity from one place.

The dashboard displays:

- Total PDFs uploaded.
- Total questions asked.
- Last quiz score.
- Best quiz score.
- Reminders due today.

---

## How LectureLens Works

LectureLens uses Retrieval-Augmented Generation (RAG) to answer questions from your learning material.

### YouTube Pipeline

1. **Playlist Extraction:** `yt-dlp` fetches video information, including video IDs, titles, and durations.
2. **Audio Download:** `yt-dlp` downloads the best available audio from each video.
3. **Transcription:** `faster-whisper` with the `large-v3` model converts audio into timestamped text.
4. **Chunking:** The transcript is divided into smaller time-based chunks while preserving timestamps.
5. **Embedding Generation:** `sentence-transformers` converts transcript chunks into numerical vectors using the default `all-MiniLM-L6-v2` model.
6. **Vector Storage:** Qdrant stores the embeddings along with transcript text and video metadata.
7. **Retrieval:** When a student asks a question, LectureLens searches Qdrant for relevant lecture chunks.
8. **Answer Generation:** The retrieved context is sent to the configured LLM provider to generate a grounded answer.
9. **Citations:** The answer includes references to the original video and relevant timestamps.

### PDF Pipeline

1. Upload a PDF.
2. Extract text page by page using `pypdf`.
3. Divide the extracted text into smaller chunks while preserving page numbers.
4. Generate embeddings using `all-MiniLM-L6-v2`.
5. Store the vectors and PDF metadata in Qdrant.
6. Retrieve relevant chunks when a student asks a question.
7. Generate an answer using the retrieved context and the configured LLM.
8. Display citations containing the PDF filename and page number.

For more detailed technical information about the internal RAG architecture, models, retrieval, and processing stages, see `RAGPLAN.md`.

---

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI |
| Programming Language | Python |
| YouTube Extraction | yt-dlp |
| Audio Transcription | faster-whisper |
| Transcription Model | Whisper large-v3 |
| Audio Decoding | PyAV |
| PDF Processing | pypdf |
| Embedding Framework | sentence-transformers |
| Default Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | Qdrant |
| LLM Providers | Groq / Gemini |
| Video Playback | YouTube IFrame API |
| Environment Management | uv |

---

## Project Structure

```text
study-helper-agent/
│
├── streamlit_app.py
│
├── api/
│   └── main.py
│
├── ytrag/
│   ├── transcribe.py
│   ├── playlist.py
│   ├── chunk.py
│   ├── embed.py
│   ├── index.py
│   ├── answer.py
│   ├── pdf.py
│   ├── reminder.py
│   └── config.py
│
├── .streamlit/
│   └── config.toml
│
├── run.bat
├── run.sh
├── pyproject.toml
├── uv.lock
├── RAGPLAN.md
└── README_ADDITIONS.md
```

### Important File Responsibilities

| File | Responsibility |
|---|---|
| `streamlit_app.py` | Student-facing application |
| `api/main.py` | FastAPI backend and API endpoints |
| `ytrag/transcribe.py` | YouTube audio transcription |
| `ytrag/playlist.py` | YouTube playlist processing |
| `ytrag/chunk.py` | Transcript chunking |
| `ytrag/embed.py` | Embedding generation |
| `ytrag/index.py` | Qdrant indexing and retrieval |
| `ytrag/answer.py` | LLM answer generation and citations |
| `ytrag/pdf.py` | PDF extraction and study features |
| `ytrag/reminder.py` | Revision reminders |
| `ytrag/config.py` | Application configuration |

---

## Installation and Setup

### Prerequisites

- Windows, macOS, or Linux.
- Python 3.11.
- `uv` package manager.
- Groq API key or a supported Gemini API key.

### Step 1: Extract the Project

Extract the downloaded ZIP file.

Open the inner `study-helper-agent` directory containing:

```text
streamlit_app.py
```

Open this directory in VS Code or your terminal.

### Step 2: Create the Virtual Environment

```bash
uv venv --python 3.11
```

### Step 3: Install Dependencies

```bash
uv sync
```

### Step 4: Configure API Keys

Create a `.env` file in the project root.

Add your Groq API key:

```env
GROQ_API_KEY=your_full_key_here
```

Alternatively, configure a Gemini API key if you want to use Gemini.

Optional Qdrant Cloud configuration:

```env
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key
```

**Note:** Qdrant Cloud configuration is optional. Without it, LectureLens uses local Qdrant storage at:

```text
~/.ytrag/qdrant
```

Never commit your `.env` file or expose your API keys publicly.

### Step 5: Start LectureLens

**Windows:**

Double-click:

```text
run.bat
```

**macOS / Linux:**

```bash
./run.sh
```

The launcher starts the backend and Streamlit frontend and opens the application in your browser.

Open:

```text
http://localhost:8501
```

---

## Backend and Frontend

LectureLens uses two separate application processes.

| Service | Address | Responsibility |
|---|---|---|
| FastAPI Backend | `http://127.0.0.1:8000` | RAG processing and API |
| Streamlit Frontend | `http://localhost:8501` | Student interface |

The Streamlit application acts as a lightweight HTTP client. It does not directly load the heavy RAG dependencies such as PyTorch, Transformers, or Sentence Transformers.

The backend handles embedding generation, retrieval, and LLM communication.

---

## API Endpoints

### General

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Backend health check |
| GET | `/meta` | Application metadata |
| GET | `/stats` | Application statistics |

### RAG and Search

| Method | Endpoint | Description |
|---|---|---|
| POST | `/search` | Search relevant content |
| POST | `/ask` | Ask questions using RAG |

### PDF Features

| Method | Endpoint | Description |
|---|---|---|
| POST | `/pdf/upload` | Upload and process PDF |
| POST | `/pdf/ask` | Ask questions from PDF |
| POST | `/pdf/summarize` | Generate PDF summary |
| POST | `/pdf/quiz` | Generate PDF quiz |
| POST | `/pdf/flashcards` | Generate PDF flashcards |

### Reminders

| Method | Endpoint | Description |
|---|---|---|
| GET | `/reminders` | Get revision reminders |
| POST | `/reminders/{id}/done` | Mark a reminder as completed |

---

## CLI Commands

LectureLens also supports command-line operations.

### Ingest a PDF

```bash
uv run ytrag ingest-pdf --file "DSA-Notes.pdf"
```

### Summarize a PDF

```bash
uv run ytrag summarize-pdf --file "DSA-Notes.pdf"
```

### Ask a Question from a PDF

```bash
uv run ytrag ask-pdf --file "DSA-Notes.pdf"
```

### Generate a PDF Quiz

```bash
uv run ytrag quiz-pdf --file "DSA-Notes.pdf"
```

### Create a Revision Reminder

```bash
uv run ytrag remind
```

### Mark a Reminder as Completed

```bash
uv run ytrag remind-done <id>
```

---

## Troubleshooting

### 1. LLM Is Disabled

If the application displays an LLM-disabled message, check whether a valid Groq or Gemini API key is configured.

Run:

```bash
uv run ytrag preflight
```

### 2. Qdrant Configuration

If `QDRANT_URL` and `QDRANT_API_KEY` are not configured, the application uses local Qdrant storage.

### 3. Application Does Not Start

Check that:

- Python 3.11 is installed.
- Dependencies were installed using `uv sync`.
- The `.env` file contains a valid API key.
- The required ports are available.

### 4. PDF Content Is Missing

The current PDF pipeline extracts embedded text. Scanned or image-only pages are not processed using OCR.

### 5. YouTube Transcription Language

Whisper uses English by default. For lectures containing Hindi and English, test the language configuration with:

```bash
uv run ytrag langtest
```

Choose the appropriate configuration based on transcription quality.

---

## Important Notes

- The default embedding model is `all-MiniLM-L6-v2`.
- `BAAI/bge-m3` is supported as an alternative embedding model, not the default.
- Changing the embedding model requires reindexing existing content.
- Local Qdrant storage is used unless Qdrant Cloud is configured.
- YouTube answers are based on timestamped audio transcripts.
- PDF answers are based on extracted PDF text.
- The current PDF pipeline does not include OCR.
- A valid supported LLM API key is required for AI-generated answers.

---

## Project Information

**Project Name:** LectureLens  
**Project Type:** AI-Powered Study Helper Agent  
**Core Technology:** Retrieval-Augmented Generation (RAG)  
**Made by:** Subham

**GitHub:** https://github.com/subham8838/lectureLens