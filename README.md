# LectureLens – YouTube Lecture RAG

**An AI-powered study assistant that helps students find and understand concepts from YouTube DSA lectures.**

Ask questions in Hinglish or English and get short, context-based answers with clickable citations that jump to the exact explanation in the lecture.

## ✨ Features

- **Hinglish & English Questions:** Ask questions naturally in either language.
- **AI-Powered Answers:** Get concise answers based only on lecture content.
- **Timestamp Citations:** Jump directly to the relevant moment in a YouTube video.
- **Playlist Ingestion:** Process complete YouTube lecture playlists automatically.
- **Speech-to-Text:** Convert lecture audio into searchable transcripts using Faster-Whisper.
- **Smart Chunking:** Split transcripts into time-based chunks while preserving timestamps.
- **Semantic Search:** Find relevant lecture sections using embeddings and Qdrant.
- **Grounded Responses:** Avoid unsupported answers and refuse questions outside the available lecture content.
- **Web Interface:** Ask questions and watch cited explanations using the embedded YouTube player.
- **CLI Tools:** Ingest, search, ask, reindex, evaluate, and manage lecture data.
- **Evaluation:** Test retrieval accuracy and refusal behaviour using a golden dataset.
- **Resumable Processing:** Cached transcripts, retries, and safe re-runs prevent unnecessary processing.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| YouTube Download | yt-dlp |
| Transcription | Faster-Whisper |
| Embeddings | Sentence Transformers, BAAI/bge-m3 |
| Vector Database | Qdrant Cloud |
| LLM | Groq – openai/gpt-oss-120b |
| CLI | Typer, Rich |
| Backend | FastAPI |
| Frontend | HTML, YouTube IFrame API |

## 🚀 Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/subham8838/lectureLens.git
cd lectureLens
```

### 2. Open the project directory

```bash
cd week3/ytscraper
```

### 3. Create the environment and install dependencies

```bash
uv venv --python 3.11
uv sync
```

For Windows CUDA support, install the optional extra:

```bash
uv sync --extra cuda
```

### 4. Configure environment variables

Create or update the repository-root `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key
```

You need a Groq API key and a Qdrant Cloud cluster.

## ▶️ Run the Complete Project

**Step 1 – Check dependencies and connections**

```bash
uv run ytrag preflight --playlist "<PLAYLIST_URL>"
```

**Step 2 – Test transcription language**

```bash
uv run ytrag langtest "https://www.youtube.com/watch?v=<VIDEO_ID>"
```

Choose the language setting that preserves technical terms best.

**Step 3 – Process YouTube lectures**

First test with one video:

```bash
uv run ytrag ingest --playlist "<PLAYLIST_URL>" --limit 1
```

Then process the complete playlist:

```bash
uv run ytrag ingest --playlist "<PLAYLIST_URL>"
```

**Step 4 – Ask questions**

```bash
uv run ytrag ask "memoization aur tabulation mein kya difference hai?"
```

**Step 5 – Search lecture content**

```bash
uv run ytrag search "adjacency list"
```

**Step 6 – Evaluate the system**

```bash
uv run ytrag eval --verbose
```

**Step 7 – Start the web application**

```bash
uv run ytrag serve
```

Open **http://127.0.0.1:8000** in your browser.

## ⚙️ Other Useful Commands

```bash
uv run ytrag stats
uv run ytrag reindex
uv run ytrag reindex --replace
uv run ytrag clean-audio
uv run ytrag export-transcripts
```

- `stats` – View indexed data statistics.
- `reindex` – Rebuild embeddings from cached transcripts.
- `reindex --replace` – Replace the existing index.
- `clean-audio` – Remove downloaded audio files.
- `export-transcripts` – Export cached transcripts for sharing.

## 📝 Important Notes

- Full playlist transcription is the most time-consuming step. A GPU is recommended.
- Processing is resumable. Re-running ingestion skips completed transcripts.
- Transcripts are stored in `~/.ytrag/transcripts/` and can be reused without downloading or transcribing videos again.
- For lightweight local usage with bundled transcripts, you can use `all-MiniLM-L6-v2` instead of the larger default embedding model:

```bash
YTRAG_EMBED_MODEL=all-MiniLM-L6-v2 uv run ytrag reindex
```

- Keep your API keys private. Never commit your `.env` file.

## 👨‍💻 Author

**Made by Subham**

[GitHub – subham8838](https://github.com/subham8838)