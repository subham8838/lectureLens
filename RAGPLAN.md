# LectureLens — RAG Architecture & Complete Working Plan

## 1. What is LectureLens RAG?

LectureLens uses Retrieval-Augmented Generation (RAG) to answer student questions using information from YouTube lectures and uploaded PDF notes.

Instead of asking an LLM to answer only from its existing knowledge, LectureLens first searches the student's learning material, retrieves the most relevant sections, and then provides those sections to an LLM to generate an answer.

The system has two main data-ingestion pipelines:

1. **YouTube RAG:** Converts lecture audio into timestamped text, creates embeddings, and stores them in Qdrant.
2. **PDF RAG:** Extracts text from PDF pages, divides it into smaller chunks, creates embeddings, and stores them in the same Qdrant collection.

Both pipelines eventually use a shared retrieval and answer-generation system.

---

# 2. Complete RAG Architecture

```text
                    LECTURELENS
                         |
             +-----------+-----------+
             |                       |
        YOUTUBE INPUT             PDF INPUT
             |                       |
       YouTube URL                PDF Upload
             |                       |
       yt-dlp                     pypdf
             |                       |
      Video Metadata            Text Extraction
             |                       |
      Audio Download             Page-wise Text
             |                       |
      faster-whisper             PDF Chunking
        large-v3                  1000 chars
             |                    150 overlap
      Timestamped                     |
       Transcript                      |
             |                         |
      Time-based Chunking               |
       75 seconds                       |
       15 sec overlap                   |
             |                         |
             +------------+------------+
                          |
                    Text Chunks
                          |
                  SentenceTransformers
                  Embedding Model
                          |
                     Embeddings
                          |
                       Qdrant
                  Vector Database
                          |
                 Student's Question
                          |
                  Query Normalization
                          |
                  Query Embedding
                          |
                 Qdrant Similarity
                      Search
                          |
                 Relevant Top-K Chunks
                          |
                   Distance Filter
                          |
                  Context Construction
                          |
                    LLM (Groq /
                       Gemini)
                          |
                 Grounded Answer
                          |
             YouTube Timestamp / PDF Page
```

---

# 3. YouTube RAG Pipeline — From Video to Knowledge

This is the main ingestion pipeline. It transforms a YouTube lecture into searchable knowledge.

## Step 1: YouTube URL Input

The user or administrator provides a YouTube video or playlist URL.

Example:

```text
https://www.youtube.com/watch?v=VIDEO_ID
```

LectureLens uses `yt-dlp` to communicate with YouTube and retrieve video information.

The application extracts:

- Video ID
- Video title
- Video duration
- Video URL

For playlists, `yt-dlp` lists the videos and their metadata before processing each video individually.

**Technology:** `yt-dlp` Python library.

**Important:** `yt-dlp` is responsible for downloading and extracting media information. It does not perform speech recognition.

## Step 2: Audio Extraction and Download

After identifying the video, LectureLens downloads its best available audio stream.

The audio is stored temporarily:

```text
~/.ytrag/
    audio/
        VIDEO_ID.m4a
```

The current implementation does not use a separate FFmpeg command to convert the audio into WAV.

Instead:

1. `yt-dlp` downloads the original audio stream, usually M4A or WebM.
2. The downloaded audio file is passed directly to faster-whisper.
3. faster-whisper uses its PyAV-based decoding support to read the audio.

This avoids generating large intermediate WAV files.

**Technology:** `yt-dlp` + PyAV audio decoding through faster-whisper.

## Step 3: Speech-to-Text (Transcription)

A downloaded audio file cannot be directly searched by a text-based RAG system.

Therefore, LectureLens converts the spoken lecture into text.

It uses:

**Model:** `faster-whisper` with `large-v3`

**Inference engine:** CTranslate2

The model processes the audio and generates transcript segments.

Each segment contains:

- Start time
- End time
- Recognized text

Example:

```json
[
  {
    "start": 10.5,
    "end": 16.2,
    "text": "Today we will understand dynamic programming."
  },
  {
    "start": 16.2,
    "end": 23.8,
    "text": "Dynamic programming is used to solve overlapping subproblems."
  }
]
```

These timestamps are important because LectureLens must identify not only what the lecturer explained but also where it was explained.

### How transcription is optimized

The current implementation includes:

- Batched inference with a default batch size of 8.
- Voice Activity Detection (VAD) to filter silent regions.
- Beam search with a default beam size of 5.
- Automatic device selection between CUDA and CPU.
- CPU `int8` fallback if CUDA inference fails.

The language is configurable through `YTRAG_WHISPER_LANG`.

The default is `en`, but the language should be tested against the actual Hinglish lecture content before indexing a full playlist.

**Output:** Timestamped transcript segments.

## Step 4: Transcript Caching

Transcription is the expensive stage of the pipeline.

LectureLens saves the transcript as JSON:

```text
~/.ytrag/
    transcripts/
        VIDEO_ID.json
```

The cached transcript stores:

- Video ID
- Video title
- Language
- Transcription model
- Video duration
- Transcript segments
- Segment start and end times

Before starting transcription, LectureLens checks whether a valid transcript already exists.

If it exists, the system reuses it instead of downloading and transcribing the same video again.

The transcript is written through a temporary file and atomically renamed after completion. This protects the cache from incomplete JSON files if the process stops unexpectedly.

After a successful transcription, the temporary audio file is deleted unless audio retention is requested.

**Why caching matters:** Changing the chunk size or embedding model should not require transcribing the entire playlist again.

## Step 5: Timestamp-Based Chunking

A complete lecture transcript may contain thousands of segments.

Sending the entire transcript to an LLM for every question would be inefficient and would exceed practical context limits.

Therefore, LectureLens divides the transcript into smaller chunks.

The current implementation uses a custom time-based chunking algorithm rather than a generic character-based text splitter.

Default configuration:

| Setting | Value |
|---|---:|
| Chunk duration | 75 seconds |
| Chunk overlap | 15 seconds |
| Minimum words | 15 |

Example:

```text
Video: Dynamic Programming Lecture

Chunk 1:
00:00 - 01:15
Introduction to dynamic programming

Chunk 2:
01:00 - 02:15
Overlapping subproblems and optimal substructure

Chunk 3:
02:00 - 03:15
Memoization and recursion
```

The example illustrates the overlapping time windows; actual chunk boundaries follow transcript segment boundaries.

### Why overlap is needed

Suppose a lecturer starts explaining memoization near the end of one chunk and finishes the explanation in the next chunk.

Without overlap, the explanation may be divided into two incomplete pieces.

Overlap allows the next chunk to retain some of the previous chunk's context.

### Additional chunk processing

LectureLens also:

- Preserves complete transcript segments instead of splitting them arbitrarily.
- Ignores chunks with fewer than the minimum number of words.
- Detects repetitive transcript output and removes suspicious chunks.
- Adds the video title to the beginning of each chunk.

Example of the final chunk:

```text
Dynamic Programming Lecture

Dynamic programming is a technique used to solve
problems by breaking them into overlapping
subproblems...
```

Each chunk retains its video ID, title, start time, and end time.

**Output:** Timestamp-aware text chunks.

## Step 6: Text Embedding Generation

After chunking, each text chunk is converted into a numerical vector called an embedding.

An embedding represents the semantic meaning of the text.

For example:

```text
"Explain dynamic programming"
```

and

```text
"What is DP and why do we use it?"
```

may produce vectors that are close to each other because their meanings are similar.

LectureLens uses:

**Library:** `sentence-transformers`

**Current configuration default:** `all-MiniLM-L6-v2`

**Alternative supported model:** `BAAI/bge-m3`

The embedding model is configurable through:

```env
YTRAG_EMBED_MODEL=all-MiniLM-L6-v2
```

The current default produces 384-dimensional vectors. BGE-M3 produces 1024-dimensional vectors.

The system normalizes the generated embeddings before storing them.

Conceptually:

```text
Text Chunk
    |
SentenceTransformer
    |
Numerical Vector
    |
Qdrant
```

Example (illustrative only):

```text
"Dynamic programming uses overlapping subproblems"

        |
        v

[0.12, -0.45, 0.87, 0.21, ...]
```

The actual vector contains 384 or 1024 dimensions, depending on the selected model.

**Important:** The same embedding model must be used for indexing documents and embedding incoming questions. Mixing vectors from incompatible models would damage retrieval.

## Step 7: Store Embeddings in Qdrant

Once embeddings are generated, LectureLens stores them in Qdrant.

**Vector database:** Qdrant

Qdrant stores two important things:

1. The numerical embedding vector.
2. The original chunk text and its metadata.

A stored video record contains information such as:

```json
{
  "chunk_id": "VIDEO_ID:75",
  "video_id": "VIDEO_ID",
  "video_title": "Dynamic Programming Lecture",
  "start_sec": 75,
  "end_sec": 150,
  "text": "Lecture title and transcript text...",
  "source_type": "video"
}
```

The actual Qdrant point also contains the vector.

LectureLens uses cosine similarity to compare vectors.

It also generates deterministic point IDs from chunk IDs. This allows an existing chunk to be overwritten during re-ingestion instead of creating duplicates.

The collection name includes the embedding dimension, so different embedding configurations can have separate collections.

**Storage result:** The lecture is now searchable using semantic similarity.

---

# 4. PDF RAG Pipeline — From Notes to Knowledge

The PDF pipeline follows the same overall RAG concept, but the extraction and chunking stages are different.

A PDF does not have audio timestamps. Therefore, LectureLens uses page numbers to identify the source of an answer.

## Step 1: PDF Upload

The student uploads a PDF containing study notes.

Example:

```text
Operating_System_Notes.pdf
```

## Step 2: Text Extraction

LectureLens uses:

**Library:** `pypdf`

It reads the PDF page by page and extracts available text.

Conceptually:

```text
PDF File
   |
   v
pypdf
   |
   v
Page 1 → Extracted Text
Page 2 → Extracted Text
Page 3 → Extracted Text
```

The extracted text retains its page number.

**Current limitation:** This implementation uses text extraction, not OCR. Scanned pages or image-only pages without extractable text are skipped.

Pages containing fewer than 50 characters are also ignored.

## Step 3: PDF Chunking

The extracted text is divided into smaller chunks.

Current configuration:

| Setting | Value |
|---|---:|
| Chunk size | 1000 characters |
| Overlap | 150 characters |
| Minimum extracted page text | 50 characters |

Example:

```text
Operating_System_Notes.pdf

Page 1:
Chunk 1
Chunk 2

Page 2:
Chunk 1
Chunk 2
```

The chunker tries to split at word boundaries rather than cutting words in half.

Every chunk retains:

- PDF filename
- Page number
- Chunk number
- Extracted text
- Source type: `pdf`

Example:

```text
Operating_System_Notes.pdf p.5

A process is a program in execution...
```

## Step 4: PDF Embeddings

PDF chunks use the same SentenceTransformer embedding model as YouTube chunks.

```text
PDF Chunk
    |
    v
SentenceTransformer
    |
    v
Embedding Vector
```

This means both PDF and video content can be searched using the same embedding and vector database infrastructure.

## Step 5: Store PDF Chunks in Qdrant

PDF chunks are stored in the same Qdrant collection as video chunks.

However, the payload identifies the source:

```json
{
  "chunk_id": "pdf:Operating_System_Notes.pdf:5:0",
  "source_type": "pdf",
  "file_name": "Operating_System_Notes.pdf",
  "page_no": 5,
  "text": "Extracted notes text..."
}
```

This allows LectureLens to filter retrieval results by source type or filename.

**Result:** The uploaded PDF becomes searchable knowledge.

---

# 5. Question Answering — How RAG Actually Works

The ingestion pipeline prepares the knowledge base. The retrieval pipeline uses it to answer student questions.

This process happens whenever a student asks a question.

## Step 1: Student Asks a Question

Example:

```text
"Bhai dynamic programming kya hota hai?"
```

The question can be in English or Roman Hinglish.

## Step 2: Query Normalization

Before generating an embedding, LectureLens cleans unnecessary filler words from the question.

For example:

```text
Original:
"stack kya hota hai"

Normalized:
"stack"
```

Another example:

```text
Original:
"push aur pop ka time complexity kya hai"

Normalized:
"push pop time complexity"
```

This is particularly useful because the current default embedding model is English-focused. Removing unnecessary Hinglish words can help the topic terms match English lecture transcripts.

## Step 3: Query Embedding

The normalized question is converted into a vector using the same embedding model used during ingestion.

```text
Student Question
       |
       v
Query Normalization
       |
       v
SentenceTransformer
       |
       v
Query Vector
```

## Step 4: Semantic Search in Qdrant

The query vector is sent to Qdrant.

Qdrant compares the query vector with stored document vectors using cosine similarity.

The system retrieves an expanded candidate set before ranking the final results.

Current retrieval settings:

| Setting | Default |
|---|---:|
| Final Top-K | 6 |
| Candidate search | max(Top-K × 4, 20) |
| Distance metric | Cosine |
| Maximum distance | 0.60 |

A lower cosine distance indicates a closer semantic match.

For example:

```text
Student Question:
"What is dynamic programming?"

Retrieved results:

1. DP Introduction — 00:45
2. Overlapping Subproblems — 03:20
3. Memoization — 06:15
4. Tabulation — 09:40
```

These are illustrative results, not actual retrieval output.

For PDF-only searches, the system applies a `source_type=pdf` filter and can additionally restrict retrieval to one filename.

## Step 5: Title-Based Re-ranking

Vector similarity is not the only factor used to rank results.

LectureLens also checks whether meaningful words in the student's question appear in the lecture title.

For example:

```text
Question:
"number of islands algorithm"

Lecture A:
Graph Problems — Number of Islands

Lecture B:
ASCII Values and Strings
```

If both have similar semantic scores, the title match helps the relevant lecture rank higher.

The implementation applies a configurable title boost to the cosine distance.

This improves retrieval when the topic is clearly mentioned in the lecture title.

## Step 6: Relevance Filtering

Not every retrieved chunk should be passed to the LLM.

LectureLens removes results whose cosine distance is above the configured maximum distance.

Current default:

```env
YTRAG_MAX_DISTANCE=0.6
```

If no chunks survive the filter, LectureLens returns a refusal response without calling the LLM.

For example:

```text
Ye topic in lectures me cover nahi hua.
```

For PDF notes:

```text
Ye topic tumhare notes me cover nahi hua.
```

This prevents the application from generating an answer without supporting material.

## Step 7: Context Construction

The retrieved chunks are converted into a structured context.

For YouTube:

```text
[1] "Dynamic Programming Lecture" @ 03:20

Transcript excerpt...

[2] "DP Basics Lecture" @ 06:15

Transcript excerpt...
```

For PDF:

```text
[1] "Operating_System_Notes.pdf" p.5

Extracted notes excerpt...

[2] "Operating_System_Notes.pdf" p.8

Extracted notes excerpt...
```

The system includes the source information alongside the retrieved text.

This is important because the LLM needs both the information and the source location to generate citations.

## Step 8: LLM Answer Generation

The retrieved context and student's question are sent to the configured LLM.

LectureLens supports:

- Groq
- Gemini

The current configuration selects the backend according to available API keys, unless explicitly overridden.

Configured default model names:

| Provider | Default model |
|---|---|
| Groq | `openai/gpt-oss-120b` |
| Gemini | `gemini-2.0-flash` |

The model is instructed to:

1. Answer using only the retrieved excerpts.
2. Avoid adding information from its general knowledge.
3. Match the language of the question for YouTube answers.
4. Use simple Roman Hinglish for PDF answers unless the question is in English.
5. Cite the retrieved excerpts using numbered references.
6. Refuse to answer when the provided excerpts do not cover the topic.

Example:

Student:

```text
"What is memoization?"
```

Retrieved context:

```text
[1] DP Lecture @ 05:30

Memoization stores the result of an already
calculated subproblem so that it does not need
to be calculated again.
```

Generated answer:

```text
Memoization ek technique hai jisme hum
already calculated subproblem ka result
store kar lete hain.

Isse same calculation baar-baar karne ki
zarurat nahi padti. [1]
```

## Step 9: Citation Generation

The answer generator extracts the citation references actually used by the LLM.

It then maps those references back to the original chunks.

For YouTube:

- Video title
- Video ID
- Timestamp
- YouTube URL

For PDF:

- PDF filename
- Page number

YouTube citation links rewind the chunk's starting point by five seconds by default.

This helps students start watching slightly before the retrieved explanation begins.

Example:

```text
Answer:
Memoization stores previously calculated results. [1]

Source:
Dynamic Programming Lecture
▶ 05:25
```

For PDF:

```text
Source:
Operating_System_Notes.pdf
Page 5
```

The application does not treat an answer without valid citations as grounded.

---

# 6. How LectureLens Prevents Incorrect Answers

RAG systems can return irrelevant chunks or generate answers that are not supported by the original material.

LectureLens includes several safeguards.

### 1. Similarity Distance Filter

Chunks that are too far from the query are removed before reaching the LLM.

### 2. LLM Refusal Instruction

The LLM is instructed to refuse questions not covered by the retrieved excerpts.

### 3. Citation Validation

If the generated answer contains no usable citation, the response is marked as not grounded and is not presented with source links.

### 4. Source-Type Filtering

PDF retrieval can be restricted to PDF chunks, and video retrieval can be restricted to a particular video.

### 5. Transcript Quality Filtering

Repetitive chunks that may result from speech-recognition hallucinations are removed before indexing.

### 6. Stable Chunk IDs

Deterministic IDs allow re-ingestion to overwrite existing records instead of creating duplicates.

---

# 7. Flashcards, Quizzes and PDF Summaries

These are additional learning features built on top of the retrieval infrastructure.

They are not separate vector databases or independent RAG pipelines.

## PDF Summary

1. The system retrieves representative chunks from the selected PDF.
2. It builds context from those chunks.
3. The configured LLM receives the context and summary instructions.
4. The model generates 8–12 simple Roman Hinglish bullet points.

## PDF Flashcards

1. The system retrieves relevant chunks from the selected PDF.
2. It sends those excerpts to the LLM.
3. The model generates a requested number of question-and-answer pairs.
4. The response is expected in a JSON array.
5. The frontend displays the cards for revision.

## PDF Quiz

1. The system retrieves relevant PDF chunks.
2. The LLM generates multiple-choice questions.
3. Each question has four options.
4. The response includes the correct answer and a short explanation.
5. The frontend evaluates the student's answers.

The important design principle is that these generated learning materials should remain grounded in the retrieved PDF content.

---

# 8. Technology and Model Reference

| Pipeline stage | Technology / model | Responsibility |
|---|---|---|
| YouTube metadata | yt-dlp | Extract video information |
| Audio download | yt-dlp | Download audio stream |
| Audio decoding | PyAV | Read audio for transcription |
| Speech recognition | faster-whisper large-v3 | Convert speech into timestamped text |
| Transcript storage | JSON | Cache transcript segments |
| Video chunking | Custom Python logic | Create time-based chunks |
| PDF extraction | pypdf | Extract page text |
| PDF chunking | Custom Python logic | Create page-based chunks |
| Embeddings | SentenceTransformers | Convert text into vectors |
| Default embedding model | all-MiniLM-L6-v2 | Generate 384-dimensional vectors |
| Alternative embedding model | BAAI/bge-m3 | Generate 1024-dimensional vectors |
| Vector database | Qdrant | Store and search embeddings |
| Similarity metric | Cosine | Find semantically similar chunks |
| LLM provider | Groq / Gemini | Generate grounded answers |
| Backend API | FastAPI | Expose application endpoints |
| Frontend | Streamlit | Provide the student interface |

---

# 9. Important Configuration

The main configuration is controlled through environment variables.

```env
# Transcription
YTRAG_WHISPER_MODEL=large-v3
YTRAG_WHISPER_LANG=en
YTRAG_WHISPER_DEVICE=auto
YTRAG_WHISPER_BATCH=8
YTRAG_WHISPER_BEAM=5

# Video Chunking
YTRAG_CHUNK_SECONDS=75
YTRAG_CHUNK_OVERLAP=15
YTRAG_MIN_CHUNK_WORDS=15

# Embeddings
YTRAG_EMBED_MODEL=all-MiniLM-L6-v2

# Qdrant
YTRAG_COLLECTION=dsa_lectures

# Retrieval
YTRAG_TOP_K=6
YTRAG_MAX_DISTANCE=0.6
YTRAG_TITLE_BOOST=0.06

# PDF Chunking
YTRAG_PDF_CHUNK_CHARS=1000
YTRAG_PDF_CHUNK_OVERLAP=150
```

API keys and provider-specific settings are configured separately.

---

# 10. Important Source Files

| File | Responsibility |
|---|---|
| `ytrag/playlist.py` | YouTube playlist metadata and audio download |
| `ytrag/transcribe.py` | faster-whisper transcription and transcript caching |
| `ytrag/chunk.py` | Timestamp-based video chunking |
| `ytrag/pdf.py` | PDF extraction and PDF chunking |
| `ytrag/embed.py` | Embedding model loading and vector generation |
| `ytrag/index.py` | Qdrant storage, filtering, similarity search and ranking |
| `ytrag/answer.py` | Context construction, LLM prompts, answer generation and citations |
| `ytrag/config.py` | Model names, environment variables and RAG configuration |
| `ytrag/models.py` | Video, Segment and Chunk data structures |
| `api/main.py` | FastAPI endpoints |
| `streamlit_app.py` | Student-facing application |

---

# 11. Current Limitations

These are important to understand when extending the architecture.

1. **PDF OCR:** Scanned PDFs and image-only pages are not processed by the current text-extraction pipeline.
2. **Transcription quality:** faster-whisper can misrecognize technical words, especially in code-switched Hinglish speech.
3. **Embedding language limitations:** The default MiniLM model is English-focused, so query normalization and title-based ranking help improve Hinglish retrieval.
4. **No visual video understanding in this pipeline:** The current YouTube RAG pipeline indexes spoken audio transcripts, not slide images, diagrams, or on-screen code.
5. **Context limitations:** The LLM only receives a limited number of retrieved chunks, so relevant information outside those chunks may not appear in the answer.
6. **No guaranteed answer correctness:** Similarity and citation checks improve grounding, but they cannot guarantee that every generated statement is correct.

---

# 12. Final End-to-End Understanding

LectureLens can be understood as two major stages.

### Stage A — Knowledge Preparation (Ingestion)

```text
YouTube / PDF
      |
      v
Extract Text
      |
      v
Create Chunks
      |
      v
Generate Embeddings
      |
      v
Store in Qdrant
```

This stage is performed when videos or PDFs are added or re-indexed.

### Stage B — Knowledge Retrieval (Question Answering)

```text
Student Question
      |
      v
Normalize Query
      |
      v
Generate Query Embedding
      |
      v
Search Qdrant
      |
      v
Retrieve Relevant Chunks
      |
      v
Filter and Rank
      |
      v
Send Context to LLM
      |
      v
Generate Grounded Answer
      |
      v
Return Citations
```

This stage is performed whenever a student asks a question.

**The core idea of LectureLens is simple:**

It does not ask the LLM to search through an entire lecture or PDF every time. It prepares the learning material in advance, stores its meaning as embeddings, retrieves only the relevant portions for each question, and asks the LLM to explain those portions in a student-friendly way.