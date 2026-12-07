"""Retrieve -> grounded answer + citations.

The important part of this module is what it does when retrieval comes back
empty: it returns the refusal without calling the LLM at all.

The model knows DSA perfectly well. If it is handed junk context it will
happily answer from its own training and attach your timestamps to it — the
student clicks the link and you are talking about something else entirely.
That is strictly worse than saying "cover nahi hua".
"""

import json
import re

from groq import Groq

from ytrag.config import (
    CONFIDENT_DISTANCE,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_BACKEND,
    LLM_MODEL,
    MAX_DISTANCE,
    PDF_REFUSAL,
    REFUSAL,
    TOP_K,
)
from ytrag.index import search, title_overlap
from ytrag.models import Chunk

_CLIENT: Groq | None = None

SYSTEM_PROMPT = f"""You are answering using ONLY the transcript excerpts below, which come from
Pratyush's DSA lectures. The transcripts are auto-generated and may contain
minor errors — read past obvious mis-transcriptions of technical terms.

Rules:
- Answer only from the excerpts. If they don't cover it, say exactly:
  "{REFUSAL}"
- Cite with [1], [2] inline, using the excerpt numbers given below.
- Match the language of the question (Hinglish question -> Hinglish answer).
- 4-6 sentences max.
- Never invent a timestamp or a lecture name."""

# PDF notes (Feature 2). Same grounding rules as video, but the source is a
# PDF page, not a lecture — so citations are file + page, never a timestamp.
PDF_SYSTEM_PROMPT = f"""You are answering using ONLY the notes excerpts below, which come from
the student's own PDF notes. They may contain short forms or typos — read
past obvious ones.

Rules:
- Answer only from the excerpts. If they don't cover it, say exactly:
  "{PDF_REFUSAL}"
- Cite with [1], [2] inline, using the excerpt numbers given below.
- Answer in simple Roman Hinglish (easy Hindi written in English letters,
  like a friend explaining), unless the question is in English — then use
  simple English.
- 4-6 sentences max, with one small example if the notes have one.
- Never invent a page number or a file name."""

PDF_SUMMARY_PROMPT = """You are summarising the student's PDF notes, in simple Roman Hinglish
(easy Hindi written in English letters, like a friend explaining).

Rules:
- Use ONLY the excerpts below. Do not add anything from outside them.
- 8-12 bullet points. Each bullet starts with "- ".
- First cover the main idea in 1-2 lines, then the key definitions
  (each definition in one simple line), then one example if the notes
  have one.
- Keep words simple. Keep technical terms (like memoization, stack,
  queue) in English, as written in the notes.
- If an excerpt is unclear, skip it instead of guessing."""

PDF_FLASHCARDS_PROMPT = """You make flashcards from the student's PDF notes, in simple Roman Hinglish
(easy Hindi written in English letters).

Rules:
- Use ONLY the excerpts below. Every card must be answerable from them.
- Make exactly {n} flashcards. Each card has a short question (front) and
  a short answer (back, 1-2 lines).
- Reply with ONLY a JSON array, no other text, in this exact shape:
  [{{"q": "...", "a": "..."}}]
- Keep technical terms in English, as written in the notes."""

PDF_QUIZ_PROMPT = """You make a quiz from the student's PDF notes, in simple Roman Hinglish
(easy Hindi written in English letters).

Rules:
- Use ONLY the excerpts below. Every question must be answerable from them.
- Make exactly {n} MCQs. Each question has 4 options, labelled A, B, C, D.
- One option is correct. The other three must be believable, not silly.
- Reply with ONLY a JSON array, no other text, in this exact shape:
  [{{"q": "...", "options": ["...", "...", "...", "..."], "answer": "A", "explanation": "..."}}]
- "answer" is the letter A, B, C or D. "explanation" is one simple line.
- Keep technical terms in English, as written in the notes."""

_CITATION_RE = re.compile(r"\[(\d+)\]")


def get_client() -> Groq:
    global _CLIENT
    if _CLIENT is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to the repo-root .env.")
        _CLIENT = Groq(api_key=GROQ_API_KEY)
    return _CLIENT


def _chat(system: str, user: str) -> str:
    """One completion, from whichever backend is configured.

    Kept deliberately small: the explanation is a garnish on top of retrieval,
    so swapping providers should never be more than this function.
    """
    backend = LLM_BACKEND.lower()

    if backend == "none":
        raise RuntimeError("Explanations are disabled (YTRAG_LLM_BACKEND=none).")

    if backend == "gemini":
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=LLM_MODEL or GEMINI_MODEL,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system, temperature=0.2
            ),
        )
        return (response.text or "").strip()

    response = get_client().chat.completions.create(
        model=LLM_MODEL or GROQ_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=0.2,
    )
    return (response.choices[0].message.content or "").strip()


def build_context(chunks: list[Chunk]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        if chunk.source_type == "pdf":
            blocks.append(f'[{i}] "{chunk.file_name}" p.{chunk.page_no}\n{chunk.text}')
        else:
            blocks.append(f'[{i}] "{chunk.video_title}" @ {chunk.timestamp}\n{chunk.text}')
    return "\n\n".join(blocks)


def _citation(chunk: Chunk, distance: float) -> dict:
    if chunk.source_type == "pdf":
        return {
            "title": chunk.file_name or chunk.video_title,
            "timestamp": chunk.timestamp,  # "p.5" for PDFs
            "url": "",
            "start_sec": 0,
            "video_id": "",
            "source_type": "pdf",
            "file_name": chunk.file_name,
            "page_no": chunk.page_no,
            "distance": round(distance, 4),
        }
    return {
        "title": chunk.video_title,
        "timestamp": chunk.timestamp,
        "url": chunk.url,
        "start_sec": chunk.link_sec,
        "video_id": chunk.video_id,
        "source_type": "video",
        "file_name": "",
        "page_no": 0,
        "distance": round(distance, 4),
    }


def _renumber(text: str, hits: list[tuple[Chunk, float]]) -> tuple[str, list[dict]]:
    """Keep only the citations the model actually used, and renumber them 1..N.

    Without this the student sees six links under an answer that only used
    one, and stops trusting any of them.
    """
    order: list[int] = []
    for match in _CITATION_RE.finditer(text):
        idx = int(match.group(1))
        if 1 <= idx <= len(hits) and idx not in order:
            order.append(idx)

    if not order:
        return text, []

    remap = {old: new for new, old in enumerate(order, start=1)}
    rewritten = _CITATION_RE.sub(
        lambda m: f"[{remap[int(m.group(1))]}]" if int(m.group(1)) in remap else "",
        text,
    )
    citations = [_citation(*hits[old - 1]) for old in order]
    return rewritten, citations


def answer(
    question: str,
    top_k: int = TOP_K,
    video_id: str | None = None,
    max_distance: float | None = None,
) -> dict:
    """-> {"answer", "citations", "grounded", "retrieved"}"""
    question = question.strip()
    if not question:
        return {"answer": REFUSAL, "citations": [], "grounded": False, "retrieved": 0}

    hits = search(question, top_k=top_k, video_id=video_id, max_distance=max_distance)

    # Guard one: nothing survived the distance cutoff, so there is nothing to
    # ground an answer in. Return the refusal and never call the LLM.
    if not hits:
        return {"answer": REFUSAL, "citations": [], "grounded": False, "retrieved": 0}

    chunks = [chunk for chunk, _ in hits]
    user_prompt = f"EXCERPTS\n{build_context(chunks)}\n\nQUESTION: {question}"

    text = _chat(SYSTEM_PROMPT, user_prompt)

    # Guard two: the model read the excerpts and said they don't cover it.
    if REFUSAL.lower() in text.lower():
        return {"answer": REFUSAL, "citations": [], "grounded": False, "retrieved": len(hits)}

    text, citations = _renumber(text, hits)

    # Guard three: an answer with no citation at all is the model talking from
    # its own knowledge. Show it, but don't dress it up with links.
    return {
        "answer": text,
        "citations": citations,
        "grounded": bool(citations),
        "retrieved": len(hits),
    }


# ------------------------------------------------------------------
# PDF notes (Feature 2)
# ------------------------------------------------------------------
def _pdf_hits(query: str, file_name: str | None, top_k: int,
              max_distance: float | None = None) -> list[tuple[Chunk, float]]:
    """Search only PDF chunks, optionally only one file."""
    return search(
        query,
        top_k=top_k,
        max_distance=max_distance,
        source_type="pdf",
        file_name=file_name or None,
    )


def summarize_pdf(file_name: str, max_chunks: int = 8) -> dict:
    """Hinglish summary of one PDF, grounded only in its own chunks.

    -> {"summary", "file_name", "citations"}
    Retrieval uses the file name / subject as the query so the most
    representative chunks come first; the LLM then summarises only those.
    """
    file_name = (file_name or "").strip()
    if not file_name:
        return {"summary": PDF_REFUSAL, "file_name": file_name, "citations": []}

    # A broad query retrieves the file's most central chunks first.
    hits = _pdf_hits(file_name, file_name, top_k=max_chunks, max_distance=None)
    if not hits:
        # Fall back to a generic query in case the file name is not in the text.
        hits = _pdf_hits("notes summary important topics definitions",
                         file_name, top_k=max_chunks, max_distance=None)
    if not hits:
        return {"summary": PDF_REFUSAL, "file_name": file_name, "citations": []}

    chunks = [chunk for chunk, _ in hits]
    user_prompt = (
        f"NOTES EXCERPTS\n{build_context(chunks)}\n\n"
        f"Give a summary of the notes file '{file_name}' in simple Roman Hinglish."
    )
    text = _chat(PDF_SUMMARY_PROMPT, user_prompt)
    _, citations = _renumber(text, hits) if "[" in text else (text, [])
    # Summaries rarely cite inline, so always return the source chunks used.
    if not citations:
        citations = [_citation(chunk, dist) for chunk, dist in hits]
    return {"summary": text, "file_name": file_name, "citations": citations}


def ask_pdf(question: str, file_name: str | None = None,
            top_k: int = TOP_K) -> dict:
    """Ask a question answered ONLY from PDF notes.

    -> {"answer", "citations", "grounded", "retrieved"}
    Same three guards as answer(): no hits -> refusal without calling the
    LLM; model refusal -> refusal; no citation -> ungrounded.
    """
    question = (question or "").strip()
    if not question:
        return {"answer": PDF_REFUSAL, "citations": [], "grounded": False, "retrieved": 0}

    hits = _pdf_hits(question, file_name, top_k=top_k)
    if not hits:
        # Fallback: the Hinglish filler may still have pushed the distance
        # past the 0.6 cutoff. Retry with a looser cutoff — the LLM's own
        # refusal is the real guard, not the distance number.
        hits = _pdf_hits(question, file_name, top_k=top_k, max_distance=0.85)
    if not hits:
        return {"answer": PDF_REFUSAL, "citations": [], "grounded": False, "retrieved": 0}

    chunks = [chunk for chunk, _ in hits]
    user_prompt = f"NOTES EXCERPTS\n{build_context(chunks)}\n\nQUESTION: {question}"
    text = _chat(PDF_SYSTEM_PROMPT, user_prompt)

    if PDF_REFUSAL.lower() in text.lower() or REFUSAL.lower() in text.lower():
        return {"answer": PDF_REFUSAL, "citations": [], "grounded": False, "retrieved": len(hits)}

    text, citations = _renumber(text, hits)
    return {
        "answer": text,
        "citations": citations,
        "grounded": bool(citations),
        "retrieved": len(hits),
    }


def _parse_quiz(raw: str) -> list[dict]:
    """Parse the LLM's JSON quiz output, robustly.

    Returns a list of {"q","options","answer","explanation"}. If the model
    wrapped the JSON in ``` fences or added extra text, the JSON part is
    extracted first. On failure the caller gets the raw text, never a crash.
    """
    text = (raw or "").strip()
    if not text:
        return []
    # Strip markdown fences if present.
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    # Extract the JSON array if there is surrounding text.
    start, end = text.find("["), text.rfind("]")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    cleaned: list[dict] = []
    for item in data:
        if not isinstance(item, dict) or not item.get("q"):
            continue
        options = item.get("options") or []
        if len(options) != 4:
            continue
        answer = str(item.get("answer", "")).strip().upper()[:1]
        if answer not in "ABCD":
            continue
        cleaned.append({
            "q": str(item["q"]).strip(),
            "options": [str(o).strip() for o in options],
            "answer": answer,
            "explanation": str(item.get("explanation", "")).strip(),
        })
    return cleaned


def quiz_pdf(file_name: str, n: int = 5) -> dict:
    """Make n MCQs from one PDF, in Hinglish.

    -> {"questions": [...], "file_name": ..., "raw": ...?}
    If the LLM output cannot be parsed, the raw text is returned in "raw"
    instead of crashing, so the student still sees the quiz.
    """
    file_name = (file_name or "").strip()
    if not file_name:
        return {"questions": [], "file_name": file_name, "raw": PDF_REFUSAL}

    hits = _pdf_hits(f"{file_name} important topics definitions examples",
                     file_name, top_k=max(8, n * 2), max_distance=None)
    if not hits:
        return {"questions": [], "file_name": file_name, "raw": PDF_REFUSAL}

    chunks = [chunk for chunk, _ in hits]
    user_prompt = (
        f"NOTES EXCERPTS\n{build_context(chunks)}\n\n"
        f"Make {n} MCQs from these notes."
    )
    raw = _chat(PDF_QUIZ_PROMPT.format(n=n), user_prompt)
    questions = _parse_quiz(raw)
    result: dict = {"questions": questions[:n], "file_name": file_name}
    if not questions:
        result["raw"] = raw
    return result


def _parse_flashcards(raw: str) -> list[dict]:
    """Parse the LLM's JSON flashcard output. Returns [{"q","a"}]."""
    text = (raw or "").strip()
    if not text:
        return []
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("["), text.rfind("]")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    cleaned: list[dict] = []
    for item in data:
        if not isinstance(item, dict) or not item.get("q") or not item.get("a"):
            continue
        cleaned.append({"q": str(item["q"]).strip(), "a": str(item["a"]).strip()})
    return cleaned


def flashcards_pdf(file_name: str, n: int = 10) -> dict:
    """Make n flashcards from one PDF, in Hinglish.

    -> {"cards": [...], "file_name": ..., "raw": ...?}
    Same grounded retrieval as quiz_pdf, only the output shape differs.
    """
    file_name = (file_name or "").strip()
    if not file_name:
        return {"cards": [], "file_name": file_name, "raw": PDF_REFUSAL}

    hits = _pdf_hits(f"{file_name} important topics definitions examples",
                     file_name, top_k=max(8, n * 2), max_distance=None)
    if not hits:
        return {"cards": [], "file_name": file_name, "raw": PDF_REFUSAL}

    chunks = [chunk for chunk, _ in hits]
    user_prompt = (
        f"NOTES EXCERPTS\n{build_context(chunks)}\n\n"
        f"Make {n} flashcards from these notes."
    )
    raw = _chat(PDF_FLASHCARDS_PROMPT.format(n=n), user_prompt)
    cards = _parse_flashcards(raw)
    result: dict = {"cards": cards[:n], "file_name": file_name}
    if not cards:
        result["raw"] = raw
    return result


def retrieve_only(question: str, top_k: int = TOP_K, filtered: bool = False) -> list[tuple[Chunk, float]]:
    """Retrieval without the LLM — used by evaluate.py and `ytrag search`.

    Unfiltered by default: 2.0 is the maximum possible cosine distance, so
    nothing is dropped. Eval wants to see what retrieval actually returned,
    including the results the MAX_DISTANCE cutoff would have thrown away.
    """
    return search(question, top_k=top_k, max_distance=None if filtered else 2.0)

def _is_confident(question: str, hits: list[tuple[Chunk, float]]) -> bool:
    """Is the top result trustworthy enough to present without a caveat?

    Distance alone cannot answer this — measured on the real index, off-topic
    questions score *better* than some genuine ones ("React hooks" 0.463 beats
    "number of islands" 0.568), so any single cutoff mislabels one group.

    Two signals together work far better. Either the lecture title actually
    mentions what was asked, or the match is close enough that the topic is
    unambiguous even when no title names it.
    """
    if not hits:
        return False
    chunk, distance = hits[0]
    return title_overlap(question, chunk.video_title) > 0 or distance <= CONFIDENT_DISTANCE


def search_only(question: str, top_k: int = TOP_K, video_id: str | None = None) -> dict:
    """Retrieval with no LLM at all — the timestamps, ranked.

    This is the main path. The timestamps *are* the product: a student wants
    to land on the moment the thing was explained, not read a paraphrase of
    it. Skipping the model makes this instant, free, unlimited, and incapable
    of hallucinating, since nothing is generated.

    `confident` reports whether the best match is close enough to be worth
    trusting. It is advisory, not a gate — a weak match still gets shown,
    because a ranked list the student can dismiss in one glance is far less
    harmful than a confident sentence that is wrong.
    """
    question = question.strip()
    if not question:
        return {"results": [], "confident": False, "query": question}

    hits = search(question, top_k=top_k, video_id=video_id)
    return {
        "query": question,
        "confident": _is_confident(question, hits),
        "results": [
            {
                "title": chunk.video_title,
                "timestamp": chunk.timestamp,
                "url": chunk.url,
                "start_sec": chunk.link_sec,
                "end_sec": chunk.end_sec,
                "video_id": chunk.video_id,
                "distance": round(distance, 4),
                "preview": chunk.text.split(chr(10) + chr(10), 1)[-1][:240].strip(),
            }
            for chunk, distance in hits
        ],
    }
