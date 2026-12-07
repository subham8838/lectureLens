"""lectureLens — Streamlit frontend. LIGHT client only.

This file must NEVER import ytrag, sentence-transformers, torch or
transformers. All heavy work (embeddings, LLM, Qdrant) lives in the
FastAPI backend (api/main.py). This page only talks to it over HTTP.

Run it with run.bat (one click), or:
    Terminal 1 (backend):  uv run ytrag serve
    Terminal 2 (frontend): uv run streamlit run streamlit_app.py --server.fileWatcherType none
Then open http://localhost:8501  (backend is API only at http://127.0.0.1:8000)

Pages (sidebar navigation only — no status panels, no key box):
  Home, PDF Notes, YouTube Ask, Quiz, Reminders, Flashcards, Learning Path
"""

import os
from datetime import date as _date
from pathlib import Path

HERO_IMAGE = Path(__file__).parent / "assets" / "hero-ai-head.jpg"
HERO_URL = "https://images.unsplash.com/photo-1770233621425-5d9ee7a0a700?fm=jpg&q=80&w=1200&auto=format&fit=crop"

# Set these BEFORE importing streamlit / anything else.
os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")

import requests
import streamlit as st
import streamlit.components.v1 as components

BACKEND_URL = os.getenv("LECTURELENS_API_URL", "http://127.0.0.1:8000").rstrip("/")
BACKEND_NOT_RUNNING = (
    "The app could not reach its backend. Close this page, run run.bat again "
    "and wait a few seconds, then refresh."
)
TAGLINE = (
    "Your personal AI study companion — helping you understand concepts, "
    "solve doubts, create personalized learning paths, and learn smarter, "
    "one step at a time."
)
PAGES = ["Home", "PDF Notes", "YouTube Ask", "Quiz", "Reminders", "Flashcards", "Learning Path"]


# ------------------------------------------------------------------
# Small HTTP helpers — a dead backend shows ONE friendly message in
# the main area only, never a sidebar status panel, never a traceback.
# ------------------------------------------------------------------
def _api_get(path: str, timeout: int = 10):
    """-> (data dict | None, error message | None)"""
    try:
        resp = requests.get(f"{BACKEND_URL}{path}", timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        return None, BACKEND_NOT_RUNNING
    except requests.exceptions.HTTPError as exc:
        return None, _detail_from(exc)
    except requests.exceptions.RequestException as exc:
        return None, f"Could not reach the backend: {exc}"


def _api_post(path: str, payload=None, files=None, data=None, timeout: int = 120):
    """-> (data dict | None, error message | None)"""
    try:
        if files is not None:
            resp = requests.post(f"{BACKEND_URL}{path}", files=files, data=data, timeout=timeout)
        else:
            resp = requests.post(f"{BACKEND_URL}{path}", json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        return None, BACKEND_NOT_RUNNING
    except requests.exceptions.HTTPError as exc:
        return None, _detail_from(exc)
    except requests.exceptions.RequestException as exc:
        return None, f"Could not reach the backend: {exc}"


def _detail_from(exc: requests.exceptions.HTTPError) -> str:
    try:
        detail = exc.response.json().get("detail")
    except Exception:
        detail = None
    if detail:
        return str(detail)
    return f"Backend error {exc.response.status_code} — {exc}"


def _show_pdf_citations(citations):
    if not citations:
        return
    st.subheader("Sources")
    for c in citations:
        if c.get("file_name"):
            st.write(f"- {c.get('file_name')} — p.{c.get('page_no', '?')}")
        else:
            st.write(f"- {c.get('title', '')} — p.{c.get('page_no', '?')}")


def _friendly_error(err: str) -> str:
    """One short friendly line, never a traceback or raw detail."""
    text = str(err or "")
    low = text.lower()
    if "not running" in low or "connection" in low or "could not reach" in low:
        return "Backend is not running. Start it first with: uv run ytrag serve"
    if "503" in text or "llm is disabled" in low:
        return "LLM is disabled. Add GROQ_API_KEY to your .env file and restart the backend."
    if "not found in your notes" in low:
        return "This topic is not in your notes."
    # Hide long raw details — show only the first short line.
    first = text.splitlines()[0] if text.splitlines() else "Something went wrong."
    return first[:200] if len(first) > 200 else first


def _go(page_name: str):
    st.session_state["nav_target"] = page_name
    st.rerun()


def _pdf_picker(label="Pick a PDF"):
    pdf_files = st.session_state.uploaded_pdfs
    file_name = st.selectbox(
        label,
        options=pdf_files,
        index=0 if pdf_files else None,
        placeholder="Upload a PDF first, or type its file name below",
        key=f"pick_{label}_{st.session_state.get('nav', '')}",
    )
    typed_name = st.text_input(
        "Or type the PDF file name (e.g. DSA-Notes.pdf)",
        key=f"type_{label}_{st.session_state.get('nav', '')}",
    )
    return (typed_name or file_name or "").strip()


# ------------------------------------------------------------------
# Session state
# ------------------------------------------------------------------
for _k, _v in {
    "uploaded_pdfs": [],
    "questions_asked": 0,
    "quiz": None,
    "quiz_file": "",
    "quiz_results": [],
    "quiz_scores": [],
    "quiz_reported": False,
    "flashcards": [],
    "flash_file": "",
    "flash_idx": 0,
    "flash_flipped": False,
    "yt_result": None,
    "yt_video": None,
    "show_features": False,
    "show_faq": False,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v
if "nav" not in st.session_state:
    st.session_state["nav"] = "Home"
if "nav_target" not in st.session_state:
    st.session_state["nav_target"] = None
# A Home button was clicked — apply it BEFORE the sidebar menu is made.
if st.session_state["nav_target"]:
    st.session_state["nav"] = st.session_state["nav_target"]
    st.session_state["nav_target"] = None


# ------------------------------------------------------------------
# Page setup — dark theme, no Streamlit chrome
# ------------------------------------------------------------------
st.set_page_config(page_title="lectureLens", page_icon="🔍", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    header {visibility: visible; background: transparent;}
    [data-testid="stHeader"] {background: transparent;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    [data-testid="stToolbar"] {display: none;}
    [data-testid="stDecoration"] {display: none;}
    [data-testid="collapsedControl"] { display: none !important; }
    [data-testid="stSidebar"] { background-color: #23211c; }
    [data-testid="stSidebar"] * { color: #f5f3ec !important; }
    .stApp { background-color: #46433b; color: #f5f3ec; }
    .main-header {
        background: #23211c;
        padding: 22px 24px; border-radius: 16px; color: #f5f3ec;
    }
    .main-header h1 { color: #f5f3ec; margin: 0; font-size: 32px; }
    .main-header p { color: #d8d5c8; margin: 8px 0 0; font-size: 15px; line-height: 1.5; }
    .nav-logo {
        background: #f5f3ec; color: #23211c; border-radius: 10px;
        width: 34px; height: 34px; display: inline-flex; align-items: center;
        justify-content: center; font-weight: 900; font-size: 16px;
    }
    .dark-card {
        background: #3a382f; border: 1px solid #524f44; border-radius: 14px;
        padding: 18px; margin-bottom: 12px;
    }
    .dark-card h3 { margin: 0 0 6px 0; color: #f5f3ec; }
    .dark-card p { color: #d8d5c8; margin: 0; font-size: 14px; }
    .source-card {
        background: #3a382f; border: 1px solid #6b675a; border-radius: 12px;
        padding: 14px 16px; margin: 12px 0;
    }
    .flash-card {
        background: #3a382f; border: 2px solid #f5f3ec; border-radius: 16px;
        padding: 32px 24px; text-align: center; min-height: 180px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
# Top navbar — darkest (#23211c), one line, LL logo, no blue, no sidebar.
# Features ▾ opens a dropdown with ALL features inside it.
_nav = st.columns([2.4, 1, 1.5, 1.3, 0.9, 1.5])
with _nav[0]:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:8px">'
        '<span class="nav-logo">LL</span>'
        '<span style="font-weight:800;font-size:18px;color:#f5f3ec">lectureLens</span></div>',
        unsafe_allow_html=True,
    )
if _nav[1].button("Home", key="nav_home", use_container_width=True):
    _go("Home")
if _nav[2].button("Features ▾", key="nav_features", use_container_width=True):
    st.session_state["show_features"] = not st.session_state.get("show_features", False)
    st.rerun()
if _nav[3].button("Reminders", key="nav_reminders", use_container_width=True):
    _go("Reminders")
if _nav[4].button("FAQ", key="nav_faq", use_container_width=True):
    st.session_state["show_faq"] = not st.session_state.get("show_faq", False)
    st.rerun()
if _nav[5].button("Start Learning →", key="nav_start", use_container_width=True):
    _go("PDF Notes")

if st.session_state.get("show_features"):
    st.markdown("**All features — inside Features**")
    _f = st.columns(6)
    _features = [
        ("📄 PDF Notes", "PDF Notes"),
        ("▶️ YouTube Ask", "YouTube Ask"),
        ("📝 Quiz", "Quiz"),
        ("🃏 Flashcards", "Flashcards"),
        ("🗺️ Learning Path", "Learning Path"),
        ("⏰ Reminders", "Reminders"),
    ]
    for _i, (_label, _target) in enumerate(_features):
        if _f[_i].button(_label, key=f"feat_{_target}", use_container_width=True):
            st.session_state["show_features"] = False
            _go(_target)

if st.session_state.get("show_faq"):
    with st.expander("FAQ — open", expanded=True):
        st.write("**What is lectureLens?** Your personal AI study companion — answers only from your PDF notes or the DSA lectures.")
        st.write("**Does it work in Hinglish?** Yes — ask in English or Hinglish, e.g. 'stack kya hota hai?'")
        st.write("**Where does the video play?** In the same page, on YouTube Ask — click a timestamp to jump to that second.")

page = st.session_state["nav"]
st.markdown("")  # small gap under the navbar


# ------------------------------------------------------------------
# Home / Dashboard
# ------------------------------------------------------------------
if page == "Home":
    _hero_l, _hero_r = st.columns([1.1, 1])
    with _hero_l:
        st.markdown("## Learn smarter,\none step at a time.")
        st.write(TAGLINE)
        _h1, _h2 = st.columns(2)
        if _h1.button("Upload a PDF →", key="hero_pdf", use_container_width=True):
            _go("PDF Notes")
        if _h2.button("Ask a question", key="hero_ask", use_container_width=True):
            _go("YouTube Ask")
    with _hero_r:
        if HERO_IMAGE.exists():
            st.image(str(HERO_IMAGE), use_container_width=True)
        else:
            st.image(HERO_URL, use_container_width=True)
        st.caption("Understand concepts, clear doubts, and learn smarter with AI.")
    st.header("Your study dashboard")

    reminders_due = 0
    rem_data, rem_err = _api_get("/reminders", timeout=5)
    if rem_data:
        today = _date.today().isoformat()
        reminders_due = len([
            r for r in (rem_data or {}).get("reminders", [])
            if not r.get("done") and r.get("due_date", "") <= today
        ])
    best_score = max(st.session_state.quiz_scores) if st.session_state.quiz_scores else None
    last_score = st.session_state.quiz_scores[-1] if st.session_state.quiz_scores else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PDFs uploaded", len(st.session_state.uploaded_pdfs))
    c2.metric("Questions asked", st.session_state.questions_asked)
    c3.metric("Last quiz score", f"{last_score:.0f}%" if last_score is not None else "—")
    c4.metric("Reminders due today", reminders_due)
    if best_score is not None:
        st.caption(f"Best quiz score so far: {best_score:.0f}%")

    st.subheader("What do you want to do?")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="dark-card"><h3>📄 PDF Notes</h3><p>Upload notes → Hinglish summary → ask anything from the PDF.</p></div>', unsafe_allow_html=True)
        if st.button("Open PDF Notes", key="home_pdf"):
            _go("PDF Notes")
        st.markdown('<div class="dark-card"><h3>📝 Quiz</h3><p>MCQs from your PDF, with a score and a revise reminder if you score low.</p></div>', unsafe_allow_html=True)
        if st.button("Open Quiz", key="home_quiz"):
            _go("Quiz")
    with col_b:
        st.markdown('<div class="dark-card"><h3>▶️ YouTube Ask</h3><p>Ask from the DSA playlist and watch the exact second in this page.</p></div>', unsafe_allow_html=True)
        if st.button("Open YouTube Ask", key="home_yt"):
            _go("YouTube Ask")
        st.markdown('<div class="dark-card"><h3>⏰ Reminders</h3><p>Spaced revision: +1, +3 and +7 days after you upload a PDF.</p></div>', unsafe_allow_html=True)
        if st.button("Open Reminders", key="home_rem"):
            _go("Reminders")
    if st.button("Make flashcards →", key="home_flash"):
        _go("Flashcards")
    if st.button("See my learning path →", key="home_path"):
        _go("Learning Path")


# ------------------------------------------------------------------
# PDF Notes
# ------------------------------------------------------------------
elif page == "PDF Notes":
    st.header("PDF Notes")
    st.write("Upload your notes PDF, get a Hinglish summary, and ask any question from it.")

    uploaded = st.file_uploader("Upload your notes PDF", type=["pdf"])
    subject = st.text_input("Subject (optional)", value="DSA")
    if uploaded is not None and st.button("Upload and index this PDF"):
        with st.spinner("Reading PDF and indexing it..."):
            files = {"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
            data, err = _api_post("/pdf/upload", files=files, data={"subject": subject}, timeout=180)
            if err:
                st.error(_friendly_error(err))
            elif data:
                if uploaded.name not in st.session_state.uploaded_pdfs:
                    st.session_state.uploaded_pdfs.append(uploaded.name)
                st.success(
                    f"Indexed {data.get('chunks', '?')} chunks from {data.get('file_name')} "
                    f"({data.get('pages', '?')} pages). Revision reminders set: {len(data.get('reminders', []))}."
                )

    st.divider()
    chosen = _pdf_picker()

    if chosen and st.button("Get Hinglish summary"):
        with st.spinner("Making your summary..."):
            data, err = _api_post("/pdf/summarize", {"file": chosen})
            if err:
                st.error(_friendly_error(err))
            elif data:
                st.subheader(f"Summary — {chosen}")
                st.write(data.get("summary", ""))
                _show_pdf_citations(data.get("citations", []))

    st.divider()
    st.subheader("Ask from this PDF")
    with st.form("pdf_ask_form", clear_on_submit=False):
        question = st.text_input("Your question", placeholder="stack kya hota hai?")
        submitted = st.form_submit_button("Ask ⏎")
    st.caption("Press Enter to ask — works in English and Hinglish.")
    if submitted and question.strip():
        if not chosen:
            st.warning("Pick or type a PDF file name first.")
        else:
            with st.spinner("Searching your notes..."):
                data, err = _api_post("/pdf/ask", {"question": question, "file": chosen})
                if err:
                    st.error(_friendly_error(err))
                elif data:
                    st.session_state.questions_asked += 1
                    st.subheader("Answer")
                    st.write(data.get("answer", ""))
                    _show_pdf_citations(data.get("citations", []))
                    if not data.get("grounded"):
                        st.info("This answer is not grounded in your notes — check the question or upload more notes.")


# ------------------------------------------------------------------
# YouTube Ask — video plays IN this page
# ------------------------------------------------------------------
elif page == "YouTube Ask":
    st.header("YouTube Ask")
    st.markdown(
        '<div class="source-card"><b>▶️ Source: Padho with Pratyush — DSA Playlist on YouTube '
        '(Coder Army / Rohit Negi).</b><br/>Answers come only from those lectures, '
        'with a link to the exact second.</div>',
        unsafe_allow_html=True,
    )

    with st.form("yt_ask_form", clear_on_submit=False):
        question = st.text_input("Your question", placeholder="memoization aur tabulation ka difference kya hai?")
        submitted = st.form_submit_button("Ask ⏎")
    st.caption("Press Enter to ask — works in English and Hinglish.")

    if submitted and question.strip():
        with st.spinner("Searching the lectures..."):
            data, err = _api_post("/ask", {"question": question})
            if err:
                st.error(_friendly_error(err))
            elif data:
                st.session_state.questions_asked += 1
                st.session_state.yt_result = data
                citations = data.get("citations", []) or []
                if citations:
                    first = citations[0]
                    st.session_state.yt_video = {
                        "video_id": first.get("video_id", ""),
                        "start_sec": first.get("start_sec", 0),
                        "title": first.get("title", ""),
                        "timestamp": first.get("timestamp", ""),
                    }
                else:
                    st.session_state.yt_video = None

    result = st.session_state.yt_result
    video = st.session_state.yt_video
    if result is not None:
        left, right = st.columns([1, 1])
        with left:
            st.subheader("Answer")
            st.write(result.get("answer", ""))
            citations = result.get("citations", []) or []
            if citations:
                st.subheader("Watch the exact moment")
                for i, c in enumerate(citations):
                    label = f"▶ {c.get('title', '')} @ {c.get('timestamp', '')}"
                    if st.button(label, key=f"yt_ts_{i}"):
                        st.session_state.yt_video = {
                            "video_id": c.get("video_id", ""),
                            "start_sec": c.get("start_sec", 0),
                            "title": c.get("title", ""),
                            "timestamp": c.get("timestamp", ""),
                        }
                        st.rerun()
            elif not result.get("grounded"):
                st.info("This topic was not covered closely in the lectures.")
        with right:
            st.subheader("Video — plays here, in this page")
            if video and video.get("video_id"):
                embed_url = (
                    f"https://www.youtube.com/embed/{video['video_id']}"
                    f"?start={int(video.get('start_sec') or 0)}&autoplay=1&rel=0"
                )
                components.iframe(embed_url, height=360)
                st.write(f"Now playing: {video.get('title', '')} @ {video.get('timestamp', '')}")
            else:
                st.info("Ask a question and the best lecture moment will play here.")


# ------------------------------------------------------------------
# Quiz
# ------------------------------------------------------------------
elif page == "Quiz":
    st.header("Quiz from your PDF")
    chosen = _pdf_picker()
    n = st.slider("Number of questions", 3, 10, 5)

    if chosen and st.button("Make quiz"):
        with st.spinner("Making MCQs from your notes..."):
            data, err = _api_post("/pdf/quiz", {"file": chosen, "n": n})
            if err:
                st.error(_friendly_error(err))
            elif data:
                questions = data.get("questions", [])
                if not questions:
                    st.warning("Could not make a quiz from this PDF.")
                    if data.get("raw"):
                        st.write(data["raw"])
                else:
                    st.session_state.quiz = questions
                    st.session_state.quiz_file = chosen
                    st.session_state.quiz_results = []
                    st.session_state.quiz_reported = False

    questions = st.session_state.quiz or []
    if questions:
        st.subheader(f"Quiz — {st.session_state.quiz_file}")
        answers = {}
        for i, q in enumerate(questions):
            answers[i] = st.radio(
                f"Q{i + 1}. {q['q']}",
                options=q["options"],
                key=f"quiz_q{i}",
                index=None,
            )
        if st.button("Submit quiz"):
            correct = 0
            results = []
            for i, q in enumerate(questions):
                given = answers.get(i)
                is_correct = (
                    given is not None
                    and q["options"].index(given) == "ABCD".index(q["answer"])
                )
                if is_correct:
                    correct += 1
                    st.success(f"Q{i + 1}: Correct!")
                elif given is None:
                    st.write(f"Q{i + 1}: Skipped — correct answer is {q['answer']}. {q.get('explanation', '')}")
                else:
                    st.error(f"Q{i + 1}: Wrong — answer is {q['answer']}. {q.get('explanation', '')}")
                results.append({
                    "q": q["q"],
                    "given": given,
                    "answer": q["answer"],
                    "explanation": q.get("explanation", ""),
                    "correct": is_correct,
                })
            score = correct / len(questions) * 100 if questions else 0
            st.session_state.quiz_results = results
            st.session_state.quiz_scores.append(score)
            st.subheader(f"Score: {correct}/{len(questions)} ({score:.0f}%)")
            if score < 60 and not st.session_state.quiz_reported:
                st.session_state.quiz_reported = True
                _data, _err = _api_post(
                    "/pdf/quiz",
                    {"file": st.session_state.quiz_file, "n": len(questions), "score_percent": score},
                )
                st.warning("Score is below 60% — a revise reminder is set for tomorrow. See Learning Path for what to revise.")


# ------------------------------------------------------------------
# Reminders
# ------------------------------------------------------------------
elif page == "Reminders":
    st.header("Revision Reminders")
    st.write("Uploading a PDF creates reminders for +1, +3 and +7 days. A quiz score below 60% adds one for tomorrow.")
    show_all = st.checkbox("Show all reminders (not just due ones)", value=False)
    data, err = _api_get("/reminders")
    if err:
        st.error(_friendly_error(err))
        reminders = []
    else:
        reminders = (data or {}).get("reminders", [])
    if not show_all:
        today = _date.today().isoformat()
        reminders = [r for r in reminders if not r.get("done") and r.get("due_date", "") <= today]
    if not reminders:
        st.success("No reminders due. All caught up!")
    for r in reminders:
        cols = st.columns([4, 2, 1])
        cols[0].write(f"{r['title']} — {r.get('file_name', '')}")
        cols[1].write(f"Due: {r['due_date']}")
        if not r.get("done"):
            if cols[2].button("Done", key=f"done_{r['id']}"):
                _data, _err = _api_post(f"/reminders/{r['id']}/done", {})
                if _err:
                    st.error(_friendly_error(_err))
                else:
                    st.rerun()
        else:
            cols[2].write("✅ Done")


# ------------------------------------------------------------------
# Flashcards
# ------------------------------------------------------------------
elif page == "Flashcards":
    st.header("Flashcards from your PDF")
    st.write("One card at a time. Read the question, guess the answer, then flip the card.")
    chosen = _pdf_picker()

    if chosen and st.button("Make 10 flashcards"):
        with st.spinner("Making flashcards from your notes..."):
            data, err = _api_post("/pdf/flashcards", {"file": chosen, "n": 10})
            if err:
                st.error(_friendly_error(err))
            elif data:
                cards = data.get("cards", [])
                if not cards:
                    st.warning("Could not make flashcards from this PDF.")
                    if data.get("raw"):
                        st.write(data["raw"])
                else:
                    st.session_state.flashcards = cards
                    st.session_state.flash_file = chosen
                    st.session_state.flash_idx = 0
                    st.session_state.flash_flipped = False

    cards = st.session_state.flashcards or []
    if cards:
        idx = max(0, min(st.session_state.flash_idx, len(cards) - 1))
        card = cards[idx]
        st.caption(f"Card {idx + 1} of {len(cards)} — {st.session_state.flash_file}")
        if st.session_state.flash_flipped:
            st.markdown(
                f'<div class="flash-card"><h3>Answer</h3><p style="font-size:18px;color:#f5f3ec">{card["a"]}</p></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="flash-card"><h3>Question</h3><p style="font-size:18px;color:#f5f3ec">{card["q"]}</p></div>',
                unsafe_allow_html=True,
            )
        c1, c2, c3 = st.columns(3)
        if c1.button("← Previous", disabled=idx == 0):
            st.session_state.flash_idx = idx - 1
            st.session_state.flash_flipped = False
            st.rerun()
        if c2.button("Flip 🔄"):
            st.session_state.flash_flipped = not st.session_state.flash_flipped
            st.rerun()
        if c3.button("Next →", disabled=idx >= len(cards) - 1):
            st.session_state.flash_idx = idx + 1
            st.session_state.flash_flipped = False
            st.rerun()


# ------------------------------------------------------------------
# Learning Path + Weak Topics
# ------------------------------------------------------------------
elif page == "Learning Path":
    st.header("My Learning Path")
    results = st.session_state.quiz_results or []
    if not results:
        st.info(
            "Take a quiz first — your learning path is made from your real quiz "
            "answers. Go to Quiz, pick a PDF, answer the questions, and come back here."
        )
    else:
        wrong = [r for r in results if not r["correct"]]
        right = [r for r in results if r["correct"]]
        st.write(f"Last quiz ({st.session_state.quiz_file}): {len(right)} correct, {len(wrong)} wrong out of {len(results)}.")
        if wrong:
            st.subheader("Weak topics — revise these first")
            for r in wrong:
                st.write(f"- {r['q']}")
                st.caption(f"Correct answer: {r['answer']}. {r.get('explanation', '')}")
        else:
            st.success("No weak topics from the last quiz — you got everything right!")
        st.subheader("Your 7-day plan")
        weak_qs = [r["q"] for r in wrong]
        def _topic(i):
            return weak_qs[i] if i < len(weak_qs) else "Mixed revision of all topics"
        plan = [
            ("Day 1", f"Learn: {_topic(0)}"),
            ("Day 2", f"Practise: {_topic(0)} — redo the questions you got wrong"),
            ("Day 3", f"Learn: {_topic(1)}"),
            ("Day 4", f"Practise: {_topic(1)} — redo the questions you got wrong"),
            ("Day 5", "Revision: all weak topics, using Flashcards"),
            ("Day 6", "Quiz again from the same PDF — aim for 80% or more"),
            ("Day 7", "Mixed revision: summary + flashcards + one more quiz"),
        ]
        for day, task in plan:
            st.write(f"**{day}:** {task}")
        if st.session_state.quiz_scores:
            st.caption(f"Best quiz score so far: {max(st.session_state.quiz_scores):.0f}%")

st.markdown(
    '<p style="text-align:center;color:#b8b4a6;font-size:12px;margin-top:32px">Made by Subham</p>',
    unsafe_allow_html=True,
)