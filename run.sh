#!/bin/bash
# lectureLens — one command to run (macOS / Linux).
# Starts the backend in the background, then starts Streamlit
# and opens http://localhost:8501 in your browser.
cd "$(dirname "$0")"
echo "lectureLens — starting..."
if [ ! -f .env ]; then
  echo "WARNING: No .env file found in this folder."
  echo "Create a file named exactly .env here with one line:"
  echo "  GROQ_API_KEY=your_full_key_from_console.groq.com/keys"
  echo "Without it, Ask / Summary / Quiz will say the LLM is disabled."
fi
uv run ytrag serve &
BACKEND_PID=$!
trap "kill $BACKEND_PID 2>/dev/null" EXIT
sleep 6
uv run streamlit run streamlit_app.py --server.fileWatcherType none &
STREAMLIT_PID=$!
sleep 3
if command -v xdg-open >/dev/null 2>&1; then xdg-open http://localhost:8501; fi
if command -v open >/dev/null 2>&1; then open http://localhost:8501; fi
wait $STREAMLIT_PID
