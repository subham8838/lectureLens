@echo off
REM lectureLens — one click to run (Windows, double-click this file).
REM Starts the backend in a new window, then starts Streamlit here
REM and opens http://localhost:8501 in your browser.
cd /d %~dp0
echo lectureLens — starting...
if not exist .env (
  echo.
  echo WARNING: No .env file found in this folder.
  echo Create a file named exactly .env here with one line:
  echo   GROQ_API_KEY=your_full_key_from_console.groq.com/keys
  echo Without it, Ask / Summary / Quiz will say the LLM is disabled.
  echo.
)
start "lectureLens backend" /min cmd /c "uv run ytrag serve"
echo Backend starting in a new window — waiting 6 seconds...
timeout /t 6 /nobreak >nul
start "" "http://localhost:8501"
uv run streamlit run streamlit_app.py --server.fileWatcherType none
