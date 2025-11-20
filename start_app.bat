@echo off
cd /d "%~dp0"
echo Starting AI Visual Assistant Server...
echo Directory: %CD%
python -m uvicorn server:app --host 0.0.0.0 --port 8000 --reload
pause
