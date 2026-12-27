@echo off
cd /d "%~dp0"
set PY=python
python -V >nul 2>nul || set PY=py
%PY% -V >nul 2>nul || (echo Install Python first: https://www.python.org/downloads/ & pause & exit /b)
%PY% -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\download_datasets.py all
pause
