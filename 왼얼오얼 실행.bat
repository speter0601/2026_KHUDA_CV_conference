@echo off
cd /d "%~dp0"
set PY=python
python -V >nul 2>nul || set PY=py
%PY% -V >nul 2>nul || (echo Install Python first: https://www.python.org/downloads/ & pause & exit /b)
start "" http://localhost:8000/web/
rem no-cache: edited files show up at once. allow_reuse_address=0: a second copy cannot share the port with an old one.
%PY% -c "from http.server import *; H=SimpleHTTPRequestHandler; S=ThreadingHTTPServer; S.allow_reuse_address=0; e=H.end_headers; H.end_headers=lambda s:(s.send_header('Cache-Control','no-cache'),e(s))[1]; S(('127.0.0.1',8000),H).serve_forever()"
pause
