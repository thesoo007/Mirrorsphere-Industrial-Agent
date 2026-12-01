@echo off
setlocal
title Industrial Agent Web Console
cd /d %~dp0

set "PY="
if defined AGENT_PY if exist "%AGENT_PY%" set "PY=%AGENT_PY%"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY ( echo [ERROR] Python not found. Set AGENT_PY or add Python to PATH. & pause & exit /b 1 )
echo Using Python: %PY%

%PY% -c "import flask, websockets, yaml" >nul 2>nul
if errorlevel 1 (
  echo [INFO] Installing requirements into this Python ...
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 ( echo [ERROR] pip install failed. & pause & exit /b 1 )
)

echo ============================================
echo   Industrial Agent Web Console (connect Unity)
echo   Start Unity first, then open http://127.0.0.1:5000
echo   Stop: Ctrl+C or close this window
echo ============================================
%PY% web_server.py
echo.
echo Web console stopped.
pause
