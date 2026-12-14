@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
where ffmpeg >nul 2>&1 || goto media
where ffprobe >nul 2>&1 || goto media
if exist ".venv\Scripts\python.exe" goto deps
where py >nul 2>&1
if errorlevel 1 (
    python -m venv .venv || goto failed
) else (
    py -3 -m venv .venv || goto failed
)
:deps
if exist ".venv\studio-installed.txt" (
    fc /b requirements.txt ".venv\studio-installed.txt" >nul
    if not errorlevel 1 goto run
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
copy /y requirements.txt ".venv\studio-installed.txt" >nul
:run
".venv\Scripts\python.exe" web.py
if errorlevel 1 goto failed
exit /b 0
:media
echo Install FFmpeg with ffprobe and add its bin folder to PATH. Then reopen this file.
pause
exit /b 1
:failed
echo Check Python 3.12, your internet connection and the error above.
pause
exit /b 1
