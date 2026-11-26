@echo off
echo Dang khoi chay Ung dung Web Dashboard...
cd /d "%~dp0"
.\.venv\Scripts\python.exe run_app.py --mode web
pause
