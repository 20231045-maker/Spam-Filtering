@echo off
echo Dang khoi chay Ung dung Desktop GUI (Tkinter)...
cd /d "%~dp0"
.\.venv\Scripts\python.exe run_app.py --mode gui
pause
