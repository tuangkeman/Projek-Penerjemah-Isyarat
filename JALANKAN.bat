@echo off
cd /d "%~dp0"
where py >nul 2>nul && (py jalankan_web.py %*) || (python jalankan_web.py %*)
pause
