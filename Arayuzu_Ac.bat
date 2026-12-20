@echo off
rem PikselRadar masaustu arayuzunu acar. Cift tiklayin.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\arayuz.py
) else (
    echo .venv bulunamadi; sistemdeki python ile deneniyor. Kurulum icin README.md dosyasina bakin.
    python scripts\arayuz.py
)
if errorlevel 1 pause
