@echo off
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\uvicorn.exe" (
    echo Erreur : environnement .venv introuvable. Installez-le avec :
    echo   uv venv --python 3.12 .venv
    echo   uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
    pause
    exit /b 1
)

if "%PORT%"=="" set PORT=8000
echo Demarrage de GenAI Quality Lab sur http://127.0.0.1:%PORT%
".venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port %PORT%
