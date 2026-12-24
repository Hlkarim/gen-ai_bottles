#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -f ".venv/bin/uvicorn" ]; then
  echo "Erreur : environnement .venv introuvable. Installez-le avec :"
  echo "  uv venv --python 3.12 .venv"
  echo "  uv pip install --python .venv/bin/python -r requirements-dev.txt"
  exit 1
fi

PORT="${PORT:-8000}"
echo "Démarrage de GenAI Quality Lab sur http://127.0.0.1:${PORT}"
exec .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port "${PORT}"
