#!/usr/bin/env bash
# Build dist/genai_quality_lab_bundle.zip (code only: no data, results, weights or venv) for Colab.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
rm -f dist/genai_quality_lab_bundle.zip
zip -qr dist/genai_quality_lab_bundle.zip \
  src app tests docs notebooks scripts pyproject.toml requirements.txt requirements-colab.txt README.md \
  -x '*/__pycache__/*' '*.pyc' '*/.ipynb_checkpoints/*'
echo "Bundle: $(pwd)/dist/genai_quality_lab_bundle.zip ($(du -h dist/genai_quality_lab_bundle.zip | cut -f1))"
echo "Upload it to Google Drive: MyDrive/GenAI_Quality_Lab/"
