#!/usr/bin/env bash
# Build dist/genai_quality_lab_bundle.zip (code only: no data, results, weights or venv) for Colab.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
out=dist/genai_quality_lab_bundle.zip
rm -f "$out"
zip -qr "$out" \
  src app tests docs notebooks scripts pyproject.toml README.md \
  requirements.txt requirements-dev.txt requirements-colab.txt \
  -x '*/__pycache__/*' '*.pyc' '*/.ipynb_checkpoints/*' '*.png' '*.jpg' '*.jpeg' '*.joblib' '*.npz' '*.pkl' \
  'notebooks/*_execute.ipynb'
# post-check: no image, model or data file may be in the bundle (MVTec licence)
if unzip -Z1 "$out" | grep -Ei '\.(png|jpe?g|joblib|npz|pkl|tar\.xz)$|(^|/)data/|_execute\.ipynb$'; then
  echo "ERROR: forbidden file in bundle" >&2; exit 1
fi
sha=$(shasum -a 256 "$out" | cut -d' ' -f1)
echo "$sha" > "$out.sha256"
echo "Bundle: $(pwd)/$out ($(du -h "$out" | cut -f1)), sha256 $sha"
echo "Upload it to Google Drive: MyDrive/GenAI_Quality_Lab/"
