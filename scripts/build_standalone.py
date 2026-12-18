"""Build dist/GenAI_Quality_Lab_Colab_standalone.ipynb: same notebook, but no Google Drive mount.

The code bundle is embedded (base64), the data comes from the pinned Hugging Face mirror, and the
light results archive is offered as a browser download at the end. Run after scripts/make_bundle.sh.
Usage: python scripts/build_standalone.py [n_per_run]
"""
from __future__ import annotations

import base64
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "scripts" / "build_notebook.py")
nbmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nbmod)

N_PER_RUN = int(sys.argv[1]) if len(sys.argv) > 1 else 10
bundle = ROOT / "dist" / "genai_quality_lab_bundle.zip"
if not bundle.exists():
    sys.exit("Run scripts/make_bundle.sh first: dist/genai_quality_lab_bundle.zip is missing")
b64 = base64.b64encode(bundle.read_bytes()).decode()

cells = list(nbmod.CELLS)
first_code = next(i for i, (k, _) in enumerate(cells) if k == "code")
orig = cells[first_code][1]
data_part = orig[orig.index("BOTTLE = WORK"):orig.index("os.chdir(WORK)")]
cells[first_code] = ("code", f"""# 0. Version autonome (sans Google Drive) : code intégré, données Hugging Face, résultats téléchargés
import base64, io, os, shutil, tarfile, zipfile
from pathlib import Path
WORK = Path('/content/MiniProjet')
DRIVE = Path('/content/outputs')   # tient lieu de Drive : l'archive finale est téléchargée (dernière cellule)
DRIVE.mkdir(exist_ok=True)
N_PER_RUN = {N_PER_RUN}
HF_REPO, HF_REVISION = 'foersben/mvtec-ad', 'c75b39616f84db43677bcc8228caaafaf5096d7f'
BUNDLE_B64 = '{b64}'
if not WORK.exists():
    zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64))).extractall(WORK)
{data_part}os.chdir(WORK)
print(sorted(p.name for p in BOTTLE.iterdir()))
""")
cells = [(k, s.replace("grid = P.StudyGrid()", "grid = P.StudyGrid(n_per_run=N_PER_RUN)")) for k, s in cells]
assert any("StudyGrid(n_per_run=N_PER_RUN)" in s for _, s in cells), "grid cell not found: N_PER_RUN ignored"
cells[0] = ("markdown", cells[0][1] + "\n\n> **Version autonome** : aucune connexion à Google Drive ; exécuter tout, "
            "puis récupérer `genai_results_light.zip` (téléchargé par la dernière cellule).")
cells.append(("code", """# 13. Téléchargement des résultats (archive légère : JSON, modèle, rapport ; aucune image)
import json
from google.colab import files
m = json.loads((paths.results / 'metrics.json').read_text())
print(json.dumps({k: {x: round(v[x], 3) for x in ('delta', 'ci_low', 'ci_high')} for k, v in m['contrasts'].items()}, indent=1))
files.download(str(DRIVE / 'genai_results_light.zip'))
"""))

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "cells": []}
for i, (kind, src) in enumerate(cells):
    cell = {"cell_type": kind, "id": f"s{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update({"execution_count": None, "outputs": []})
    nb["cells"].append(cell)
out = ROOT / "dist" / "GenAI_Quality_Lab_Colab_standalone.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(out, f"{out.stat().st_size // 1024} KB, n_per_run={N_PER_RUN}")
