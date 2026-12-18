"""Generate notebooks/GenAI_Quality_Lab_Colab.ipynb (run: python scripts/build_notebook.py)."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "GenAI_Quality_Lab_Colab.ipynb"
CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md("""
# GenAI Quality Lab — exécution complète sur Colab (GPU T4)

**Question** : les défauts synthétiques (diffusion, VAE) améliorent-ils la détection sur des images réelles
inédites de MVTec AD `bottle` ?

**Avant de lancer** (Exécution → Modifier le type d'exécution → **GPU T4**) :
1. Dans Google Drive, créer `MyDrive/GenAI_Quality_Lab/`.
2. Y déposer `genai_quality_lab_bundle.zip` (code, produit par `scripts/make_bundle.sh`).
3. Y déposer `bottle.tar.xz` téléchargé depuis le site officiel MVTec AD (licence CC BY-NC-SA 4.0,
   à accepter vous-même ; ne pas redistribuer).

Protocole : partitions figées **avant** toute génération ; paramètres et seuils choisis sur `val` ;
le `test` n'est utilisé qu'une fois (étape 8). Chaque étape écrit un JSON dans `results/`, recopié sur Drive.
""")

code("""
# 0. Drive, code et données
from google.colab import drive
drive.mount('/content/drive')
import os, shutil, tarfile, zipfile
from pathlib import Path
DRIVE = Path('/content/drive/MyDrive/GenAI_Quality_Lab')
WORK = Path('/content/MiniProjet')
assert (DRIVE / 'genai_quality_lab_bundle.zip').exists(), 'Déposer genai_quality_lab_bundle.zip dans ' + str(DRIVE)
assert (DRIVE / 'bottle.tar.xz').exists(), 'Déposer bottle.tar.xz (MVTec AD) dans ' + str(DRIVE)
if not WORK.exists():
    zipfile.ZipFile(DRIVE / 'genai_quality_lab_bundle.zip').extractall(WORK)
if not (WORK / 'data' / 'bottle').exists():
    (WORK / 'data').mkdir(parents=True, exist_ok=True)
    with tarfile.open(DRIVE / 'bottle.tar.xz') as tf:
        tf.extractall(WORK / 'data', filter='data')
# reprise : partitions déjà figées lors d'une session précédente
if (DRIVE / 'splits.json').exists() and not (WORK / 'data' / 'splits.json').exists():
    shutil.copy(DRIVE / 'splits.json', WORK / 'data' / 'splits.json')
os.chdir(WORK)
print(sorted(p.name for p in (WORK / 'data' / 'bottle').iterdir()))
""")

code("""
# 1. Dépendances (torch, torchvision, scikit-learn sont déjà sur Colab)
%pip install -q -r requirements-colab.txt
""")

code("""
# 2. Environnement, graines, matériel
import sys, gc, json
sys.path.insert(0, str(WORK))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from src.config import project_paths, env_info, get_device, set_seed, SEED
from src import pipeline as P
paths = project_paths(WORK)
DEVICE = get_device()
set_seed(SEED)
print(json.dumps(env_info(), indent=2))
assert DEVICE == 'cuda', 'Activer le GPU T4 (Exécution > Modifier le type d’exécution)'

def sync():
    '''Copie results/, models/, report/ et splits.json sur Drive (sans images synthétiques ni cache).'''
    for sub in ('results', 'models', 'report'):
        src = WORK / sub
        if src.exists():
            shutil.copytree(src, DRIVE / sub, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('synthetic', 'features_cache.npz'))
    if paths.splits.exists():
        shutil.copy(paths.splits, DRIVE / 'splits.json')

def show(images, titles=None, n=8, size=2.2):
    images = images[:n]
    fig, axes = plt.subplots(1, len(images), figsize=(size * len(images), size), squeeze=False)
    for i, (ax, im) in enumerate(zip(axes.ravel(), images)):
        ax.imshow(im); ax.axis('off')
        if titles: ax.set_title(titles[i], fontsize=8)
    plt.show(); plt.close(fig)
""")

md("## 3. Partitions figées (avant toute génération)")
code("""
from src.data import records, load_image
splits = P.stage_splits(paths)
print('fingerprint:', splits['meta']['fingerprint'])
print(pd.Series(splits['meta']['n_by_split']))
print(pd.DataFrame(splits['records']).groupby(['split', 'defect']).size().unstack(fill_value=0))
# inspection limitée au train (jamais le test pour choisir des modèles)
show([load_image(paths.category_root / r.path) for r in records(splits, split='train')[:4]], ['train/good'] * 4)
td = records(splits, split='train_defect')
show([load_image(paths.category_root / r.path) for r in td], [r.defect for r in td], n=12)
sync()
""")

md("## 4. Grille d'étude (graine, étapes, force, température)")
code("""
grid = P.StudyGrid(n_per_run=30)
for fam in grid.families:
    print(fam, len(grid.runs(fam)), 'runs :', grid.runs(fam))
""")

md("## 5. Famille 1 — VAE convolutionnel")
code("""
from src.evaluate import Bench
stages = {}
with Bench('vae') as b:
    vae_items, vae_hist = P.stage_generate_vae(paths, splits, grid, DEVICE)
stages['generate_vae'] = b.result
print(b.result, len(vae_items), 'images')
plt.plot(vae_hist); plt.xlabel('époque'); plt.ylabel('perte'); plt.title('VAE'); plt.show()
sel = vae_items[:8]
show([load_image(WORK / it['path']) for it in sel], [f"{it['defect']} T={it['temperature']}" for it in sel])
torch.cuda.empty_cache(); gc.collect()
""")

md("## 6. Famille 2 — Diffusion (inpainting Stable Diffusion 1.5)")
code("""
with Bench('diffusion') as b:
    diff_items = P.stage_generate_diffusion(paths, splits, grid, DEVICE)
stages['generate_diffusion'] = b.result
print(b.result, len(diff_items), 'images')
sel = diff_items[:8]
show([load_image(WORK / it['path']) for it in sel],
     [f"{it['defect']} st={it['steps']} s={it['strength']}" for it in sel])
items = vae_items + diff_items
P.save_manifest(paths, items)
gc.collect(); torch.cuda.empty_cache()
P.save_bench(paths, stages); sync()
""")

md("## 7. Embeddings (ResNet-18 gelé) et étude des paramètres sur `val`")
code("""
with Bench('features') as b:
    feats = P.stage_features(paths, splits, items, DEVICE)
stages['features'] = b.result
with Bench('study') as b:
    study = P.stage_study(paths, feats, items, grid)
stages['study'] = b.result
runs = pd.DataFrame(study['runs'])
display(runs.sort_values(['family', 'val_auroc'], ascending=[True, False]))
print('Sélection (val) :', json.dumps(study['selection'], indent=2))
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
d = runs[(runs.family == 'diffusion') & (runs.seed == 0)]
for st, g in d.groupby('steps'):
    axes[0].plot(g.strength, g.val_auroc, marker='o', label=f'{st} étapes')
axes[0].set(title='Diffusion : force × étapes', xlabel='strength', ylabel='AUROC val'); axes[0].legend()
v = runs[(runs.family == 'vae') & (runs.seed == 0)]
axes[1].plot(v.temperature, v.val_auroc, marker='o'); axes[1].set(title='VAE : température', xlabel='T')
for fam, g in runs.groupby('family'):
    axes[2].scatter([fam] * len(g[g.seed >= 0]), g.val_auroc)
axes[2].set(title='Dispersion des runs (dont graines)')
plt.tight_layout(); plt.show()
P.save_bench(paths, stages); sync()
""")

md("## 8. Évaluation finale — une seule fois sur le `test` réel")
code("""
out = P.stage_evaluate(paths, splits, feats, study)
stages.update(out['stages'])
m = out['metrics']
cols = ('auroc', 'ap', 'f1', 'precision', 'recall')
table = pd.DataFrame({k: {**{x: v['test'][x] for x in cols}, 'auroc_ci': v['test']['auroc_ci'], **v['n_train']}
                      for k, v in m['scenarios'].items()}).T
display(table)
display(pd.DataFrame(m['deltas']).T)
print('Modèle servi (choisi sur val) :', m['served_scenario'])
P.save_bench(paths, stages); sync()
""")

md("## 9. Qualité des images synthétiques, réussites et échecs")
code("""
quality = P.stage_quality(paths, feats, items, study)
display(pd.DataFrame(quality).T)
ex = json.loads((paths.results / 'examples.json').read_text())
for kind in ('true_positives', 'false_negatives', 'false_positives'):
    rows = ex[kind]
    if rows:
        print(kind)
        show([load_image(paths.category_root / r['path']) for r in rows],
             [f"{r['defect']} {r['score']:.2f}" for r in rows])
def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)
for fam, sel in study['selection'].items():
    idx = study['groups'][sel['run_key']]
    sim = (unit(feats['synth_global'][idx]) @ unit(feats['train_defect_global']).T).max(1)
    pick = list(np.argsort(-sim)[:4]) + list(np.argsort(sim)[:4])
    print(fam, ': plus proches des défauts réels (réussites), puis plus éloignées (échecs)')
    show([load_image(WORK / items[idx[i]]['path']) for i in pick], [f'sim={sim[i]:.2f}' for i in pick])
sync()
""")

md("## 10. Rapport automatique (brouillon) + vérification des chiffres")
code("""
from src.report_assistant import build_report, verify_report, report_status
report_md = build_report(paths.results)
issues = verify_report(report_md, paths.results)
print('Problèmes de traçabilité :', issues or 'aucun')
paths.report.mkdir(exist_ok=True)
(paths.report / 'rapport_auto.md').write_text(report_md)
print('Statut :', report_status(paths.report, report_md))
sync()
""")

md("""
## 11. Validation humaine
Relire `report/rapport_auto.md` (sur Drive), puis valider ici **ou** via l'application (`POST /report/validate`).
""")
code("""
from src.report_assistant import validate_report
REVIEWER = ''   # votre nom
DECISION = ''   # 'approved' ou 'rejected'
COMMENT = ''
if REVIEWER and DECISION:
    print(validate_report(paths.report, REVIEWER, DECISION, COMMENT))
    sync()
else:
    print('Renseigner REVIEWER et DECISION après relecture.')
""")

md("## 12. Archive légère des résultats pour le dépôt local")
code("""
light = Path('/content/results_light'); shutil.rmtree(light, ignore_errors=True)
for sub in ('results', 'models', 'report'):
    if (WORK / sub).exists():
        shutil.copytree(WORK / sub, light / sub, ignore=shutil.ignore_patterns('synthetic', 'features_cache.npz'))
shutil.copy(paths.splits, light / 'splits.json')
print(shutil.make_archive(str(DRIVE / 'genai_results_light'), 'zip', light))
""")


def build() -> Path:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [],
    }
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    return OUT


if __name__ == "__main__":
    print(build())
