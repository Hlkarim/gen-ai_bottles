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
3. Données : soit `bottle.tar.xz` du site officiel MVTec AD déposé dans ce dossier, soit (par défaut si absent)
   la copie Hugging Face `foersben/mvtec-ad` (même licence CC BY-NC-SA 4.0, révision figée, effectifs vérifiés
   contre l'original : 209 train, 83 test, 63 masques). La source utilisée est écrite dans `results/data_source.json`.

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
HF_REPO, HF_REVISION = 'foersben/mvtec-ad', 'c75b39616f84db43677bcc8228caaafaf5096d7f'
assert (DRIVE / 'genai_quality_lab_bundle.zip').exists(), 'Déposer genai_quality_lab_bundle.zip dans ' + str(DRIVE)
if not WORK.exists():
    zipfile.ZipFile(DRIVE / 'genai_quality_lab_bundle.zip').extractall(WORK)
BOTTLE = WORK / 'data' / 'bottle'
if not BOTTLE.exists():
    (WORK / 'data').mkdir(parents=True, exist_ok=True)
    if (DRIVE / 'bottle.tar.xz').exists():
        with tarfile.open(DRIVE / 'bottle.tar.xz') as tf:
            tf.extractall(WORK / 'data', filter='data')
        source = {'source': 'official MVTec AD bottle.tar.xz', 'url': 'https://www.mvtec.com/company/research/datasets/mvtec-ad'}
    else:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=HF_REPO, repo_type='dataset', revision=HF_REVISION,
                          allow_patterns=['bottle/train/**', 'bottle/test/**', 'bottle/ground_truth/**', 'bottle/license.txt'],
                          local_dir=WORK / 'data' / '_hf')
        shutil.move(str(WORK / 'data' / '_hf' / 'bottle'), str(BOTTLE))
        source = {'source': 'Hugging Face mirror (not the official site)', 'repo': HF_REPO, 'revision': HF_REVISION,
                  'licence': 'CC BY-NC-SA 4.0', 'url': f'https://huggingface.co/datasets/{HF_REPO}'}
    counts = {k: len(list((BOTTLE / k).glob('*/*.png'))) for k in ('train', 'test', 'ground_truth')}
    assert counts == {'train': 209, 'test': 83, 'ground_truth': 63}, f'Effectifs inattendus : {counts}'
    (WORK / 'results').mkdir(exist_ok=True)
    import json as _json
    (WORK / 'results' / 'data_source.json').write_text(_json.dumps({**source, 'counts': counts}, indent=2))
    print('Données :', source, counts)
# reprise après déconnexion : partitions figées, images synthétiques et résultats déjà produits
if (DRIVE / 'splits.json').exists() and not (WORK / 'data' / 'splits.json').exists():
    shutil.copy(DRIVE / 'splits.json', WORK / 'data' / 'splits.json')
for sub in ('results', 'models', 'report'):
    if (DRIVE / sub).exists() and not (WORK / sub).exists():
        shutil.copytree(DRIVE / sub, WORK / sub)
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
    '''Copie results/ (images synthétiques comprises, pour la reprise), models/, report/ et splits.json
    sur VOTRE Drive privé. Les images dérivées de MVTec ne doivent pas être redistribuées.'''
    for sub in ('results', 'models', 'report'):
        src = WORK / sub
        if src.exists():
            shutil.copytree(src, DRIVE / sub, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('features_cache.npz'))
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

md("## 4. Grille d'étude : chaque réglage × chaque graine (reprise automatique)")
code("""
grid = P.StudyGrid()   # 9 réglages diffusion + 3 VAE, × 3 graines, n_per_run images par run
for fam in P.all_families(grid):
    print(fam, ':', len(grid.settings(fam)), 'réglage(s) ×', len(grid.seeds), 'graines =', len(grid.runs(fam)), 'runs')
print('taille d’un ensemble sélectionné = taille de chaque baseline :', grid.n_baseline)
done = len(list((paths.results / 'runs').glob('*.json'))) if (paths.results / 'runs').exists() else 0
print('runs déjà terminés (repris sans regénération) :', done)
""")

md("## 5. Famille 1 — VAE convolutionnel (+ contrôle « VAE normal »)")
code("""
from src.evaluate import Bench
from src.config import read_json
stages = {}
with Bench('vae') as b:
    vae_items, vae_hist = P.stage_generate_vae(paths, splits, grid, DEVICE)
stages['generate_vae'] = b.result
print(b.result, len(vae_items), 'images')
plt.plot(vae_hist); plt.xlabel('époque'); plt.ylabel('perte'); plt.title('VAE'); plt.show()
sel = [it for it in vae_items if it['label'] == 1][:8]
show([load_image(WORK / it['path']) for it in sel], [f"{it['defect']} T={it['temperature']}" for it in sel])
torch.cuda.empty_cache(); gc.collect(); sync()
""")

md("""## 6. Famille 2 — Diffusion (inpainting SD 1.5, région recomposée sur l'original) + baselines
Étape la plus longue (≈ 1 h à 1 h 30 sur T4). En cas de déconnexion : relancer les cellules 0 à 6, les runs
terminés sont repris depuis Drive.""")
code("""
with Bench('diffusion') as b:
    diff_items = P.stage_generate_diffusion(paths, splits, grid, DEVICE)
stages['generate_diffusion'] = b.result
print(b.result, len(diff_items), 'images')
sel = [it for it in diff_items if it['label'] == 1][:8]
show([load_image(WORK / it['path']) for it in sel],
     [f"{it['defect']} st={it['steps']} s={it['strength']}" for it in sel])
gc.collect(); torch.cuda.empty_cache(); sync()
with Bench('baselines') as b:
    base_items = P.stage_generate_baselines(paths, splits, grid)
stages['generate_baselines'] = b.result
items = vae_items + diff_items + base_items
P.save_manifest(paths, items)
P.save_bench(paths, stages); sync()
for fam in ('copypaste', 'augment'):
    sel = [it for it in items if it['family'] == fam][:6]
    show([load_image(WORK / it['path']) for it in sel], [f"{fam} {it['defect']}" for it in sel])
ctrl = [it for it in items if it['label'] == 0][:6]
show([load_image(WORK / it['path']) for it in ctrl], [f"contrôle {it['family']}" for it in ctrl])
""")

md("## 7. Embeddings (ResNet-18 gelé) et étude des paramètres sur `val` (moyenne sur les graines)")
code("""
with Bench('features') as b:
    feats = P.stage_features(paths, splits, items, DEVICE)
stages['features'] = b.result
with Bench('study') as b:
    study = P.stage_study(paths, feats, items, grid)   # ne voit aucune donnée de test
stages['study'] = b.result
settings = pd.DataFrame(study['settings']).drop(columns='run_keys')
print('AUROC val de real_only (référence) :', round(study['baseline_val_auroc'], 3))
display(settings.sort_values(['family', 'val_auroc_mean'], ascending=[True, False]))
print('Sélection (val) :', {f: {k: v for k, v in s.items() if k != 'run_keys'} for f, s in study['selection'].items()})
runs = pd.DataFrame(study['runs'])
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
d = settings[settings.family == 'diffusion']
for st, g in d.groupby('steps'):
    axes[0].errorbar(g.strength, g.val_auroc_mean, yerr=g.val_auroc_sd, marker='o', capsize=3, label=f'{st} étapes')
axes[0].axhline(study['baseline_val_auroc'], ls='--', c='k', label='real_only')
axes[0].set(title='Diffusion : force × étapes (moy ± ET sur graines)', xlabel='strength', ylabel='AUROC val')
axes[0].legend(fontsize=7)
v = settings[settings.family == 'vae']
axes[1].errorbar(v.temperature, v.val_auroc_mean, yerr=v.val_auroc_sd, marker='o', capsize=3)
axes[1].axhline(study['baseline_val_auroc'], ls='--', c='k')
axes[1].set(title='VAE : température', xlabel='T')
for i, (fam, g) in enumerate(runs.groupby('family')):
    axes[2].scatter(g.seed + 0.1 * i, g.val_delta, label=fam, alpha=.7)
axes[2].axhline(0, c='k', lw=.8); axes[2].set(title='Effet de la graine : Δ AUROC val par run', xlabel='graine')
axes[2].legend(); plt.tight_layout(); plt.show()
d2 = runs[runs.family == 'diffusion']
plt.scatter(d2.effective_steps, d2.val_auroc); plt.xlabel('étapes effectives = steps × strength')
plt.ylabel('AUROC val'); plt.title('Diffusion : étapes effectives'); plt.show()
P.save_bench(paths, stages); sync()
""")

md("## 8. Évaluation finale — une seule fois sur le `test` réel (verrou anti-réévaluation)")
code("""
out = P.stage_evaluate(paths, splits, feats, study, grid, device=DEVICE, items=items)
stages.update(out['stages'])
m = out['metrics']
cols = ('auroc', 'ap', 'f1', 'precision', 'recall')
table = pd.DataFrame({k: {**{x: v['test'][x] for x in cols}, 'auroc_ci': v['test']['auroc_ci'], **v['n_train']}
                      for k, v in m['scenarios'].items()}).T
display(table)
print('Question principale (pré-déclarée) : real_plus_<f> vs real_only / copypaste / augment')
display(pd.DataFrame(m['contrasts']).T.assign(holm=pd.Series(m['holm'])))
display(pd.DataFrame(m['deltas']).T)
print('Analyse par run (Δ test de chaque run vs real_only, IC bootstrap joint) :')
display(pd.DataFrame(m['run_level']).T)
print('Diagnostic de raccourci (AUROC normales synthétiques vs réelles, ~0.5 = pas de raccourci) :', m['shortcut'])
print('Modèle servi (choisi sur val) :', m['served_scenario'])
P.save_bench(paths, stages); sync()
""")

md("## 9. Qualité des images synthétiques, réussites et échecs")
code("""
quality = P.stage_quality(paths, feats, study, grid)
display(pd.DataFrame(quality).T)
ex = read_json(paths.results / 'examples.json')
for kind in ('true_positives', 'false_negatives', 'false_positives'):
    rows = ex[kind]
    if rows:
        print(kind)
        show([load_image(paths.category_root / r['path']) for r in rows],
             [f"{r['defect']} {r['score']:.2f}" for r in rows])
center = feats['train_global'].mean(0)
def unit(x):
    x = x - center
    return x / np.linalg.norm(x, axis=1, keepdims=True)
for fam, sel in ((f, s) for f, s in study['selection'].items() if f in grid.families):
    idx = [i for k in sel['run_keys'] for i in study['groups'][k]]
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
(paths.report / 'report.md').write_text(report_md, encoding='utf-8')
print('Statut :', report_status(paths.report, report_md))
sync()
""")

md("""
## 11. Validation humaine
Relire `report/report.md` (sur Drive), puis valider ici **ou** via l'application (`POST /report/validate`).
""")
code("""
from src.report_assistant import validate_report
REVIEWER = ''   # votre nom
DECISION = ''   # 'approved' ou 'rejected'
COMMENT = ''
if REVIEWER and DECISION:
    assert not (DECISION == 'approved' and issues), f'Approbation refusée : {issues}'
    print(validate_report(paths.report, REVIEWER, DECISION, COMMENT, report_md=report_md))
    sync()
else:
    print('Renseigner REVIEWER et DECISION après relecture.')
""")

md("## 12. Archive légère des résultats pour le dépôt local")
code("""
light = WORK.parent / 'results_light'; shutil.rmtree(light, ignore_errors=True)
for sub in ('results', 'models', 'report'):
    if (WORK / sub).exists():
        shutil.copytree(WORK / sub, light / sub,
                        ignore=shutil.ignore_patterns('synthetic', 'features_cache.npz', '*.png', '.test_lock.json'))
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
