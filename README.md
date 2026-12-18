# GenAI Quality Lab — défauts synthétiques pour l'inspection industrielle

**Question** : les défauts synthétiques (diffusion, VAE) améliorent-ils la détection de défauts sur des images
réelles inédites (MVTec AD, `bottle`) ? Une réponse négative démontrée rigoureusement est recevable.

Documents : [plan et jalons](docs/PLAN.md) · [spécification testable](docs/spec.md) ·
[architecture](docs/architecture.md) · [ADR](docs/adr/README.md) · [contrat d'interfaces](docs/interfaces.md).
Énoncé du cours : `01_Enonce_Mini_Projet.pdf`, `02_Ressources_Scientifiques.pdf`, `04_README.md`.

## Arborescence
```text
src/            data (partitions figées), generate_diffusion, generate_vae, features, detect,
                evaluate, quality, report_assistant, pipeline (orchestration)
app/            API FastAPI + page HTML (soumettre une image, résultats, rapport, validation)
tests/          tests pytest sur images factices (aucune donnée réelle)
notebooks/      GenAI_Quality_Lab_Colab.ipynb (exécution complète sur GPU T4)
scripts/        build_notebook.py, make_bundle.sh
docs/           plan, spec, architecture, ADR
data/           hors git (licence MVTec)      results/  métriques JSON      report/  rapport
```

## 1. Installation locale (tests, application)
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest          # tests
.venv/bin/ruff check .              # lint
```

## 2. Exécution des expériences sur Colab
1. Télécharger `bottle.tar.xz` depuis le site officiel MVTec AD (accepter la licence CC BY-NC-SA 4.0).
2. `scripts/make_bundle.sh` → `dist/genai_quality_lab_bundle.zip` (code seul).
3. Dans Google Drive : `MyDrive/GenAI_Quality_Lab/` ← le bundle + `bottle.tar.xz`.
4. Ouvrir `notebooks/GenAI_Quality_Lab_Colab.ipynb` dans Colab, GPU **T4**, tout exécuter.
5. Récupérer `MyDrive/GenAI_Quality_Lab/genai_results_light.zip`, l'extraire à la racine du projet
   (`results/`, `models/`, `report/`, puis `splits.json` → `data/splits.json`).

## 3. Application
```bash
.venv/bin/uvicorn app.main:app --port 8000     # http://127.0.0.1:8000  (doc API : /docs)
```
`POST /predict` (PNG/JPEG ≤ 10 Mo) · `GET /results` · `GET /report` (export Markdown) ·
`POST /report/validate` (validation humaine). Le modèle servi est `models/detector.joblib`
(scénario choisi sur la validation). Au premier appel, torchvision télécharge les poids ImageNet de ResNet-18.

## Protocole (résumé)
- Partitions figées **avant** toute génération (`data/splits.json`, empreinte SHA-256) :
  `train` (normales), `train_defect` (4 défauts réels par type), `val`, `test`.
- Garde anti-fuite : toute génération refuse une image de `test` (par chemin et par contenu).
- Génération : inpainting SD 1.5 (étapes × force × graine) et VAE (température × graine).
- Détection : ResNet-18 gelé ; PatchCore-lite (référence), régression logistique `real_only`,
  `real_plus_<famille>`, `synth_only_<famille>`. Paramètres et seuil choisis sur `val`,
  `test` évalué une seule fois ; IC bootstrap et différence appariée d'AUROC.
- Rapport : chaque nombre porte sa clé source (`valeur⟦fichier.clé⟧`) et est vérifié automatiquement ;
  statut brouillon tant qu'un humain ne l'a pas validé.

## Reproductibilité
Graine globale `SEED=42` (`src/config.py`) ; graines par image `run_seed·10000 + i` ; versions dans
`requirements*.txt` ; matériel, durées, RAM et VRAM dans `results/bench.json` ; SHA git dans chaque JSON.

## Licences et ressources externes
| Ressource | Licence / source |
|-----------|------------------|
| MVTec AD | CC BY-NC-SA 4.0 — non redistribué (hors git) |
| `stable-diffusion-v1-5/stable-diffusion-inpainting` | CreativeML OpenRAIL-M (Hugging Face) |
| ResNet-18 ImageNet (torchvision) | BSD-3-Clause (code), poids torchvision |
| PatchCore (Roth et al., 2022) | idée réimplémentée de façon simplifiée, pas de code copié |
| diffusers, PyTorch, scikit-learn, FastAPI | Apache-2.0 / BSD / BSD / MIT |

## Déclaration d'utilisation d'outils d'IA
Le code, les tests et la documentation ont été produits avec **Claude Code (Anthropic)**, sous la direction
de l'étudiant : un agent principal a conçu le plan et les interfaces, des agents secondaires ont écrit des
modules en parallèle, puis des agents de revue (Python, ML, sécurité, tests) les ont relus. Les résultats
chiffrés proviennent exclusivement de l'exécution du notebook ; le rapport final doit être relu et validé
par l'étudiant (`POST /report/validate`). Tout reste de la responsabilité de l'étudiant.
