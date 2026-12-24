# GenAI Quality Lab

Mini-projet de Master 2 IA générative.

**Binôme :** Merouane RAHMOUN et Abdelkarim HADDAD.

**Question :** des défauts synthétiques améliorent-ils la détection de défauts sur des images réelles jamais vues (MVTec AD, catégorie `bottle`, 12 défauts réels en entraînement) ?

## Résultat principal

**Non** — aucun gain démontré qui soit attribuable à un modèle génératif.

| Scénario (test réel : 36 défauts, 20 normales) | AUROC | F1 |
|---|---|---|
| `patchcore` (non supervisé, **modèle servi**) | **1,000** | **0,971** |
| `real_only` (12 défauts réels seuls) | 0,963 | 0,896 |
| `real_plus_diffusion` (SD 1.5 inpainting) | 0,943 | 0,800 |
| `real_plus_vae` (VAE convolutionnel) | 0,994 | 0,941 |
| `real_plus_copypaste` (copier-coller, sans IA gén.) | 0,992 | 0,925 |
| `real_plus_augment` (augmentations, sans IA gén.) | 0,957 | 0,928 |

- **Diffusion :** non concluant (IC trop large).
- **VAE :** gain non significatif après correction de Holm (`p = 0,120`), équivalent au copier-coller, et fort raccourci d'artefact (`0,997`).
- Détails complets : [rapport technique](report/rapport_technique.md) et [rapport vérifié](report/report.md).

---

## Démarrage rapide (application locale)

> Le modèle prêt à l'emploi (`models/detector.joblib` + `.sha256`) est **déjà inclus** dans le dépôt. **Aucun réentraînement ni jeu de données n'est requis** pour tester l'application.

### 1. Installer l'environnement (une seule fois)

Python 3.12 et [uv](https://docs.astral.sh/uv/) :

```bash
uv venv --python 3.12 .venv
```

- **Linux / macOS :**
  ```bash
  uv pip install --python .venv/bin/python -r requirements-dev.txt
  ```
- **Windows (PowerShell ou cmd) :**
  ```powershell
  uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
  ```

### 2. Lancer l'application

- **Windows :** double-cliquer sur `scripts\start_app.bat` (ou exécuter `scripts\start_app.bat`).
- **Linux / macOS :**
  ```bash
  ./scripts/start_app.sh
  ```

Ouvrir **http://127.0.0.1:8000** (documentation OpenAPI : `/docs`).

### Ce que permet l'interface web

1. **Analyse d'image (`POST /predict`)** : soumettre un PNG/JPEG (10 Mo max) et obtenir le verdict (`CONFORME` / `DÉFAUT DÉTECTÉ`), le score, le seuil, le scénario et la latence. Si `data/bottle/` est présent en local, une image de test est présélectionnée automatiquement.
2. **Assistant conversationnel IA (`POST /chat`, BYOK)** : choisir un fournisseur (OpenAI, Google Gemini `gemini-3.5-flash-lite`, Groq, OpenRouter ou endpoint OpenAI-compatible), saisir votre clé API (conservée **uniquement en mémoire**, jamais écrite sur disque) et poser vos questions sur la méthodologie, les résultats ou la dernière image analysée.
3. **Résultats & Rapport (`GET /results`, `GET /report`, `POST /report/validate`)** : tableau récapitulatif des scores, export du rapport Markdown et validation humaine.

### Télécharger les données (optionnel)

Les données MVTec AD ne sont pas versionnées (licence CC BY-NC-SA 4.0). Si vous voulez l'image de test présélectionnée ou réexécuter `scripts/export_patchcore.py` :

```bash
python scripts/download_mvtec_bottle.py
```

*(Télécharge `bottle` depuis le miroir Hugging Face figé `foersben/mvtec-ad`, nécessite `huggingface_hub`.)*

---

## Structure du projet

```text
app/         application FastAPI : API, sécurité des uploads, chat BYOK (chat.py) et interface (static/index.html)
models/      modèle PatchCore-lite pré-entraîné et prêt à servir (detector.joblib + .sha256)
src/         pipeline ML : données, générateurs (diffusion, VAE, baselines), détection, analyse, rapport
results/     métriques JSON finales issues de l'exécution complète sur Colab T4
report/      rapport technique, rapport automatique vérifié et figures
scripts/     lancement (start_app.sh / .bat), téléchargement des données, export PatchCore, packaging Colab
notebooks/   notebook Colab exécuté avec toutes les sorties
docs/        plan, spécification, architecture et décisions (ADR)
tests/       suite pytest (exécutable sans GPU ni réseau)
```

## Local vs Colab

- **En local (évaluateur) :** tout fonctionne immédiatement — application web, prédiction (`models/detector.joblib`), chat IA, résultats (`results/`), rapports (`report/`) et tests (`pytest`).
- **Sur Google Colab (reproduction complète) :** sert uniquement à relancer de zéro la génération par diffusion (SD 1.5, ~24 min sur GPU T4) et le VAE (`notebooks/` + `scripts/make_bundle.sh` + `scripts/build_standalone.py`). Les résultats finaux sont déjà présents dans `results/`.

## Tests et qualité

```bash
.venv/bin/python -m pytest
.venv/bin/ruff check .
```

## Licences

| Ressource | Licence |
|---|---|
| MVTec AD | CC BY-NC-SA 4.0 (non redistribué dans le dépôt) |
| Figures du rapport | dérivées de MVTec AD, CC BY-NC-SA 4.0, usage académique |
| Stable Diffusion 1.5 inpainting | CreativeML OpenRAIL-M |
| ResNet-18 (torchvision) | BSD-3-Clause |
| PyTorch, diffusers, scikit-learn, FastAPI | BSD / Apache-2.0 / BSD / MIT |

Usage local de confiance uniquement (`127.0.0.1`) : le modèle est un fichier `joblib` vérifié par empreinte SHA-256 avant chargement.
