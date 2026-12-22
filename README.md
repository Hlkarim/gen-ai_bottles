# GenAI Quality Lab

Mini-projet de Master 2 IA générative.

**Question :** des défauts synthétiques améliorent-ils la détection de défauts sur des images réelles jamais vues ?

**Cadre :** MVTec AD, catégorie `bottle`, avec seulement 12 défauts réels disponibles pour l'entraînement.

## Résultat

Non, pas de gain démontré qui vienne du modèle génératif.

| Scénario (test réel : 36 défauts, 20 normales) | AUROC |
|---|---|
| PatchCore-lite (aucun défaut, référence) | 1,000 |
| Défauts réels seuls (`real_only`) | 0,963 |
| + défauts diffusion (SD 1.5 inpainting) | 0,943 |
| + défauts VAE | 0,994 |
| + copier-coller de défauts réels (sans IA) | 0,992 |
| + augmentations classiques (sans IA) | 0,957 |

- **Diffusion :** non concluant. L'intervalle de confiance du gain est trop large pour trancher.
- **VAE :** gain non significatif après correction de Holm.
- **Copier-coller :** fait aussi bien que le VAE.
- **Raccourci :** les images VAE se distinguent des vraies images (diagnostic de raccourci à 0,997).

Détails : [rapport technique](report/rapport_technique.md).

## Contenu

```text
src/         code : données, génération (diffusion, VAE, baselines), détection, évaluation, rapport
app/         API FastAPI + page web (analyser une image, résultats, rapport, validation)
tests/       tests pytest sur images factices
notebooks/   notebook Colab, dont la version exécutée avec toutes les sorties
results/     résultats chiffrés (JSON) de l'exécution du 18/12/2026
report/      rapport technique, rapport automatique vérifié, figures
docs/        plan, spécification, architecture, décisions (ADR)
scripts/     construction du notebook et du paquet de code pour Colab
```

## Installation

Python 3.12 et [uv](https://docs.astral.sh/uv/) :

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
```

## Tests

```bash
.venv/bin/python -m pytest
.venv/bin/ruff check .
```

## Application

```bash
.venv/bin/uvicorn app.main:app --port 8000
```

Ouvrir http://127.0.0.1:8000 dans le navigateur. La documentation de l'API est sur `/docs`.

| Route | Rôle |
|---|---|
| `POST /predict` | analyse une image (PNG ou JPEG, 10 Mo max) |
| `GET /results` | résultats chiffrés |
| `GET /report` | export du rapport (Markdown) |
| `POST /report/validate` | validation humaine du rapport |

Le modèle servi est `models/detector.joblib`. Il n'est pas versionné, car trop lourd : il sort du notebook Colab.

## Relancer les expériences (Google Colab, GPU T4, environ 35 min)

```bash
scripts/make_bundle.sh
.venv/bin/python scripts/build_standalone.py 10
```

1. Ouvrir `dist/GenAI_Quality_Lab_Colab_standalone.ipynb` dans Colab, en GPU T4.
2. Lancer « Tout exécuter ».
3. Les données viennent d'une copie Hugging Face de MVTec AD, à une version figée.
4. La dernière cellule télécharge `genai_results_light.zip`. L'extraire à la racine du projet.

## Protocole

- Les partitions `train`, `train_defect`, `val` et `test` sont figées avant toute génération, avec une empreinte SHA-256.
- Aucune image de test ne sert à générer ou à entraîner. Le code le vérifie.
- Les réglages et le seuil de décision sont choisis sur `val`. Le test n'est évalué qu'une fois.
- Les comparaisons utilisent des IC bootstrap appariés, avec une correction de Holm sur les 6 comparaisons principales.
- Chaque nombre du rapport automatique renvoie à sa source JSON et est vérifié.

Graine globale : 42. Versions : `requirements*.txt`. Matériel, durées, RAM et VRAM : `results/bench.json`.

## Licences

| Ressource | Licence |
|---|---|
| MVTec AD | CC BY-NC-SA 4.0 : données non incluses dans le dépôt |
| Figures du rapport | dérivées de MVTec AD, CC BY-NC-SA 4.0, usage académique |
| Stable Diffusion 1.5 inpainting | CreativeML OpenRAIL-M |
| ResNet-18 (torchvision) | BSD-3-Clause |
| PyTorch, diffusers, scikit-learn, FastAPI | BSD / Apache-2.0 / BSD / MIT |

PatchCore (Roth et al., 2022) est réimplémenté de façon simplifiée. Aucun code n'est copié.

## Utilisation d'outils d'IA

Le développement a été assisté par Claude Code (Anthropic), sous la direction de l'étudiant. Les résultats proviennent uniquement de l'exécution réelle du notebook. L'étudiant a relu et validé le rapport. Le détail figure au § 10 du rapport technique.
