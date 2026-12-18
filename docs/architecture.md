# Architecture

```mermaid
flowchart LR
  A[MVTec AD bottle<br/>data/] --> B[data.py<br/>partitions figées + hash]
  B -->|train_defect + masques| C1[generate_diffusion.py<br/>SD inpainting]
  B -->|train + train_defect| C2[generate_vae.py<br/>VAE conv]
  C1 --> Q[quality.py<br/>fidélité, diversité, mémorisation]
  C2 --> Q
  B --> F[features.py<br/>ResNet-18 gelé]
  C1 --> F
  C2 --> F
  F --> D[detect.py<br/>PatchCore-lite + régression logistique]
  D --> E[evaluate.py<br/>seuil sur val, métriques sur test, bootstrap]
  E --> R[(results/*.json)]
  Q --> R
  R --> S[report_assistant.py<br/>gabarit + vérification]
  R --> P[app/ FastAPI]
  D -->|models/detector.joblib| P
  S --> P
```

## Modules

| Module | Rôle | Dépendances lourdes |
|--------|------|---------------------|
| `src/config.py` | graines, chemins, hyperparamètres | — |
| `src/data.py` | manifeste, partitions, hash, `assert_no_test` | — |
| `src/features.py` | extraction ResNet-18 (patchs + global) | torch, torchvision |
| `src/generate_vae.py` | VAE conv 128 px, échantillonnage autour des défauts réels | torch |
| `src/generate_diffusion.py` | inpainting SD 1.5 sur images normales avec masques réels transformés | diffusers (Colab) |
| `src/detect.py` | PatchCore-lite (banque mémoire, kNN), classifieur logistique | scikit-learn |
| `src/evaluate.py` | métriques, seuil sur val, bootstrap, bench | scikit-learn |
| `src/quality.py` | métriques de qualité des synthétiques | numpy |
| `src/report_assistant.py` | rapport Markdown traçable, validation humaine | — |
| `src/pipeline.py` | orchestration (appelée par le notebook) | tout |
| `app/main.py` | API + page HTML | fastapi |

## Justification
- Séparation génération / détection / rapport : chaque étape écrit un JSON lu par la suivante,
  ce qui rend chaque nombre traçable et permet de rejouer une étape seule.
- `diffusers` est importé à la demande : les tests et l'app tournent sans GPU ni téléchargement de modèle.
- Extracteur gelé commun : la seule variable entre scénarios est la présence de données synthétiques.
