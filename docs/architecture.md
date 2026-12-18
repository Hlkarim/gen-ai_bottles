# Architecture

```mermaid
flowchart LR
  A[MVTec AD bottle<br/>data/ hors git] --> B[data.py<br/>partitions figées + SHA-256<br/>garde anti-fuite]
  B -->|train + masques train_defect| C1[generate_diffusion.py<br/>inpainting SD 1.5]
  B -->|train + train_defect| C2[generate_vae.py<br/>VAE conv]
  B -->|train + train_defect| C3[augment.py<br/>baselines copier-coller, augmentation]
  C1 & C2 & C3 --> M[(results/synthetic_manifest.json)]
  B --> F[features.py<br/>ResNet-18 gelé]
  C1 & C2 & C3 --> F
  F --> D[detect.py<br/>PatchCore-lite + régression logistique]
  F --> ST[pipeline.py stage_study<br/>sélection des réglages sur val]
  ST --> AN[analysis.py + evaluate.py<br/>seuil sur val, test unique verrouillé,<br/>bootstrap, Holm, raccourci]
  D --> AN
  F --> Q[quality.py<br/>fidélité, diversité, mémorisation]
  AN --> R[(results/*.json)]
  Q --> R
  R --> S[report_assistant.py<br/>gabarit + verify_report]
  S --> P[app/ FastAPI + security.py<br/>predict, results, report, validate]
  D -->|models/detector.joblib + .sha256| P
  P --> V[(report/validation.json<br/>validation humaine)]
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
| `src/augment.py` | baselines sans IA générative (copier-coller, augmentation), géométrie des masques | numpy |
| `src/analysis.py` | évaluation finale (test unique), contrastes, Holm, analyse par run, raccourci, qualité | scikit-learn |
| `src/report_assistant.py`, `report_core.py`, `report_extra.py` | rapport Markdown traçable, vérification, validation humaine | — |
| `src/pipeline.py` | orchestration (appelée par le notebook) | tout |
| `app/main.py`, `app/security.py` | API + page HTML ; contrôle des fichiers envoyés | fastapi, Pillow |

## Justification
- Séparation génération / détection / rapport : chaque étape écrit un JSON lu par la suivante,
  ce qui rend chaque nombre traçable et permet de rejouer une étape seule.
- `diffusers` est importé à la demande : les tests et l'app tournent sans GPU ni téléchargement de modèle.
- Extracteur gelé commun : la seule variable entre scénarios est la présence de données synthétiques.
- Baselines sans IA générative au même format que les générateurs : un gain n'est attribué au modèle
  génératif que s'il bat aussi ces témoins (ADR-007).
- Test isolé : la sélection (`stage_study`) ne voit que `val` ; le test n'est lu qu'une fois par
  `analysis.py`, derrière un fichier verrou.
- API locale (127.0.0.1) : contrôle des fichiers envoyés (signature, type PNG/JPEG, 10 Mo, 16 Mpx), modèle vérifié par
  SHA-256 avant chargement, verrous et sémaphore pour les accès concurrents (ADR-006, ADR-009).
- Rapport : chaque nombre porte sa clé JSON et la validation humaine est liée à l'empreinte du rapport ;
  si les résultats changent, le statut passe à « stale ».
