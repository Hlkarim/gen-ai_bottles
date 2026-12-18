# Décisions d'architecture (ADR)

## ADR-001 — Catégorie `bottle` de MVTec AD
- **Contexte** : il faut une catégorie publique, légère, avec plusieurs types de défauts.
- **Décision** : `bottle` (209 normales d'entraînement ; test : 20 normales, 63 défauts sur 3 types :
  `broken_large`, `broken_small`, `contamination`). Images 900×900 réduites à 256 px.
- **Conséquences** : petit volume (exécution rapide sur T4) ; peu de défauts réels, ce qui
  correspond au problème métier. Scores non comparables au benchmark officiel (nouveau découpage).

## ADR-002 — Diffusion : inpainting Stable Diffusion 1.5
- **Contexte** : diffusion obligatoire ; pas de réentraînement complet ; GPU T4 (16 Go VRAM, ~12 Go RAM).
- **Décision** : `stable-diffusion-v1-5/stable-diffusion-inpainting` (fp16) sur des images normales de
  `train`, avec des masques issus des défauts `train_defect` (rotation, échelle, translation aléatoires).
  Paramètres étudiés : graine, `num_inference_steps`, `strength`, `guidance_scale` fixé.
- **Alternatives** : SDXL Turbo (img2img rapide, mais pas de contrôle de la localisation du défaut,
  ~7 Go de poids) ; AnomalyDiffusion (meilleure qualité, mais entraînement long).
- **Conséquences** : le défaut est localisé (masque connu) ; le réalisme dépend du prompt ; licence
  CreativeML OpenRAIL-M à citer.

## ADR-003 — Seconde famille : VAE convolutionnel
- **Contexte** : deux familles requises ; GAN instable avec ~200 images.
- **Décision** : VAE conv entraîné sur `train` + `train_defect` (128 px) ; nouveaux défauts obtenus en
  échantillonnant autour de l'encodage des défauts réels (`z = μ + τ·σ·ε`), puis collés sur une image
  normale via le masque du défaut source.
- **Conséquences** : rapide, stable, entièrement reproductible ; images floues attendues (limite à analyser).

## ADR-004 — Détecteur : extracteur gelé + PatchCore-lite et régression logistique
- **Contexte** : comparer avec et sans synthétiques à protocole égal.
- **Décision** : ResNet-18 ImageNet gelé (couches 2–3). Référence non supervisée PatchCore-lite (banque
  de patchs sous-échantillonnée, distance kNN). Scénarios supervisés : régression logistique sur
  l'embedding global, poids de classe équilibrés, mêmes hyperparamètres pour tous les scénarios.
- **Conséquences** : seule la composition des données d'entraînement varie ; entraînement en secondes.

## ADR-005 — Assistant de rapport par gabarit, sans LLM payant
- **Contexte** : « affirmations vérifiables » et « aucune API payante ».
- **Décision** : gabarit Markdown rempli depuis `results/*.json` ; chaque nombre porte sa clé source ;
  `verify_report` compare chaque nombre à la valeur JSON ; statut `brouillon` jusqu'à validation humaine.
- **Alternatives** : LLM local (risque d'hallucination de chiffres, ressources) — possible extension,
  à condition de passer par `verify_report`.

## ADR-006 — Interface : FastAPI + page HTML
- **Décision** : FastAPI (validation, codes d'erreur HTTP, doc OpenAPI automatique) avec une page HTML
  minimale ; l'app charge `models/detector.joblib` exporté depuis Colab.
