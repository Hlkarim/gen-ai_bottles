# Spécification testable

Chaque critère porte un identifiant cité dans les tests (`tests/`) ou dans `results/`.

## Données
- **D1** Les partitions sont créées une seule fois, avant toute génération, avec une graine fixe,
  et écrites dans `data/splits.json` avec le SHA-256 de chaque fichier et une empreinte globale.
- **D2** Partitions : `train` (normales), `train_defect` (k défauts réels par type, k=4),
  `val` (normales + défauts), `test` (normales + défauts). Aucune image dans deux partitions.
- **D3** Garde anti-fuite : toute fonction de génération ou d'entraînement refuse un chemin de `test`
  (`LeakageError`). Le seuil de décision et les paramètres de génération sont choisis sur `val` seulement.
- **D4** Les masques `ground_truth` ne sont lus que pour `train_defect`.

## Génération
- **G1** Deux familles : diffusion (inpainting Stable Diffusion) et VAE convolutionnel.
- **G2** Même graine + mêmes paramètres ⇒ mêmes images (déterminisme testé sur CPU).
- **G3** L'étude couvre graine, nombre d'étapes et force (`strength`) ; chaque image synthétique a un
  enregistrement (famille, graine, étapes, force, image source, masque) dans `results/synthetic_manifest.json`.

## Détection
- **E1** Même extracteur (ResNet-18 ImageNet, gelé) pour tous les scénarios.
- **E2** Scénarios : `patchcore` (référence non supervisée), `real_only` (normales + défauts réels k-shot),
  `real_plus_<famille>` (idem + synthétiques), `synth_only_<famille>`.
- **E3** Métriques sur le même `test` réel : AUROC, AP, F1, précision, rappel (seuil fixé sur `val`),
  IC 95 % par bootstrap, différence appariée d'AUROC vs `real_only`.
- **E4** Durée, RAM, VRAM et matériel enregistrés dans `results/bench.json`.

## Qualité des images synthétiques
- **Q1** Fidélité : distance de l'embedding synthétique au plus proche défaut réel `train_defect`.
- **Q2** Diversité : distance cosinus moyenne entre paires synthétiques.
- **Q3** Mémorisation : part des synthétiques quasi identiques (cosinus > 0,98) à leur image source.

## Assistant de rapport
- **R1** Le rapport est produit à partir de `results/*.json` uniquement (gabarit, pas d'API payante).
- **R2** Chaque nombre du rapport est relié à une clé de métrique ; `verify_report` échoue sinon.
- **R3** Le rapport est un brouillon tant qu'un humain ne l'a pas validé (nom + horodatage + décision).

## Application
- **A1** `POST /predict` accepte PNG/JPEG ≤ 10 Mo et renvoie score, décision, scénario.
- **A2** Erreurs explicites : fichier vide, mauvais type, image corrompue, image trop grande (bombe de
  décompression), modèle absent (503).
- **A3** `GET /results`, `GET /report` (Markdown), `POST /report/validate`.
- **A4** Aucun chemin fourni par l'utilisateur n'est utilisé pour écrire sur disque.
