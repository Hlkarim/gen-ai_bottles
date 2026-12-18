# Spécification testable

Chaque critère porte un identifiant cité en commentaire dans les tests (`tests/`, ex. `# D3`).
Version 2 : intègre la première revue (ML, sécurité, code, tests) — voir `docs/adr/README.md` ADR-007 à 009.

## Données
- **D1** Les partitions sont créées une seule fois, avant toute génération, avec une graine fixe,
  et écrites dans `data/splits.json` avec le SHA-256 de chaque image et de chaque masque, et une
  empreinte globale calculée sur les enregistrements complets (toute altération est détectée).
- **D2** Partitions : `train` (70 % des normales d'entraînement), `train_defect` (k = 4 défauts réels par
  type), `val` (30 % des normales d'entraînement + 30 % des défauts restants), `test` (toutes les normales de
  test + 70 % des défauts restants). Aucune image (chemin ou contenu) dans deux partitions.
- **D3** Garde anti-fuite : toute génération refuse une image ou un masque de `test` (chemin absolu,
  relatif, `..`, ou même contenu) → `LeakageError`. L'étude ne reçoit aucun tableau `test_*`.
  Seuil, réglage de génération et modèle servi sont choisis sur `val`. Le `test` est évalué une seule fois
  (fichier verrou `results/.test_lock.json`).
- **D4** Les masques `ground_truth` ne sont lus que pour `train_defect`.

## Génération
- **G1** Deux familles : diffusion (inpainting Stable Diffusion 1.5, région recomposée sur l'original) et
  VAE convolutionnel ; défauts placés sur la bouteille (disque central). Contrôles « normales synthétiques »
  (même procédé, sans défaut, label 0) et baselines sans IA générative (copier-coller, augmentation).
- **G2** Même graine + mêmes paramètres ⇒ mêmes pixels (testé sur CPU ; la diffusion fp16 sur GPU n'est pas
  bit-à-bit déterministe, limite documentée).
- **G3** L'étude croise chaque réglage (étapes × force ; température) avec chaque graine ; la sélection se fait
  sur la moyenne des graines. Chaque image synthétique a un enregistrement (famille, label, graine, étapes,
  force, étapes effectives, température, sources, masque, SHA-256) dans `results/synthetic_manifest.json`.

## Détection
- **E1** Même extracteur gelé (ResNet-18 ImageNet, couches 2–3, 384 dimensions) pour tous les scénarios.
- **E2** Scénarios : `patchcore` (référence non supervisée, coreset glouton), `real_only`, `real_plus_<famille>`,
  `synth_only_<famille>`, `real_plus_<famille>_ctrl` (+ normales synthétiques), `real_plus_copypaste`,
  `real_plus_augment` (même nombre d'images que l'ensemble synthétique sélectionné).
- **E3** Métriques sur le même `test` réel : AUROC, AP, F1, précision, rappel (seuil de Youden fixé sur `val`),
  IC 95 % par bootstrap stratifié, différence appariée d'AUROC vs `real_only`, correction de Holm.
  **Question principale pré-déclarée** : contrastes appariés `real_plus_<f>` vs `real_only`, vs
  `real_plus_copypaste` et vs `real_plus_augment` (Holm sur ces 6) ; le gain n'est attribuable au modèle
  génératif que s'il bat aussi les deux baselines. Analyse par run : Δ AUROC test de chaque run avec IC
  bootstrap joint de la moyenne par famille. Diagnostic de raccourci : AUROC en validation croisée groupée
  par image source (GroupKFold) entre normales synthétiques (réglage retenu) et normales réelles.
- **E4** Durée, RAM, VRAM et matériel enregistrés dans `results/bench.json`.

## Qualité des images synthétiques (embeddings centrés sur la moyenne des normales d'entraînement)
- **Q1** Fidélité : distance cosinus au plus proche défaut réel `train_defect`.
- **Q2** Diversité : distance cosinus moyenne entre paires synthétiques.
- **Q3** Similarité à la source : part des synthétiques quasi identiques à leur image normale source (seuil
  calibré = quantile 0,99 de la similarité entre normales réelles).

## Assistant de rapport
- **R1** Le rapport est produit à partir de `results/*.json` uniquement (gabarit, pas d'API payante).
- **R2** Chaque nombre du rapport est relié à une clé de métrique ; `verify_report` échoue sinon (y compris NaN).
- **R3** Le rapport est un brouillon tant qu'un humain ne l'a pas validé (nom + horodatage + décision) ;
  une approbation est refusée si `verify_report` signale un problème.
- **R4** Conclusion par règle avec marge de non-infériorité m = 0,05 d'AUROC : amélioration / dégradation
  significative, effet négligeable démontré (IC dans ±m), ou non concluant.

## Application
- **A1** `POST /predict` accepte PNG/JPEG ≤ 10 Mo (≤ 16 Mpx) et renvoie score, décision, seuil, scénario.
- **A2** Erreurs explicites : 400 vide/corrompu, 413 trop gros ou trop de pixels, 415 type non PNG/JPEG
  (octets magiques), 422 champ manquant, 503 modèle absent/corrompu/empreinte invalide ou serveur occupé.
- **A3** `GET /results`, `GET /report` (Markdown), `POST /report/validate`.
- **A4** Aucun chemin fourni par l'utilisateur n'est utilisé pour écrire sur disque ; usage local (127.0.0.1).
