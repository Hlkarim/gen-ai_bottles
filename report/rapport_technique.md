# Les défauts synthétiques améliorent-ils la détection de défauts réels ? Étude contrôlée sur MVTec AD `bottle`

**Rapport technique — mini-projet « GenAI Quality Lab » (Master 2, IA générative)**

**Binôme : Merouane RAHMOUN et Abdelkarim HADDAD**

Expériences exécutées sur Google Colab le 2026-12-18 (`results/run_info.json`). Tous les nombres proviennent des fichiers `results/*.json` ; leur provenance est donnée en annexe A. Les figures sont extraites du notebook exécuté (`notebooks/GenAI_Quality_Lab_Colab_standalone_execute.ipynb`). Le rapport automatique `report/report.md` a été relu et validé par le binôme, en dernier lieu le 2026-12-23 (§ 10).

---

## Résumé

Ce mini-projet évalue si des défauts synthétiques améliorent la détection de défauts sur des images réelles inédites de la catégorie `bottle` de MVTec AD, lorsque seuls 12 défauts réels sont disponibles. Deux familles sont comparées : inpainting Stable Diffusion 1.5 et VAE convolutionnel. Les partitions sont figées avant toute génération ; le test réel (36 défauts, 20 normales) est évalué une seule fois. Aucun des six contrastes pré-déclarés n'est significatif après correction de Holm. La diffusion est non concluante (Δ AUROC vs `real_only` = -0,019, IC 95 % [-0,108 ; 0,051]). Le VAE améliore l'AUROC selon l'IC (Δ = 0,032 [0,003 ; 0,071]), mais il est équivalent à une baseline copier-coller (Δ = 0,003 [-0,006 ; 0,017]) et ses images sont presque parfaitement séparables des images réelles (AUROC de raccourci 0,997). Ce gain n'est donc pas attribuable au modèle génératif. La référence non supervisée PatchCore-lite atteint une AUROC de 1,000 sans aucun défaut.

---

## 1. Problématique

Une entreprise dispose de nombreuses images de produits conformes et de peu d'exemples de défauts. L'énoncé demande si des données synthétiques améliorent réellement la détection de défauts sur des images réelles inédites, et précise qu'une réponse négative démontrée rigoureusement est recevable.

Le projet retient la catégorie `bottle` de MVTec AD (ADR-001). Le test d'origine contient trois types de défauts : `broken_large`, `broken_small` et `contamination`. La rareté des défauts est simulée en ne donnant au détecteur supervisé que k = 4 défauts réels par type. Deux familles génératives sont étudiées : la diffusion (obligatoire), par inpainting Stable Diffusion 1.5, et un VAE convolutionnel.

La question est opérationnalisée par une règle déclarée avant l'exécution (`docs/spec.md`, E3 et R4). Un scénario `real_plus_<famille>` (défauts réels + défauts synthétiques) est comparé, sur le même test réel, à `real_only` et à deux baselines sans IA générative de même taille : `real_plus_copypaste` et `real_plus_augment`. Un gain n'est attribuable au modèle génératif que s'il bat aussi ces deux baselines. Le verdict repose sur l'IC 95 % de la différence appariée d'AUROC et sur une marge m = 0,05 : amélioration (IC entièrement > 0), dégradation (IC entièrement < 0), effet négligeable démontré (IC inclus dans [-m ; m]), sinon non concluant.

## 2. Données et protocole

### 2.1 Source des données

Les images proviennent du miroir Hugging Face `foersben/mvtec-ad`, à une révision figée, et non du site officiel MVTec (`results/data_source.json`). Les effectifs ont été vérifiés : 209 normales d'entraînement, 83 images de test et 63 masques, ce qui correspond aux effectifs décrits dans l'ADR-001 (20 normales et 63 défauts au test). Licence : CC BY-NC-SA 4.0 ; les données ne sont pas versionnées. Les images 900×900 sont réduites à 256 px.

Les images sont des vues de dessus de goulots de bouteilles. Les trois types de défauts sont les suivants : `broken_large` (large partie du goulot cassée), `broken_small` (petit éclat sur le bord) et `contamination` (corps étranger ou dépôt à l'intérieur). Les contraintes métier sont les suivantes. Les défauts sont rares et coûteux à collecter. Un défaut manqué (faux négatif) coûte plus cher qu'une fausse alarme. Une contamination peut être très discrète (figure 4b). Le contrôle doit être reproductible et explicable.

![Figure 0a](figures/fig0a_normales_train.png)

![Figure 0b](figures/fig0b_defauts_train_defect.png)

**Figure 0 — Données réelles.** En haut, normales de `train`. En bas, les 12 défauts réels de `train_defect`, seuls défauts disponibles pour l'entraînement et la génération.

### 2.2 Partitions

Les partitions sont créées une seule fois, avant toute génération, avec la graine 42. Elles sont écrites dans `data/splits.json` avec l'empreinte SHA-256 de chaque image et de chaque masque, et une empreinte globale (`e439d3a5…0863b48`).

| Partition | Contenu (spec D2) | Effectif |
|---|---|---|
| `train` | 70 % des normales d'entraînement | 146 |
| `train_defect` | k = 4 défauts réels par type (3 types) | 12 |
| `val` | 30 % des normales d'entraînement + 30 % des défauts restants | 78 (63 normales, 15 défauts) |
| `test` | toutes les normales de test + 70 % des défauts restants | 56 (20 normales, 36 défauts) |

Le dossier `train/` de MVTec ne contient que des normales. Les défauts de `train_defect` et de `val` sont donc tirés du dossier `test/` d'origine ; le manifeste synthétique référence ainsi des sources `data/bottle/test/...`. Par construction (D2), aucune image (chemin ou contenu) n'appartient à deux partitions.

### 2.3 Garde anti-fuite et test unique

- Toute génération refuse une image ou un masque de `test` (chemin absolu, relatif, avec `..`, ou contenu identique) et lève `LeakageError` (D3). L'étude des paramètres ne reçoit aucun tableau de test.
- Les masques `ground_truth` ne sont lus que pour `train_defect` (D4).
- Le seuil, le réglage de génération et le modèle servi sont choisis sur `val`. Le test n'est évalué qu'une fois ; un fichier verrou (`results/.test_lock.json`) l'impose.
- Chaque image synthétique a un enregistrement dans `results/synthetic_manifest.json` (famille, label, graine, paramètres, sources, masque, SHA-256) : 540 enregistrements, dont 360 pour la diffusion, 120 pour le VAE et 60 pour les deux baselines ; 120 portent le label 0 (contrôles).

## 3. Méthodes

### 3.1 Générateurs

**Diffusion (ADR-002).** Le modèle `stable-diffusion-v1-5/stable-diffusion-inpainting` (fp16) est appliqué à des images normales de `train`. Les masques proviennent des défauts de `train_defect`, avec rotation, échelle et translation aléatoires, et un centroïde placé sur la bouteille. Seule la région masquée, adoucie, est recomposée sur l'original. Le `safety_checker` est désactivé (il produisait des images noires silencieuses) et les sorties dégénérées sont rejetées. Le `guidance_scale` est fixé. La grille croise `num_inference_steps` ∈ {10, 20, 40}, `strength` ∈ {0,6 ; 0,8 ; 1,0} et la graine ∈ {0, 1, 2}, soit 27 runs de 10 images. Le nombre d'étapes réellement exécutées (`effective_steps`) dépend de la force, par exemple 16 pour 20 étapes à 0,8. Ce choix localise le défaut (masque connu) sans réentraînement. SDXL Turbo a été écarté (pas de contrôle de la localisation) ; AnomalyDiffusion aussi (entraînement long).

**VAE convolutionnel (ADR-003).** Le VAE (128 px) est entraîné sur `train` + `train_defect`. De nouveaux défauts sont obtenus en échantillonnant autour de l'encodage des défauts réels, `z = μ + τ·σ·ε`, avec τ ∈ {0,5 ; 1,0 ; 1,5} et trois graines, soit 9 runs de 10 images. Le défaut décodé est collé sur une image normale via le masque du défaut source. Le GAN a été écarté car instable avec environ 200 images.

### 3.2 Contrôles et baselines (ADR-007)

- **Contrôles** : « normales synthétiques » produites par le même procédé sans défaut, avec le label 0. Elles alimentent les scénarios `real_plus_<f>_ctrl` (10 normales synthétiques pour la diffusion, 30 pour le VAE) et le diagnostic de raccourci.
- **Baselines sans IA générative** : `copypaste` (copier-coller de régions de défaut réelles) et `augment` (augmentations classiques des défauts réels). Elles utilisent les mêmes graines et la même taille que l'ensemble synthétique retenu (30 images).

### 3.3 Détecteurs (ADR-004)

Tous les scénarios partagent le même extracteur gelé : ResNet-18 ImageNet, couches 2–3, 384 dimensions (E1). Seule la composition des données d'entraînement varie.

- **PatchCore-lite** : banque de patchs construite sur les 146 normales de `train`, sous-échantillonnée par coreset glouton, score par distance kNN. Cette référence n'utilise aucun défaut et ne peut pas exploiter les données synthétiques.
- **Scénarios supervisés** : régression logistique sur l'embedding global, poids de classe équilibrés, hyperparamètres identiques. Tous utilisent les 146 normales. `real_only` ajoute les 12 défauts réels ; `real_plus_<f>` ajoute en plus 30 images synthétiques ; `synth_only_<f>` remplace les défauts réels par ces 30 images.

### 3.4 Métriques

L'AUROC est la métrique principale : elle ne dépend ni d'un seuil ni de la prévalence, qui diffère entre la validation et le test. L'AP, le F1, la précision et le rappel sont aussi rapportés. Les trois dernières dépendent d'un seuil fixé sur `val` au point milieu selon la règle de Youden (`youden_midpoint_on_val`). (Le gabarit du rapport automatique mentionnait à tort une « maximisation du F1 » dans la version générée sur Colab ; il a été corrigé et `report/report.md` régénéré à partir des mêmes JSON, vérification automatique sans écart.)

### 3.5 Statistiques (ADR-008)

- IC 95 % par bootstrap stratifié apparié sur le test : 1000 rééchantillonnages, graine 42.
- Différence appariée d'AUROC ; p bilatéral estimé par bootstrap (proxy), corrigé par Holm sur les 6 contrastes primaires.
- Analyse par run : Δ AUROC sur le test de chaque run de génération par rapport à `real_only`, puis moyenne par famille avec un IC bootstrap joint.
- Diagnostic de raccourci : AUROC d'un classifieur qui sépare normales synthétiques de contrôle et normales réelles, en validation croisée GroupKFold(5) groupée par image source. Il est mesuré au réglage retenu (diffusion : 20 étapes, force 0,8 ; VAE : z = μ). Au-delà de 0,7, un raccourci est jugé probable.
- Qualité (Q1–Q3), dans l'espace des embeddings centrés sur la moyenne des normales d'entraînement : fidélité = distance cosinus au plus proche défaut réel (plus bas = plus proche) ; diversité = distance cosinus moyenne entre paires ; part des synthétiques quasi identiques à leur normale source (seuil = quantile 0,99 de la similarité entre normales réelles).

### 3.6 Assistant de rapport et application

L'assistant (ADR-005) remplit un gabarit Markdown à partir de `results/*.json`, sans LLM. Ce choix est délibéré. L'énoncé exige des affirmations vérifiables. Un gabarit déterministe ne peut pas inventer de chiffre. Les conclusions sont dérivées de règles déclarées avant l'exécution (marge m, IC, Holm, seuil de raccourci), et non rédigées librement. Un LLM local pourrait reformuler le texte, mais chaque nombre devrait alors repasser par `verify_report`. L'assistant ne se limite pas à un rapport statique. Il génère le rapport à partir des résultats effectivement obtenus. Il interprète chaque comparaison : amélioration, dégradation, effet négligeable ou non concluant, et si le gain est attribuable ou non au générateur. Il formule aussi des recommandations (§ 12 du rapport automatique). Chacune est déclenchée par un résultat mesuré et cite son chiffre source vérifié. Exemples : plafond de la référence, raccourci de génération, baseline aussi performante qu'un générateur, IC trop large, images synthétiques trop proches de leur source. Chaque nombre porte sa clé source, et `verify_report` compare chaque nombre à la valeur JSON. Le rapport reste un brouillon tant qu'un humain ne l'a pas validé. L'application FastAPI (ADR-006, ADR-009) expose `POST /predict`, `GET /results`, `GET /report` et `POST /report/validate`, avec des codes d'erreur explicites. Le scénario servi est `patchcore`.

### 3.7 Architecture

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

**Figure A — Architecture du prototype.** Chaque étape écrit un JSON lu par l'étape suivante. Tout nombre du rapport est ainsi traçable, et chaque étape peut être rejouée seule. Les trois générateurs (diffusion, VAE, baselines) partagent le même format de sortie et le même extracteur gelé : la seule variable entre scénarios est l'ensemble d'entraînement. La sélection ne voit que `val` ; le test n'est lu qu'une fois, derrière un verrou. L'API, locale, vérifie les fichiers envoyés et l'empreinte du modèle. Détails et justification : `docs/architecture.md` et ADR-001 à ADR-009.

## 4. Résultats

### 4.1 Tous les scénarios sur le test réel

Test : 36 défauts, 20 normales. Le seuil est fixé sur `val`.

**Tableau 1 — Performances sur le test réel.**

| Scénario | AUROC [IC 95 %] | AP | F1 | Précision | Rappel |
|---|---|---|---|---|---|
| `patchcore` | 1,000 [1,000 ; 1,000] | 1,000 | 0,971 | 1,000 | 0,944 |
| `real_only` | 0,963 [0,911 ; 0,996] | 0,981 | 0,896 | 0,968 | 0,833 |
| `real_plus_diffusion` | 0,943 [0,865 ; 0,996] | 0,976 | 0,800 | 1,000 | 0,667 |
| `synth_only_diffusion` | 0,815 [0,686 ; 0,921] | 0,920 | 0,780 | 1,000 | 0,639 |
| `real_plus_diffusion_ctrl` | 0,954 [0,881 ; 1,000] | 0,982 | 0,839 | 1,000 | 0,722 |
| `real_plus_vae` | 0,994 [0,979 ; 1,000] | 0,997 | 0,941 | 1,000 | 0,889 |
| `synth_only_vae` | 1,000 [1,000 ; 1,000] | 1,000 | 0,892 | 1,000 | 0,806 |
| `real_plus_vae_ctrl` | 0,944 [0,875 ; 0,994] | 0,974 | 0,896 | 0,968 | 0,833 |
| `real_plus_copypaste` | 0,992 [0,972 ; 1,000] | 0,995 | 0,925 | 1,000 | 0,861 |
| `real_plus_augment` | 0,957 [0,900 ; 0,994] | 0,980 | 0,928 | 0,970 | 0,889 |

### 4.2 Question principale : contrastes pré-déclarés

Δ = AUROC(A) − AUROC(B) sur le test. Les p sont un proxy bootstrap calculé sur le test seul : la variance de génération et d'entraînement n'y est pas incluse. Le verdict R4 repose sur l'IC.

**Tableau 2 — Contrastes primaires (famille de Holm, 6 contrastes).**

| A | B | Δ AUROC [IC 95 %] | p bilatéral | p Holm | Verdict R4 |
|---|---|---|---|---|---|
| `real_plus_diffusion` | `real_only` | -0,019 [-0,108 ; 0,051] | 0,684 | 1,000 | non concluant |
| `real_plus_diffusion` | `real_plus_copypaste` | -0,049 [-0,131 ; 0,006] | 0,118 | 0,472 | non concluant |
| `real_plus_diffusion` | `real_plus_augment` | -0,014 [-0,106 ; 0,065] | 0,804 | 1,000 | non concluant |
| `real_plus_vae` | `real_only` | 0,032 [0,003 ; 0,071] | 0,024 | 0,120 | amélioration (IC), non significative après Holm |
| `real_plus_vae` | `real_plus_copypaste` | 0,003 [-0,006 ; 0,017] | 0,842 | 1,000 | effet négligeable démontré |
| `real_plus_vae` | `real_plus_augment` | 0,037 [0,006 ; 0,090] | 0,018 | 0,108 | amélioration (IC), non significative après Holm |

Aucun p ajusté n'est inférieur à 0,05. Pour la diffusion, les trois IC contiennent 0 et débordent de la marge : aucune conclusion n'est possible, ni dans le sens d'un gain ni dans celui d'une équivalence. Pour le VAE, l'IC non ajusté exclut 0 face à `real_only` et face à `real_plus_augment`, mais l'effet est équivalent, dans la marge, à celui de la baseline copier-coller. Selon la règle pré-déclarée, le gain du VAE sur `real_only` n'est donc pas attribuable au modèle génératif.

### 4.3 Différences exploratoires par rapport à `real_only`

Ces contrastes ne font pas partie de la famille primaire. Leurs p ne sont pas ajustés.

**Tableau 3 — Δ AUROC vs `real_only` (bootstrap apparié).**

| Scénario | Δ [IC 95 %] | p bilatéral | Lecture R4 |
|---|---|---|---|
| `patchcore` | 0,037 [0,004 ; 0,089] | 0,024 | amélioration |
| `synth_only_diffusion` | -0,147 [-0,289 ; -0,033] | 0,002 | dégradation |
| `real_plus_diffusion_ctrl` | -0,008 [-0,093 ; 0,058] | 0,898 | non concluant |
| `synth_only_vae` | 0,037 [0,004 ; 0,089] | 0,024 | amélioration |
| `real_plus_vae_ctrl` | -0,018 [-0,047 ; 0,004] | 0,176 | effet négligeable |
| `real_plus_copypaste` | 0,029 [0,001 ; 0,069] | 0,040 | amélioration |
| `real_plus_augment` | -0,006 [-0,031 ; 0,014] | 0,610 | effet négligeable |

### 4.4 Analyse par run (tous les runs)

**Tableau 4 — Δ AUROC test de chaque run vs `real_only`, agrégé par famille.**

| Famille | Runs | Δ moyen [IC 95 %] | Écart-type | Min | Max | Part positive | Δ du réglage retenu |
|---|---|---|---|---|---|---|---|
| `diffusion` | 27 | -0,030 [-0,079 ; 0,025] | 0,042 | -0,096 | 0,032 | 0,333 | -0,027 |
| `vae` | 9 | 0,023 [0,002 ; 0,055] | 0,006 | 0,015 | 0,029 | 1,000 | 0,023 |
| `copypaste` | 3 | 0,019 [0,000 ; 0,045] | 0,006 | 0,013 | 0,024 | 1,000 | 0,019 |
| `augment` | 3 | -0,001 [-0,016 ; 0,012] | 0,000 | -0,001 | -0,001 | 0,000 | -0,001 |

Le Δ moyen agrège **tous** les réglages et toutes les graines de la famille (27 runs pour la diffusion, 9 pour le VAE), et pas seulement le réglage retenu. La dernière colonne (Δ du réglage retenu) n'a pas d'IC dans `metrics.json`. Elle ne peut donc pas servir à conclure.

Pour la diffusion, l'effet moyen est négatif et l'IC contient 0. Un tiers des runs seulement améliore l'AUROC, et la dispersion entre runs est forte (de -0,096 à 0,032). Le VAE améliore l'AUROC dans tous ses runs, avec un gain moyen du même ordre que celui du copier-coller (0,023 contre 0,019). Aucun contraste direct VAE vs copier-coller n'est calculé au niveau des runs.

### 4.5 Étude des paramètres sur la validation et effet plafond

La validation contient 15 défauts et 63 normales. L'AUROC de validation de `real_only` vaut déjà 1,000 (`study.baseline_val_auroc`).

**Tableau 5 — Diffusion : moyenne sur 3 graines par réglage (validation).**

| Étapes | Force | Étapes effectives | AUROC val moy. | Écart-type | Δ val moy. |
|---|---|---|---|---|---|
| 10 | 0,6 | 6 | 0,998 | 0,001 | -0,002 |
| 10 | 0,8 | 8 | 0,999 | 0,001 | -0,001 |
| 10 | 1,0 | 10 | 0,996 | 0,006 | -0,004 |
| 20 | 0,6 | 12 | 0,998 | 0,002 | -0,002 |
| **20** | **0,8** | **16** | **1,000** | 0,000 | 0,000 |
| 20 | 1,0 | 20 | 0,996 | 0,007 | -0,004 |
| 40 | 0,6 | 24 | 0,997 | 0,004 | -0,003 |
| 40 | 0,8 | 32 | 1,000 | 0,000 | 0,000 |
| 40 | 1,0 | 40 | 0,997 | 0,005 | -0,003 |

Pour le VAE, les trois températures (0,5 ; 1,0 ; 1,5) donnent toutes une AUROC de validation moyenne de 1,000 avec un écart-type de 0,000. Il en va de même pour `copypaste` et `augment`.

Les valeurs ne sont donc pas toutes égales à 1,0. Elles sont toutefois toutes au plafond ou juste en dessous, et aucun réglage ne dépasse `real_only` : le Δ val moyen est ≤ 0 partout. Il en découle trois conséquences.

1. **La sélection est peu informative.** Pour le VAE, les trois températures sont ex aequo ; le réglage retenu (τ = 0,5) est le premier de la grille. Pour la diffusion, deux réglages sont ex aequo à 1,000 (20/0,8 et 40/0,8) ; le retenu (20 étapes, force 0,8, 16 étapes effectives) est le premier dans l'ordre de la grille. Le choix observé est cohérent avec un repli sur l'ordre de la grille, et non avec une préférence mesurée. Les réglages « retenus » (étapes et force pour la diffusion, température pour le VAE) ne sont donc pas éclairés par la validation. Précision : toutes les valeurs ne valent pas 1,0. Sept des neuf réglages de diffusion sont légèrement sous 1,000, avec un Δ val moyen négatif. La sélection de la diffusion revient donc à départager deux ex aequo, et non à prendre le tout premier réglage de la grille (10 étapes, force 0,6).
2. **Les effets de la graine, du nombre d'étapes et de la force ne sont pas interprétables sur la validation.** Les écarts entre réglages sont de quelques millièmes d'AUROC. Tout au plus, les réglages à force 1,0 ont des moyennes parmi les plus basses (0,996 à 0,997) et les écarts-types entre graines les plus élevés (0,005 à 0,007). Sur le test, la variabilité entre runs de diffusion est bien plus marquée (écart-type 0,042), ce que la validation saturée ne permet pas de voir.
3. **Un gain ne peut pas être détecté sur la validation**, puisque la référence y est déjà parfaite. L'analyse par run sur le test, menée sur tous les runs (27 pour la diffusion, 9 pour le VAE) et pré-déclarée dans l'ADR-008, est donc l'évidence la plus informative sur l'effet des paramètres et des graines. Le seuil de décision est lui aussi fixé sur une validation parfaitement séparée, ce qui limite sa transférabilité (§ 5).

Le modèle servi (`patchcore`) a lui aussi été choisi parmi des scénarios dont plusieurs atteignent une AUROC de validation de 1,000. Seul `synth_only_diffusion` est en dessous, à 0,932.

![Figure 1a](figures/fig1a_etude_parametres.png)

**Figure 1a — Étude des paramètres sur la validation.** À gauche, diffusion : AUROC de validation selon la force, pour 10, 20 et 40 étapes (moyenne ± écart-type sur 3 graines ; tirets : `real_only`). Au centre, VAE : AUROC selon la température. À droite, effet de la graine : Δ AUROC de validation de chaque run par rapport à `real_only`. Tous les points sont à 1,000 ou juste en dessous (≥ 0,988) : la validation est saturée.

![Figure 1b](figures/fig1b_etapes_effectives.png)

**Figure 1b — Diffusion : AUROC de validation de chaque run selon le nombre d'étapes effectives** (`steps × strength`). Aucune tendance nette ; les écarts restent de l'ordre du centième.

### 4.6 Qualité des images synthétiques

**Tableau 6 — Qualité de l'ensemble retenu (30 images par famille).**

| Famille | Fidélité (dist. au défaut réel le plus proche, ↓) | Diversité | Part quasi identique à la source | Similarité moyenne à la source |
|---|---|---|---|---|
| `diffusion` | 0,811 | 0,993 | 0,933 | 0,835 |
| `vae` | 0,472 | 0,551 | 0,133 | 0,291 |
| `copypaste` | 0,386 | 0,573 | 0,133 | 0,336 |
| `augment` | 0,258 | 0,626 | 0,867 | 0,718 |

Seuil de quasi-identité : 0,522. Les images de diffusion sont les plus éloignées des défauts réels. Elles restent quasi identiques à leur normale source dans 93 % des cas (0,933). Dans l'espace des descripteurs, le défaut inpainté modifie donc peu l'image : la recomposition ne touche que la région masquée, et le descripteur global dilue une petite région. La diversité élevée de la diffusion (0,993) est à interpréter avec prudence. Dans un espace centré sur la moyenne des normales, des images proches des normales ont des résidus de faible norme, dont l'orientation peut être dispersée. Il s'agit d'une hypothèse, non testée ici.

**Figure 2 — Exemples d'images synthétiques produites lors de l'exécution.** Les titres donnent le type de défaut source et le réglage.

![Figure 2a](figures/fig2a_diffusion.png)

*2a — Diffusion (10 étapes, force 0,6).* Les défauts inpaintés sont à peine visibles : la bouteille reste presque identique à sa source, ce qui rejoint la part quasi identique de 0,933 mesurée plus haut.

![Figure 2b](figures/fig2b_vae.png)

*2b — VAE (τ = 0,5).* Le défaut est nettement visible, mais flou et en damier, avec des bords de collage marqués.

![Figure 2c](figures/fig2c_controle_vae.png)

*2c — Contrôles VAE (label 0).* Le même artefact de texture apparaît sans défaut. C'est cette signature qui explique l'AUROC de raccourci de 0,997 (§ 4.7).

![Figure 2d](figures/fig2d_copypaste.png)

*2d — Baseline copier-coller.* Régions de défauts réels recollées. Certaines contaminations débordent de la bouteille : c'est un échec de placement.

![Figure 2e](figures/fig2e_augment.png)

*2e — Baseline augmentation classique* (rotations, retournements, couleur).

![Figure 2f](figures/fig2f_diffusion_reussites_echecs.png)

*2f — Diffusion : réussites et échecs.* Les quatre premières images sont les plus proches d'un défaut réel dans l'espace des descripteurs ; les quatre dernières en sont les plus éloignées. Les réussites restent discrètes. Les échecs sont visuellement indiscernables d'une bouteille normale : l'inpainting a « réparé » la région au lieu d'y créer un défaut.

![Figure 2g](figures/fig2g_vae_reussites_echecs.png)

*2g — VAE : réussites et échecs, selon le même critère.* Les images les plus proches des défauts réels ont de grandes zones floues. Les plus éloignées ont de petits défauts qui ne ressemblent à aucun défaut réel.

Constat visuel : aucune famille ne produit de défauts à la fois réalistes et variés. La diffusion est réaliste mais produit peu de défauts. Le VAE produit des défauts visibles mais porteurs d'artefacts. Ce constat est qualitatif et ne remplace pas les mesures : l'énoncé rappelle que la qualité visuelle ne constitue pas une preuve d'efficacité.

![Figure 3](figures/fig3_perte_vae.png)

**Figure 3 — Perte d'entraînement du VAE par époque (150 époques).** La perte reste basse et stable, puis présente un pic d'instabilité ponctuel vers l'époque 143 (environ 1,7·10⁶). Elle redescend ensuite. Le modèle utilisé est celui de la dernière époque, sans écrêtage du gradient ni sauvegarde du meilleur état. Ce pic n'est pas expliqué ici (une divergence passagère de la log-variance est probable). Il est signalé comme limite (§ 6).

### 4.7 Diagnostic de raccourci

| Famille | AUROC normales synthétiques vs réelles | Mesuré sur |
|---|---|---|
| `diffusion` | 0,645 | normales de contrôle à 20 étapes, force 0,8 ; GroupKFold(5) |
| `vae` | 0,997 | normales de contrôle à z = μ ; GroupKFold(5) |

Le seuil pré-déclaré est 0,7. Pour le VAE, une AUROC de 0,997 signifie que les images synthétiques sont presque parfaitement séparables des images réelles, même sans défaut. Le procédé VAE laisse une signature visuelle (artefacts de génération : flou attendu à 128 px, collage), qu'un classifieur peut apprendre à la place du défaut. Pour la diffusion, 0,645 reste sous le seuil : la recomposition sur l'original limite la signature, mais une séparabilité résiduelle existe (au-dessus de 0,5).

Les jeux de contrôle sont asymétriques. Pour la diffusion, seules 10 normales synthétiques existent par réglage ; le diagnostic et `real_plus_diffusion_ctrl` utilisent celles du réglage retenu. Le VAE en compte 30. L'AUROC de raccourci de la diffusion est donc estimée sur peu d'images synthétiques, réparties en 5 plis GroupKFold : elle est bruitée. Le faible score de la diffusion ne prouve pas l'absence de raccourci. Pour la même raison, les scénarios `_ctrl` ne sont pas comparables d'une famille à l'autre.

### 4.8 Exemples réussis et échecs (PatchCore-lite, scénario servi)

Sur le test, PatchCore-lite ne produit aucun faux positif et deux faux négatifs, tous deux de type `contamination` : `test/contamination/003.png` (score 1,743) et `test/contamination/019.png` (score 1,765). Le seuil fixé sur la validation est 1,872. Ces deux défauts sont donc juste sous le seuil, alors que l'AUROC de 1,000 indique un classement parfait : l'erreur vient du transfert du seuil, non de l'ordonnancement. Les vrais positifs aux scores les plus élevés couvrent les trois types (par exemple `test/contamination/014.png`, `test/broken_large/006.png`, `test/broken_small/003.png`).

![Figure 4a](figures/fig4a_vrais_positifs.png)

**Figure 4a — Réussites de détection** : les vrais positifs de PatchCore-lite aux scores les plus élevés, sur le test. Les trois types de défauts sont représentés.

![Figure 4b](figures/fig4b_faux_negatifs.png)

**Figure 4b — Échecs de détection** : les deux faux négatifs (`contamination` 003 et 019, scores 1,74 et 1,77 sous le seuil de 1,87). La contamination y est très faible et difficile à voir, même à l'œil.

*Licence des figures : elles contiennent des images MVTec AD ou des images dérivées (CC BY-NC-SA 4.0, © MVTec Software GmbH). Elles sont reproduites à des fins académiques non commerciales et restent sous la même licence.*

## 5. Discussion

**Réponse à la question.** Dans ce protocole, les données synthétiques n'apportent pas de gain démontré qui soit attribuable à un modèle génératif. La diffusion ne montre ni gain ni équivalence (IC trop larges). Son effet moyen par run est négatif. Utilisée seule (`synth_only_diffusion`), elle dégrade nettement la détection (Δ = -0,147). Le VAE améliore l'AUROC par rapport à `real_only` selon l'IC. C'est le seul gain observé sur `real_only` parmi les contrastes primaires. Il ne survit pas à la correction de Holm (p brut 0,024, p ajusté 0,120). Surtout, il est équivalent à celui d'un simple copier-coller de régions de défaut réelles (Δ = 0,003, IC dans ±0,05).

**Origine probable du gain du VAE.** Trois observations convergent. (1) Le copier-coller, qui colle aussi des régions issues des défauts réels via leurs masques, obtient un gain du même ordre (0,029 sur le scénario retenu, 0,019 en moyenne par run). (2) Le diagnostic de raccourci du VAE (0,997) dépasse largement le seuil. (3) Quand on ajoute au VAE ses propres normales synthétiques de label 0 (`real_plus_vae_ctrl`), le classifieur ne peut plus associer « aspect VAE » et « défaut » ; le gain disparaît alors (Δ = -0,018, effet négligeable). Ces éléments sont compatibles avec un gain qui proviendrait de l'information des défauts réels recollée et de la signature de génération, plutôt que de la capacité générative du VAE. Le gain ne doit donc pas être attribué au générateur. La comparaison entre `real_plus_vae_ctrl` (30 normales synthétiques) et `real_plus_diffusion_ctrl` (10) n'est pas symétrique (§ 4.7). `synth_only_vae` atteint une AUROC de 1,000 sur le test, mais ses images dérivent de l'encodage des 12 défauts réels : ce scénario n'est pas « sans défaut réel » au sens de l'information utilisée.

**Diffusion : défauts peu visibles pour le détecteur.** Les images de diffusion restent quasi identiques à leur source (0,933) et loin des défauts réels (0,811). Étiquetées « défaut », elles introduisent vraisemblablement des exemples positifs proches des normales. Cela est cohérent avec le seuil plus élevé et le rappel plus faible de `real_plus_diffusion` (0,667 contre 0,833 pour `real_only`, à précision 1,000). Cette interprétation n'est pas testée directement.

**PatchCore-lite et plafond.** La référence non supervisée, entraînée sur les 146 normales seulement, atteint une AUROC de 1,000 et un F1 de 0,971, sans aucun défaut. Elle dépasse `real_only` (Δ = 0,037 [0,004 ; 0,089], contraste exploratoire non ajusté). Sur `bottle`, avec ce découpage, l'information utile est locale (patchs) et la tâche est proche de la saturation. Le maillon faible est le détecteur supervisé sur descripteur global, et les données synthétiques ne permettent pas de dépasser ce qu'une méthode sans défaut obtient déjà. Le même plafond rend la validation non informative (§ 4.5).

**Seuils.** Les seuils sont choisis sur une validation parfaitement séparée ; leur transfert au test est imparfait. Exemples : deux faux négatifs pour PatchCore malgré une AUROC de 1,000 ; rappel de 0,667 pour `real_plus_diffusion`. Les métriques à seuil (F1, rappel) doivent donc être lues avec plus de prudence que l'AUROC.

## 6. Limites

- **Un seul tirage k-shot** des 12 défauts réels : la variance due à ce tirage n'est pas incluse dans les IC.
- **Petit test** (36 défauts, 20 normales) : IC larges, notamment pour la diffusion. Les p sont un proxy bootstrap calculé sur le test seul ; la variance de génération et d'entraînement n'y figure pas.
- **10 images par run** (`n_per_run=10`, `results/run_info.json`) au lieu des 15 prévues par l'ADR-008 ; les ensembles retenus comptent 30 images.
- **Effet plafond en validation** : les réglages et le modèle servi sont choisis parmi des ex aequo, dans l'ordre de la grille (§ 4.5). Le Δ du réglage retenu n'a pas d'IC ; l'analyse par run (tous réglages) fait foi.
- **Contrôles asymétriques** : 10 normales synthétiques pour la diffusion (réglage retenu seulement) contre 30 pour le VAE. Le diagnostic de raccourci de la diffusion est donc bruité, et les scénarios `_ctrl` ne sont pas comparables entre familles.
- **Données issues d'un miroir Hugging Face** (`foersben/mvtec-ad`, révision figée) et non du téléchargement officiel. Les effectifs ont été vérifiés, mais pas l'identité des fichiers avec la distribution officielle.
- **Traçabilité du code** : les JSON indiquent `git_sha: "unknown"`, car Colab a exécuté un bundle de code, sans dépôt git. `results/run_info.json` donne le commit (`66c24b8`) et l'empreinte SHA-256 du bundle. Le notebook exécuté est la version autonome `dist/GenAI_Quality_Lab_Colab_standalone.ipynb`.
- **Poids SD 1.5 chargés via le repli `.bin` (pickle)** et non en safetensors (observé dans le journal Colab : « Defaulting to unsafe serialization », émis par `diffusers`, pas par le code du projet). La désérialisation pickle suppose de faire confiance au dépôt source.
- **Non-déterminisme GPU** de la diffusion fp16 : une régénération peut différer légèrement. Le déterminisme n'est testé que sur CPU (G2).
- **Instabilité de l'entraînement du VAE** : la perte présente un pic ponctuel vers l'époque 143 (figure 3). Le modèle de la dernière époque est utilisé, sans écrêtage du gradient ni sauvegarde du meilleur état. La qualité des images VAE peut en dépendre.
- **Descripteurs globaux** : ils diluent les petits défauts, ce qui pénalise les scénarios supervisés et, probablement, la diffusion.
- **Nouveau découpage** : les scores ne sont pas comparables au benchmark officiel MVTec AD (ADR-001, ADR-008).
- **Une seule catégorie** (`bottle`) : aucune généralisation à d'autres produits.
- **Incohérence documentaire (corrigée)** : la version de `report/report.md` générée sur Colab décrivait un seuil par maximisation du F1, alors que la règle appliquée est celle de Youden ; le gabarit a été corrigé et le rapport automatique régénéré à partir des mêmes résultats.

## 7. Recommandations

1. **Rendre le problème plus difficile pour sortir du plafond.** Choisir des catégories où PatchCore-lite n'atteint pas le plafond (à vérifier par un essai préalable), ou réduire le nombre de défauts réels disponibles (k plus petit). Sans marge de progression, la question ne peut pas être tranchée.
2. **Supervision au niveau des patchs.** Remplacer la régression logistique sur l'embedding global par une tête supervisée sur les descripteurs de patchs, ou combiner le score PatchCore et un classifieur. Les masques connus des défauts synthétiques permettent alors une supervision localisée.
3. **Plusieurs tirages k-shot** et plusieurs partitions, pour intégrer cette variance dans les IC. Agrandir le test si possible, ou utiliser une validation croisée.
4. **Rendre la validation informative** : réduire sa facilité (plus de défauts, défauts plus fins) ou sélectionner sur une métrique non saturée, avec une règle explicite de départage des ex aequo.
5. **Réduire le raccourci et mieux le mesurer** : appliquer le même post-traitement (collage, flou) aux normales et aux défauts synthétiques. Produire des jeux de contrôle plus grands et de même taille pour toutes les familles, et pour chaque réglage. Garder les scénarios `_ctrl` et le diagnostic GroupKFold comme critères d'acceptation d'un générateur.
6. **Améliorer la diffusion** : prompts et masques plus contraints, ou méthode dédiée (par exemple AnomalyDiffusion), en vérifiant que les défauts générés s'éloignent de la normale source dans l'espace du détecteur.
7. **Stabiliser le VAE** : écrêter le gradient, borner la log-variance et conserver l'état de plus faible perte de validation.
8. **Données et traçabilité** : refaire l'exécution avec le téléchargement officiel MVTec AD, depuis un checkout git (SHA réel dans les JSON), avec des poids au format safetensors.

## 8. Ressources

Matériel de l'exécution : Google Colab, GPU Tesla T4 (14,56 Go de VRAM), 12,67 Go de RAM, Python 3.13.18.

**Tableau 7 — Durée et mémoire par étape (`results/bench.json`).**

| Étape | Durée (s) | RAM pic (Go) | VRAM pic (Go) |
|---|---|---|---|
| `generate_vae` | 57,7 | 1,94 | 0,19 |
| `generate_diffusion` | 1440,2 | 7,16 | 2,62 |
| `generate_baselines` | 7,3 | 3,72 | 0,02 |
| `features` | 40,2 | 4,02 | 0,31 |
| `study` | 1,3 | 3,89 | 0,02 |
| `fit_patchcore` | 8,8 | 3,85 | 0,13 |
| `fit_supervised` | 0,16 | 3,83 | 0,02 |
| `statistics` | 217,9 | 3,83 | 0,02 |

La génération par diffusion domine le temps de calcul. L'entraînement des détecteurs est négligeable. Aucune API payante n'est utilisée.

## 9. Reproductibilité

- **Graines** : graine globale `SEED=42` (`src/config.py`) ; graine du bootstrap 42 ; graines de génération {0, 1, 2} par réglage ; graine par image `run_seed·10000 + i` (README).
- **Versions (Colab)** : torch 2.14.1+cu130, torchvision 0.29.1+cu130, diffusers 0.43.0, scikit-learn 1.10.0, numpy 2.4.6 ; dépendances épinglées dans `requirements-colab.txt` et `requirements*.txt`.
- **Code** : commit `66c24b8`, bundle SHA-256 `ccfae208…c9f3f86` (`results/run_info.json`). Empreinte des partitions `e439d3a5…0863b48`. Données : `foersben/mvtec-ad`, révision `c75b3961…5096d7f`.
- **Commandes locales** (tests, application) :

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest
.venv/bin/uvicorn app.main:app --port 8000
```

- **Expériences** : `scripts/make_bundle.sh` construit le bundle de code. Le notebook Colab (GPU T4) est exécuté en entier, puis `genai_results_light.zip` est extrait à la racine (`results/`, `models/`, `report/`, `data/splits.json`). L'exécution rapportée ici a utilisé la variante autonome produite par `scripts/build_standalone.py` (`n_per_run=10`) et le miroir Hugging Face au lieu de `bottle.tar.xz` (§ 6).

## 10. Déclaration des ressources externes, du code réutilisé et des outils d'IA

**Données et modèles.**
- MVTec AD, catégorie `bottle` : licence CC BY-NC-SA 4.0 (usage non commercial). Obtenu via le miroir Hugging Face `foersben/mvtec-ad`, révision `c75b39616f84db43677bcc8228caaafaf5096d7f`. Non redistribué.
- `stable-diffusion-v1-5/stable-diffusion-inpainting` (Hugging Face) : licence CreativeML OpenRAIL-M. Utilisé sans réentraînement.
- Poids ImageNet de ResNet-18 fournis par torchvision (code sous BSD-3-Clause).

**Méthodes et code tiers.**
- PatchCore (Roth et al., 2022) : idée réimplémentée de façon simplifiée (« PatchCore-lite ») ; aucun code copié.
- AnomalyDiffusion (arXiv:2312.05767) : cité comme travail connexe et alternative écartée ; non utilisé.
- Bibliothèques : diffusers, PyTorch, scikit-learn, FastAPI (licences Apache-2.0, BSD, BSD, MIT selon le README). Le dépôt ne déclare aucune autre reprise de code tiers.

**Outils d'IA.** Le développement a été assisté par un outil d'IA (Claude Code, Anthropic). Les résultats proviennent de l'exécution réelle du notebook, et le rapport a été relu et validé par le binôme.

Les résultats chiffrés proviennent exclusivement de l'exécution du notebook sur Colab. Le rapport auto-généré `report/report.md` est produit par gabarit, sans LLM, et vérifié par `verify_report`. La validation humaine (nom, décision, horodatage, empreinte SHA-256 du rapport) est enregistrée dans `report/validation.json` via `POST /report/validate`. Le binôme a relu le rapport automatique. Merouane RAHMOUN l'a validé (« approved ») le 2026-12-18, puis de nouveau le 2026-12-23 après l'ajout des recommandations (§ 12). Lors de cette relecture, il a fait corriger la conclusion. Elle qualifiait de « significative » l'amélioration du VAE sur la seule base de l'IC non ajusté. Elle indique désormais qu'elle n'est pas significative après correction de Holm (commit `3416d94`). `GET /report` renvoie l'en-tête `x-report-status: approved`. Toute modification ultérieure des résultats ou du gabarit fait passer ce statut à « stale ». Le fichier `validation.json` contient un nom : il n'est pas versionné. Le binôme reste responsable de l'ensemble du contenu.

## Références

- Kingma, D. P., Welling, M. (2014). *Auto-Encoding Variational Bayes*. ICLR. arXiv:1312.6114.
- Goodfellow, I. et al. (2014). *Generative Adversarial Nets*. NeurIPS. arXiv:1406.2661 (famille écartée, § 3.1).
- Ho, J., Jain, A., Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS. arXiv:2006.11239.
- Song, Y. (2021). *Generative Modeling by Estimating Gradients of the Data Distribution*. https://yang-song.net/blog/2021/score/
- Rombach, R. et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR. arXiv:2112.10752 (base de Stable Diffusion 1.5).
- Roth, K. et al. (2022). *Towards Total Recall in Industrial Anomaly Detection* (PatchCore). CVPR. arXiv:2106.08265.
- Hu, T. et al. (2024). *AnomalyDiffusion: Few-Shot Anomaly Image Generation with Diffusion Model*. AAAI. arXiv:2312.05767.
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR (ResNet-18).
- Bergmann, P. et al. (2019). *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. CVPR.
- Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. Scandinavian Journal of Statistics, 6(2), 65–70.
- Youden, W. J. (1950). *Index for rating diagnostic tests*. Cancer, 3(1), 32–35.
- Efron, B., Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Logiciels (versions de l'exécution, § 9) : PyTorch 2.14.1, torchvision 0.29.1, diffusers 0.43.0, scikit-learn 1.10.0, NumPy 2.4.6, FastAPI. Stanford CS230 Project Guidelines, https://cs230.stanford.edu/project/ (organisation du projet).

---

## Annexe A — Traçabilité des chiffres

Préfixes : `metrics.` = `results/metrics.json`, `study.` = `results/study.json`, `quality.` = `results/quality.json`, `bench.` = `results/bench.json`, `examples.` = `results/examples.json`, `data_source.` = `results/data_source.json`, `run_info.` = `results/run_info.json`, `manifest` = `results/synthetic_manifest.json`. Arrondis : 3 décimales (AUROC, AP, F1, Δ, p) ; 1 à 2 décimales (secondes, Go). Indices de liste entre crochets (base 0).

**A.1 Données, partitions, plan d'évaluation**

| Valeur | Clé |
|---|---|
| 209 / 83 / 63 | `data_source.counts.train` / `.test` / `.ground_truth` |
| `foersben/mvtec-ad`, `c75b3961…` | `data_source.repo`, `data_source.revision` |
| 146 / 12 / 78 / 56 | `metrics.n_by_split.train` / `.train_defect` / `.val` / `.test` |
| 15 / 63 (val) | `metrics.design.val_n_pos` / `.val_n_neg` (= `study.val_n_pos` / `.val_n_neg`) |
| 36 / 20 (test) | `metrics.design.test_n_pos` / `.test_n_neg` |
| 1000 ; 42 | `metrics.design.n_boot` ; `metrics.design.bootstrap_seed` |
| 42 (graine globale) | `metrics.meta.seed` |
| 0,7 | `metrics.design.shortcut_limit` |
| 20 ; 0,8 (réglage de contrôle diffusion) | `metrics.design.ctrl_setting.diffusion.steps` ; `.strength` |
| 0,05 | `metrics.margin` |
| `youden_midpoint_on_val` | `metrics.threshold_rule` |
| `e439d3a5…0863b48` | `metrics.split_fingerprint` |
| 6 contrastes primaires | `metrics.primary_family` (6 entrées) |
| `patchcore` (scénario servi) | `metrics.served_scenario` |
| 146 / 12 / 30 (effectifs d'entraînement) | `metrics.scenarios.<S>.n_train.normal` / `.real_defect` / `.synthetic` |
| 10 ; 30 (normales synthétiques ctrl) | `metrics.scenarios.real_plus_diffusion_ctrl.n_train.synthetic_normal` ; `metrics.scenarios.real_plus_vae_ctrl.n_train.synthetic_normal` |
| 540 / 360 / 120 / 60 ; 120 label 0 | `manifest.items` : nombre total d'entrées / `family = diffusion` / `family = vae` / `family ∈ {copypaste, augment}` ; entrées `label = 0` |
| 10 images par run | `study.runs[*].n` ; `run_info.notebook` (`n_per_run=10`) |
| {10, 20, 40} ; {0,6 ; 0,8 ; 1,0} ; {0, 1, 2} ; {0,5 ; 1,0 ; 1,5} | `study.runs[*].steps` ; `.strength` ; `.seed` ; `.temperature` |
| 27 ; 9 ; 3 ; 3 (runs) | `metrics.run_level.diffusion.n_runs` ; `.vae.n_runs` ; `.copypaste.n_runs` ; `.augment.n_runs` |
| 3 graines par réglage | `study.settings[*].n_seeds` |
| 2026-12-18 | `run_info.date` |

**A.2 Tableau 1** — pour chaque scénario `<S>`, colonnes = `metrics.scenarios.<S>.test.auroc`, `.auroc_ci[0]`, `.auroc_ci[1]`, `.ap`, `.f1`, `.precision`, `.recall`.

| `<S>` | auroc | ci[0] | ci[1] | ap | f1 | precision | recall |
|---|---|---|---|---|---|---|---|
| `patchcore` | 1,000 | 1,000 | 1,000 | 1,000 | 0,971 | 1,000 | 0,944 |
| `real_only` | 0,963 | 0,911 | 0,996 | 0,981 | 0,896 | 0,968 | 0,833 |
| `real_plus_diffusion` | 0,943 | 0,865 | 0,996 | 0,976 | 0,800 | 1,000 | 0,667 |
| `synth_only_diffusion` | 0,815 | 0,686 | 0,921 | 0,920 | 0,780 | 1,000 | 0,639 |
| `real_plus_diffusion_ctrl` | 0,954 | 0,881 | 1,000 | 0,982 | 0,839 | 1,000 | 0,722 |
| `real_plus_vae` | 0,994 | 0,979 | 1,000 | 0,997 | 0,941 | 1,000 | 0,889 |
| `synth_only_vae` | 1,000 | 1,000 | 1,000 | 1,000 | 0,892 | 1,000 | 0,806 |
| `real_plus_vae_ctrl` | 0,944 | 0,875 | 0,994 | 0,974 | 0,896 | 0,968 | 0,833 |
| `real_plus_copypaste` | 0,992 | 0,972 | 1,000 | 0,995 | 0,925 | 1,000 | 0,861 |
| `real_plus_augment` | 0,957 | 0,900 | 0,994 | 0,980 | 0,928 | 0,970 | 0,889 |

Autres valeurs de scénarios citées : 0,932 = `metrics.scenarios.synth_only_diffusion.val.auroc` ; 1,000 (AUROC val des autres scénarios) = `metrics.scenarios.<S>.val.auroc` ; 0 faux positif et 2 faux négatifs pour PatchCore = `metrics.scenarios.patchcore.test.fp` / `.fn` ; seuil 1,872 = `metrics.scenarios.patchcore.threshold`.

**A.3 Tableau 2** — contraste `<C>` : Δ = `metrics.contrasts.<C>.delta`, IC = `.ci_low` / `.ci_high`, p = `.p_two_sided`, p Holm = `metrics.holm.<C>`.

| `<C>` | delta | ci_low | ci_high | p_two_sided | holm |
|---|---|---|---|---|---|
| `real_plus_diffusion_vs_real_only` | -0,019 | -0,108 | 0,051 | 0,684 | 1,000 |
| `real_plus_diffusion_vs_real_plus_copypaste` | -0,049 | -0,131 | 0,006 | 0,118 | 0,472 |
| `real_plus_diffusion_vs_real_plus_augment` | -0,014 | -0,106 | 0,065 | 0,804 | 1,000 |
| `real_plus_vae_vs_real_only` | 0,032 | 0,003 | 0,071 | 0,024 | 0,120 |
| `real_plus_vae_vs_real_plus_copypaste` | 0,003 | -0,006 | 0,017 | 0,842 | 1,000 |
| `real_plus_vae_vs_real_plus_augment` | 0,037 | 0,006 | 0,090 | 0,018 | 0,108 |

**A.4 Tableau 3** — `metrics.deltas.<S>.delta`, `.ci_low`, `.ci_high`, `.p_two_sided`.

| `<S>` | delta | ci_low | ci_high | p_two_sided |
|---|---|---|---|---|
| `patchcore` | 0,037 | 0,004 | 0,089 | 0,024 |
| `synth_only_diffusion` | -0,147 | -0,289 | -0,033 | 0,002 |
| `real_plus_diffusion_ctrl` | -0,008 | -0,093 | 0,058 | 0,898 |
| `synth_only_vae` | 0,037 | 0,004 | 0,089 | 0,024 |
| `real_plus_vae_ctrl` | -0,018 | -0,047 | 0,004 | 0,176 |
| `real_plus_copypaste` | 0,029 | 0,001 | 0,069 | 0,040 |
| `real_plus_augment` | -0,006 | -0,031 | 0,014 | 0,610 |

**A.5 Tableau 4** — `metrics.run_level.<F>.n_runs`, `.mean_delta`, `.ci_low`, `.ci_high`, `.sd_delta`, `.min_delta`, `.max_delta`, `.frac_runs_positive`, `.selected_setting_delta`.

| `<F>` | n_runs | mean | ci_low | ci_high | sd | min | max | frac_pos | selected |
|---|---|---|---|---|---|---|---|---|---|
| `diffusion` | 27 | -0,030 | -0,079 | 0,025 | 0,042 | -0,096 | 0,032 | 0,333 | -0,027 |
| `vae` | 9 | 0,023 | 0,002 | 0,055 | 0,006 | 0,015 | 0,029 | 1,000 | 0,023 |
| `copypaste` | 3 | 0,019 | 0,000 | 0,045 | 0,006 | 0,013 | 0,024 | 1,000 | 0,019 |
| `augment` | 3 | -0,001 | -0,016 | 0,012 | 0,000 | -0,001 | -0,001 | 0,000 | -0,001 |

**A.6 Tableau 5 et § 4.5** — `study.settings[i].steps`, `.strength`, `.effective_steps`, `.val_auroc_mean`, `.val_auroc_sd`, `.val_delta_mean`.

| i | steps | strength | effective_steps | val_auroc_mean | val_auroc_sd | val_delta_mean |
|---|---|---|---|---|---|---|
| 0 | 10 | 0,6 | 6 | 0,998 | 0,001 | -0,002 |
| 1 | 10 | 0,8 | 8 | 0,999 | 0,001 | -0,001 |
| 2 | 10 | 1,0 | 10 | 0,996 | 0,006 | -0,004 |
| 3 | 20 | 0,6 | 12 | 0,998 | 0,002 | -0,002 |
| 4 | 20 | 0,8 | 16 | 1,000 | 0,000 | 0,000 |
| 5 | 20 | 1,0 | 20 | 0,996 | 0,007 | -0,004 |
| 6 | 40 | 0,6 | 24 | 0,997 | 0,004 | -0,003 |
| 7 | 40 | 0,8 | 32 | 1,000 | 0,000 | 0,000 |
| 8 | 40 | 1,0 | 40 | 0,997 | 0,005 | -0,003 |

| Valeur | Clé |
|---|---|
| 0,5 / 1,0 / 1,5 ; 1,000 ; 0,000 (VAE) | `study.settings[9..11].temperature` ; `.val_auroc_mean` ; `.val_auroc_sd` |
| 1,000 ; 0,000 (copypaste, augment) | `study.settings[12..13].val_auroc_mean` ; `.val_auroc_sd` |
| 1,000 (référence val) | `study.baseline_val_auroc` |
| 20 ; 0,8 ; 16 (diffusion retenue) | `study.selection.diffusion.steps` ; `.strength` ; `.effective_steps` (= `metrics.selection.diffusion.*`) |
| 0,5 (VAE retenu) | `study.selection.vae.temperature` (= `metrics.selection.vae.temperature`) |
| 0,042 (écart-type test diffusion) | `metrics.run_level.diffusion.sd_delta` |

**A.7 Tableau 6** — `quality.<F>.fidelity_mean`, `.diversity`, `.memorization_frac`, `.source_similarity_mean` ; n = 30 = `quality.<F>.n` ; seuil 0,522 = `quality.<F>.memorization_threshold`.

| `<F>` | fidelity_mean | diversity | memorization_frac | source_similarity_mean |
|---|---|---|---|---|
| `diffusion` | 0,811 | 0,993 | 0,933 | 0,835 |
| `vae` | 0,472 | 0,551 | 0,133 | 0,291 |
| `copypaste` | 0,386 | 0,573 | 0,133 | 0,336 |
| `augment` | 0,258 | 0,626 | 0,867 | 0,718 |

« 93 % » = `quality.diffusion.memorization_frac` (0,933).

**A.8 Raccourci et exemples**

| Valeur | Clé |
|---|---|
| 0,645 | `metrics.shortcut.diffusion.auroc` |
| 0,997 | `metrics.shortcut.vae.auroc` |
| GroupKFold(5), 20 étapes / force 0,8, z = μ | `metrics.shortcut.diffusion.measured_on` ; `metrics.shortcut.vae.measured_on` |
| 10 normales de contrôle diffusion (réglage retenu) ; 30 normales de contrôle VAE | `metrics.scenarios.real_plus_diffusion_ctrl.n_train.synthetic_normal` et `study.groups["diffusion\|control=1\|steps=20\|strength=0.8"]` (10 entrées) ; `metrics.scenarios.real_plus_vae_ctrl.n_train.synthetic_normal` et `study.groups["vae\|control=1"]` (30 entrées) |
| 0,024 (p brut VAE vs `real_only`) ; 0,120 (Holm) | `metrics.contrasts.real_plus_vae_vs_real_only.p_two_sided` ; `metrics.holm.real_plus_vae_vs_real_only` |
| 7 des 9 réglages de diffusion < 1,000 | `study.settings[0,1,2,3,5,6,8].val_auroc_mean` (Tableau 5) |
| 0 faux positif | `examples.false_positives` (liste vide) |
| 1,743 (`test/contamination/003.png`) | `examples.false_negatives[0].score` |
| 1,765 (`test/contamination/019.png`) | `examples.false_negatives[1].score` |
| vrais positifs cités | `examples.true_positives[0..3].path` |

**A.9 Ressources (Tableau 7 et § 8)** — `bench.stages.<E>.seconds`, `.peak_ram_gb`, `.peak_vram_gb`.

| `<E>` | seconds | peak_ram_gb | peak_vram_gb |
|---|---|---|---|
| `generate_vae` | 57,7 | 1,94 | 0,19 |
| `generate_diffusion` | 1440,2 | 7,16 | 2,62 |
| `generate_baselines` | 7,3 | 3,72 | 0,02 |
| `features` | 40,2 | 4,02 | 0,31 |
| `study` | 1,3 | 3,89 | 0,02 |
| `fit_patchcore` | 8,8 | 3,85 | 0,13 |
| `fit_supervised` | 0,16 | 3,83 | 0,02 |
| `statistics` | 217,9 | 3,83 | 0,02 |

| Valeur | Clé |
|---|---|
| 12,67 Go ; 14,56 Go ; Tesla T4 | `bench.env.ram_total_gb` ; `bench.env.vram_total_gb` ; `bench.env.gpu_name` |
| Python 3.13.18 | `bench.env.python` |
| torch 2.14.1+cu130 ; torchvision 0.29.1+cu130 ; diffusers 0.43.0 ; scikit-learn 1.10.0 ; numpy 2.4.6 | `bench.env.versions.torch` ; `.torchvision` ; `.diffusers` ; `.sklearn` ; `.numpy` |
| `66c24b8` ; `ccfae208…c9f3f86` | `run_info.code_commit` ; `run_info.bundle_sha256` |
| `git_sha: "unknown"` | `metrics.meta.git_sha` (idem dans les autres JSON) |

**A.10 Paramètres issus de la documentation (hors JSON, exemptés par la consigne)**

k = 4 défauts par type ; 70 % / 30 % (D2) ; 900×900 → 256 px ; 20 normales et 63 défauts au test, environ 200 images pour le GAN (ADR-001, ADR-003) ; VAE 128 px (ADR-003) ; ResNet-18 couches 2–3, 384 dimensions (E1) ; IC 95 % (E3) ; quantile 0,99 (Q3) ; 15 images par run prévues et 3 graines par réglage (ADR-008) ; `SEED=42` et `run_seed·10000 + i` (README) ; Python 3.12 et port 8000 (commandes du README) ; SD 1.5 (ADR-002) ; Roth et al., 2022 ; arXiv:2312.05767.
