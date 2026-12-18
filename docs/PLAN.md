# Plan, jalons et versionnage

## Question
Les données synthétiques améliorent-elles la détection de défauts sur des images réelles inédites
(MVTec AD, catégorie `bottle`) ? Une réponse négative démontrée rigoureusement est recevable.

## Jalons (un tag git par jalon)

| Tag | Contenu | Critère de sortie |
|-----|---------|-------------------|
| `m0-setup` | Dépôt, `.gitignore`, matériel de cours | premier commit |
| `m1-design` | `docs/` : plan, spécification, architecture, ADR | revue des docs |
| `m2-data` | `src/data.py` : partitions figées et hachées, garde anti-fuite | tests `test_data.py` verts |
| `m3-generators` | `src/generate_vae.py`, `src/generate_diffusion.py` | tests déterminisme + fuite verts |
| `m4-detection` | `src/features.py`, `src/detect.py`, `src/evaluate.py`, `src/quality.py` | tests métriques verts |
| `m5-app` | `src/report_assistant.py`, `app/` (FastAPI) | tests rapport + API verts |
| `m6-colab` | `notebooks/GenAI_Quality_Lab_Colab.ipynb`, `scripts/make_bundle.sh` | notebook valide, bundle construit |
| `m7-results` | `results/*.json` produits sur Colab | toutes les métriques présentes |
| `m8-report` | `report/rapport_technique.md`, déclaration IA ; validation humaine à faire par l’étudiant | chiffres tracés vers `results/` (annexe A) |

## Versionnage
- Branche `main`, commits conventionnels (`feat:`, `test:`, `docs:`, `chore:`).
- Chaque jalon = un tag annoté `mN-...`. Les résultats (`results/*.json`) référencent le SHA du commit
  du code qui les a produits (`git_sha` dans chaque fichier JSON).
- Hors git : `data/` (licence MVTec CC BY-NC-SA 4.0), poids de modèles, images synthétiques.

## Répartition local / Colab
- Local (Mac M1 Pro, 16 Go, sans CUDA) : code, tests sur images factices, application.
- Colab (GPU T4) : génération par diffusion, entraînement VAE, évaluation complète.
  Les artefacts légers (`results/`, `models/detector.joblib`) reviennent dans le dépôt / l'app.

## Historique
- `m5-app` : modules écrits par 3 agents en parallèle.
- Revue 1 (4 agents : Python, ML, sécurité, tests) → corrections par 3 agents + pipeline v2 :
  raccourci de génération, contrôles, baselines, protocole statistique, sécurité de l'API (ADR-007 à 009).
- `m6-colab` : notebook v2 testé à blanc localement (données factices, pipe de diffusion factice).

## Organisation du développement (agents)
- Modules écrits en parallèle par des agents « coder » sur des fichiers disjoints, à partir du contrat
  d'interfaces `docs/interfaces.md`.
- Revue indépendante : revue Python, revue ML (fuite, reproductibilité), revue sécurité (upload),
  agent de test (couverture, test de mutation sur la garde anti-fuite).
