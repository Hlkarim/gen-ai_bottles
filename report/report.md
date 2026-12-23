# Rapport GenAI Quality Lab

## 1. Contexte et question

Les données synthétiques (diffusion, VAE) améliorent-elles la détection d'anomalies sur des images réelles MVTec AD `bottle`, quand très peu de défauts réels sont disponibles ?

## 2. Données

Empreinte du découpage : `e439d3a5f36396839aad00ff2856f2929481ad24d1a05c07e50a6422e0863b48`

Effectifs par découpage : train : 146⟦metrics.n_by_split.train⟧, train_defect : 12⟦metrics.n_by_split.train_defect⟧, val : 78⟦metrics.n_by_split.val⟧, test : 56⟦metrics.n_by_split.test⟧

| Scénario | Normales | Défauts réels | Synthétiques |
|---|---|---|---|
| `patchcore` | 146⟦metrics.scenarios.patchcore.n_train.normal⟧ | 0⟦metrics.scenarios.patchcore.n_train.real_defect⟧ | 0⟦metrics.scenarios.patchcore.n_train.synthetic⟧ |
| `real_only` | 146⟦metrics.scenarios.real_only.n_train.normal⟧ | 12⟦metrics.scenarios.real_only.n_train.real_defect⟧ | 0⟦metrics.scenarios.real_only.n_train.synthetic⟧ |
| `real_plus_diffusion` | 146⟦metrics.scenarios.real_plus_diffusion.n_train.normal⟧ | 12⟦metrics.scenarios.real_plus_diffusion.n_train.real_defect⟧ | 30⟦metrics.scenarios.real_plus_diffusion.n_train.synthetic⟧ |
| `synth_only_diffusion` | 146⟦metrics.scenarios.synth_only_diffusion.n_train.normal⟧ | 0⟦metrics.scenarios.synth_only_diffusion.n_train.real_defect⟧ | 30⟦metrics.scenarios.synth_only_diffusion.n_train.synthetic⟧ |
| `real_plus_diffusion_ctrl` | 146⟦metrics.scenarios.real_plus_diffusion_ctrl.n_train.normal⟧ | 12⟦metrics.scenarios.real_plus_diffusion_ctrl.n_train.real_defect⟧ | 30⟦metrics.scenarios.real_plus_diffusion_ctrl.n_train.synthetic⟧ |
| `real_plus_vae` | 146⟦metrics.scenarios.real_plus_vae.n_train.normal⟧ | 12⟦metrics.scenarios.real_plus_vae.n_train.real_defect⟧ | 30⟦metrics.scenarios.real_plus_vae.n_train.synthetic⟧ |
| `synth_only_vae` | 146⟦metrics.scenarios.synth_only_vae.n_train.normal⟧ | 0⟦metrics.scenarios.synth_only_vae.n_train.real_defect⟧ | 30⟦metrics.scenarios.synth_only_vae.n_train.synthetic⟧ |
| `real_plus_vae_ctrl` | 146⟦metrics.scenarios.real_plus_vae_ctrl.n_train.normal⟧ | 12⟦metrics.scenarios.real_plus_vae_ctrl.n_train.real_defect⟧ | 30⟦metrics.scenarios.real_plus_vae_ctrl.n_train.synthetic⟧ |
| `real_plus_copypaste` | 146⟦metrics.scenarios.real_plus_copypaste.n_train.normal⟧ | 12⟦metrics.scenarios.real_plus_copypaste.n_train.real_defect⟧ | 30⟦metrics.scenarios.real_plus_copypaste.n_train.synthetic⟧ |
| `real_plus_augment` | 146⟦metrics.scenarios.real_plus_augment.n_train.normal⟧ | 12⟦metrics.scenarios.real_plus_augment.n_train.real_defect⟧ | 30⟦metrics.scenarios.real_plus_augment.n_train.synthetic⟧ |

Test réel : 36⟦metrics.scenarios.real_only.test.n_pos⟧ défauts, 20⟦metrics.scenarios.real_only.test.n_neg⟧ normales.

Plan d'évaluation.

- Validation : 15⟦metrics.design.val_n_pos⟧ défauts, 63⟦metrics.design.val_n_neg⟧ normales.
- Test : 36⟦metrics.design.test_n_pos⟧ défauts, 20⟦metrics.design.test_n_neg⟧ normales.
- Bootstrap : 1000⟦metrics.design.n_boot⟧ rééchantillonnages, graine 42⟦metrics.design.bootstrap_seed⟧.
- Périphérique : `cuda` ; seuil de raccourci : 0.700⟦metrics.design.shortcut_limit⟧.
- Réglage de contrôle `diffusion` : steps 20⟦metrics.design.ctrl_setting.diffusion.steps⟧, strength 0.800⟦metrics.design.ctrl_setting.diffusion.strength⟧
- Réglage de contrôle `vae` : n/d

## 3. Méthodes

- Défauts synthétiques par inpainting Stable Diffusion (masques de défauts réels transformés).
- Seconde famille : auto-encodeur variationnel (VAE) convolutionnel.
- Extracteur ResNet-18 gelé (ImageNet) ; référence non supervisée PatchCore-lite.
- Détecteur supervisé : régression logistique sur l'embedding global.
- Seuil de décision choisi sur la validation (indice de Youden, point milieu), jamais sur le test.

## 4. Résultats sur le test réel

- `patchcore` : référence non supervisée, entraînée sur des normales seulement
- `real_only` : détecteur supervisé avec les seuls défauts réels disponibles
- `real_plus_diffusion` : défauts réels et défauts synthétiques par diffusion
- `synth_only_diffusion` : défauts synthétiques par diffusion seulement
- `real_plus_diffusion_ctrl` : défauts réels et images de contrôle du pipeline de diffusion
- `real_plus_vae` : défauts réels et défauts synthétiques par VAE
- `synth_only_vae` : défauts synthétiques par VAE seulement
- `real_plus_vae_ctrl` : défauts réels et images de contrôle du pipeline VAE
- `real_plus_copypaste` : défauts réels et copier-coller de régions de défaut (témoin naïf)
- `real_plus_augment` : défauts réels et augmentations classiques (témoin sans génération)

| Scénario | AUROC [IC] | AP | F1 | Précision | Rappel |
|---|---|---|---|---|---|
| `patchcore` | 1.000⟦metrics.scenarios.patchcore.test.auroc⟧ [1.000⟦metrics.scenarios.patchcore.test.auroc_ci.0⟧ ; 1.000⟦metrics.scenarios.patchcore.test.auroc_ci.1⟧] | 1.000⟦metrics.scenarios.patchcore.test.ap⟧ | 0.971⟦metrics.scenarios.patchcore.test.f1⟧ | 1.000⟦metrics.scenarios.patchcore.test.precision⟧ | 0.944⟦metrics.scenarios.patchcore.test.recall⟧ |
| `real_only` | 0.963⟦metrics.scenarios.real_only.test.auroc⟧ [0.911⟦metrics.scenarios.real_only.test.auroc_ci.0⟧ ; 0.996⟦metrics.scenarios.real_only.test.auroc_ci.1⟧] | 0.981⟦metrics.scenarios.real_only.test.ap⟧ | 0.896⟦metrics.scenarios.real_only.test.f1⟧ | 0.968⟦metrics.scenarios.real_only.test.precision⟧ | 0.833⟦metrics.scenarios.real_only.test.recall⟧ |
| `real_plus_diffusion` | 0.943⟦metrics.scenarios.real_plus_diffusion.test.auroc⟧ [0.865⟦metrics.scenarios.real_plus_diffusion.test.auroc_ci.0⟧ ; 0.996⟦metrics.scenarios.real_plus_diffusion.test.auroc_ci.1⟧] | 0.976⟦metrics.scenarios.real_plus_diffusion.test.ap⟧ | 0.800⟦metrics.scenarios.real_plus_diffusion.test.f1⟧ | 1.000⟦metrics.scenarios.real_plus_diffusion.test.precision⟧ | 0.667⟦metrics.scenarios.real_plus_diffusion.test.recall⟧ |
| `synth_only_diffusion` | 0.815⟦metrics.scenarios.synth_only_diffusion.test.auroc⟧ [0.686⟦metrics.scenarios.synth_only_diffusion.test.auroc_ci.0⟧ ; 0.921⟦metrics.scenarios.synth_only_diffusion.test.auroc_ci.1⟧] | 0.920⟦metrics.scenarios.synth_only_diffusion.test.ap⟧ | 0.780⟦metrics.scenarios.synth_only_diffusion.test.f1⟧ | 1.000⟦metrics.scenarios.synth_only_diffusion.test.precision⟧ | 0.639⟦metrics.scenarios.synth_only_diffusion.test.recall⟧ |
| `real_plus_diffusion_ctrl` | 0.954⟦metrics.scenarios.real_plus_diffusion_ctrl.test.auroc⟧ [0.881⟦metrics.scenarios.real_plus_diffusion_ctrl.test.auroc_ci.0⟧ ; 1.000⟦metrics.scenarios.real_plus_diffusion_ctrl.test.auroc_ci.1⟧] | 0.982⟦metrics.scenarios.real_plus_diffusion_ctrl.test.ap⟧ | 0.839⟦metrics.scenarios.real_plus_diffusion_ctrl.test.f1⟧ | 1.000⟦metrics.scenarios.real_plus_diffusion_ctrl.test.precision⟧ | 0.722⟦metrics.scenarios.real_plus_diffusion_ctrl.test.recall⟧ |
| `real_plus_vae` | 0.994⟦metrics.scenarios.real_plus_vae.test.auroc⟧ [0.979⟦metrics.scenarios.real_plus_vae.test.auroc_ci.0⟧ ; 1.000⟦metrics.scenarios.real_plus_vae.test.auroc_ci.1⟧] | 0.997⟦metrics.scenarios.real_plus_vae.test.ap⟧ | 0.941⟦metrics.scenarios.real_plus_vae.test.f1⟧ | 1.000⟦metrics.scenarios.real_plus_vae.test.precision⟧ | 0.889⟦metrics.scenarios.real_plus_vae.test.recall⟧ |
| `synth_only_vae` | 1.000⟦metrics.scenarios.synth_only_vae.test.auroc⟧ [1.000⟦metrics.scenarios.synth_only_vae.test.auroc_ci.0⟧ ; 1.000⟦metrics.scenarios.synth_only_vae.test.auroc_ci.1⟧] | 1.000⟦metrics.scenarios.synth_only_vae.test.ap⟧ | 0.892⟦metrics.scenarios.synth_only_vae.test.f1⟧ | 1.000⟦metrics.scenarios.synth_only_vae.test.precision⟧ | 0.806⟦metrics.scenarios.synth_only_vae.test.recall⟧ |
| `real_plus_vae_ctrl` | 0.944⟦metrics.scenarios.real_plus_vae_ctrl.test.auroc⟧ [0.875⟦metrics.scenarios.real_plus_vae_ctrl.test.auroc_ci.0⟧ ; 0.994⟦metrics.scenarios.real_plus_vae_ctrl.test.auroc_ci.1⟧] | 0.974⟦metrics.scenarios.real_plus_vae_ctrl.test.ap⟧ | 0.896⟦metrics.scenarios.real_plus_vae_ctrl.test.f1⟧ | 0.968⟦metrics.scenarios.real_plus_vae_ctrl.test.precision⟧ | 0.833⟦metrics.scenarios.real_plus_vae_ctrl.test.recall⟧ |
| `real_plus_copypaste` | 0.992⟦metrics.scenarios.real_plus_copypaste.test.auroc⟧ [0.972⟦metrics.scenarios.real_plus_copypaste.test.auroc_ci.0⟧ ; 1.000⟦metrics.scenarios.real_plus_copypaste.test.auroc_ci.1⟧] | 0.995⟦metrics.scenarios.real_plus_copypaste.test.ap⟧ | 0.925⟦metrics.scenarios.real_plus_copypaste.test.f1⟧ | 1.000⟦metrics.scenarios.real_plus_copypaste.test.precision⟧ | 0.861⟦metrics.scenarios.real_plus_copypaste.test.recall⟧ |
| `real_plus_augment` | 0.957⟦metrics.scenarios.real_plus_augment.test.auroc⟧ [0.900⟦metrics.scenarios.real_plus_augment.test.auroc_ci.0⟧ ; 0.994⟦metrics.scenarios.real_plus_augment.test.auroc_ci.1⟧] | 0.980⟦metrics.scenarios.real_plus_augment.test.ap⟧ | 0.928⟦metrics.scenarios.real_plus_augment.test.f1⟧ | 0.970⟦metrics.scenarios.real_plus_augment.test.precision⟧ | 0.889⟦metrics.scenarios.real_plus_augment.test.recall⟧ |

## 5. Question principale : le gain est-il dû au modèle génératif ?

Contrastes pré-déclarés : AUROC(A) moins AUROC(B) sur le test réel.

| A | B | Δ AUROC [IC `95 %`] | p bilatéral (proxy bootstrap) | p ajusté (Holm) |
|---|---|---|---|---|
| `real_plus_diffusion` | `real_only` | -0.019⟦metrics.contrasts.real_plus_diffusion_vs_real_only.delta⟧ [-0.108⟦metrics.contrasts.real_plus_diffusion_vs_real_only.ci_low⟧ ; 0.051⟦metrics.contrasts.real_plus_diffusion_vs_real_only.ci_high⟧] | 0.684⟦metrics.contrasts.real_plus_diffusion_vs_real_only.p_two_sided⟧ | 1.000⟦metrics.holm.real_plus_diffusion_vs_real_only⟧ |
| `real_plus_diffusion` | `real_plus_copypaste` | -0.049⟦metrics.contrasts.real_plus_diffusion_vs_real_plus_copypaste.delta⟧ [-0.131⟦metrics.contrasts.real_plus_diffusion_vs_real_plus_copypaste.ci_low⟧ ; 0.006⟦metrics.contrasts.real_plus_diffusion_vs_real_plus_copypaste.ci_high⟧] | 0.118⟦metrics.contrasts.real_plus_diffusion_vs_real_plus_copypaste.p_two_sided⟧ | 0.472⟦metrics.holm.real_plus_diffusion_vs_real_plus_copypaste⟧ |
| `real_plus_diffusion` | `real_plus_augment` | -0.014⟦metrics.contrasts.real_plus_diffusion_vs_real_plus_augment.delta⟧ [-0.106⟦metrics.contrasts.real_plus_diffusion_vs_real_plus_augment.ci_low⟧ ; 0.065⟦metrics.contrasts.real_plus_diffusion_vs_real_plus_augment.ci_high⟧] | 0.804⟦metrics.contrasts.real_plus_diffusion_vs_real_plus_augment.p_two_sided⟧ | 1.000⟦metrics.holm.real_plus_diffusion_vs_real_plus_augment⟧ |
| `real_plus_vae` | `real_only` | 0.032⟦metrics.contrasts.real_plus_vae_vs_real_only.delta⟧ [0.003⟦metrics.contrasts.real_plus_vae_vs_real_only.ci_low⟧ ; 0.071⟦metrics.contrasts.real_plus_vae_vs_real_only.ci_high⟧] | 0.024⟦metrics.contrasts.real_plus_vae_vs_real_only.p_two_sided⟧ | 0.120⟦metrics.holm.real_plus_vae_vs_real_only⟧ |
| `real_plus_vae` | `real_plus_copypaste` | 0.003⟦metrics.contrasts.real_plus_vae_vs_real_plus_copypaste.delta⟧ [-0.006⟦metrics.contrasts.real_plus_vae_vs_real_plus_copypaste.ci_low⟧ ; 0.017⟦metrics.contrasts.real_plus_vae_vs_real_plus_copypaste.ci_high⟧] | 0.842⟦metrics.contrasts.real_plus_vae_vs_real_plus_copypaste.p_two_sided⟧ | 1.000⟦metrics.holm.real_plus_vae_vs_real_plus_copypaste⟧ |
| `real_plus_vae` | `real_plus_augment` | 0.037⟦metrics.contrasts.real_plus_vae_vs_real_plus_augment.delta⟧ [0.006⟦metrics.contrasts.real_plus_vae_vs_real_plus_augment.ci_low⟧ ; 0.090⟦metrics.contrasts.real_plus_vae_vs_real_plus_augment.ci_high⟧] | 0.018⟦metrics.contrasts.real_plus_vae_vs_real_plus_augment.p_two_sided⟧ | 0.108⟦metrics.holm.real_plus_vae_vs_real_plus_augment⟧ |

Les valeurs p sont un proxy bootstrap sur le test seulement (la variance de génération et d'entraînement n'est pas incluse) ; le verdict fondé sur l'IC fait foi.

## 6. Effet des données synthétiques

Différence d'AUROC par rapport à `real_only` (bootstrap apparié).

| Scénario | Delta | IC bas | IC haut | p unilatéral |
|---|---|---|---|---|
| `patchcore` | 0.037⟦metrics.deltas.patchcore.delta⟧ | 0.004⟦metrics.deltas.patchcore.ci_low⟧ | 0.089⟦metrics.deltas.patchcore.ci_high⟧ | 0.012⟦metrics.deltas.patchcore.p_le_0⟧ |
| `real_plus_diffusion` | -0.019⟦metrics.deltas.real_plus_diffusion.delta⟧ | -0.108⟦metrics.deltas.real_plus_diffusion.ci_low⟧ | 0.051⟦metrics.deltas.real_plus_diffusion.ci_high⟧ | 0.668⟦metrics.deltas.real_plus_diffusion.p_le_0⟧ |
| `synth_only_diffusion` | -0.147⟦metrics.deltas.synth_only_diffusion.delta⟧ | -0.289⟦metrics.deltas.synth_only_diffusion.ci_low⟧ | -0.033⟦metrics.deltas.synth_only_diffusion.ci_high⟧ | 0.999⟦metrics.deltas.synth_only_diffusion.p_le_0⟧ |
| `real_plus_diffusion_ctrl` | -0.008⟦metrics.deltas.real_plus_diffusion_ctrl.delta⟧ | -0.093⟦metrics.deltas.real_plus_diffusion_ctrl.ci_low⟧ | 0.058⟦metrics.deltas.real_plus_diffusion_ctrl.ci_high⟧ | 0.561⟦metrics.deltas.real_plus_diffusion_ctrl.p_le_0⟧ |
| `real_plus_vae` | 0.032⟦metrics.deltas.real_plus_vae.delta⟧ | 0.003⟦metrics.deltas.real_plus_vae.ci_low⟧ | 0.071⟦metrics.deltas.real_plus_vae.ci_high⟧ | 0.012⟦metrics.deltas.real_plus_vae.p_le_0⟧ |
| `synth_only_vae` | 0.037⟦metrics.deltas.synth_only_vae.delta⟧ | 0.004⟦metrics.deltas.synth_only_vae.ci_low⟧ | 0.089⟦metrics.deltas.synth_only_vae.ci_high⟧ | 0.012⟦metrics.deltas.synth_only_vae.p_le_0⟧ |
| `real_plus_vae_ctrl` | -0.018⟦metrics.deltas.real_plus_vae_ctrl.delta⟧ | -0.047⟦metrics.deltas.real_plus_vae_ctrl.ci_low⟧ | 0.004⟦metrics.deltas.real_plus_vae_ctrl.ci_high⟧ | 0.934⟦metrics.deltas.real_plus_vae_ctrl.p_le_0⟧ |
| `real_plus_copypaste` | 0.029⟦metrics.deltas.real_plus_copypaste.delta⟧ | 0.001⟦metrics.deltas.real_plus_copypaste.ci_low⟧ | 0.069⟦metrics.deltas.real_plus_copypaste.ci_high⟧ | 0.020⟦metrics.deltas.real_plus_copypaste.p_le_0⟧ |
| `real_plus_augment` | -0.006⟦metrics.deltas.real_plus_augment.delta⟧ | -0.031⟦metrics.deltas.real_plus_augment.ci_low⟧ | 0.014⟦metrics.deltas.real_plus_augment.ci_high⟧ | 0.740⟦metrics.deltas.real_plus_augment.p_le_0⟧ |

Analyse primaire pré-déclarée : delta d'AUROC sur le test de chaque essai de génération par rapport à `real_only`. L'IC est un bootstrap conjoint sur le test du delta moyen.

| Famille | Essais | Delta moyen | IC du delta moyen | Écart-type | Min | Max | Fraction positive | Delta du réglage retenu |
|---|---|---|---|---|---|---|---|---|
| `diffusion` | 27⟦metrics.run_level.diffusion.n_runs⟧ | -0.030⟦metrics.run_level.diffusion.mean_delta⟧ | [-0.079⟦metrics.run_level.diffusion.ci_low⟧ ; 0.025⟦metrics.run_level.diffusion.ci_high⟧] | 0.042⟦metrics.run_level.diffusion.sd_delta⟧ | -0.096⟦metrics.run_level.diffusion.min_delta⟧ | 0.032⟦metrics.run_level.diffusion.max_delta⟧ | 0.333⟦metrics.run_level.diffusion.frac_runs_positive⟧ | -0.027⟦metrics.run_level.diffusion.selected_setting_delta⟧ |
| `vae` | 9⟦metrics.run_level.vae.n_runs⟧ | 0.023⟦metrics.run_level.vae.mean_delta⟧ | [0.002⟦metrics.run_level.vae.ci_low⟧ ; 0.055⟦metrics.run_level.vae.ci_high⟧] | 0.006⟦metrics.run_level.vae.sd_delta⟧ | 0.015⟦metrics.run_level.vae.min_delta⟧ | 0.029⟦metrics.run_level.vae.max_delta⟧ | 1.000⟦metrics.run_level.vae.frac_runs_positive⟧ | 0.023⟦metrics.run_level.vae.selected_setting_delta⟧ |
| `copypaste` | 3⟦metrics.run_level.copypaste.n_runs⟧ | 0.019⟦metrics.run_level.copypaste.mean_delta⟧ | [0.000⟦metrics.run_level.copypaste.ci_low⟧ ; 0.045⟦metrics.run_level.copypaste.ci_high⟧] | 0.006⟦metrics.run_level.copypaste.sd_delta⟧ | 0.013⟦metrics.run_level.copypaste.min_delta⟧ | 0.024⟦metrics.run_level.copypaste.max_delta⟧ | 1.000⟦metrics.run_level.copypaste.frac_runs_positive⟧ | 0.019⟦metrics.run_level.copypaste.selected_setting_delta⟧ |
| `augment` | 3⟦metrics.run_level.augment.n_runs⟧ | -0.001⟦metrics.run_level.augment.mean_delta⟧ | [-0.016⟦metrics.run_level.augment.ci_low⟧ ; 0.012⟦metrics.run_level.augment.ci_high⟧] | 0.000⟦metrics.run_level.augment.sd_delta⟧ | -0.001⟦metrics.run_level.augment.min_delta⟧ | -0.001⟦metrics.run_level.augment.max_delta⟧ | 0.000⟦metrics.run_level.augment.frac_runs_positive⟧ | -0.001⟦metrics.run_level.augment.selected_setting_delta⟧ |

## 7. Étude des paramètres (validation)

Essai effectivement retenu par famille (sélection sur la validation uniquement).

| Famille | steps | strength | temperature | val_auroc_mean | val_auroc_sd | n_seeds | effective_steps | val_ap_mean | val_delta_mean |
|---|---|---|---|---|---|---|---|---|---|
| `diffusion` | 20⟦study.selection.diffusion.steps⟧ | 0.800⟦study.selection.diffusion.strength⟧ | n/d | 1.000⟦study.selection.diffusion.val_auroc_mean⟧ | 0.000⟦study.selection.diffusion.val_auroc_sd⟧ | 3⟦study.selection.diffusion.n_seeds⟧ | 16⟦study.selection.diffusion.effective_steps⟧ | 1.000⟦study.selection.diffusion.val_ap_mean⟧ | 0.000⟦study.selection.diffusion.val_delta_mean⟧ |
| `vae` | n/d | n/d | 0.500⟦study.selection.vae.temperature⟧ | 1.000⟦study.selection.vae.val_auroc_mean⟧ | 0.000⟦study.selection.vae.val_auroc_sd⟧ | 3⟦study.selection.vae.n_seeds⟧ | n/d | 1.000⟦study.selection.vae.val_ap_mean⟧ | 0.000⟦study.selection.vae.val_delta_mean⟧ |
| `copypaste` | n/d | n/d | n/d | 1.000⟦study.selection.copypaste.val_auroc_mean⟧ | 0.000⟦study.selection.copypaste.val_auroc_sd⟧ | 3⟦study.selection.copypaste.n_seeds⟧ | n/d | 1.000⟦study.selection.copypaste.val_ap_mean⟧ | 0.000⟦study.selection.copypaste.val_delta_mean⟧ |
| `augment` | n/d | n/d | n/d | 1.000⟦study.selection.augment.val_auroc_mean⟧ | 0.000⟦study.selection.augment.val_auroc_sd⟧ | 3⟦study.selection.augment.n_seeds⟧ | n/d | 1.000⟦study.selection.augment.val_ap_mean⟧ | 0.000⟦study.selection.augment.val_delta_mean⟧ |

Clés des essais retenus : `diffusion|seed=0|steps=20|strength=0.8, diffusion|seed=1|steps=20|strength=0.8, diffusion|seed=2|steps=20|strength=0.8` ; `vae|seed=0|temperature=0.5, vae|seed=1|temperature=0.5, vae|seed=2|temperature=0.5` ; `copypaste|seed=0, copypaste|seed=1, copypaste|seed=2` ; `augment|seed=0, augment|seed=1, augment|seed=2`

Moyenne par réglage sur les graines (validation).

| Famille | Pas | Force | Température | Pas effectifs | AUROC val moy. | Écart-type | Graines | Delta val moy. |
|---|---|---|---|---|---|---|---|---|
| `diffusion` | 10⟦study.settings.0.steps⟧ | 0.600⟦study.settings.0.strength⟧ | n/d | 6⟦study.settings.0.effective_steps⟧ | 0.998⟦study.settings.0.val_auroc_mean⟧ | 0.001⟦study.settings.0.val_auroc_sd⟧ | 3⟦study.settings.0.n_seeds⟧ | -0.002⟦study.settings.0.val_delta_mean⟧ |
| `diffusion` | 10⟦study.settings.1.steps⟧ | 0.800⟦study.settings.1.strength⟧ | n/d | 8⟦study.settings.1.effective_steps⟧ | 0.999⟦study.settings.1.val_auroc_mean⟧ | 0.001⟦study.settings.1.val_auroc_sd⟧ | 3⟦study.settings.1.n_seeds⟧ | -0.001⟦study.settings.1.val_delta_mean⟧ |
| `diffusion` | 10⟦study.settings.2.steps⟧ | 1.000⟦study.settings.2.strength⟧ | n/d | 10⟦study.settings.2.effective_steps⟧ | 0.996⟦study.settings.2.val_auroc_mean⟧ | 0.006⟦study.settings.2.val_auroc_sd⟧ | 3⟦study.settings.2.n_seeds⟧ | -0.004⟦study.settings.2.val_delta_mean⟧ |
| `diffusion` | 20⟦study.settings.3.steps⟧ | 0.600⟦study.settings.3.strength⟧ | n/d | 12⟦study.settings.3.effective_steps⟧ | 0.998⟦study.settings.3.val_auroc_mean⟧ | 0.002⟦study.settings.3.val_auroc_sd⟧ | 3⟦study.settings.3.n_seeds⟧ | -0.002⟦study.settings.3.val_delta_mean⟧ |
| `diffusion` | 20⟦study.settings.4.steps⟧ | 0.800⟦study.settings.4.strength⟧ | n/d | 16⟦study.settings.4.effective_steps⟧ | 1.000⟦study.settings.4.val_auroc_mean⟧ | 0.000⟦study.settings.4.val_auroc_sd⟧ | 3⟦study.settings.4.n_seeds⟧ | 0.000⟦study.settings.4.val_delta_mean⟧ |
| `diffusion` | 20⟦study.settings.5.steps⟧ | 1.000⟦study.settings.5.strength⟧ | n/d | 20⟦study.settings.5.effective_steps⟧ | 0.996⟦study.settings.5.val_auroc_mean⟧ | 0.007⟦study.settings.5.val_auroc_sd⟧ | 3⟦study.settings.5.n_seeds⟧ | -0.004⟦study.settings.5.val_delta_mean⟧ |
| `diffusion` | 40⟦study.settings.6.steps⟧ | 0.600⟦study.settings.6.strength⟧ | n/d | 24⟦study.settings.6.effective_steps⟧ | 0.997⟦study.settings.6.val_auroc_mean⟧ | 0.004⟦study.settings.6.val_auroc_sd⟧ | 3⟦study.settings.6.n_seeds⟧ | -0.003⟦study.settings.6.val_delta_mean⟧ |
| `diffusion` | 40⟦study.settings.7.steps⟧ | 0.800⟦study.settings.7.strength⟧ | n/d | 32⟦study.settings.7.effective_steps⟧ | 1.000⟦study.settings.7.val_auroc_mean⟧ | 0.000⟦study.settings.7.val_auroc_sd⟧ | 3⟦study.settings.7.n_seeds⟧ | 0.000⟦study.settings.7.val_delta_mean⟧ |
| `diffusion` | 40⟦study.settings.8.steps⟧ | 1.000⟦study.settings.8.strength⟧ | n/d | 40⟦study.settings.8.effective_steps⟧ | 0.997⟦study.settings.8.val_auroc_mean⟧ | 0.005⟦study.settings.8.val_auroc_sd⟧ | 3⟦study.settings.8.n_seeds⟧ | -0.003⟦study.settings.8.val_delta_mean⟧ |
| `vae` | n/d | n/d | 0.500⟦study.settings.9.temperature⟧ | n/d | 1.000⟦study.settings.9.val_auroc_mean⟧ | 0.000⟦study.settings.9.val_auroc_sd⟧ | 3⟦study.settings.9.n_seeds⟧ | 0.000⟦study.settings.9.val_delta_mean⟧ |
| `vae` | n/d | n/d | 1.000⟦study.settings.10.temperature⟧ | n/d | 1.000⟦study.settings.10.val_auroc_mean⟧ | 0.000⟦study.settings.10.val_auroc_sd⟧ | 3⟦study.settings.10.n_seeds⟧ | 0.000⟦study.settings.10.val_delta_mean⟧ |
| `vae` | n/d | n/d | 1.500⟦study.settings.11.temperature⟧ | n/d | 1.000⟦study.settings.11.val_auroc_mean⟧ | 0.000⟦study.settings.11.val_auroc_sd⟧ | 3⟦study.settings.11.n_seeds⟧ | 0.000⟦study.settings.11.val_delta_mean⟧ |
| `copypaste` | n/d | n/d | n/d | n/d | 1.000⟦study.settings.12.val_auroc_mean⟧ | 0.000⟦study.settings.12.val_auroc_sd⟧ | 3⟦study.settings.12.n_seeds⟧ | 0.000⟦study.settings.12.val_delta_mean⟧ |
| `augment` | n/d | n/d | n/d | n/d | 1.000⟦study.settings.13.val_auroc_mean⟧ | 0.000⟦study.settings.13.val_auroc_sd⟧ | 3⟦study.settings.13.n_seeds⟧ | 0.000⟦study.settings.13.val_delta_mean⟧ |

AUROC de validation de la référence `real_only` : 1.000⟦study.baseline_val_auroc⟧.

## 8. Qualité des images synthétiques

| Famille | n | Fidélité moy. | Fidélité méd. | Diversité | Mémorisation |
|---|---|---|---|---|---|
| `diffusion` | 30⟦quality.diffusion.n⟧ | 0.811⟦quality.diffusion.fidelity_mean⟧ | 0.810⟦quality.diffusion.fidelity_median⟧ | 0.993⟦quality.diffusion.diversity⟧ | 0.933⟦quality.diffusion.memorization_frac⟧ |
| `vae` | 30⟦quality.vae.n⟧ | 0.472⟦quality.vae.fidelity_mean⟧ | 0.463⟦quality.vae.fidelity_median⟧ | 0.551⟦quality.vae.diversity⟧ | 0.133⟦quality.vae.memorization_frac⟧ |

Diagnostic de raccourci : classifieur séparant normales synthétiques et normales réelles.

| Famille | AUROC | Mesuré sur |
|---|---|---|
| `diffusion` | 0.645⟦metrics.shortcut.diffusion.auroc⟧ | `control normals at {'steps': 20, 'strength': 0.8}, GroupKFold(5) by source image` |
| `vae` | 0.997⟦metrics.shortcut.vae.auroc⟧ | `control normals at z=mu, GroupKFold(5) by source image` |

Règle d'interprétation : AUROC proche de `0.5` = pas de raccourci ; AUROC supérieur à 0.700⟦metrics.design.shortcut_limit⟧ = raccourci probable.

## 9. Ressources

Python `3.13.18`, GPU `Tesla T4`, RAM 12.670⟦bench.env.ram_total_gb⟧ Go, VRAM 14.560⟦bench.env.vram_total_gb⟧ Go.

| Étape | Durée (s) | RAM pic (Go) | VRAM pic (Go) |
|---|---|---|---|
| `generate_vae` | 57.713⟦bench.stages.generate_vae.seconds⟧ | 1.935⟦bench.stages.generate_vae.peak_ram_gb⟧ | 0.189⟦bench.stages.generate_vae.peak_vram_gb⟧ |
| `generate_diffusion` | 1440.152⟦bench.stages.generate_diffusion.seconds⟧ | 7.156⟦bench.stages.generate_diffusion.peak_ram_gb⟧ | 2.622⟦bench.stages.generate_diffusion.peak_vram_gb⟧ |
| `generate_baselines` | 7.257⟦bench.stages.generate_baselines.seconds⟧ | 3.720⟦bench.stages.generate_baselines.peak_ram_gb⟧ | 0.016⟦bench.stages.generate_baselines.peak_vram_gb⟧ |
| `features` | 40.189⟦bench.stages.features.seconds⟧ | 4.023⟦bench.stages.features.peak_ram_gb⟧ | 0.306⟦bench.stages.features.peak_vram_gb⟧ |
| `study` | 1.322⟦bench.stages.study.seconds⟧ | 3.888⟦bench.stages.study.peak_ram_gb⟧ | 0.016⟦bench.stages.study.peak_vram_gb⟧ |
| `fit_patchcore` | 8.779⟦bench.stages.fit_patchcore.seconds⟧ | 3.850⟦bench.stages.fit_patchcore.peak_ram_gb⟧ | 0.126⟦bench.stages.fit_patchcore.peak_vram_gb⟧ |
| `fit_supervised` | 0.161⟦bench.stages.fit_supervised.seconds⟧ | 3.828⟦bench.stages.fit_supervised.peak_ram_gb⟧ | 0.016⟦bench.stages.fit_supervised.peak_vram_gb⟧ |
| `statistics` | 217.933⟦bench.stages.statistics.seconds⟧ | 3.829⟦bench.stages.statistics.peak_ram_gb⟧ | 0.016⟦bench.stages.statistics.peak_vram_gb⟧ |

## 10. Limites

- Nouveau découpage des données : les scores ne sont pas comparables au benchmark officiel MVTec AD.
- Jeu de test réel petit : les intervalles de confiance sont larges (largeur de l'IC à interpréter).
- Un seul tirage des k défauts réels (k-shot) : la variance due à ce tirage n'est pas dans l'IC.
- Garde anti-fuite : aucune image de test n'est utilisée pour générer ni entraîner (vérification par chemin et par empreinte de contenu).
- Une seule catégorie (bottle) : pas de généralisation à d'autres produits.
- PatchCore ne peut pas exploiter de données synthétiques (entraîné sur des normales seulement).
- Les descripteurs globaux diluent les petits défauts.
- Non-déterminisme GPU de la diffusion en fp16 : une régénération peut différer légèrement.
- Les images synthétiques peuvent être floues ou peu réalistes (voir qualité).

## 11. Conclusion

Marge de non-infériorité m = 0.050⟦metrics.margin⟧ (différence d'AUROC).

- Famille `diffusion` : non concluant : l'IC [-0.108⟦metrics.contrasts.real_plus_diffusion_vs_real_only.ci_low⟧ ; 0.051⟦metrics.contrasts.real_plus_diffusion_vs_real_only.ci_high⟧] est trop large pour conclure.
- Famille `vae` : amélioration selon l'IC non ajusté, non significative après correction de Holm (p ajusté 0.120⟦metrics.holm.real_plus_vae_vs_real_only⟧) (delta 0.032⟦metrics.contrasts.real_plus_vae_vs_real_only.delta⟧, IC [0.003⟦metrics.contrasts.real_plus_vae_vs_real_only.ci_low⟧ ; 0.071⟦metrics.contrasts.real_plus_vae_vs_real_only.ci_high⟧]).
  - face à `real_plus_copypaste` : effet négligeable démontré (|Δ| < m) (delta 0.003⟦metrics.contrasts.real_plus_vae_vs_real_plus_copypaste.delta⟧, IC [-0.006⟦metrics.contrasts.real_plus_vae_vs_real_plus_copypaste.ci_low⟧ ; 0.017⟦metrics.contrasts.real_plus_vae_vs_real_plus_copypaste.ci_high⟧]).
  - face à `real_plus_augment` : amélioration selon l'IC non ajusté, non significative après correction de Holm (p ajusté 0.108⟦metrics.holm.real_plus_vae_vs_real_plus_augment⟧) (delta 0.037⟦metrics.contrasts.real_plus_vae_vs_real_plus_augment.delta⟧, IC [0.006⟦metrics.contrasts.real_plus_vae_vs_real_plus_augment.ci_low⟧ ; 0.090⟦metrics.contrasts.real_plus_vae_vs_real_plus_augment.ci_high⟧]).
  - Amélioration par rapport à real_only, mais non attribuable au modèle génératif (une baseline simple fait aussi bien).
- IC larges : peu de normales au test (20⟦metrics.design.test_n_neg⟧ normales).
- Diagnostic de raccourci pour `vae` : AUROC 0.997⟦metrics.shortcut.vae.auroc⟧ supérieur au seuil, raccourci probable : l'effet mesuré peut venir d'un artefact de génération.

## 12. Recommandations

Recommandations dérivées automatiquement des résultats mesurés (règle et chiffre source pour chacune).

- **Sortir de l'effet plafond.** La référence sans défaut atteint une AUROC de 1.000⟦metrics.scenarios.patchcore.test.auroc⟧ sur le test, et `real_only` vaut 1.000⟦study.baseline_val_auroc⟧ sur la validation. La tâche est presque saturée : un gain des données synthétiques ne peut ni apparaître ni être sélectionné. Refaire l'étude sur une catégorie plus difficile, ou avec moins de défauts réels.
- **Supprimer la signature de génération `vae`.** Un classifieur sépare ses normales synthétiques des vraies avec une AUROC de 0.997⟦metrics.shortcut.vae.auroc⟧ (seuil 0.700⟦metrics.design.shortcut_limit⟧). Le détecteur peut apprendre l'artefact au lieu du défaut. Appliquer le même post-traitement aux normales et aux défauts synthétiques, et refuser tout générateur qui échoue à ce diagnostic.
- **Préférer le copier-coller à `vae`.** Selon l'IC non ajusté, `vae` améliore `real_only` (Δ 0.032⟦metrics.contrasts.real_plus_vae_vs_real_only.delta⟧, IC [0.003⟦metrics.contrasts.real_plus_vae_vs_real_only.ci_low⟧ ; 0.071⟦metrics.contrasts.real_plus_vae_vs_real_only.ci_high⟧]), mais ne dépasse pas le copier-coller (Δ 0.003⟦metrics.contrasts.real_plus_vae_vs_real_plus_copypaste.delta⟧, IC [-0.006⟦metrics.contrasts.real_plus_vae_vs_real_plus_copypaste.ci_low⟧ ; 0.017⟦metrics.contrasts.real_plus_vae_vs_real_plus_copypaste.ci_high⟧]). Le copier-coller a pris 7.257⟦bench.stages.generate_baselines.seconds⟧ s, contre 57.713⟦bench.stages.generate_vae.seconds⟧ s pour `vae`.
- **Agrandir le test pour trancher sur `diffusion`.** L'IC du gain, [-0.108⟦metrics.contrasts.real_plus_diffusion_vs_real_only.ci_low⟧ ; 0.051⟦metrics.contrasts.real_plus_diffusion_vs_real_only.ci_high⟧], est plus large que la marge ±0.050⟦metrics.margin⟧. Le test ne compte que 36⟦metrics.design.test_n_pos⟧ défauts et 20⟦metrics.design.test_n_neg⟧ normales : ajouter des images réelles, ou répéter le tirage des défauts réels.
- **Rendre les défauts `diffusion` plus marqués.** Une part de 0.933⟦quality.diffusion.memorization_frac⟧ des images reste quasi identique à sa normale source. Étiquetées « défaut », elles brouillent l'apprentissage. Augmenter la force de transformation, ou rejeter les images trop proches de leur source.
- **Ne pas remplacer les défauts réels par des défauts `diffusion`.** `synth_only_diffusion` dégrade la détection (Δ -0.147⟦metrics.deltas.synth_only_diffusion.delta⟧, IC [-0.289⟦metrics.deltas.synth_only_diffusion.ci_low⟧ ; -0.033⟦metrics.deltas.synth_only_diffusion.ci_high⟧]).
- **Déploiement.** Servir `patchcore`, le scénario choisi sur la validation. N'ajouter un générateur en production qu'après un gain démontré face aux baselines sans IA générative.

## 13. Statut de validation

Brouillon : non validé. Une relecture humaine (nom, décision, horodatage) est requise.
