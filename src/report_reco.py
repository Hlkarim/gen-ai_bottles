"""Rule-based recommendations derived from the measured results (every number tagged and verifiable)."""
from __future__ import annotations

from src.report_core import get, is_num, tag
from src.report_extra import FAMILIES, _limit_text, margin, shortcut_limit

CEILING = 0.99
MEMORIZATION_LIMIT = 0.5
NONE_TEXT = "Aucune recommandation automatique : les résultats nécessaires sont absents."


def _ci(d: dict, key: str) -> str:
    return f"[{tag(d, key + '.ci_low')} ; {tag(d, key + '.ci_high')}]"


def _ceiling(d: dict) -> str | None:
    pc, base = get(d, "metrics.scenarios.patchcore.test.auroc"), get(d, "study.baseline_val_auroc")
    if not ((is_num(pc) and pc >= CEILING) or (is_num(base) and base >= CEILING)):
        return None
    return ("**Sortir de l'effet plafond.** La référence sans défaut atteint une AUROC de "
            f"{tag(d, 'metrics.scenarios.patchcore.test.auroc')} sur le test, et `real_only` vaut "
            f"{tag(d, 'study.baseline_val_auroc')} sur la validation. La tâche est presque saturée : "
            "un gain des données synthétiques ne peut ni apparaître ni être sélectionné. "
            "Refaire l'étude sur une catégorie plus difficile, ou avec moins de défauts réels.")


def _shortcut(d: dict) -> list[str]:
    out, lim = [], shortcut_limit(d)
    for fam in FAMILIES:
        v = get(d, f"metrics.shortcut.{fam}.auroc")
        if is_num(v) and v > lim:
            out.append(f"**Supprimer la signature de génération `{fam}`.** "
                       "Un classifieur sépare ses normales "
                       f"synthétiques des vraies avec une AUROC de {tag(d, f'metrics.shortcut.{fam}.auroc')} "
                       f"(seuil {_limit_text(d)}). Le détecteur peut apprendre l'artefact au lieu du défaut. "
                       "Appliquer le même post-traitement aux normales et aux défauts synthétiques, "
                       "et refuser tout générateur qui échoue à ce diagnostic.")
    return out


def _baseline_first(d: dict) -> list[str]:
    out = []
    for fam, scen in FAMILIES.items():
        own = f"metrics.contrasts.{scen}_vs_real_only"
        vs = f"metrics.contrasts.{scen}_vs_real_plus_copypaste"
        lo, vlo, vhi = get(d, own + ".ci_low"), get(d, vs + ".ci_low"), get(d, vs + ".ci_high")
        if not (is_num(lo) and lo > 0 and is_num(vlo) and is_num(vhi) and vlo <= 0):
            continue
        cost = ""
        if is_num(get(d, f"bench.stages.generate_{fam}.seconds")):
            cost = (f" Le copier-coller a pris {tag(d, 'bench.stages.generate_baselines.seconds')} s, "
                    f"contre {tag(d, f'bench.stages.generate_{fam}.seconds')} s pour `{fam}`.")
        out.append(f"**Préférer le copier-coller à `{fam}`.** "
                   f"Selon l'IC non ajusté, `{fam}` améliore `real_only` "
                   f"(Δ {tag(d, own + '.delta')}, IC {_ci(d, own)}), mais ne dépasse pas le copier-coller "
                   f"(Δ {tag(d, vs + '.delta')}, IC {_ci(d, vs)}).{cost}")
    return out


def _wide(d: dict) -> list[str]:
    out, m = [], margin(d)
    for fam, scen in FAMILIES.items():
        key = f"metrics.contrasts.{scen}_vs_real_only"
        lo, hi = get(d, key + ".ci_low"), get(d, key + ".ci_high")
        if is_num(lo) and is_num(hi) and lo <= 0 <= hi and hi - lo > 2 * m:
            out.append(f"**Agrandir le test pour trancher sur `{fam}`.** "
                       f"L'IC du gain, {_ci(d, key)}, est plus "
                       f"large que la marge ±{tag(d, 'metrics.margin')}. Le test ne compte que "
                       f"{tag(d, 'metrics.design.test_n_pos')} défauts et "
                       f"{tag(d, 'metrics.design.test_n_neg')} "
                       "normales : ajouter des images réelles, ou répéter le tirage des défauts réels.")
    return out


def _memorization(d: dict) -> list[str]:
    out = []
    for fam in FAMILIES:
        v = get(d, f"quality.{fam}.memorization_frac")
        if is_num(v) and v > MEMORIZATION_LIMIT:
            out.append(f"**Rendre les défauts `{fam}` plus marqués.** Une part de "
                       f"{tag(d, f'quality.{fam}.memorization_frac')} des images reste quasi identique à sa "
                       "normale source. Étiquetées « défaut », elles brouillent l'apprentissage. "
                       "Augmenter la force "
                       "de transformation, ou rejeter les images trop proches de leur source.")
    return out


def _synth_only(d: dict) -> list[str]:
    out = []
    for fam in FAMILIES:
        key = f"metrics.deltas.synth_only_{fam}"
        hi = get(d, key + ".ci_high")
        if is_num(hi) and hi < 0:
            out.append(f"**Ne pas remplacer les défauts réels par des défauts `{fam}`.** `synth_only_{fam}` "
                       f"dégrade la détection (Δ {tag(d, key + '.delta')}, IC {_ci(d, key)}).")
    return out


def _deploy(d: dict) -> str | None:
    served = get(d, "metrics.served_scenario")
    if not isinstance(served, str) or not served:
        return None
    return (f"**Déploiement.** Servir `{served}`, le scénario choisi sur la validation. "
            "N'ajouter un générateur "
            "en production qu'après un gain démontré face aux baselines sans IA générative.")


def recommendations(d: dict) -> str:
    """Numbered recommendations, each triggered by a measured result."""
    items = [r for r in (_ceiling(d), *_shortcut(d), *_baseline_first(d), *_wide(d), *_memorization(d),
                         *_synth_only(d), _deploy(d)) if r]
    if not items:
        return NONE_TEXT
    head = ("Recommandations dérivées automatiquement des résultats mesurés "
            "(règle et chiffre source pour chacune).\n\n")
    return head + "\n".join(f"- {r}" for r in items)
