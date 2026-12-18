"""Report blocks added in the fix round: selection, settings, run-level, shortcut, conclusion rule."""
from __future__ import annotations

from src.report_core import NA, code, get, is_num, table, tag

FAMILIES = {"diffusion": "real_plus_diffusion", "vae": "real_plus_vae"}
DEFAULT_MARGIN = 0.05
SHORTCUT_LIMIT = 0.7
SELECTION_KEYS = (
    "steps", "strength", "temperature", "seed", "val_auroc", "val_auroc_mean", "val_auroc_sd",
    "n_seeds", "effective_steps",
)
SETTING_COLS = (
    ("steps", "Pas"), ("strength", "Force"), ("temperature", "Température"),
    ("effective_steps", "Pas effectifs"), ("val_auroc_mean", "AUROC val moy."),
    ("val_auroc_sd", "Écart-type"), ("n_seeds", "Graines"), ("val_delta_mean", "Delta val moy."),
)
RUN_LEVEL_COLS = (
    ("n_runs", "Essais"), ("mean_delta", "Delta moyen"), ("sd_delta", "Écart-type"),
    ("min_delta", "Min"), ("max_delta", "Max"), ("frac_runs_positive", "Fraction positive"),
)
SCENARIO_DESC = {
    "patchcore": "référence non supervisée, entraînée sur des normales seulement",
    "real_only": "détecteur supervisé avec les seuls défauts réels disponibles",
    "real_plus_diffusion": "défauts réels et défauts synthétiques par diffusion",
    "real_plus_vae": "défauts réels et défauts synthétiques par VAE",
    "synth_only_diffusion": "défauts synthétiques par diffusion seulement",
    "synth_only_vae": "défauts synthétiques par VAE seulement",
    "real_plus_copypaste": "défauts réels et copier-coller de régions de défaut (témoin naïf)",
    "real_plus_augment": "défauts réels et augmentations classiques (témoin sans génération)",
    "real_plus_diffusion_ctrl": "défauts réels et images de contrôle du pipeline de diffusion",
    "real_plus_vae_ctrl": "défauts réels et images de contrôle du pipeline VAE",
}


def scenario_list(d: dict, scenarios: list[str]) -> str:
    """Bullet list: short French description per scenario (fallback: its name)."""
    return "\n".join(f"- `{s}` : {SCENARIO_DESC.get(s, s)}" for s in scenarios)


def _selection_source(d: dict) -> str | None:
    for stem in ("study", "metrics"):
        sel = get(d, f"{stem}.selection")
        if isinstance(sel, dict) and sel:
            return f"{stem}.selection"
    return None


def selection_block(d: dict) -> str | None:
    """Table of the run actually selected per family (every numeric key present)."""
    src = _selection_source(d)
    if src is None:
        return None
    sel = get(d, src)
    present = {k for v in sel.values() if isinstance(v, dict) for k, x in v.items() if is_num(x)}
    keys = [k for k in SELECTION_KEYS if k in present] + sorted(present - set(SELECTION_KEYS))
    rows = [[f"`{fam}`", *(tag(d, f"{src}.{fam}.{k}") for k in keys)] for fam in sel]
    runs = [code(", ".join(map(str, v["run_keys"]))) for v in sel.values()
            if isinstance(v, dict) and v.get("run_keys")]
    head = "Essai effectivement retenu par famille (sélection sur la validation uniquement).\n\n"
    out = head + table(["Famille", *keys], rows)
    return out + (f"\n\nClés des essais retenus : {' ; '.join(runs)}" if runs else "")


def settings_block(d: dict) -> str | None:
    """Per-setting table averaged over seeds, plus the baseline validation AUROC."""
    settings = get(d, "study.settings")
    if not isinstance(settings, list) or not settings:
        return None
    rows = [[code(s.get("family"))] + [tag(d, f"study.settings.{i}.{k}") for k, _ in SETTING_COLS]
            for i, s in enumerate(settings) if isinstance(s, dict)]
    out = "Moyenne par réglage sur les graines (validation).\n\n"
    out += table(["Famille", *(h for _, h in SETTING_COLS)], rows)
    if get(d, "study.baseline_val_auroc") is not None:
        out += f"\n\nAUROC de validation de la référence `real_only` : {tag(d, 'study.baseline_val_auroc')}."
    return out


def run_level_block(d: dict) -> str | None:
    """Pre-declared primary analysis: test delta of every generation run vs real_only."""
    rl = get(d, "metrics.run_level")
    if not isinstance(rl, dict) or not rl:
        return None
    rows = [[f"`{f}`"] + [tag(d, f"metrics.run_level.{f}.{k}") for k, _ in RUN_LEVEL_COLS] for f in rl]
    head = ("Analyse primaire pré-déclarée : delta d'AUROC sur le test de chaque essai de génération "
            "par rapport à `real_only`.\n\n")
    return head + table(["Famille", *(h for _, h in RUN_LEVEL_COLS)], rows)


def shortcut_block(d: dict) -> str | None:
    """AUROC of a classifier separating synthetic normals from real normals."""
    sc = get(d, "metrics.shortcut")
    if not isinstance(sc, dict) or not sc:
        return None
    rows = [[f"`{f}`", tag(d, f"metrics.shortcut.{f}.auroc")] for f in sc]
    rule = (f"Règle d'interprétation : AUROC proche de `0.5` = pas de raccourci ; "
            f"AUROC `> {SHORTCUT_LIMIT}` = raccourci probable.")
    head = "Diagnostic de raccourci : classifieur séparant normales synthétiques et normales réelles.\n\n"
    return head + table(["Famille", "AUROC"], rows) + "\n\n" + rule


def margin(d: dict) -> float:
    m = get(d, "metrics.margin")
    return float(m) if is_num(m) and m > 0 else DEFAULT_MARGIN


def margin_text(d: dict) -> str:
    return tag(d, "metrics.margin") if is_num(get(d, "metrics.margin")) else code(DEFAULT_MARGIN)


def verdict(lo: float, hi: float, m: float) -> str:
    """Conclusion rule with non-inferiority margin ``m``."""
    if lo > 0:
        return "amélioration significative"
    if hi < 0:
        return "dégradation significative"
    if lo > -m and hi < m:
        return "effet négligeable démontré (|Δ| < m)"
    return "non concluant : l'IC [a, b] est trop large pour conclure"


def _delta_ci(d: dict, scenario: str):
    key = f"metrics.deltas.{scenario}"
    lo, hi = get(d, key + ".ci_low"), get(d, key + ".ci_high")
    return (lo, hi, key) if is_num(lo) and is_num(hi) else None


def conclude(d: dict, family: str) -> str:
    """Rule-derived verdict from the delta confidence interval and the margin."""
    got = _delta_ci(d, FAMILIES[family])
    if got is None:
        return f"- Famille `{family}` : {NA}."
    lo, hi, key = got
    text = verdict(lo, hi, margin(d))
    ci = f"[{tag(d, key + '.ci_low')} ; {tag(d, key + '.ci_high')}]"
    if text.startswith("non concluant"):
        return f"- Famille `{family}` : non concluant : l'IC {ci} est trop large pour conclure."
    return f"- Famille `{family}` : {text} (delta {tag(d, key + '.delta')}, IC {ci})."


def _vs_copypaste(d: dict, family: str) -> str | None:
    scen, base = FAMILIES[family], "real_plus_copypaste"
    a, b = get(d, f"metrics.deltas.{scen}.delta"), get(d, f"metrics.deltas.{base}.delta")
    if not (is_num(a) and is_num(b)):
        return None
    return (f"- Famille `{family}` face au copier-coller : delta {tag(d, f'metrics.deltas.{scen}.delta')} "
            f"contre {tag(d, f'metrics.deltas.{base}.delta')} (lecture côte à côte ; "
            "la différence des deltas n'est pas disponible).")


def _shortcut_warning(d: dict) -> list[str]:
    sc = get(d, "metrics.shortcut")
    if not isinstance(sc, dict):
        return []
    return [f"- Diagnostic de raccourci pour `{f}` : AUROC {tag(d, f'metrics.shortcut.{f}.auroc')} "
            "supérieur au seuil, raccourci probable : l'effet mesuré peut venir d'un artefact de génération."
            for f, v in sc.items() if isinstance(v, dict) and is_num(v.get("auroc"))
            and v["auroc"] > SHORTCUT_LIMIT]


def conclusion(d: dict) -> str:
    lines = [f"Marge de non-infériorité m = {margin_text(d)} (différence d'AUROC)."]
    lines += [conclude(d, f) for f in FAMILIES]
    lines += [x for f in FAMILIES if (x := _vs_copypaste(d, f))]
    return lines[0] + "\n\n" + "\n".join(lines[1:] + _shortcut_warning(d))

