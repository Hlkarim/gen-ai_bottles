"""Report blocks added in the fix round: selection, settings, run-level, shortcut, conclusion rule."""
from __future__ import annotations

from src.report_core import NA, ND, code, get, is_num, table, tag

FAMILIES = {"diffusion": "real_plus_diffusion", "vae": "real_plus_vae"}
DEFAULT_MARGIN = 0.05
HOLM_ALPHA = 0.05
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
    ("selected_setting_delta", "Delta du réglage retenu"),
)
BASELINES = ("copypaste", "augment")
ATTRIBUTABLE = "Le gain est attribuable au modèle génératif."
NOT_ATTRIBUTABLE = ("Amélioration par rapport à real_only, mais non attribuable au modèle génératif "
                    "(une baseline simple fait aussi bien).")
FEW_NEG = "IC larges : peu de normales au test."
FEW_NEG_LIMIT = 30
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
    rows = []
    for f in rl:
        p = f"metrics.run_level.{f}"
        cells = [tag(d, f"{p}.{k}") for k, _ in RUN_LEVEL_COLS]
        ci = f"[{tag(d, p + '.ci_low')} ; {tag(d, p + '.ci_high')}]"
        rows.append([f"`{f}`", *cells[:2], ci, *cells[2:]])
    cols = [h for _, h in RUN_LEVEL_COLS]
    head = ("Analyse primaire pré-déclarée : delta d'AUROC sur le test de chaque essai de génération "
            "par rapport à `real_only`. L'IC est un bootstrap conjoint sur le test du delta moyen.\n\n")
    out = head + table(["Famille", *cols[:2], "IC du delta moyen", *cols[2:]], rows)
    curse = [f for f in rl if _winners_curse(d, f)]
    if curse:
        names = ", ".join(f"`{f}`" for f in curse)
        out += ("\n\nMalédiction du vainqueur : pour " + names + ", le delta du réglage retenu sur la "
                "validation dépasse la borne haute de l'IC du delta moyen ; le réglage choisi "
                "surestime l'effet attendu.")
    return out


def _winners_curse(d: dict, fam: str) -> bool:
    sel = get(d, f"metrics.run_level.{fam}.selected_setting_delta")
    hi = get(d, f"metrics.run_level.{fam}.ci_high")
    return is_num(sel) and is_num(hi) and sel > hi


def shortcut_limit(d: dict) -> float:
    v = get(d, "metrics.design.shortcut_limit")
    return float(v) if is_num(v) else SHORTCUT_LIMIT


def _limit_text(d: dict) -> str:
    return tag(d, "metrics.design.shortcut_limit") if is_num(get(d, "metrics.design.shortcut_limit")) \
        else code(SHORTCUT_LIMIT)


def shortcut_block(d: dict) -> str | None:
    """AUROC of a classifier separating synthetic normals from real normals."""
    sc = get(d, "metrics.shortcut")
    if not isinstance(sc, dict) or not sc:
        return None
    rows = [[f"`{f}`", tag(d, f"metrics.shortcut.{f}.auroc"),
             code(get(d, f"metrics.shortcut.{f}.measured_on"))] for f in sc]
    rule = (f"Règle d'interprétation : AUROC proche de `0.5` = pas de raccourci ; "
            f"AUROC supérieur à {_limit_text(d)} = raccourci probable.")
    head = "Diagnostic de raccourci : classifieur séparant normales synthétiques et normales réelles.\n\n"
    return head + table(["Famille", "AUROC", "Mesuré sur"], rows) + "\n\n" + rule


def holm_on_contrasts(d: dict) -> bool:
    holm, c = get(d, "metrics.holm"), get(d, "metrics.contrasts")
    return isinstance(holm, dict) and isinstance(c, dict) and any(k in c for k in holm)


def _primary_names(d: dict) -> list[str]:
    c = get(d, "metrics.contrasts")
    prim = get(d, "metrics.primary_family")
    names = [n for n in prim if n in c] if isinstance(prim, list) else []
    return names or list(c)


def contrasts_block(d: dict) -> str | None:
    """Primary contrasts: AUROC(a) - AUROC(b) with bootstrap CI, two-sided proxy p and Holm."""
    c = get(d, "metrics.contrasts")
    if not isinstance(c, dict) or not c:
        return None
    holm = holm_on_contrasts(d)
    rows = []
    for n in _primary_names(d):
        p = f"metrics.contrasts.{n}"
        ci = f"{tag(d, p + '.delta')} [{tag(d, p + '.ci_low')} ; {tag(d, p + '.ci_high')}]"
        row = [code(get(d, p + ".a")), code(get(d, p + ".b")), ci, tag(d, p + ".p_two_sided")]
        rows.append(row + ([tag(d, f"metrics.holm.{n}")] if holm else []))
    header = ["A", "B", "Δ AUROC [IC `95 %`]", "p bilatéral (proxy bootstrap)"]
    note = ("Les valeurs p sont un proxy bootstrap sur le test seulement (la variance de génération et "
            "d'entraînement n'est pas incluse) ; le verdict fondé sur l'IC fait foi.")
    return ("Contrastes pré-déclarés : AUROC(A) moins AUROC(B) sur le test réel.\n\n"
            + table(header + (["p ajusté (Holm)"] if holm else []), rows) + "\n\n" + note)


def _design_value(d: dict, key: str) -> str:
    v = get(d, key)
    return tag(d, key) if is_num(v) else code(v)


def design_block(d: dict) -> str | None:
    """Evaluation design: sample sizes, bootstrap, device, control setting, shortcut limit."""
    ds = get(d, "metrics.design")
    if not isinstance(ds, dict) or not ds:
        return None
    t = lambda k: _design_value(d, f"metrics.design.{k}")  # noqa: E731
    lines = [
        f"- Validation : {t('val_n_pos')} défauts, {t('val_n_neg')} normales.",
        f"- Test : {t('test_n_pos')} défauts, {t('test_n_neg')} normales.",
        f"- Bootstrap : {t('n_boot')} rééchantillonnages, graine {t('bootstrap_seed')}.",
        f"- Périphérique : {t('device')} ; seuil de raccourci : {t('shortcut_limit')}.",
    ]
    ctrl = ds.get("ctrl_setting")
    for fam, vals in (ctrl.items() if isinstance(ctrl, dict) else []):
        cells = [f"{k} {_design_value(d, f'metrics.design.ctrl_setting.{fam}.{k}')}"
                 for k in (vals if isinstance(vals, dict) else {})]
        lines.append(f"- Réglage de contrôle `{fam}` : " + (", ".join(cells) or ND))
    return "Plan d'évaluation.\n\n" + "\n".join(lines)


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


def _delta_ci(d: dict, scenario: str, contrast: str | None = None):
    """CI of the contrast when present, else of the delta of ``scenario`` (None for baselines)."""
    keys = ([f"metrics.contrasts.{contrast}"] if contrast else []) + (
        [f"metrics.deltas.{scenario}"] if scenario else [])
    for key in keys:
        lo, hi = get(d, key + ".ci_low"), get(d, key + ".ci_high")
        if is_num(lo) and is_num(hi):
            return lo, hi, key
    return None


def _rule(d: dict, got) -> tuple[str, str]:
    """(verdict, rendered 'delta, IC') for a (lo, hi, key) triple."""
    lo, hi, key = got
    ci = f"[{tag(d, key + '.ci_low')} ; {tag(d, key + '.ci_high')}]"
    text, detail = verdict(lo, hi, margin(d)), f"delta {tag(d, key + '.delta')}, IC {ci}"
    # The CI is unadjusted: when Holm over the primary contrasts disagrees, say so.
    holm_key = "metrics.holm." + key.rsplit(".", 1)[1]
    p_adj = get(d, holm_key)
    if text.endswith("significative") and is_num(p_adj) and p_adj > HOLM_ALPHA:
        text = (text.replace(" significative", "") + " selon l'IC non ajusté, non significative "
                f"après correction de Holm (p ajusté {tag(d, holm_key)})")
    return text, detail


def _baseline_verdicts(d: dict, family: str) -> dict[str, tuple[str, str] | None]:
    out = {}
    for b in BASELINES:
        got = _delta_ci(d, "", f"real_plus_{family}_vs_real_plus_{b}")
        out[b] = _rule(d, got) if got else None
    return out


def conclude(d: dict, family: str) -> str:
    """Rule-derived verdict from the delta confidence interval and the margin."""
    got = _delta_ci(d, FAMILIES[family], f"{FAMILIES[family]}_vs_real_only")
    if got is None:
        return f"- Famille `{family}` : {NA}."
    text, detail = _rule(d, got)
    if text.startswith("non concluant"):
        return (f"- Famille `{family}` : non concluant : l'IC "
                f"{detail.split('IC ', 1)[1]} est trop large pour conclure.")
    lines = [f"- Famille `{family}` : {text} ({detail})."]
    base = _baseline_verdicts(d, family)
    for b, v in base.items():
        lines.append(f"  - face à `real_plus_{b}` : " + (f"{v[0]} ({v[1]})." if v else f"{NA}."))
    if any(base.values()) and text.startswith("amélioration"):
        ok = all(v and v[0].startswith("amélioration") for v in base.values())
        lines.append("  - " + (ATTRIBUTABLE if ok else NOT_ATTRIBUTABLE))
    return "\n".join(lines)


def _vs_copypaste(d: dict, family: str) -> str | None:
    scen, base = FAMILIES[family], "real_plus_copypaste"
    if _delta_ci(d, "", f"{scen}_vs_{base}"):
        return None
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
    lim = shortcut_limit(d)
    return [f"- Diagnostic de raccourci pour `{f}` : AUROC {tag(d, f'metrics.shortcut.{f}.auroc')} "
            "supérieur au seuil, raccourci probable : l'effet mesuré peut venir d'un artefact de génération."
            for f, v in sc.items() if isinstance(v, dict) and is_num(v.get("auroc")) and v["auroc"] > lim]


def _few_normals(d: dict) -> list[str]:
    n = get(d, "metrics.design.test_n_neg")
    if not (is_num(n) and n < FEW_NEG_LIMIT):
        return []
    return [f"- {FEW_NEG[:-1]} ({tag(d, 'metrics.design.test_n_neg')} normales)."]


def conclusion(d: dict) -> str:
    lines = [f"Marge de non-infériorité m = {margin_text(d)} (différence d'AUROC)."]
    lines += [conclude(d, f) for f in FAMILIES]
    lines += [x for f in FAMILIES if (x := _vs_copypaste(d, f))]
    return lines[0] + "\n\n" + "\n".join(lines[1:] + _few_normals(d) + _shortcut_warning(d))
