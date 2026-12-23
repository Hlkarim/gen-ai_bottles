"""Template-based report assistant: every number carries its JSON source key (ADR-005)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src.report_core import (
    ANY_TAG_RE,
    NA,
    TAG_RE,
    code,
    is_num,
    load_results,
    resolve,
    section,
    table,
    tag,
)
from src.report_extra import (
    FAMILIES,
    conclude,
    conclusion,
    contrasts_block,
    design_block,
    holm_on_contrasts,
    run_level_block,
    scenario_list,
    selection_block,
    settings_block,
    shortcut_block,
)
from src.report_reco import recommendations

__all__ = ["build_report", "conclude", "load_results", "report_status", "resolve", "validate_report",
           "verify_report"]

BARE_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
SEPARATOR_RE = re.compile(r"^\s*\|?[\s:\-|]+\|?\s*$")
HEADING_RE = re.compile(r"^## (\d+)\.")
CHECKED_SECTIONS = (*range(4, 10), 12)
DECISIONS = ("approved", "rejected")
TRAIN_KEYS = ("normal", "real_defect", "synthetic")
RUN_KEYS = ("seed", "steps", "strength", "temperature", "val_auroc", "val_ap", "n")
METRIC_COLS = (("ap", "AP"), ("f1", "F1"), ("precision", "Précision"), ("recall", "Rappel"))

METHODS = (
    "- Défauts synthétiques par inpainting Stable Diffusion (masques de défauts réels transformés).\n"
    "- Seconde famille : auto-encodeur variationnel (VAE) convolutionnel.\n"
    "- Extracteur ResNet-18 gelé (ImageNet) ; référence non supervisée PatchCore-lite.\n"
    "- Détecteur supervisé : régression logistique sur l'embedding global.\n"
    "- Seuil de décision choisi sur la validation (indice de Youden, point milieu), jamais sur le test."
)
LIMITS = (
    "- Nouveau découpage des données : les scores ne sont pas comparables au benchmark officiel MVTec AD.\n"
    "- Jeu de test réel petit : les intervalles de confiance sont larges (largeur de l'IC à interpréter).\n"
    "- Un seul tirage des k défauts réels (k-shot) : la variance due à ce tirage n'est pas dans l'IC.\n"
    "- Garde anti-fuite : aucune image de test n'est utilisée pour générer ni entraîner "
    "(vérification par chemin et par empreinte de contenu).\n"
    "- Une seule catégorie (bottle) : pas de généralisation à d'autres produits.\n"
    "- PatchCore ne peut pas exploiter de données synthétiques (entraîné sur des normales seulement).\n"
    "- Les descripteurs globaux diluent les petits défauts.\n"
    "- Non-déterminisme GPU de la diffusion en fp16 : une régénération peut différer légèrement.\n"
    "- Les images synthétiques peuvent être floues ou peu réalistes (voir qualité)."
)


def _scenarios(data: dict) -> list[str]:
    m = data.get("metrics")
    return list(m.get("scenarios", {})) if m else []


def _context() -> str:
    return (
        "Les données synthétiques (diffusion, VAE) améliorent-elles la détection d'anomalies sur des "
        "images réelles MVTec AD `bottle`, quand très peu de défauts réels sont disponibles ?"
    )


def _data_section(d: dict) -> str:
    m = d.get("metrics")
    if not m:
        return NA
    out = [f"Empreinte du découpage : {code(m.get('split_fingerprint'))}"]
    if isinstance(m.get("n_by_split"), dict):
        cells = [f"{k} : {tag(d, f'metrics.n_by_split.{k}')}" for k in m["n_by_split"]]
        out.append("Effectifs par découpage : " + ", ".join(cells))
    rows = [
        [f"`{s}`"] + [tag(d, f"metrics.scenarios.{s}.n_train.{k}") for k in TRAIN_KEYS]
        for s in _scenarios(d)
    ]
    out.append(table(["Scénario", "Normales", "Défauts réels", "Synthétiques"], rows))
    if "real_only" in m.get("scenarios", {}):
        tp = "metrics.scenarios.real_only.test"
        out.append(f"Test réel : {tag(d, tp + '.n_pos')} défauts, {tag(d, tp + '.n_neg')} normales.")
    if blk := design_block(d):
        out.append(blk)
    return "\n\n".join(out)


def _results_section(d: dict) -> str:
    if not d.get("metrics") or not _scenarios(d):
        return NA
    rows = []
    for s in _scenarios(d):
        p = f"metrics.scenarios.{s}.test"
        auroc = f"{tag(d, p + '.auroc')} [{tag(d, p + '.auroc_ci.0')} ; {tag(d, p + '.auroc_ci.1')}]"
        rows.append([f"`{s}`", auroc] + [tag(d, f"{p}.{k}") for k, _ in METRIC_COLS])
    header = ["Scénario", "AUROC [IC]"] + [h for _, h in METRIC_COLS]
    return scenario_list(d, _scenarios(d)) + "\n\n" + table(header, rows)


def _deltas_table(d: dict) -> str | None:
    m = d.get("metrics")
    if not m or not m.get("deltas"):
        return None
    holm = isinstance(m.get("holm"), dict) and not holm_on_contrasts(d)
    rows = []
    for s in m["deltas"]:
        p = f"metrics.deltas.{s}"
        row = [f"`{s}`"] + [tag(d, f"{p}.{k}") for k in ("delta", "ci_low", "ci_high", "p_le_0")]
        rows.append(row + ([tag(d, f"metrics.holm.{s}")] if holm else []))
    header = ["Scénario", "Delta", "IC bas", "IC haut", "p unilatéral"]
    header += ["p ajusté (Holm)"] if holm else []
    head = "Différence d'AUROC par rapport à `real_only` (bootstrap apparié).\n\n"
    return head + table(header, rows)


def _deltas_section(d: dict) -> str:
    parts = [_deltas_table(d), run_level_block(d)]
    return "\n\n".join(p for p in parts if p) or NA


def _best_runs(runs: list) -> dict[str, int]:
    best: dict[str, int] = {}
    for i, r in enumerate(runs):
        fam, v = r.get("family"), r.get("val_auroc")
        if not is_num(v):
            continue
        if fam not in best or v > runs[best[fam]]["val_auroc"]:
            best[fam] = i
    return best


def _fallback_runs(d: dict) -> str | None:
    runs = (d.get("study") or {}).get("runs")
    if not runs:
        return None
    rows = []
    for fam, i in _best_runs(runs).items():
        p = f"study.runs.{i}"
        rows.append([f"`{fam}`", *(tag(d, f"{p}.{k}") for k in RUN_KEYS)])
    head = ("Aucune sélection enregistrée : meilleur essai par famille (premier en cas d'égalité), "
            "choisi sur la validation uniquement.\n\n")
    header = ["Famille", "Graine", "Pas", "Force", "Température", "AUROC val", "AP val", "n"]
    return head + table(header, rows)


def _study_section(d: dict) -> str:
    parts = [selection_block(d) or _fallback_runs(d), settings_block(d)]
    return "\n\n".join(p for p in parts if p) or NA


def _quality_section(d: dict) -> str:
    q = d.get("quality")
    if not q:
        return shortcut_block(d) or NA
    keys = ("n", "fidelity_mean", "fidelity_median", "diversity", "memorization_frac")
    rows = [[f"`{f}`"] + [tag(d, f"quality.{f}.{k}") for k in keys] for f in FAMILIES if f in q]
    out = table(["Famille", "n", "Fidélité moy.", "Fidélité méd.", "Diversité", "Mémorisation"], rows)
    if d.get("synthetic_manifest") is None:
        out += f"\n\nManifeste des images synthétiques : {NA}."
    return out + ("\n\n" + sc if (sc := shortcut_block(d)) else "")


def _resources_section(d: dict) -> str:
    b = d.get("bench")
    if not b:
        return NA
    env = b.get("env", {})
    out = [
        f"Python {code(env.get('python'))}, GPU {code(env.get('gpu_name'))}, "
        f"RAM {tag(d, 'bench.env.ram_total_gb')} Go, VRAM {tag(d, 'bench.env.vram_total_gb')} Go."
    ]
    rows = [
        [f"`{s}`"] + [tag(d, f"bench.stages.{s}.{k}") for k in ("seconds", "peak_ram_gb", "peak_vram_gb")]
        for s in b.get("stages", {})
    ]
    out.append(table(["Étape", "Durée (s)", "RAM pic (Go)", "VRAM pic (Go)"], rows))
    return "\n\n".join(out)


def build_report(results_dir: Path) -> str:
    """French Markdown report; deterministic, numbers tagged with their JSON key."""
    d = load_results(results_dir)
    status = "Brouillon : non validé. Une relecture humaine (nom, décision, horodatage) est requise."
    parts = [
        "# Rapport GenAI Quality Lab\n",
        section(1, "Contexte et question", _context()),
        section(2, "Données", _data_section(d)),
        section(3, "Méthodes", METHODS),
        section(4, "Résultats sur le test réel", _results_section(d)),
        section(5, "Question principale : le gain est-il dû au modèle génératif ?",
                contrasts_block(d) or NA),
        section(6, "Effet des données synthétiques", _deltas_section(d)),
        section(7, "Étude des paramètres (validation)", _study_section(d)),
        section(8, "Qualité des images synthétiques", _quality_section(d)),
        section(9, "Ressources", _resources_section(d)),
        section(10, "Limites", LIMITS),
        section(11, "Conclusion", conclusion(d)),
        section(12, "Recommandations", recommendations(d)),
        section(13, "Statut de validation", status),
    ]
    return "\n".join(parts)


def _bare_numbers(report_md: str) -> list[str]:
    problems: list[str] = []
    for sec in re.split(r"(?m)^(?=## \d+\.)", report_md):
        m = HEADING_RE.match(sec)
        if not m or int(m.group(1)) not in CHECKED_SECTIONS:
            continue
        for line in sec.splitlines()[1:]:
            if SEPARATOR_RE.match(line):
                continue
            text = ANY_TAG_RE.sub("", TAG_RE.sub("", line))
            text = re.sub(r"`[^`]*`", "", text)
            problems += [f"section {m.group(1)}: nombre non balisé {n!r}" for n in BARE_RE.findall(text)]
    return problems


def verify_report(report_md: str, results_dir: Path, tol: float = 5e-4) -> list[str]:
    """Return problems: unknown key, value mismatch beyond ``tol``, untagged numbers (sections 4-9, 12)."""
    data = load_results(results_dir)
    problems: list[str] = []
    for num, key in TAG_RE.findall(report_md):
        try:
            actual = resolve(data, key)
        except KeyError:
            problems.append(f"clé inconnue : {key}")
            continue
        if not is_num(actual):
            problems.append(f"valeur non numérique (NaN, null ou texte) pour {key}")
        elif not is_num(float(num)) or abs(float(num) - float(actual)) > tol + 1e-12:
            problems.append(f"écart pour {key} : rapport {num}, JSON {actual}")
    return problems + _bare_numbers(report_md)


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a temp file in the same folder and os.replace."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_report(
    report_dir: Path, reviewer: str, decision: str, comment: str = "", report_md: str | None = None
) -> dict:
    """Record a human decision with the sha256 of the report (read from ``report.md`` or ``report_md``)."""
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")
    if not reviewer or not reviewer.strip():
        raise ValueError("reviewer must be non-empty")
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    if report_md is not None:
        _atomic_write(report_dir / "report.md", report_md)
    text = (report_dir / "report.md").read_text(encoding="utf-8")
    record = {
        "reviewer": reviewer.strip(),
        "decision": decision,
        "comment": comment,
        "sha256": _sha(text),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _atomic_write(report_dir / "validation.json", json.dumps(record, indent=2, ensure_ascii=False))
    return record


def report_status(report_dir: Path, report_md: str) -> str:
    """'draft' | 'approved' | 'rejected' | 'stale' (report changed since validation)."""
    path = Path(report_dir) / "validation.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "draft"
    if record.get("sha256") != _sha(report_md):
        return "stale"
    return record.get("decision", "draft") if record.get("decision") in DECISIONS else "draft"
