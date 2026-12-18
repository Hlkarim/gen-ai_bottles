"""Template-based report assistant: every number carries its JSON source key (ADR-005)."""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from src.config import read_json

STEMS = ("metrics", "study", "quality", "bench", "synthetic_manifest")
NA = "non disponible"
TAG_RE = re.compile(r"(-?\d+(?:\.\d+)?)⟦([^⟧]+)⟧")
ANY_TAG_RE = re.compile(r"⟦[^⟧]*⟧")
BARE_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
SEPARATOR_RE = re.compile(r"^\s*\|?[\s:\-|]+\|?\s*$")
HEADING_RE = re.compile(r"^## (\d+)\.")
CHECKED_SECTIONS = range(4, 9)
DECISIONS = ("approved", "rejected")
FAMILIES = {"diffusion": "real_plus_diffusion", "vae": "real_plus_vae"}
TRAIN_KEYS = ("normal", "real_defect", "synthetic")
RUN_KEYS = ("seed", "steps", "strength", "temperature", "val_auroc", "val_ap", "n")
METRIC_COLS = (("ap", "AP"), ("f1", "F1"), ("precision", "Précision"), ("recall", "Rappel"))

METHODS = (
    "- Défauts synthétiques par inpainting Stable Diffusion (masques de défauts réels transformés).\n"
    "- Seconde famille : auto-encodeur variationnel (VAE) convolutionnel.\n"
    "- Extracteur ResNet-18 gelé (ImageNet) ; référence non supervisée PatchCore-lite.\n"
    "- Détecteur supervisé : régression logistique sur l'embedding global.\n"
    "- Seuil de décision choisi sur la validation (maximisation du F1), jamais sur le test."
)
LIMITS = (
    "- Nouveau découpage des données : les scores ne sont pas comparables au benchmark officiel MVTec AD.\n"
    "- Jeu de test réel petit : les intervalles de confiance sont larges.\n"
    "- Garde anti-fuite : aucune image de test n'est utilisée pour générer ni entraîner "
    "(vérification par chemin et par empreinte de contenu).\n"
    "- Une seule catégorie (bottle) : pas de généralisation à d'autres produits.\n"
    "- Les images synthétiques peuvent être floues ou peu réalistes (voir qualité)."
)


def load_results(results_dir: Path) -> dict[str, dict | None]:
    """Load each known results file; missing or unreadable files map to None."""
    data: dict[str, dict | None] = {}
    for stem in STEMS:
        try:
            data[stem] = read_json(Path(results_dir) / f"{stem}.json")
        except (OSError, ValueError):
            data[stem] = None
    return data


def resolve(data: dict, key: str):
    """Resolve ``file.dotted.key`` in loaded results; KeyError when unknown."""
    stem, *parts = key.split(".")
    obj = data.get(stem)
    if obj is None:
        raise KeyError(key)
    for part in parts:
        try:
            obj = obj[int(part)] if isinstance(obj, list) else obj[part]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise KeyError(key) from exc
    return obj


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _t(data: dict, key: str) -> str:
    """Tagged number ``value⟦key⟧`` (3 decimals for floats), or 'n/d' when unavailable."""
    try:
        v = resolve(data, key)
    except KeyError:
        return "n/d"
    if not _is_num(v):
        return "n/d"
    return f"{v if isinstance(v, int) else f'{v:.3f}'}⟦{key}⟧"


def _code(value) -> str:
    """Strings are written in code spans (ignored by the bare-number check)."""
    return f"`{value}`" if value not in (None, "") else "n/d"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _section(n: int, title: str, body: str) -> str:
    return f"## {n}. {title}\n\n{body}\n"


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
    out = [f"Empreinte du découpage : {_code(m.get('split_fingerprint'))}"]
    if isinstance(m.get("n_by_split"), dict):
        cells = [f"{k} : {_t(d, f'metrics.n_by_split.{k}')}" for k in m["n_by_split"]]
        out.append("Effectifs par découpage : " + ", ".join(cells))
    rows = [
        [f"`{s}`"] + [_t(d, f"metrics.scenarios.{s}.n_train.{k}") for k in TRAIN_KEYS]
        for s in _scenarios(d)
    ]
    out.append(_table(["Scénario", "Normales", "Défauts réels", "Synthétiques"], rows))
    if "real_only" in m.get("scenarios", {}):
        tp = "metrics.scenarios.real_only.test"
        out.append(f"Test réel : {_t(d, tp + '.n_pos')} défauts, {_t(d, tp + '.n_neg')} normales.")
    return "\n\n".join(out)


def _results_section(d: dict) -> str:
    if not d.get("metrics") or not _scenarios(d):
        return NA
    rows = []
    for s in _scenarios(d):
        p = f"metrics.scenarios.{s}.test"
        auroc = f"{_t(d, p + '.auroc')} [{_t(d, p + '.auroc_ci.0')} ; {_t(d, p + '.auroc_ci.1')}]"
        rows.append([f"`{s}`", auroc] + [_t(d, f"{p}.{k}") for k, _ in METRIC_COLS])
    header = ["Scénario", "AUROC [IC]"] + [h for _, h in METRIC_COLS]
    return _table(header, rows)


def _deltas_section(d: dict) -> str:
    m = d.get("metrics")
    if not m or not m.get("deltas"):
        return NA
    rows = []
    for s in m["deltas"]:
        p = f"metrics.deltas.{s}"
        rows.append([f"`{s}`"] + [_t(d, f"{p}.{k}") for k in ("delta", "ci_low", "ci_high", "p_le_0")])
    head = "Différence d'AUROC par rapport à `real_only` (bootstrap apparié).\n\n"
    return head + _table(["Scénario", "Delta", "IC bas", "IC haut", "p unilatéral"], rows)


def _best_runs(runs: list) -> dict[str, int]:
    best: dict[str, int] = {}
    for i, r in enumerate(runs):
        fam, v = r.get("family"), r.get("val_auroc")
        if not _is_num(v):
            continue
        if fam not in best or v > runs[best[fam]]["val_auroc"]:
            best[fam] = i
    return best


def _study_section(d: dict) -> str:
    runs = (d.get("study") or {}).get("runs")
    if not runs:
        return NA
    rows = []
    for fam, i in _best_runs(runs).items():
        p = f"study.runs.{i}"
        rows.append([f"`{fam}`", *(_t(d, f"{p}.{k}") for k in RUN_KEYS)])
    head = "Meilleur essai par famille, sélectionné sur la validation uniquement.\n\n"
    header = ["Famille", "Graine", "Pas", "Force", "Température", "AUROC val", "AP val", "n"]
    return head + _table(header, rows)


def _quality_section(d: dict) -> str:
    q = d.get("quality")
    if not q:
        return NA
    keys = ("n", "fidelity_mean", "fidelity_median", "diversity", "memorization_frac")
    rows = [[f"`{f}`"] + [_t(d, f"quality.{f}.{k}") for k in keys] for f in FAMILIES if f in q]
    out = _table(["Famille", "n", "Fidélité moy.", "Fidélité méd.", "Diversité", "Mémorisation"], rows)
    if d.get("synthetic_manifest") is None:
        out += f"\n\nManifeste des images synthétiques : {NA}."
    return out


def _resources_section(d: dict) -> str:
    b = d.get("bench")
    if not b:
        return NA
    env = b.get("env", {})
    out = [
        f"Python {_code(env.get('python'))}, GPU {_code(env.get('gpu_name'))}, "
        f"RAM {_t(d, 'bench.env.ram_total_gb')} Go, VRAM {_t(d, 'bench.env.vram_total_gb')} Go."
    ]
    rows = [
        [f"`{s}`"] + [_t(d, f"bench.stages.{s}.{k}") for k in ("seconds", "peak_ram_gb", "peak_vram_gb")]
        for s in b.get("stages", {})
    ]
    out.append(_table(["Étape", "Durée (s)", "RAM pic (Go)", "VRAM pic (Go)"], rows))
    return "\n\n".join(out)


def conclude(d: dict, family: str) -> str:
    """Rule-derived verdict from the delta confidence interval."""
    key = f"metrics.deltas.{FAMILIES[family]}"
    try:
        lo, hi = resolve(d, key + ".ci_low"), resolve(d, key + ".ci_high")
    except KeyError:
        return f"- Famille `{family}` : {NA}."
    if not (_is_num(lo) and _is_num(hi)):
        return f"- Famille `{family}` : {NA}."
    verdict = "pas de différence démontrée"
    if lo > 0:
        verdict = "amélioration significative"
    elif hi < 0:
        verdict = "dégradation significative"
    ci = f"[{_t(d, key + '.ci_low')} ; {_t(d, key + '.ci_high')}]"
    return f"- Famille `{family}` : {verdict} (delta {_t(d, key + '.delta')}, IC {ci})."


def build_report(results_dir: Path) -> str:
    """French Markdown report; deterministic, numbers tagged with their JSON key."""
    d = load_results(results_dir)
    status = "Brouillon : non validé. Une relecture humaine (nom, décision, horodatage) est requise."
    parts = [
        "# Rapport GenAI Quality Lab\n",
        _section(1, "Contexte et question", _context()),
        _section(2, "Données", _data_section(d)),
        _section(3, "Méthodes", METHODS),
        _section(4, "Résultats sur le test réel", _results_section(d)),
        _section(5, "Effet des données synthétiques", _deltas_section(d)),
        _section(6, "Étude des paramètres (validation)", _study_section(d)),
        _section(7, "Qualité des images synthétiques", _quality_section(d)),
        _section(8, "Ressources", _resources_section(d)),
        _section(9, "Limites", LIMITS),
        _section(10, "Conclusion", "\n".join(conclude(d, f) for f in FAMILIES)),
        _section(11, "Statut de validation", status),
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
    """Return problems: unknown key, value mismatch beyond ``tol``, untagged numbers in sections 4-8."""
    data = load_results(results_dir)
    problems: list[str] = []
    for num, key in TAG_RE.findall(report_md):
        try:
            actual = resolve(data, key)
        except KeyError:
            problems.append(f"clé inconnue : {key}")
            continue
        if not _is_num(actual):
            problems.append(f"valeur non numérique pour {key}")
        elif abs(float(num) - float(actual)) > tol + 1e-12:
            problems.append(f"écart pour {key} : rapport {num}, JSON {actual}")
    return problems + _bare_numbers(report_md)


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
        (report_dir / "report.md").write_text(report_md, encoding="utf-8")
    text = (report_dir / "report.md").read_text(encoding="utf-8")
    record = {
        "reviewer": reviewer.strip(),
        "decision": decision,
        "comment": comment,
        "sha256": _sha(text),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (report_dir / "validation.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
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
