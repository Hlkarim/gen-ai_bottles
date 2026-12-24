"""Simple OpenAI-compatible BYOK chat helper grounded in project results."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from src.config import ProjectPaths, read_json

# Provider presets kept server-side (avoids external URLs in static HTML).
PROVIDERS: dict[str, dict[str, str]] = {
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
    },
    "gemini": {
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-3.5-flash-lite",
    },
    "groq": {
        "label": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "openai/gpt-4o-mini",
    },
    "custom": {
        "label": "Custom (OpenAI-compatible)",
        "base_url": "",
        "default_model": "",
    },
}

MAX_CONTEXT_CHARS = 18_000
MAX_REPORT_EXCERPT = 7_000


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except Exception:
        return None


def _fmt_float(value: Any, digits: int = 3) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return "n/d"


def build_context(paths: ProjectPaths, last_prediction: dict[str, Any] | None = None) -> str:
    """Build a compact, grounded system prompt from the actual project artifacts."""
    lines: list[str] = [
        "Tu es l'assistant conversationnel du projet GenAI Quality Lab (Master 2 IA générative).",
        "Tu réponds aux questions de l'utilisateur sur la méthodologie d'entraînement, le protocole "
        "expérimental, les métriques, l'interprétation des résultats, les limites et les recommandations.",
        "Règles strictes :",
        "- Appuie-toi uniquement sur le contexte ci-dessous. N'invente aucun chiffre ni résultat.",
        "- Si une information n'est pas présente dans le contexte, dis-le clairement.",
        "- Réponds de manière claire, concise et structurée, dans la langue de l'utilisateur "
        "(français par défaut).",
        "",
        "=== CONTEXTE MÉTHODOLOGIQUE ===",
        "- Jeu de données : MVTec AD, catégorie `bottle` (209 normales d'entraînement ; test d'origine : "
        "20 normales, 63 défauts répartis en broken_large, broken_small, contamination). "
        "Images redimensionnées à 256 px.",
        "- Rareté des défauts simulée : k = 4 défauts réels par type (train_defect = 12).",
        "- Partitions figées avant toute génération (SHA-256) dans data/splits.json : train (146 normales), "
        "train_defect (12 défauts), val (63 normales + 15 défauts), test (20 normales + 36 défauts). "
        "Garde anti-fuite (LeakageError) et verrou de test unique (.test_lock.json).",
        "- Deux familles génératives obligatoires :",
        "  1. Diffusion (ADR-002) : inpainting Stable Diffusion 1.5 (fp16) sur images normales de train "
        "avec masques transformés issus de train_defect ; recomposition de la région masquée sur l'original. "
        "Grille : steps {10, 20, 40} x strength {0.6, 0.8, 1.0} x 3 graines (27 runs).",
        "  2. VAE convolutionnel (ADR-003) : entraîné à 128 px sur train + train_defect ; échantillonnage "
        "latent z = mu + tau * sigma * eps autour des défauts réels (tau in {0.5, 1.0, 1.5} x 3 graines, "
        "9 runs), puis collage via le masque source.",
        "- Contrôles & baselines sans IA générative (ADR-007) : normales synthétiques de contrôle (label 0) "
        "pour détecter un raccourci d'artefact via GroupKFold(5) (seuil d'alerte 0.7), plus baselines "
        "copypaste et augment de même taille (30 images).",
        "- Détecteur (ADR-004) : extracteur gelé commun ResNet-18 ImageNet (couches 2-3, 384 dim). "
        "Référence non supervisée PatchCore-lite (banque mémoire de patchs, coreset glouton, distance kNN). "
        "Scénarios supervisés : régression logistique sur embedding global, poids équilibrés, "
        "seuil de Youden fixé sur val.",
        "- Statistiques (ADR-008) : IC 95 % bootstrap stratifié apparié (1000 rééchantillonnages, "
        "graine 42), correction de Holm sur les 6 contrastes primaires, "
        "marge de non-infériorité m = 0.05 d'AUROC.",
        "- Question centrale : les données synthétiques améliorent-elles réellement la détection sur des "
        "images réelles inédites ? Un gain n'est attribuable au générateur que s'il bat aussi copypaste "
        "et augment.",
    ]

    metrics = _read_optional_json(paths.results / "metrics.json")
    if metrics:
        lines.append("")
        lines.append("=== RÉSULTATS MESURÉS (results/metrics.json) ===")
        scenarios = metrics.get("scenarios", {})
        if scenarios:
            lines.append("Performances sur le test réel (AUROC [IC 95 %], AP, F1, Précision, Rappel) :")
            for name, sc in scenarios.items():
                t = sc.get("test", {})
                ci = t.get("auroc_ci", [None, None])
                lines.append(
                    f"- {name}: AUROC={_fmt_float(t.get('auroc'))} "
                    f"[{_fmt_float(ci[0])}; {_fmt_float(ci[1])}], "
                    f"AP={_fmt_float(t.get('ap'))}, F1={_fmt_float(t.get('f1'))}, "
                    f"Prec={_fmt_float(t.get('precision'))}, Rec={_fmt_float(t.get('recall'))}"
                )

        contrasts = metrics.get("contrasts", {})
        holm = metrics.get("holm", {})
        if contrasts:
            lines.append("Contrastes primaires (Delta AUROC = A - B, IC 95 %, p Holm) :")
            for key, c in contrasts.items():
                lines.append(
                    f"- {key}: delta={_fmt_float(c.get('delta'))} "
                    f"[{_fmt_float(c.get('ci_low'))}; {_fmt_float(c.get('ci_high'))}], "
                    f"p_two_sided={_fmt_float(c.get('p_two_sided'))}, "
                    f"p_holm={_fmt_float(holm.get(key))}"
                )

        shortcut = metrics.get("shortcut", {})
        if shortcut:
            lines.append("Diagnostic de raccourci (AUROC normales synthétiques vs réelles, limite 0.700) :")
            for fam, info in shortcut.items():
                lines.append(f"- {fam}: AUROC={_fmt_float(info.get('auroc'))} ({info.get('note', '')})")

    quality = _read_optional_json(paths.results / "quality.json")
    if quality:
        lines.append("")
        lines.append("=== QUALITÉ DES SYNTHÉTIQUES (results/quality.json) ===")
        for fam, q in quality.items():
            if not isinstance(q, dict):
                continue
            lines.append(
                f"- {fam}: n={q.get('n')}, fidelite_moy={_fmt_float(q.get('fidelity_mean'))}, "
                f"diversite={_fmt_float(q.get('diversity'))}, "
                f"quasi_identique_source={_fmt_float(q.get('memorization_frac'))}"
            )

    bench = _read_optional_json(paths.results / "bench.json")
    if bench:
        env = bench.get("env", {})
        stages = bench.get("stages", {})
        lines.append("")
        lines.append("=== RESSOURCES (results/bench.json) ===")
        lines.append(
            f"Matériel : GPU={env.get('gpu_name', 'n/d')}, "
            f"RAM={_fmt_float(env.get('ram_total_gb'), 2)} Go, "
            f"VRAM={_fmt_float(env.get('vram_total_gb'), 2)} Go."
        )
        for name, st in stages.items():
            lines.append(
                f"- {name}: {_fmt_float(st.get('seconds'), 1)} s, "
                f"RAM pic={_fmt_float(st.get('peak_ram_gb'), 2)} Go, "
                f"VRAM pic={_fmt_float(st.get('peak_vram_gb'), 2)} Go"
            )

    report_path = paths.report / "report.md"
    if report_path.is_file():
        report_text = report_path.read_text(encoding="utf-8", errors="replace")
        # Keep the conclusions and recommendations sections if present.
        idx = report_text.find("## 10. Limites")
        excerpt = report_text[idx:] if idx != -1 else report_text[-MAX_REPORT_EXCERPT:]
        lines.append("")
        lines.append("=== EXTRAIT DU RAPPORT (LIMITES, CONCLUSION, RECOMMANDATIONS) ===")
        lines.append(excerpt[:MAX_REPORT_EXCERPT])

    if last_prediction:
        verdict = "DÉFAUT DÉTECTÉ" if last_prediction.get("is_defect") else "CONFORME"
        lines.append("")
        lines.append("=== DERNIÈRE IMAGE ANALYSÉE DANS L'APPLICATION ===")
        if last_prediction.get("filename"):
            lines.append(f"- Fichier : {last_prediction['filename']}")
        lines.append(
            f"- Verdict : {verdict} | Score : {_fmt_float(last_prediction.get('score'))} "
            f"| Seuil : {_fmt_float(last_prediction.get('threshold'))} "
            f"| Scénario : {last_prediction.get('scenario', 'n/d')} "
            f"| Latence : {_fmt_float(last_prediction.get('latency_ms'), 1)} ms"
        )

    return "\n".join(lines)[:MAX_CONTEXT_CHARS]


def resolve_endpoint(provider: str, base_url: str | None, model: str | None) -> tuple[str, str]:
    """Return (completions_url, model_name) for the requested provider."""
    preset = PROVIDERS.get(provider)
    if preset is None:
        raise ValueError(f"Fournisseur inconnu : {provider}")
    raw_base = (base_url or preset["base_url"]).strip().rstrip("/")
    if not raw_base:
        raise ValueError("URL de base manquante pour ce fournisseur.")
    if not (raw_base.startswith("https://") or raw_base.startswith("http://")):
        raise ValueError("L'URL de base doit commencer par http:// ou https://.")
    chosen_model = (model or preset["default_model"]).strip()
    if not chosen_model:
        raise ValueError("Nom du modèle manquant.")
    endpoint = raw_base if raw_base.endswith("/chat/completions") else f"{raw_base}/chat/completions"
    return endpoint, chosen_model


class ChatUpstreamError(RuntimeError):
    """Error raised when the external LLM provider returns a failure."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def call_llm(
    *,
    api_key: str,
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float = 30.0,
) -> str:
    """Send a chat completions request to an OpenAI-compatible endpoint.

    The API key is used strictly in memory for the Authorization header and never logged.
    """
    payload = json.dumps({"model": model, "messages": messages, "temperature": 0.2}).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "genai-quality-lab/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise ChatUpstreamError(exc.code, f"Erreur fournisseur ({exc.code}) : {body}") from None
    except urllib.error.URLError as exc:
        raise ChatUpstreamError(502, f"Impossible de joindre le fournisseur IA : {exc.reason}") from None
    except (TimeoutError, OSError) as exc:
        raise ChatUpstreamError(504, f"Délai dépassé lors de l'appel IA : {exc}") from None
    except json.JSONDecodeError:
        raise ChatUpstreamError(502, "Réponse JSON invalide du fournisseur IA.") from None

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ChatUpstreamError(502, "Format de réponse inattendu du fournisseur IA.") from None
    if not isinstance(content, str) or not content.strip():
        raise ChatUpstreamError(502, "Réponse vide du fournisseur IA.")
    return content.strip()
