"""Regenerate the API part of docs/interfaces.md from the code (python scripts/gen_interfaces.py)."""
from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODULES = ["config", "data", "augment", "generate_diffusion", "generate_vae", "features", "detect", "evaluate",
           "quality", "pipeline", "analysis", "report_assistant"]

SCHEMAS = """
## Schémas des résultats (`results/`)
- `metrics.json` : `scenarios.<nom>.{kind, n_train{normal, real_defect, synthetic, synthetic_normal}, threshold,
  val{métriques}, test{auroc, ap, f1, precision, recall, threshold, n_pos, n_neg, tp, fp, tn, fn, auroc_ci}}`,
  `deltas.<nom>.{delta, ci_low, ci_high, p_le_0, n_boot}` (vs `real_only`), `holm.<nom>`,
  `run_level.<famille>.{n_runs, mean_delta, sd_delta, min_delta, max_delta, frac_runs_positive}`,
  `shortcut.<famille>.auroc`, `margin`, `threshold_rule`, `selection`, `served_scenario`,
  `split_fingerprint`, `n_by_split`.
- `study.json` : `runs[]{family, steps, strength, temperature, seed, effective_steps, val_auroc, val_ap,
  val_delta, n, run_key}`, `settings[]{…, val_auroc_mean, val_auroc_sd, val_ap_mean, val_delta_mean, n_seeds,
  run_keys}`, `selection.<famille>`, `baseline_val_auroc`, `groups.<run_key>: [indices du manifeste]`.
- `quality.json` : `<ensemble>.{n, fidelity_mean, fidelity_median, diversity, memorization_frac,
  source_similarity_mean, memorization_threshold}` pour diffusion, vae, copypaste, augment.
- `bench.json` : `env{python, platform, cpu, ram_total_gb, gpu_name, vram_total_gb, versions}`,
  `stages.<étape>.{seconds, peak_ram_gb, peak_vram_gb}`.
- `synthetic_manifest.json` : `items[]{path, family, label, defect, seed, steps, strength, effective_steps,
  guidance, temperature, source_normal, source_defect, mask_path, sha256}` (chemins relatifs à la racine).
- `examples.json` : `scenario`, `true_positives|false_negatives|false_positives[]{path, defect, score}`.
- Chaque JSON contient `meta{created_utc, git_sha, seed}`. NaN est écrit `null`.

## API web (`app/main.py`)
`GET /` · `GET /health` · `POST /predict` (multipart `file`) · `GET /results` · `GET /report` ·
`POST /report/validate` `{reviewer, decision: approved|rejected, comment}` — codes d'erreur : voir `docs/spec.md` A1–A4.
"""


def public(mod) -> list[str]:
    lines = []
    for name, obj in vars(mod).items():
        if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
            continue
        if inspect.isclass(obj):
            try:
                sig = str(inspect.signature(obj))
            except (TypeError, ValueError):
                sig = ""
            lines.append(f"class {name}{sig}")
            for m, fn in vars(obj).items():
                if inspect.isfunction(fn) and not m.startswith("_"):
                    lines.append(f"    def {m}{inspect.signature(fn)}")
        elif inspect.isfunction(obj):
            lines.append(f"def {name}{inspect.signature(obj)}")
    return lines


def main() -> Path:
    out = ["# Contrat d'interfaces", "",
           "Généré par `scripts/gen_interfaces.py` à partir du code (ne pas éditer à la main la partie API).", ""]
    for name in MODULES:
        mod = importlib.import_module(f"src.{name}")
        doc = (mod.__doc__ or "").strip().splitlines()[0] if mod.__doc__ else ""
        out += [f"## src/{name}.py — {doc}", "```python", *public(mod), "```", ""]
    path = ROOT / "docs" / "interfaces.md"
    path.write_text("\n".join(out) + SCHEMAS)
    return path


if __name__ == "__main__":
    print(main())
