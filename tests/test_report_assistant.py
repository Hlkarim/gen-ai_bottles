"""Report assistant: tagging, verification, conclusion rules, validation status."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.report_assistant import build_report, report_status, validate_report, verify_report

TEST_M = {"auroc": 0.912, "ap": 0.9, "f1": 0.85, "precision": 0.8, "recall": 0.9, "n_pos": 40, "n_neg": 10}


def make_results(tmp_path: Path, diff=(0.02, 0.05), vae=(-0.03, 0.04)) -> Path:
    res = tmp_path / "results"
    res.mkdir()

    def delta(ci):
        return {"delta": sum(ci) / 2, "ci_low": ci[0], "ci_high": ci[1], "p_le_0": 0.1}

    scen = {
        s: {
            "n_train": {"normal": 100, "real_defect": 4, "synthetic": 50},
            "val": TEST_M,
            "test": {**TEST_M, "auroc_ci": [0.85, 0.96]},
        }
        for s in ("real_only", "real_plus_diffusion", "real_plus_vae")
    }
    files = {
        "metrics": {
            "scenarios": scen,
            "deltas": {"real_plus_diffusion": delta(diff), "real_plus_vae": delta(vae)},
            "split_fingerprint": "abc123",
        },
        "study": {
            "runs": [
                {"family": "diffusion", "seed": 1, "steps": 20, "strength": 0.8, "temperature": None,
                 "val_auroc": 0.7, "val_ap": 0.6, "n": 30},
                {"family": "diffusion", "seed": 2, "steps": 30, "strength": 0.9, "temperature": None,
                 "val_auroc": 0.8, "val_ap": 0.7, "n": 30},
                {"family": "vae", "seed": 1, "steps": None, "strength": None, "temperature": 0.5,
                 "val_auroc": 0.75, "val_ap": 0.65, "n": 30},
            ]
        },
        "quality": {
            f: {"n": 50, "fidelity_mean": 0.2, "fidelity_median": 0.19, "diversity": 0.3,
                "memorization_frac": 0.0}
            for f in ("diffusion", "vae")
        },
        "bench": {
            "env": {"python": "3.12.1", "gpu_name": "Tesla T4", "ram_total_gb": 12.7, "vram_total_gb": 15.0},
            "stages": {"generate": {"seconds": 12.5, "peak_ram_gb": 3.2, "peak_vram_gb": 9.1}},
        },
        "synthetic_manifest": {"items": []},
    }
    for stem, obj in files.items():
        (res / f"{stem}.json").write_text(json.dumps({"meta": {}, **obj}))
    return res


def test_report_verifies_clean(tmp_path):
    res = make_results(tmp_path)
    md = build_report(res)
    assert "0.912⟦metrics.scenarios.real_only.test.auroc⟧" in md
    assert "⟦metrics.scenarios.real_only.test.auroc_ci.0⟧" in md
    assert verify_report(md, res) == []
    for n in range(1, 12):
        assert f"## {n}. " in md


def test_missing_files_do_not_crash(tmp_path):
    res = tmp_path / "empty"
    res.mkdir()
    md = build_report(res)
    assert "non disponible" in md
    assert verify_report(md, res) == []


def test_tampered_value_detected(tmp_path):
    res = make_results(tmp_path)
    md = build_report(res).replace("0.912⟦", "0.500⟦", 1)
    problems = verify_report(md, res)
    assert any("metrics.scenarios.real_only.test.auroc" in p for p in problems)


def test_unknown_key_detected(tmp_path):
    res = make_results(tmp_path)
    md = build_report(res) + "\n0.5⟦metrics.nope⟧\n"
    assert any("clé inconnue" in p for p in verify_report(md, res))


def test_bare_number_in_results_section_detected(tmp_path):
    res = make_results(tmp_path)
    head = "## 4. Résultats sur le test réel\n"
    md = build_report(res).replace(head, head + "\nAUROC 0.77.\n")
    assert any("0.77" in p for p in verify_report(md, res))


def test_bare_number_in_headings_and_other_sections_ok(tmp_path):
    res = make_results(tmp_path)
    md = build_report(res).replace("## 3. Méthodes\n", "## 3. Méthodes\n\nRésolution 224 px.\n")
    assert verify_report(md, res) == []


@pytest.mark.parametrize(
    ("ci", "expected"),
    [((0.01, 0.05), "amélioration significative"), ((-0.06, -0.01), "dégradation significative"),
     ((-0.02, 0.04), "pas de différence démontrée")],
)
def test_conclusion_rule(tmp_path, ci, expected):
    res = make_results(tmp_path, diff=ci, vae=ci)
    md = build_report(res)
    concl = md.split("## 10.")[1].split("## 11.")[0]
    assert concl.count(expected) == 2


def test_conclusion_mixed_families(tmp_path):
    md = build_report(make_results(tmp_path))
    concl = md.split("## 10.")[1]
    assert "Famille `diffusion` : amélioration significative" in concl
    assert "Famille `vae` : pas de différence démontrée" in concl


def test_study_best_run_per_family(tmp_path):
    md = build_report(make_results(tmp_path))
    assert "⟦study.runs.1.val_auroc⟧" in md
    assert "⟦study.runs.0.val_auroc⟧" not in md


def test_validation_status_flow(tmp_path):
    res = make_results(tmp_path)
    md = build_report(res)
    rep = tmp_path / "report"
    assert report_status(rep, md) == "draft"
    rec = validate_report(rep, "Alice", "approved", "ok", report_md=md)
    assert rec["sha256"] and rec["timestamp_utc"]
    assert report_status(rep, md) == "approved"
    assert report_status(rep, md + "edit") == "stale"
    validate_report(rep, "Alice", "rejected", report_md=md)
    assert report_status(rep, md) == "rejected"


def test_validation_input_checks(tmp_path):
    rep = tmp_path / "report"
    with pytest.raises(ValueError):
        validate_report(rep, "Alice", "maybe", report_md="x")
    with pytest.raises(ValueError):
        validate_report(rep, "  ", "approved", report_md="x")
