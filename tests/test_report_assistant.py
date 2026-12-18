"""Report assistant: tagging, verification, conclusion rules, validation status."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.report_assistant import build_report, report_status, validate_report, verify_report

TEST_M = {"auroc": 0.912, "ap": 0.9, "f1": 0.85, "precision": 0.8, "recall": 0.9, "n_pos": 40, "n_neg": 10}


def make_results(
    tmp_path: Path, diff=(0.02, 0.05), vae=(-0.03, 0.04), metrics_extra=None, study_extra=None,
    extra_scenarios=(),
) -> Path:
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
        for s in ("real_only", "real_plus_diffusion", "real_plus_vae", *extra_scenarios)
    }
    files = {
        "metrics": {
            "scenarios": scen,
            "deltas": {"real_plus_diffusion": delta(diff), "real_plus_vae": delta(vae)},
            "split_fingerprint": "abc123",
            **(metrics_extra or {}),
        },
        "study": {
            "runs": [
                {"family": "diffusion", "seed": 1, "steps": 20, "strength": 0.8, "temperature": None,
                 "val_auroc": 0.7, "val_ap": 0.6, "n": 30},
                {"family": "diffusion", "seed": 2, "steps": 30, "strength": 0.9, "temperature": None,
                 "val_auroc": 0.8, "val_ap": 0.7, "n": 30},
                {"family": "vae", "seed": 1, "steps": None, "strength": None, "temperature": 0.5,
                 "val_auroc": 0.75, "val_ap": 0.65, "n": 30},
            ],
            **(study_extra or {}),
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
    for n in range(1, 13):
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
    [((0.01, 0.05), "amélioration significative"),  # R2 positive
     ((-0.06, -0.01), "dégradation significative"),  # R2 negative
     ((-0.02, 0.04), "effet négligeable démontré"),  # R2 within margin 0.05
     ((-0.08, 0.06), "non concluant : l'IC")],  # R2 inconclusive
)
def test_conclusion_rule(tmp_path, ci, expected):
    res = make_results(tmp_path, diff=ci, vae=ci)
    concl = build_report(res).split("## 11.")[1].split("## 12.")[0]
    assert concl.count(expected) == 2
    if expected.startswith("non concluant"):
        assert "trop large pour conclure" in concl


def test_conclusion_mixed_families(tmp_path):
    md = build_report(make_results(tmp_path))
    concl = md.split("## 11.")[1]
    assert "Famille `diffusion` : amélioration significative" in concl
    assert "Famille `vae` : effet négligeable démontré" in concl  # (-0.03, 0.04) inside +-0.05


def test_conclusion_uses_margin_from_metrics(tmp_path):
    res = make_results(tmp_path, diff=(-0.02, 0.04), vae=(-0.02, 0.04), metrics_extra={"margin": 0.03})
    concl = build_report(res).split("## 11.")[1]
    assert "0.030⟦metrics.margin⟧" in concl and "non concluant" in concl
    assert verify_report(build_report(res), res) == []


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


NEW_SCEN = ("real_plus_copypaste", "real_plus_augment", "real_plus_diffusion_ctrl", "real_plus_vae_ctrl")


def test_new_scenarios_rendered_generically(tmp_path):  # R2
    res = make_results(tmp_path, extra_scenarios=(*NEW_SCEN, "mystery"))
    md = build_report(res)
    sec4 = md.split("## 4.")[1].split("## 5.")[0]
    for s in (*NEW_SCEN, "mystery"):
        assert f"`{s}`" in sec4
        assert f"⟦metrics.scenarios.{s}.test.auroc⟧" in sec4
    assert "- `mystery` : mystery" in sec4  # fallback description is the name
    assert "copier-coller" in sec4
    assert verify_report(md, res) == []


def test_deltas_generic_and_holm(tmp_path):  # R2
    res = make_results(tmp_path, metrics_extra={"holm": {"real_plus_diffusion": 0.04}})
    data = json.loads((res / "metrics.json").read_text())
    data["deltas"]["real_plus_copypaste"] = {"delta": 0.01, "ci_low": -0.01, "ci_high": 0.03, "p_le_0": 0.2}
    (res / "metrics.json").write_text(json.dumps(data))
    md = build_report(res)
    assert "⟦metrics.deltas.real_plus_copypaste.ci_low⟧" in md
    assert "0.040⟦metrics.holm.real_plus_diffusion⟧" in md
    assert verify_report(md, res) == []


def test_run_level_and_shortcut_blocks(tmp_path):  # R2
    rl = {"n_runs": 8, "mean_delta": 0.02, "sd_delta": 0.01, "min_delta": -0.01, "max_delta": 0.05,
          "frac_runs_positive": 0.75}
    shortcut = {"diffusion": {"auroc": 0.93}, "vae": {"auroc": 0.52}}
    extra = {"run_level": {"diffusion": rl}, "shortcut": shortcut}
    res = make_results(tmp_path, metrics_extra=extra)
    md = build_report(res)
    assert "8⟦metrics.run_level.diffusion.n_runs⟧" in md
    assert "0.750⟦metrics.run_level.diffusion.frac_runs_positive⟧" in md
    assert "0.930⟦metrics.shortcut.diffusion.auroc⟧" in md
    assert "raccourci probable" in md.split("## 8.")[1].split("## 9.")[0]
    concl = md.split("## 11.")[1]
    assert "raccourci probable" in concl and "`vae` : AUROC" not in concl
    assert verify_report(md, res) == []


def test_copypaste_side_by_side(tmp_path):  # R2
    res = make_results(tmp_path)
    data = json.loads((res / "metrics.json").read_text())
    data["deltas"]["real_plus_copypaste"] = {"delta": 0.01, "ci_low": -0.01, "ci_high": 0.03, "p_le_0": 0.2}
    (res / "metrics.json").write_text(json.dumps(data))
    concl = build_report(res).split("## 11.")[1]
    assert "face au copier-coller" in concl and "⟦metrics.deltas.real_plus_copypaste.delta⟧" in concl


def test_selection_shown_even_with_ties(tmp_path):  # R2
    sel = {"diffusion": {"steps": 20, "strength": 0.8, "seed": 1, "val_auroc": 0.8, "val_auroc_mean": 0.78,
                         "val_auroc_sd": 0.02, "n_seeds": 3, "effective_steps": 16,
                         "run_keys": ["diffusion|20|0.8|1"]}}
    runs = [{"family": "diffusion", "seed": s, "steps": 20, "strength": 0.8, "temperature": None,
             "val_auroc": 0.8, "val_ap": 0.7, "n": 30} for s in (1, 2)]
    res = make_results(tmp_path, study_extra={"selection": sel, "runs": runs})
    sec6 = build_report(res).split("## 7.")[1].split("## 8.")[0]
    assert "⟦study.selection.diffusion.seed⟧" in sec6
    assert "⟦study.selection.diffusion.val_auroc_sd⟧" in sec6
    assert "⟦study.selection.diffusion.effective_steps⟧" in sec6
    assert "⟦study.runs." not in sec6
    assert verify_report(build_report(res), res) == []


def test_settings_table_and_baseline(tmp_path):  # R2
    st = [{"family": "diffusion", "steps": 20, "strength": 0.8, "temperature": None, "effective_steps": 16,
           "val_auroc_mean": 0.78, "val_auroc_sd": 0.02, "n_seeds": 3, "val_delta_mean": 0.01}]
    res = make_results(tmp_path, study_extra={"settings": st, "baseline_val_auroc": 0.7})
    md = build_report(res)
    assert "⟦study.settings.0.val_delta_mean⟧" in md
    assert "0.700⟦study.baseline_val_auroc⟧" in md
    assert verify_report(md, res) == []


def test_nan_and_none_render_nd_without_mismatch(tmp_path):  # R2
    res = make_results(tmp_path)
    data = json.loads((res / "metrics.json").read_text())
    data["scenarios"]["real_only"]["test"]["f1"] = float("nan")
    data["scenarios"]["real_only"]["test"]["recall"] = None
    (res / "metrics.json").write_text(json.dumps(data))  # json writes NaN
    md = build_report(res)
    assert "⟦metrics.scenarios.real_only.test.f1⟧" not in md
    assert "n/d" in md and verify_report(md, res) == []


def test_verify_flags_nan_tag(tmp_path):  # R2
    res = make_results(tmp_path)
    data = json.loads((res / "metrics.json").read_text())
    data["scenarios"]["real_only"]["test"]["f1"] = float("nan")
    (res / "metrics.json").write_text(json.dumps(data))
    k = "⟦metrics.scenarios.real_only.test.f1⟧"
    md = build_report(res) + f"\nnan{k}\n0.85{k}\n"
    problems = verify_report(md, res)
    assert len([p for p in problems if "real_only.test.f1" in p]) == 2


def test_limits_mention_new_limits(tmp_path):  # R1
    md = build_report(make_results(tmp_path))
    lim = md.split("## 10.")[1].split("## 11.")[0]
    for word in ("k-shot", "PatchCore", "dilu", "fp16", "intervalles"):
        assert word in lim


def test_validate_report_writes_atomically_no_temp_left(tmp_path):  # R3
    rep = tmp_path / "report"
    validate_report(rep, "Alice", "approved", report_md="x")
    assert sorted(p.name for p in rep.iterdir()) == ["report.md", "validation.json"]


def _contrast(delta, lo, hi, a="x", b="y"):
    return {"a": a, "b": b, "delta": delta, "ci_low": lo, "ci_high": hi, "p_le_0": 0.01,
            "p_ge_0": 0.99, "p_two_sided": 0.02, "n_boot": 2000}


def _contrasts(vs_real, vs_copy, vs_aug, fam="diffusion"):
    p = f"real_plus_{fam}"
    return {f"{p}_vs_real_only": _contrast(*vs_real, a=p, b="real_only"),
            f"{p}_vs_real_plus_copypaste": _contrast(*vs_copy, a=p, b="real_plus_copypaste"),
            f"{p}_vs_real_plus_augment": _contrast(*vs_aug, a=p, b="real_plus_augment")}


GOOD, NULL = (0.04, 0.02, 0.06), (0.0, -0.02, 0.02)


def _concl(tmp_path, vs_real, vs_copy, vs_aug):
    extra = {"contrasts": _contrasts(vs_real, vs_copy, vs_aug)}
    res = make_results(tmp_path, metrics_extra=extra)
    md = build_report(res)
    assert verify_report(md, res) == []
    return md.split("## 11.")[1].split("## 12.")[0].split("Famille `vae`")[0]


def test_contrasts_table_holm_and_verify(tmp_path):
    c = _contrasts(GOOD, GOOD, GOOD)
    names = list(c)
    extra = {"contrasts": c, "primary_family": names[:2], "holm": {n: 0.03 for n in names}}
    res = make_results(tmp_path, metrics_extra=extra)
    md = build_report(res)
    sec5 = md.split("## 5. Question principale")[1].split("## 6.")[0]
    assert f"⟦metrics.contrasts.{names[0]}.p_two_sided⟧" in sec5
    assert f"0.030⟦metrics.holm.{names[1]}⟧" in sec5
    assert names[2] not in sec5 and "proxy bootstrap" in sec5
    assert "⟦metrics.holm." not in md.split("## 6.")[1].split("## 7.")[0]
    assert verify_report(md, res) == []


def test_conclusion_attributable(tmp_path):
    concl = _concl(tmp_path, GOOD, GOOD, GOOD)
    assert "Le gain est attribuable au modèle génératif" in concl
    assert "non attribuable" not in concl


def test_conclusion_improvement_not_attributable(tmp_path):
    concl = _concl(tmp_path, GOOD, GOOD, NULL)
    assert "non attribuable au modèle génératif (une baseline simple fait aussi bien)" in concl


def test_conclusion_no_improvement(tmp_path):
    concl = _concl(tmp_path, NULL, GOOD, GOOD)
    assert "attribuable" not in concl and "Famille `diffusion` : effet négligeable" in concl


def test_run_level_ci_winners_curse_and_design(tmp_path):
    rl = {"n_runs": 8, "mean_delta": 0.02, "ci_low": 0.0, "ci_high": 0.03, "sd_delta": 0.01,
          "min_delta": -0.01, "max_delta": 0.05, "frac_runs_positive": 0.75,
          "selected_setting_delta": 0.05}
    design = {"n_boot": 2000, "bootstrap_seed": 7, "val_n_pos": 12, "val_n_neg": 20, "test_n_pos": 40,
              "test_n_neg": 10, "shortcut_limit": 0.6, "device": "cuda",
              "ctrl_setting": {"diffusion": {"steps": 20, "strength": 0.8}}}
    sc = {"diffusion": {"auroc": 0.65, "measured_on": "val normales 12"}}
    res = make_results(tmp_path, metrics_extra={"run_level": {"diffusion": rl}, "design": design,
                                                "shortcut": sc})
    md = build_report(res)
    assert "⟦metrics.run_level.diffusion.ci_high⟧" in md
    assert "⟦metrics.run_level.diffusion.selected_setting_delta⟧" in md
    assert "Malédiction du vainqueur" in md
    sec2 = md.split("## 2.")[1].split("## 3.")[0]
    for k in ("val_n_pos", "test_n_neg", "n_boot", "bootstrap_seed", "ctrl_setting.diffusion.steps"):
        assert f"⟦metrics.design.{k}⟧" in sec2
    assert "`cuda`" in sec2
    sec8 = md.split("## 8.")[1].split("## 9.")[0]
    assert "`val normales 12`" in sec8 and "0.600⟦metrics.design.shortcut_limit⟧" in sec8
    concl = md.split("## 11.")[1]
    assert "raccourci probable" in concl and "IC larges : peu de normales au test" in concl
    assert verify_report(md, res) == []


def test_conclusion_flags_holm_non_significance(tmp_path):
    res = make_results(tmp_path, diff=(0.01, 0.05), vae=(0.01, 0.05),
                       metrics_extra={"holm": {"real_plus_diffusion": 0.12, "real_plus_vae": 0.01}})
    md = build_report(res)
    concl = md.split("## 11.")[1].split("## 12.")[0]
    assert ("Famille `diffusion` : amélioration selon l'IC non ajusté, non significative après "
            "correction de Holm (p ajusté 0.120⟦metrics.holm.real_plus_diffusion⟧)") in concl
    assert "Famille `vae` : amélioration significative" in concl
    assert verify_report(md, res) == []
