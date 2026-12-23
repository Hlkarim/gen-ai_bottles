"""Recommendations section: each rule fires on its measured trigger, and every number is verified."""
from src.report_assistant import build_report, verify_report
from src.report_reco import NONE_TEXT, recommendations
from tests.test_report_assistant import make_results


def _contrast(lo, hi):
    return {"a": "x", "b": "y", "delta": (lo + hi) / 2, "ci_low": lo, "ci_high": hi, "p_two_sided": 0.5}


EXTRA = {
    "shortcut": {
        "vae": {"auroc": 0.95, "measured_on": "ctrl"},
        "diffusion": {"auroc": 0.55, "measured_on": "ctrl"},
    },
    "contrasts": {
        "real_plus_vae_vs_real_only": _contrast(0.01, 0.07),
        "real_plus_vae_vs_real_plus_copypaste": _contrast(-0.01, 0.02),
        "real_plus_diffusion_vs_real_only": _contrast(-0.11, 0.05),
    },
    "served_scenario": "patchcore",
    "margin": 0.05,
    "design": {"test_n_pos": 36, "test_n_neg": 20},
}


def _section(md: str) -> str:
    return md.split("## 12.")[1].split("## 13.")[0]


def test_rules_fire_and_numbers_verify(tmp_path):
    res = make_results(tmp_path, metrics_extra=EXTRA)
    md = build_report(res)
    reco = _section(md)
    assert "Supprimer la signature de génération `vae`" in reco
    assert "signature de génération `diffusion`" not in reco  # 0.55 under the limit
    assert "Préférer le copier-coller à `vae`" in reco
    assert "Agrandir le test pour trancher sur `diffusion`" in reco
    assert "Servir `patchcore`" in reco
    assert verify_report(md, res) == []


def test_untagged_number_in_recommendations_is_flagged(tmp_path):
    res = make_results(tmp_path, metrics_extra=EXTRA)
    md = build_report(res).replace("## 12. Recommandations\n", "## 12. Recommandations\n\nGain de 0.42.\n")
    assert any("section 12" in p for p in verify_report(md, res))


def test_no_results_gives_fallback():
    assert recommendations({}) == NONE_TEXT
