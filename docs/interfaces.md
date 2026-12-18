# Contrat d'interfaces (source de vérité pour tous les modules)

Package Python : `src/` (importé comme `src.<module>` depuis la racine `MiniProjet/`).
Python 3.12. Fichiers < 400 lignes. Docstrings courtes, type hints. Aucun accès réseau dans les tests.
Tests : `pytest` depuis `MiniProjet/`, images factices générées dans `tmp_path` (jamais de vraies données).
Venv : `MiniProjet/.venv/bin/python` (torch CPU, torchvision, sklearn, fastapi, httpx, pytest, ruff).
`diffusers` n'est PAS installé localement : l'importer uniquement à l'intérieur des fonctions.

---------------------------------------------------------------------------------------------------
## src/config.py
```python
SEED: int = 42
IMAGE_SIZE: int = 256          # taille de travail des images
FEATURE_SIZE: int = 224        # entrée ResNet
VAE_SIZE: int = 128
K_SHOT: int = 4                # défauts réels par type dans train_defect
VAL_FRAC_TRAIN_GOOD: float = 0.15
VAL_FRAC_TEST_GOOD: float = 0.5
VAL_FRAC_DEFECT: float = 0.3   # fraction des défauts restants (après k-shot) allant en val
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

@dataclass(frozen=True)
class ProjectPaths:
    root: Path; data: Path; category_root: Path; splits: Path
    results: Path; models: Path; synthetic: Path; report: Path
def project_paths(root: Path | None = None, category: str = "bottle") -> ProjectPaths
    # data = root/"data"; category_root = data/category; splits = data/"splits.json"
    # results = root/"results"; models = root/"models"; synthetic = root/"results"/"synthetic"; report = root/"report"
def set_seed(seed: int) -> None            # random, numpy, torch (si installé), cudnn deterministic
def git_sha(root: Path | None = None) -> str   # "unknown" si pas de git
def get_device(prefer: str | None = None) -> str   # "cuda" > "mps" > "cpu"
def env_info() -> dict   # python, platform, cpu, ram_total_gb, gpu_name, vram_total_gb, versions torch/diffusers/sklearn
def write_json(path: Path, obj: dict, meta: dict | None = None) -> Path
    # écrit {"meta": {created_utc, git_sha, seed, **meta}, **obj} ; crée les dossiers ; indent=2
def read_json(path: Path) -> dict
```

## src/data.py
```python
class LeakageError(RuntimeError): ...
class SplitsFrozenError(RuntimeError): ...

@dataclass(frozen=True)
class Record:
    path: str          # relatif à category_root, ex. "test/broken_large/000.png"
    label: int         # 0 normal, 1 défaut
    defect: str        # "good" ou type de défaut
    split: str         # "train" | "train_defect" | "val" | "test"
    mask: str | None   # relatif à category_root, seulement si défaut
    sha256: str

def sha256_file(path: Path) -> str
def build_manifest(category_root: Path) -> list[dict]
    # parcourt train/*/* et test/*/* ; masque = ground_truth/<defect>/<stem>_mask.png si existe
    # clés : path, source_split, defect, label, mask, sha256 ; trié par path
def make_splits(category_root: Path, seed=SEED, k_shot=K_SHOT, val_frac_train_good=..., val_frac_test_good=..., val_frac_defect=...) -> dict
    # normales train/good -> train (+ val_frac_train_good en val)
    # normales test/good  -> val (val_frac_test_good) / test (reste)
    # chaque type de défaut : k_shot -> train_defect ; reste : val_frac_defect -> val, sinon test
    # retourne {"meta": {category, seed, k_shot, fractions, n_by_split, fingerprint}, "records": [asdict(Record)...]}
    # fingerprint = sha256 de la liste triée (path, split, sha256)
def save_splits(splits: dict, path: Path, force: bool = False) -> Path   # SplitsFrozenError si existe et not force
def load_splits(path: Path, category_root: Path | None = None, verify_files: bool = False) -> dict
    # vérifie fingerprint (ValueError si altéré) ; si verify_files, re-hash chaque fichier
def records(splits: dict, split: str | None = None, label: int | None = None, defect: str | None = None) -> list[Record]
def assert_no_test(paths: Iterable[Path | str], splits: dict, category_root: Path) -> None
    # LeakageError si un chemin (absolu, relatif, ou même contenu sha256) correspond à un record split=="test"
def load_image(path: Path, size: int | None = IMAGE_SIZE) -> PIL.Image.Image   # RGB, resize carré BICUBIC
def load_mask(path: Path, size: int | None = IMAGE_SIZE) -> np.ndarray          # bool HxW
```

## src/generate_diffusion.py
```python
@dataclass
class DiffusionConfig:
    model_id: str = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    steps: int = 30; strength: float = 0.9; guidance: float = 7.5; size: int = 512
    prompt: str = "a glass bottle seen from above with a {defect}, industrial inspection photo, sharp, realistic"
    negative_prompt: str = "blurry, cartoon, text, watermark"
DEFECT_PROMPTS: dict[str, str]   # broken_large/broken_small/contamination -> description anglaise
def transform_mask(mask: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray
    # rotation (0/90/180/270 + flip), échelle 0.7–1.3, translation ; garde le masque dans l'image ; non vide
def load_pipeline(model_id: str, device: str, dtype: str = "float16")   # import diffusers ici
def generate_diffusion_defects(pipe, normal_records, defect_records, category_root: Path, n: int,
                               cfg: DiffusionConfig, seed: int, out_dir: Path, splits: dict) -> list[dict]
    # assert_no_test sur toutes les sources ; pour i : normale + masque transformé d'un défaut tiré
    # generator = torch.Generator(device).manual_seed(seed + i) ; pipe(prompt=..., image=, mask_image=,
    #   num_inference_steps=cfg.steps, strength=cfg.strength, guidance_scale=cfg.guidance, generator=...).images[0]
    # sauvegarde PNG (IMAGE_SIZE) + masque ; renvoie des entrées SYNTH (voir plus bas)
```

## src/generate_vae.py
```python
@dataclass
class VAEConfig:
    size: int = VAE_SIZE; latent_dim: int = 64; epochs: int = 150; batch_size: int = 16
    lr: float = 1e-3; beta: float = 1.0; defect_weight: float = 5.0  # sur-échantillonnage des défauts
class ConvVAE(nn.Module):   # encode(x)->(mu, logvar); decode(z)->x in [0,1]; forward(x)->(recon, mu, logvar)
def vae_loss(recon, x, mu, logvar, beta) -> torch.Tensor
def train_vae(normal_records, defect_records, category_root, cfg, splits, device, seed) -> tuple[ConvVAE, list[float]]
    # assert_no_test ; augmentations légères (flip) ; renvoie modèle + historique de perte
def generate_vae_defects(vae, normal_records, defect_records, category_root, n, temperature, seed,
                         out_dir, splits, device) -> list[dict]
    # z = mu + temperature*sigma*eps autour d'un défaut réel tiré ; decode ; remonte en IMAGE_SIZE
    # composite : normale tirée, pixels du masque du défaut source remplacés par le décodé (bord adouci)
```

Entrée SYNTH (une par image synthétique, listée dans `results/synthetic_manifest.json`) :
```python
{"path": str (relatif à root), "family": "diffusion"|"vae", "defect": str, "seed": int,
 "steps": int|None, "strength": float|None, "guidance": float|None, "temperature": float|None,
 "source_normal": str, "source_defect": str, "mask_path": str, "sha256": str}
```

## src/features.py
```python
class FeatureExtractor:
    def __init__(self, device: str = "cpu", pretrained: bool = True, image_size: int = FEATURE_SIZE)
        # ResNet-18 torchvision, eval, no_grad ; pretrained=False pour les tests (pas de téléchargement)
    def global_features(self, images: list[PIL.Image.Image], batch_size: int = 32) -> np.ndarray  # (N, 384) avgpool concat layer2+layer3
    def patch_features(self, images, batch_size: int = 16) -> np.ndarray  # (N, P, 384) layer3 grid, layer2 avgpool 3x3 + resize
```

## src/detect.py
```python
class PatchCoreLite:
    def __init__(self, memory_size: int = 10000, k: int = 1, seed: int = SEED)
    def fit(self, patch_feats: np.ndarray) -> "PatchCoreLite"   # (N,P,D) normales -> banque sous-échantillonnée (aléatoire)
    def score(self, patch_feats: np.ndarray) -> np.ndarray       # (N,) max sur patchs de la distance kNN
class SupervisedDetector:
    def __init__(self, C: float = 1.0, seed: int = SEED)        # StandardScaler + LogisticRegression(class_weight="balanced", max_iter=5000)
    def fit(self, X: np.ndarray, y: np.ndarray) -> "SupervisedDetector"
    def score(self, X: np.ndarray) -> np.ndarray                 # proba classe 1
def save_bundle(path: Path, *, kind: str, model, threshold: float, scenario: str, feature_size: int, meta: dict) -> Path  # joblib
def load_bundle(path: Path) -> dict   # FileNotFoundError si absent ; ValueError si clés manquantes
```

## src/evaluate.py
```python
def choose_threshold(y_val: np.ndarray, s_val: np.ndarray) -> float      # maximise F1 sur val
def compute_metrics(y, s, threshold: float) -> dict
    # auroc, ap, f1, precision, recall, threshold, n_pos, n_neg, tp, fp, tn, fn (float/int Python natifs)
def bootstrap_ci(y, s, metric: str = "auroc", n_boot: int = 1000, seed: int = SEED, alpha: float = 0.05) -> tuple[float, float]
def paired_bootstrap_delta(y, s_a, s_b, n_boot=1000, seed=SEED) -> dict   # AUROC(b)-AUROC(a): delta, ci_low, ci_high, p_le_0
class Bench:   # with Bench("stage") as b: ... ; b.result -> {"seconds", "peak_ram_gb", "peak_vram_gb"}
```

## src/quality.py
```python
def fidelity(synth: np.ndarray, real: np.ndarray) -> dict      # distance cosinus au plus proche réel : mean, median
def diversity(synth: np.ndarray) -> float                       # distance cosinus moyenne entre paires (0 si <2)
def memorization(synth: np.ndarray, sources: np.ndarray, thr: float = 0.98) -> dict  # frac, n_flagged (sim cos ligne à ligne)
def quality_report(synth, real_defect, sources) -> dict          # {"n", "fidelity_mean", "fidelity_median", "diversity", "memorization_frac"}
```

## Schémas des résultats (`results/`)
- `metrics.json` : `{"meta":..., "scenarios": {<nom>: {"n_train": {"normal": int, "real_defect": int, "synthetic": int},
  "val": {metrics}, "test": {metrics + "auroc_ci": [lo, hi]}}}, "deltas": {<nom>: {delta, ci_low, ci_high, p_le_0}},
  "selection": {<famille>: {params retenus sur val}}, "split_fingerprint": str}`
  Noms de scénarios : `patchcore`, `real_only`, `real_plus_diffusion`, `real_plus_vae`, `synth_only_diffusion`, `synth_only_vae`.
  `deltas` comparent chaque scénario à `real_only`.
- `study.json` : `{"meta":..., "runs": [{"family", "seed", "steps", "strength", "temperature", "val_auroc", "val_ap", "n"}]}`
- `quality.json` : `{"meta":..., "diffusion": quality_report, "vae": quality_report}`
- `bench.json` : `{"meta":..., "env": env_info(), "stages": {<étape>: Bench.result}}`
- `synthetic_manifest.json` : `{"meta":..., "items": [SYNTH, ...]}`

## src/report_assistant.py
```python
def build_report(results_dir: Path) -> str
    # Markdown FR : contexte, données (n par split, fingerprint), méthodes, tableau des scénarios (test),
    # deltas avec IC, étude des paramètres (val), qualité, ressources, limites, recommandations, statut.
    # Chaque nombre issu des JSON est écrit `valeur⟦clé.pointée⟧`, ex. `0.912⟦metrics.scenarios.real_only.test.auroc⟧`
    # La conclusion (amélioration / pas d'amélioration) est dérivée par règle : IC du delta > 0 => amélioration.
def verify_report(report_md: str, results_dir: Path, tol: float = 5e-4) -> list[str]
    # renvoie la liste des problèmes : clé inconnue, valeur différente, nombre non balisé dans les sections de résultats
def validate_report(report_dir: Path, reviewer: str, decision: str, comment: str = "") -> dict
    # decision in {"approved", "rejected"} ; écrit report/validation.json avec horodatage et sha256 du rapport
def report_status(report_dir: Path, report_md: str) -> str   # "draft" | "approved" | "rejected" | "stale" (sha différent)
```

## app/main.py (FastAPI)
```python
def create_app(root: Path | None = None) -> FastAPI   # factory pour les tests (racine projet injectée)
# GET  /            page HTML (formulaire d'upload, liens résultats/rapport)
# GET  /health      {"status": "ok", "model_loaded": bool}
# POST /predict     multipart "file" -> {"score", "is_defect", "threshold", "scenario", "latency_ms"}
#                   400 vide / corrompue ; 413 > 10 Mo ou > 40 Mpx ; 415 type non PNG/JPEG ; 503 modèle absent
# GET  /results     metrics.json (404 si absent)
# GET  /report      Markdown (text/markdown, Content-Disposition attachment) généré par build_report + statut
# POST /report/validate  JSON {"reviewer", "decision", "comment"} -> validation.json (422 si invalide)
```
Le modèle servi = `models/detector.joblib` (bundle de `save_bundle`), features via `FeatureExtractor(pretrained=True)`
chargé paresseusement ; dans les tests, injecter un extracteur factice via `app.state.extractor`.
