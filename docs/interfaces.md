# Contrat d'interfaces

Généré par `scripts/gen_interfaces.py` à partir du code (ne pas éditer à la main la partie API).

## src/config.py — Global settings, seeds, paths and run metadata.
```python
class ProjectPaths(root: 'Path', data: 'Path', category_root: 'Path', splits: 'Path', results: 'Path', models: 'Path', synthetic: 'Path', report: 'Path') -> None
def project_paths(root: 'Path | None' = None, category: 'str' = 'bottle') -> 'ProjectPaths'
def set_seed(seed: 'int') -> 'None'
def git_sha(root: 'Path | None' = None) -> 'str'
def get_device(prefer: 'str | None' = None) -> 'str'
def env_info() -> 'dict'
def sanitize(obj)
def write_json(path: 'Path', obj: 'dict', meta: 'dict | None' = None) -> 'Path'
def read_json(path: 'Path') -> 'dict'
```

## src/data.py — Manifest, frozen train/val/test splits, and the anti-leakage guard.
```python
class LeakageError
class SplitsFrozenError
class Record(path: 'str', label: 'int', defect: 'str', split: 'str', mask: 'str | None', sha256: 'str', mask_sha256: 'str | None' = None) -> None
def sha256_file(path: 'Path') -> 'str'
def build_manifest(category_root: 'Path') -> 'list[dict]'
def make_splits(category_root: 'Path', seed: 'int' = 42, k_shot: 'int' = 4, val_frac_train_good: 'float' = 0.3, val_frac_test_good: 'float' = 0.0, val_frac_defect: 'float' = 0.3) -> 'dict'
def save_splits(splits: 'dict', path: 'Path', force: 'bool' = False) -> 'Path'
def load_splits(path: 'Path', category_root: 'Path | None' = None, verify_files: 'bool' = False) -> 'dict'
def records(splits: 'dict', split: 'str | None' = None, label: 'int | None' = None, defect: 'str | None' = None) -> 'list[Record]'
def assert_no_test(paths: 'Iterable[Path | str]', splits: 'dict', category_root: 'Path') -> 'None'
def load_image(path: 'Path', size: 'int | None' = 256) -> 'Image.Image'
def load_mask(path: 'Path', size: 'int | None' = 256) -> 'np.ndarray'
```

## src/augment.py — Shared geometry/compositing helpers and cheap non-generative baselines (copy-paste, augmentation).
```python
def rel_path(path: 'Path', root: 'Path') -> 'str'
def check_inputs(normals: 'list[Record]', defects: 'list[Record]', root: 'Path', splits: 'dict', need_normals: 'bool' = True) -> 'None'
def feather(mask: 'np.ndarray', radius: 'float' = 2.0) -> 'np.ndarray'
def foreground_region(size: 'int', radius_frac: 'float' = 0.4) -> 'np.ndarray'
def transform_pair(img: 'np.ndarray | None', mask: 'np.ndarray', rng: 'np.random.Generator', size: 'int', region: 'np.ndarray | None' = None, fill: 'np.ndarray | None' = None) -> 'tuple[np.ndarray | None, np.ndarray]'
def transform_mask(mask: 'np.ndarray', rng: 'np.random.Generator', size: 'int', region: 'np.ndarray | None' = None) -> 'np.ndarray'
def paste(base: 'np.ndarray', patch: 'np.ndarray', mask: 'np.ndarray', radius: 'float' = 2.0) -> 'np.ndarray'
def synth_entry(**kw) -> 'dict'
def generate_copypaste_defects(normal_records: 'list[Record]', defect_records: 'list[Record]', category_root: 'Path', n: 'int', seed: 'int', out_dir: 'Path', splits: 'dict') -> 'list[dict]'
def generate_augment_defects(defect_records: 'list[Record]', category_root: 'Path', n: 'int', seed: 'int', out_dir: 'Path', splits: 'dict') -> 'list[dict]'
```

## src/generate_diffusion.py — Defect synthesis by diffusion inpainting (Stable Diffusion inpainting, injected pipeline).
```python
class DiffusionConfig(model_id: 'str' = 'stable-diffusion-v1-5/stable-diffusion-inpainting', steps: 'int' = 30, strength: 'float' = 0.9, guidance: 'float' = 7.5, size: 'int' = 512, prompt: 'str' = 'a glass bottle seen from above with a {defect}, industrial inspection photo, sharp, realistic', negative_prompt: 'str' = 'blurry, cartoon, text, watermark') -> None
def load_pipeline(model_id: 'str', device: 'str', dtype: 'str | None' = None, revision: 'str | None' = None)
def generate_diffusion_defects(pipe: 'Any', normal_records: 'list[Record]', defect_records: 'list[Record]', category_root: 'Path', n: 'int', cfg: 'DiffusionConfig', seed: 'int', out_dir: 'Path', splits: 'dict', device: 'str' = 'cpu') -> 'list[dict]'
def generate_diffusion_normals(pipe: 'Any', normal_records: 'list[Record]', defect_records: 'list[Record]', category_root: 'Path', n: 'int', cfg: 'DiffusionConfig', seed: 'int', out_dir: 'Path', splits: 'dict', device: 'str' = 'cpu') -> 'list[dict]'
```

## src/generate_vae.py — Defect synthesis with a small convolutional VAE trained on normal + few real defect images.
```python
class VAEConfig(size: 'int' = 128, latent_dim: 'int' = 64, epochs: 'int' = 150, batch_size: 'int' = 16, lr: 'float' = 0.001, beta: 'float' = 1.0, defect_weight: 'float' = 5.0) -> None
class ConvVAE(size: 'int' = 128, latent_dim: 'int' = 64) -> 'None'
    def encode(self, x: 'torch.Tensor') -> 'tuple[torch.Tensor, torch.Tensor]'
    def decode(self, z: 'torch.Tensor') -> 'torch.Tensor'
    def forward(self, x: 'torch.Tensor') -> 'tuple[torch.Tensor, torch.Tensor, torch.Tensor]'
def vae_loss(recon: 'torch.Tensor', x: 'torch.Tensor', mu: 'torch.Tensor', logvar: 'torch.Tensor', beta: 'float') -> 'torch.Tensor'
def train_vae(normal_records: 'list[Record]', defect_records: 'list[Record]', category_root: 'Path', cfg: 'VAEConfig', splits: 'dict', device: 'str', seed: 'int') -> 'tuple[ConvVAE, list[float]]'
def generate_vae_defects(vae: 'ConvVAE', normal_records: 'list[Record]', defect_records: 'list[Record]', category_root: 'Path', n: 'int', temperature: 'float', seed: 'int', out_dir: 'Path', splits: 'dict', device: 'str') -> 'list[dict]'
def generate_vae_normals(vae: 'ConvVAE', normal_records: 'list[Record]', defect_records: 'list[Record]', category_root: 'Path', n: 'int', seed: 'int', out_dir: 'Path', splits: 'dict', device: 'str') -> 'list[dict]'
```

## src/features.py — Frozen ResNet-18 feature extraction (global embeddings and PatchCore-style patch features).
```python
class FeatureExtractor(device: 'str' = 'cpu', pretrained: 'bool' = True, image_size: 'int' = 224)
    def global_features(self, images: 'list[Image.Image]', batch_size: 'int' = 32) -> 'np.ndarray'
    def patch_features(self, images: 'list[Image.Image]', batch_size: 'int' = 16) -> 'np.ndarray'
```

## src/detect.py — Detectors: PatchCore-lite (unsupervised) and logistic regression (supervised), plus bundles.
```python
def greedy_coreset(flat: 'np.ndarray', n: 'int', seed: 'int' = 42, device: 'str' = 'cpu', proj_dim: 'int' = 128, chunk: 'int' = 16384) -> 'np.ndarray'
class PatchCoreLite(memory_size: 'int' = 20000, k: 'int' = 1, seed: 'int' = 42, coreset: 'str' = 'greedy', device: 'str' = 'cpu')
    def fit(self, patch_feats: 'np.ndarray') -> 'PatchCoreLite'
    def score(self, patch_feats: 'np.ndarray', chunk: 'int' = 4096) -> 'np.ndarray'
class SupervisedDetector(C: 'float' = 1.0, seed: 'int' = 42)
    def fit(self, X: 'np.ndarray', y: 'np.ndarray') -> 'SupervisedDetector'
    def score(self, X: 'np.ndarray') -> 'np.ndarray'
def save_bundle(path: 'Path', *, kind: 'str', model, threshold: 'float', scenario: 'str', feature_size: 'int', meta: 'dict') -> 'Path'
def load_bundle(path: 'Path') -> 'dict'
```

## src/evaluate.py — Metrics, threshold selection, bootstrap statistics and resource benchmarking.
```python
def choose_threshold(y_val: 'np.ndarray', s_val: 'np.ndarray', rule: 'str' = 'youden') -> 'float'
def compute_metrics(y, s, threshold: 'float') -> 'dict'
def bootstrap_ci(y, s, metric: 'str' = 'auroc', n_boot: 'int' = 1000, seed: 'int' = 42, alpha: 'float' = 0.05) -> 'tuple[float, float]'
def paired_bootstrap_delta(y, s_a, s_b, n_boot: 'int' = 1000, seed: 'int' = 42) -> 'dict'
def stratified_indices(y, n_boot: 'int' = 1000, seed: 'int' = 42) -> 'list[np.ndarray]'
def holm(pvals: 'dict[str, float]') -> 'dict[str, float]'
class Bench(name: 'str' = '', interval: 'float' = 0.05)
```

## src/quality.py — Quality of synthetic images in embedding space (cosine similarity after optional centering).
```python
def fidelity(synth: 'np.ndarray', real: 'np.ndarray', center: 'np.ndarray | None' = None) -> 'dict'
def diversity(synth: 'np.ndarray', center: 'np.ndarray | None' = None) -> 'float'
def memorization(synth: 'np.ndarray', sources: 'np.ndarray', thr: 'float' = 0.98, center: 'np.ndarray | None' = None) -> 'dict'
def calibrated_threshold(real_a: 'np.ndarray', real_b: 'np.ndarray', center: 'np.ndarray | None' = None, q: 'float' = 0.99) -> 'float'
def quality_report(synth: 'np.ndarray', real_defect: 'np.ndarray', sources: 'np.ndarray', center: 'np.ndarray | None' = None, thr: 'float' = 0.98) -> 'dict'
```

## src/pipeline.py — End-to-end experiment: splits -> generation -> features -> study (val). Test-side stages live in
```python
class StudyGrid(n_per_run: 'int' = 15, diffusion_steps: 'tuple[int, ...]' = (10, 20, 40), diffusion_strengths: 'tuple[float, ...]' = (0.6, 0.8, 1.0), vae_temperatures: 'tuple[float, ...]' = (0.5, 1.0, 1.5), seeds: 'tuple[int, ...]' = (0, 1, 2), families: 'tuple[str, ...]' = ('diffusion', 'vae')) -> None
    def settings(self, family: 'str') -> 'list[dict]'
    def runs(self, family: 'str') -> 'list[dict]'
def run_key(family: 'str', params: 'dict') -> 'str'
def control_key(family: 'str', setting: 'dict') -> 'str'
def stage_splits(paths: 'ProjectPaths', force: 'bool' = False) -> 'dict'
def stage_generate_vae(paths: 'ProjectPaths', splits: 'dict', grid: 'StudyGrid', device: 'str', vae_cfg=None) -> 'tuple[list[dict], list[float]]'
def stage_generate_diffusion(paths: 'ProjectPaths', splits: 'dict', grid: 'StudyGrid', device: 'str', base_cfg=None, pipe=None) -> 'list[dict]'
def stage_generate_baselines(paths: 'ProjectPaths', splits: 'dict', grid: 'StudyGrid') -> 'list[dict]'
def save_manifest(paths: 'ProjectPaths', items: 'list[dict]') -> 'Path'
def all_families(grid: 'StudyGrid') -> 'tuple[str, ...]'
def group_runs(items: 'list[dict]', grid: 'StudyGrid') -> 'dict[str, list[int]]'
def stage_features(paths: 'ProjectPaths', splits: 'dict', items: 'list[dict]', device: 'str', extractor=None) -> 'dict[str, np.ndarray]'
def val_view(feats: 'dict') -> 'dict'
def fit_supervised(feats: 'dict', pos: 'list[int] | None' = None, neg: 'list[int] | None' = None, use_real: 'bool' = True)
def auroc(y: 'np.ndarray', s: 'np.ndarray') -> 'float'
def stage_study(paths: 'ProjectPaths', feats: 'dict', items: 'list[dict]', grid: 'StudyGrid') -> 'dict'
def load_study(paths: 'ProjectPaths') -> 'dict'
def seed_everything() -> 'None'
```

## src/analysis.py — Test-side stages: final evaluation (once), primary contrasts, run-level analysis, shortcut
```python
def stage_evaluate(paths: 'ProjectPaths', splits: 'dict', feats: 'dict', study: 'dict', grid, n_boot: 'int' = 1000, device: 'str' = 'cpu', force: 'bool' = False, items: 'list[dict] | None' = None) -> 'dict'
def stage_quality(paths: 'ProjectPaths', feats: 'dict', study: 'dict', grid=None) -> 'dict'
def save_bench(paths: 'ProjectPaths', stages: 'dict') -> 'Path'
```

## src/report_assistant.py — Template-based report assistant: every number carries its JSON source key (ADR-005).
```python
def build_report(results_dir: 'Path') -> 'str'
def verify_report(report_md: 'str', results_dir: 'Path', tol: 'float' = 0.0005) -> 'list[str]'
def validate_report(report_dir: 'Path', reviewer: 'str', decision: 'str', comment: 'str' = '', report_md: 'str | None' = None) -> 'dict'
def report_status(report_dir: 'Path', report_md: 'str') -> 'str'
```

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
