# Crop Phenology Prediction with Earth Observation Foundation Models

MSc Thesis repository (**`FM-phenology-prediction`** / package `phenology-fm-benchmark`) benchmarking Sentinel-era Earth Observation Foundation Model (FM) embeddings (**TESSERA**, **AlphaEarth**, **PRESTO**, **OlmoEarth v1.3**) standalone and fused with meteorological (**GDD**, **AGDD**) and spectral (**NDVI**) time-series predictors to predict crop phenology Day of Year (DOY) across principal BBCH stages.

* **Primary Benchmark:** German Winter Barley heading (**`germany_barw_bbch51`**, BBCH 51, 2017–2025).
* **Additional Configured Datasets:** German Winter Bread Wheat sowing (`germany_whbw_bbch0`, 2017–2020) and French Sugar Beet (`france_sbt_bbch39`, 2017–2022).
* **Temporal Granularity:** Annual retrospective embeddings across all four FMs, plus sub-annual **monthly snapshots (`m01`–`m12`)** and **causal expanding in-season windows (`exp01`–`exp12`)** for **PRESTO** and **OlmoEarth v1.3**.

---

## Table of Contents

1. [Repository Structure](#1-repository-structure)
2. [Conda Environments (Why Three & When to Use Each)](#2-conda-environments-why-three--when-to-use-each)
3. [One-Time Prerequisites (Credentials, Data & Model Weights)](#3-one-time-prerequisites-credentials-data--model-weights)
4. [Step 1: Base Data Curation & Annual Embedding Extraction](#4-step-1-base-data-curation--annual-embedding-extraction)
5. [Step 2: Monthly & Expanding-Window Embedding Extraction](#5-step-2-monthly--expanding-window-embedding-extraction)
6. [Step 3: Feature Representations, Quality Control & Validation Splits](#6-step-3-feature-representations-quality-control--validation-splits)
7. [Step 4: Running Modeling Benchmarks](#7-step-4-running-modeling-benchmarks)
8. [Step 5: Distribution Shift Diagnostics & Comparison Tables](#8-step-5-distribution-shift-diagnostics--comparison-tables)
9. [Output Directory Layout](#9-output-directory-layout)
10. [Testing](#10-testing)

---

## 1. Repository Structure

```text
FM-phenology-prediction/
├── env.yml                                 # Primary modeling, curation & annual FM env (phenology-fm, Py 3.12)
├── env_presto.yml                          # Isolated legacy PRESTO env (presto-env, Py 3.10)
├── env_olmo.yml                            # Isolated OlmoEarth v1.3 GPU inference env (phenology-olmo, Py 3.11)
├── pyproject.toml                          # Editable package metadata & pytest config
├── requirements.txt                        # Pip reference dependency list
├── configs/                                # Hydra YAML configuration groups
│   ├── config.yaml                         # Default composition, paths, 4xIQR QC & 4-FM sample alignment
│   ├── cv/
│   │   ├── loyocv.yaml                     # 7-fold CV (2017–2023) + held-out test (2024–2025)
│   │   └── nested_loyocv.yaml              # Full-panel Nested LOYOCV (inner logo or group_kfold)
│   ├── dataset/
│   │   ├── germany_barw_bbch51.yaml        # Primary benchmark (Germany, BARW, BBCH 51, 2017–2025)
│   │   ├── germany_whbw_bbch0.yaml         # Germany, WHBW, BBCH 0, 2017–2020
│   │   └── france_sbt_bbch39.yaml          # France, SBT, BBCH 39, 2017–2022
│   ├── embedding/
│   │   ├── none.yaml                       # Standalone climate/spectral baselines (B1–B5)
│   │   ├── tessera.yaml                    # Annual 128-d TESSERA embeddings
│   │   ├── alphaearth.yaml                 # Annual 64-d AlphaEarth embeddings
│   │   ├── presto.yaml                     # Annual 128-d PRESTO embeddings
│   │   ├── olmoearth.yaml                  # Annual 128-d OlmoEarth v1.3 embeddings (prefix: olmo)
│   │   └── presto_monthly.yaml             # Sub-annual 1536-d PRESTO monthly Parquet (m01..m12)
│   ├── extraction/
│   │   ├── pep725_agera5.yaml              # PEP725 QC & AgERA5 CDS parameters
│   │   ├── sentinel2_ndvi.yaml             # Sentinel-2 L2A SCL masking & interpolation parameters
│   │   └── embeddings.yaml                 # GEE project, batch sizes & OlmoEarth S3 Zarr URL
│   ├── features/
│   │   ├── unreduced.yaml                  # Full 365-day GDD, AGDD, NDVI (+ full FM)
│   │   ├── reduced.yaml                    # 12m GDD + domain AGDD + 11 TIMESAT NDVI metrics (+ full FM)
│   │   ├── pca_unreduced.yaml              # Leak-free PCA(FM) + 365-day environmental features
│   │   ├── pca_reduced.yaml                # Leak-free PCA(FM) + reduced environmental features
│   │   └── pca_red_timesat_monthly.yaml    # Per-month PCA(FM, 6 PCs/mo = 72d) + reduced env
│   └── model/
│       ├── rf.yaml                         # Random Forest (n_iter=25, n_jobs=-1)
│       └── xgboost.yaml                    # XGBoost histogram regressor (n_iter=25, n_jobs=-1)
├── checkpoints/                            # Local Hugging Face model weights (gitignored)
│   └── OlmoEarth-v1_3-Base/                # Cloned once for OlmoEarth v1.3 GPU inference
├── data/                                   # Raw CDS/GEE/Natural Earth caches (gitignored)
├── modeling_data/                          # Curated study tables, Parquet embeddings & chip caches (gitignored)
├── logs/                                   # Hydra run logs & SLURM/PowerShell execution logs (gitignored)
├── notebooks/                              # Exploratory & original prototype notebooks
├── results/                                # Metrics CSVs, scatter grids, shift diagnostics & tables (gitignored)
├── src/
│   ├── load_data/
│   │   └── load_dataset.py                 # CSV/Parquet loading, 4-FM row intersection, Tukey IQR filter, B1–B5/M1–M6 builders
│   ├── extraction/
│   │   ├── pep725_weather.py               # PEP725 QC, AgERA5 retrieval, GDD/AGDD 365-day pivots
│   │   ├── sentinel2_ndvi.py               # Sentinel-2 L2A SCL cloud-masked daily NDVI interpolation
│   │   ├── embeddings.py                   # Annual PRESTO/TESSERA/AlphaEarth/OlmoEarth + OlmoEarth 32x32 chip fetcher
│   │   ├── extract_presto_monthly.py       # Sub-annual PRESTO monthly & expanding Parquet extractor
│   │   └── extract_olmo_monthly.py         # Sub-annual OlmoEarth v1.3 chip downloader (Stage 1) & GPU encoder (Stage 2)
│   ├── features/
│   │   ├── reduction.py                    # 12-month GDD sums & domain AGDD checkpoints
│   │   └── manual_timesat_variables.py     # Pure-Python double-logistic / Savitzky-Golay TIMESAT NDVI metrics
│   ├── models/
│   │   └── tuners.py                       # LOYOCV, Nested LOYOCV, global & per-month leak-free PCA pipelines
│   ├── evaluation/
│   │   ├── metrics.py                      # Station climatology, MAE/RMSE & R² decomposition (Global/Spatial/Temporal)
│   │   ├── plots.py                        # Scatter grids & R² decomposition/trajectory figures
│   │   ├── check_distribution_shift.py     # Target/spatial/covariate/concept shift & adversarial validation KDEs
│   │   ├── make_table1.py                  # Styled 2x2 Feature-Mode Matrix PNG generator (M6 vs. B5)
│   │   └── make_table3.py                  # Styled Modality Ablation PNG generator (M1–M6 vs. B1–B5)
│   ├── run_extraction.py                   # CLI entrypoint for data curation & annual FM extraction
│   ├── run_baselines.py                    # Hydra entrypoint for standalone baselines (B1–B5)
│   └── run_fm_fusion.py                    # Hydra entrypoint for FM standalone & multimodal fusion (M1–M6)
└── tests/
    └── test_pipeline_smoke.py              # Synthetic end-to-end smoke tests for reduction, PCA & R² metrics
```

---

## 2. Conda Environments (Why Three & When to Use Each)

This project intentionally isolates dependencies into **three Conda environments** to prevent breaking conflicts between modern scientific/Hydra tooling, legacy PRESTO pins, and GPU-accelerated OlmoEarth v1.3 inference.

### Environment Matrix

| Environment | YAML File | Python | Why It Is Separate | Scripts & Tasks Run Here |
| :--- | :--- | :--- | :--- | :--- |
| **`phenology-fm`** *(Primary)* | `env.yml` | 3.12 | Modern NumPy 2.x, scikit-learn, XGBoost, Hydra, GeoPandas, GeoTessera, Zarr v3. | `run_extraction.py` (`pep725`, `agera5`, `gdd_agdd`, `s2_ndvi`, `tessera`, `alphaearth`, `olmoearth`), OlmoEarth `--download` (optional), `run_baselines.py`, `run_fm_fusion.py`, `check_distribution_shift.py`, `make_table1.py`, `make_table3.py`, `pytest`. |
| **`presto-env`** | `env_presto.yml` | 3.10 | `nasaharvest/presto` pins legacy `numpy=1.23.5`, `pytorch=2.0.*`, `shapely<2.0`, `setuptools<81`, `earthengine-api=0.1.334`, and `einops==0.6.0`, which conflict with Python 3.12 / NumPy 2.x. | `run_extraction.py --stage presto` (annual GEE cache + embeddings) and `extract_presto_monthly.py` (monthly & expanding Parquets). |
| **`phenology-olmo`** | `env_olmo.yml` | 3.11 | Lightweight PyTorch/CUDA + `pyarrow` + GitHub `olmoearth_pretrain` (required for v1.3 `AttentionPoolerConfig`, which lags on PyPI). | `extract_olmo_monthly.py` Stage 1 (`--download`, optional) and Stage 2 (`--encode` on GPU). |

### Local Installation (Windows / Linux / macOS)

Run from the repository root (`FM-phenology-prediction/`). Install the local package in editable mode with `--no-deps` in each environment so `from src...` imports work cleanly without overwriting pinned dependencies:

```bash
# 1. Primary modeling, curation & evaluation environment
conda env create -f env.yml
conda activate phenology-fm
pip install --no-deps -e .

# 2. Dedicated PRESTO extraction environment
conda env create -f env_presto.yml
conda activate presto-env
pip install --no-deps -e .

# 3. Dedicated OlmoEarth v1.3 inference environment
conda env create -f env_olmo.yml
conda activate phenology-olmo
pip install --no-deps -e .
```

## 3. One-Time Prerequisites (Credentials, Data & Model Weights)

Complete these one-time setup steps **once per machine** before running raw or sub-annual extractions:

### A. External Data & API Credentials (Needed for Raw Extraction)
1. **PEP725 Phenology Ground Observations:** Download your PEP725 archive and place `pep725_data.csv` in the repository root (gitignored), or pass `--pep-csv /path/to/pep725_data.csv`.
2. **Copernicus Climate Data Store (AgERA5):** Save your CDS API URL and key in `~/.cdsapirc` (UTF-8 encoded; `ensure_utf8_cdsapirc()` validates this automatically).
3. **Google Earth Engine (Sentinel-2 NDVI, AlphaEarth, PRESTO inputs, OlmoEarth chips):** Authenticate once and link your GEE Cloud project (default: `thesis-phenology`):
   ```bash
   earthengine authenticate
   ```

### B. One-Time Setup for Monthly / Expanding PRESTO Extraction
1. Create `presto-env` (`env_presto.yml`) and install the repo (`pip install --no-deps -e .`).
2. Run the annual PRESTO stage **once** (`python -u src/run_extraction.py --stage presto ...`) to query GEE and cache `presto_raw_inputs_temp.parquet` (12 monthly composites × 15 bands per station-year). All subsequent monthly and expanding runs read this local cache with **zero additional GEE calls**.
3. Pretrained weights (`default_model.pt`) are downloaded automatically from `nasaharvest/presto` on first run if absent.

### C. One-Time Setup for Monthly / Expanding OlmoEarth v1.3 Extraction
The **Python library (`olmoearth_pretrain`)** is installed from GitHub via `env_olmo.yml`, whereas the **model weights (`OlmoEarth-v1_3-Base`)** must be cloned separately from Hugging Face:

1. **Install Git LFS and clone the Hugging Face checkpoint once** (do this on whichever machine runs `--encode`, e.g., Anunna):
   ```bash
   git lfs install
   mkdir -p checkpoints
   git clone [https://huggingface.co/allenai/OlmoEarth-v1_3-Base](https://huggingface.co/allenai/OlmoEarth-v1_3-Base) checkpoints/OlmoEarth-v1_3-Base
   ```
2. **Download and cache the 12-month `32×32` satellite image chips once** (Stage 1 of `extract_olmo_monthly.py`, detailed in [Section 5B](#b-olmoearth-v13-monthly--expanding-windows-phenology-olmo)). Once cached to `olmo_raw_chips/chips_<year>.npz`, all 24 temporal windows (12 single-month + 12 expanding) are encoded offline with zero extra GEE queries.

---

## 4. Step 1: Base Data Curation & Annual Embedding Extraction

Run curation and annual extraction via `src/run_extraction.py`. All stages write curated study tables into `--study-folder` and raw downloads into `--raw-data-dir`.

> **Leap-year & DOY convention:** Daily `GDD_doy_1..365`, `AGDD_doy_1..365`, `NDVI_doy_1..365`, and target `DOY` share a 1–365 day-of-year index. In leap years (`2020`, `2024`), Feb 29 is preserved inside the cumulative thermal/spectral trajectory while Dec 31 (DOY 366) is truncated.

### A. Weather, NDVI & Precomputed Annual FMs (`conda activate phenology-fm`)

```bash
conda activate phenology-fm
STUDY_DIR="modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31"

# 1. Filter PEP725 observations & map stations to the 0.1° AgERA5 grid
python -u src/run_extraction.py \
  --stage pep725 \
  --study-folder "$STUDY_DIR" \
  --raw-data-dir data \
  --pep-csv pep725_data.csv \
  --country Germany \
  --crop-code BARW \
  --target-bbch 51 \
  --start-date 2017-01-01 \
  --end-date 2025-12-31

# 2. Download AgERA5 temperatures, compute GDD/AGDD (DOY 1..365) & build curated_for_modeling.csv
python -u src/run_extraction.py \
  --stage agera5 \
  --study-folder "$STUDY_DIR" \
  --raw-data-dir data \
  --crop-code BARW \
  --start-date 2017-01-01 \
  --end-date 2025-12-31

# (Optional) Recompute GDD/AGDD from already-downloaded AgERA5 CSVs
python -u src/run_extraction.py --stage gdd_agdd --study-folder "$STUDY_DIR" --raw-data-dir data --crop-code BARW

# 3. Extract SCL cloud-masked Sentinel-2 L2A NDVI (DOY 1..365) & merge into curated_for_modeling.csv
python -u src/run_extraction.py --stage s2_ndvi --study-folder "$STUDY_DIR" --raw-data-dir data --gee-project thesis-phenology

# 4. Extract annual TESSERA (128d, GeoTesseraZarr), AlphaEarth (64d, GEE), and OlmoEarth v1.3 (128d, S3 Zarr)
python -u src/run_extraction.py --stage tessera    --study-folder "$STUDY_DIR"
python -u src/run_extraction.py --stage alphaearth --study-folder "$STUDY_DIR" --gee-project thesis-phenology
python -u src/run_extraction.py --stage olmoearth  --study-folder "$STUDY_DIR"
```

### B. Annual PRESTO Extraction (`conda activate presto-env`)

```bash
conda activate presto-env
STUDY_DIR="modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31"

# Fetches & caches presto_raw_inputs_temp.parquet from GEE, then encodes 128-d annual embeddings
python -u src/run_extraction.py --stage presto --study-folder "$STUDY_DIR" --gee-project thesis-phenology
```

**Annual Outputs Created in `$STUDY_DIR`:**
* `curated_for_modeling.csv` (`;` delimited)
* `curated_for_modeling_with_tessera_embeddings.csv` (`tessera_0..127`)
* `curated_for_modeling_with_alphaearth_embeddings.csv` (`alphaearth_0..63`)
* `curated_for_modeling_with_presto_embeddings.csv` (`presto_0..127`) + `presto_raw_inputs_temp.parquet`
* `curated_for_modeling_with_olmo_embeddings.csv` (`olmo_0..127`)

---

## 5. Step 2: Monthly & Expanding-Window Embedding Extraction

Both sub-annual extractors follow an identical dual-Parquet schema so downstream modeling scripts treat them interchangeably:
* **Monthly snapshots (`--mode monthly`):** 12 independent single-month 128-d vectors (`<fm>_m01_0..127` through `<fm>_m12_0..127`, 1,536 embedding dims total).
* **Causal expanding windows (`--mode expanding`):** 12 cumulative `Jan..M` 128-d vectors (`<fm>_exp01_0..127` through `<fm>_exp12_0..127`) with **strict zero future leakage**—earlier months never attend to post-cutoff satellite imagery.
* **Both in one pass (`--mode both`, default):** Generates both Parquet files (`*_monthly_embeddings.parquet` and `*_expanding_embeddings.parquet`) in a single run without reloading the model weights or rebuilding input tensors twice.

> **Why only PRESTO and OlmoEarth?** Public TESSERA Zarr streams and Google Earth Engine AlphaEarth collections (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`) are strictly annualized (AlphaEarth weights are closed and custom monthly embeddings remain gated; custom TESSERA preprocessing requires ~1 TB / 128 GB RAM per tile). PRESTO and OlmoEarth release open weights and native variable-length monthly encoders.

### A. PRESTO Monthly & Expanding Windows (`presto-env`)

Reuses `presto_raw_inputs_temp.parquet` locally (~1–2 minutes, zero GEE calls):

```bash
conda activate presto-env

python -u -m src.extraction.extract_presto_monthly \
  --study-folder modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31 \
  --mode both \
  --batch-size 256
```

* Optional flags: `--months 1,2,3,4,5` (subset of months), `--save-csv` (also export semicolon CSVs).
* **Outputs:**
  * `curated_for_modeling_with_presto_monthly_embeddings.parquet`
  * `curated_for_modeling_with_presto_expanding_embeddings.parquet`

### B. OlmoEarth v1.3 Monthly & Expanding Windows (`phenology-olmo`)

Because OlmoEarth is a patch-based Vision Transformer, sub-annual inference uses a two-stage pipeline (`src/extraction/extract_olmo_monthly.py`):

#### Stage 1 — One-Time `32×32` GEE Chip Download
Queries GEE's high-volume `computePixels` endpoint in parallel to cache yearly `.npz` files containing 12 monthly composites of 12 Sentinel-2 L2A bands (`B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12, B1, B9`) + 2 Sentinel-1 bands (`VV, VH`) into `<study-folder>/olmo_raw_chips/chips_<year>.npz`. Runs in either `phenology-fm` or `phenology-olmo`:

```bash
conda activate phenology-olmo

# 1. Quick 50-row dry run to verify GEE auth and throughput
python -u -m src.extraction.extract_olmo_monthly \
  --study-folder modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31 \
  --download \
  --limit 50 \
  --workers 16

# 2. Full 2017–2025 chip cache (resumes per year; pass --overwrite to rebuild)
python -u -m src.extraction.extract_olmo_monthly \
  --study-folder modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31 \
  --download \
  --workers 16 \
  --overwrite
```

#### Stage 2 — Sub-Annual Embedding Encoding (GPU Recommended, CPU Supported)
Automatically runs on CUDA if a GPU is available and falls back to CPU otherwise. Make sure `checkpoints/OlmoEarth-v1_3-Base` has been cloned first (see Section 3C):

* **Monthly snapshots (`--mode monthly`):** 12 independent single-month 128-d vectors (`<fm>_m01_0..127` through `<fm>_m12_0..127`, 1,536 embedding dims total).
* **Causal expanding windows (`--mode expanding`):** 12 cumulative `Jan..M` 128-d vectors (`<fm>_exp01_0..127` through `<fm>_exp12_0..127`) with **strict zero future leakage**—earlier months never attend to post-cutoff satellite imagery.
* **Both in one pass (`--mode both`, default):** Generates both Parquet files (`*_monthly_embeddings.parquet` and `*_expanding_embeddings.parquet`) in a single run without reloading the model weights or rebuilding input tensors twice.

```bash
conda activate phenology-olmo

# Optional: quick 2-month smoke test before running all 24 windows
python -u -m src.extraction.extract_olmo_monthly \
  --study-folder modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31 \
  --encode \
  --mode both \
  --months 1,4 \
  --batch-size 8

# Full 24-window extraction (m01..m12 and exp01..exp12)
python -u -m src.extraction.extract_olmo_monthly \
  --study-folder modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31 \
  --encode \
  --mode both \
  --batch-size 32
```

* **Hardware note:** Full 24-window encoding runs in ~25–35 minutes on a single CUDA GPU (`--batch-size 32`); lower `--batch-size` (e.g., `8` or `16`) if GPU VRAM is limited or when running on CPU.
* **Key encoder flags:** `--checkpoint-dir checkpoints/OlmoEarth-v1_3-Base`, `--months 1,2,3,4,5` (subset of months), `--patch-size 2`, `--location-query-patch-size 1` (10 m center pixel readout), `--embed-key student_location_tokens` (128-d projection matching the Source Coop annual Zarr; alternative: `location_tokens` for 768-d), and `--save-csv` (also export semicolon CSVs).
* **Outputs:**
  * `curated_for_modeling_with_olmo_monthly_embeddings.parquet`
  * `curated_for_modeling_with_olmo_expanding_embeddings.parquet`

#### Post-Run Parity Verification
Verify shapes, NaN counts, exact `exp01 == m01` equality, and cosine similarity between `olmo_exp12` and the precomputed annual Source Coop Zarr embeddings:

```bash
python -c "
import numpy as np, pandas as pd
d = 'modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31'
m = pd.read_parquet(f'{d}/curated_for_modeling_with_olmo_monthly_embeddings.parquet')
e = pd.read_parquet(f'{d}/curated_for_modeling_with_olmo_expanding_embeddings.parquet')
ann = pd.read_csv(f'{d}/curated_for_modeling_with_olmo_embeddings.csv', sep=';')[[f'olmo_{i}' for i in range(128)]].to_numpy()
m1 = m[[f'olmo_m01_{i}' for i in range(128)]].to_numpy()
e1 = e[[f'olmo_exp01_{i}' for i in range(128)]].to_numpy()
e12 = e[[f'olmo_exp12_{i}' for i in range(128)]].to_numpy()
v = np.isfinite(e12).all(1) & np.isfinite(ann).all(1)
cos = (e12[v] * ann[v]).sum(1) / (np.linalg.norm(e12[v], axis=1) * np.linalg.norm(ann[v], axis=1))
print(f'Shapes: monthly={m.shape}, expanding={e.shape} | Valid={v.sum()}/{len(e)}')
print(f'max|exp01 - m01| = {np.nanmax(np.abs(e1 - m1)):.2e} | exp12 vs annual mean cos = {cos.mean():.6f}')
"
```

## 6. Step 3: Feature Representations, Quality Control & Validation Splits

All modeling scripts run in **`phenology-fm`** and are configured via Hydra (`configs/config.yaml`).

### Hydra Configuration Groups

| Group | Options | Notes |
| :--- | :--- | :--- |
| `dataset` | `germany_barw_bbch51` *(default)*, `germany_whbw_bbch0`, `france_sbt_bbch39` | Selects folder & baseline file under `data_root` (`modeling_data/`). |
| `embedding` | `none`, `tessera`, `alphaearth`, `presto`, `olmoearth`, `presto_monthly` | Selects CSV or Parquet file & embedding prefix. |
| `features` | `unreduced`, `reduced`, `pca_unreduced`, `pca_reduced`, `pca_red_timesat_monthly` | Baselines support `unreduced` & `reduced`; FM fusion supports all 5. |
| `model` | `rf`, `xgboost` | Tuned via `RandomizedSearchCV` (`n_iter=25`, `n_jobs=-1`). |
| `cv` | `loyocv` *(default)*, `nested_loyocv` | Controls temporal holdout vs. full-panel nested OOF evaluation. |

### Feature Modes
* **`unreduced`**: Raw 365-day `GDD_doy_*`, `AGDD_doy_*`, and `NDVI_doy_*` trajectories (plus full FM embeddings in fusion runs).
* **`reduced`**: Compact domain-informed environmental set combining:
  1. **12 monthly GDD sums** (`GDD_sum_Jan`..`GDD_sum_Dec`),
  2. **28 domain AGDD checkpoints** (`AGDD_doy_*` milestones from `reduction.py`), and
  3. **11 TIMESAT-style NDVI seasonality metrics** (`sos_doy`, `eos_doy`, `los_days`, `base_val`, `peak_doy`, `peak_val`, `amplitude`, `rate_increase`, `rate_decrease`, `large_integral`, `small_integral`) fit via 6-parameter double-logistic curve (Savitzky-Golay fallback) in `manual_timesat_variables.py` (configurable `features.sos_frac` / `features.eos_frac`, default `0.20`).
* **`pca_unreduced`**: Leak-free `StandardScaler` + `PCA` on FM embeddings (default `n_pca_components=0.95` explained variance, or any positive integer via CLI) + raw 365-day environmental features.
* **`pca_reduced`**: Leak-free `StandardScaler` + `PCA` on FM embeddings (`0.95` variance) + `reduced` environmental features.
* **`pca_red_timesat_monthly`**: Leak-free **per-month** PCA (`pca_mode: per_month`, `n_pca_components: 6` PCs × 12 months = 72 dims) + `reduced` environmental features for monthly Parquet tables.

### Built-In Fairness & Quality Control (`configs/config.yaml`)
* **Cross-FM Shared-Sample Alignment (`sample_alignment_refs`):** Every baseline and FM run intersects rows on `(Year, Latitude, Longitude, DOY)` across all four annual FM files (`tessera`, `alphaearth`, `presto`, `olmo`) so all models train and evaluate on the exact same station-years. Override with `sample_alignment_refs=[]` to disable, or `strict_alignment=true` to fail loudly if any reference file is missing.
* **Tukey DOY Outlier QC (`doy_outlier_iqr_multiplier: 4`):** Drops extreme PEP725 phase-confusion typos outside $[Q_{25} - 4\cdot\text{IQR},\; Q_{75} + 4\cdot\text{IQR}]$. Under `cv=loyocv`, quartiles are fit **strictly on `cv_years` (2017–2023)** so 2024–2025 never influence bounds; under `cv=nested_loyocv`, a coarse full-panel filter is applied. Override with `doy_outlier_iqr_multiplier=null` to disable.

### Validation Strategies (`cv`)
* **`loyocv`** (`configs/cv/loyocv.yaml`): Runs 7-fold `LeaveOneGroupOut` hyperparameter search and refit across `cv_years: [2017..2023]`, then evaluates on the untouched chronological holdout `test_years: [2024, 2025]`. Station climatology for $R^2$ decomposition is computed strictly from `cv_years`.
* **`nested_loyocv`** (`configs/cv/nested_loyocv.yaml`): Full 9-year out-of-fold evaluation where every year is held out in the outer loop and hyperparameters (plus any PCA preprocessors) are tuned strictly inside the remaining years (`inner_cv: logo` or `group_kfold`, `inner_n_iter: 15`).

---

## 7. Step 4: Running Modeling Benchmarks

Activate **`phenology-fm`** for all modeling runs:

```bash
conda activate phenology-fm
```

### A. Standalone Baselines (`src/run_baselines.py`)
Evaluates `B1` (Spatial), `B2` (GDD), `B3` (AGDD), `B4` (NDVI), and `B5` (Combined):

```bash
# Unreduced 365-day baselines — LOYOCV holdout (2024–2025)
python -u src/run_baselines.py dataset=germany_barw_bbch51 features=unreduced model=rf cv=loyocv

# Reduced environmental baselines (12m GDD + Dom AGDD + TIMESAT NDVI) — Nested LOYOCV
python -u src/run_baselines.py dataset=germany_barw_bbch51 features=reduced model=xgboost cv=nested_loyocv

# Custom TIMESAT SOS/EOS thresholds & disabled IQR filter
python -u src/run_baselines.py features=reduced features.sos_frac=0.15 features.eos_frac=0.15 doy_outlier_iqr_multiplier=null
```

### B. Foundation Model Standalone & Multimodal Fusion (`src/run_fm_fusion.py`)
Evaluates `M1` (FM Only), `M2` (FM + Spatial), `M3` (FM + GDD), `M4` (FM + AGDD), `M5` (FM + NDVI), and `M6` (FM + Spatial + All):

```bash
# Full OlmoEarth + reduced environmental features (XGBoost, Nested LOYOCV)
python -u src/run_fm_fusion.py dataset=germany_barw_bbch51 embedding=olmoearth features=reduced model=xgboost cv=nested_loyocv

# PCA-compressed TESSERA (95% variance) + reduced env (RF, LOYOCV holdout)
python -u src/run_fm_fusion.py dataset=germany_barw_bbch51 embedding=tessera features=pca_reduced model=rf cv=loyocv

# PCA-compressed AlphaEarth with fixed 24 PCs + unreduced 365-day env
python -u src/run_fm_fusion.py embedding=alphaearth features=pca_unreduced features.n_pca_components=24 model=xgboost cv=loyocv

# Sub-annual PRESTO monthly Parquet with per-month PCA (6 PCs/month = 72 dims) + reduced env
python -u src/run_fm_fusion.py embedding=presto_monthly features=pca_red_timesat_monthly model=xgboost cv=nested_loyocv
```

### C. Batch Sweep Example (Windows PowerShell)

```powershell
$env:PYTHONUNBUFFERED = "1"
$py = "C:\Users\jimpa\anaconda3\envs\phenology-fm\python.exe"

:outer foreach ($emb in @("tessera", "alphaearth", "presto", "olmoearth")) {
    foreach ($feat in @("unreduced", "reduced", "pca_unreduced", "pca_reduced")) {
        foreach ($model in @("rf", "xgboost")) {
            Write-Host "`n=== $emb | $feat | $model | nested_loyocv ===" -ForegroundColor Cyan
            & $py -u src/run_fm_fusion.py dataset=germany_barw_bbch51 embedding=$emb features=$feat model=$model cv=nested_loyocv
            if ($LASTEXITCODE -ne 0) {
                Write-Host "FAILED on $emb / $feat / $model (exit $LASTEXITCODE)" -ForegroundColor Red
                break outer
            }
        }
    }
}
```

### D. Overriding Storage Roots
Environment variables `DATA_ROOT`, `RAW_DATA_ROOT`, and `RESULTS_ROOT` (or CLI overrides) redirect I/O without editing YAML files:
```bash
python -u src/run_baselines.py data_root=/path/to/modeling_data results_root=/path/to/results
```

---

## 8. Step 5: Distribution Shift Diagnostics & Comparison Tables

Run all post-modeling diagnostics and figure generators in **`phenology-fm`** from the repository root:

### A. Temporal & Embedding Distribution Shift Diagnostics
Evaluates 2017–2023 vs. 2024–2025 across four axes—Target DOY shift (KS, Cohen's $d$, yearly summary), Spatial/Station turnover, Weather/NDVI covariate + concept shift (`DOY ~ AGDD_doy_126` slope), and Multivariate Adversarial Validation ROC-AUC (LogReg & RF across weather, NDVI, and all four FM embeddings)—and saves a 2-row KDE diagnostic plot (using `4 × IQR` across all years):

```bash
conda activate phenology-fm
python -u -m src.evaluation.check_distribution_shift
```
* **Output:** `results/distribution_shift_diagnostics.png`

### B. Publication-Style Summary Tables (PNG)
Reads `r2_decomposition_*.csv` across completed baseline and FM result folders and renders color-coded comparison tables:

```bash
# Table 1: 2x2 Feature-Mode Matrix (Full Fusion M6 vs. Baseline B5 across RF & XGBoost)
python -u -m src.evaluation.make_table1

# Table 3: Modality Fusion Ablation (M1–M6 vs. B1–B5 across feature modes)
python -u -m src.evaluation.make_table3
```
* **Outputs:**
  * `results/germany_barw_bbch51_2017-01-01_2025-12-31/comparison_tables/table1_2x2_matrix/`
  * `results/germany_barw_bbch51_2017-01-01_2025-12-31/comparison_tables/table3_modality_ablation/`

---

## 9. Output Directory Layout

Modeling outputs are partitioned by dataset folder, validation scheme (`LOYOCV` or `NESTED_LOYOCV`), experiment target (`BASELINES` or FM prefix), and `{model}_{features}`:

```text
results/
├── distribution_shift_diagnostics.png
└── germany_barw_bbch51_2017-01-01_2025-12-31/
    ├── comparison_tables/
    │   ├── table1_2x2_matrix/
    │   └── table3_modality_ablation/
    ├── LOYOCV_BASELINES/
    │   ├── rf_unreduced/
    │   └── xgboost_reduced/
    ├── NESTED_LOYOCV_BASELINES/
    │   └── xgboost_reduced/
    └── NESTED_LOYOCV_OLMO/
        ├── rf_unreduced/
        ├── rf_reduced/
        ├── xgboost_pca_unreduced/
        └── xgboost_pca_reduced/
            ├── fold_summary_<suffix>.csv
            ├── r2_decomposition_<suffix>.csv    # Global Pooled R², Spatial Mean R², Temporal Anomaly R², MAE, RMSE
            ├── r2_per_year_<suffix>.csv
            └── scatter_<suffix>.png
```

---

## 10. Testing

Run the synthetic pipeline smoke test suite in **`phenology-fm`** to verify domain reduction, leak-free PCA pipelines, feature-set builders, and $R^2$ decomposition:

```bash
conda activate phenology-fm
pytest -v
```
