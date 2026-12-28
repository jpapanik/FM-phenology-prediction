"""Embeddings-only (M1) phenology prediction from monthly Foundation Model embeddings.

Supports:
  - Models   : rf, xgboost
  - CV modes : loyocv, nested_loyocv
  - Features : unreduced (raw 1,536 dims), pca_per_month_95, pca_global_95 (or any PCA YAML)
"""

import inspect
from pathlib import Path
from typing import List, Optional, Tuple

import hydra
import numpy as np
from omegaconf import DictConfig
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.evaluation.metrics import (
    compute_station_climatology,
    get_station_ids,
    save_fold_summary_and_r2,
)
from src.evaluation.plots import plot_scatter_grid
from src.load_data.load_dataset import load_phenology_dataset
from src.models.tuners import (
    run_loyocv_experiment,
    run_nested_loyocv_experiment,
    run_pca_fm_loyocv_experiment,
    run_pca_fm_nested_loyocv_experiment,
)


# =============================================================================
# 1. HYDRA CONFIG HELPERS (ALIGNMENT & OUTLIER FILTER BOUNDS)
# =============================================================================
def _build_alignment_refs(cfg: DictConfig, study_dir: Path) -> Optional[List[Tuple[Path, str]]]:
    # Convert Hydra's sample_alignment_refs list into (file_path, prefix) tuples so monthly M1
    # runs evaluate on the exact same station-year rows as annual FMs and baselines
    raw_refs = cfg.get("sample_alignment_refs", None)
    if not raw_refs:
        return None
    return [(study_dir / r["file"], str(r["prefix"])) for r in raw_refs]


def _get_doy_filter_ref_years(cfg: DictConfig) -> Optional[List[int]]:
    # Under nested_loyocv, compute the wide label-QC IQR bounds across all years (return None);
    # under fixed holdout loyocv, fit Q25/Q75 strictly on cv_years to prevent test-year leakage
    if cfg.cv.name == "nested_loyocv":
        return None
    if cfg.cv.get("cv_years") and cfg.cv.get("test_years"):
        return list(cfg.cv.cv_years)
    return None


# =============================================================================
# 2. MAIN HYDRA ENTRYPOINT (MONTHLY EMBEDDINGS-ONLY M1 BENCHMARK)
# =============================================================================
@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # Guard against accidentally running with the default `embedding=none` config
    if not cfg.embedding.file or not cfg.embedding.prefix:
        raise ValueError(
            "Specify a monthly embedding config, e.g., embedding=presto_monthly, "
            "embedding=olmoearth_monthly, or embedding=tessera_monthly."
        )

    # Resolve input Parquet path and experiment tags from Hydra config
    study_dir = Path(cfg.data_root) / cfg.dataset.folder
    emb_path = study_dir / cfg.embedding.file
    # Use full embedding.name (e.g., PRESTO_MONTHLY) rather than prefix so outputs never collide with annual runs
    emb_name_upper = str(cfg.embedding.name).upper()
    feat_mode = str(cfg.features.name)
    use_pca = bool(cfg.features.get("use_pca", False))

    # Load dataset with identical shared-sample alignment and Tukey DOY filtering as run_fm_fusion.py
    alignment_refs = _build_alignment_refs(cfg, study_dir)
    strict_alignment = bool(cfg.get("strict_alignment", False))
    doy_iqr_multiplier = cfg.get("doy_outlier_iqr_multiplier", None)
    doy_iqr_ref_years = _get_doy_filter_ref_years(cfg)

    df, channels = load_phenology_dataset(
        emb_path,
        embedding_prefix=cfg.embedding.prefix,
        alignment_refs=alignment_refs,
        strict_alignment=strict_alignment,
        doy_iqr_multiplier=doy_iqr_multiplier,
        doy_iqr_ref_years=doy_iqr_ref_years,
    )
    # Grab all monthly embedding columns matching `<prefix>_*` (e.g., 12 months x 128 dims = 1,536)
    emb_cols = channels["embedding"]
    if not emb_cols:
        raise ValueError(
            f"No embedding columns found with prefix '{cfg.embedding.prefix}' in {emb_path.name}."
        )

    # Extract split configuration and CPU parallelism (Slurm passes model.n_jobs=${SLURM_CPUS_PER_TASK})
    cfg_cv_years = list(cfg.cv.cv_years) if cfg.cv.get("cv_years") else None
    cfg_test_years = list(cfg.cv.test_years) if cfg.cv.get("test_years") else None
    n_jobs = int(cfg.model.get("n_jobs", -1))

    print(
        f"[Monthly M1] embedding={cfg.embedding.name} ({len(emb_cols)} dims) | "
        f"features={feat_mode} (use_pca={use_pca}) | model={cfg.model.name} | "
        f"cv={cfg.cv.name} | N={len(df)}",
        flush=True,
    )

    # =========================================================================
    # 3. MODEL TRAINING & CROSS-VALIDATION (EMBEDDINGS-ONLY M1)
    # =========================================================================
    if use_pca:
        # Leak-free SimpleImputer -> StandardScaler -> PCA fit strictly inside each CV training fold.
        # pca_mode='per_month' fits 12 separate monthly PCAs; pca_mode='global' fits one across all 1,536 dims.
        # n_pca_components accepts a variance ratio float (e.g., 0.95) or a fixed integer PC count.
        pca_mode = str(cfg.features.get("pca_mode", "per_month"))
        n_pca_components = cfg.features.n_pca_components
        # Empty extra-feature list ensures only M1 (FM embeddings, no spatial/weather/NDVI) is evaluated
        extra_sets = {"M1": []}

        if cfg.cv.name == "nested_loyocv":
            # Outer LOYOCV across all years with inner CV tuning + PCA strictly on training years
            preds_dict, actual_doy, test_years = run_pca_fm_nested_loyocv_experiment(
                df=df,
                embedding_cols=emb_cols,
                extra_feature_sets=extra_sets,
                model_name=cfg.model.name,
                n_pca_components=n_pca_components,
                n_iter=int(cfg.cv.get("inner_n_iter", cfg.model.n_iter)),
                inner_cv=str(cfg.cv.get("inner_cv", "logo")),
                inner_n_splits=int(cfg.cv.get("inner_n_splits", 4)),
                seed=cfg.seed,
                n_jobs=n_jobs,
                pca_mode=pca_mode,
            )
        else:
            # Simple LOYOCV (tunes on cv_years and evaluates on test_years when both are set)
            preds_dict, actual_doy, test_years = run_pca_fm_loyocv_experiment(
                df=df,
                embedding_cols=emb_cols,
                extra_feature_sets=extra_sets,
                model_name=cfg.model.name,
                n_pca_components=n_pca_components,
                n_iter=cfg.model.n_iter,
                seed=cfg.seed,
                cv_years=cfg_cv_years,
                test_years=cfg_test_years,
                n_jobs=n_jobs,
                pca_mode=pca_mode,
            )
    else:
        # Unreduced mode: feed all raw monthly embedding columns directly into RF or XGBoost
        feature_sets = {"M1": emb_cols}

        if cfg.cv.name == "nested_loyocv":
            preds_dict, actual_doy, test_years = run_nested_loyocv_experiment(
                df=df,
                feature_sets=feature_sets,
                model_name=cfg.model.name,
                n_iter=int(cfg.cv.get("inner_n_iter", cfg.model.n_iter)),
                inner_cv=str(cfg.cv.get("inner_cv", "logo")),
                inner_n_splits=int(cfg.cv.get("inner_n_splits", 4)),
                seed=cfg.seed,
                n_jobs=n_jobs,
            )
        else:
            preds_dict, actual_doy, test_years = run_loyocv_experiment(
                df=df,
                feature_sets=feature_sets,
                model_name=cfg.model.name,
                n_iter=cfg.model.n_iter,
                seed=cfg.seed,
                cv_years=cfg_cv_years,
                test_years=cfg_test_years,
                n_jobs=n_jobs,
            )

    # 4. EVALUATION, R² DECOMPOSITION & ARTIFACT EXPORT
    # Match station IDs and reference climatology to the exact evaluated subset:
    # - nested_loyocv evaluates all years -> compute station means across full panel (climatology=None)
    # - forward holdout loyocv evaluates test_years only -> anchor temporal anomalies on cv_years
    if cfg.cv.name == "nested_loyocv":
        station_climatology = None
    elif cfg_cv_years is not None and cfg_test_years is not None:
        station_climatology = compute_station_climatology(
            df.loc[df["Year"].astype(int).isin(cfg_cv_years)]
        )
    else:
        station_climatology = None

    all_station_ids = get_station_ids(df)
    if cfg.cv.name != "nested_loyocv" and cfg_test_years is not None:
        te_mask = df["Year"].astype(int).isin(cfg_test_years).values
        eval_station_ids = all_station_ids[te_mask]
    else:
        eval_station_ids = all_station_ids

    # 3-tuple (key, label, preds) matching save_fold_summary_and_r2 and plot_scatter_grid
    m1_preds = np.asarray(preds_dict["M1"], dtype=float)
    actual_arr = np.asarray(actual_doy, dtype=float)
    model_entries = [("M1", f"M1: {emb_name_upper} Only", m1_preds)]

    print(
        f"\n=== {emb_name_upper} ONLY BENCHMARK ({cfg.dataset.display_name} | "
        f"{cfg.model.name} | {feat_mode} | {cfg.cv.name}) ===",
        flush=True,
    )
    for _, label, p in model_entries:
        mae = mean_absolute_error(actual_arr, p)
        rmse = float(np.sqrt(mean_squared_error(actual_arr, p)))
        r2 = r2_score(actual_arr, p)
        print(
            f"  {label:30s} -> MAE: {mae:5.2f} d | RMSE: {rmse:5.2f} d | "
            f"R\u00b2: {r2:6.3f}",
            flush=True,
        )

    # Output path: results/<dataset>/<CV>_<EMBEDDING_NAME>/<model>_<feat_mode>/
    cv_upper = str(cfg.cv.name).upper()
    cv_tag = f"_{cfg.cv.name}" if cfg.cv.name != "loyocv" else ""
    run_folder = f"{cfg.model.name}_{feat_mode}"
    out_dir = Path(cfg.results_root) / cfg.dataset.folder / f"{cv_upper}_{emb_name_upper}" / run_folder
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{emb_name_upper.lower()}_{cfg.model.name}_{feat_mode}{cv_tag}"

    save_fold_summary_and_r2(
        model_entries=model_entries,
        actual_doy=actual_arr,
        years=test_years,
        station_ids=eval_station_ids,
        out_dir=out_dir,
        prefix=suffix,
        station_climatology=station_climatology,
    )

    title = (
        f"{emb_name_upper} Only ({cfg.model.name.upper()} | {feat_mode} | {cfg.cv.name}) "
        f"\u2014 N={len(actual_arr)}\n{cfg.dataset.display_name}"
    )
    plot_scatter_grid(model_entries, actual_arr, title, out_dir / f"scatter_{suffix}.png")
    print(f"Saved results and figures to: {out_dir.resolve()}", flush=True)
