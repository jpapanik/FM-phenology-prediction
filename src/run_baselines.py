from pathlib import Path
from typing import Dict, List, Optional, Tuple

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.evaluation.metrics import (
    compute_station_climatology,
    get_station_ids,
    save_fold_summary_and_r2,
)
from src.evaluation.plots import plot_scatter_grid
from src.features.manual_timesat_variables import extract_manual_timesat_features
from src.features.reduction import extract_domain_reduced_features
from src.load_data.load_dataset import build_baseline_feature_sets, load_phenology_dataset
from src.models.tuners import run_loyocv_experiment, run_nested_loyocv_experiment


def _build_alignment_refs(cfg: DictConfig, study_dir: Path) -> Optional[List[Tuple[Path, str]]]:
    """
    Resolve reference FM embedding files from `configs/config.yaml` so baselines
    are evaluated on the exact same station-year intersection as all Foundation Models.
    """
    raw_refs = cfg.get("sample_alignment_refs", None)
    if not raw_refs:
        return None
    return [(study_dir / r["file"], str(r["prefix"])) for r in raw_refs]


def _get_doy_filter_ref_years(cfg: DictConfig) -> Optional[List[int]]:
    """
    Determine which years are used to compute Q25/Q75 for Tukey DOY outlier filtering.

    - Under `loyocv` with explicit `cv_years`/`test_years`: fit bounds strictly on
      `cv_years` (e.g., 2017-2023) so held-out test years do not influence the bounds.
    - Under `nested_loyocv`: returns None (applies full-panel coarse typo filter, e.g., 4x IQR).
    """
    if cfg.cv.name == "nested_loyocv":
        return None
    if cfg.cv.get("cv_years") and cfg.cv.get("test_years"):
        return list(cfg.cv.cv_years)
    return None


def _build_reduced_env_df(
    df: pd.DataFrame,
    channels: Dict[str, List[str]],
    cfg: DictConfig,
) -> Tuple[pd.DataFrame, List[str], List[str], List[str]]:
    """
    Construct the standard reduced environmental feature set:
    1. 12 monthly GDD sums (`GDD_sum_*`, excluding redundant `GDD_sum_summer_peak`).
    2. Domain-reduced AGDD milestones/summaries (`AGDD_*`, excluding daily `AGDD_doy_*`).
    3. Savitzky-Golay / TIMESAT-style NDVI phenology metrics (SOS, EOS, peak, amplitude, etc.).
    """
    df_dom = extract_domain_reduced_features(df, embedding_cols=channels.get("embedding", []))
    gdd_12m_cols = [
        c for c in df_dom.columns
        if c.startswith("GDD_sum_") and c != "GDD_sum_summer_peak"
    ]
    agdd_dom_cols = [
        c for c in df_dom.columns
        if c.startswith("AGDD_")
    ]
    if not (0 < len(agdd_dom_cols) < 50):
        raise ValueError(
            f"Expected compact domain AGDD checkpoints in df_dom, got {len(agdd_dom_cols)}: {agdd_dom_cols[:10]}"
        )

    df_out, tsat_cols = extract_manual_timesat_features(
        df,
        channels["ndvi"],
        sos_frac=float(cfg.features.get("sos_frac", 0.20)),
        eos_frac=float(cfg.features.get("eos_frac", 0.20)),
    )
    for col in gdd_12m_cols + agdd_dom_cols:
        df_out[col] = df_dom[col].values

    return df_out, gdd_12m_cols, agdd_dom_cols, tsat_cols


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # ------------------------------------------------------------------
    # 1. Load, align across FMs, and apply Tukey DOY typo filtering
    # ------------------------------------------------------------------
    study_dir = Path(cfg.data_root) / cfg.dataset.folder
    csv_path = study_dir / cfg.dataset.baseline_file
    alignment_refs = _build_alignment_refs(cfg, study_dir)
    strict_alignment = bool(cfg.get("strict_alignment", True))

    raw_iqr_mult = cfg.get("doy_outlier_iqr_multiplier", None)
    doy_iqr_multiplier = float(raw_iqr_mult) if raw_iqr_mult is not None else None
    doy_iqr_ref_years = _get_doy_filter_ref_years(cfg)

    df, channels = load_phenology_dataset(
        csv_path,
        embedding_prefix=None,
        alignment_refs=alignment_refs,
        strict_alignment=strict_alignment,
        doy_iqr_multiplier=doy_iqr_multiplier,
        doy_iqr_ref_years=doy_iqr_ref_years,
    )

    # ------------------------------------------------------------------
    # 2. Build B1-B5 baseline feature subsets (unreduced vs. reduced)
    # ------------------------------------------------------------------
    feat_mode = cfg.features.name
    if feat_mode == "unreduced":
        df_model = df
        feature_sets = build_baseline_feature_sets(df_model, mode="unreduced")
        labels = {
            "B1": "B1: Spatial",
            "B2": "B2: GDD",
            "B3": "B3: AGDD",
            "B4": "B4: NDVI",
            "B5": "B5: Combined",
        }
    elif feat_mode == "reduced":
        df_model, gdd_12m_cols, agdd_dom_cols, tsat_cols = _build_reduced_env_df(
            df, channels, cfg
        )
        feature_sets = {
            "B1": ["Latitude", "Longitude"],
            "B2": gdd_12m_cols,
            "B3": agdd_dom_cols,
            "B4": tsat_cols,
            "B5": ["Latitude", "Longitude"] + gdd_12m_cols + agdd_dom_cols + tsat_cols,
        }
        labels = {
            "B1": "B1: Spatial",
            "B2": "B2: GDD (12m)",
            "B3": "B3: AGDD (Dom)",
            "B4": "B4: NDVI TIMESAT",
            "B5": "B5: Combined",
        }
    else:
        raise ValueError(
            f"Unsupported features.name='{feat_mode}' for run_baselines.py. "
            "Expected 'unreduced' or 'reduced'."
        )

    # ------------------------------------------------------------------
    # 3. Run CV & hyperparameter tuning (LOYOCV or Nested LOYOCV)
    # ------------------------------------------------------------------
    all_station_ids = get_station_ids(df_model)
    cfg_cv_years = list(cfg.cv.cv_years) if cfg.cv.get("cv_years") else None
    cfg_test_years = list(cfg.cv.test_years) if cfg.cv.get("test_years") else None
    n_jobs = int(cfg.model.get("n_jobs", -1))

    if cfg.cv.name == "nested_loyocv":
        preds_dict, actual_doy, test_years = run_nested_loyocv_experiment(
            df=df_model,
            feature_sets=feature_sets,
            model_name=cfg.model.name,
            n_iter=int(cfg.cv.get("inner_n_iter", cfg.model.n_iter)),
            inner_cv=str(cfg.cv.get("inner_cv", "group_kfold")),
            inner_n_splits=int(cfg.cv.get("inner_n_splits", 4)),
            seed=cfg.seed,
            n_jobs=n_jobs,
        )
        # Spatial/Temporal R2 decomposition computes station means across all OOF years
        station_climatology = None
    else:
        preds_dict, actual_doy, test_years = run_loyocv_experiment(
            df=df_model,
            feature_sets=feature_sets,
            model_name=cfg.model.name,
            n_iter=cfg.model.n_iter,
            seed=cfg.seed,
            cv_years=cfg_cv_years,
            test_years=cfg_test_years,
            n_jobs=n_jobs,
        )
        # When evaluating a 2-year holdout (2024-2025), compute station climatology
        # strictly on training/CV years (2017-2023) to avoid noisy 2-point station means
        if cfg_cv_years is not None and cfg_test_years is not None:
            station_climatology = compute_station_climatology(
                df_model.loc[df_model["Year"].astype(int).isin(cfg_cv_years)]
            )
        else:
            station_climatology = None

    # Match station ID vector length to the evaluated rows (test_years only vs. full panel)
    if cfg_test_years is not None:
        te_mask = df_model["Year"].astype(int).isin(cfg_test_years).values
        eval_station_ids = all_station_ids[te_mask]
    else:
        eval_station_ids = all_station_ids

    # ------------------------------------------------------------------
    # 4. Print console metrics and save CSVs + scatter plot
    # ------------------------------------------------------------------
    model_entries = [(k, labels[k], preds_dict[k]) for k in feature_sets]
    print(
        f"\n=== BASELINES BENCHMARK ({cfg.dataset.display_name} | "
        f"{cfg.model.name} | {feat_mode} | {cfg.cv.name}) ===",
        flush=True,
    )
    for _, label, p in model_entries:
        mae = mean_absolute_error(actual_doy, p)
        rmse = np.sqrt(mean_squared_error(actual_doy, p))
        r2 = r2_score(actual_doy, p)
        print(
            f"  {label:28s} -> MAE: {mae:5.2f} d | RMSE: {rmse:5.2f} d | "
            f"R\u00b2: {r2:6.3f}",
            flush=True,
        )

    # Output path: results/<dataset>/<CV>_BASELINES/<model>_<feat_mode>/
    cv_upper = str(cfg.cv.name).upper()
    cv_tag = f"_{cfg.cv.name}" if cfg.cv.name != "loyocv" else ""
    run_folder = f"{cfg.model.name}_{feat_mode}"
    out_dir = Path(cfg.results_root) / cfg.dataset.folder / f"{cv_upper}_BASELINES" / run_folder
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"baselines_{cfg.model.name}_{feat_mode}{cv_tag}"

    save_fold_summary_and_r2(
        model_entries=model_entries,
        actual_doy=actual_doy,
        years=test_years,
        station_ids=eval_station_ids,
        out_dir=out_dir,
        prefix=suffix,
        station_climatology=station_climatology,
    )

    title = (
        f"Baselines ({cfg.model.name.upper()} | {feat_mode} | {cfg.cv.name}) "
        f"\u2014 N={len(actual_doy)}\n{cfg.dataset.display_name}"
    )
    plot_scatter_grid(model_entries, actual_doy, title, out_dir / f"scatter_{suffix}.png")
    print(f"Saved results and figures to: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()