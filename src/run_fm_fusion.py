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
from src.load_data.load_dataset import build_fm_feature_sets, load_phenology_dataset
from src.models.tuners import (
    run_loyocv_experiment,
    run_nested_loyocv_experiment,
    run_pca_fm_loyocv_experiment,
    run_pca_fm_nested_loyocv_experiment,
)


def _build_alignment_refs(cfg: DictConfig, study_dir: Path) -> Optional[List[Tuple[Path, str]]]:
    """
    Resolve reference FM embedding files from `configs/config.yaml` so every
    Foundation Model is evaluated on the exact same shared station-year panel.
    """
    raw_refs = cfg.get("sample_alignment_refs", None)
    if not raw_refs:
        return None
    return [(study_dir / r["file"], str(r["prefix"])) for r in raw_refs]


def _get_doy_filter_ref_years(cfg: DictConfig) -> Optional[List[int]]:
    """
    Return the reference years for Tukey DOY IQR bounds:
    - `loyocv` with holdout `test_years`: fit bounds strictly on `cv_years`.
    - `nested_loyocv`: returns None (coarse full-panel typo filter).
    """
    if cfg.cv.name == "nested_loyocv":
        return None
    if cfg.cv.get("cv_years") and cfg.cv.get("test_years"):
        return list(cfg.cv.cv_years)
    return None


def _build_reduced_env_df(
    df: pd.DataFrame,
    channels: Dict[str, List[str]],
    emb_cols: List[str],
    cfg: DictConfig,
) -> Tuple[pd.DataFrame, List[str], List[str], List[str]]:
    """
    Construct the standard reduced environmental feature set while preserving FM embeddings:
    1. 12 monthly GDD sums (`GDD_sum_*`, excluding `GDD_sum_summer_peak`).
    2. Domain-reduced AGDD summaries (`AGDD_*`, excluding daily `AGDD_doy_*`).
    3. Manual TIMESAT-style NDVI metrics (SOS, EOS, peak, amplitude, integrals, etc.).
    """
    df_dom = extract_domain_reduced_features(df, embedding_cols=emb_cols)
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
    if not cfg.embedding.file or not cfg.embedding.prefix:
        raise ValueError(
            "Specify an embedding config, e.g., `embedding=olmoearth` or `embedding=presto`."
        )

    # ------------------------------------------------------------------
    # 1. Load FM dataset (CSV or Parquet), align rows, and filter typos
    # ------------------------------------------------------------------
    study_dir = Path(cfg.data_root) / cfg.dataset.folder
    csv_path = study_dir / cfg.embedding.file
    alignment_refs = _build_alignment_refs(cfg, study_dir)
    strict_alignment = bool(cfg.get("strict_alignment", True))

    raw_iqr_mult = cfg.get("doy_outlier_iqr_multiplier", None)
    doy_iqr_multiplier = float(raw_iqr_mult) if raw_iqr_mult is not None else None
    doy_iqr_ref_years = _get_doy_filter_ref_years(cfg)

    df, channels = load_phenology_dataset(
        csv_path,
        embedding_prefix=cfg.embedding.prefix,
        alignment_refs=alignment_refs,
        strict_alignment=strict_alignment,
        doy_iqr_multiplier=doy_iqr_multiplier,
        doy_iqr_ref_years=doy_iqr_ref_years,
    )

    emb_cols = channels["embedding"]
    emb_upper = cfg.embedding.prefix.upper()
    feat_mode = cfg.features.name
    cfg_cv_years = list(cfg.cv.cv_years) if cfg.cv.get("cv_years") else None
    cfg_test_years = list(cfg.cv.test_years) if cfg.cv.get("test_years") else None
    n_jobs = int(cfg.model.get("n_jobs", -1))

    # ------------------------------------------------------------------
    # 2A. PCA-compressed FM embedding modes
    #     - pca_unreduced:           PCA(FM) + 365-day daily GDD/AGDD/NDVI
    #     - pca_reduced:             PCA(FM) + 12m GDD + Dom AGDD + TIMESAT NDVI
    #     - pca_red_timesat_monthly: Per-month PCA(FM) + reduced env (monthly experiments)
    # ------------------------------------------------------------------
    if feat_mode in ("pca_unreduced", "pca_reduced", "pca_red_timesat_monthly"):
        pca_mode = str(cfg.features.get("pca_mode", "global"))

        if feat_mode == "pca_unreduced":
            # Derive extra_sets from unreduced mode by stripping out embedding columns,
            # guaranteeing 1-to-1 parity with `features=unreduced` on all weather/NDVI inputs
            df_eval = df
            unred_sets = build_fm_feature_sets(df_eval, emb_cols, mode="unreduced")
            emb_set = set(emb_cols)
            extra_sets = {
                k: [c for c in cols if c not in emb_set]
                for k, cols in unred_sets.items()
            }
            labels = {
                "M1": f"M1: {emb_upper} Only",
                "M2": f"M2: {emb_upper} + Spatial",
                "M3": f"M3: {emb_upper} + GDD",
                "M4": f"M4: {emb_upper} + AGDD",
                "M5": f"M5: {emb_upper} + NDVI",
                "M6": f"M6: {emb_upper} + ALL",
            }
        else:
            # Both `pca_reduced` (annual) and `pca_red_timesat_monthly` (monthly) share
            # the exact same compact environmental feature set
            df_eval, gdd_12m_cols, agdd_dom_cols, tsat_cols = _build_reduced_env_df(
                df, channels, emb_cols, cfg
            )
            extra_sets = {
                "M1": [],
                "M2": ["Latitude", "Longitude"],
                "M3": gdd_12m_cols,
                "M4": agdd_dom_cols,
                "M5": tsat_cols,
                "M6": ["Latitude", "Longitude"] + gdd_12m_cols + agdd_dom_cols + tsat_cols,
            }
            labels = {
                "M1": f"M1: {emb_upper} Only",
                "M2": f"M2: {emb_upper} + Spatial",
                "M3": f"M3: {emb_upper} + GDD (12m)",
                "M4": f"M4: {emb_upper} + AGDD (Dom)",
                "M5": f"M5: {emb_upper} + NDVI TIMESAT",
                "M6": f"M6: {emb_upper} + ALL",
            }

        if cfg.cv.name == "nested_loyocv":
            preds_dict, actual_doy, test_years = run_pca_fm_nested_loyocv_experiment(
                df=df_eval,
                embedding_cols=emb_cols,
                extra_feature_sets=extra_sets,
                model_name=cfg.model.name,
                n_pca_components=cfg.features.n_pca_components,
                n_iter=int(cfg.cv.get("inner_n_iter", cfg.model.n_iter)),
                inner_cv=str(cfg.cv.get("inner_cv", "group_kfold")),
                inner_n_splits=int(cfg.cv.get("inner_n_splits", 4)),
                seed=cfg.seed,
                n_jobs=n_jobs,
                pca_mode=pca_mode,
            )
        else:
            preds_dict, actual_doy, test_years = run_pca_fm_loyocv_experiment(
                df=df_eval,
                embedding_cols=emb_cols,
                extra_feature_sets=extra_sets,
                model_name=cfg.model.name,
                n_pca_components=cfg.features.n_pca_components,
                n_iter=cfg.model.n_iter,
                seed=cfg.seed,
                cv_years=cfg_cv_years,
                test_years=cfg_test_years,
                n_jobs=n_jobs,
                pca_mode=pca_mode,
            )

    # ------------------------------------------------------------------
    # 2B. Full (non-PCA) FM embedding modes
    #     - unreduced: Full FM + 365-day daily GDD/AGDD/NDVI
    #     - reduced:   Full FM + 12m GDD + Dom AGDD + TIMESAT NDVI
    # ------------------------------------------------------------------
    elif feat_mode in ("unreduced", "reduced"):
        if feat_mode == "unreduced":
            df_eval = df
            feature_sets = build_fm_feature_sets(df_eval, emb_cols, mode="unreduced")
            labels = {
                "M1": f"M1: {emb_upper} Only",
                "M2": f"M2: {emb_upper} + Spatial",
                "M3": f"M3: {emb_upper} + GDD",
                "M4": f"M4: {emb_upper} + AGDD",
                "M5": f"M5: {emb_upper} + NDVI",
                "M6": f"M6: {emb_upper} + ALL",
            }
        else:
            df_eval, gdd_12m_cols, agdd_dom_cols, tsat_cols = _build_reduced_env_df(
                df, channels, emb_cols, cfg
            )
            feature_sets = {
                "M1": emb_cols,
                "M2": ["Latitude", "Longitude"] + emb_cols,
                "M3": emb_cols + gdd_12m_cols,
                "M4": emb_cols + agdd_dom_cols,
                "M5": emb_cols + tsat_cols,
                "M6": emb_cols + ["Latitude", "Longitude"] + gdd_12m_cols + agdd_dom_cols + tsat_cols,
            }
            labels = {
                "M1": f"M1: {emb_upper} Only",
                "M2": f"M2: {emb_upper} + Spatial",
                "M3": f"M3: {emb_upper} + GDD (12m)",
                "M4": f"M4: {emb_upper} + AGDD (Dom)",
                "M5": f"M5: {emb_upper} + NDVI TIMESAT",
                "M6": f"M6: {emb_upper} + ALL",
            }

        if cfg.cv.name == "nested_loyocv":
            preds_dict, actual_doy, test_years = run_nested_loyocv_experiment(
                df=df_eval,
                feature_sets=feature_sets,
                model_name=cfg.model.name,
                n_iter=int(cfg.cv.get("inner_n_iter", cfg.model.n_iter)),
                inner_cv=str(cfg.cv.get("inner_cv", "group_kfold")),
                inner_n_splits=int(cfg.cv.get("inner_n_splits", 4)),
                seed=cfg.seed,
                n_jobs=n_jobs,
            )
        else:
            preds_dict, actual_doy, test_years = run_loyocv_experiment(
                df=df_eval,
                feature_sets=feature_sets,
                model_name=cfg.model.name,
                n_iter=cfg.model.n_iter,
                seed=cfg.seed,
                cv_years=cfg_cv_years,
                test_years=cfg_test_years,
                n_jobs=n_jobs,
            )
    else:
        raise ValueError(
            f"Unsupported features.name='{feat_mode}' for run_fm_fusion.py. "
            "Expected one of: unreduced, reduced, pca_unreduced, pca_reduced, pca_red_timesat_monthly."
        )

    # ------------------------------------------------------------------
    # 3. Station climatology & station-ID alignment for R2 decomposition
    # ------------------------------------------------------------------
    if cfg.cv.name == "nested_loyocv":
        station_climatology = None
    elif cfg_cv_years is not None and cfg_test_years is not None:
        # Compute per-station mean DOY strictly from training/CV years
        station_climatology = compute_station_climatology(
            df_eval.loc[df_eval["Year"].astype(int).isin(cfg_cv_years)]
        )
    else:
        station_climatology = None

    all_station_ids = get_station_ids(df_eval)
    if cfg_test_years is not None:
        te_mask = df_eval["Year"].astype(int).isin(cfg_test_years).values
        eval_station_ids = all_station_ids[te_mask]
    else:
        eval_station_ids = all_station_ids

    # ------------------------------------------------------------------
    # 4. Print console summary and save CSVs + scatter grid
    # ------------------------------------------------------------------
    model_entries = [(k, labels[k], preds_dict[k]) for k in labels]
    print(
        f"\n=== {emb_upper} FUSION BENCHMARK ({cfg.dataset.display_name} | "
        f"{cfg.model.name} | {feat_mode} | {cfg.cv.name}) ===",
        flush=True,
    )
    for _, label, p in model_entries:
        mae = mean_absolute_error(actual_doy, p)
        rmse = np.sqrt(mean_squared_error(actual_doy, p))
        r2 = r2_score(actual_doy, p)
        print(
            f"  {label:30s} -> MAE: {mae:5.2f} d | RMSE: {rmse:5.2f} d | "
            f"R\u00b2: {r2:6.3f}",
            flush=True,
        )

    # Output path: results/<dataset>/<CV>_<EMB>/<model>_<feat_mode>/
    cv_upper = str(cfg.cv.name).upper()
    cv_tag = f"_{cfg.cv.name}" if cfg.cv.name != "loyocv" else ""
    run_folder = f"{cfg.model.name}_{feat_mode}"
    out_dir = Path(cfg.results_root) / cfg.dataset.folder / f"{cv_upper}_{emb_upper}" / run_folder
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{emb_upper.lower()}_{cfg.model.name}_{feat_mode}{cv_tag}"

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
        f"{emb_upper} Fusion ({cfg.model.name.upper()} | {feat_mode} | {cfg.cv.name}) "
        f"\u2014 N={len(actual_doy)}\n{cfg.dataset.display_name}"
    )
    plot_scatter_grid(model_entries, actual_doy, title, out_dir / f"scatter_{suffix}.png")
    print(f"Saved results and figures to: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()