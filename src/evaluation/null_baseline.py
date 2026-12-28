"""Train mean baseline model and evaluate on LOYOCV or Nested LOYOCV."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np 
import pandas as pd 
from sklearn.metrics import mean_absolute_error, r2_score

from src.load_data.load_dataset import load_phenology_dataset

# Default directory containing the curated-for-modeling CSV and aligned FM embeddings
DEFAULT_DATA_ROOT = Path("modeling_data")

# Use FM csvs to enforce identical sample intersection (N)
CANDIDATE_EMBEDDINGS_FILES: List[Tuple[str, str]] = [
    ("curated_for_modeling_with_tessera_embeddings.csv", "tessera"),
    ("curated_for_modeling_with_alphaearth_embeddings.csv", "alphaearth"),
    ("curated_for_modeling_with_presto_embeddings.csv", "presto"),
    ("curated_for_modeling_with_olmo_embeddings.csv", "olmo"),
]

def parse_year_tokens(tokens: Optional[Sequence[str]]) -> Optional[List[int]]:
    """Parse CLI year inputs given as ['2017', '2018', ...] or ['2017-2022'] into sorted ints."""
    if not tokens:
        return None
    years: List[int] = []
    for tok in tokens:
        tok_clean = str(tok).strip().replace("\u2013", "-")
        if "-" in tok_clean:
            start_s, end_s = tok_clean.split("-", 1)
            years.extend(range(int(start_s), int(end_s) + 1))
        else:
            years.append(int(tok_clean))
    return sorted(set(years))


def detect_test_years_from_results(resolved_results_root: Path, cv_prefix: str) -> List[int]:
    """Read r2_per_year_*.csv inside <resolved_results_root>/<CV>_*/*/ to auto-detect evaluated years."""
    for per_yr_csv in sorted(resolved_results_root.glob(f"{cv_prefix}_*/*/r2_per_year_*.csv")):
        try:
            df_yr = pd.read_csv(per_yr_csv, sep=";")
            yr_col = "Test_Year" if "Test_Year" in df_yr.columns else ("Year" if "Year" in df_yr.columns else None)
            if yr_col is not None and not df_yr[yr_col].dropna().empty:
                return sorted(df_yr[yr_col].dropna().astype(int).unique().tolist())
        except Exception:
            continue
    return []


def compute_mean_baseline(
    cv_prefix: str,
    resolved_results_root: Path,
    dataset_name: str,
    data_root: Path = DEFAULT_DATA_ROOT,
    cv_years_override: Optional[Sequence[str]] = None,
    test_years_override: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Compute leak-free Mean (Null) Baseline prediction value, N, Pooled MAE, and Global R².

    - NESTED_LOYOCV: For each year t, predicts mean(DOY[Year != t]) and pools all years.
    - LOYOCV: Computes mean(DOY[Year in cv_years]) and predicts that constant on test_years.
    """
    study_dir = data_root / dataset_name
    base_csv = study_dir / "curated_for_modeling.csv"
    if not base_csv.exists():
        raise FileNotFoundError(f"Could not find base dataset CSV at: {base_csv}")

    # Only include embedding files that exist for this dataset so non-Germany datasets also work
    alignment_refs = [
        (study_dir / fname, prefix)
        for fname, prefix in CANDIDATE_EMBEDDINGS_FILES
        if (study_dir / fname).exists()
    ]

    is_nested = (cv_prefix == "NESTED_LOYOCV")

    # Resolve test_years and cv_years for standard LOYOCV (auto-detected if not passed on CLI)
    parsed_test = parse_year_tokens(test_years_override)
    parsed_cv = parse_year_tokens(cv_years_override)

    if not is_nested and parsed_test is None:
        detected = detect_test_years_from_results(resolved_results_root, cv_prefix)
        parsed_test = detected if detected else [2024, 2025]

    # Load raw years first if we need to auto-infer cv_years = all years prior to min(test_years)
    if not is_nested and parsed_cv is None:
        raw_years = pd.read_csv(base_csv, sep=";", usecols=["Year"])["Year"].dropna().astype(int).unique()
        parsed_cv = sorted(int(y) for y in raw_years if int(y) < min(parsed_test))

    # Load exact aligned & 4xIQR-filtered modeling cohort (matching run_baselines.py / run_fm_fusion.py)
    df, _ = load_phenology_dataset(
        base_csv,
        embedding_prefix=None,
        alignment_refs=alignment_refs if alignment_refs else None,
        strict_alignment=False,
        doy_iqr_multiplier=4.0,
        doy_iqr_ref_years=None if is_nested else parsed_cv,
    )

    years = df["Year"].astype(int).to_numpy()
    doy = df["DOY"].to_numpy(dtype=float)

    if is_nested:
        # Leave-one-year-out mean prediction across all available years
        preds = np.empty_like(doy)
        fold_means: List[float] = []
        for yr in np.unique(years):
            fold_mean = float(np.mean(doy[years != yr]))
            preds[years == yr] = fold_mean
            fold_means.append(fold_mean)

        y_eval = doy
        mean_pred_str = f"{np.mean(fold_means):.1f} DOY"
        label = f"Mean DOY Baseline ({min(years)}\u2013{max(years)} Out-of-Fold Mean = {mean_pred_str})"
    else:
        # Strict forward holdout: predict 2017..T_train mean DOY on held-out test years
        tr_mask = np.isin(years, parsed_cv)
        te_mask = np.isin(years, parsed_test)
        if not tr_mask.any() or not te_mask.any():
            raise ValueError(f"Empty train/test split for cv_years={parsed_cv}, test_years={parsed_test}.")

        train_mean_doy = float(np.mean(doy[tr_mask]))
        y_eval = doy[te_mask]
        preds = np.full_like(y_eval, train_mean_doy)
        mean_pred_str = f"{train_mean_doy:.1f} DOY"
        label = f"Mean DOY Baseline ({min(parsed_cv)}\u2013{max(parsed_cv)} Train Mean = {mean_pred_str})"

    mae = float(mean_absolute_error(y_eval, preds))
    r2 = float(r2_score(y_eval, preds))
    banner_text = (
        f"{label}  |  N = {len(y_eval):,}   \u2014   "
        f"Pooled MAE: {mae:.2f} d   |   Global Pooled R\u00b2: {r2:.3f}"
    )

    return {
        "label": label,
        "mean_pred": mean_pred_str,
        "n": int(len(y_eval)),
        "mae": mae,
        "r2": r2,
        "banner_text": banner_text,
    }