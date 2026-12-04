import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Matches monthly embedding column names such as "presto_m01_0" .. "presto_m12_127"
# Captures: group(1) = two-digit calendar month ("01".."12"), group(2) = embedding dim index
_MONTHLY_COL_RE = re.compile(r"_m(0[1-9]|1[0-2])_(\d+)$")


def get_estimator_and_search_space(
    model_name: str,
    n_features: int,
    seed: int = 42,
    use_pipeline_prefix: bool = False,
    estimator_n_jobs: int = 1,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Build the base regressor ('rf' or 'xgboost') and its hyperparameter search space.

    Notes
    -----
    - `estimator_n_jobs` defaults to 1 so parallelization happens cleanly at the
      outer `RandomizedSearchCV(n_jobs=...)` level without CPU thread oversubscription.
    - When `n_features <= 3` (e.g., Spatial-only B1 with Latitude/Longitude), feature
      subsampling (`max_features` / `colsample_bytree`) is locked to 1.0 so trees
      do not sample degenerate single-feature splits.
    """
    # Pipeline steps wrap parameters as "<step_name>__<param_name>"
    p = "model__" if use_pipeline_prefix else ""

    if model_name == "rf":
        estimator = RandomForestRegressor(random_state=seed, n_jobs=estimator_n_jobs)
        max_feat = [1.0] if n_features <= 3 else uniform(0.15, 0.65)  # samples in [0.15, 0.80]
        param_dist = {
            f"{p}n_estimators": randint(150, 400),
            f"{p}max_depth": [4, 6, 10, 15, 22, None],
            f"{p}min_samples_leaf": randint(2, 20),
            f"{p}min_samples_split": randint(4, 25),
            f"{p}max_features": max_feat,
        }
        return estimator, param_dist

    if model_name == "xgboost":
        from xgboost import XGBRegressor

        estimator = XGBRegressor(
            random_state=seed,
            n_jobs=estimator_n_jobs,
            tree_method="hist",  # fast histogram-based splitting for tabular/embedding matrices
            objective="reg:squarederror",
        )
        colsample = [1.0] if n_features <= 3 else uniform(0.20, 0.70)  # samples in [0.20, 0.90]
        param_dist = {
            f"{p}n_estimators": randint(100, 450),
            f"{p}max_depth": randint(2, 8),
            f"{p}learning_rate": loguniform(0.01, 0.15),
            f"{p}subsample": uniform(0.55, 0.45),  # samples in [0.55, 1.00]
            f"{p}colsample_bytree": colsample,
            f"{p}min_child_weight": randint(2, 25),
            f"{p}reg_alpha": loguniform(1e-3, 30.0),   # L1 regularization
            f"{p}reg_lambda": loguniform(1e-1, 50.0),  # L2 regularization
        }
        return estimator, param_dist

    raise ValueError(f"Unknown model_name '{model_name}'. Expected 'rf' or 'xgboost'.")


def _group_monthly_embedding_cols(embedding_cols: List[str]) -> List[Tuple[str, List[str]]]:
    """
    Partition monthly embedding columns into deterministic (month_tag, sorted_cols) blocks.

    Ensures month '01' through '12' and dimension indices '0' through '127' are always
    ordered numerically rather than lexicographically ('0', '1', '10', ...).
    """
    grouped: Dict[str, List[Tuple[int, str]]] = {}
    for col in embedding_cols:
        match = _MONTHLY_COL_RE.search(col)
        if match:
            month_tag, dim_idx = match.group(1), int(match.group(2))
            grouped.setdefault(month_tag, []).append((dim_idx, col))

    if not grouped:
        raise ValueError(
            "pca_mode='per_month' requires monthly embedding columns matching '*_m01_*..*_m12_*'. "
            f"Sample columns seen: {embedding_cols[:5]}"
        )

    out: List[Tuple[str, List[str]]] = []
    for month_tag in sorted(grouped.keys(), key=int):
        cols_sorted = [c for _, c in sorted(grouped[month_tag], key=lambda x: x[0])]
        out.append((month_tag, cols_sorted))
    return out


def _resolve_pca_param(
    n_pca_components: Union[int, float],
    n_cols: int,
) -> Tuple[Union[int, float], str, int, str]:
    """
    Validate and translate `n_pca_components` from Hydra config into scikit-learn PCA arguments.

    Supported config values
    -----------------------
    - Float in (0, 1) (e.g., 0.95): retain the minimum number of PCs explaining at least
      that fraction of training-fold variance. Requires `svd_solver='full'` in scikit-learn.
    - Positive integer >= 1 (e.g., 6, 24): retain a fixed number of PCs, capped at `n_cols`.

    Returns
    -------
    (pca_n_components, svd_solver, est_dim_for_search_space, human_label)
    """
    # In Python, isinstance(True, int) is True; explicitly reject booleans
    if isinstance(n_pca_components, bool):
        raise ValueError(f"n_pca_components cannot be a boolean: {n_pca_components!r}")

    # scikit-learn raises an error on float 1.0, and intent is ambiguous (100% var vs. 1 PC)
    if isinstance(n_pca_components, float) and n_pca_components == 1.0:
        raise ValueError(
            "n_pca_components=1.0 is ambiguous. Use a float in (0, 1) (e.g., 0.95 or 0.99) "
            "for variance retention, an int (e.g., 1 or 24) for fixed PCs, or features=unreduced/reduced for no PCA."
        )

    val = float(n_pca_components)

    # Variance-threshold mode: exact PC count is learned per training fold during .fit()
    if 0.0 < val < 1.0:
        return val, "full", n_cols, f"{val * 100:g}% var"

    # Fixed component count mode: cap at available embedding columns so PCA never fails
    if val >= 1.0 and val.is_integer():
        k = min(int(round(val)), n_cols)
        return k, "auto", k, f"{k} PCs"

    raise ValueError(
        f"Invalid n_pca_components={n_pca_components!r}. "
        "Expected a float in (0, 1) (e.g., 0.95) or a positive integer (e.g., 6, 24)."
    )


def _get_fitted_pca_dim(prep: Any) -> Optional[int]:
    """
    Inspect a fitted preprocessor (`Pipeline` or `ColumnTransformer`) and return the
    total number of PCA components actually retained after fitting.

    Particularly useful when `n_pca_components` is a variance ratio (e.g., 0.95), where
    each foundation model and training fold can select a different number of PCs.
    """
    # Case 1: M1 (FM Only) with global PCA -> preprocessor is directly the embedding Pipeline
    if isinstance(prep, Pipeline) and "pca" in prep.named_steps:
        return int(prep.named_steps["pca"].n_components_)

    # Case 2: M2-M6 (FM + extra features) or per_month PCA -> preprocessor is a ColumnTransformer
    if isinstance(prep, ColumnTransformer):
        total = 0
        found = False
        for name, trans, _ in prep.transformers_:
            if (
                name.startswith("emb_pca")
                and isinstance(trans, Pipeline)
                and "pca" in trans.named_steps
            ):
                total += int(trans.named_steps["pca"].n_components_)
                found = True
        return total if found else None

    return None


def _build_pca_preprocessor(
    embedding_cols: List[str],
    extra_cols: List[str],
    n_pca_components: Union[int, float],
    seed: int,
    pca_mode: str = "global",
) -> Tuple[Any, int, str]:
    """
    Construct an unfitted, leak-free preprocessing block for PCA-compressed FM fusion.

    Because this transformer is placed inside the scikit-learn `Pipeline`, median
    imputation, z-score scaling (`StandardScaler`), and `PCA` are fit strictly on
    each training fold and applied with `.transform()` to held-out validation/test years.
    Non-embedding environmental features (`extra_cols`) are imputed without PCA so their
    original physical scale and interpretability are preserved for tree splits.

    Returns
    -------
    (preprocessor, est_pca_dim, pca_desc)
    """
    if pca_mode == "global":
        pca_param, svd_solver, est_dim, desc = _resolve_pca_param(
            n_pca_components, len(embedding_cols)
        )
        emb_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_param, svd_solver=svd_solver, random_state=seed)),
        ])

        # M1 (FM Only): no extra features to concatenate
        if not extra_cols:
            return emb_pipe, est_dim, desc

        # M2-M6: apply PCA only to embedding_cols and pass imputed extra_cols alongside
        ct = ColumnTransformer(
            transformers=[
                ("emb_pca", emb_pipe, embedding_cols),
                ("extra", SimpleImputer(strategy="median", keep_empty_features=True), extra_cols),
            ],
            remainder="drop",
        )
        return ct, est_dim, desc

    if pca_mode == "per_month":
        # Fit an independent Imputer -> StandardScaler -> PCA block per calendar month
        # so high-variance winter/summer months cannot crowd out spring phenology months
        month_groups = _group_monthly_embedding_cols(embedding_cols)
        transformers: List[Tuple[str, Any, List[str]]] = []
        total_est_dim = 0

        for month_tag, m_cols in month_groups:
            pca_param, svd_solver, est_dim, _ = _resolve_pca_param(
                n_pca_components, len(m_cols)
            )
            m_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=pca_param, svd_solver=svd_solver, random_state=seed)),
            ])
            transformers.append((f"emb_pca_m{month_tag}", m_pipe, m_cols))
            total_est_dim += est_dim

        if extra_cols:
            transformers.append(
                ("extra", SimpleImputer(strategy="median", keep_empty_features=True), extra_cols)
            )

        is_var_ratio = 0.0 < float(n_pca_components) < 1.0
        desc = (
            f"{len(month_groups)}x{float(n_pca_components) * 100:g}% var"
            if is_var_ratio
            else f"{total_est_dim} PCs"
        )
        return ColumnTransformer(transformers=transformers, remainder="drop"), total_est_dim, desc

    raise ValueError(f"Unknown pca_mode '{pca_mode}'. Expected 'global' or 'per_month'.")


def run_loyocv_experiment(
    df: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
    model_name: str,
    n_iter: int = 25,
    seed: int = 42,
    cv_years: Optional[List[int]] = None,
    test_years: Optional[List[int]] = None,
    n_jobs: int = -1,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Run Leave-One-Year-Out Cross-Validation (LOYOCV) for non-PCA feature sets
    (Baselines B1-B5 or Full-embedding FM Fusion M1-M6).

    Two evaluation modes
    --------------------
    1. Holdout temporal split (`cv_years` and `test_years` provided, e.g., 2017-2023 CV
       and 2024-2025 held-out test): tunes hyperparameters via LOYOCV strictly inside
       `cv_years`, refits the best pipeline on all `cv_years`, and predicts `test_years`.
    2. Full-panel fallback (`cv_years` / `test_years` omitted): tunes via LOYOCV across
       all years, then generates out-of-fold predictions year by year.
    """
    total_sets = len(feature_sets)
    years_all = df["Year"].astype(int).values
    y_all = df["DOY"].to_numpy(dtype=float)
    logo = LeaveOneGroupOut()

    # --- Mode 1: Strict temporal CV/Test split (e.g., 2017-2023 train/CV, 2024-2025 test) ---
    if cv_years is not None and test_years is not None:
        overlap = set(cv_years).intersection(test_years)
        if overlap:
            raise ValueError(f"cv_years and test_years overlap on {sorted(overlap)}.")

        cv_mask = np.isin(years_all, cv_years)
        te_mask = np.isin(years_all, test_years)
        if not (cv_mask.any() and te_mask.any()):
            raise ValueError(
                f"Empty split for cv_years={cv_years}, test_years={test_years} "
                f"in available years {sorted(np.unique(years_all))}."
            )

        y_cv = y_all[cv_mask]
        years_cv = years_all[cv_mask]
        actual_test_doy = y_all[te_mask]
        out_test_years = years_all[te_mask]
        predictions: Dict[str, np.ndarray] = {}

        for idx, (model_key, feat_cols) in enumerate(feature_sets.items(), start=1):
            t0 = time.perf_counter()
            print(
                f"[{idx}/{total_sets}] {model_key} ({len(feat_cols)} features) | "
                f"LOYOCV across {len(cv_years)} years...",
                flush=True,
            )
            X_cv = df.loc[cv_mask, feat_cols]
            X_te = df.loc[te_mask, feat_cols]

            base_est, param_dist = get_estimator_and_search_space(
                model_name,
                len(feat_cols),
                seed=seed,
                use_pipeline_prefix=True,
                estimator_n_jobs=1,
            )
            # Imputer inside Pipeline ensures fold medians are fit strictly on training years
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("model", base_est),
            ])
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=param_dist,
                n_iter=n_iter,
                scoring="neg_mean_absolute_error",
                cv=logo,
                random_state=seed,
                n_jobs=n_jobs,
                refit=True,  # refits best pipeline on full cv_years after CV finishes
                verbose=0,
            )
            search.fit(X_cv, y_cv, groups=years_cv)
            preds = search.best_estimator_.predict(X_te)
            predictions[model_key] = preds

            test_mae = float(mean_absolute_error(actual_test_doy, preds))
            print(
                f"  [{idx}/{total_sets}] {model_key} ({len(feat_cols)} features) finished in "
                f"{time.perf_counter() - t0:.1f}s | CV MAE: {-search.best_score_:.2f} d | "
                f"Test MAE: {test_mae:.2f} d",
                flush=True,
            )

        return predictions, actual_test_doy, out_test_years

    # --- Mode 2: Full-panel LOYOCV fallback across all available years ---
    unique_years = sorted(np.unique(years_all))
    predictions = {}

    for idx, (model_key, feat_cols) in enumerate(feature_sets.items(), start=1):
        t0 = time.perf_counter()
        X_all = df[feat_cols]
        base_est, param_dist = get_estimator_and_search_space(
            model_name,
            len(feat_cols),
            seed=seed,
            use_pipeline_prefix=True,
            estimator_n_jobs=1,
        )
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", base_est),
        ])
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="neg_mean_absolute_error",
            cv=logo,
            random_state=seed,
            n_jobs=n_jobs,
            refit=False,
            verbose=0,
        )
        search.fit(X_all, y_all, groups=years_all)

        # Generate out-of-fold predictions using the selected hyperparameters
        oof_preds = np.empty(len(df), dtype=float)
        for yr in unique_years:
            tr_mask = years_all != yr
            te_mask = years_all == yr
            fold_pipe = clone(pipe).set_params(**search.best_params_)
            fold_pipe.fit(X_all.loc[tr_mask], y_all[tr_mask])
            oof_preds[te_mask] = fold_pipe.predict(X_all.loc[te_mask])

        predictions[model_key] = oof_preds
        oof_mae = float(mean_absolute_error(y_all, oof_preds))
        print(
            f"  [{idx}/{total_sets}] {model_key} (full LOYOCV) finished in "
            f"{time.perf_counter() - t0:.1f}s | OOF MAE: {oof_mae:.2f} d",
            flush=True,
        )

    return predictions, y_all.copy(), years_all.copy()


def run_pca_fm_loyocv_experiment(
    df: pd.DataFrame,
    embedding_cols: List[str],
    extra_feature_sets: Dict[str, List[str]],
    model_name: str,
    n_pca_components: Union[int, float] = 0.95,
    n_iter: int = 25,
    seed: int = 42,
    cv_years: Optional[List[int]] = None,
    test_years: Optional[List[int]] = None,
    n_jobs: int = -1,
    pca_mode: str = "global",
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Leak-free PCA + Foundation Model LOYOCV tuning each fusion subset (M1-M6) independently.

    `SimpleImputer`, `StandardScaler`, and `PCA` live inside the scikit-learn `Pipeline`,
    guaranteeing zero test-year leakage during both hyperparameter search and final fit.
    Supports `n_pca_components` as a variance ratio (e.g., 0.95) or fixed integer (e.g., 6, 24),
    and `pca_mode` as 'global' (annual/flat embeddings) or 'per_month' (monthly embeddings).
    """
    y_all = df["DOY"].to_numpy(dtype=float)
    years_all = df["Year"].astype(int).values
    logo = LeaveOneGroupOut()
    total_sets = len(extra_feature_sets)

    # --- Mode 1: Strict temporal CV/Test split (e.g., 2017-2023 train/CV, 2024-2025 test) ---
    if cv_years is not None and test_years is not None:
        overlap = set(cv_years).intersection(test_years)
        if overlap:
            raise ValueError(f"cv_years and test_years overlap on {sorted(overlap)}.")

        cv_mask = np.isin(years_all, cv_years)
        te_mask = np.isin(years_all, test_years)
        if not (cv_mask.any() and te_mask.any()):
            raise ValueError(
                f"Empty split for cv_years={cv_years}, test_years={test_years} "
                f"in available years {sorted(np.unique(years_all))}."
            )

        y_cv = y_all[cv_mask]
        years_cv = years_all[cv_mask]
        actual_test_doy = y_all[te_mask]
        out_test_years = years_all[te_mask]
        predictions: Dict[str, np.ndarray] = {}

        for idx, (model_key, extra_cols) in enumerate(extra_feature_sets.items(), start=1):
            t0 = time.perf_counter()
            all_cols = embedding_cols + extra_cols

            # Build fresh unfitted PCA + extra-feature preprocessor for this fusion subset
            prep, pca_est_dim, pca_desc = _build_pca_preprocessor(
                embedding_cols, extra_cols, n_pca_components, seed, pca_mode=pca_mode
            )
            n_effective_feats = pca_est_dim + len(extra_cols)
            print(
                f"  [PCA-LOYOCV] [{idx}/{total_sets}] {model_key} "
                f"(PCA={pca_desc} [{pca_mode}] + {len(extra_cols)} extra)...",
                flush=True,
            )

            base_est, param_dist = get_estimator_and_search_space(
                model_name,
                n_effective_feats,
                seed=seed,
                use_pipeline_prefix=True,
                estimator_n_jobs=1,
            )
            pipe = Pipeline([("prep", prep), ("model", base_est)])
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=param_dist,
                n_iter=n_iter,
                scoring="neg_mean_absolute_error",
                cv=logo,
                random_state=seed,
                n_jobs=n_jobs,
                refit=True,
                verbose=0,
            )
            search.fit(df.loc[cv_mask, all_cols], y_cv, groups=years_cv)
            preds = search.best_estimator_.predict(df.loc[te_mask, all_cols])
            predictions[model_key] = preds

            # Log the actual number of PCs retained after refitting on cv_years
            fitted_pcs = _get_fitted_pca_dim(search.best_estimator_.named_steps["prep"])
            pcs_note = f" | Fitted PCs: {fitted_pcs}" if fitted_pcs is not None else ""
            test_mae = float(mean_absolute_error(actual_test_doy, preds))
            print(
                f"  [PCA-LOYOCV] [{idx}/{total_sets}] {model_key} finished in "
                f"{time.perf_counter() - t0:.1f}s{pcs_note} | CV MAE: {-search.best_score_:.2f} d | "
                f"Test MAE: {test_mae:.2f} d",
                flush=True,
            )

        return predictions, actual_test_doy, out_test_years

    # --- Mode 2: Full-panel LOYOCV fallback across all available years ---
    unique_years = sorted(np.unique(years_all))
    predictions = {}

    for idx, (model_key, extra_cols) in enumerate(extra_feature_sets.items(), start=1):
        t0 = time.perf_counter()
        all_cols = embedding_cols + extra_cols
        prep, pca_est_dim, pca_desc = _build_pca_preprocessor(
            embedding_cols, extra_cols, n_pca_components, seed, pca_mode=pca_mode
        )
        n_effective_feats = pca_est_dim + len(extra_cols)

        base_est, param_dist = get_estimator_and_search_space(
            model_name,
            n_effective_feats,
            seed=seed,
            use_pipeline_prefix=True,
            estimator_n_jobs=1,
        )
        pipe = Pipeline([("prep", prep), ("model", base_est)])
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="neg_mean_absolute_error",
            cv=logo,
            random_state=seed,
            n_jobs=n_jobs,
            refit=False,
            verbose=0,
        )
        search.fit(df[all_cols], y_all, groups=years_all)

        oof_preds = np.empty(len(df), dtype=float)
        fold_pcs: List[int] = []
        for yr in unique_years:
            tr_mask = years_all != yr
            te_mask = years_all == yr
            fold_pipe = clone(pipe).set_params(**search.best_params_)
            fold_pipe.fit(df.loc[tr_mask, all_cols], y_all[tr_mask])
            oof_preds[te_mask] = fold_pipe.predict(df.loc[te_mask, all_cols])
            n_pc = _get_fitted_pca_dim(fold_pipe.named_steps["prep"])
            if n_pc is not None:
                fold_pcs.append(n_pc)

        predictions[model_key] = oof_preds
        oof_mae = float(mean_absolute_error(y_all, oof_preds))
        pcs_note = (
            f", fitted PCs={min(fold_pcs)}-{max(fold_pcs)}"
            if fold_pcs and min(fold_pcs) != max(fold_pcs)
            else (f", fitted PCs={fold_pcs[0]}" if fold_pcs else "")
        )
        print(
            f"  [PCA-LOYOCV] [{idx}/{total_sets}] {model_key} "
            f"(full LOYOCV, PCA={pca_desc} [{pca_mode}]{pcs_note}) "
            f"finished in {time.perf_counter() - t0:.1f}s | OOF MAE: {oof_mae:.2f} d",
            flush=True,
        )

    return predictions, y_all.copy(), years_all.copy()


def _build_inner_cv(inner_cv: str, inner_n_splits: int, n_train_years: int) -> Any:
    """
    Create the inner year-grouped CV splitter used inside each outer Nested LOYOCV fold.

    - 'logo': full inner Leave-One-Year-Out across the remaining training years.
    - 'group_kfold': grouped K-fold by year (faster approximation when needed).
    """
    if inner_cv == "logo":
        return LeaveOneGroupOut()
    if inner_cv == "group_kfold":
        return GroupKFold(n_splits=max(2, min(inner_n_splits, n_train_years)))
    raise ValueError(f"Unsupported inner_cv='{inner_cv}'. Expected 'group_kfold' or 'logo'.")


def run_nested_loyocv_experiment(
    df: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
    model_name: str,
    n_iter: int = 15,
    inner_cv: str = "logo",
    inner_n_splits: int = 4,
    seed: int = 42,
    n_jobs: int = -1,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Leak-free Nested Leave-One-Year-Out Cross-Validation for non-PCA feature sets.

    Structure
    ---------
    - Outer loop: holds out each year `yr` completely untouched as the test fold.
    - Inner loop: runs `RandomizedSearchCV` strictly on `Year != yr`, refits the best
      pipeline on all outer training years, and predicts the held-out outer year.
    """
    total_sets = len(feature_sets)
    years_all = df["Year"].astype(int).values
    y_all = df["DOY"].to_numpy(dtype=float)
    unique_years = sorted(np.unique(years_all))
    if len(unique_years) < 3:
        raise ValueError(f"Nested LOYOCV requires >= 3 unique years, found {unique_years}.")

    predictions: Dict[str, np.ndarray] = {}

    for idx, (model_key, feat_cols) in enumerate(feature_sets.items(), start=1):
        t0 = time.perf_counter()
        X_all = df[feat_cols]
        oof_preds = np.empty(len(df), dtype=float)

        print(
            f"[{idx}/{total_sets}] {model_key} ({len(feat_cols)} features) | "
            f"Nested LOYOCV ({len(unique_years)} outer yrs, inner={inner_cv}, n_iter={n_iter})...",
            flush=True,
        )

        # Outer loop: evaluate each year with a model tuned exclusively on the other years
        for yr in unique_years:
            tr_mask = years_all != yr
            te_mask = years_all == yr
            inner_splitter = _build_inner_cv(inner_cv, inner_n_splits, len(unique_years) - 1)

            base_est, param_dist = get_estimator_and_search_space(
                model_name,
                len(feat_cols),
                seed=seed,
                use_pipeline_prefix=True,
                estimator_n_jobs=1,
            )
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("model", base_est),
            ])
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=param_dist,
                n_iter=n_iter,
                scoring="neg_mean_absolute_error",
                cv=inner_splitter,
                random_state=seed,
                n_jobs=n_jobs,
                refit=True,
                verbose=0,
            )
            search.fit(X_all.loc[tr_mask], y_all[tr_mask], groups=years_all[tr_mask])
            fold_preds = search.best_estimator_.predict(X_all.loc[te_mask])
            oof_preds[te_mask] = fold_preds

            fold_mae = float(mean_absolute_error(y_all[te_mask], fold_preds))
            print(
                f"    Outer {yr} (N={int(te_mask.sum()):3d}) | "
                f"Inner CV MAE: {-search.best_score_:5.2f} d | Outer Test MAE: {fold_mae:5.2f} d",
                flush=True,
            )

        predictions[model_key] = oof_preds
        oof_mae = float(mean_absolute_error(y_all, oof_preds))
        print(
            f"  [{idx}/{total_sets}] {model_key} finished in {time.perf_counter() - t0:.1f}s | "
            f"Pooled Nested OOF MAE: {oof_mae:.2f} d",
            flush=True,
        )

    return predictions, y_all.copy(), years_all.copy()


def run_pca_fm_nested_loyocv_experiment(
    df: pd.DataFrame,
    embedding_cols: List[str],
    extra_feature_sets: Dict[str, List[str]],
    model_name: str,
    n_pca_components: Union[int, float] = 0.95,
    n_iter: int = 15,
    inner_cv: str = "group_kfold",
    inner_n_splits: int = 4,
    seed: int = 42,
    n_jobs: int = -1,
    pca_mode: str = "global",
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Leak-free Nested LOYOCV for PCA-compressed Foundation Model fusion (M1-M6).

    Inside every outer fold `yr`:
    1. Inner CV refits Imputer + StandardScaler + PCA on each inner training split.
    2. `refit=True` refits Imputer + StandardScaler + PCA + best model on all outer
       training years (`Year != yr`).
    3. The held-out outer year (`Year == yr`) is transformed and predicted strictly out-of-sample.
    """
    total_sets = len(extra_feature_sets)
    years_all = df["Year"].astype(int).values
    y_all = df["DOY"].to_numpy(dtype=float)
    unique_years = sorted(np.unique(years_all))
    if len(unique_years) < 3:
        raise ValueError(f"Nested LOYOCV requires >= 3 unique years, found {unique_years}.")

    predictions: Dict[str, np.ndarray] = {}

    for idx, (model_key, extra_cols) in enumerate(extra_feature_sets.items(), start=1):
        t0 = time.perf_counter()
        all_cols = embedding_cols + extra_cols

        # Validate PCA settings once before entering the outer year loop
        _, pca_est_dim, pca_desc = _build_pca_preprocessor(
            embedding_cols, extra_cols, n_pca_components, seed, pca_mode=pca_mode
        )
        n_effective_feats = pca_est_dim + len(extra_cols)
        oof_preds = np.empty(len(df), dtype=float)

        print(
            f"  [PCA-Nested] [{idx}/{total_sets}] {model_key} "
            f"(PCA={pca_desc} [{pca_mode}] + {len(extra_cols)} extra)...",
            flush=True,
        )

        # Outer loop: leave out one entire year at a time
        for yr in unique_years:
            tr_mask = years_all != yr
            te_mask = years_all == yr
            inner_splitter = _build_inner_cv(inner_cv, inner_n_splits, len(unique_years) - 1)

            # Instantiate a clean unfitted preprocessor & model pipeline for each outer fold
            prep, _, _ = _build_pca_preprocessor(
                embedding_cols, extra_cols, n_pca_components, seed, pca_mode=pca_mode
            )
            base_est, param_dist = get_estimator_and_search_space(
                model_name,
                n_effective_feats,
                seed=seed,
                use_pipeline_prefix=True,
                estimator_n_jobs=1,
            )
            pipe = Pipeline([("prep", prep), ("model", base_est)])
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=param_dist,
                n_iter=n_iter,
                scoring="neg_mean_absolute_error",
                cv=inner_splitter,
                random_state=seed,
                n_jobs=n_jobs,
                refit=True,
                verbose=0,
            )
            search.fit(df.loc[tr_mask, all_cols], y_all[tr_mask], groups=years_all[tr_mask])
            fold_preds = search.best_estimator_.predict(df.loc[te_mask, all_cols])
            oof_preds[te_mask] = fold_preds

            # Report how many PCs this outer training fold retained (especially helpful for 95% var)
            fitted_pcs = _get_fitted_pca_dim(search.best_estimator_.named_steps["prep"])
            pcs_note = f" | PCs={fitted_pcs:3d}" if fitted_pcs is not None else ""
            fold_mae = float(mean_absolute_error(y_all[te_mask], fold_preds))
            print(
                f"    Outer {yr} (N={int(te_mask.sum()):3d}){pcs_note} | "
                f"Inner CV MAE: {-search.best_score_:5.2f} d | Outer Test MAE: {fold_mae:5.2f} d",
                flush=True,
            )

        predictions[model_key] = oof_preds
        oof_mae = float(mean_absolute_error(y_all, oof_preds))
        print(
            f"  [PCA-Nested] [{idx}/{total_sets}] {model_key} finished in {time.perf_counter() - t0:.1f}s | "
            f"Pooled Nested OOF MAE: {oof_mae:.2f} d",
            flush=True,
        )

    return predictions, y_all.copy(), years_all.copy()