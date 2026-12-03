import re
import time
from typing import Any, Dict, List, Optional, Tuple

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


_MONTHLY_COL_RE = re.compile(r"_m(0[1-9]|1[0-2])_(\d+)$")


def get_estimator_and_search_space(
    model_name: str,
    n_features: int,
    seed: int = 42,
    use_pipeline_prefix: bool = False,
    estimator_n_jobs: int = 1,
) -> Tuple[Any, Dict[str, Any]]:
    """Return base regressor ('rf' or 'xgboost') and regularized hyperparameter search space."""
    p = "model__" if use_pipeline_prefix else ""

    if model_name == "rf":
        estimator = RandomForestRegressor(random_state=seed, n_jobs=estimator_n_jobs)
        max_feat = [1.0] if n_features <= 3 else uniform(0.15, 0.65)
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
            tree_method="hist",
            objective="reg:squarederror",
        )
        colsample = [1.0] if n_features <= 3 else uniform(0.20, 0.70)
        param_dist = {
            f"{p}n_estimators": randint(100, 450),
            f"{p}max_depth": randint(2, 8),
            f"{p}learning_rate": loguniform(0.01, 0.15),
            f"{p}subsample": uniform(0.55, 0.45),
            f"{p}colsample_bytree": colsample,
            f"{p}min_child_weight": randint(2, 25),
            f"{p}reg_alpha": loguniform(1e-3, 30.0),
            f"{p}reg_lambda": loguniform(1e-1, 50.0),
        }
        return estimator, param_dist

    raise ValueError(f"Unknown model_name '{model_name}'. Expected 'rf' or 'xgboost'.")


def _group_monthly_embedding_cols(embedding_cols: List[str]) -> List[Tuple[str, List[str]]]:
    """Group monthly embedding columns (*_m01_0 .. *_m12_127) in deterministic (month, dim) order."""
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


def _build_pca_preprocessor(
    embedding_cols: List[str],
    extra_cols: List[str],
    n_pca_components: int,
    seed: int,
    pca_mode: str = "global",
) -> Tuple[Any, int]:
    """
    Build leak-free SimpleImputer + StandardScaler + PCA transformer for embeddings
    plus imputed passthrough extra features.

    Returns
    -------
    (preprocessor, total_pca_dim)
    """
    if pca_mode == "global":
        k = min(int(n_pca_components), len(embedding_cols))
        emb_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=k, random_state=seed)),
        ])
        if not extra_cols:
            return emb_pipe, k

        ct = ColumnTransformer(
            transformers=[
                ("emb_pca", emb_pipe, embedding_cols),
                ("extra", SimpleImputer(strategy="median", keep_empty_features=True), extra_cols),
            ],
            remainder="drop",
        )
        return ct, k

    if pca_mode == "per_month":
        month_groups = _group_monthly_embedding_cols(embedding_cols)
        transformers: List[Tuple[str, Any, List[str]]] = []
        total_pca_dim = 0

        for month_tag, m_cols in month_groups:
            k = min(int(n_pca_components), len(m_cols))
            m_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=k, random_state=seed)),
            ])
            transformers.append((f"emb_pca_m{month_tag}", m_pipe, m_cols))
            total_pca_dim += k

        if extra_cols:
            transformers.append(
                ("extra", SimpleImputer(strategy="median", keep_empty_features=True), extra_cols)
            )

        return ColumnTransformer(transformers=transformers, remainder="drop"), total_pca_dim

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
    Run LOYOCV hyperparameter tuning and evaluation.

    - If `cv_years` and `test_years` are provided: tunes via LOYOCV strictly on `cv_years`,
      refits on all of `cv_years`, and evaluates on held-out `test_years`.
    - Otherwise: falls back to full-panel LOYOCV across all unique years (preserving row order).
    """
    total_sets = len(feature_sets)
    years_all = df["Year"].astype(int).values
    y_all = df["DOY"].to_numpy(dtype=float)
    logo = LeaveOneGroupOut()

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
                refit=True,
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

    # Fallback: full-panel LOYOCV across all available years (preserves df row order)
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
    n_pca_components: int = 24,
    n_iter: int = 25,
    seed: int = 42,
    cv_years: Optional[List[int]] = None,
    test_years: Optional[List[int]] = None,
    n_jobs: int = -1,
    pca_mode: str = "global",
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Leak-free PCA + FM LOYOCV tuning each fusion subset (M1-M6) independently.

    StandardScaler and PCA are fit strictly inside each training fold via Pipeline.
    Supports `pca_mode='global'` (single PCA across all embedding_cols) or
    `pca_mode='per_month'` (separate PCA per calendar month *_m01_*..*_m12_*).
    """
    y_all = df["DOY"].to_numpy(dtype=float)
    years_all = df["Year"].astype(int).values
    logo = LeaveOneGroupOut()
    total_sets = len(extra_feature_sets)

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
            prep, total_pca_dim = _build_pca_preprocessor(
                embedding_cols, extra_cols, n_pca_components, seed, pca_mode=pca_mode
            )
            n_effective_feats = total_pca_dim + len(extra_cols)
            print(
                f"  [PCA-LOYOCV] [{idx}/{total_sets}] {model_key} "
                f"({total_pca_dim} PCs [{pca_mode}] + {len(extra_cols)} extra = {n_effective_feats} features)...",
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

            test_mae = float(mean_absolute_error(actual_test_doy, preds))
            print(
                f"  [PCA-LOYOCV] [{idx}/{total_sets}] {model_key} finished in "
                f"{time.perf_counter() - t0:.1f}s | CV MAE: {-search.best_score_:.2f} d | "
                f"Test MAE: {test_mae:.2f} d",
                flush=True,
            )

        return predictions, actual_test_doy, out_test_years

    # Fallback: full-panel LOYOCV across all available years (preserves df row order)
    unique_years = sorted(np.unique(years_all))
    predictions = {}

    for idx, (model_key, extra_cols) in enumerate(extra_feature_sets.items(), start=1):
        t0 = time.perf_counter()
        all_cols = embedding_cols + extra_cols
        prep, total_pca_dim = _build_pca_preprocessor(
            embedding_cols, extra_cols, n_pca_components, seed, pca_mode=pca_mode
        )
        n_effective_feats = total_pca_dim + len(extra_cols)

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
        for yr in unique_years:
            tr_mask = years_all != yr
            te_mask = years_all == yr
            fold_pipe = clone(pipe).set_params(**search.best_params_)
            fold_pipe.fit(df.loc[tr_mask, all_cols], y_all[tr_mask])
            oof_preds[te_mask] = fold_pipe.predict(df.loc[te_mask, all_cols])

        predictions[model_key] = oof_preds
        oof_mae = float(mean_absolute_error(y_all, oof_preds))
        print(
            f"  [PCA-LOYOCV] [{idx}/{total_sets}] {model_key} (full LOYOCV, {total_pca_dim} PCs [{pca_mode}]) "
            f"finished in {time.perf_counter() - t0:.1f}s | OOF MAE: {oof_mae:.2f} d",
            flush=True,
        )

    return predictions, y_all.copy(), years_all.copy()


def _build_inner_cv(inner_cv: str, inner_n_splits: int, n_train_years: int) -> Any:
    """Return inner group CV splitter for nested LOYOCV."""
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
    Leak-free Nested Leave-One-Year-Out Cross-Validation across all available years.

    Outer loop holds out each year `yr` completely untouched.
    Inner loop fits imputation + hyperparameter search strictly on `Year != yr`.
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
    n_pca_components: int = 24,
    n_iter: int = 15,
    inner_cv: str = "group_kfold",
    inner_n_splits: int = 4,
    seed: int = 42,
    n_jobs: int = -1,
    pca_mode: str = "global",
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Leak-free Nested LOYOCV with StandardScaler + PCA fit strictly inside each fold.

    Supports `pca_mode='global'` or `pca_mode='per_month'`.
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
        _, total_pca_dim = _build_pca_preprocessor(
            embedding_cols, extra_cols, n_pca_components, seed, pca_mode=pca_mode
        )
        n_effective_feats = total_pca_dim + len(extra_cols)
        oof_preds = np.empty(len(df), dtype=float)

        print(
            f"  [PCA-Nested] [{idx}/{total_sets}] {model_key} "
            f"({total_pca_dim} PCs [{pca_mode}] + {len(extra_cols)} extra = {n_effective_feats} features)...",
            flush=True,
        )

        for yr in unique_years:
            tr_mask = years_all != yr
            te_mask = years_all == yr
            inner_splitter = _build_inner_cv(inner_cv, inner_n_splits, len(unique_years) - 1)

            prep, _ = _build_pca_preprocessor(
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

            fold_mae = float(mean_absolute_error(y_all[te_mask], fold_preds))
            print(
                f"    Outer {yr} (N={int(te_mask.sum()):3d}) | "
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