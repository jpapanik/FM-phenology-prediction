"""Diagnose target, covariate, spatial, and concept shift between 2017-2023 and 2024-2025."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, ks_2samp
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.load_data.load_dataset import load_phenology_dataset
from src.evaluation.metrics import get_station_ids

STUDY_DIR = Path("modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31")
TRAIN_YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023]
TEST_YEARS = [2024, 2025]

FM_SPECS = [
    ("tessera", "curated_for_modeling_with_tessera_embeddings.csv"),
    ("alphaearth", "curated_for_modeling_with_alphaearth_embeddings.csv"),
    ("presto", "curated_for_modeling_with_presto_embeddings.csv"),
    ("olmo", "curated_for_modeling_with_olmo_embeddings.csv"),
]

ALIGNMENT_REFS = [(STUDY_DIR / fname, prefix) for prefix, fname in FM_SPECS]


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled_sd = np.sqrt(0.5 * (va + vb))
    return float((np.mean(b) - np.mean(a)) / pooled_sd) if pooled_sd > 0 else np.nan


def adversarial_auc(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[float, float]:
    """Return 5-fold CV ROC-AUC for LogisticRegression and RandomForest separating train vs test."""
    X = np.vstack([X_tr, X_te])
    y = np.concatenate([np.zeros(len(X_tr), dtype=int), np.ones(len(X_te), dtype=int)])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")),
    ])
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=8, min_samples_leaf=5,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )
    auc_lr = float(cross_val_score(lr, X, y, cv=cv, scoring="roc_auc").mean())
    auc_rf = float(cross_val_score(rf, X, y, cv=cv, scoring="roc_auc").mean())
    return auc_lr, auc_rf


def plot_shift_kde(
    ax: plt.Axes,
    groups: list[tuple[str, np.ndarray, str, bool]],
    xlabel: str,
    title: str,
    show_legend: bool = True,
    legend_loc: str = "upper right",
) -> None:
    """
    Plot smooth 1D KDE curves comparing distribution shift across splits:
      - groups: list of (label, 1D_values, hex_color, fill_under_curve)
      - Reproduces the clean shaded-reference + unshaded-comparison density layout.
    """
    cleaned = []
    for label, vals, color, fill in groups:
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) >= 2 and np.std(arr) > 1e-8:
            cleaned.append((label, arr, color, fill))

    if not cleaned:
        ax.axis("off")
        return

    # Shared evaluation grid with 12% padding on both tails so curves decay smoothly to 0
    all_vals = np.concatenate([arr for _, arr, _, _ in cleaned])
    x_min, x_max = float(np.min(all_vals)), float(np.max(all_vals))
    pad = 0.12 * (x_max - x_min) if x_max > x_min else 1.0
    x_grid = np.linspace(x_min - pad, x_max + pad, 400)

    max_density = 0.0
    for label, arr, color, fill in cleaned:
        kde = gaussian_kde(arr)
        y_grid = kde(x_grid)
        max_density = max(max_density, float(np.max(y_grid)))

        # Smooth density outline
        ax.plot(x_grid, y_grid, color=color, linewidth=2.2, alpha=0.75, label=label)
        # Light translucent fill only for the baseline training distribution
        if fill:
            ax.fill_between(x_grid, 0.0, y_grid, color=color, alpha=0.18)

    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.set_ylim(0.0, max_density * 1.12)
    ax.set_yticks([])  # Match clean density axis without numeric y-tick clutter
    ax.set_ylabel("Density", fontsize=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(title, fontsize=11, pad=8)

    if show_legend:
        ax.legend(loc=legend_loc, frameon=True, framealpha=0.9, fontsize=8.5)


def main() -> None:
    df, channels = load_phenology_dataset(
        STUDY_DIR / "curated_for_modeling.csv",
        embedding_prefix=None,
        alignment_refs=ALIGNMENT_REFS,
        strict_alignment=False,
        doy_iqr_multiplier=4.0,
        doy_iqr_ref_years=None,
    )
    df["Split"] = np.where(df["Year"].isin(TEST_YEARS), "Test (2024-25)", "Train (2017-23)")
    tr_mask = df["Year"].isin(TRAIN_YEARS).values
    te_mask = df["Year"].isin(TEST_YEARS).values
    te24_mask = (df["Year"].values == 2024)
    te25_mask = (df["Year"].values == 2025)

    # ------------------------------------------------------------------
    # 1. TARGET (DOY) SHIFT & OUTLIERS
    # ------------------------------------------------------------------
    print("\n================ 1. TARGET (DOY) SUMMARY BY YEAR ================")
    yr_stats = df.groupby("Year")["DOY"].agg(
        N="count",
        Mean="mean",
        Median="median",
        Std="std",
        P05=lambda s: np.percentile(s, 5),
        P95=lambda s: np.percentile(s, 95),
        Min="min",
        Max="max",
        Outliers_lt90_gt175=lambda s: int(((s < 90) | (s > 175)).sum()),
    )
    print(yr_stats.round(2).to_string())

    y_tr, y_te = df.loc[tr_mask, "DOY"].values, df.loc[te_mask, "DOY"].values
    ks_y = ks_2samp(y_tr, y_te)
    print(
        f"\nTrain DOY: mean={y_tr.mean():.2f}, std={y_tr.std():.2f} | "
        f"Test DOY: mean={y_te.mean():.2f}, std={y_te.std():.2f}"
    )
    print(
        f"Target Shift -> Delta Mean: {y_te.mean() - y_tr.mean():+.2f} days | "
        f"Cohen's d: {cohens_d(y_tr, y_te):+.2f} | KS stat: {ks_y.statistic:.3f} (p={ks_y.pvalue:.2e})"
    )
    print(f"Note: To get Global R2 > 0 on Test, Pooled RMSE must be < {y_te.std():.2f} days.")

    outliers = df[(df["DOY"] < 90) | (df["DOY"] > 175)][["Year", "Latitude", "Longitude", "DOY"]]
    if not outliers.empty:
        print(f"\nExtreme DOY outliers (<90 or >175): {len(outliers)} rows")
        print(outliers.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. SPATIAL / STATION SHIFT
    # ------------------------------------------------------------------
    print("\n================ 2. SPATIAL / STATION SHIFT ================")
    st_all = get_station_ids(df)
    st_tr, st_te = set(st_all[tr_mask]), set(st_all[te_mask])
    unseen_st = st_te - st_tr
    unseen_rows = int(np.isin(st_all[te_mask], list(unseen_st)).sum())
    print(
        f"Unique stations -> Train: {len(st_tr)} | Test: {len(st_te)} | "
        f"Overlap: {len(st_tr & st_te)} | Unseen in Test: {len(unseen_st)} ({unseen_rows}/{te_mask.sum()} test rows)"
    )
    for col in ["Latitude", "Longitude"]:
        a, b = df.loc[tr_mask, col].values, df.loc[te_mask, col].values
        ks = ks_2samp(a, b)
        print(f"  {col:10s}: Train={a.mean():.3f} | Test={b.mean():.3f} | KS={ks.statistic:.3f} (p={ks.pvalue:.2e})")

    # ------------------------------------------------------------------
    # 3. KEY COVARIATE SHIFT (WEATHER & NDVI) + CONCEPT SHIFT
    # ------------------------------------------------------------------
    print("\n================ 3. WEATHER/NDVI COVARIATE & CONCEPT SHIFT ================")
    check_cols = [
        c for c in ["AGDD_doy_90", "AGDD_doy_112", "AGDD_doy_126", "AGDD_doy_140",
                    "NDVI_doy_90", "NDVI_doy_120", "NDVI_doy_140"]
        if c in df.columns
    ]
    for col in check_cols:
        a, b = df.loc[tr_mask, col].values, df.loc[te_mask, col].values
        ks = ks_2samp(a, b)
        pct_above_tr95 = 100.0 * np.mean(b > np.percentile(a, 95))
        pct_below_tr05 = 100.0 * np.mean(b < np.percentile(a, 5))
        print(
            f"  {col:13s}: Tr={a.mean():7.1f} | Te={b.mean():7.1f} | d={cohens_d(a, b):+5.2f} | "
            f"KS={ks.statistic:.3f} | Test outside Tr [P5,P95]: <P5={pct_below_tr05:4.1f}%, >P95={pct_above_tr95:4.1f}%"
        )

    if "AGDD_doy_126" in df.columns:
        print("\nConcept shift check — Linear relationship DOY ~ AGDD_doy_126:")
        for label, mask in [
            ("Train (2017-23)", tr_mask),
            ("Test  (2024)   ", te24_mask),
            ("Test  (2025)   ", te25_mask),
        ]:
            x, y = df.loc[mask, "AGDD_doy_126"].values, df.loc[mask, "DOY"].values
            valid = (y >= 90) & (y <= 175)
            slope, intercept = np.polyfit(x[valid], y[valid], 1)
            r = np.corrcoef(x[valid], y[valid])[0, 1]
            print(f"  {label}: slope={slope:+.4f} d/GDD | intercept={intercept:.2f} | r={r:+.3f} (excl. extreme DOY)")

    # ------------------------------------------------------------------
    # 4. ADVERSARIAL VALIDATION (MULTIVARIATE SHIFT ACROSS FEATURE BLOCKS)
    # ------------------------------------------------------------------
    print("\n================ 4. ADVERSARIAL VALIDATION (ROC-AUC: Train vs Test) ================")
    print("  (0.50 = no shift | 0.65-0.80 = moderate shift | >0.85 = strong shift)")

    blocks = {
        "Spatial (Lat/Lon)": ["Latitude", "Longitude"],
        "AGDD (365d)": channels["agdd"],
        "GDD (365d)": channels["gdd"],
        "NDVI (365d)": channels["ndvi"],
    }
    for name, cols in blocks.items():
        auc_lr, auc_rf = adversarial_auc(df.loc[tr_mask, cols].values, df.loc[te_mask, cols].values)
        print(f"  {name:20s} -> LogReg AUC: {auc_lr:.3f} | RF AUC: {auc_rf:.3f}")

    # Store 1st Principal Component (PC1) of each FM embedding for 1D KDE shift plots
    fm_pc1_plots = []
    for prefix, fname in FM_SPECS:
        fpath = STUDY_DIR / fname
        if not fpath.exists():
            continue
        df_fm, ch_fm = load_phenology_dataset(
            fpath,
            embedding_prefix=prefix,
            alignment_refs=ALIGNMENT_REFS,
            strict_alignment=False,
            doy_iqr_multiplier=4.0,
            doy_iqr_ref_years=None,
        )
        tr_fm = df_fm["Year"].isin(TRAIN_YEARS).values
        te_fm = df_fm["Year"].isin(TEST_YEARS).values
        X_emb = df_fm[ch_fm["embedding"]].values
        auc_lr, auc_rf = adversarial_auc(X_emb[tr_fm], X_emb[te_fm])
        print(f"  FM: {prefix.upper():16s} -> LogReg AUC: {auc_lr:.3f} | RF AUC: {auc_rf:.3f}")

        # Fit PCA on standardized embeddings and keep PC1 + explained variance %
        pca = PCA(n_components=1, random_state=42)
        pc1 = pca.fit_transform(StandardScaler().fit_transform(X_emb))[:, 0]
        var_pct = float(pca.explained_variance_ratio_[0] * 100.0)
        fm_pc1_plots.append((prefix.upper(), pc1, var_pct, df_fm["Year"].values))

    # ------------------------------------------------------------------
    # 5. DIAGNOSTIC KDE DENSITY FIGURE (TRAIN VS 2024 VS 2025)
    # ------------------------------------------------------------------
    n_fm = len(fm_pc1_plots)
    ncols = max(2, n_fm)
    fig, axes = plt.subplots(2, ncols, figsize=(5.2 * ncols, 8.2))

    # Color palette matching reference style: shaded blue baseline + red & green test curves
    c_train = "#4A55D2"  # Blue (shaded)
    c_2024 = "#D95F5F"   # Red (line only)
    c_2025 = "#5EA368"   # Green (line only)

    # Top-left: Target Heading DOY density shift
    plot_shift_kde(
        ax=axes[0, 0],
        groups=[
            ("Train 2017–23 (Blue)", df.loc[tr_mask, "DOY"].values, c_train, True),
            ("Test 2024 (Red)", df.loc[te24_mask, "DOY"].values, c_2024, False),
            ("Test 2025 (Green)", df.loc[te25_mask, "DOY"].values, c_2025, False),
        ],
        xlabel="Heading DOY (BBCH 51)",
        title="Target DOY Distribution Shift",
        show_legend=True,
    )

    # Top-second: Key thermal covariate (AGDD at DOY 126) density shift
    cov_col = "AGDD_doy_126" if "AGDD_doy_126" in df.columns else (check_cols[0] if check_cols else None)
    if cov_col is not None:
        plot_shift_kde(
            ax=axes[0, 1],
            groups=[
                ("Train 2017–23 (Blue)", df.loc[tr_mask, cov_col].values, c_train, True),
                ("Test 2024 (Red)", df.loc[te24_mask, cov_col].values, c_2024, False),
                ("Test 2025 (Green)", df.loc[te25_mask, cov_col].values, c_2025, False),
            ],
            xlabel=f"{cov_col} (°C·d)",
            title=f"Covariate Shift: {cov_col}",
            show_legend=True,
        )
    else:
        axes[0, 1].axis("off")

    for j in range(2, ncols):
        axes[0, j].axis("off")

    # Bottom row: 1D PC1 density shift for each Foundation Model's embeddings
    for j in range(ncols):
        if j < n_fm:
            name, pc1, var_pct, yrs = fm_pc1_plots[j]
            plot_shift_kde(
                ax=axes[1, j],
                groups=[
                    ("Train 2017–23 (Blue)", pc1[np.isin(yrs, TRAIN_YEARS)], c_train, True),
                    ("Test 2024 (Red)", pc1[yrs == 2024], c_2024, False),
                    ("Test 2025 (Green)", pc1[yrs == 2025], c_2025, False),
                ],
                xlabel=f"PC1 ({var_pct:.1f}% variance)",
                title=f"{name} Embedding Shift (PC1)",
                show_legend=(j == 0),
                legend_loc="upper left" if j == 0 else "upper right"
            )
        else:
            axes[1, j].axis("off")

    out_path = Path("results/distribution_shift_diagnostics.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved diagnostic KDE plot to: {out_path.resolve()}")


if __name__ == "__main__":
    main()