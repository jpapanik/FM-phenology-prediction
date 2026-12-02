"""Head-to-head comparison of Unreduced vs. PCA-Reduced results (RF vs. XGBoost)."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FM_SOURCES: List[Tuple[str, str, List[str], str]] = [
    ("TESSERA", "+ TESSERA", ["TESSERA"], "#2563EB"),
    ("ALPHAEARTH", "+ AlphaEarth", ["ALPHAEARTH"], "#16A34A"),
    ("PRESTO", "+ PRESTO", ["PRESTO"], "#D97706"),
    ("OLMO", "+ OlmoEarth", ["OLMO", "OLMOEARTH"], "#9333EA"),
]

MODALITIES: List[Tuple[str, str, Optional[str]]] = [
    ("FM Only", "M1", None),
    ("Spatial", "M2", "B1"),
    ("GDD", "M3", "B2"),
    ("AGDD", "M4", "B3"),
    ("NDVI", "M5", "B4"),
    ("All", "M6", "B5"),
]

ALGOS: List[Tuple[str, str]] = [
    ("rf", "Random Forest"),
    ("xgboost", "XGBoost"),
]


def discover_dataset_dir(results_root: Path, cv_prefix: str = "NESTED_LOYOCV") -> Path:
    """Locate the dataset folder containing NESTED_LOYOCV_* subdirectories."""
    if any(results_root.glob(f"{cv_prefix}_*")):
        return results_root
    candidates = sorted({p.parent for p in results_root.rglob(f"{cv_prefix}_*") if p.is_dir()})
    if not candidates:
        raise FileNotFoundError(f"No '{cv_prefix}_*' directories found under {results_root.resolve()}")
    return candidates[0]


def _pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _pooled_from_folds(df_f: Optional[pd.DataFrame], key: str) -> Tuple[float, float]:
    if df_f is None or "N_Samples" not in df_f.columns:
        return np.nan, np.nan
    mae_col = f"{key}_MAE" if f"{key}_MAE" in df_f.columns else None
    rmse_col = f"{key}_RMSE" if f"{key}_RMSE" in df_f.columns else None
    if mae_col is None:
        m = [c for c in df_f.columns if c.startswith(f"{key}_") and c.endswith("_MAE")]
        mae_col = m[0] if m else None
    if rmse_col is None:
        m = [c for c in df_f.columns if c.startswith(f"{key}_") and c.endswith("_RMSE")]
        rmse_col = m[0] if m else None
    if mae_col is None or rmse_col is None:
        return np.nan, np.nan

    n = df_f["N_Samples"].to_numpy(dtype=float)
    valid = np.isfinite(n) & (n > 0)
    if not valid.any():
        return np.nan, np.nan
    mae = float(np.sum(n[valid] * df_f[mae_col].to_numpy(dtype=float)[valid]) / np.sum(n[valid]))
    rmse = float(
        np.sqrt(np.sum(n[valid] * (df_f[rmse_col].to_numpy(dtype=float)[valid] ** 2)) / np.sum(n[valid]))
    )
    return mae, rmse


def _read_run_metrics(run_dir: Path) -> Dict[str, Dict[str, float]]:
    """Return {Model_Key: {MAE, RMSE, Global_R2, Spatial_R2, Temporal_R2}} for one run folder."""
    if not run_dir.exists():
        return {}
    decomp_files = sorted(run_dir.glob("r2_decomposition_*.csv"))
    if not decomp_files:
        return {}

    df_d = pd.read_csv(decomp_files[0], sep=";")
    fold_files = sorted(run_dir.glob("fold_summary_*.csv"))
    df_f = pd.read_csv(fold_files[0], sep=";") if fold_files else None

    col_key = _pick_col(df_d, ["Model_Key", "Key"])
    col_gr2 = _pick_col(df_d, ["Global_Pooled_R2", "Global_R2"])
    col_sr2 = _pick_col(df_d, ["Spatial_Station_Mean_R2", "Spatial_R2"])
    col_tr2 = _pick_col(df_d, ["Temporal_Anomaly_R2", "Temporal_R2"])
    col_mae = _pick_col(df_d, ["Pooled_MAE", "MAE"])
    col_rmse = _pick_col(df_d, ["Pooled_RMSE", "RMSE"])
    if col_key is None or col_gr2 is None:
        return {}

    out: Dict[str, Dict[str, float]] = {}
    for _, r in df_d.iterrows():
        key = str(r[col_key]).strip()
        mae = float(r[col_mae]) if (col_mae and pd.notna(r[col_mae])) else np.nan
        rmse = float(r[col_rmse]) if (col_rmse and pd.notna(r[col_rmse])) else np.nan
        if np.isnan(mae) or np.isnan(rmse):
            f_mae, f_rmse = _pooled_from_folds(df_f, key)
            if np.isnan(mae):
                mae = f_mae
            if np.isnan(rmse):
                rmse = f_rmse

        out[key] = {
            "MAE": mae,
            "RMSE": rmse,
            "Global_R2": float(r[col_gr2]) if pd.notna(r[col_gr2]) else np.nan,
            "Spatial_R2": float(r[col_sr2]) if (col_sr2 and pd.notna(r[col_sr2])) else np.nan,
            "Temporal_R2": float(r[col_tr2]) if (col_tr2 and pd.notna(r[col_tr2])) else np.nan,
        }
    return out


def load_paired_data(
    dataset_dir: Path, cv_prefix: str = "NESTED_LOYOCV"
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str, str], Dict[str, float]]]:
    """Load paired Unreduced vs. PCA metrics for all FMs plus Baseline reference rows."""
    # Baseline references: (algo_id, feat_mode, B_key) -> metrics
    baselines: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    base_dir = dataset_dir / f"{cv_prefix}_BASELINES"
    for algo_id, _ in ALGOS:
        for feat_mode in ("unreduced", "domain_reduced"):
            m_dict = _read_run_metrics(base_dir / f"{algo_id}_{feat_mode}")
            for b_key, vals in m_dict.items():
                baselines[(algo_id, feat_mode, b_key)] = vals

    # Paired FM rows
    rows = []
    for src_id, src_label, aliases, _ in FM_SOURCES:
        src_dir = None
        for alias in aliases:
            cand = dataset_dir / f"{cv_prefix}_{alias}"
            if cand.exists():
                src_dir = cand
                break

        for algo_id, algo_label in ALGOS:
            unred = _read_run_metrics(src_dir / f"{algo_id}_unreduced") if src_dir else {}
            pca = _read_run_metrics(src_dir / f"{algo_id}_pca_reduced") if src_dir else {}

            for mod_name, m_key, b_key in MODALITIES:
                u = unred.get(m_key, {})
                p = pca.get(m_key, {})
                b_u = baselines.get((algo_id, "unreduced", b_key), {}) if b_key else {}
                b_d = baselines.get((algo_id, "domain_reduced", b_key), {}) if b_key else {}

                u_mae, p_mae = u.get("MAE", np.nan), p.get("MAE", np.nan)
                u_rmse, p_rmse = u.get("RMSE", np.nan), p.get("RMSE", np.nan)
                u_r2, p_r2 = u.get("Global_R2", np.nan), p.get("Global_R2", np.nan)
                u_sr2, p_sr2 = u.get("Spatial_R2", np.nan), p.get("Spatial_R2", np.nan)
                u_tr2, p_tr2 = u.get("Temporal_R2", np.nan), p.get("Temporal_R2", np.nan)

                rows.append(
                    {
                        "Algo": algo_id,
                        "Algo_Label": algo_label,
                        "Source": src_id,
                        "Source_Label": src_label,
                        "Modality": mod_name,
                        "Model_Key": m_key,
                        "Base_Unred_MAE": b_u.get("MAE", np.nan),
                        "Base_Dom_MAE": b_d.get("MAE", np.nan),
                        "Unred_MAE": u_mae,
                        "PCA_MAE": p_mae,
                        "Delta_MAE": p_mae - u_mae,  # negative = PCA improved
                        "Unred_RMSE": u_rmse,
                        "PCA_RMSE": p_rmse,
                        "Delta_RMSE": p_rmse - u_rmse,
                        "Base_Unred_R2": b_u.get("Global_R2", np.nan),
                        "Base_Dom_R2": b_d.get("Global_R2", np.nan),
                        "Unred_R2": u_r2,
                        "PCA_R2": p_r2,
                        "Delta_R2": p_r2 - u_r2,  # positive = PCA improved
                        "Unred_Spatial_R2": u_sr2,
                        "PCA_Spatial_R2": p_sr2,
                        "Delta_Spatial_R2": p_sr2 - u_sr2,
                        "Unred_Temporal_R2": u_tr2,
                        "PCA_Temporal_R2": p_tr2,
                        "Delta_Temporal_R2": p_tr2 - u_tr2,
                    }
                )

    return pd.DataFrame(rows), baselines


def render_comparison_table(
    df: pd.DataFrame,
    baselines: Dict[Tuple[str, str, str], Dict[str, float]],
    metric: str,
    out_path: Path,
    cv_label: str = "Nested LOYOCV",
) -> None:
    """
    Side-by-side RF | XGBoost matrix:
      Rows 0-1: Baseline (Unreduced) and Baseline (Domain Red.) references
      Rows 2-5: 4 FMs showing `Unred -> PCA` and `(delta)` per modality.
    Green = PCA beats Unreduced; Soft Red = PCA worse than Unreduced; Bold border = best PCA cell.
    """
    is_mae = metric == "MAE"
    u_col = "Unred_MAE" if is_mae else "Unred_R2"
    p_col = "PCA_MAE" if is_mae else "PCA_R2"
    d_col = "Delta_MAE" if is_mae else "Delta_R2"
    b_metric = "MAE" if is_mae else "Global_R2"

    row_labels = [
        "Baseline (Unred)",
    ] + [lbl for _, lbl, _, _ in FM_SOURCES]
    col_labels = [f"{m}\n({mk})" for m, mk, _ in MODALITIES]

    n_rows = len(row_labels)
    n_cols = len(col_labels)

    fig, axes = plt.subplots(1, 2, figsize=(20.0, 6.2), dpi=300)
    fig.patch.set_facecolor("white")

    HEADER_BG = "#1B365D"
    REF_BG = "#F1F5F9"
    ROW_HDR_BG = "#EDF2F7"
    WIN_BG = "#DCFCE7"
    BEST_BG = "#BBF7D0"
    BEST_EDGE = "#166534"
    LOSE_BG = "#FEE2E2"
    NEUTRAL_BG = "#FFFFFF"
    GRID_EDGE = "#CBD5E1"
    NA_TEXT = "#94A3B8"

    raw_widths = [1.55] + [1.05] * n_cols
    col_widths = [w / sum(raw_widths) for w in raw_widths]
    header_h = 0.16
    row_h = (1.0 - header_h) / n_rows

    for ax, (algo_id, algo_label) in zip(axes, ALGOS):
        ax.axis("off")
        sub_a = df[df["Algo"] == algo_id]

        # Build text + state matrices
        cell_text = [["" for _ in range(n_cols)] for _ in range(n_rows)]
        cell_state = [["ref" for _ in range(n_cols)] for _ in range(n_rows)]
        pca_vals = np.full((len(FM_SOURCES), n_cols), np.nan)

        # Reference rows (0 = Baseline Unreduced)
        for r_ref, feat_mode in ((0, "unreduced"),):
            for c_i, (_, _, b_key) in enumerate(MODALITIES):
                if b_key is None:
                    cell_text[r_ref][c_i] = "\u2014"
                    continue
                val = baselines.get((algo_id, feat_mode, b_key), {}).get(b_metric, np.nan)
                if pd.isna(val):
                    cell_text[r_ref][c_i] = "N/A"
                else:
                    cell_text[r_ref][c_i] = f"{val:.2f}" if is_mae else f"{val:.3f}"

        # FM rows (2..5)
        for f_i, (src_id, _, _, _) in enumerate(FM_SOURCES):
            r_i = f_i + 1
            for c_i, (mod_name, _, _) in enumerate(MODALITIES):
                row = sub_a[(sub_a["Source"] == src_id) & (sub_a["Modality"] == mod_name)]
                if row.empty:
                    cell_text[r_i][c_i] = "N/A"
                    cell_state[r_i][c_i] = "na"
                    continue
                r0 = row.iloc[0]
                u_val, p_val, d_val = r0[u_col], r0[p_col], r0[d_col]
                pca_vals[f_i, c_i] = p_val

                if pd.isna(u_val) and pd.isna(p_val):
                    cell_text[r_i][c_i] = "N/A"
                    cell_state[r_i][c_i] = "na"
                elif pd.isna(u_val):
                    fmt = f"{p_val:.2f}" if is_mae else f"{p_val:.3f}"
                    cell_text[r_i][c_i] = f"N/A \u2192 {fmt}"
                    cell_state[r_i][c_i] = "neutral"
                elif pd.isna(p_val):
                    fmt = f"{u_val:.2f}" if is_mae else f"{u_val:.3f}"
                    cell_text[r_i][c_i] = f"{fmt} \u2192 N/A"
                    cell_state[r_i][c_i] = "neutral"
                else:
                    if is_mae:
                        cell_text[r_i][c_i] = f"{u_val:.2f} \u2192 {p_val:.2f}\n({d_val:+.2f})"
                        improved = d_val < -1e-9
                        worsened = d_val > 1e-9
                    else:
                        cell_text[r_i][c_i] = f"{u_val:.3f} \u2192 {p_val:.3f}\n({d_val:+.3f})"
                        improved = d_val > 1e-9
                        worsened = d_val < -1e-9
                    cell_state[r_i][c_i] = "win" if improved else ("lose" if worsened else "neutral")

        # Best overall PCA cell in this algorithm panel
        best_rc = None
        if np.isfinite(pca_vals).any():
            flat = int(np.nanargmin(pca_vals) if is_mae else np.nanargmax(pca_vals))
            best_rc = (flat // n_cols + 1, flat % n_cols)

        # Panel win summary in subtitle
        valid_d = sub_a[d_col].dropna()
        if not valid_d.empty:
            n_wins = int((valid_d < -1e-9).sum() if is_mae else (valid_d > 1e-9).sum())
            mean_d = float(valid_d.mean())
            d_str = f"{mean_d:+.2f} d" if is_mae else f"{mean_d:+.3f}"
            panel_title = f"{algo_label}  |  PCA improves {n_wins}/{len(valid_d)} cells (mean \u0394 = {d_str})"
        else:
            panel_title = algo_label
        ax.set_title(panel_title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)

        table_data = [[row_labels[r]] + cell_text[r] for r in range(n_rows)]
        headers = ["Source"] + col_labels

        tbl = ax.table(
            cellText=table_data,
            colLabels=headers,
            colWidths=col_widths,
            cellLoc="center",
            loc="center",
            bbox=[0.0, 0.0, 1.0, 1.0],
        )
        tbl.auto_set_font_size(False)
        fs = 8.6

        for (r_idx, c_idx), cell in tbl.get_celld().items():
            cell.set_edgecolor(GRID_EDGE)
            cell.set_linewidth(0.8)

            if r_idx == 0:
                cell.set_height(header_h)
                cell.set_facecolor(HEADER_BG)
                cell.set_text_props(color="white", fontweight="bold", fontsize=9.0)
                continue

            data_r = r_idx - 1
            cell.set_height(row_h)

            if c_idx == 0:
                cell.set_facecolor("#E2E8F0" if data_r < 1 else ROW_HDR_BG)
                cell.set_text_props(color="#0F172A", fontweight="bold", fontsize=8.8, ha="left")
                cell.PAD = 0.05
                continue

            data_c = c_idx - 1
            st = cell_state[data_r][data_c]
            txt = cell_text[data_r][data_c]

            if best_rc == (data_r, data_c):
                cell.set_facecolor(BEST_BG)
                cell.set_edgecolor(BEST_EDGE)
                cell.set_linewidth(2.4)
                cell.set_zorder(10)
                cell.set_text_props(color="#14532D", fontweight="bold", fontsize=fs)
            elif st == "ref":
                cell.set_facecolor(REF_BG)
                color = NA_TEXT if txt in ("N/A", "\u2014") else "#334155"
                cell.set_text_props(color=color, fontweight="semibold", fontsize=fs)
            elif st == "win":
                cell.set_facecolor(WIN_BG)
                cell.set_text_props(color="#14532D", fontweight="semibold", fontsize=fs)
            elif st == "lose":
                cell.set_facecolor(LOSE_BG)
                cell.set_text_props(color="#7F1D1D", fontsize=fs)
            else:
                cell.set_facecolor(NEUTRAL_BG)
                color = NA_TEXT if txt in ("N/A", "\u2014") else "#1E293B"
                cell.set_text_props(color=color, fontsize=fs)

    m_label = "Pooled MAE (days, \u2193 lower is better)" if is_mae else "Global Pooled R\u00b2 (\u2191 higher is better)"
    fig.suptitle(
        f"{cv_label}: Unreduced \u2192 PCA-Reduced Comparison (24-d)\u2014 {m_label}",
        fontsize=14.0,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.text(
        0.5,
        0.02,
        (
            "FM cells show: Unreduced \u2192 PCA (\u0394 = PCA \u2212 Unreduced). "
            "Green = PCA improves over Unreduced; Red = PCA worsens; bold border = best PCA cell per model. "
            "Top row shows standalone Baseline (Unreduced) references."
        ),
        ha="center",
        va="bottom",
        fontsize=9.0,
        color="#475569",
        style="italic",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.11, wspace=0.05)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_delta_figure(df: pd.DataFrame, out_path: Path, cv_label: str = "Nested LOYOCV") -> None:
    """2x2 grouped bar chart of Delta MAE (top) and Delta R^2 (bottom) for RF (left) vs XGBoost (right)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.6), dpi=300, sharex=True)
    fig.patch.set_facecolor("white")

    mod_names = [m for m, _, _ in MODALITIES]
    mod_xticks = [f"{m}\n({mk})" for m, mk, _ in MODALITIES]
    x = np.arange(len(mod_names))
    n_fm = len(FM_SOURCES)
    width = 0.19

    row_specs = [
        ("Delta_MAE", "\u0394 MAE = PCA \u2212 Unreduced (days)\n(\u2193 negative = PCA improves)", True),
        ("Delta_R2", "\u0394 Global R\u00b2 = PCA \u2212 Unreduced\n(\u2191 positive = PCA improves)", False),
    ]

    for row_i, (col, ylabel, neg_is_good) in enumerate(row_specs):
        # Shared y-limits across RF and XGBoost in each metric row for fair visual comparison
        all_vals = df[col].dropna().to_numpy(dtype=float)
        if all_vals.size > 0:
            max_abs = float(np.max(np.abs(all_vals)))
            pad = max(0.05, max_abs * 1.18)
            ylim = (-pad, pad)
        else:
            ylim = (-1.0, 1.0)

        for col_i, (algo_id, algo_label) in enumerate(ALGOS):
            ax = axes[row_i, col_i]
            sub_a = df[df["Algo"] == algo_id]

            # Light green tint on the "PCA improves" half
            if neg_is_good:
                ax.axhspan(ylim[0], 0, color="#DCFCE7", alpha=0.35, zorder=0)
            else:
                ax.axhspan(0, ylim[1], color="#DCFCE7", alpha=0.35, zorder=0)

            ax.axhline(0.0, color="#334155", linewidth=1.1, zorder=2)
            ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=1)

            for f_i, (src_id, src_label, _, color) in enumerate(FM_SOURCES):
                offset = (f_i - (n_fm - 1) / 2.0) * width
                vals = []
                for mod in mod_names:
                    m_row = sub_a[(sub_a["Source"] == src_id) & (sub_a["Modality"] == mod)]
                    vals.append(float(m_row[col].iloc[0]) if not m_row.empty else np.nan)
                ax.bar(
                    x + offset,
                    vals,
                    width=width * 0.92,
                    label=src_label.replace("+ ", ""),
                    color=color,
                    edgecolor="#1E293B",
                    linewidth=0.5,
                    zorder=3,
                )

            ax.set_ylim(ylim)
            if row_i == 0:
                ax.set_title(algo_label, fontsize=12.5, fontweight="bold", color="#0F172A", pad=8)
            if col_i == 0:
                ax.set_ylabel(ylabel, fontsize=10.0, fontweight="bold", color="#1E293B")
            if row_i == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(mod_xticks, fontsize=9.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=10.0,
    )
    fig.suptitle(
        f"{cv_label}: Effect of PCA (24-d) Reduction vs. Unreduced Features (\u0394 = PCA \u2212 Unreduced)",
        fontsize=14.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_summary(df: pd.DataFrame, cv_label: str = "Nested LOYOCV") -> None:
    print(f"\n=== PCA vs. UNREDUCED SUMMARY ({cv_label.upper()}) ===")
    for algo_id, algo_label in ALGOS:
        sub = df[df["Algo"] == algo_id].dropna(subset=["Delta_MAE", "Delta_R2"])
        if sub.empty:
            print(f"{algo_label}: no paired runs found yet.")
            continue
        mae_wins = int((sub["Delta_MAE"] < 0).sum())
        r2_wins = int((sub["Delta_R2"] > 0).sum())
        print(
            f"{algo_label:13s} | Paired cells: {len(sub):2d} | "
            f"MAE improved: {mae_wins:2d}/{len(sub)} (mean \u0394={sub['Delta_MAE'].mean():+.3f} d) | "
            f"R\u00b2 improved: {r2_wins:2d}/{len(sub)} (mean \u0394={sub['Delta_R2'].mean():+.3f})"
        )

    print("\n=== MEAN DELTA BY MODALITY (AVERAGED ACROSS ALL 4 FMs) ===")
    mod_grp = (
        df.dropna(subset=["Delta_MAE", "Delta_R2"])
        .groupby(["Algo", "Modality"], sort=False)[
            ["Unred_MAE", "PCA_MAE", "Delta_MAE", "Unred_R2", "PCA_R2", "Delta_R2"]
        ]
        .mean()
        .reset_index()
    )
    print(mod_grp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n=== TOP 10 BIGGEST PCA GAINS (BY \u0394 MAE) ===")
    cols = ["Algo", "Source", "Modality", "Unred_MAE", "PCA_MAE", "Delta_MAE", "Unred_R2", "PCA_R2", "Delta_R2"]
    print(
        df.dropna(subset=["Delta_MAE"])
        .nsmallest(10, "Delta_MAE")[cols]
        .to_string(index=False, float_format=lambda v: f"{v:.3f}")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Nested LOYOCV Unreduced vs. PCA (24-d) results.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/unreduced_vs_pca"))
    parser.add_argument("--cv-prefix", type=str, default="NESTED_LOYOCV")
    args = parser.parse_args()

    dataset_dir = discover_dataset_dir(args.results_dir, cv_prefix=args.cv_prefix)
    print(f"Scanning: {dataset_dir.resolve()}")

    df, baselines = load_paired_data(dataset_dir, cv_prefix=args.cv_prefix)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cv_label = args.cv_prefix.replace("_", " ").title().replace("Loyocv", "LOYOCV")

    df.to_csv(args.out_dir / "unreduced_vs_pca_comparison.csv", index=False)
    render_comparison_table(df, baselines, "MAE", args.out_dir / "table_unreduced_vs_pca_mae.png", cv_label=cv_label)
    render_comparison_table(df, baselines, "Global_R2", args.out_dir / "table_unreduced_vs_pca_r2.png", cv_label=cv_label)
    render_delta_figure(df, args.out_dir / "fig_unreduced_vs_pca_delta.png", cv_label=cv_label)
    print_summary(df, cv_label=cv_label)
    print(f"\nSaved outputs to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()