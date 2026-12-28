"""Generate styled Table 2 images: Best Ablation (B1-B5 / M1-M6) across the 2x2 Feature-Mode Matrix."""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
import re

from src.evaluation.null_baseline import DEFAULT_DATA_ROOT, compute_mean_baseline

# 1. CONFIG — Wired to results/<dataset>/<CV>_<SOURCE>/<model>_<feat_mode>/
DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_DATASET = "germany_barw_bbch51_2017-01-01_2025-12-31"
IMAGE_EXT = "png"
DPI = 300

MODELS = [
    ("rf", "Random Forest"),
    ("xgboost", "XGBoost"),
]

# (folder_suffix, display_label, candidate_keys)
BASELINE_KEYS = ["B1", "B2", "B3", "B4", "B5"]
FM_KEYS = ["M1", "M2", "M3", "M4", "M5", "M6"]

KEY_SHORT_LABEL = {
    "B1": "B1: Spatial",
    "B2": "B2: GDD",
    "B3": "B3: AGDD",
    "B4": "B4: NDVI",
    "B5": "B5: All",
    "M1": "M1: FM Only",
    "M2": "M2: +Spatial",
    "M3": "M3: +GDD",
    "M4": "M4: +AGDD",
    "M5": "M5: +NDVI",
    "M6": "M6: +All",
}

ROW_SPECS = [
    ("BASELINES",  "Best Baseline", BASELINE_KEYS),
    ("TESSERA",    "+ TESSERA",     FM_KEYS),
    ("ALPHAEARTH", "+ AlphaEarth",  FM_KEYS),
    ("PRESTO",     "+ PRESTO",      FM_KEYS),
    ("OLMO",       "+ OlmoEarth",   FM_KEYS),
]

# 2x2 factorial feature modes: (mode_key, subheader, short_tag, matched_baseline_mode)
COL_SPECS = [
    ("unreduced",     "Raw FM", "Raw+Unred", "unreduced"),
    ("pca_unreduced", "PCA FM", "PCA+Unred", "unreduced"),
    ("reduced",       "Raw FM", "Raw+Red",   "reduced"),
    ("pca_reduced",   "PCA FM", "PCA+Red",   "reduced"),
]

METRIC_SPECS = [
    {
        "key": "mae",
        "col": "Pooled_MAE",
        "fallback_cols": ["MAE"],
        "title_suffix": "Pooled MAE (days, \u2193 lower is better)",
        "higher_is_better": False,
        "fmt": "{:.2f} d",
        "delta_fmt": "{:+.2f} d",
    },
    {
        "key": "r2",
        "col": "Global_Pooled_R2",
        "fallback_cols": ["Global_R2", "R2"],
        "title_suffix": "Global Pooled R\u00b2 (\u2191 higher is better)",
        "higher_is_better": True,
        "fmt": "{:.3f}",
        "delta_fmt": "{:+.3f}",
    },
]

# Styling palette matching Table 1 & Table 3
C_NAVY = "#1b365d"
C_SUBHDR = "#2c4d75"
C_BASE_BG = "#eef2f7"
C_ROW_ALT = "#f8fafc"
C_WHITE = "#ffffff"
C_GREEN_BG = "#dcfce7"
C_GREEN_TX = "#14532d"
C_RED_BG = "#fee2e2"
C_RED_TX = "#7f1d1d"
C_BORDER = "#cbd5e1"
C_BEST_EDGE = "#0f172a"
C_TEXT = "#0f172a"
C_TEXT_MUTED = "#475569"


# 2. DATA LOADING — Find best ablation key per (Source, Feature Mode)
def find_r2_decomp_csv(
    results_root: Path,
    cv_prefix: str,
    folder_suffix: str,
    model: str,
    feat_mode: str,
) -> Optional[Path]:
    """Locate r2_decomposition_*.csv inside <results_root>/<CV>_<SOURCE>/<model>_<feat_mode>/."""
    candidates = [folder_suffix]
    if folder_suffix == "OLMO":
        candidates.append("OLMOEARTH")

    for suffix in candidates:
        run_dir = results_root / f"{cv_prefix}_{suffix}" / f"{model}_{feat_mode}"
        if run_dir.is_dir():
            matches = sorted(run_dir.glob("r2_decomposition_*.csv"))
            if matches:
                return matches[0]
    return None


def read_best_ablation(
    csv_path: Optional[Path],
    candidate_keys: List[str],
    metric_spec: dict,
) -> Tuple[Optional[float], Optional[str]]:
    """Return (best_value, winning_key) across candidate_keys from one r2_decomposition CSV."""
    if csv_path is None or not csv_path.exists():
        return None, None

    df = pd.read_csv(csv_path, sep=";")
    key_col = "Model_Key" if "Model_Key" in df.columns else ("Key" if "Key" in df.columns else None)
    if key_col is None:
        return None, None

    metric_col = None
    for col_name in [metric_spec["col"], *metric_spec.get("fallback_cols", [])]:
        if col_name in df.columns:
            metric_col = col_name
            break
    if metric_col is None:
        return None, None

    df["_key_clean"] = df[key_col].astype(str).str.strip()
    higher_is_better = bool(metric_spec["higher_is_better"])

    best_val: Optional[float] = None
    best_key: Optional[str] = None

    for k in candidate_keys:
        sub = df.loc[df["_key_clean"] == k, metric_col]
        if sub.empty:
            continue
        val = float(sub.iloc[0])
        if math.isnan(val):
            continue
        if best_val is None:
            best_val, best_key = val, k
        elif (val > best_val) if higher_is_better else (val < best_val):
            best_val, best_key = val, k

    return best_val, best_key


def load_panel_data(
    results_root: Path,
    cv_prefix: str,
    model: str,
    metric_spec: dict,
) -> Dict[str, Dict[str, Tuple[Optional[float], Optional[str]]]]:
    """Return panel_data[folder_suffix][feat_mode] = (best_val, best_key)."""
    panel: Dict[str, Dict[str, Tuple[Optional[float], Optional[str]]]] = {}

    for folder_suffix, _, candidate_keys in ROW_SPECS:
        panel[folder_suffix] = {}
        for mode_key, _, _, base_mode in COL_SPECS:
            target_mode = base_mode if folder_suffix == "BASELINES" else mode_key
            csv_path = find_r2_decomp_csv(results_root, cv_prefix, folder_suffix, model, target_mode)
            panel[folder_suffix][mode_key] = read_best_ablation(csv_path, candidate_keys, metric_spec)

    return panel


def is_improved(val: float, ref: float, higher_is_better: bool) -> bool:
    return (val > ref) if higher_is_better else (val < ref)


# 3. RENDERING — Two-panel 2x2 matrix matching Table 1 visual language
def draw_panel_table(
    ax: plt.Axes,
    model_label: str,
    panel_data: Dict[str, Dict[str, Tuple[Optional[float], Optional[str]]]],
    metric_spec: dict,
) -> None:
    higher_is_better = bool(metric_spec["higher_is_better"])
    fmt = metric_spec["fmt"]
    delta_fmt = metric_spec["delta_fmt"]

    # Column widths: [Source/FM, Raw+Unred, PCA+Unred, Raw+Red, PCA+Red, Best Delta]
    col_widths = [1.55, 1.38, 1.38, 1.38, 1.38, 1.55]
    col_x = [0.0]
    for w in col_widths:
        col_x.append(col_x[-1] + w)
    total_w = col_x[-1]

    # Row heights (bottom-up coordinates): 5 data rows + 2 header tiers + model banner
    n_rows = len(ROW_SPECS)
    row_h = 1.25
    subhdr_h = 0.65
    grphdr_h = 0.65
    banner_h = 0.72
    total_h = n_rows * row_h + subhdr_h + grphdr_h + banner_h

    ax.set_xlim(0, total_w)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    y_banner = total_h - banner_h
    y_grphdr = y_banner - grphdr_h
    y_subhdr = y_grphdr - subhdr_h

    # --- Top Model Banner ---
    ax.add_patch(Rectangle((0, y_banner), total_w, banner_h, facecolor=C_NAVY, edgecolor=C_WHITE, lw=1.0))
    ax.text(
        total_w / 2.0, y_banner + banner_h / 2.0, model_label,
        ha="center", va="center", color=C_WHITE, fontsize=11.5, fontweight="bold",
    )

    # Group Header Row
    # Col 0 spans both header tiers ("Source / FM")
    ax.add_patch(
        Rectangle((col_x[0], y_subhdr), col_widths[0], grphdr_h + subhdr_h, facecolor=C_SUBHDR, edgecolor=C_WHITE, lw=1.0)
    )
    ax.text(
        col_x[0] + col_widths[0] / 2.0, y_subhdr + (grphdr_h + subhdr_h) / 2.0, "Source / FM",
        ha="center", va="center", color=C_WHITE, fontsize=9.5, fontweight="bold",
    )

    # Unreduced Env group (cols 1..2)
    unred_w = col_widths[1] + col_widths[2]
    ax.add_patch(Rectangle((col_x[1], y_grphdr), unred_w, grphdr_h, facecolor=C_SUBHDR, edgecolor=C_WHITE, lw=1.0))
    ax.text(
        col_x[1] + unred_w / 2.0, y_grphdr + grphdr_h / 2.0, "Unreduced Env (365d)",
        ha="center", va="center", color=C_WHITE, fontsize=9.2, fontweight="bold",
    )

    # Reduced Env group (cols 3..4)
    red_w = col_widths[3] + col_widths[4]
    ax.add_patch(Rectangle((col_x[3], y_grphdr), red_w, grphdr_h, facecolor=C_SUBHDR, edgecolor=C_WHITE, lw=1.0))
    ax.text(
        col_x[3] + red_w / 2.0, y_grphdr + grphdr_h / 2.0, "Reduced Env (12m + TSAT)",
        ha="center", va="center", color=C_WHITE, fontsize=9.2, fontweight="bold",
    )

    # Rightmost summary column spans both header tiers
    ax.add_patch(
        Rectangle((col_x[5], y_subhdr), col_widths[5], grphdr_h + subhdr_h, facecolor=C_SUBHDR, edgecolor=C_WHITE, lw=1.0)
    )
    ax.text(
        col_x[5] + col_widths[5] / 2.0, y_subhdr + (grphdr_h + subhdr_h) / 2.0, "Best \u0394 vs.\nBest Base",
        ha="center", va="center", color=C_WHITE, fontsize=9.0, fontweight="bold", linespacing=1.15,
    )

    # Subheader Row (cols 1..4)
    for j, (_, sub_label, _, _) in enumerate(COL_SPECS, start=1):
        ax.add_patch(Rectangle((col_x[j], y_subhdr), col_widths[j], subhdr_h, facecolor=C_SUBHDR, edgecolor=C_WHITE, lw=0.8))
        ax.text(
            col_x[j] + col_widths[j] / 2.0, y_subhdr + subhdr_h / 2.0, sub_label,
            ha="center", va="center", color=C_WHITE, fontsize=8.8, fontweight="bold",
        )

    # Precompute best Baseline overall & best FM cell in this panel
    base_unred_val, base_unred_key = panel_data["BASELINES"]["unreduced"]
    base_red_val, base_red_key = panel_data["BASELINES"]["reduced"]

    best_base_val: Optional[float] = None
    best_base_tag: str = ""
    for val, key, env_tag in [
        (base_unred_val, base_unred_key, "Unred"),
        (base_red_val, base_red_key, "Red"),
    ]:
        if val is not None:
            if best_base_val is None or is_improved(val, best_base_val, higher_is_better):
                best_base_val = val
                best_base_tag = f"{env_tag} \u00b7 {key}"

    best_fm_cell: Optional[Tuple[int, int]] = None  # (row_idx, col_idx 1..4)
    best_fm_val: Optional[float] = None
    for r_idx, (folder_suffix, _, _) in enumerate(ROW_SPECS):
        if folder_suffix == "BASELINES":
            continue
        for c_idx, (mode_key, _, _, _) in enumerate(COL_SPECS, start=1):
            val, _ = panel_data[folder_suffix][mode_key]
            if val is not None:
                if best_fm_val is None or is_improved(val, best_fm_val, higher_is_better):
                    best_fm_val = val
                    best_fm_cell = (r_idx, c_idx)

    # Draw Data Rows
    for r_idx, (folder_suffix, row_label, _) in enumerate(ROW_SPECS):
        y_row = y_subhdr - (r_idx + 1) * row_h
        is_base = (folder_suffix == "BASELINES")
        default_bg = C_BASE_BG if is_base else (C_WHITE if r_idx % 2 == 1 else C_ROW_ALT)

        # Col 0: Row Label
        ax.add_patch(Rectangle((col_x[0], y_row), col_widths[0], row_h, facecolor=default_bg, edgecolor=C_BORDER, lw=0.8))
        ax.text(
            col_x[0] + 0.12, y_row + row_h / 2.0, row_label,
            ha="left", va="center", color=C_TEXT, fontsize=9.2, fontweight="bold",
        )

        if is_base:
            # Merged Unreduced Baseline cell (cols 1..2) and Reduced Baseline cell (cols 3..4)
            for start_c, span_w, (val, key) in [
                (1, unred_w, (base_unred_val, base_unred_key)),
                (3, red_w,   (base_red_val, base_red_key)),
            ]:
                ax.add_patch(Rectangle((col_x[start_c], y_row), span_w, row_h, facecolor=C_BASE_BG, edgecolor=C_BORDER, lw=0.8))
                cx = col_x[start_c] + span_w / 2.0
                if val is None or key is None:
                    ax.text(cx, y_row + row_h / 2.0, "N/A", ha="center", va="center", color=C_TEXT_MUTED, fontsize=8.8)
                else:
                    ax.text(
                        cx, y_row + row_h * 0.64, fmt.format(val),
                        ha="center", va="center", color=C_TEXT, fontsize=9.6, fontweight="bold",
                    )
                    ax.text(
                        cx, y_row + row_h * 0.30, KEY_SHORT_LABEL.get(key, key),
                        ha="center", va="center", color=C_TEXT_MUTED, fontsize=8.0,
                    )

            # Col 5: Best Baseline reference across Unred & Red
            ax.add_patch(Rectangle((col_x[5], y_row), col_widths[5], row_h, facecolor=C_BASE_BG, edgecolor=C_BORDER, lw=0.8))
            cx5 = col_x[5] + col_widths[5] / 2.0
            if best_base_val is None:
                ax.text(cx5, y_row + row_h / 2.0, "N/A", ha="center", va="center", color=C_TEXT_MUTED, fontsize=8.8)
            else:
                ax.text(
                    cx5, y_row + row_h * 0.64, fmt.format(best_base_val),
                    ha="center", va="center", color=C_TEXT, fontsize=9.3, fontweight="bold",
                )
                ax.text(
                    cx5, y_row + row_h * 0.30, f"({best_base_tag})",
                    ha="center", va="center", color=C_TEXT_MUTED, fontsize=7.8,
                )
        else:
            # FM Row: 4 feature-mode cells (cols 1..4)
            row_best_val: Optional[float] = None
            row_best_tag: str = ""

            for c_idx, (mode_key, _, short_mode, base_mode) in enumerate(COL_SPECS, start=1):
                val, win_key = panel_data[folder_suffix][mode_key]
                ref_val, _ = panel_data["BASELINES"][base_mode]
                cx = col_x[c_idx] + col_widths[c_idx] / 2.0

                if val is None or win_key is None:
                    ax.add_patch(Rectangle((col_x[c_idx], y_row), col_widths[c_idx], row_h, facecolor=default_bg, edgecolor=C_BORDER, lw=0.8))
                    ax.text(cx, y_row + row_h / 2.0, "N/A", ha="center", va="center", color=C_TEXT_MUTED, fontsize=8.8)
                    continue

                if row_best_val is None or is_improved(val, row_best_val, higher_is_better):
                    row_best_val = val
                    row_best_tag = f"{short_mode} \u00b7 {win_key}"

                if ref_val is not None:
                    diff = val - ref_val
                    better = is_improved(val, ref_val, higher_is_better)
                    bg = C_GREEN_BG if better else C_RED_BG
                    tx_delta = C_GREEN_TX if better else C_RED_TX
                    delta_str = f"({delta_fmt.format(diff)})"
                else:
                    bg = default_bg
                    tx_delta = C_TEXT_MUTED
                    delta_str = ""

                ax.add_patch(Rectangle((col_x[c_idx], y_row), col_widths[c_idx], row_h, facecolor=bg, edgecolor=C_BORDER, lw=0.8))

                # Metric value, winning ablation key, delta vs matched best baseline
                ax.text(
                    cx, y_row + row_h * 0.75, fmt.format(val),
                    ha="center", va="center", color=C_TEXT, fontsize=9.4, fontweight="bold",
                )
                ax.text(
                    cx, y_row + row_h * 0.46, KEY_SHORT_LABEL.get(win_key, win_key),
                    ha="center", va="center", color=C_TEXT_MUTED, fontsize=7.6,
                )
                if delta_str:
                    ax.text(
                        cx, y_row + row_h * 0.19, delta_str,
                        ha="center", va="center", color=tx_delta, fontsize=7.9, fontweight="bold",
                    )

            # Col 5: Best FM mode vs Best overall Baseline in this panel
            cx5 = col_x[5] + col_widths[5] / 2.0
            if row_best_val is not None and best_base_val is not None:
                diff_best = row_best_val - best_base_val
                better_best = is_improved(row_best_val, best_base_val, higher_is_better)
                bg5 = C_GREEN_BG if better_best else C_RED_BG
                tx5 = C_GREEN_TX if better_best else C_RED_TX
                ax.add_patch(Rectangle((col_x[5], y_row), col_widths[5], row_h, facecolor=bg5, edgecolor=C_BORDER, lw=0.8))
                ax.text(
                    cx5, y_row + row_h * 0.65, delta_fmt.format(diff_best),
                    ha="center", va="center", color=tx5, fontsize=9.4, fontweight="bold",
                )
                ax.text(
                    cx5, y_row + row_h * 0.28, f"({row_best_tag})",
                    ha="center", va="center", color=C_TEXT_MUTED, fontsize=7.4,
                )
            else:
                ax.add_patch(Rectangle((col_x[5], y_row), col_widths[5], row_h, facecolor=default_bg, edgecolor=C_BORDER, lw=0.8))
                ax.text(cx5, y_row + row_h / 2.0, "N/A", ha="center", va="center", color=C_TEXT_MUTED, fontsize=8.8)

    # Highlight best FM cell in this model panel with a bold border
    if best_fm_cell is not None:
        br, bc = best_fm_cell
        y_best = y_subhdr - (br + 1) * row_h
        ax.add_patch(
            Rectangle(
                (col_x[bc] + 0.02, y_best + 0.02),
                col_widths[bc] - 0.04,
                row_h - 0.04,
                facecolor="none",
                edgecolor=C_BEST_EDGE,
                lw=2.2,
                zorder=10,
            )
        )


def render_table2_image(
    results_root: Path,
    cv_prefix: str,
    cv_label: str,
    metric_spec: dict,
    mean_ref: Dict[str, object],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18.2, 6.6), gridspec_kw={"wspace": 0.035})
    fig.patch.set_facecolor("white")

    for ax, (model_key, model_label) in zip(axes, MODELS):
        panel_data = load_panel_data(results_root, cv_prefix, model_key, metric_spec)
        draw_panel_table(ax, model_label, panel_data, metric_spec)

    fig.suptitle(
        f"{cv_label}: Best Ablation Comparison (Best of B1\u2013B5 vs. Best of M1\u2013M6) \u2014 {metric_spec['title_suffix']}",
        fontsize=12.5, fontweight="bold", color=C_TEXT, y=0.965,
    )

    # Mean DOY Baseline banner spanning both panels
    fig.text(
        0.5, 0.898, str(mean_ref["banner_text"]),
        ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1f3a60",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.9),
    )

    footnote = (
        "Each cell reports the best-performing modality ablation (B1\u2013B5 for Baselines; M1\u2013M6 incl. Full Fusion for FMs) within that feature mode.\n"
        "FM cells show Best Metric, winning ablation tag, and \u0394 vs. matched Best Baseline (Unred or Red). "
        "Green = improves over Best Baseline; Red = worsens; bold border = best FM cell per model."
    )
    fig.text(
        0.5, 0.035, footnote,
        ha="center", va="center", fontsize=8.0, style="italic", color=C_TEXT_MUTED, linespacing=1.35,
    )

    fig.subplots_adjust(left=0.012, right=0.988, top=0.81, bottom=0.115)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")

# Get years sorted & as strings
def _format_year_range(years: List[int]) -> str:
    if not years:
        return ""
    ys = sorted(set(int(y) for y in years))
    if len(ys) == 1:
        return str(ys[0])
    if ys == list(range(ys[0], ys[-1] + 1)):
        return f"{ys[0]}\u2013{ys[-1]}"
    return ", ".join(str(y) for y in ys)

def build_cv_label(
    results_root: Path,
    cv_prefix: str,
    cv_years_arg: Optional[str] = None,
    test_years_arg: Optional[str] = None,
) -> str:
    """Build title CV label with auto-detected (or CLI-overridden) CV and test years."""
    detected_test_years: List[int] = []
    for per_yr_csv in sorted(results_root.glob(f"{cv_prefix}_*/*/r2_per_year_*.csv")):
        try:
            df_yr = pd.read_csv(per_yr_csv, sep=";")
            yr_col = "Test_Year" if "Test_Year" in df_yr.columns else ("Year" if "Year" in df_yr.columns else None)
            if yr_col is not None and not df_yr[yr_col].dropna().empty:
                detected_test_years = sorted(df_yr[yr_col].dropna().astype(int).unique().tolist())
                break
        except Exception:
            continue

    m = re.search(r"(\d{4})-\d{2}-\d{2}", results_root.name)
    dataset_start_year = int(m.group(1)) if m else None

    if cv_prefix == "NESTED_LOYOCV":
        yr_str = (
            (test_years_arg or cv_years_arg).replace("-", "\u2013")
            if (test_years_arg or cv_years_arg)
            else _format_year_range(detected_test_years)
        )
        return f"Nested LOYOCV ({yr_str})" if yr_str else "Nested LOYOCV"

    test_str = (
        test_years_arg.replace("-", "\u2013")
        if test_years_arg
        else _format_year_range(detected_test_years)
    )
    if cv_years_arg:
        cv_str = cv_years_arg.replace("-", "\u2013")
    elif dataset_start_year is not None and detected_test_years and dataset_start_year < min(detected_test_years):
        cv_str = f"{dataset_start_year}\u2013{min(detected_test_years) - 1}"
    else:
        cv_str = ""

    parts = []
    if cv_str:
        parts.append(f"CV: {cv_str}")
    if test_str:
        parts.append(f"Test: {test_str}")
    return f"LOYOCV ({' | '.join(parts)})" if parts else "LOYOCV"

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render styled Table 2 PNG/JPG images (Best Ablation B1-B5 vs. M1-M6 across 2x2 Feature Modes)."
    )
    parser.add_argument(
        "--cv",
        choices=["NESTED_LOYOCV", "LOYOCV"],
        default="NESTED_LOYOCV",
        help="CV scheme prefix (default: NESTED_LOYOCV).",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Top-level results folder (e.g., results or results_2023_2024) or direct dataset folder.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
        help="Dataset subfolder name shared by --results-root and --data-root (e.g., france_bbch00_...).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Top-level modeling data folder containing <dataset>/curated_for_modeling.csv (default: modeling_data).",
    )
    parser.add_argument(
        "--cv-years",
        type=str,
        default=None,
        help="Optional CV/train year range (e.g., '2017-2022'). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--test-years",
        type=str,
        default=None,
        help="Optional test year range (e.g., '2023-2024'). Auto-detected if omitted.",
    )
    args = parser.parse_args()

    dataset_subdir = args.results_root / args.dataset
    if dataset_subdir.is_dir():
        resolved_root = dataset_subdir

    dataset_name = resolved_root.name
    cv_label = build_cv_label(resolved_root, args.cv, args.cv_years, args.test_years)
    tag = args.cv.lower()
    cv_out_dir = resolved_root / "comparison_tables" / "table2_best_ablation" / tag
    cv_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading results : {resolved_root}")
    print(f"Reading dataset : {args.data_root / dataset_name}")
    print(f"Writing tables  : {cv_out_dir}")

    # Compute Mean DOY Baseline once (wrap string overrides in lists for parse_year_tokens)
    mean_ref = compute_mean_baseline(
        cv_prefix=args.cv,
        resolved_results_root=resolved_root,
        dataset_name=dataset_name,
        data_root=args.data_root,
        cv_years_override=[args.cv_years] if args.cv_years else None,
        test_years_override=[args.test_years] if args.test_years else None,
    )

    for metric_spec in METRIC_SPECS:
        out_file = cv_out_dir / f"table2_{tag}_{metric_spec['key']}.{IMAGE_EXT}"
        render_table2_image(resolved_root, args.cv, cv_label, metric_spec, mean_ref, out_file)


if __name__ == "__main__":
    main()
