"""Generate styled Table 1 images (2x2 Feature-Mode Matrix: Full Fusion M6 vs. Baseline B5)."""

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

# 1. CONFIG
RESULTS_ROOT = Path("results/germany_barw_bbch51_2017-01-01_2025-12-31")
OUT_DIR = RESULTS_ROOT / "comparison_tables" / "table1_2x2_matrix"
IMAGE_EXT = "png"  
DPI = 300

MODELS = [
    ("rf", "Random Forest"),
    ("xgboost", "XGBoost"),
]

# (folder_suffix, display_label, model_key)
ROW_SPECS = [
    ("BASELINES",  "Baseline (B5)", "B5"),
    ("TESSERA",    "+ TESSERA",     "M6"),
    ("ALPHAEARTH", "+ AlphaEarth",  "M6"),
    ("PRESTO",     "+ PRESTO",      "M6"),
    ("OLMO",       "+ OlmoEarth",   "M6"),
]

# (mode_key, column_header, short_tag, matched_baseline_mode)
MODE_SPECS = [
    ("unreduced",     "Env: Unreduced\nFM: Raw",     "Unreduced",   "unreduced"),
    ("pca_unreduced", "Env: Unreduced\nFM: PCA-95%", "PCA-Unreduced", "unreduced"),
    ("reduced",       "Env: Reduced\nFM: Raw",       "Reduced",     "reduced"),
    ("pca_reduced",   "Env: Reduced\nFM: PCA-95%",   "PCA-Reduced", "reduced"),
]

METRIC_SPECS = [
    {
        "key": "mae",
        "col": "Pooled_MAE",
        "title_suffix": "Pooled MAE (days, ↓ lower is better)",
        "higher_is_better": False,
        "fmt": "{:.2f}",
        "delta_fmt": "{:+.2f}",
        "unit": " d",
    },
    {
        "key": "r2",
        "col": "Global_Pooled_R2",
        "title_suffix": "Global Pooled R² (↑ higher is better)",
        "higher_is_better": True,
        "fmt": "{:.3f}",
        "delta_fmt": "{:+.3f}",
        "unit": "",
    },
]

# Palette matched to your comparison tables
C_HEADER_BG = "#1f3a60"
C_SOURCE_BG = "#eaf0f6"
C_BASE_BG = "#f3f6fa"
C_GREEN_BG = "#d6f5e3"
C_BEST_BG = "#a8e6c1"
C_BEST_EDGE = "#14532d"
C_RED_BG = "#fde2e4"
C_NA_BG = "#f3f4f6"
C_GRID = "#cbd5e1"
C_TEXT = "#111827"
C_TEXT_MUTED = "#4b5563"


# 2. DATA LOADING
def find_r2_decomp_csv(
    root: Path, cv_prefix: str, folder_suffix: str, model: str, feat_mode: str
) -> Optional[Path]:
    if folder_suffix == "BASELINES" and feat_mode.startswith("pca_"):
        return None
    run_dir = root / f"{cv_prefix}_{folder_suffix}" / f"{model}_{feat_mode}"
    if not run_dir.exists():
        return None
    matches = sorted(run_dir.glob("r2_decomposition_*.csv"))
    return matches[0] if matches else None


def read_metric_value(csv_path: Optional[Path], target_key: str, metric_col: str) -> Optional[float]:
    if csv_path is None or not csv_path.exists():
        return None
    df = pd.read_csv(csv_path, sep=";")
    if len(df.columns) == 1:
        df = pd.read_csv(csv_path, sep=",")
    sub = df[df["Model_Key"].astype(str).str.strip() == target_key]
    if sub.empty:
        return None
    val = float(sub.iloc[0][metric_col])
    return None if math.isnan(val) else val


def load_panel_data(cv_prefix: str, model: str, metric_col: str) -> Dict[str, Dict[str, Optional[float]]]:
    data: Dict[str, Dict[str, Optional[float]]] = {}
    for folder_suffix, _, target_key in ROW_SPECS:
        data[folder_suffix] = {}
        for mode_key, _, _, _ in MODE_SPECS:
            if folder_suffix == "BASELINES" and mode_key.startswith("pca_"):
                data[folder_suffix][mode_key] = None
                continue
            csv_path = find_r2_decomp_csv(RESULTS_ROOT, cv_prefix, folder_suffix, model, mode_key)
            data[folder_suffix][mode_key] = read_metric_value(csv_path, target_key, metric_col)
    return data


# 3. STYLED MATPLOTLIB TABLE RENDERER
def is_improved(val: float, ref: float, higher_is_better: bool) -> bool:
    return (val > ref) if higher_is_better else (val < ref)


def draw_panel_table(
    ax: plt.Axes,
    model_label: str,
    panel_data: Dict[str, Dict[str, Optional[float]]],
    metric_spec: dict,
) -> None:
    higher = metric_spec["higher_is_better"]
    fmt = metric_spec["fmt"]
    dfmt = metric_spec["delta_fmt"]
    unit = metric_spec["unit"]

    # Determine best non-FM baseline value in this panel
    base_vals = [
        panel_data["BASELINES"][m]
        for m in ("unreduced", "reduced")
        if panel_data["BASELINES"][m] is not None
    ]
    best_base = (max(base_vals) if higher else min(base_vals)) if base_vals else None

    # Gather stats across the 16 FM cells (4 FMs x 4 modes)
    fm_suffixes = [s for s, _, _ in ROW_SPECS if s != "BASELINES"]
    improved_count = 0
    valid_count = 0
    deltas: List[float] = []
    best_fm_cell: Optional[Tuple[str, str]] = None
    best_fm_val: Optional[float] = None

    for suf in fm_suffixes:
        for mode_key, _, _, base_mode in MODE_SPECS:
            val = panel_data[suf][mode_key]
            ref = panel_data["BASELINES"][base_mode]
            if val is not None:
                if best_fm_val is None or is_improved(val, best_fm_val, higher):
                    best_fm_val = val
                    best_fm_cell = (suf, mode_key)
                if ref is not None:
                    valid_count += 1
                    deltas.append(val - ref)
                    if is_improved(val, ref, higher):
                        improved_count += 1

    mean_delta = (sum(deltas) / len(deltas)) if deltas else None
    if mean_delta is not None:
        subtitle = (
            f"{model_label}  |  FM beats matched B5 in {improved_count}/{valid_count} cells "
            f"(mean Δ = {dfmt.format(mean_delta)}{unit})"
        )
    else:
        subtitle = f"{model_label}  |  (awaiting completed runs)"

    ax.set_title(subtitle, fontsize=10.5, fontweight="bold", color=C_TEXT, pad=10)

    # Grid geometry: 6 columns, 6 rows (1 header + 5 data rows)
    col_widths = [1.55, 1.35, 1.35, 1.35, 1.35, 1.25]
    row_heights = [0.95, 0.90, 0.95, 0.95, 0.95, 0.95]  # top -> bottom
    total_w = sum(col_widths)
    total_h = sum(row_heights)

    col_x = [0.0]
    for w in col_widths[:-1]:
        col_x.append(col_x[-1] + w)

    # Convert top-down row index r -> bottom y coordinate
    row_y = []
    y_cursor = total_h
    for h in row_heights:
        y_cursor -= h
        row_y.append(y_cursor)

    ax.set_xlim(0, total_w)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    headers = ["Source"] + [hdr for _, hdr, _, _ in MODE_SPECS] + ["Best Δ\nvs. B5"]

    # Draw header row (r = 0)
    for c, text in enumerate(headers):
        rect = Rectangle(
            (col_x[c], row_y[0]), col_widths[c], row_heights[0],
            facecolor=C_HEADER_BG, edgecolor="#2c4c77", linewidth=0.8, zorder=2
        )
        ax.add_patch(rect)
        ax.text(
            col_x[c] + col_widths[c] / 2,
            row_y[0] + row_heights[0] / 2,
            text,
            ha="center", va="center", color="white",
            fontsize=8.3, fontweight="bold", linespacing=1.25, zorder=3,
        )

    best_rect_spec = None

    # Draw data rows (r = 1..5)
    for r_idx, (suf, row_label, _) in enumerate(ROW_SPECS, start=1):
        y = row_y[r_idx]
        h = row_heights[r_idx]
        is_base = (suf == "BASELINES")

        # Col 0: Source label
        src_bg = "#dfe7f0" if is_base else C_SOURCE_BG
        ax.add_patch(Rectangle(
            (col_x[0], y), col_widths[0], h,
            facecolor=src_bg, edgecolor=C_GRID, linewidth=0.8, zorder=2
        ))
        ax.text(
            col_x[0] + 0.14, y + h / 2, row_label,
            ha="left", va="center", color=C_TEXT,
            fontsize=8.6, fontweight="bold", zorder=3,
        )

        # Cols 1..4: 2x2 feature modes
        fm_valid_modes: List[Tuple[float, str]] = []
        for m_idx, (mode_key, _, short_tag, base_mode) in enumerate(MODE_SPECS, start=1):
            x = col_x[m_idx]
            w = col_widths[m_idx]
            val = panel_data[suf][mode_key]

            if is_base:
                bg = C_BASE_BG
                if mode_key.startswith("pca_"):
                    cell_text = "—"
                    txt_color = C_TEXT_MUTED
                    weight = "normal"
                elif val is None:
                    cell_text = "N/A"
                    txt_color = C_TEXT_MUTED
                    weight = "normal"
                else:
                    cell_text = fmt.format(val)
                    txt_color = C_TEXT
                    weight = "bold"
            else:
                ref = panel_data["BASELINES"][base_mode]
                if val is None:
                    bg = C_NA_BG
                    cell_text = "N/A"
                    txt_color = C_TEXT_MUTED
                    weight = "normal"
                else:
                    fm_valid_modes.append((val, short_tag))
                    is_best_cell = (best_fm_cell == (suf, mode_key))
                    if ref is not None:
                        delta = val - ref
                        better = is_improved(val, ref, higher)
                        bg = C_BEST_BG if is_best_cell else (C_GREEN_BG if better else C_RED_BG)
                        cell_text = f"{fmt.format(val)}\n({dfmt.format(delta)})"
                        weight = "bold" if (better or is_best_cell) else "normal"
                        txt_color = C_TEXT if (better or is_best_cell) else "#374151"
                    else:
                        bg = C_BEST_BG if is_best_cell else C_NA_BG
                        cell_text = fmt.format(val)
                        weight = "bold" if is_best_cell else "normal"
                        txt_color = C_TEXT

                    if is_best_cell:
                        best_rect_spec = (x, y, w, h)

            ax.add_patch(Rectangle(
                (x, y), w, h,
                facecolor=bg, edgecolor=C_GRID, linewidth=0.8, zorder=2
            ))
            ax.text(
                x + w / 2, y + h / 2, cell_text,
                ha="center", va="center", color=txt_color,
                fontsize=8.3, fontweight=weight, linespacing=1.25, zorder=3,
            )

        # Col 5: Best Δ vs. best panel Baseline
        x_last, w_last = col_x[5], col_widths[5]
        if is_base:
            bg_last = C_BASE_BG
            txt_last = "0.00" if (best_base is not None and not higher) else ("0.000" if best_base is not None else "N/A")
            color_last = C_TEXT_MUTED
            weight_last = "normal"
        elif fm_valid_modes and best_base is not None:
            best_row_val, best_tag = (
                max(fm_valid_modes, key=lambda t: t[0]) if higher else min(fm_valid_modes, key=lambda t: t[0])
            )
            delta_best = best_row_val - best_base
            better_best = is_improved(best_row_val, best_base, higher)
            bg_last = C_GREEN_BG if better_best else C_RED_BG
            txt_last = f"{dfmt.format(delta_best)}\n[{best_tag}]"
            color_last = C_TEXT if better_best else "#374151"
            weight_last = "bold" if better_best else "normal"
        else:
            bg_last = C_NA_BG
            txt_last = "N/A"
            color_last = C_TEXT_MUTED
            weight_last = "normal"

        ax.add_patch(Rectangle(
            (x_last, y), w_last, h,
            facecolor=bg_last, edgecolor=C_GRID, linewidth=0.8, zorder=2
        ))
        ax.text(
            x_last + w_last / 2, y + h / 2, txt_last,
            ha="center", va="center", color=color_last,
            fontsize=8.2, fontweight=weight_last, linespacing=1.25, zorder=3,
        )

    # Draw thick highlight border on top of gridlines for the best FM cell
    if best_rect_spec is not None:
        bx, by, bw, bh = best_rect_spec
        ax.add_patch(Rectangle(
            (bx, by), bw, bh,
            facecolor="none", edgecolor=C_BEST_EDGE, linewidth=2.2, zorder=6
        ))


def render_table1_image(
    cv_prefix: str,
    cv_label: str,
    metric_spec: dict,
    mean_ref: Dict[str, object],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 5.8), gridspec_kw={"wspace": 0.04})
    fig.patch.set_facecolor("white")

    for ax, (model_key, model_label) in zip(axes, MODELS):
        panel_data = load_panel_data(cv_prefix, model_key, metric_spec["col"])
        draw_panel_table(ax, model_label, panel_data, metric_spec)

    fig.suptitle(
        f"{cv_label}: Full Fusion (M6) Comparison (Baselines vs. FM Embeddings) — {metric_spec['title_suffix']}",
        fontsize=13, fontweight="bold", color=C_TEXT, y=0.965,
    )

    # Mean DOY Baseline banner spanning both panels
    fig.text(
        0.5, 0.895, str(mean_ref["banner_text"]),
        ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1f3a60",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.9),
    )

    footnote = (
        "Full Fusion (M6: FM + Spatial + Weather + NDVI) vs. Combined Baseline (B5). "
        "FM cells show Metric (\u0394 vs. matched Env Baseline: Unred or Red).\n"
        "Green = FM improves over matched B5; Red = worsens; bold border = best FM cell per model. "
        "Rightmost column compares each FM's best mode against the best B5 baseline in that panel."
    )
    fig.text(
        0.5, 0.035, footnote,
        ha="center", va="center", fontsize=8.0, style="italic", color=C_TEXT_MUTED, linespacing=1.35,
    )

    fig.subplots_adjust(left=0.015, right=0.985, top=0.80, bottom=0.12)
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
    global RESULTS_ROOT, OUT_DIR

    parser = argparse.ArgumentParser(description="Render Table 1 styled PNG/JPG comparison tables.")
    parser.add_argument(
        "--cv",
        choices=["NESTED_LOYOCV", "LOYOCV"],
        default="NESTED_LOYOCV",
        help="CV scheme prefix (default: NESTED_LOYOCV).",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Top-level results folder (e.g., results or results_2023_2024) or direct dataset folder.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="germany_barw_bbch51_2017-01-01_2025-12-31",
        help="Dataset subfolder name inside --results-root and --data-root.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Base modeling_data directory.",
    )
    parser.add_argument(
        "--cv-years",
        type=str,
        default=None,
        help="Optional CV/train year label override (e.g., '2017-2022'). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--test-years",
        type=str,
        default=None,
        help="Optional test year label override (e.g., '2023-2024'). Auto-detected if omitted.",
    )
    args = parser.parse_args()

    dataset_subdir = args.results_root / args.dataset
    if dataset_subdir.is_dir():
        RESULTS_ROOT = dataset_subdir


    OUT_DIR = RESULTS_ROOT / "comparison_tables" / "table1_2x2_matrix"

    cv_label = build_cv_label(RESULTS_ROOT, args.cv, args.cv_years, args.test_years)
    tag = args.cv.lower()

    cv_out_dir = OUT_DIR / tag
    cv_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading results : {RESULTS_ROOT}")
    print(f"Reading dataset : {args.data_root / dataset_subdir.name}")
    print(f"Writing tables  : {cv_out_dir}")

    # Compute Mean DOY Baseline once and pass into both MAE and R² figures
    mean_ref = compute_mean_baseline(
        cv_prefix=args.cv,
        resolved_results_root=RESULTS_ROOT,
        dataset_name=RESULTS_ROOT.name,
        data_root=args.data_root,
        cv_years_override=[args.cv_years] if args.cv_years else None,
        test_years_override=[args.test_years] if args.test_years else None,
    )

    for metric_spec in METRIC_SPECS:
        out_file = cv_out_dir / f"table1_{tag}_{metric_spec['key']}.{IMAGE_EXT}"
        render_table1_image(args.cv, cv_label, metric_spec, mean_ref, out_file)

if __name__ == "__main__":
    main()
