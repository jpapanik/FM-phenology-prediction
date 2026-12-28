"""Generate styled Table 3 images: Modality Fusion Ablation (M1-M6 vs. B1-B5) across all feature modes."""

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
DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_DATASET = "germany_barw_bbch51_2017-01-01_2025-12-31"
RESULTS_ROOT = DEFAULT_RESULTS_ROOT / DEFAULT_DATASET
OUT_DIR = RESULTS_ROOT / "comparison_tables" / "table3_modality_ablation"
IMAGE_EXT = "png" 
DPI = 300

MODELS = [
    ("rf", "Random Forest"),
    ("xgboost", "XGBoost"),
]

# Maps each FM feature mode to its matched Baseline folder & display labels
MODE_META = {
    "unreduced": {
        "base_mode": "unreduced",
        "title_tag": "Env: Unreduced · FM: Raw",
        "base_row": "Baseline (Unred)",
        "base_word": "Unreduced",
    },
    "pca_unreduced": {
        "base_mode": "unreduced",
        "title_tag": "Env: Unreduced · FM: PCA-95%",
        "base_row": "Baseline (Unred)",
        "base_word": "Unreduced",
    },
    "reduced": {
        "base_mode": "reduced",
        "title_tag": "Env: Reduced · FM: Raw",
        "base_row": "Baseline (Red)",
        "base_word": "Reduced",
    },
    "pca_reduced": {
        "base_mode": "reduced",
        "title_tag": "Env: Reduced · FM: PCA-95%",
        "base_row": "Baseline (Red)",
        "base_word": "Reduced",
    },
}

FM_ROWS = [
    ("TESSERA",    "+ TESSERA"),
    ("ALPHAEARTH", "+ AlphaEarth"),
    ("PRESTO",     "+ PRESTO"),
    ("OLMO",       "+ OlmoEarth"),
]

# (column_header, baseline_key_or_None, fm_key)
COL_SPECS = [
    ("FM Only\n(M1)",     None, "M1"),
    ("Spatial\n(M2)",     "B1", "M2"),
    ("GDD\n(M3)",         "B2", "M3"),
    ("AGDD\n(M4)",        "B3", "M4"),
    ("NDVI\n(M5)",        "B4", "M5"),
    ("All\n(M6)",         "B5", "M6"),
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

# Palette matched to Table 1
C_HEADER_BG = "#1f3a60"
C_SOURCE_BG = "#eaf0f6"
C_BASE_BG = "#f3f6fa"
C_FM_ONLY_BG = "#f4f6f9"
C_GREEN_BG = "#d6f5e3"
C_BEST_BG = "#a8e6c1"
C_BEST_EDGE = "#14532d"
C_RED_BG = "#fde2e4"
C_NA_BG = "#f3f4f6"
C_GRID = "#cbd5e1"
C_TEXT = "#111827"
C_TEXT_MUTED = "#4b5563"


# 2. DATA LOADING
def find_r2_decomp_csv(root: Path, cv_prefix: str, folder_suffix: str, model: str, feat_mode: str) -> Optional[Path]:
    run_dir = root / f"{cv_prefix}_{folder_suffix}" / f"{model}_{feat_mode}"
    if not run_dir.exists():
        return None
    matches = sorted(run_dir.glob("r2_decomposition_*.csv"))
    return matches[0] if matches else None


def load_key_map(csv_path: Optional[Path], metric_col: str) -> Dict[str, Optional[float]]:
    if csv_path is None or not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path, sep=";")
    if len(df.columns) == 1:
        df = pd.read_csv(csv_path, sep=",")
    out: Dict[str, Optional[float]] = {}
    for _, row in df.iterrows():
        key = str(row["Model_Key"]).strip()
        val = float(row[metric_col])
        out[key] = None if math.isnan(val) else val
    return out


def load_panel_data(cv_prefix: str, model: str, feat_mode: str, metric_col: str) -> Dict[str, Dict[str, Optional[float]]]:
    data: Dict[str, Dict[str, Optional[float]]] = {}
    base_mode = MODE_META[feat_mode]["base_mode"]

    # Always match PCA FM modes against the corresponding non-PCA baseline
    base_csv = find_r2_decomp_csv(RESULTS_ROOT, cv_prefix, "BASELINES", model, base_mode)
    data["BASELINES"] = load_key_map(base_csv, metric_col)

    for folder_suffix, _ in FM_ROWS:
        fm_csv = find_r2_decomp_csv(RESULTS_ROOT, cv_prefix, folder_suffix, model, feat_mode)
        data[folder_suffix] = load_key_map(fm_csv, metric_col)
    return data


# 3. STYLED MATPLOTLIB TABLE RENDERER
def is_improved(val: float, ref: float, higher_is_better: bool) -> bool:
    return (val > ref) if higher_is_better else (val < ref)


def draw_panel_table(
    ax: plt.Axes,
    model_label: str,
    feat_mode: str,
    panel_data: Dict[str, Dict[str, Optional[float]]],
    metric_spec: dict,
) -> None:
    higher = metric_spec["higher_is_better"]
    fmt = metric_spec["fmt"]
    dfmt = metric_spec["delta_fmt"]
    unit = metric_spec["unit"]

    row_specs = [("BASELINES", MODE_META[feat_mode]["base_row"])] + FM_ROWS
    fm_suffixes = [s for s, _ in FM_ROWS]

    improved_count = 0
    valid_fusion = 0
    deltas: List[float] = []
    best_fm_cell: Optional[Tuple[str, str]] = None
    best_fm_val: Optional[float] = None

    for suf in fm_suffixes:
        for _, base_key, fm_key in COL_SPECS:
            val = panel_data[suf].get(fm_key)
            if val is not None:
                if best_fm_val is None or is_improved(val, best_fm_val, higher):
                    best_fm_val = val
                    best_fm_cell = (suf, fm_key)
                if base_key is not None:
                    ref = panel_data["BASELINES"].get(base_key)
                    if ref is not None:
                        valid_fusion += 1
                        deltas.append(val - ref)
                        if is_improved(val, ref, higher):
                            improved_count += 1

    if deltas:
        mean_delta = sum(deltas) / len(deltas)
        subtitle = (
            f"{model_label}  |  FM beats matched baseline in {improved_count}/{valid_fusion} fusion cells "
            f"(mean Δ = {dfmt.format(mean_delta)}{unit})"
        )
    else:
        subtitle = f"{model_label}  |  (awaiting completed runs)"

    ax.set_title(subtitle, fontsize=10.2, fontweight="bold", color=C_TEXT, pad=10)

    col_widths = [1.55, 1.22, 1.22, 1.22, 1.22, 1.22, 1.22]
    row_heights = [0.95, 0.90, 0.95, 0.95, 0.95, 0.95]
    total_w = sum(col_widths)
    total_h = sum(row_heights)

    col_x = [0.0]
    for w in col_widths[:-1]:
        col_x.append(col_x[-1] + w)

    row_y = []
    y_cursor = total_h
    for h in row_heights:
        y_cursor -= h
        row_y.append(y_cursor)

    ax.set_xlim(0, total_w)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    headers = ["Source"] + [hdr for hdr, _, _ in COL_SPECS]

    for c, text in enumerate(headers):
        ax.add_patch(Rectangle(
            (col_x[c], row_y[0]), col_widths[c], row_heights[0],
            facecolor=C_HEADER_BG, edgecolor="#2c4c77", linewidth=0.8, zorder=2
        ))
        ax.text(
            col_x[c] + col_widths[c] / 2,
            row_y[0] + row_heights[0] / 2,
            text,
            ha="center", va="center", color="white",
            fontsize=8.3, fontweight="bold", linespacing=1.25, zorder=3,
        )

    best_rect_spec = None

    for r_idx, (suf, row_label) in enumerate(row_specs, start=1):
        y = row_y[r_idx]
        h = row_heights[r_idx]
        is_base = (suf == "BASELINES")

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

        for c_idx, (_, base_key, fm_key) in enumerate(COL_SPECS, start=1):
            x = col_x[c_idx]
            w = col_widths[c_idx]

            if is_base:
                bg = C_BASE_BG
                if base_key is None:
                    cell_text = "—"
                    txt_color = C_TEXT_MUTED
                    weight = "normal"
                else:
                    val = panel_data["BASELINES"].get(base_key)
                    if val is None:
                        cell_text = "N/A"
                        txt_color = C_TEXT_MUTED
                        weight = "normal"
                    else:
                        cell_text = fmt.format(val)
                        txt_color = C_TEXT
                        weight = "bold"
            else:
                val = panel_data[suf].get(fm_key)
                is_best_cell = (best_fm_cell == (suf, fm_key))
                if val is None:
                    bg = C_NA_BG
                    cell_text = "N/A"
                    txt_color = C_TEXT_MUTED
                    weight = "normal"
                elif base_key is None:
                    bg = C_BEST_BG if is_best_cell else C_FM_ONLY_BG
                    cell_text = fmt.format(val)
                    txt_color = C_TEXT
                    weight = "bold" if is_best_cell else "normal"
                else:
                    ref = panel_data["BASELINES"].get(base_key)
                    if ref is not None:
                        delta = val - ref
                        better = is_improved(val, ref, higher)
                        bg = C_BEST_BG if is_best_cell else (C_GREEN_BG if better else C_RED_BG)
                        cell_text = f"{fmt.format(val)}\n({dfmt.format(delta)})"
                        txt_color = C_TEXT if (better or is_best_cell) else "#374151"
                        weight = "bold" if (better or is_best_cell) else "normal"
                    else:
                        bg = C_BEST_BG if is_best_cell else C_NA_BG
                        cell_text = fmt.format(val)
                        txt_color = C_TEXT
                        weight = "bold" if is_best_cell else "normal"

                if is_best_cell:
                    best_rect_spec = (x, y, w, h)

            ax.add_patch(Rectangle(
                (x, y), w, h,
                facecolor=bg, edgecolor=C_GRID, linewidth=0.8, zorder=2
            ))
            ax.text(
                x + w / 2, y + h / 2, cell_text,
                ha="center", va="center", color=txt_color,
                fontsize=8.2, fontweight=weight, linespacing=1.25, zorder=3,
            )

    if best_rect_spec is not None:
        bx, by, bw, bh = best_rect_spec
        ax.add_patch(Rectangle(
            (bx, by), bw, bh,
            facecolor="none", edgecolor=C_BEST_EDGE, linewidth=2.2, zorder=6
        ))


def render_table3_image(
    cv_prefix: str,
    cv_label: str,
    feat_mode: str,
    metric_spec: dict,
    mean_ref: Dict[str, object],
    out_path: Path,
) -> None:
    meta = MODE_META[feat_mode]
    fig, axes = plt.subplots(1, 2, figsize=(18.5, 6.0), gridspec_kw={"wspace": 0.04})
    fig.patch.set_facecolor("white")

    for ax, (model_key, model_label) in zip(axes, MODELS):
        panel_data = load_panel_data(cv_prefix, model_key, feat_mode, metric_spec["col"])
        draw_panel_table(ax, model_label, feat_mode, panel_data, metric_spec)

    fig.suptitle(
        f"{cv_label}: Modality Fusion Ablation ({meta['title_tag']}) \u2014 {metric_spec['title_suffix']}",
        fontsize=13, fontweight="bold", color=C_TEXT, y=0.965,
    )

    # Option A: Shared Null (Mean DOY) Baseline banner spanning both panels
    fig.text(
        0.5, 0.895, str(mean_ref["banner_text"]),
        ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1f3a60",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.9),
    )

    footnote = (
        f"Top row shows standalone {meta['base_word']} Baselines (B1: Spatial, B2: GDD, B3: AGDD, B4: NDVI, B5: All). "
        "Fusion cells (M2\u2013M6) show Metric (\u0394 vs. matched Baseline B1\u2013B5); M1 shows standalone FM performance.\n"
        "Green = FM improves over matched Baseline; Red = worsens; bold border = best FM cell per model panel."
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

    parser = argparse.ArgumentParser(description="Render Table 3 styled Modality Fusion Ablation images.")
    parser.add_argument(
        "--cv",
        choices=["NESTED_LOYOCV", "LOYOCV"],
        default="NESTED_LOYOCV",
        help="CV scheme prefix (default: NESTED_LOYOCV).",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "unreduced", "pca_unreduced", "reduced", "pca_reduced"],
        default="all",
        help="Feature mode to render, or 'all' for all four modes (default: all).",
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
        RESULTS_ROOT = dataset_subdir

    dataset_name = RESULTS_ROOT.name
    OUT_DIR = RESULTS_ROOT / "comparison_tables" / "table3_modality_ablation"

    cv_label = build_cv_label(RESULTS_ROOT, args.cv, args.cv_years, args.test_years)
    tag = args.cv.lower()
    modes_to_run = list(MODE_META.keys()) if args.mode == "all" else [args.mode]

    cv_out_dir = OUT_DIR / tag
    cv_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading results : {RESULTS_ROOT}")
    print(f"Reading dataset : {args.data_root / dataset_name}")
    print(f"Writing tables  : {cv_out_dir}")

    # Compute Mean DOY Baseline once (wrap string overrides in lists for parse_year_tokens)
    mean_ref = compute_mean_baseline(
        cv_prefix=args.cv,
        resolved_results_root=RESULTS_ROOT,
        dataset_name=dataset_name,
        data_root=args.data_root,
        cv_years_override=[args.cv_years] if args.cv_years else None,
        test_years_override=[args.test_years] if args.test_years else None,
    )

    for feat_mode in modes_to_run:
        for metric_spec in METRIC_SPECS:
            out_file = cv_out_dir / f"table3_{tag}_{feat_mode}_{metric_spec['key']}.{IMAGE_EXT}"
            render_table3_image(args.cv, cv_label, feat_mode, metric_spec, mean_ref, out_file)


if __name__ == "__main__":
    main()
