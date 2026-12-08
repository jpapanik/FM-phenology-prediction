"""CLI for OlmoEarth v1.3 sub-annual/monthly chip download (Stage 1) and GPU inference (Stage 2).

Mirrors src/extraction/extract_presto_monthly.py in the phenology-fm-benchmark repository.

Typical workflow:
  1) Download 12-month 32x32 GEE chips once (can run in your base env.yml or env_olmo.yml):
       python -m src.extraction.extract_olmo_monthly --download --limit 50
       python -m src.extraction.extract_olmo_monthly --download --overwrite
  2) Encode any temporal windows on an Anunna GPU node (in env_olmo.yml):
       python -m src.extraction.extract_olmo_monthly --encode --windows jan_dec jan_mar jan_apr jan_may jan_jun
"""

import argparse
from pathlib import Path
import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# Matches your src/extraction/embeddings.py module path
from src.extraction.embeddings import (
    S1_NODATA,
    S2_NODATA,
    _log,
    extract_olmoearth_raw_chips,
)

# Default paths matching your repository layout (modeling_data/<study_name>/)
DEFAULT_STUDY_FOLDER = Path("modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31")
DEFAULT_MODELING_CSV = DEFAULT_STUDY_FOLDER / "curated_for_modeling.csv"

# Temporal windows: window_name -> (start_month_1based, end_month_1based_inclusive)
# - "m01".."m12" allow isolated single-month phenological sensitivity analysis.
WINDOW_PRESETS: Dict[str, Tuple[int, int]] = {
    "jan_feb": (1, 2),
    "jan_mar": (1, 3),
    "jan_apr": (1, 4),
    "jan_may": (1, 5),
    "jan_jun": (1, 6),
    "jan_jul": (1, 7),
    "jan_dec": (1, 12),
    **{f"m{m:02d}": (m, m) for m in range(1, 13)},
}


def load_olmoearth_encoder(checkpoint_dir: Path, device):
    """Load pretrained OlmoEarth v1.3 encoder weights (e.g., cloned from allenai/OlmoEarth-v1_3-Base)."""
    from olmoearth_pretrain.model_loader import load_model_from_path

    if not checkpoint_dir.exists():
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_dir}\n"
            "Clone it first with: git clone https://huggingface.co/allenai/OlmoEarth-v1_3-Base "
            f"{checkpoint_dir}"
        )

    _log(f"[OlmoEarth-GPU] Loading checkpoint from {checkpoint_dir} onto {device}...")
    model = load_model_from_path(checkpoint_dir)
    model.eval()
    encoder = model.encoder.to(device)
    encoder.eval()
    return encoder


def build_batch_sample(
    s2_batch: np.ndarray,
    s1_batch: np.ndarray,
    year: int,
    start_month: int,
    end_month: int,
    normalizer,
    device,
    s1_db_to_linear: bool = False,
):
    """Package numpy chip batches into a normalized MaskedOlmoEarthSample on GPU.

    Args:
        s2_batch: (B, T, 12, H, W) int16 Sentinel-2 L2A chips
        s1_batch: (B, T, 2, H, W) float32 Sentinel-1 IW GRD chips (in dB from GEE)
        year: calendar year for timestamp encoding
        start_month: 1-based first month in the slice (1..12)
        end_month: 1-based last month in the slice (inclusive, 1..12)
        normalizer: OlmoEarth Normalizer(Strategy.PREDEFINED)
        device: torch.device("cuda") or torch.device("cpu")
        s1_db_to_linear: optional toggle if your olmoearth_pretrain commit expects linear S1 backscatter
    """
    import torch
    from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue

    B, T, _, H, W = s2_batch.shape

    # OlmoEarth expects channel-last spatiotemporal tensors shaped (B, H, W, T, C)
    s2_hw = np.transpose(s2_batch, (0, 3, 4, 1, 2)).astype(np.float32)
    s1_hw = np.transpose(s1_batch, (0, 3, 4, 1, 2)).astype(np.float32)

    # Detect pixels that were masked/empty in GEE using our explicit nodata sentinels
    s2_missing = np.all(s2_hw == S2_NODATA, axis=-1)  # (B, H, W, T)
    s1_missing = np.any(s1_hw <= S1_NODATA + 1.0, axis=-1) | ~np.isfinite(s1_hw).all(axis=-1)

    # Optional dB -> linear conversion (only enable if generate_embeddings.ipynb requires linear S1)
    if s1_db_to_linear:
        s1_hw = np.where(s1_missing[..., None], 0.0, np.power(10.0, s1_hw / 10.0))

    # Zero out sentinel values before normalization so -9999 never corrupts normalized tensors
    s2_hw = np.where(s2_missing[..., None], 0.0, s2_hw)
    s1_hw = np.where(s1_missing[..., None], 0.0, s1_hw)

    # Build OlmoEarth mask tensors:
    #   ONLINE_ENCODER -> valid token fed to the encoder
    #   MISSING        -> dropped/ignored cleanly by OlmoEarth's attention mask
    # S2 L2A has 3 band sets (10m, 20m, 60m); S1 has 1 band set (VV+VH).
    s2_mask_1 = np.where(s2_missing, MaskValue.MISSING.value, MaskValue.ONLINE_ENCODER.value)
    s2_mask = np.repeat(s2_mask_1[..., None], 3, axis=-1)  # (B, H, W, T, 3)

    s1_mask_1 = np.where(s1_missing, MaskValue.MISSING.value, MaskValue.ONLINE_ENCODER.value)
    s1_mask = s1_mask_1[..., None]                        # (B, H, W, T, 1)

    # Timestamps tensor shape: (B, T, 3) = [day_of_month (0-indexed), month (0-indexed), year]
    # Day 14 represents mid-month for monthly median composites.
    months_0based = np.arange(start_month - 1, end_month, dtype=np.int64)
    ts_single = np.stack(
        [
            np.full(T, 14, dtype=np.int64),
            months_0based,
            np.full(T, year, dtype=np.int64),
        ],
        axis=-1,
    )
    timestamps = np.broadcast_to(ts_single[None, :, :], (B, T, 3)).copy()

    sample = MaskedOlmoEarthSample(
        sentinel2_l2a=torch.from_numpy(s2_hw),
        sentinel2_l2a_mask=torch.from_numpy(s2_mask).long(),
        sentinel1=torch.from_numpy(s1_hw),
        sentinel1_mask=torch.from_numpy(s1_mask).long(),
        timestamps=torch.from_numpy(timestamps).long(),
    )

    # Apply OlmoEarth's pretrained channel normalization stats, then move tensors to GPU
    sample = normalizer.normalize(sample)
    return sample.to(device)


def encode_window(
    study_folder: Path,
    modeling_csv_path: Path,
    checkpoint_dir: Path,
    window_name: str,
    batch_size: int = 32,
    patch_size: int = 2,
    s1_db_to_linear: bool = False,
) -> Path:
    """Run local GPU inference for one temporal window and write a semicolon-delimited CSV."""
    import torch
    from olmoearth_pretrain.data.normalize import Normalizer, Strategy

    if window_name not in WINDOW_PRESETS:
        raise ValueError(f"Unknown window '{window_name}'. Valid presets: {list(WINDOW_PRESETS)}")

    start_m, end_m = WINDOW_PRESETS[window_name]
    t0 = time.perf_counter()

    df_base = pd.read_csv(modeling_csv_path, sep=";")
    chip_dir = study_folder / "olmo_raw_chips"
    npz_files = sorted(chip_dir.glob("chips_*.npz"))
    if not npz_files:
        raise FileNotFoundError(
            f"No cached chip files found in {chip_dir}. Run with --download first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_olmoearth_encoder(checkpoint_dir, device)
    normalizer = Normalizer(Strategy.PREDEFINED)

    # Store embeddings keyed by original modeling_csv row index for exact alignment
    emb_by_row: Dict[int, np.ndarray] = {}
    emb_dim = None

    _log(
        f"[OlmoEarth-GPU] Encoding window='{window_name}' (months {start_m}..{end_m}) "
        f"| files={len(npz_files)} | batch_size={batch_size} | patch_size={patch_size}"
    )

    with torch.no_grad():
        for npz_path in npz_files:
            year = int(npz_path.stem.split("_")[-1])
            data = np.load(npz_path)
            row_ids = data["row_ids"]
            ok_mask = data["ok_mask"]

            # Strictly slice only [start_m - 1 : end_m] so future months are never seen by the encoder
            s2_yr = data["s2"][:, start_m - 1 : end_m]
            s1_yr = data["s1"][:, start_m - 1 : end_m]
            n_pts = len(row_ids)

            for start in range(0, n_pts, batch_size):
                end = min(start + batch_size, n_pts)
                s2_b = s2_yr[start:end]
                s1_b = s1_yr[start:end]
                ok_b = ok_mask[start:end]

                # Guard against samples where every pixel in both S2 and S1 is missing in this window
                has_any_s2 = np.any(s2_b != S2_NODATA, axis=(1, 2, 3, 4))
                has_any_s1 = np.any(s1_b > S1_NODATA + 1.0, axis=(1, 2, 3, 4))
                valid_in_batch = ok_b & (has_any_s2 | has_any_s1)
                if not np.any(valid_in_batch):
                    continue

                valid_positions = np.flatnonzero(valid_in_batch)
                sample = build_batch_sample(
                    s2_batch=s2_b[valid_positions],
                    s1_batch=s1_b[valid_positions],
                    year=year,
                    start_month=start_m,
                    end_month=end_m,
                    normalizer=normalizer,
                    device=device,
                    s1_db_to_linear=s1_db_to_linear,
                )

                # Forward pass -> project_and_aggregate returns per-pixel (or per-patch) embeddings
                out = encoder(sample, fast_pass=True, patch_size=patch_size)
                projected = encoder.project_and_aggregate(out["tokens_and_masks"])
                proj_np = projected.detach().cpu().numpy()

                if emb_dim is None:
                    emb_dim = proj_np.shape[-1]
                    _log(f"  -> First batch projected tensor shape={proj_np.shape} (embedding dim={emb_dim})")

                # Extract the center pixel matching the exact station coordinate
                if proj_np.ndim == 4:
                    center_y = proj_np.shape[1] // 2
                    center_x = proj_np.shape[2] // 2
                    center_vecs = proj_np[:, center_y, center_x, :]
                elif proj_np.ndim == 2:
                    center_vecs = proj_np
                else:
                    raise RuntimeError(f"Unexpected projected embedding shape: {proj_np.shape}")

                for out_i, batch_i in enumerate(valid_positions):
                    r_id = int(row_ids[start + batch_i])
                    emb_by_row[r_id] = center_vecs[out_i].astype(np.float32)

            _log(f"  -> Finished {year} ({n_pts} obs)")

    if emb_dim is None:
        raise RuntimeError(f"No valid embeddings were generated for window '{window_name}'.")

    # Assemble full embedding matrix aligned to curated_for_modeling.csv
    emb_matrix = np.full((len(df_base), emb_dim), np.nan, dtype=np.float32)
    for r_id, vec in emb_by_row.items():
        if r_id in df_base.index:
            emb_matrix[df_base.index.get_loc(r_id)] = vec

    valid_n = int(np.isfinite(emb_matrix).all(axis=1).sum())
    emb_cols = [f"olmo_{i}" for i in range(emb_dim)]
    df_out = pd.concat(
        [df_base, pd.DataFrame(emb_matrix, columns=emb_cols, index=df_base.index)],
        axis=1,
    )

    out_csv = study_folder / f"curated_for_modeling_with_olmo_{window_name}_embeddings.csv"
    df_out.to_csv(out_csv, sep=";", index=False)
    _log(
        f"[OlmoEarth-GPU] Window '{window_name}' done in {time.perf_counter() - t0:.1f}s | "
        f"valid={valid_n}/{len(df_out)} ({100.0 * valid_n / max(len(df_out), 1):.1f}%) | "
        f"saved -> {out_csv}"
    )
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OlmoEarth v1.3 monthly/sub-annual chip downloader & GPU encoder."
    )
    parser.add_argument("--study-folder", type=Path, default=DEFAULT_STUDY_FOLDER)
    parser.add_argument("--modeling-csv", type=Path, default=DEFAULT_MODELING_CSV)
    parser.add_argument("--download", action="store_true", help="Stage 1: download 32x32 GEE chips.")
    parser.add_argument("--encode", action="store_true", help="Stage 2: run GPU inference from cached chips.")
    parser.add_argument("--gee-project", type=str, default="thesis-phenology")
    parser.add_argument("--chip-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=16, help="Parallel GEE computePixels threads.")
    parser.add_argument("--limit", type=int, default=None, help="Cap total rows for a quick dry-run test.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing yearly chip .npz caches.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints/OlmoEarth-v1_3-Base"),
        help="Local folder containing the Hugging Face OlmoEarth v1.3 checkpoint.",
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        default=["jan_dec", "jan_mar", "jan_apr", "jan_may", "jan_jun"],
        help="One or more presets from WINDOW_PRESETS (e.g. jan_dec jan_apr jan_jun m04 m05).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument(
        "--s1-db-to-linear",
        action="store_true",
        help="Convert GEE Sentinel-1 dB values to linear power before normalization.",
    )
    args = parser.parse_args()

    if not args.download and not args.encode:
        parser.error("Specify at least one stage: --download and/or --encode.")

    if args.download:
        extract_olmoearth_raw_chips(
            study_folder=args.study_folder,
            modeling_csv_path=args.modeling_csv,
            gee_project=args.gee_project,
            chip_size=args.chip_size,
            max_workers=args.workers,
            max_rows=args.limit,
            overwrite=args.overwrite,
        )

    if args.encode:
        for win in args.windows:
            encode_window(
                study_folder=args.study_folder,
                modeling_csv_path=args.modeling_csv,
                checkpoint_dir=args.checkpoint_dir,
                window_name=win,
                batch_size=args.batch_size,
                patch_size=args.patch_size,
                s1_db_to_linear=args.s1_db_to_linear,
            )


if __name__ == "__main__":
    main()