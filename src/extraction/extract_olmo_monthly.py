"""CLI for OlmoEarth v1.3 sub-annual/monthly chip download (Stage 1) and GPU inference (Stage 2).

Typical workflow:
  1) Download 12-month 32x32 GEE chips once (can run in phenology-fm or phenology-olmo):
       python -u -m src.extraction.extract_olmo_monthly --download --limit 50
       python -u -m src.extraction.extract_olmo_monthly --download --workers 16 --overwrite
  2) Encode monthly and/or expanding-window Parquets (in phenology-olmo):
       python -u -m src.extraction.extract_olmo_monthly --encode --mode both --batch-size 32
       # Optional subset smoke test (e.g., Jan & Apr only):
       python -u -m src.extraction.extract_olmo_monthly --encode --mode both --months 1,4 --batch-size 8
"""

import argparse
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.extraction.embeddings import (
    S1_NODATA,
    S2_NODATA,
    _log,
    extract_olmoearth_raw_chips,
)

# Default paths
DEFAULT_STUDY_FOLDER = Path("modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31")
DEFAULT_MODELING_CSV = DEFAULT_STUDY_FOLDER / "curated_for_modeling.csv"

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
):
    """Package numpy chip batches into a normalized MaskedOlmoEarthSample on GPU.

    Args:
        s2_batch: (B, T, 12, H, W) int16 Sentinel-2 L2A chips
        s1_batch: (B, T, 2, H, W) float32 Sentinel-1 IW GRD chips (in dB from GEE)
        year: calendar year for timestamp encoding
        start_month: 1-based first month in the slice (1..12)
        end_month: 1-based last month in the slice (inclusive, 1..12)
        normalizer: OlmoEarth Normalizer(Strategy.COMPUTED)
        device: torch.device("cuda") or torch.device("cpu")
    """
    import torch
    from olmoearth_pretrain.data.constants import Modality
    from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue

    B, T, _, H, W = s2_batch.shape

    # OlmoEarth expects channel-last spatiotemporal arrays shaped (B, H, W, T, C)
    s2_hw = np.transpose(s2_batch, (0, 3, 4, 1, 2)).astype(np.float32)
    s1_hw = np.transpose(s1_batch, (0, 3, 4, 1, 2)).astype(np.float32)

    # Detect pixels that were masked/empty in GEE using our explicit nodata sentinels
    s2_missing = np.all(s2_hw == S2_NODATA, axis=-1)  # (B, H, W, T)
    s1_missing = np.any(s1_hw <= S1_NODATA + 1.0, axis=-1) | ~np.isfinite(s1_hw).all(axis=-1)

    # Replace sentinels before normalizing, apply per-modality normalization, then re-zero missing pixels
    s2_hw = np.where(s2_missing[..., None], 0.0, s2_hw)
    s1_hw = np.where(s1_missing[..., None], 0.0, s1_hw)

    s2_norm = normalizer.normalize(Modality.SENTINEL2_L2A, s2_hw).astype(np.float32)
    s1_norm = normalizer.normalize(Modality.SENTINEL1, s1_hw).astype(np.float32)

    s2_norm = np.where(s2_missing[..., None], 0.0, s2_norm)
    s1_norm = np.where(s1_missing[..., None], 0.0, s1_norm)

    # Build OlmoEarth mask tensors:
    #   ONLINE_ENCODER -> valid token fed to the encoder
    #   MISSING        -> ignored cleanly by OlmoEarth's attention mask
    # S2 L2A has 3 band sets (10m, 20m, 60m); S1 has 1 band set (VV+VH).
    s2_mask_1 = np.where(s2_missing, MaskValue.MISSING.value, MaskValue.ONLINE_ENCODER.value)
    s2_mask = np.repeat(s2_mask_1[..., None], 3, axis=-1)  # (B, H, W, T, 3)

    s1_mask_1 = np.where(s1_missing, MaskValue.MISSING.value, MaskValue.ONLINE_ENCODER.value)
    s1_mask = s1_mask_1[..., None]                        # (B, H, W, T, 1)

    # Timestamps tensor shape: (B, T, 3) = [day_of_month (0-indexed), month (0-indexed), year]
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

    return MaskedOlmoEarthSample(
        sentinel2_l2a=torch.from_numpy(s2_norm).to(device),
        sentinel2_l2a_mask=torch.from_numpy(s2_mask).long().to(device),
        sentinel1=torch.from_numpy(s1_norm).to(device),
        sentinel1_mask=torch.from_numpy(s1_mask).long().to(device),
        timestamps=torch.from_numpy(timestamps).long().to(device),
    )


def _encode_slice(
    encoder,
    normalizer,
    device,
    npz_files: List[Path],
    df_base: pd.DataFrame,
    start_m: int,
    end_m: int,
    tag: str,
    batch_size: int = 32,
    patch_size: int = 2,
    location_query_patch_size: int = 1,
    embed_key: str = "student_location_tokens",
) -> np.ndarray:
    """Run GPU inference for one temporal slice [start_m..end_m] across all yearly chip files."""
    import torch

    emb_by_row: Dict[int, np.ndarray] = {}
    emb_dim = None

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
                )

                out = encoder(
                    sample,
                    fast_pass=True,
                    patch_size=patch_size,
                    location_query_patch_size=location_query_patch_size,
                )
                proj_np = out[embed_key].detach().cpu().numpy()

                if emb_dim is None:
                    emb_dim = proj_np.shape[-1]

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

    if emb_dim is None:
        raise RuntimeError(f"No valid embeddings were generated for slice '{tag}'.")

    emb_matrix = np.full((len(df_base), emb_dim), np.nan, dtype=np.float32)
    for r_id, vec in emb_by_row.items():
        if r_id in df_base.index:
            emb_matrix[df_base.index.get_loc(r_id)] = vec

    return emb_matrix


def extract_olmo_subannual_embeddings(
    study_folder: Path,
    modeling_csv_path: Path,
    checkpoint_dir: Path,
    mode: str = "both",
    months: Optional[List[int]] = None,
    batch_size: int = 32,
    patch_size: int = 2,
    location_query_patch_size: int = 1,
    embed_key: str = "student_location_tokens",
    save_csv: bool = False,
) -> Dict[str, Path]:
    """Generate monthly and/or expanding-window OlmoEarth Parquets matching PRESTO output structure.

    Produces:
      - curated_for_modeling_with_olmo_monthly_embeddings.parquet   (olmo_m01_* .. olmo_m12_*)
      - curated_for_modeling_with_olmo_expanding_embeddings.parquet (olmo_exp01_* .. olmo_exp12_*)
    """
    import torch
    from olmoearth_pretrain.data.normalize import Normalizer, Strategy

    t_total = time.perf_counter()
    month_list = sorted(months) if months else list(range(1, 13))
    if any(m < 1 or m > 12 for m in month_list):
        raise ValueError(f"Months must be between 1 and 12; got {month_list}")

    df_base = pd.read_csv(modeling_csv_path, sep=";")
    n_obs = len(df_base)
    chip_dir = study_folder / "olmo_raw_chips"
    npz_files = sorted(chip_dir.glob("chips_*.npz"))
    if not npz_files:
        raise FileNotFoundError(
            f"No cached chip files found in {chip_dir}. Run with --download first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_olmoearth_encoder(checkpoint_dir, device)
    normalizer = Normalizer(Strategy.COMPUTED)

    outputs: Dict[str, Path] = {}
    modes_to_run = ["monthly", "expanding"] if mode == "both" else [mode]

    for active_mode in modes_to_run:
        t_mode = time.perf_counter()
        _log(
            f"[OlmoEarth-{active_mode}] Encoding {len(month_list)} window(s) "
            f"(batch_size={batch_size}, patch_size={patch_size})..."
        )
        emb_dfs = []

        for m in month_list:
            t_m = time.perf_counter()
            if active_mode == "monthly":
                start_m, end_m = m, m
                col_prefix = f"olmo_m{m:02d}_"
                tag = f"m{m:02d} (single month)"
            else:
                start_m, end_m = 1, m
                col_prefix = f"olmo_exp{m:02d}_"
                tag = f"exp{m:02d} (Jan..m{m:02d})"

            mat = _encode_slice(
                encoder=encoder,
                normalizer=normalizer,
                device=device,
                npz_files=npz_files,
                df_base=df_base,
                start_m=start_m,
                end_m=end_m,
                tag=tag,
                batch_size=batch_size,
                patch_size=patch_size,
                location_query_patch_size=location_query_patch_size,
                embed_key=embed_key,
            )

            n_valid = int(np.isfinite(mat).all(axis=1).sum())
            cols = [f"{col_prefix}{i}" for i in range(mat.shape[1])]
            emb_dfs.append(pd.DataFrame(mat, columns=cols, index=df_base.index))
            _log(
                f"  -> {tag:22s} | valid={n_valid}/{n_obs} ({100.0 * n_valid / max(n_obs, 1):.1f}%) "
                f"| {time.perf_counter() - t_m:.1f}s"
            )

        df_out = pd.concat([df_base] + emb_dfs, axis=1)
        out_parquet = study_folder / f"curated_for_modeling_with_olmo_{active_mode}_embeddings.parquet"
        df_out.to_parquet(out_parquet, index=False)
        outputs[active_mode] = out_parquet
        _log(
            f"[OlmoEarth-{active_mode}] Saved {df_out.shape[0]}x{df_out.shape[1]} -> "
            f"{out_parquet.name} ({time.perf_counter() - t_mode:.1f}s)"
        )

        if save_csv:
            out_csv = out_parquet.with_suffix(".csv")
            df_out.to_csv(out_csv, sep=";", index=False)
            _log(f"[OlmoEarth-{active_mode}] Also saved CSV -> {out_csv.name}")

    _log(f"[OlmoEarth-GPU] All requested modes finished in {time.perf_counter() - t_total:.1f}s.")
    return outputs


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
        "--mode",
        choices=["monthly", "expanding", "both"],
        default="both",
        help="Write monthly (olmo_m01..12), expanding (olmo_exp01..12), or both Parquet files.",
    )
    parser.add_argument(
        "--months",
        type=str,
        default=None,
        help="Optional comma-separated month list (e.g., 1,2,3,4,5). Defaults to 1..12.",
    )
    parser.add_argument("--save-csv", action="store_true", help="Also write semicolon-delimited CSVs.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument(
        "--location-query-patch-size",
        type=int,
        default=1,
        help="Spatial readout resolution in 10m pixels (1 -> 10m 32x32 grid, 2 -> 20m 16x16 grid).",
    )
    parser.add_argument(
        "--embed-key",
        type=str,
        default="student_location_tokens",
        choices=["student_location_tokens", "location_tokens"],
        help="student_location_tokens (128d, matches Source Coop Zarr) or location_tokens (768d).",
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
        months = [int(x.strip()) for x in args.months.split(",")] if args.months else None
        extract_olmo_subannual_embeddings(
            study_folder=args.study_folder,
            modeling_csv_path=args.modeling_csv,
            checkpoint_dir=args.checkpoint_dir,
            mode=args.mode,
            months=months,
            batch_size=args.batch_size,
            patch_size=args.patch_size,
            location_query_patch_size=args.location_query_patch_size,
            embed_key=args.embed_key,
            save_csv=args.save_csv,
        )

if __name__ == "__main__":
    main()