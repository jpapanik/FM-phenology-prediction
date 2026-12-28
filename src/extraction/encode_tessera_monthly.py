"""Stage 2 (Phase 4): Offline TESSERA v1.1 encoding for monthly & expanding temporal windows.

Reads yearly raw pixel stacks from:
    data/tessera_raw_cache_gee_<dataset_tag>/raw_<YEAR>.npz

Writes Parquet files matching the PRESTO & OlmoEarth schema into --study-folder:
    curated_for_modeling_with_tessera_monthly_embeddings.parquet    (tessera_m01_0..127 .. m12)
    curated_for_modeling_with_tessera_expanding_embeddings.parquet  (tessera_exp01_0..127 .. exp12)
"""

import argparse
import calendar
from collections import defaultdict
from datetime import date
from pathlib import Path
import time
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

# Import build_dim_reducer directly from ssl_model.py to avoid builder.py's unused tessera_embeddings import
from src.extraction._tessera_v11_models.modules import V11TransformerEncoder
from src.extraction._tessera_v11_models.ssl_model import MultimodalBTInferenceModel, build_dim_reducer

# 1. OFFICIAL TESSERA v1.1 CONSTANTS (ucam-eo/tessera branch v1.1)
DEFAULT_STUDY_FOLDER = Path("modeling_data/germany_barw_bbch51_2017-01-01_2025-12-31")
# Note: Defaults target MPC; pass --cache-dir data/tessera_raw_cache_gee --ckpt checkpoints/tessera_v1_1_aws_encoder.pt --source aws for the GEE cache
DEFAULT_CACHE_ROOT = Path("data")
DEFAULT_CKPT_PATH = Path("checkpoints/tessera_v1_1_aws_encoder.pt")

# Valid Sentinel-2 SCL classes: Vegetation(4), Bare(5), Water(6), Unclass(7), Cirrus(10), Snow(11)
SCL_VALID_CLASSES = np.array([4, 5, 6, 7, 10, 11], dtype=np.uint8)
# Multiples of 8 from 8..256 matching TESSERA v1.1's fixed sequence-length buckets
NUM_OBS_BUCKETS = tuple(range(8, 257, 8))
EMBED_DIM = 128
# Self-supervised / training-only layer prefixes stripped before loading into the inference model
TRAINING_ONLY_PREFIXES = ("projector", "prediction_head", "head", "classifier")

# Provider-specific channel means and stds; must match the checkpoint being loaded ('mpc' vs 'aws')
NORM_STATS = {
    "mpc": {
        "s2_mean": np.array(
            [2683.4553, 2223.3630, 2432.0950, 3633.1970, 3602.1755,
             3006.4324, 3400.2710, 3515.6392, 2456.9163, 1983.8783],
            dtype=np.float32,
        ),
        "s2_std": np.array(
            [2739.5217, 2846.2993, 2690.8250, 2290.0439, 2088.8970,
             2673.1106, 2381.4521, 2229.5225, 1601.0942, 1495.3545],
            dtype=np.float32,
        ),
        "s1a_mean": np.array([5588.3291, 3025.6270], dtype=np.float32),
        "s1a_std": np.array([1713.4646, 1693.0471], dtype=np.float32),
        "s1d_mean": np.array([5552.9683, 2955.0520], dtype=np.float32),
        "s1d_std": np.array([1685.5857, 1677.6414], dtype=np.float32),
    },
    "aws": {
        "s2_mean": np.array(
            [2793.6589, 2356.7776, 2551.0496, 3741.9229, 3713.7844,
             3120.1997, 3516.3342, 3637.0342, 2501.0283, 2038.1504],
            dtype=np.float32,
        ),
        "s2_std": np.array(
            [2810.0093, 2933.8835, 2755.6360, 2344.5027, 2145.7986,
             2743.9019, 2438.8601, 2286.5977, 1680.7367, 1585.5529],
            dtype=np.float32,
        ),
        "s1a_mean": np.array([5697.0859, 2838.6687], dtype=np.float32),
        "s1a_std": np.array([1671.3737, 1789.4116], dtype=np.float32),
        "s1d_mean": np.array([5759.1367, 2873.2854], dtype=np.float32),
        "s1d_std": np.array([1583.2858, 1747.8390], dtype=np.float32),
    },
}

# 2. MODEL LOADING & PREPROCESSING HELPERS
def load_v11_model(ckpt_path: Path, device: torch.device) -> MultimodalBTInferenceModel:
    """Build exact TESSERA v1.1 dual-Transformer architecture and load weights."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"TESSERA checkpoint not found: {ckpt_path}")

    # Instantiate separate Transformer encoders for Sentinel-2 (10 bands) and Sentinel-1 (2 pols)
    s2_backbone = V11TransformerEncoder(
        band_num=10, latent_dim=192, nhead=4, num_encoder_layers=4,
        dim_feedforward=2048, dropout=0.1, max_seq_len=256,
    )
    s1_backbone = V11TransformerEncoder(
        band_num=2, latent_dim=192, nhead=4, num_encoder_layers=4,
        dim_feedforward=2048, dropout=0.1, max_seq_len=256,
    )
    dim_reducer = build_dim_reducer(latent_dim=192, active_backbones=2, repr_dim=192)
    model = MultimodalBTInferenceModel(
        s2_backbone=s2_backbone,
        s1_backbone=s1_backbone,
        dim_reducer=dim_reducer,
        fusion_method="concat",
    )

    # Load weights onto CPU first so checkpoint inspection works regardless of GPU availability
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_key = "model_state" if "model_state" in ckpt else "model_state_dict"
    raw_state = ckpt[state_key]

    # Strip torch.compile wrapper prefix ('_orig_mod.') and discard training-only projection/classifier heads
    cleaned = {}
    dropped = 0
    for k, v in raw_state.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        if any(k.startswith(p) for p in TRAINING_ONLY_PREFIXES):
            dropped += 1
            continue
        cleaned[k] = v

    # Require an exact architectural match after stripping training-only keys
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(
        f"Loaded {ckpt_path.name} on {device} | kept={len(cleaned)}, "
        f"dropped_train_heads={dropped}, missing={len(missing)}, unexpected={len(unexpected)}"
    )
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch! missing={missing[:5]}, unexpected={unexpected[:5]}")

    # Freeze parameters and zero all TransformerEncoderLayer dropouts for deterministic SDPA inference
    for p in model.parameters():
        p.requires_grad = False
    for mod in model.modules():
        if isinstance(mod, torch.nn.TransformerEncoderLayer):
            mod.dropout.p = 0.0
            mod.dropout1.p = 0.0
            mod.dropout2.p = 0.0
            mod.self_attn.dropout = 0.0

    return model.to(device).eval()


def pick_bucket_size(n_obs: int) -> int:
    """Select smallest TESSERA v1.1 sequence-length bucket >= n_obs."""
    for b in NUM_OBS_BUCKETS:
        if n_obs <= b:
            return b
    # Cap sequences longer than max bucket (256) down to 256
    return NUM_OBS_BUCKETS[-1]


def build_resample_indices(n_obs: int, target_len: int) -> np.ndarray:
    """Deterministic midpoint resampling matching TESSERA v1.1 inference."""
    if n_obs == target_len:
        return np.arange(n_obs, dtype=np.int64)
    # Partition [0, n_obs] into target_len equal bins and sample the index at each bin's midpoint
    edges = np.linspace(0.0, float(n_obs), target_len + 1)
    midpoints = (edges[:-1] + edges[1:]) * 0.5
    return np.clip(np.floor(midpoints).astype(np.int64), 0, n_obs - 1)


def s1_linear_to_i16_db(vv_vh: np.ndarray) -> np.ndarray:
    """Convert linear S1 RTC backscatter to TESSERA v1.1 scaled int16 dB representation."""
    out = np.zeros_like(vv_vh, dtype=np.int16)
    valid = np.isfinite(vv_vh) & (vv_vh > 0.0)
    if np.any(valid):
        # Match TESSERA v1.1 quantization: (20*log10(linear) + 50) * 200 clamped to int16 [0, 32767]
        scaled = (20.0 * np.log10(vv_vh[valid]) + 50.0) * 200.0
        out[valid] = np.clip(scaled, 0.0, 32767.0).astype(np.int16)
    return out


def month_doy_bounds(year: int, start_month: int, end_month: int) -> Tuple[int, int]:
    """Return inclusive (start_doy, end_doy) for calendar months [start_month..end_month]."""
    # Handles leap years automatically via datetime.date and calendar.monthrange
    d_start = date(year, start_month, 1).timetuple().tm_yday
    last_day = calendar.monthrange(year, end_month)[1]
    d_end = date(year, end_month, last_day).timetuple().tm_yday
    return d_start, d_end


def build_station_window_arrays(
    npz_data: Dict[str, np.ndarray],
    st_idx: int,
    doy_lo: int,
    doy_hi: int,
    stats: Dict[str, np.ndarray],
    source: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, int]:
    """Slice one station to [doy_lo, doy_hi] and build normalized (T_s2, 11) and (T_s1, 3) arrays."""
    # --- Sentinel-2 ---
    # Slice station's CSR segment, then filter by temporal window and valid SCL classes
    s0, s1 = int(npz_data["s2_offsets"][st_idx]), int(npz_data["s2_offsets"][st_idx + 1])
    doy_s2_all = npz_data["s2_doy"][s0:s1]
    scl_all = npz_data["s2_scl"][s0:s1]
    s2_mask = (doy_s2_all >= doy_lo) & (doy_s2_all <= doy_hi) & np.isin(scl_all, SCL_VALID_CLASSES)

    bands = npz_data["s2_bands"][s0:s1][s2_mask].astype(np.float32, copy=True)
    doy_s2 = doy_s2_all[s2_mask].astype(np.float32)

    # For unharmonized MPC scenes with ESA baseline >= 4.0, remove the +1000 BOA reflectance offset
    # (GEE S2_SR_HARMONIZED stores baseline=0.0 so it is skipped even if source == 'mpc')
    if source == "mpc" and len(bands) > 0:
        baseline = npz_data["s2_baseline"][s0:s1][s2_mask]
        owed = baseline >= 4.0
        if np.any(owed):
            sub = bands[owed]
            np.subtract(sub, 1000.0, out=sub, where=(sub >= 1000.0))
            bands[owed] = sub

    # --- Sentinel-1 (per-orbit scaling & normalization BEFORE concatenation) ---
    # Process ascending orbit with ascending-specific mean/std
    a0, a1 = int(npz_data["s1_asc_offsets"][st_idx]), int(npz_data["s1_asc_offsets"][st_idx + 1])
    a_doy_all = npz_data["s1_asc_doy"][a0:a1]
    a_mask = (a_doy_all >= doy_lo) & (a_doy_all <= doy_hi)
    asc_i16 = s1_linear_to_i16_db(npz_data["s1_asc_vv_vh"][a0:a1][a_mask])
    asc_valid = np.any(asc_i16 != 0, axis=-1)
    asc_norm = (asc_i16[asc_valid].astype(np.float32) - stats["s1a_mean"]) / (stats["s1a_std"] + 1e-9)
    asc_doy = a_doy_all[a_mask][asc_valid].astype(np.float32)

    # Process descending orbit with descending-specific mean/std
    d0, d1 = int(npz_data["s1_desc_offsets"][st_idx]), int(npz_data["s1_desc_offsets"][st_idx + 1])
    d_doy_all = npz_data["s1_desc_doy"][d0:d1]
    d_mask = (d_doy_all >= doy_lo) & (d_doy_all <= doy_hi)
    desc_i16 = s1_linear_to_i16_db(npz_data["s1_desc_vv_vh"][d0:d1][d_mask])
    desc_valid = np.any(desc_i16 != 0, axis=-1)
    desc_norm = (desc_i16[desc_valid].astype(np.float32) - stats["s1d_mean"]) / (stats["s1d_std"] + 1e-9)
    desc_doy = d_doy_all[d_mask][desc_valid].astype(np.float32)

    # Merge normalized ascending and descending streams into a single Sentinel-1 sequence
    merged_s1 = np.concatenate([asc_norm, desc_norm], axis=0)
    merged_s1_doy = np.concatenate([asc_doy, desc_doy], axis=0)

    n_s2 = len(bands)
    n_s1 = len(merged_s1)
    if n_s2 == 0 and n_s1 == 0:
        return None, None, 0, 0

    # Resample and standardize S2 into (T_s2, 11): 10 normalized bands + raw DOY channel
    t_s2 = pick_bucket_size(n_s2)
    s2_arr = np.zeros((t_s2, 11), dtype=np.float32)
    if n_s2 > 0:
        idx_s2 = build_resample_indices(n_s2, t_s2)
        s2_arr[:, :10] = (bands[idx_s2] - stats["s2_mean"]) / (stats["s2_std"] + 1e-9)
        s2_arr[:, 10] = doy_s2[idx_s2]

    # Resample S1 into (T_s1, 3): 2 normalized VV/VH channels + raw DOY channel
    t_s1 = pick_bucket_size(n_s1)
    s1_arr = np.zeros((t_s1, 3), dtype=np.float32)
    if n_s1 > 0:
        idx_s1 = build_resample_indices(n_s1, t_s1)
        s1_arr[:, :2] = merged_s1[idx_s1]
        s1_arr[:, 2] = merged_s1_doy[idx_s1]

    return s2_arr, s1_arr, n_s2, n_s1


# 3. BUCKET-BATCHED WINDOW ENCODING
@torch.no_grad()
def encode_year_window(
    model: MultimodalBTInferenceModel,
    npz_data: Dict[str, np.ndarray],
    year: int,
    start_month: int,
    end_month: int,
    stats: Dict[str, np.ndarray],
    source: str,
    device: torch.device,
    batch_size: int = 128,
    nan_if_no_s2: bool = False,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Encode all cached stations for one (year, start_month..end_month) window via bucket batching."""
    n_stations = len(npz_data["lats"])
    out_embs = np.full((n_stations, EMBED_DIM), np.nan, dtype=np.float32)
    doy_lo, doy_hi = month_doy_bounds(year, start_month, end_month)

    # Group stations sharing the exact same (T_s2, T_s1) bucket pair so they stack cleanly into batches
    buckets: Dict[Tuple[int, int], List[Tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
    counts = {"valid": 0, "no_s2": 0, "no_s1": 0, "no_both": 0}

    for i in range(n_stations):
        s2_arr, s1_arr, n_s2, n_s1 = build_station_window_arrays(
            npz_data, i, doy_lo, doy_hi, stats, source
        )
        # Skip stations missing both sensors (embedding remains NaN)
        if n_s2 == 0 and n_s1 == 0:
            counts["no_both"] += 1
            continue
        if n_s2 == 0:
            counts["no_s2"] += 1
            # Optionally leave cloud-blanked windows as NaN rather than encoding S1-only
            if nan_if_no_s2:
                continue
        if n_s1 == 0:
            counts["no_s1"] += 1

        buckets[(s2_arr.shape[0], s1_arr.shape[0])].append((i, s2_arr, s1_arr))

    # Run batched forward passes per (T_s2, T_s1) bucket shape and scatter embeddings back to station indices
    for (_, _), items in buckets.items():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            idxs = [c[0] for c in chunk]
            s2_b = torch.from_numpy(np.stack([c[1] for c in chunk], axis=0)).to(device)
            s1_b = torch.from_numpy(np.stack([c[2] for c in chunk], axis=0)).to(device)

            # Slice first 128 dims of the 192-d representation output to match standard TESSERA embeddings
            preds = model(s2_b, s1_b)[:, :EMBED_DIM].detach().cpu().numpy().astype(np.float32)
            out_embs[idxs] = preds
            counts["valid"] += len(idxs)

    return out_embs, counts

# 4. MAIN ORCHESTRATION & PARQUET EXPORT
def _parse_months_arg(months_arg: Optional[str]) -> List[int]:
    if not months_arg:
        return list(range(1, 13))
    return sorted({int(m.strip()) for m in months_arg.split(",") if m.strip()})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2 (Phase 4): Encode cached GEE raw pixels into TESSERA monthly & expanding Parquets."
    )
    parser.add_argument("--study-folder", type=Path, default=DEFAULT_STUDY_FOLDER)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Raw .npz cache folder. Default: auto-derived as data/tessera_raw_cache_gee_<dataset_tag>.",
    )
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT_PATH)
    parser.add_argument("--source", choices=["mpc", "aws"], default="aws")
    parser.add_argument("--mode", choices=["monthly", "expanding", "both"], default="both")
    parser.add_argument(
        "--months",
        type=str,
        default=None,
        help="Optional comma-separated months (e.g., '1,4,12') for fast smoke tests. Default: 1..12.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--nan-if-no-s2",
        action="store_true",
        help="Leave embedding as NaN if a window has 0 valid S2 pixels (default: encode using S1 + zeroed S2).",
    )
    args = parser.parse_args()

    if args.cache_dir is None:
        dataset_tag = re.sub(r"_\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}$", "", args.study_folder.name)
        args.cache_dir = DEFAULT_CACHE_ROOT / f"tessera_raw_cache_gee_{dataset_tag}"

    print(f"Study folder: {args.study_folder}")
    print(f"Cache dir   : {args.cache_dir}")
    print(f"Checkpoint  : {args.ckpt} (source={args.source})")


    # Load base modeling table and keep rows from 2017 onward (matching cached satellite coverage)
    csv_path = args.study_folder / "curated_for_modeling.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find base dataset CSV: {csv_path}")

    df = pd.read_csv(csv_path, sep=";")
    df["Year"] = df["Year"].astype(int)
    df = df[df["Year"] >= 2017].reset_index(drop=True)
    n_rows = len(df)
    years = sorted(df["Year"].unique().tolist())
    months = _parse_months_arg(args.months)

    # Pre-index base CSV rows by (Year, round(Lat, 6), round(Lon, 6)) for exact 1-to-1 alignment
    # Maps each unique station-year to a list of row indices (handles multiple observations at identical coordinates)
    row_index_by_key: Dict[Tuple[int, float, float], List[int]] = defaultdict(list)
    for row_idx, (yr, lat, lon) in enumerate(zip(df["Year"], df["Latitude"], df["Longitude"])):
        row_index_by_key[(int(yr), round(float(lat), 6), round(float(lon), 6))].append(row_idx)

    # Determine unique (start_m, end_m) windows to run (m01 and exp01 share (1, 1))
    windows_needed: List[Tuple[int, int]] = []
    if args.mode in ("monthly", "both"):
        for m in months:
            if (m, m) not in windows_needed:
                windows_needed.append((m, m))
    if args.mode in ("expanding", "both"):
        for m in months:
            if (1, m) not in windows_needed:
                windows_needed.append((1, m))

    # Select GPU automatically when available; load checkpoint and matching normalization stats once
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = NORM_STATS[args.source]
    model = load_v11_model(args.ckpt, device)

    # Allocate output arrays per unique (start_m, end_m) window (initialized to NaN for missing years/stations)
    window_arrays: Dict[Tuple[int, int], np.ndarray] = {
        w: np.full((n_rows, EMBED_DIM), np.nan, dtype=np.float32) for w in windows_needed
    }
    window_stats: Dict[Tuple[int, int], Dict[str, int]] = {
        w: {"valid": 0, "no_s2": 0, "no_s1": 0, "no_both": 0} for w in windows_needed
    }

    t0 = time.perf_counter()
    loaded_years = 0
    for yr in years:
        npz_path = args.cache_dir / f"raw_{yr}.npz"
        if not npz_path.exists():
            print(f"[Warning] Missing raw cache for {yr}: {npz_path} (rows will remain NaN)")
            continue

        loaded_years += 1
        # Read all arrays into memory and close the zip file handle immediately
        with np.load(npz_path) as f:
            npz_data = {k: f[k] for k in f.files}

        lats = npz_data["lats"]
        lons = npz_data["lons"]
        # Resolve each cached station index back to its matching row(s) in the base CSV
        station_row_lists = [
            row_index_by_key.get((yr, round(float(la), 6), round(float(lo), 6)), [])
            for la, lo in zip(lats, lons)
        ]

        ty = time.perf_counter()
        for w in windows_needed:
            embs, cnt = encode_year_window(
                model=model,
                npz_data=npz_data,
                year=yr,
                start_month=w[0],
                end_month=w[1],
                stats=stats,
                source=args.source,
                device=device,
                batch_size=args.batch_size,
                nan_if_no_s2=args.nan_if_no_s2,
            )
            # Broadcast each station's embedding to all CSV rows sharing that (year, lat, lon)
            arr = window_arrays[w]
            for st_idx, target_rows in enumerate(station_row_lists):
                if target_rows:
                    arr[target_rows] = embs[st_idx]
            for k in cnt:
                window_stats[w][k] += cnt[k]

        print(f"Encoded year {yr} ({len(lats)} unique stations, {len(windows_needed)} windows) in {time.perf_counter() - ty:.1f}s")

    if loaded_years == 0:
        raise FileNotFoundError(f"No raw_<YEAR>.npz files found in {args.cache_dir}")

    # Coverage summary across all loaded years for each encoded window
    print(f"\nFinished encoding {loaded_years}/{len(years)} year(s) in {time.perf_counter() - t0:.1f}s:")
    for w in windows_needed:
        tag = f"m{w[0]:02d}" if w[0] == w[1] else f"exp{w[1]:02d}"
        c = window_stats[w]
        print(
            f"  {tag:5s} ({w[0]:02d}..{w[1]:02d}) | valid_stations={c['valid']:4d} "
            f"| no_s2={c['no_s2']:4d} | no_s1={c['no_s1']:3d} | no_both={c['no_both']:3d}"
        )

    # Export Parquet files matching PRESTO & OlmoEarth schema (build dict first to avoid DataFrame fragmentation)
    if args.mode in ("monthly", "both"):
        col_blocks = {}
        for m in months:
            mat = window_arrays[(m, m)]
            for d in range(EMBED_DIM):
                col_blocks[f"tessera_m{m:02d}_{d}"] = mat[:, d]
        df_mon = pd.concat([df, pd.DataFrame(col_blocks, index=df.index)], axis=1)
        out_mon = args.study_folder / "curated_for_modeling_with_tessera_monthly_embeddings.parquet"
        df_mon.to_parquet(out_mon, index=False)
        print(f"\nSaved monthly Parquet   : {out_mon} | shape={df_mon.shape}")

    if args.mode in ("expanding", "both"):
        col_blocks = {}
        for m in months:
            mat = window_arrays[(1, m)]
            for d in range(EMBED_DIM):
                col_blocks[f"tessera_exp{m:02d}_{d}"] = mat[:, d]
        df_exp = pd.concat([df, pd.DataFrame(col_blocks, index=df.index)], axis=1)
        out_exp = args.study_folder / "curated_for_modeling_with_tessera_expanding_embeddings.parquet"
        df_exp.to_parquet(out_exp, index=False)
        print(f"Saved expanding Parquet : {out_exp} | shape={df_exp.shape}")


if __name__ == "__main__":
    main()
