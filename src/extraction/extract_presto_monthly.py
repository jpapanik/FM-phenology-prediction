"""Extract monthly (single-month) and expanding-window (Jan..M) PRESTO embeddings from cached GEE inputs."""

import argparse
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_presto_model(device):
    import presto

    default_weights = Path(presto.__file__).resolve().parent.parent / "data" / "default_model.pt"
    if not default_weights.exists():
        _log("[PRESTO] Downloading default_model.pt weights...")
        default_weights.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/nasaharvest/presto/main/data/default_model.pt",
            default_weights,
        )
    _log(f"[PRESTO] Loading pretrained encoder on device={device}...")
    model = presto.Presto.load_pretrained().to(device)
    model.eval()
    return model


def _build_presto_tensors(df_inputs: pd.DataFrame):
    """Build 12-month masked PRESTO tensors matching extract_presto_embeddings() identically."""
    import presto
    from presto.dataops.pipelines.s1_s2_era5_srtm import NORMED_BANDS
    import torch

    n_obs = len(df_inputs)
    _log(f"[PRESTO] Building masked 12-month input tensors for {n_obs} observations...")

    band_to_idx = {name: i for i, name in enumerate(NORMED_BANDS)}
    s2_band_keys = ["B2", "B3", "B4", "B8", "B5", "B6", "B7", "B8A", "B11", "B12"]
    s1_band_keys = ["VV", "VH"]
    era5_band_keys = ["temperature_2m", "total_precipitation"]
    srtm_band_keys = ["elevation", "slope"]

    all_x, all_mask, all_dw = [], [], []
    masked_s2_months = 0

    for _, row in df_inputs.iterrows():
        s2_vals = np.zeros((12, len(s2_band_keys)), dtype=np.float32)
        s1_vals = np.zeros((12, len(s1_band_keys)), dtype=np.float32)
        era5_vals = np.zeros((12, len(era5_band_keys)), dtype=np.float32)

        s2_missing = np.zeros((12, len(s2_band_keys)), dtype=bool)
        s1_missing = np.zeros((12, len(s1_band_keys)), dtype=bool)
        era5_missing = np.zeros((12, len(era5_band_keys)), dtype=bool)

        for m in range(1, 13):
            prefix = f"m{m:02d}_"
            for b_idx, b in enumerate(s2_band_keys):
                val = row.get(f"{prefix}s2_{b}", np.nan)
                if pd.isna(val) or not np.isfinite(float(val)):
                    s2_missing[m - 1, b_idx] = True
                    s2_vals[m - 1, b_idx] = 0.0
                else:
                    s2_vals[m - 1, b_idx] = float(val)

            for b_idx, b in enumerate(s1_band_keys):
                val = row.get(f"{prefix}s1_{b}", np.nan)
                if pd.isna(val) or not np.isfinite(float(val)):
                    s1_missing[m - 1, b_idx] = True
                    s1_vals[m - 1, b_idx] = 0.0
                else:
                    s1_vals[m - 1, b_idx] = float(val)

            t_val = row.get(f"{prefix}temp", np.nan)
            if pd.isna(t_val) or not np.isfinite(float(t_val)):
                era5_missing[m - 1, 0] = True
                era5_vals[m - 1, 0] = 283.15
            else:
                era5_vals[m - 1, 0] = float(t_val)

            p_val = row.get(f"{prefix}precip", np.nan)
            if pd.isna(p_val) or not np.isfinite(float(p_val)):
                era5_missing[m - 1, 1] = True
                era5_vals[m - 1, 1] = 0.0
            else:
                era5_vals[m - 1, 1] = float(p_val)

        elev_val = row.get("m01_elev", np.nan)
        elev_missing = pd.isna(elev_val) or not np.isfinite(float(elev_val))
        elev = 0.0 if elev_missing else float(elev_val)
        srtm_vals = np.tile(np.array([elev, 0.0], dtype=np.float32), (12, 1))

        x, mask, dw = presto.construct_single_presto_input(
            s2=torch.tensor(s2_vals, dtype=torch.float32),
            s2_bands=s2_band_keys,
            s1=torch.tensor(s1_vals, dtype=torch.float32),
            s1_bands=s1_band_keys,
            era5=torch.tensor(era5_vals, dtype=torch.float32),
            era5_bands=era5_band_keys,
            srtm=torch.tensor(srtm_vals, dtype=torch.float32),
            srtm_bands=srtm_band_keys,
        )

        # Native token masking for missing observations
        for m_idx in range(12):
            if s2_missing[m_idx].any():
                masked_s2_months += 1
            for b_idx, b in enumerate(s2_band_keys):
                if s2_missing[m_idx, b_idx] and b in band_to_idx:
                    idx_ch = band_to_idx[b]
                    mask[m_idx, idx_ch] = 1
                    x[m_idx, idx_ch] = 0.0

            if "NDVI" in band_to_idx and (
                s2_missing[m_idx, s2_band_keys.index("B4")]
                or s2_missing[m_idx, s2_band_keys.index("B8")]
            ):
                idx_ndvi = band_to_idx["NDVI"]
                mask[m_idx, idx_ndvi] = 1
                x[m_idx, idx_ndvi] = 0.0

            for b_idx, b in enumerate(s1_band_keys):
                if s1_missing[m_idx, b_idx] and b in band_to_idx:
                    idx_ch = band_to_idx[b]
                    mask[m_idx, idx_ch] = 1
                    x[m_idx, idx_ch] = 0.0

            for b_idx, b in enumerate(era5_band_keys):
                if era5_missing[m_idx, b_idx] and b in band_to_idx:
                    idx_ch = band_to_idx[b]
                    mask[m_idx, idx_ch] = 1
                    x[m_idx, idx_ch] = 0.0

        if elev_missing and "elevation" in band_to_idx:
            idx_el = band_to_idx["elevation"]
            mask[:, idx_el] = 1
            x[:, idx_el] = 0.0
        if "slope" in band_to_idx:
            idx_sl = band_to_idx["slope"]
            mask[:, idx_sl] = 1
            x[:, idx_sl] = 0.0

        all_x.append(x)
        all_mask.append(mask)
        all_dw.append(dw)

    _log(
        f"[PRESTO] Masked {masked_s2_months}/{n_obs * 12} missing Sentinel-2 site-months "
        f"({100.0 * masked_s2_months / max(n_obs * 12, 1):.1f}%)."
    )

    x_tensor = torch.stack(all_x)
    mask_tensor = torch.stack(all_mask)
    dw_tensor = torch.stack(all_dw).long()
    latlon_tensor = torch.tensor(
        df_inputs[["Latitude", "Longitude"]].values.copy(), dtype=torch.float32
    )
    return x_tensor, mask_tensor, dw_tensor, latlon_tensor


def _encode_window(
    model,
    device,
    x_tensor,
    mask_tensor,
    dw_tensor,
    latlon_tensor,
    t_start: int,
    t_end: int,
    start_month: int,
    batch_size: int = 256,
) -> np.ndarray:
    """Encode a temporal slice [t_start:t_end] for all observations in batches."""
    import torch

    n_obs = x_tensor.shape[0]
    num_batches = int(np.ceil(n_obs / batch_size))
    chunks = []

    with torch.no_grad():
        for b in range(num_batches):
            s = b * batch_size
            e = min((b + 1) * batch_size, n_obs)
            emb = model.encoder(
                x_tensor[s:e, t_start:t_end, :].float().to(device),
                dynamic_world=dw_tensor[s:e, t_start:t_end].long().to(device),
                mask=mask_tensor[s:e, t_start:t_end, :].to(device),
                latlons=latlon_tensor[s:e].float().to(device),
                month=start_month,
                eval_task=True,
            )
            if isinstance(emb, tuple):
                emb = emb[0]
            chunks.append(emb.cpu().numpy().astype(np.float32))

    return np.concatenate(chunks, axis=0)


def extract_presto_subannual_embeddings(
    study_folder: Path,
    mode: str = "both",
    months: Optional[List[int]] = None,
    raw_input_path: Optional[Path] = None,
    batch_size: int = 256,
    save_csv: bool = False,
) -> Dict[str, Path]:
    """
    Generate monthly and/or expanding-window PRESTO embeddings from cached GEE inputs.

    Parameters
    ----------
    mode : {"monthly", "expanding", "both"}
        - "monthly": 12 independent single-month 128-d vectors (presto_m01_* .. presto_m12_*).
        - "expanding": 12 causal Jan..M 128-d vectors (presto_exp01_* .. presto_exp12_*).
        - "both": produces both output files in one tensor-building pass.
    """
    import torch

    t_total = time.perf_counter()
    parquet_path = raw_input_path or (study_folder / "presto_raw_inputs_temp.parquet")
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Missing cached raw inputs: {parquet_path}. "
            "Run your annual PRESTO GEE extraction stage first."
        )

    month_list = sorted(months) if months else list(range(1, 13))
    if any(m < 1 or m > 12 for m in month_list):
        raise ValueError(f"Months must be between 1 and 12; got {month_list}")

    _log(f"[PRESTO-Monthly] Loading cached raw inputs: {parquet_path.name}")
    df_inputs = pd.read_parquet(parquet_path)
    n_obs = len(df_inputs)
    base_cols = [c for c in df_inputs.columns if not (c.startswith("m0") or c.startswith("m1"))]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_presto_model(device)
    x_tensor, mask_tensor, dw_tensor, latlon_tensor = _build_presto_tensors(df_inputs)

    outputs: Dict[str, Path] = {}
    modes_to_run = ["monthly", "expanding"] if mode == "both" else [mode]

    for active_mode in modes_to_run:
        t_mode = time.perf_counter()
        _log(f"[PRESTO-{active_mode}] Encoding {len(month_list)} window(s) (batch_size={batch_size})...")
        emb_dfs = []

        for m in month_list:
            t_m = time.perf_counter()
            if active_mode == "monthly":
                # Isolated calendar month m (0-indexed start_month = m - 1)
                mat = _encode_window(
                    model, device, x_tensor, mask_tensor, dw_tensor, latlon_tensor,
                    t_start=m - 1, t_end=m, start_month=m - 1, batch_size=batch_size,
                )
                col_prefix = f"presto_m{m:02d}_"
                tag = f"m{m:02d} (single month)"
            else:
                # Causal cumulative prefix Jan..m (0-indexed start_month = 0)
                mat = _encode_window(
                    model, device, x_tensor, mask_tensor, dw_tensor, latlon_tensor,
                    t_start=0, t_end=m, start_month=0, batch_size=batch_size,
                )
                col_prefix = f"presto_exp{m:02d}_"
                tag = f"exp{m:02d} (Jan..m{m:02d})"

            n_valid = int(np.isfinite(mat).all(axis=1).sum())
            cols = [f"{col_prefix}{i}" for i in range(mat.shape[1])]
            emb_dfs.append(pd.DataFrame(mat, columns=cols, index=df_inputs.index))
            _log(
                f"  -> {tag:22s} | valid={n_valid}/{n_obs} | {time.perf_counter() - t_m:.1f}s"
            )

        df_out = pd.concat([df_inputs[base_cols]] + emb_dfs, axis=1)
        out_parquet = study_folder / f"curated_for_modeling_with_presto_{active_mode}_embeddings.parquet"
        df_out.to_parquet(out_parquet, index=False)
        outputs[active_mode] = out_parquet
        _log(
            f"[PRESTO-{active_mode}] Saved {df_out.shape[0]}x{df_out.shape[1]} -> "
            f"{out_parquet.name} ({time.perf_counter() - t_mode:.1f}s)"
        )

        if save_csv:
            out_csv = out_parquet.with_suffix(".csv")
            df_out.to_csv(out_csv, sep=";", index=False)
            _log(f"[PRESTO-{active_mode}] Also saved CSV -> {out_csv.name}")

    _log(f"[PRESTO-Monthly] All requested modes finished in {time.perf_counter() - t_total:.1f}s.")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract monthly & expanding-window PRESTO embeddings.")
    parser.add_argument("--study-folder", type=Path, required=True)
    parser.add_argument("--mode", choices=["monthly", "expanding", "both"], default="both")
    parser.add_argument(
        "--months",
        type=str,
        default=None,
        help="Optional comma-separated month list (e.g., 1,2,3,4,5). Defaults to 1..12.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--save-csv", action="store_true", help="Also write semicolon-delimited CSVs.")
    args = parser.parse_args()

    months = [int(x.strip()) for x in args.months.split(",")] if args.months else None
    extract_presto_subannual_embeddings(
        study_folder=args.study_folder,
        mode=args.mode,
        months=months,
        batch_size=args.batch_size,
        save_csv=args.save_csv,
    )


if __name__ == "__main__":
    main()