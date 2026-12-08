"""Foundation model embedding extractors: PRESTO, TESSERA, AlphaEarth, and OlmoEarth v1.3."""

from pathlib import Path
import time
from typing import List, Optional, Sequence
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

def _log(msg: str) -> None:
    """Print a timestamped progress message and flush immediately for live logs."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def dequantize_olmo(q: np.ndarray) -> np.ndarray:
    """Dequantize int8 OlmoEarth Zarr embeddings (-128 -> NaN, quadratic signed scaling)."""
    q_arr = np.asarray(q)
    v = np.where(q_arr == -128, np.nan, q_arr).astype("float32")
    return (np.abs(v) / 127.5) ** 2.0 * np.sign(v)


def lonlat_to_utm_zone(lon: float, lat: float) -> int:
    """Map (lon, lat) in WGS84 to UTM zone 1..60 (including Norway/Svalbard exceptions)."""
    if 56.0 <= lat < 64.0 and 3.0 <= lon < 12.0:
        return 32
    if 72.0 <= lat <= 84.0:
        if 0.0 <= lon < 9.0:
            return 31
        if 9.0 <= lon < 21.0:
            return 33
        if 21.0 <= lon < 33.0:
            return 35
        if 33.0 <= lon < 42.0:
            return 37
    return int(np.floor((lon + 180.0) / 6.0)) + 1


def _init_ee(gee_project: str) -> None:
    """Initialize Google Earth Engine with an explicit Cloud project ID."""
    import ee

    try:
        ee.Initialize(project=gee_project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=gee_project)


def extract_presto_raw_inputs(
    study_folder: Path,
    modeling_csv_path: Path,
    gee_project: str = "thesis-phenology",
    min_year: int = 2017,
    gee_batch_size: int = 500,
    scl_keep_codes: Sequence[int] = (4, 5, 6, 7),
    max_cloud_pct: float = 80.0,
) -> Path:
    """Extract 12-month x 15-channel (SCL-masked S2 SR + S1 GRD + ERA5 monthly + NASADEM) GEE inputs."""
    import ee

    t_total = time.perf_counter()
    _init_ee(gee_project)

    df_target = pd.read_csv(modeling_csv_path, sep=";")
    df_target["Year"] = df_target["Year"].astype(int)
    available_years = [y for y in sorted(df_target["Year"].unique()) if y >= min_year]
    n_total = int((df_target["Year"] >= min_year).sum())
    _log(
        f"[PRESTO-GEE] Starting raw input extraction | {n_total} rows | "
        f"years: {available_years} | batch_size={gee_batch_size}"
    )

    s2_bands = ["B2", "B3", "B4", "B8", "B5", "B6", "B7", "B8A", "B11", "B12"]
    s1_bands = ["VV", "VH"]
    dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
    scl_codes = list(scl_keep_codes)

    def _mask_s2_scl(img):
        scl = img.select("SCL")
        clear_mask = scl.remap(scl_codes, [1] * len(scl_codes), 0).eq(1)
        return img.select(s2_bands).updateMask(clear_mask)

    def _get_monthly_composite(year: int, month: int):
        m_str = f"{month:02d}"
        start = f"{year}-{m_str}-01"
        end = f"{year + 1}-01-01" if month == 12 else f"{year}-{month + 1:02d}-01"

        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud_pct))
            .map(_mask_s2_scl)
            .median()
        )
        s1 = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterDate(start, end)
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .select(s1_bands)
            .median()
        )
        era5 = (
            ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
            .filterDate(start, end)
            .select(["temperature_2m", "total_precipitation_sum"], ["era5_temp", "era5_precip"])
            .mean()
        )
        return s2.addBands(s1).addBands(era5).addBands(dem.rename("elevation"))

    all_year_inputs: List[pd.DataFrame] = []
    for y_idx, year in enumerate(available_years, start=1):
        df_year = df_target[df_target["Year"] == year].copy()
        if df_year.empty:
            continue
        t_yr = time.perf_counter()
        print(f"\nGathering monthly satellite rasters for {year}...")
        monthly_bands = []
        band_names: List[str] = []
        for m in range(1, 13):
            comp = _get_monthly_composite(year, m)
            prefix = f"m{m:02d}_"
            channels = [f"s2_{b}" for b in s2_bands] + ["s1_VV", "s1_VH"] + ["temp", "precip", "elev"]
            monthly_bands.append(comp)
            band_names.extend([f"{prefix}{c}" for c in channels])

        year_stack = ee.Image.cat(monthly_bands).rename(band_names)
        features = [
            ee.Feature(ee.Geometry.Point([row["Longitude"], row["Latitude"]]), {"row_id": int(idx)})
            for idx, row in df_year.iterrows()
        ]
        pts_fc = ee.FeatureCollection(features)
        feature_list = pts_fc.toList(pts_fc.size())
        num_batches = int(np.ceil(len(features) / gee_batch_size))
        _log(
            f"[PRESTO-GEE] Year {year} ({y_idx}/{len(available_years)}) | "
            f"{len(features)} pts in {num_batches} batch(es)..."
        )

        sampled_records = []
        for b in range(num_batches):
            t_b = time.perf_counter()
            sub_fc = ee.FeatureCollection(feature_list.slice(b * gee_batch_size, (b + 1) * gee_batch_size))
            sampled = year_stack.reduceRegions(collection=sub_fc, reducer=ee.Reducer.first(), scale=10)
            for feat in sampled.getInfo()["features"]:
                sampled_records.append(feat["properties"])
            _log(
                f"  -> {year} batch {b + 1}/{num_batches} "
                f"({len(sampled_records)}/{len(features)} pts) in {time.perf_counter() - t_b:.1f}s"
            )

        df_sampled = pd.DataFrame(sampled_records).set_index("row_id")
        all_year_inputs.append(df_year.join(df_sampled))
        _log(f"[PRESTO-GEE] Finished {year} in {time.perf_counter() - t_yr:.1f}s")

    df_raw_satellite_inputs = pd.concat(all_year_inputs, axis=0)
    raw_input_path = study_folder / "presto_raw_inputs_temp.parquet"
    df_raw_satellite_inputs.to_parquet(raw_input_path)
    _log(
        f"[PRESTO-GEE] Saved {len(df_raw_satellite_inputs)} rows to {raw_input_path.name} "
        f"in {time.perf_counter() - t_total:.1f}s"
    )
    return raw_input_path


def extract_presto_embeddings(
    study_folder: Path,
    modeling_csv_path: Optional[Path] = None,
    raw_input_path: Optional[Path] = None,
    gee_project: str = "thesis-phenology",
    batch_size: int = 256,
    gee_batch_size: int = 500,
) -> Path:
    """Compute 128-dim PRESTO encoder embeddings with native token masking for missing months/bands."""
    import presto
    from presto.dataops.pipelines.s1_s2_era5_srtm import NORMED_BANDS
    import torch

    t_total = time.perf_counter()
    parquet_path = raw_input_path or (study_folder / "presto_raw_inputs_temp.parquet")
    if not parquet_path.exists():
        if modeling_csv_path is None:
            raise FileNotFoundError(f"Missing {parquet_path} and no modeling_csv_path provided.")
        parquet_path = extract_presto_raw_inputs(
            study_folder=study_folder,
            modeling_csv_path=modeling_csv_path,
            gee_project=gee_project,
            gee_batch_size=gee_batch_size,
        )
    else:
        _log(f"[PRESTO] Using cached raw inputs: {parquet_path.name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import urllib.request

    # Downlaod weights 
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

    df_inputs = pd.read_parquet(parquet_path)
    n_obs = len(df_inputs)
    _log(f"[PRESTO] Building masked input tensors for {n_obs} observations...")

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

        # Explicitly mask missing raw observations instead of feeding fake placeholder values
        for m_idx in range(12):
            if s2_missing[m_idx].any():
                masked_s2_months += 1
            for b_idx, b in enumerate(s2_band_keys):
                if s2_missing[m_idx, b_idx] and b in band_to_idx:
                    idx_ch = band_to_idx[b]
                    mask[m_idx, idx_ch] = 1
                    x[m_idx, idx_ch] = 0.0
            # Presto derives NDVI from B4 and B8 internally; mask NDVI if either band was missing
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
        # Slope is not extracted from NASADEM; mask it so Presto ignores it cleanly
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

    num_batches = int(np.ceil(n_obs / batch_size))
    _log(f"[PRESTO] Running encoder inference in {num_batches} batch(es) (batch_size={batch_size})...")
    t_inf = time.perf_counter()
    all_embeddings = []
    with torch.no_grad():
        for b in range(num_batches):
            start = b * batch_size
            end = min((b + 1) * batch_size, n_obs)
            embeddings = model.encoder(
                x_tensor[start:end].float().to(device),
                dynamic_world=dw_tensor[start:end].long().to(device),
                mask=mask_tensor[start:end].to(device),
                latlons=latlon_tensor[start:end].float().to(device),
                month=0,
                eval_task=True,
            )
            if isinstance(embeddings, tuple):
                embeddings = embeddings[0]
            all_embeddings.append(embeddings.cpu().numpy())
            if (b + 1) % 5 == 0 or (b + 1) == num_batches:
                _log(f"  -> Encoded batch {b + 1}/{num_batches} ({end}/{n_obs} obs)")

    embedding_matrix = np.concatenate(all_embeddings, axis=0)
    n_valid = int(np.isfinite(embedding_matrix).all(axis=1).sum())
    embedding_cols = [f"presto_{i}" for i in range(128)]
    df_presto_features = pd.DataFrame(embedding_matrix, columns=embedding_cols, index=df_inputs.index)
    base_cols = [c for c in df_inputs.columns if not (c.startswith("m0") or c.startswith("m1"))]
    df_final = pd.concat([df_inputs[base_cols], df_presto_features], axis=1)

    out_csv_path = study_folder / "curated_for_modeling_with_presto_embeddings.csv"
    df_final.to_csv(out_csv_path, sep=";", index=False)
    _log(
        f"[PRESTO] Done! Inference={time.perf_counter() - t_inf:.1f}s | "
        f"Total={time.perf_counter() - t_total:.1f}s | "
        f"Valid embeddings={n_valid}/{n_obs} | Saved -> {out_csv_path.name}"
    )
    return out_csv_path


def extract_tessera_embeddings(
    study_folder: Path,
    modeling_csv_path: Path,
    min_year: int = 2017,
    batch_size: int = 50,
) -> Path:
    """Stream 128-dim TESSERA embeddings from GeoTesseraZarr and save enriched CSV."""
    from geotessera import GeoTesseraZarr

    t_total = time.perf.counter()
    df_master = pd.read_csv(modeling_csv_path, sep=";")
    df_master["Year"] = df_master["Year"].astype(int)
    df_tessera_base = df_master[df_master["Year"] >= min_year].copy().reset_index(drop=True)
    years = sorted(df_tessera_base["Year"].unique())
    _log(
        f"[TESSERA] Starting extraction | {len(df_tessera_base)} rows | "
        f"years: {years} | batch_size={batch_size}"
    )

    gt = GeoTesseraZarr()
    tessera_cols = [f"tessera_{i}" for i in range(128)]
    extracted_year_dfs = []
    total_valid = 0

    for y_idx, y in enumerate(years, start=1):
        t_yr = time.perf.counter()
        df_year = df_tessera_base[df_tessera_base["Year"] == y].copy().reset_index(drop=True)
        coords = list(zip(df_year["Longitude"], df_year["Latitude"]))
        n_pts = len(coords)
        num_batches = int(np.ceil(n_pts / batch_size))
        _log(
            f"[TESSERA] Year {y} ({y_idx}/{len(years)}) | "
            f"{n_pts} pts in {num_batches} batch(es)..."
        )

        batch_embs = []
        for b, start_idx in enumerate(range(0, n_pts, batch_size), start=1):
            t_b = time.perf_counter()
            end_idx = min(start_idx + batch_size, n_pts)
            batch_coords = coords[start_idx : start_idx + batch_size]
            arr = gt.sample_points(batch_coords, year=int(y))
            batch_embs.append(arr)
            b_valid = int(np.isfinite(arr).all(axis=1).sum())
            _log(
                f"  -> {y} batch {b}/{num_batches} ({end_idx}/{n_pts} pts) | "
                f"valid={b_valid}/{len(batch_coords)} | {time.perf_counter() - t_b:.1f}s"
            )
        year_arr = np.vstack(batch_embs)
        yr_valid = int(np.isfinite(year_arr).all(axis=1).sum())
        total_valid += yr_valid
        df_emb = pd.DataFrame(year_arr, columns=tessera_cols)
        extracted_year_dfs.append(pd.concat([df_year, df_emb], axis=1))
        _log(
            f"[TESSERA] Finished {y} in {time.perf_counter() - t_yr:.1f}s | "
            f"valid={yr_valid}/{n_pts} ({100.0 * yr_valid / max(n_pts, 1):.1f}%)"
        )

    df_with_tessera = pd.concat(extracted_year_dfs, ignore_index=True)
    enriched_file = study_folder / f"{modeling_csv_path.stem}_with_tessera_embeddings.csv"
    df_with_tessera.to_csv(enriched_file, sep=";", index=False)
    _log(
        f"[TESSERA] Done in {time.perf_counter() - t_total:.1f}s | "
        f"Total valid={total_valid}/{len(df_with_tessera)} | Saved -> {enriched_file.name}"
    )
    return enriched_file


def extract_alphaearth_embeddings(
    study_folder: Path,
    modeling_csv_path: Path,
    gee_project: str = "thesis-phenology",
    min_year: int = 2017,
    gee_batch_size: int = 500,
) -> Path:
    """Extract 64-dim AlphaEarth annual embeddings via GEE and save enriched CSV."""
    import ee

    t_total = time.perf_counter()
    _init_ee(gee_project)

    df_master = pd.read_csv(modeling_csv_path, sep=";")
    df_master["Year"] = df_master["Year"].astype(int)
    df_alpha_base = df_master[df_master["Year"] >= min_year].copy().reset_index(drop=True)
    years = sorted(df_alpha_base["Year"].unique())
    _log(
        f"[AlphaEarth] Starting extraction | {len(df_alpha_base)} rows | "
        f"years: {years} | batch_size={gee_batch_size}"
    )

    alphaearth_ic = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
    alphaearth_bands = [f"A{i:02d}" for i in range(64)]
    extracted_dfs = []

    for y_idx, year in enumerate(years, start=1):
        df_year = df_alpha_base[df_alpha_base["Year"] == year].copy()
        if df_year.empty:
            continue
        t_yr = time.perf_counter()
        annual_mosaic = (
            alphaearth_ic.filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            .select(alphaearth_bands)
            .mosaic()
        )
        features = [
            ee.Feature(ee.Geometry.Point([row["Longitude"], row["Latitude"]]), {"row_id": int(idx)})
            for idx, row in df_year.iterrows()
        ]
        pts_fc = ee.FeatureCollection(features)
        feature_list = pts_fc.toList(pts_fc.size())
        num_batches = int(np.ceil(len(features) / gee_batch_size))
        _log(
            f"[AlphaEarth] Year {year} ({y_idx}/{len(years)}) | "
            f"{len(features)} pts in {num_batches} batch(es)..."
        )

        sampled_records = []
        for b in range(num_batches):
            t_b = time.perf_counter()
            sub_fc = ee.FeatureCollection(feature_list.slice(b * gee_batch_size, (b + 1) * gee_batch_size))
            sampled_sub = annual_mosaic.reduceRegions(collection=sub_fc, reducer=ee.Reducer.first(), scale=10)
            for item in sampled_sub.getInfo()["features"]:
                sampled_records.append(item["properties"])
            _log(
                f"  -> {year} batch {b + 1}/{num_batches} "
                f"({len(sampled_records)}/{len(features)} pts) in {time.perf_counter() - t_b:.1f}s"
            )

        df_sampled = pd.DataFrame(sampled_records)
        if df_sampled.empty:
            _log(f"[AlphaEarth] WARNING: No records returned for {year}.")
            continue
        df_sampled = df_sampled.set_index("row_id").rename(
            columns={f"A{i:02d}": f"alphaearth_{i}" for i in range(64)}
        )
        alpha_cols = [f"alphaearth_{i}" for i in range(64)]
        valid_alpha_cols = [c for c in alpha_cols if c in df_sampled.columns]
        df_joined = df_year.join(df_sampled[valid_alpha_cols])
        yr_valid = int(df_joined[valid_alpha_cols].notna().all(axis=1).sum()) if len(valid_alpha_cols) == 64 else 0
        extracted_dfs.append(df_year.join(df_sampled[valid_alpha_cols]))
        _log(
            f"[AlphaEarth] Finished {year} in {time.perf_counter() - t_yr:.1f}s | "
            f"valid={yr_valid}/{len(df_joined)}"
        )

    if not extracted_dfs:
        raise RuntimeError("AlphaEarth extraction returned no records.")

    df_alphaearth_final = pd.concat(extracted_dfs, axis=0).sort_values(["Year", "DOY"])
    alpha_cols = [f"alphaearth_{i}" for i in range(64)]
    present_cols = [c for c in alpha_cols if c in df_alphaearth_final.columns]
    total_valid = int(df_alphaearth_final[present_cols].notna().all(axis=1).sum()) if len(present_cols) == 64 else 0

    save_path = study_folder / "curated_for_modeling_with_alphaearth_embeddings.csv"
    df_alphaearth_final.to_csv(save_path, sep=";", index=False)
    _log(
        f"[AlphaEarth] Done in {time.perf_counter() - t_total:.1f}s | "
        f"Total valid={total_valid}/{len(df_alphaearth_final)} | Saved -> {save_path.name}"
    )
    return save_path


def extract_olmoearth_embeddings(
    study_folder: Path,
    modeling_csv_path: Path,
    store_url: str = "s3://olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr",
    endpoint: str = "https://data.source.coop",
    n_dims: int = 128,
) -> Path:
    """Sample and dequantize OlmoEarth v1.3 UTM Zarr embeddings and save enriched CSV."""
    from obstore.store import S3Store
    from pyproj import Transformer
    import xarray as xr
    import zarr

    t_total = time.perf_counter()
    zarr.config.set({"array.sharding_coalesce_max_gap_bytes": 0})
    s3 = S3Store.from_url(store_url, endpoint=endpoint, skip_signature=True)
    store = zarr.storage.ObjectStore(s3, read_only=True)

    df_base = pd.read_csv(modeling_csv_path, sep=";")
    df_work = df_base.reset_index(drop=True).copy()
    df_work["_utm_zone"] = [
        lonlat_to_utm_zone(float(lon), float(lat))
        for lon, lat in zip(df_work["Longitude"], df_work["Latitude"])
    ]
    df_work["_year_int"] = df_work["Year"].astype(int)

    utm_zones = sorted(df_work["_utm_zone"].unique().tolist())
    years = sorted(df_work["_year_int"].unique().tolist())
    _log(
        f"[OlmoEarth] Starting extraction | {len(df_work)} rows | "
        f"UTM zones={utm_zones} | years={years}"
    )
    
    emb_matrix = np.full((len(df_work), n_dims), np.nan, dtype="float32")
    for z_idx, (zone_num, df_zone) in enumerate(df_work.groupby("_utm_zone"), start=1):
        t_zone = time.perf_counter()
        group_path = f"utm{zone_num:02d}"
        epsg_code = f"EPSG:326{zone_num:02d}"
        _log(
            f"[OlmoEarth] Zone {group_path} ({z_idx}/{len(utm_zones)}) | "
            f"{len(df_zone)} pts | opening Zarr group..."
        )
        transformer = Transformer.from_crs("EPSG:4326", epsg_code, always_xy=True)
        utm_x, utm_y = transformer.transform(
            df_zone["Longitude"].to_numpy(),
            df_zone["Latitude"].to_numpy(),
        )

        ds = xr.open_zarr(store, group=group_path)
        arr = ds["embeddings"].isel(band=slice(0, n_dims))
        time_is_int = np.issubdtype(arr["time"].dtype, np.integer)

        zone_groups = list(df_zone.groupby("_year_int").groups.items())
        for y_idx, (yr_int, idxs) in enumerate(df_zone.groupby("_year_int").groups.items(), start=1):
            t_yr = time.perf_counter()
            pos_in_zone = df_zone.index.get_indexer(idxs)
            xs = xr.DataArray(utm_x[pos_in_zone], dims="points")
            ys = xr.DataArray(utm_y[pos_in_zone], dims="points")
            time_key = int(yr_int) if time_is_int else str(yr_int)
            sampled_da = arr.sel(time=time_key).sel(x=xs, y=ys, method="nearest").squeeze(drop=True)
            if "points" in sampled_da.dims and "band" in sampled_da.dims:
                sampled_da = sampled_da.transpose("points", "band")
            sampled_q = sampled_da.values
            if sampled_q.ndim == 1:
                sampled_q = sampled_q[None, :]
            deq = dequantize_olmo(sampled_q)
            emb_matrix[idxs, :] = deq
            yr_valid = int(np.isfinite(deq).all(axis=1).sum())
            _log(
                f"  -> {group_path} | year {yr_int} ({y_idx}/{len(zone_groups)}) | "
                f"valid={yr_valid}/{len(idxs)} | {time.perf_counter() - t_yr:.1f}s"
            )

        _log(f"[OlmoEarth] Finished {group_path} in {time.perf_counter() - t_zone:.1f}s")

    total_valid = int(np.isfinite(emb_matrix).all(axis=1).sum())
    emb_cols = [f"olmo_{i}" for i in range(n_dims)]
    df_emb = pd.DataFrame(emb_matrix, columns=emb_cols, index=df_base.index)
    df_out = pd.concat([df_base, df_emb], axis=1)
    out_csv = study_folder / "curated_for_modeling_with_olmo_embeddings.csv"
    df_out.to_csv(out_csv, sep=";", index=False)
    _log(
        f"[OlmoEarth] Done in {time.perf_counter() - t_total:.1f}s | "
        f"Total valid={total_valid}/{len(df_out)} ({100.0 * total_valid / max(len(df_out), 1):.1f}%) | "
        f"Saved -> {out_csv.name}"
    )
    return out_csv

# =============================================================================
# OlmoEarth v1.3 Sub-Annual / Monthly Raw Chip Extraction (Stage 1: GEE -> .npz)
# =============================================================================

# Exact OlmoEarth Sentinel-2 L2A band order (10m: B2,B3,B4,B8 | 20m: B5,B6,B7,B8A,B11,B12 | 60m: B1,B9).
# Note: GEE band names omit leading zeros on single-digit bands (e.g., "B2" instead of "B02").
OLMO_S2_BANDS = ["B2", "B3", "B4", "B8", "B5", "B6", "B7", "B8A", "B11", "B12", "B1", "B9"]
OLMO_S1_BANDS = ["VV", "VH"]

# Explicit sentinel values used when a pixel/month has no valid scenes (e.g., cloudy German winter).
# Stage 2 detects these sentinels and converts them to OlmoEarth's MaskValue.MISSING.
S2_NODATA = 0          # Stored as int16 (valid S2 SR reflectance is > 0)
S1_NODATA = -9999.0    # Stored as float32 (valid S1 dB backscatter is typically -35 to +5 dB)


def _init_ee_highvolume(gee_project: str) -> None:
    """Initialize GEE on the high-volume endpoint, recommended for parallel computePixels calls."""
    import ee

    highvol_url = "https://earthengine-highvolume.googleapis.com"
    try:
        ee.Initialize(project=gee_project, opt_url=highvol_url)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=gee_project, opt_url=highvol_url)


def _build_olmo_year_image(
    year: int,
    region_bounds=None,
    scl_keep_codes: Sequence[int] = (4, 5, 6, 7),
    max_cloud_pct: float = 80.0,
):
    """Build one 168-band GEE Image for a calendar year: 12 months x (12 S2 + 2 S1 bands).

    Uses a fully-masked dummy image merged into each monthly collection instead of
    ee.Algorithms.If(ic.size().gt(0), ...) so GEE never runs global scene counts while still
    guaranteeing all 168 bands exist even for completely empty/cloudy winter months.
    """
    import ee

    scl_codes = list(scl_keep_codes)

    def _mask_s2_scl(img):
        """Keep clear vegetation/bare/water/unclassified pixels (SCL 4, 5, 6, 7) as float32."""
        scl = img.select("SCL")
        clear_mask = scl.remap(scl_codes, [1] * len(scl_codes), 0).eq(1)
        return img.select(OLMO_S2_BANDS).updateMask(clear_mask).toFloat()

    # Fully-masked constant images: ignored by .median() whenever real scenes exist,
    # but preserve all band names if a monthly collection is empty.
    dummy_s2 = (
        ee.Image.constant([0.0] * len(OLMO_S2_BANDS))
        .rename(OLMO_S2_BANDS)
        .toFloat()
        .updateMask(ee.Image(0))
    )
    dummy_s1 = (
        ee.Image.constant([0.0] * len(OLMO_S1_BANDS))
        .rename(OLMO_S1_BANDS)
        .toFloat()
        .updateMask(ee.Image(0))
    )
    dummy_s2_ic = ee.ImageCollection([dummy_s2])
    dummy_s1_ic = ee.ImageCollection([dummy_s1])

    monthly_imgs = []
    band_names: List[str] = []

    for m in range(1, 13):
        start = f"{year}-{m:02d}-01"
        end = f"{year + 1}-01-01" if m == 12 else f"{year}-{m + 1:02d}-01"

        # Sentinel-2 L2A monthly median composite (SCL-masked)
        s2_ic = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud_pct))
        )
        if region_bounds is not None:
            s2_ic = s2_ic.filterBounds(region_bounds)
        s2_ic = s2_ic.map(_mask_s2_scl)
        s2_comp = dummy_s2_ic.merge(s2_ic).median().unmask(S2_NODATA).toFloat()

        # Sentinel-1 IW GRD monthly median composite (VV + VH in dB)
        s1_ic = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterDate(start, end)
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .filter(ee.Filter.eq("instrumentMode", "IW"))
        )
        if region_bounds is not None:
            s1_ic = s1_ic.filterBounds(region_bounds)
        s1_ic = s1_ic.select(OLMO_S1_BANDS).map(lambda img: img.toFloat())
        s1_comp = dummy_s1_ic.merge(s1_ic).median().unmask(S1_NODATA).toFloat()

        monthly_imgs.append(s2_comp.addBands(s1_comp))
        band_names.extend([f"m{m:02d}_s2_{b}" for b in OLMO_S2_BANDS])
        band_names.extend([f"m{m:02d}_s1_{b}" for b in OLMO_S1_BANDS])

    return ee.Image.cat(monthly_imgs).rename(band_names)


def _fetch_single_chip(
    year_img,
    lon: float,
    lat: float,
    chip_size: int = 32,
    scale_m: float = 10.0,
    max_retries: int = 4,
):
    """Fetch one centered (H x W) 12-month chip via GEE computePixels in the point's local UTM CRS."""
    import ee
    from pyproj import Transformer

    # Project station (lon, lat) into its local northern-hemisphere UTM zone (meters)
    utm_zone = lonlat_to_utm_zone(lon, lat)
    epsg_code = f"EPSG:326{utm_zone:02d}"
    transformer = Transformer.from_crs("EPSG:4326", epsg_code, always_xy=True)
    cx, cy = transformer.transform(lon, lat)

    # Place the grid origin so the station sits at the center pixel (chip_size // 2, chip_size // 2).
    # For chip_size=32 at 10m, this gives a 320m x 320m chip with a 16-pixel (160m) margin on all sides.
    half_extent = (chip_size / 2.0) * scale_m
    origin_x = cx - half_extent
    origin_y = cy + half_extent

    request = {
        "expression": year_img,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": chip_size, "height": chip_size},
            "affineTransform": {
                "scaleX": scale_m,
                "shearX": 0.0,
                "translateX": origin_x,
                "shearY": 0.0,
                "scaleY": -scale_m,  # Negative scaleY because image rows go North -> South
                "translateY": origin_y,
            },
            "crsCode": epsg_code,
        },
    }

    # Retry ONLY the GEE network call (so any local parsing error fails fast without wasting retries)
    raw = None
    last_err = None
    for attempt in range(max_retries):
        try:
            raw = ee.data.computePixels(request)
            break
        except Exception as exc:
            last_err = exc
            # Exponential backoff (2s, 4s, 8s, 16s) for transient GEE 429/503 throttling
            time.sleep(2.0 ** (attempt + 1))

    if raw is None:
        raise RuntimeError(f"computePixels failed after {max_retries} retries at ({lon}, {lat}): {last_err}")

    # earthengine-api returns a structured np.ndarray directly for fileFormat="NUMPY_NDARRAY"
    # (handle raw bytes too just in case an older client returns serialized .npy bytes)
    if isinstance(raw, np.ndarray):
        struct_arr = raw
    else:
        struct_arr = np.load(io.BytesIO(raw))

    s2_chip = np.empty((12, len(OLMO_S2_BANDS), chip_size, chip_size), dtype=np.int16)
    s1_chip = np.empty((12, len(OLMO_S1_BANDS), chip_size, chip_size), dtype=np.float32)

    for m in range(1, 13):
        for b_idx, b in enumerate(OLMO_S2_BANDS):
            vals = struct_arr[f"m{m:02d}_s2_{b}"]
            s2_chip[m - 1, b_idx] = np.clip(np.rint(vals), -32768, 32767).astype(np.int16)
        for b_idx, b in enumerate(OLMO_S1_BANDS):
            s1_chip[m - 1, b_idx] = struct_arr[f"m{m:02d}_s1_{b}"].astype(np.float32)

    return s2_chip, s1_chip


def extract_olmoearth_raw_chips(
    study_folder: Path,
    modeling_csv_path: Path,
    gee_project: str = "thesis-phenology",
    min_year: int = 2017,
    chip_size: int = 32,
    max_workers: int = 16,
    max_rows: Optional[int] = None,
    overwrite: bool = False,
) -> Path:
    """Download and cache 12-month 32x32 S2+S1 chips per year for local OlmoEarth GPU inference.

    Saved layout:
        <study_folder>/olmo_raw_chips/chips_<year>.npz
    Each .npz stores:
        - row_ids: original integer row indices from modeling_csv_path
        - lats, lons: station coordinates
        - s2: (N, 12, 12, H, W) int16
        - s1: (N, 12, 2, H, W) float32
        - ok_mask: (N,) bool indicating successful GEE download
    """
    import ee

    t_total = time.perf_counter()
    _init_ee_highvolume(gee_project)

    # Read master modeling CSV; preserve its original row index so Stage 2 aligns rows 1-to-1
    df = pd.read_csv(modeling_csv_path, sep=";")
    df["Year"] = df["Year"].astype(int)
    df = df[df["Year"] >= min_year].copy()
    if max_rows is not None:
        df = df.head(max_rows).copy()

    chip_dir = study_folder / "olmo_raw_chips"
    chip_dir.mkdir(parents=True, exist_ok=True)

    years = sorted(df["Year"].unique().tolist())
    _log(
        f"[OlmoEarth-GEE] Starting {chip_size}x{chip_size} chip extraction | "
        f"{len(df)} rows | years={years} | workers={max_workers}"
    )

    for y_idx, year in enumerate(years, start=1):
        out_npz = chip_dir / f"chips_{year}.npz"
        if out_npz.exists() and not overwrite:
            _log(f"[OlmoEarth-GEE] Skipping {year} (already cached: {out_npz.name}; pass --overwrite to redo)")
            continue

        t_yr = time.perf_counter()
        df_yr = df[df["Year"] == year].copy()
        row_ids = df_yr.index.to_numpy(dtype=np.int64)
        lons = df_yr["Longitude"].to_numpy(dtype=np.float64)
        lats = df_yr["Latitude"].to_numpy(dtype=np.float64)

        n_pts = len(df_yr)
        s2_all = np.full((n_pts, 12, len(OLMO_S2_BANDS), chip_size, chip_size), S2_NODATA, dtype=np.int16)
        s1_all = np.full((n_pts, 12, len(OLMO_S1_BANDS), chip_size, chip_size), S1_NODATA, dtype=np.float32)
        ok_mask = np.zeros(n_pts, dtype=bool)

        # Restrict GEE collections to the bounding box of this year's stations (+0.05 deg buffer)
        year_bounds = ee.Geometry.Rectangle(
            [
                float(lons.min()) - 0.05,
                float(lats.min()) - 0.05,
                float(lons.max()) + 0.05,
                float(lats.max()) + 0.05,
            ]
        )

        # Build the year's 168-band GEE computation graph once, then sample each station chip in parallel
        year_img = _build_olmo_year_image(year, region_bounds=year_bounds)
        _log(f"[OlmoEarth-GEE] Year {year} ({y_idx}/{len(years)}) | fetching {n_pts} chips...")

        completed = 0
        failed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_pos = {
                pool.submit(_fetch_single_chip, year_img, float(lons[i]), float(lats[i]), chip_size): i
                for i in range(n_pts)
            }
            for fut in as_completed(future_to_pos):
                pos = future_to_pos[fut]
                try:
                    s2_c, s1_c = fut.result()
                    s2_all[pos] = s2_c
                    s1_all[pos] = s1_c
                    ok_mask[pos] = True
                except Exception as exc:
                    failed += 1
                    _log(f"  ! Failed row_id={row_ids[pos]} ({lats[pos]:.4f}, {lons[pos]:.4f}): {exc}")

                completed += 1
                if completed % 100 == 0 or completed == n_pts:
                    _log(
                        f"  -> {year}: {completed}/{n_pts} done "
                        f"(failed={failed}) | {time.perf_counter() - t_yr:.1f}s"
                    )

        # Persist each year immediately so an interrupted job can resume cleanly from the next year
        np.savez_compressed(
            out_npz,
            row_ids=row_ids,
            lats=lats,
            lons=lons,
            s2=s2_all,
            s1=s1_all,
            ok_mask=ok_mask,
        )
        _log(f"[OlmoEarth-GEE] Saved {out_npz.name} in {time.perf_counter() - t_yr:.1f}s")

    _log(f"[OlmoEarth-GEE] All years finished in {time.perf_counter() - t_total:.1f}s -> {chip_dir}")
    return chip_dir