"""Stage 1 (100% GEE — S2_SR_HARMONIZED + OPERA/RTC/L2_V1/S1): Extract & cache raw pixel stacks.

Saves one lossless compressed .npz file per year in:
    data/tessera_raw_cache_gee/raw_<YEAR>.npz          (full run)
    data/tessera_raw_cache_gee_smoke/raw_<YEAR>.npz    (when --limit-stations is set)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import time
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# 1. CONSTANTS & BAND CONFIGURATION
DEFAULT_DATA_ROOT = Path("modeling_data")
DEFAULT_SAVE_ROOT = Path("data")
DEFAULT_DATASET = "germany_barw_bbch51_2017-01-01_2025-12-31"
DEFAULT_GEE_PROJECT = "thesis-phenology"

# TESSERA v1.1 exact 10-band Sentinel-2 order (Red/B04 comes BEFORE Blue/B02)
# S2_BAND_NAMES_STD is stored as metadata in the .npz; S2_BAND_NAMES_GEE uses Earth Engine's band labels (no leading zero)
S2_BAND_NAMES_STD: List[str] = ["B04", "B02", "B03", "B08", "B8A", "B05", "B06", "B07", "B11", "B12"]
S2_BAND_NAMES_GEE: List[str] = ["B4", "B2", "B3", "B8", "B8A", "B5", "B6", "B7", "B11", "B12"]

# Exact TESSERA v1.1 valid SCL classes: Vegetation(4), Bare(5), Water(6), Unclass(7), Cirrus(10), Snow(11)
# Drops nodata(0), defective(1), dark area(2), cloud shadow(3), medium cloud(8), and high cloud(9)
S2_KEEP_SCL = {4, 5, 6, 7, 10, 11}

# 2. GEE INITIALIZATION & HELPERS
def _init_ee(gee_project: str) -> None:
    """Initialize Google Earth Engine using existing local credentials."""
    # Lazy import keeps CLI startup (e.g., --help) fast until GEE is actually needed
    import ee

    try:
        ee.Initialize(project=gee_project)
    except Exception:
        # Fall back to interactive OAuth flow if cached credentials are missing or expired
        ee.Authenticate()
        ee.Initialize(project=gee_project)


def _detect_opera_orbit_config() -> Tuple[str, str, str]:
    """Detect the exact orbit property name and ASC/DESC string values in OPERA/RTC/L2_V1/S1."""
    import ee

    # Probe a single reference point in central Germany over 2022 to inspect live collection metadata
    pt = ee.Geometry.Point([10.5, 51.0])
    col = (
        ee.ImageCollection("OPERA/RTC/L2_V1/S1")
        .filterBounds(pt)
        .filterDate("2022-01-01", "2022-12-31")
    )
    props = col.first().toDictionary().getInfo()

    # Check known property names first, then fall back to a case-insensitive key scan
    orbit_key = None
    for candidate in ("ORBIT_PASS_DIRECTION", "orbitProperties_pass"):
        if candidate in props:
            orbit_key = candidate
            break
    if orbit_key is None:
        for k in props:
            ku = k.upper()
            if "ORBIT" in ku and ("PASS" in ku or "DIR" in ku):
                orbit_key = k
                break
    if orbit_key is None:
        raise RuntimeError(f"Could not detect orbit property in OPERA/RTC/L2_V1/S1: {sorted(props.keys())}")

    # Query distinct values (e.g., 'ascending' vs 'ASCENDING') so filters match exact collection casing
    hist = col.aggregate_histogram(orbit_key).getInfo()
    asc_val = next((v for v in hist if str(v).lower().startswith("asc")), None)
    desc_val = next((v for v in hist if str(v).lower().startswith("desc")), None)
    if not asc_val or not desc_val:
        raise RuntimeError(f"Unexpected orbit values for {orbit_key}: {hist}")

    return orbit_key, str(asc_val), str(desc_val)


def _parse_years_arg(years_arg: Optional[str], available_years: Sequence[int]) -> List[int]:
    # Default to all years present in the dataset when --years is omitted
    if not years_arg:
        return sorted(int(y) for y in available_years)

    # Support comma-separated years and inclusive hyphen ranges (e.g., '2017-2020,2022')
    selected = set()
    for token in years_arg.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            selected.update(range(int(start_s), int(end_s) + 1))
        else:
            selected.add(int(token))
    # Intersect with years that actually exist in the CSV
    return sorted(y for y in selected if y in set(available_years))


def _get_region_with_retries(col, pt, scale: int, retries: int = 5) -> Optional[List[list]]:
    """Run ee.ImageCollection.getRegion with retry/backoff, returning None if collection is empty."""
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            # Extract pixel time series server-side and return only a compact table to the client
            return col.getRegion(pt, scale).getInfo()
        except Exception as exc:
            msg = str(exc)
            # Treat empty collections (no imagery over this point/window) as a normal empty result, not a crash
            if (
                "No bands" in msg
                or "No features" in msg
                or "Collection.getRegion: No features" in msg
                or "Empty" in msg
            ):
                return None
            last_err = exc
            # Linear backoff for transient network or GEE throttling errors
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"GEE getRegion failed after {retries} attempts: {last_err}")


# 3. PER-STATION GEE EXTRACTORS (S2 + OPERA S1 ASC/DESC)
def _extract_s2_gee(pt, year: int) -> List[Tuple[np.ndarray, int, int, float]]:
    """Extract all valid daily S2_SR_HARMONIZED pixel observations for one station-year."""
    import ee

    # Filter full calendar year [Jan 1, next Jan 1) at the station point; select 10 bands + SCL
    req_bands = S2_BAND_NAMES_GEE + ["SCL"]
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(pt)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .select(req_bands)
    )
    # Sample on Sentinel-2's native 10 m grid
    rows = _get_region_with_retries(col, pt, scale=10)
    # Row 0 is the header; length <= 1 means no observations were returned
    if not rows or len(rows) <= 1:
        return []

    # Map column names to integer positions from the header row
    header = rows[0]
    col_idx = {name: k for k, name in enumerate(header)}
    id_i = col_idx["id"]
    time_i = col_idx["time"]
    scl_i = col_idx["SCL"]
    band_is = [col_idx[b] for b in S2_BAND_NAMES_GEE]

    # Deduplicate reprocessed copies of the same (MGRS tile, sensing minute) keeping latest image ID
    best_by_key: Dict[Tuple[str, str], Tuple[str, Tuple[np.ndarray, int, int, float]]] = {}

    for r in rows[1:]:
        # Filter by valid SCL class first so masked/cloudy pixels are skipped cheaply
        scl_val = r[scl_i]
        if scl_val is None:
            continue
        scl_u8 = int(round(float(scl_val)))
        if scl_u8 not in S2_KEEP_SCL:
            continue

        # Skip observations where any required spectral band is missing/masked
        raw_vals = [r[bi] for bi in band_is]
        if any(v is None for v in raw_vals):
            continue

        # Drop completely empty/zero reflectance vectors, then pack as rounded uint16 [0, 65535]
        vec = np.array(raw_vals, dtype=np.float32)
        if np.all(vec <= 0.0):
            continue
        vec_u16 = np.clip(np.rint(vec), 0, 65535).astype(np.uint16)

        # Compute 1-based UTC Day of Year (DOY) from epoch milliseconds, falling back to image ID date prefix
        img_id = str(r[id_i])
        t_ms = r[time_i]
        if t_ms is not None:
            doy = datetime.fromtimestamp(float(t_ms) / 1000.0, tz=timezone.utc).timetuple().tm_yday
        else:
            doy = datetime.strptime(img_id[:8], "%Y%m%d").timetuple().tm_yday

        # Key on (MGRS tile suffix, YYYYMMDDTHHMM) to collapse duplicate reprocessings of the same acquisition
        parts = img_id.split("_")
        tile = parts[-1] if len(parts) >= 3 else img_id
        dedup_key = (tile, img_id[:13])

        # Baseline=0.0 because S2_SR_HARMONIZED has already removed the +1000 BOA offset
        rec = (vec_u16, scl_u8, doy, 0.0)
        prev = best_by_key.get(dedup_key)
        # Keep the lexicographically latest image ID when duplicates exist
        if prev is None or img_id > prev[0]:
            best_by_key[dedup_key] = (img_id, rec)

    return [rec for _, rec in best_by_key.values()]


def _extract_s1_opera_orbit(
    pt, year: int, orbit_key: str, orbit_val: str
) -> List[Tuple[float, float, int]]:
    """Extract all valid OPERA/RTC/L2_V1/S1 VV+VH observations for one orbit & station-year."""
    import ee

    # Keep only the requested orbit pass (ASC or DESC) and dual-pol (VV+VH) granules
    col = (
        ee.ImageCollection("OPERA/RTC/L2_V1/S1")
        .filterBounds(pt)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filter(ee.Filter.eq(orbit_key, orbit_val))
        .filter(ee.Filter.listContains("POLARIZATIONS", "VV"))
        .filter(ee.Filter.listContains("POLARIZATIONS", "VH"))
        .select(["VV", "VH", "mask"])
    )
    # Sample on OPERA RTC-S1's native 30 m grid
    rows = _get_region_with_retries(col, pt, scale=30)
    if not rows or len(rows) <= 1:
        return []

    header = rows[0]
    col_idx = {name: k for k, name in enumerate(header)}
    id_i = col_idx["id"]
    time_i = col_idx["time"]
    vv_i = col_idx["VV"]
    vh_i = col_idx["VH"]
    mask_i = col_idx["mask"]

    # Deduplicate overlapping bursts/reprocessed granules on the same (track, acquisition hour)
    best_by_key: Dict[Tuple[str, str], Tuple[Tuple[int, str], Tuple[float, float, int]]] = {}

    for r in rows[1:]:
        # Keep only strictly positive linear gamma0 backscatter pairs (required for log10 dB scaling later)
        vv = r[vv_i]
        vh = r[vh_i]
        if vv is None or vh is None:
            continue
        vv_f = float(vv)
        vh_f = float(vh)
        if not (vv_f > 0.0 and vh_f > 0.0):
            continue

        # Drop invalid/fill border pixels (mask == 255)
        mask_val = r[mask_i]
        if mask_val is not None and int(round(float(mask_val))) == 255:
            continue
        # Prefer unmasked pixels (mask == 0) over layover/shadow (1..3) if adjacent bursts overlap
        mask_rank = 1 if (mask_val is None or int(round(float(mask_val))) == 0) else 0

        # Extract UTC DOY and acquisition hour key (YYYYMMDDHH) from timestamp or granule ID fallback
        img_id = str(r[id_i])
        t_ms = r[time_i]
        if t_ms is not None:
            dt = datetime.fromtimestamp(float(t_ms) / 1000.0, tz=timezone.utc)
            doy = dt.timetuple().tm_yday
            acq_hour = dt.strftime("%Y%m%d%H")
        else:
            parts = img_id.split("_")
            acq_str = parts[3] if len(parts) >= 4 else img_id[:8]
            doy = datetime.strptime(acq_str[:8], "%Y%m%d").timetuple().tm_yday
            acq_hour = acq_str[:11]

        # Key on (relative track prefix, acquisition hour); rank by unmasked status first, then latest ID
        track = img_id.split("_")[0]
        dedup_key = (track, acq_hour)
        rank = (mask_rank, img_id)

        prev = best_by_key.get(dedup_key)
        if prev is None or rank > prev[0]:
            best_by_key[dedup_key] = (rank, (vv_f, vh_f, doy))

    return [rec for _, rec in best_by_key.values()]


def _extract_one_station(
    st_idx: int,
    lat: float,
    lon: float,
    year: int,
    orbit_key: str,
    asc_val: str,
    desc_val: str,
) -> Tuple[
    int,
    List[Tuple[np.ndarray, int, int, float]],
    List[Tuple[float, float, int]],
    List[Tuple[float, float, int]],
]:
    """Fetch S2, S1-ASC, and S1-DESC for one station-year from GEE."""
    import ee

    # Earth Engine expects [longitude, latitude] order
    pt = ee.Geometry.Point([float(lon), float(lat)])
    s2_recs = _extract_s2_gee(pt, year)
    asc_recs = _extract_s1_opera_orbit(pt, year, orbit_key, asc_val)
    desc_recs = _extract_s1_opera_orbit(pt, year, orbit_key, desc_val)
    return st_idx, s2_recs, asc_recs, desc_recs

# 4. CSR PACKING & PER-YEAR ORCHESTRATION
def _pack_s2_csr(
    n_stations: int, per_station: List[List[Tuple[np.ndarray, int, int, float]]]
) -> Dict[str, np.ndarray]:
    # Pack variable-length station time series into Compressed Sparse Row (CSR) layout:
    # station i's observations live at slice [offsets[i] : offsets[i + 1]]
    offsets = np.zeros(n_stations + 1, dtype=np.int64)
    bands_list, scl_list, doy_list, base_list = [], [], [], []

    for i in range(n_stations):
        # Sort each station's observations chronologically by DOY
        obs = sorted(per_station[i], key=lambda rec: rec[2])
        offsets[i + 1] = offsets[i] + len(obs)
        for vec_u16, scl_u8, doy, baseline in obs:
            bands_list.append(vec_u16)
            scl_list.append(scl_u8)
            doy_list.append(doy)
            base_list.append(baseline)

    # Preserve (0, 10) shape if an entire year had zero valid S2 observations
    s2_bands = (
        np.vstack(bands_list).astype(np.uint16)
        if bands_list
        else np.empty((0, len(S2_BAND_NAMES_STD)), dtype=np.uint16)
    )
    return {
        "s2_offsets": offsets,
        "s2_bands": s2_bands,
        "s2_scl": np.array(scl_list, dtype=np.uint8),
        "s2_doy": np.array(doy_list, dtype=np.int16),
        "s2_baseline": np.array(base_list, dtype=np.float32),
    }


def _pack_s1_csr(
    n_stations: int, per_station: List[List[Tuple[float, float, int]]], prefix: str
) -> Dict[str, np.ndarray]:
    # Same CSR offset-indexed layout as S2, keyed by prefix ('s1_asc' or 's1_desc')
    offsets = np.zeros(n_stations + 1, dtype=np.int64)
    vals_list, doy_list = [], []

    for i in range(n_stations):
        obs = sorted(per_station[i], key=lambda rec: rec[2])
        offsets[i + 1] = offsets[i] + len(obs)
        for vv, vh, doy in obs:
            vals_list.append((vv, vh))
            doy_list.append(doy)

    # Preserve (0, 2) shape if an orbit has zero observations for the year
    vv_vh = np.array(vals_list, dtype=np.float32) if vals_list else np.empty((0, 2), dtype=np.float32)
    return {
        f"{prefix}_offsets": offsets,
        f"{prefix}_vv_vh": vv_vh,
        f"{prefix}_doy": np.array(doy_list, dtype=np.int16),
    }


def extract_year(
    year: int,
    lats: np.ndarray,
    lons: np.ndarray,
    out_path: Path,
    orbit_key: str,
    asc_val: str,
    desc_val: str,
    workers: int = 12,
) -> None:
    """Extract GEE S2_SR_HARMONIZED + GEE OPERA/RTC/L2_V1/S1 for one calendar year."""
    t0 = time.perf_counter()
    n_stations = len(lats)
    print(f"\n=== Year {year} (100% GEE: S2 + OPERA S1) | {n_stations} unique station(s) ===")

    # Pre-allocate per-station result lists indexed by station position
    s2_per_st: List[List[Tuple[np.ndarray, int, int, float]]] = [[] for _ in range(n_stations)]
    asc_per_st: List[List[Tuple[float, float, int]]] = [[] for _ in range(n_stations)]
    desc_per_st: List[List[Tuple[float, float, int]]] = [[] for _ in range(n_stations)]
    errors = 0

    # Query stations concurrently via threads (I/O-bound HTTP requests to GEE)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                _extract_one_station,
                i,
                float(lats[i]),
                float(lons[i]),
                year,
                orbit_key,
                asc_val,
                desc_val,
            )
            for i in range(n_stations)
        ]
        for fut in tqdm(
            as_completed(futures), total=n_stations, desc=f"GEE {year}", unit="st", ncols=90
        ):
            try:
                st_idx, s2_recs, asc_recs, desc_recs = fut.result()
                s2_per_st[st_idx] = s2_recs
                asc_per_st[st_idx] = asc_recs
                desc_per_st[st_idx] = desc_recs
            except Exception as exc:
                errors += 1
                # Print only the first few errors to avoid flooding the progress bar
                if errors <= 5:
                    tqdm.write(f"  [GEE warning] {exc}")

    # Fail fast rather than saving an incomplete cache if more than ~2% of stations (min 2) error out
    if errors > max(2, int(0.02 * n_stations)):
        raise RuntimeError(f"Aborting {year}: too many station failures ({errors}/{n_stations}).")

    # Assemble metadata + CSR-packed S2 and separate ASC/DESC S1 arrays
    payload: Dict[str, np.ndarray] = {
        "source": np.array("gee_s2_opera_s1"),
        "year": np.array(year, dtype=np.int32),
        "lats": lats.astype(np.float64),
        "lons": lons.astype(np.float64),
        "s2_band_names": np.array(S2_BAND_NAMES_STD),
    }
    payload.update(_pack_s2_csr(n_stations, s2_per_st))
    payload.update(_pack_s1_csr(n_stations, asc_per_st, prefix="s1_asc"))
    payload.update(_pack_s1_csr(n_stations, desc_per_st, prefix="s1_desc"))

    # Atomic write: save to a .tmp file first, then rename so interrupted runs never leave corrupt .npz files
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, **payload)
    tmp_path.replace(out_path)

    # Report per-station observation coverage using CSR offset differences
    s2_c = np.diff(payload["s2_offsets"])
    a_c = np.diff(payload["s1_asc_offsets"])
    d_c = np.diff(payload["s1_desc_offsets"])
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[Year {year} DONE in {time.perf_counter() - t0:.1f}s] Saved {out_path} ({size_kb:.1f} KB)\n"
        f"  S2 kept obs/station : median={np.median(s2_c):.0f}, min={s2_c.min()}, max={s2_c.max()} (errors={errors})\n"
        f"  S1 ASC obs/station  : median={np.median(a_c):.0f}, min={a_c.min()}, max={a_c.max()}\n"
        f"  S1 DESC obs/station : median={np.median(d_c):.0f}, min={d_c.min()}, max={d_c.max()}"
    )

# 5. CLI ENTRYPOINT
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1 (100% GEE — S2_SR_HARMONIZED + OPERA/RTC/L2_V1/S1): Cache raw pixel stacks for TESSERA v1.1."
    )
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--save-root", type=Path, default=DEFAULT_SAVE_ROOT)
    parser.add_argument("--gee-project", type=str, default=DEFAULT_GEE_PROJECT)
    parser.add_argument(
        "--years",
        type=str,
        default=None,
        help="Optional year filter (e.g., '2022', '2021,2022', or '2017-2025'). Default: all years >= 2017.",
    )
    parser.add_argument(
        "--limit-stations",
        type=int,
        default=None,
        help="Cap stations per year for smoke testing (saves to tessera_raw_cache_gee_smoke).",
    )
    parser.add_argument("--workers", type=int, default=12, help="Parallel GEE station workers (default: 12).")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract even if raw_<YEAR>.npz exists.")
    args = parser.parse_args()

    # Authenticate GEE and resolve OPERA orbit property/values once before looping over years
    _init_ee(args.gee_project)
    orbit_key, asc_val, desc_val = _detect_opera_orbit_config()

    # Read only coordinate/year columns needed for extraction, restricting to Sentinel-2 era (>= 2017)
    study_dir = args.data_root / args.dataset
    csv_path = study_dir / "curated_for_modeling.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find dataset CSV: {csv_path}")

    df = pd.read_csv(csv_path, sep=";", usecols=["Year", "Latitude", "Longitude"])
    df["Year"] = df["Year"].astype(int)
    df = df[df["Year"] >= 2017].copy()

    available_years = sorted(df["Year"].unique().tolist())
    years_to_run = _parse_years_arg(args.years, available_years)
    if not years_to_run:
        raise ValueError(f"No matching years found for --years={args.years}. Available: {available_years}")

    # Isolate smoke-test outputs in a separate directory so they never overwrite full-run caches
    dataset_tag = re.sub(r"_\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}$", "", args.dataset)
    base_folder = "tessera_raw_cache_gee_smoke" if args.limit_stations else "tessera_raw_cache_gee"
    cache_dir = args.save_root / f"{base_folder}_{dataset_tag}"


    print(f"Dataset CSV : {csv_path}")
    print(f"Cache dir   : {cache_dir}")
    print(f"GEE project : {args.gee_project}")
    print(f"OPERA orbit : {orbit_key} -> ASC={asc_val!r}, DESC={desc_val!r}")
    print(f"Years       : {years_to_run}")
    print(f"Workers     : {args.workers}")
    if args.limit_stations:
        print(f"SMOKE TEST  : limiting to first {args.limit_stations} unique stations per year")

    for yr in years_to_run:
        out_path = cache_dir / f"raw_{yr}.npz"
        # Resume support: skip years whose cache file already exists unless --overwrite is passed
        if out_path.exists() and not args.overwrite:
            print(f"\n[Skip] {out_path} already exists (use --overwrite to rebuild).")
            continue

        # Deduplicate stations rounded to 6 decimal places (~0.11 m) and sort deterministically
        df_yr = df[df["Year"] == yr].copy()
        df_yr["_lat_r"] = df_yr["Latitude"].round(6)
        df_yr["_lon_r"] = df_yr["Longitude"].round(6)
        df_unique = df_yr.drop_duplicates(subset=["_lat_r", "_lon_r"]).sort_values(["_lat_r", "_lon_r"])

        if args.limit_stations:
            df_unique = df_unique.head(args.limit_stations)

        lats = df_unique["Latitude"].to_numpy(dtype=np.float64)
        lons = df_unique["Longitude"].to_numpy(dtype=np.float64)
        extract_year(
            yr,
            lats,
            lons,
            out_path,
            orbit_key=orbit_key,
            asc_val=asc_val,
            desc_val=desc_val,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
