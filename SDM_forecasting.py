#!/usr/bin/env python3
"""
Single-species Zarr-based forecast with graceful backoff.

Reads Zarr stores (chunk-per-file, zero contention) instead of NetCDF.
Designed for fully parallel SLURM submission: one job per species × climate.

USAGE:
  python3 scripts/forecast_zarr_WXG7.py \
    --species Eleutherodactylus_amadeus \
    --climate noclim \
    --stack_dir results/stacks \
    --export_dir results/export \
    --out_dir results \
    --sample_n 50000

INPUTS:
  {stack_dir}/landcover.zarr, dPF.zarr, dSF.zarr, pf_buffer.zarr, sf_buffer.zarr
  {stack_dir}/dem_aligned.zarr   (single 2-D layer: elevation)
  {stack_dir}/dST_aligned.zarr   (single 2-D layer: distance to stream)
  {stack_dir}/dem_aligned.tif    (read once for CRS/transform metadata only)
  {export_dir}/{species}_model.json
  {export_dir}/{species}_eoo_idx.npz

OUTPUTS:
  {out_dir}/{climate}/result_areas_{species}.csv
  {out_dir}/{climate}/result_stats_{species}.csv

OPTIONAL PRESENCE RASTERS (--save_presence):
  {out_dir}/{climate}/presence/presence_{species}.tif
    - Multi-band uint8 GeoTIFF on the shared dem_aligned.tif grid
    - Bands = saved years (default: every 10 years, 2023..2113)
    - 0 = absent, 1 = present, 255 = nodata (outside EOO)
    - Dataset tags: METHOD, SPECIES, CLIMATE, SAVED_YEARS
    - Forces --sample_n 0 (per-pixel output requires exhaustive prediction).

OPTIONAL PRESENCE GEOPACKAGES (--save_presence --presence_format gpkg):
  {out_dir}/{climate}/presence/presence_{species}_{method}_{year}.gpkg
    - One GeoPackage per forecasting method per saved year
    - Methods written depend on species: lc (always), pf (if dpf<1km),
      sdm (if null model passed)
    - No files produced for years after the species goes extinct
    - Each file contains polygons of presence area (presence=1 attribute)
    - Forces --sample_n 0 (exhaustive prediction required)

TILE MODE (--tile_mode):
  For species with very large EOOs whose full (n_cells × n_years) cache
  would exhaust RAM, tile mode processes the EOO one 256×256 spatial tile
  at a time.  Each tile's cells are fed to extract_cells(), which reads all
  years for just those cells in a single perfectly-aligned Zarr chunk read.
  Results are accumulated across tiles before moving to the next year.
  Peak RAM = O(one_tile × n_years × n_vars) regardless of total EOO size.
  Activated with --tile_mode; off by default.  Not supported in bootstrap mode.
  When --save_presence is also set, full-length bool arrays (n_cells) are
  kept in RAM for raster output; without --save_presence only scalar counts
  are accumulated, keeping RAM even lower.
"""

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

# Cap BLAS/OpenMP threads BEFORE numpy imports. The chunked presence_zarr path
# (--presence_workers > 1) parallelizes ACROSS cell-blocks, one process per
# block; each worker doing single-threaded BLAS uses cores cleanly instead of
# W processes x T threads oversubscribing the node. Costs the serial path
# almost nothing (matmul is a small fraction of predict time).
# setdefault so an explicit env value still wins.
for _thr_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_thr_var, "1")

import multiprocessing as mp

import numpy as np
import rasterio
import rasterio.features
import rasterio.transform
import zarr
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from scipy.ndimage import distance_transform_edt, uniform_filter

# Add scripts/ to path for sdm package
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sdm.species import SpeciesConfig
from sdm.tile import GridMeta, load_grid_metadata
from sdm.zarr_extract import ZarrExtractor
from sdm.maxent import compute_feature_matrix, predict_from_partial
from sdm.area import AreaAccumulator
from sdm.sampling import stratified_sample, weighted_area_stats


def with_backoff(fn, *args, max_retries=5, **kwargs):
    """Wrap any I/O operation with exponential backoff.

    Protects against transient filesystem hiccups (NFS timeouts, etc.)
    even though Zarr's per-chunk files eliminate contention.
    """
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except (OSError, IOError, KeyError, RuntimeError) as e:
            if attempt == max_retries - 1:
                raise
            delay = (2 ** attempt) + random.uniform(0, 1)
            print(f"  I/O retry {attempt+1}/{max_retries}: {e} "
                  f"(waiting {delay:.1f}s)", flush=True)
            time.sleep(delay)


def load_static_data(stack_dir, active_rows, active_cols):
    """Load DEM and dST values for active cells only.

    Prefers Zarr stores (dem_aligned.zarr / dST_aligned.zarr) when available
    — only EOO cells are read, no full-grid allocation.  Falls back to the
    original TIF approach (dem_aligned.tif / dST_aligned.tif) if the Zarr
    files have not been created yet.
    """
    dem_zarr = os.path.join(stack_dir, "dem_aligned.zarr")
    dst_zarr = os.path.join(stack_dir, "dST_aligned.zarr")
    dem_tif  = os.path.join(stack_dir, "dem_aligned.tif")
    dst_tif  = os.path.join(stack_dir, "dST_aligned.tif")

    use_zarr = os.path.exists(dem_zarr) and os.path.exists(dst_zarr)

    if use_zarr:
        def _read_zarr_cells(path, rows, cols):
            z = zarr.open(path, mode="r")
            return z.vindex[rows, cols].astype(np.float64)

        static_ele = with_backoff(_read_zarr_cells, dem_zarr,
                                  active_rows, active_cols)
        static_dst = with_backoff(_read_zarr_cells, dst_zarr,
                                  active_rows, active_cols)
        print(f"  Static data source: Zarr", flush=True)
    else:
        def _read_tif_cells(path, rows, cols):
            with rasterio.open(path) as src:
                full = src.read(1).astype(np.float64)
            return full[rows, cols]

        static_ele = with_backoff(_read_tif_cells, dem_tif,
                                  active_rows, active_cols)
        static_dst = with_backoff(_read_tif_cells, dst_tif,
                                  active_rows, active_cols)
        print(f"  Static data source: TIF (zarr not found — consider "
              f"converting for better memory efficiency)", flush=True)

    return static_ele, static_dst


def parse_presence_years(spec, n_years, year_start):
    """Parse --presence_years spec into sorted list of year indices.

    Accepts:
      - "all"               -> [0, 1, ..., n_years-1]
      - "every:N"           -> [0, N, 2N, ...] clipped to n_years
      - "2023,2050,2100"    -> year indices for those absolute years
    """
    year_end = year_start + n_years - 1
    s = str(spec).strip().lower()
    if s == "all":
        return list(range(n_years))
    if s.startswith("every:"):
        try:
            step = int(s.split(":", 1)[1])
        except ValueError:
            raise ValueError(f"Invalid --presence_years spec: {spec}")
        if step < 1:
            raise ValueError(f"--presence_years step must be >= 1, got {step}")
        return list(range(0, n_years, step))
    # Comma list of absolute years
    idxs = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            y = int(tok)
        except ValueError:
            raise ValueError(f"Invalid year in --presence_years: {tok!r}")
        if y < year_start or y > year_end:
            raise ValueError(
                f"Year {y} out of range [{year_start},{year_end}]")
        idxs.append(y - year_start)
    if not idxs:
        raise ValueError(f"--presence_years parsed to empty list: {spec!r}")
    return sorted(set(idxs))


def select_presence_method(null_passed, dpf_state):
    """Pick the single most principled presence method for a species.

    Mirrors the consensus rule in scripts/sdm/area.py (AreaAccumulator):
      - null_passed            -> 'sdm' (best pointwise discriminator)
      - else, dpf<1km          -> 'pf'
      - else                   -> 'lc'
    """
    if null_passed:
        return "sdm"
    if dpf_state == "dpf<1km":
        return "pf"
    return "lc"


# ── Chunked-block worker for --presence_zarr on large species ──────────────
# Module level so a ProcessPoolExecutor can run it (fork context — see
# _BLK_CTX below). Ported from the colleague's forecast_zarr.py
# (fast_presence/RESUME.md), with the --presence_skip change-detection
# machinery deliberately dropped: RESUME.md's own measurements found
# skip="exact" bit-identical but SLOWER, and skip="approx" trades ~1-2% area
# error for speed. Neither is worth the correctness risk here — every cell
# is predicted every year, matching the standard (non-chunked) path exactly.
#
# Set by main() before the pool is created; forked workers inherit it
# copy-on-write, so the heavy read-only arrays (full static + eoo indices)
# are NEVER pickled — only the (c0, c1) bounds go in and compact packed
# results come back. The SERIAL (workers=1) path calls this same function,
# so serial and parallel output are identical by construction.
_BLK_CTX = None


def _compute_block(bounds):
    """Compute one cell-block [c0:c1) for all years; return packed presence.

    Returns (c0, bits{method: (n_years, ceil(B/8)) u1},
                 counts{method: (n_years, n_coarse) u2},
                 peryear{method: (n_years,) i8}).
    Mirrors the standard (non-chunked) loop's per-method math exactly.
    """
    G = _BLK_CTX
    c0, c1 = bounds
    B = c1 - c0
    sp = G["sp"]; fc = G["feat_class"]; ny = G["n_years"]
    have_sdm = G["have_sdm"]
    ncoarse = G["n_coarse_cells"]; agg = G["agg"]; ncc = G["ncol_coarse"]
    rows = G["rows"][c0:c1]; cols = G["cols"][c0:c1]
    se_b = G["static_ele"][c0:c1]; sd_b = G["static_dst"][c0:c1]
    sp_b = (G["static_partials"][c0:c1] if G["static_partials"] is not None
            else np.zeros(B, dtype=np.float64))
    coarse = (rows // agg).astype(np.int64) * ncc + (cols // agg)

    ex = ZarrExtractor(G["stack_dir"])
    dyn = with_backoff(ex.extract_cells, rows, cols)
    clim_blk = None
    if G["bio_vars"]:
        cex = ZarrExtractor(G["clim_dir"], variables=G["bio_vars"])
        clim_blk = with_backoff(cex.extract_cells, rows, cols)

    nbytes = -(-B // 8)
    methods = ["lc"]
    if sp.dpf_state == "dpf<1km":
        methods.append("pf")
    if have_sdm:
        methods.append("sdm")
    bits = {m: np.zeros((ny, nbytes), dtype=np.uint8) for m in methods}
    counts = {m: np.zeros((ny, ncoarse), dtype=np.uint16) for m in methods}
    peryear = {m: np.zeros(ny, dtype=np.int64) for m in methods}

    for y in range(ny):
        lc = dyn["landcover"][:, y].copy()
        lc[(lc == 2) | (lc == 3)] = 3
        lci = lc.astype(int)
        lc_above = np.isin(lci, sp.lc_dom)
        pf_above = np.isin(lci, [2, 3]) if "pf" in methods else None

        sdm_above = None
        if have_sdm:
            env = {"elevation": se_b, "dST": sd_b, "landcover": lc,
                   "dPF": dyn["dPF"][:, y], "dSF": dyn["dSF"][:, y],
                   "pf_buffer": dyn["pf_buffer"][:, y],
                   "sf_buffer": dyn["sf_buffer"][:, y]}
            env = {k: v.astype(np.float64) for k, v in env.items()}
            if clim_blk is not None:
                for bv in clim_blk:
                    env[bv] = clim_blk[bv][:, y].astype(np.float64)
            valid = np.ones(B, dtype=bool)
            for v in env.values():
                valid &= np.isfinite(v)
            sdm_above = np.zeros(B, dtype=bool)
            if valid.any():
                ev = {k: v[valid] for k, v in env.items()}
                dfm = compute_feature_matrix(sp.parsed, ev, fc["dynamic"])
                pred = predict_from_partial(
                    sp_b[valid], dfm, fc["dynamic_lambdas"], sp.parsed)
                sdm_above[valid] = pred > sp.threshold

        bits["lc"][y] = np.packbits(lc_above, bitorder="big")
        peryear["lc"][y] = int(lc_above.sum())
        if lc_above.any():
            counts["lc"][y] = np.bincount(
                coarse[lc_above], minlength=ncoarse).astype(np.uint16)
        if pf_above is not None:
            bits["pf"][y] = np.packbits(pf_above, bitorder="big")
            peryear["pf"][y] = int(pf_above.sum())
            if pf_above.any():
                counts["pf"][y] = np.bincount(
                    coarse[pf_above], minlength=ncoarse).astype(np.uint16)
        if sdm_above is not None:
            bits["sdm"][y] = np.packbits(sdm_above, bitorder="big")
            peryear["sdm"][y] = int(sdm_above.sum())
            if sdm_above.any():
                counts["sdm"][y] = np.bincount(
                    coarse[sdm_above], minlength=ncoarse).astype(np.uint16)

    return c0, bits, counts, peryear


def open_presence_tif(path, dem_path, n_bands):
    """Open a multi-band uint8 GeoTIFF writer aligned to dem_aligned.tif.

    Returns an open rasterio dataset. Caller must close it.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with rasterio.open(dem_path) as src:
        profile = {
            "driver": "GTiff",
            "width": src.width,
            "height": src.height,
            "count": n_bands,
            "dtype": "uint8",
            "crs": src.crs,
            "transform": src.transform,
            "nodata": 255,
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
            "compress": "LZW",
            "BIGTIFF": "YES",
        }
    return rasterio.open(path, "w", **profile)


def _bootstrap_lc_path(bootstrap_lc_dir, r_idx, year):
    """Return path to bootstrap landcover TIF for realization r_idx and year.

    Directory layout (confirmed on silverback):
      {bootstrap_lc_dir}/simulation__{r_idx}/
        publish_v1_simulation_bootstrap_partial_linear_10_{r_idx}_{year}.tif
    The realization index is embedded in the filename (not just the directory name).
    """
    fname = (f"publish_v1_simulation_bootstrap_partial_linear_10_{r_idx}_{year}.tif")
    return os.path.join(bootstrap_lc_dir, f"simulation__{r_idx}", fname)


def _read_lc_window(tif_path, window):
    """Read a windowed landcover slice from a bootstrap TIF.

    Wrapped by with_backoff() for NFS resilience.
    """
    with rasterio.open(tif_path) as src:
        return src.read(1, window=window)


def _make_focal_kernel(pixel_size_m, focal_radius_m=600.0):
    """Build the circular focal-sum kernel (float32).

    Precompute once per species run — pixel_size_m and focal_radius_m are
    constant for all years and realizations.
    """
    r_px = max(1, int(round(focal_radius_m / pixel_size_m)))
    y_g, x_g = np.ogrid[-r_px:r_px + 1, -r_px:r_px + 1]
    return (x_g**2 + y_g**2 <= r_px**2).astype(np.float32)


def _compute_derived_from_lc(lc_slice, pixel_size_m, kernel):
    """Compute dPF, dSF, pf_buffer, sf_buffer on-the-fly from a landcover slice.

    Used in bootstrap mode to avoid storing pre-computed derived variable TIFs
    for all 100 realizations (~10 TB saved vs pre-computation).

    Args:
        lc_slice:     2D int array (EOO bbox + buffer region)
        pixel_size_m: spatial resolution in metres (read from TIF transform)
        kernel:       precomputed circular focal kernel (unused — retained for
                      API compatibility with _make_focal_kernel call in main)

    Returns:
        dict with keys dPF, dSF, pf_buffer, sf_buffer (2D float32, same shape
        as lc_slice).

    Performance notes:
        Replaces fftconvolve with scipy.ndimage.uniform_filter for the buffer
        computation. uniform_filter uses two sequential 1D passes (O(n) memory,
        O(n) time) rather than padding to a power-of-2 FFT array (O(n log n)
        memory). For a 6936×19497 slice this avoids the ~8 GB FFT working
        array and is typically 5-10× faster on the convolution step.

        Tradeoff: uniform_filter produces a square neighbourhood rather than
        circular. For a 600m radius at 30m resolution (41×41 kernel) the square
        covers ~27% more area than the circle. At this spatial scale the
        difference is unlikely to be ecologically significant.

        The four heavy operations — EDT(pf), EDT(sf), UFilt(pf), UFilt(sf)
        — are independent. EDT pair runs in parallel, then filter pair runs
        in parallel using two threads (requires --cpus-per-task=2).
    """
    pf_mask = np.isin(lc_slice, [2, 3])
    sf_mask = (lc_slice == 4)

    # Euclidean distance (metres) to nearest PF / SF pixel — run in parallel
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_pf = pool.submit(distance_transform_edt, ~pf_mask)
        fut_sf = pool.submit(distance_transform_edt, ~sf_mask)
        dPF = (fut_pf.result() * pixel_size_m).astype(np.float32)
        dSF = (fut_sf.result() * pixel_size_m).astype(np.float32)

    # Square focal sum of PF / SF presence within focal_radius_m.
    # uniform_filter computes a mean over a (size × size) window; multiply
    # by size² to recover the pixel count (equivalent to a focal sum).
    pf_mask_f32 = pf_mask.astype(np.float32)
    sf_mask_f32 = sf_mask.astype(np.float32)
    kernel_size = kernel.shape[0]  # e.g. 41 for 600m radius at 30m resolution
    scale = float(kernel_size * kernel_size)

    def _ufilt(arr):
        return (uniform_filter(arr, size=kernel_size, mode="constant",
                               cval=0.0) * scale).astype(np.float32)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_pfb = pool.submit(_ufilt, pf_mask_f32)
        fut_sfb = pool.submit(_ufilt, sf_mask_f32)
        pf_buffer = fut_pfb.result()
        sf_buffer = fut_sfb.result()

    return {"dPF": dPF, "dSF": dSF,
            "pf_buffer": pf_buffer, "sf_buffer": sf_buffer}


# ── Bootstrap-mode realization worker ───────────────────────────────────────
# Module level so a ProcessPoolExecutor can run it (fork context). Set by
# main() before the pool is created; forked workers inherit _BS_CTX
# copy-on-write, so the heavy read-only arrays (static data, climate cache,
# species config) are never pickled -- only the realization index goes in,
# and nothing comes back but a small status tuple (each worker writes its
# own CSVs directly, same as the old serial loop did). The serial path
# (--bootstrap_workers 1, or a species too large to run >1 concurrently)
# calls this exact same function, so serial and parallel output are
# identical by construction.
_BS_CTX = None


def _estimate_bootstrap_workers(n_slice_px, mem_budget_gb, max_workers):
    """Cap concurrent bootstrap workers by estimated peak RAM per realization.

    Peak memory per realization is dominated by _compute_derived_from_lc
    operating on the full buffered EOO slice: the input LC array, two EDT
    outputs (float64, working arrays sized to the slice), and two
    uniform_filter passes (float32 in/out). This is O(n_slice_px) -- unlike
    the old fftconvolve path's O(n_slice_px log n_slice_px) FFT working
    array, there's no power-of-2 padding blowup to guard against here, just
    a roughly linear-in-slice-size budget.

    BYTES_PER_PIXEL is calibrated against a real measured run: a fresh
    smoke test on Osteopilus_dominicensis (island-wide frog, 220,118,165 px
    buffered slice) peaked at ~17.5 GB RSS -- real ~82 bytes/px. Used here
    with ~20% margin (100 bytes/px) rather than the real figure exactly,
    since RSS wasn't exhaustively profiled (just polled) and needs headroom
    for GC timing variance and multiple workers' allocation spikes
    overlapping. An earlier, much more conservative placeholder (160
    bytes/px, unvalidated) forced most large-EOO species down to 1 worker
    even under a generous --mem -- birds especially, whose EOOs are almost
    all large (median 73M cells across the taxon).
    """
    BYTES_PER_PIXEL = 100  # calibrated against a real measured run; see above
    FIXED_OVERHEAD_GB = 2.0  # interpreter, imports, species config, etc.
    est_gb_per_worker = (n_slice_px * BYTES_PER_PIXEL) / 1e9
    budget_gb = max(0.0, mem_budget_gb - FIXED_OVERHEAD_GB)
    if est_gb_per_worker <= 0:
        return max_workers
    safe_workers = int(budget_gb // est_gb_per_worker)
    return max(1, min(max_workers, safe_workers))


def _compute_bootstrap_realization(r_idx):
    """Run one bootstrap realization end-to-end; write its own CSVs.

    Identical math to the original serial per-realization loop body --
    only the dispatch changed (called from a ProcessPoolExecutor OR
    directly in a serial loop). Reads all shared read-only state from the
    module-level _BS_CTX dict (set by main() before forking / before the
    serial loop).

    Returns (r_idx, elapsed_seconds, wrote: bool). wrote=False means this
    realization's output already existed and was skipped (resumability --
    a rerun of the same command only computes what's missing).
    """
    G = _BS_CTX
    sp = G["sp"]
    grid_n_years = G["n_years"]
    grid_year_start = G["year_start"]
    clim_out_dir_bs = G["clim_out_dir_bs"]

    areas_csv = os.path.join(clim_out_dir_bs,
                             f"result_areas_{sp.name}_r{r_idx:03d}.csv")
    stats_csv = os.path.join(clim_out_dir_bs,
                             f"result_stats_{sp.name}_r{r_idx:03d}.csv")
    if os.path.exists(areas_csv) and os.path.exists(stats_csv):
        return (r_idx, 0.0, False)

    t_real = time.time()

    use_sampling_bs = G["use_sampling_bs"]
    n_active_bs = G["n_active_bs"]
    feat_class_bs = G["feat_class_bs"]
    static_partials_bs = G["static_partials_bs"]
    static_ele_bs = G["static_ele_bs"]
    static_dst_bs = G["static_dst_bs"]
    clim_cache_bs = G["clim_cache_bs"]
    alr = G["alr"]
    alc = G["alc"]
    pixel_size_m = G["pixel_size_m"]
    focal_kernel_bs = G["focal_kernel_bs"]
    bootstrap_lc_dir = G["bootstrap_lc_dir"]
    extinction_threshold_frac_bs = G["extinction_threshold_frac_bs"]
    samp_info = G["samp_info"]

    acc = AreaAccumulator(
        species_name=sp.name,
        n_years=grid_n_years,
        year_start=grid_year_start,
        null_passed=sp.null_passed,
        dpf_state=sp.dpf_state,
        threshold=sp.threshold or 0.0,
        mean_cell_km2=sp.mean_cell_km2,
        area_eoo_km2=sp.area_eoo_km2,
        lc_dom=sp.lc_dom,
        lc_all_formatted=sp.lc_all_formatted,
        use_sampling=use_sampling_bs,
        sample_weights=samp_info["weights"] if samp_info else None,
        sample_strata=samp_info["strata"] if samp_info else None,
        samp_N_h=samp_info["N_h"] if samp_info else None,
        samp_n_h=samp_info["n_h"] if samp_info else None,
    )

    sp_extinct = False

    for year_idx in range(grid_n_years):
        if sp_extinct:
            break

        year = grid_year_start + year_idx
        if year_idx % 10 == 0:
            print(f"  [r{r_idx:03d}] Year {year} ({year_idx+1}/{grid_n_years})...",
                  flush=True)

        # -- Read bootstrap LC and compute derived vars on-the-fly --
        tif_path = _bootstrap_lc_path(bootstrap_lc_dir, r_idx, year)
        lc_slice_raw = with_backoff(_read_lc_window, tif_path, G["bs_window"])
        derived = _compute_derived_from_lc(
            lc_slice_raw, pixel_size_m, focal_kernel_bs)

        # -- Extract active-cell values from the bbox slice --
        lc_raw_vals = lc_slice_raw[alr, alc].astype(np.int32)
        dpf_vals  = derived["dPF"][alr, alc].astype(np.float64)
        dsf_vals  = derived["dSF"][alr, alc].astype(np.float64)
        pfb_vals  = derived["pf_buffer"][alr, alc].astype(np.float64)
        sfb_vals  = derived["sf_buffer"][alr, alc].astype(np.float64)

        # -- LC merging (same convention as standard mode: 2|3 -> 3) --
        lc = lc_raw_vals.copy()
        lc[(lc == 2) | (lc == 3)] = 3

        # ── Method C: LC-only ──
        lc_above = np.isin(lc, sp.lc_dom)
        if use_sampling_bs:
            stats = weighted_area_stats(
                lc_above, acc.sample_weights, acc.sample_strata,
                acc.samp_N_h, acc.samp_n_h, sp.mean_cell_km2)
            acc.add_year_weighted(year_idx, "lc", stats)
        else:
            acc.add_lc_count(year_idx, int(lc_above.sum()))

        # ── Method B: PF-only ──
        if sp.dpf_state == "dpf<1km":
            pf_above = np.isin(lc, [2, 3])
            if use_sampling_bs:
                stats = weighted_area_stats(
                    pf_above, acc.sample_weights, acc.sample_strata,
                    acc.samp_N_h, acc.samp_n_h, sp.mean_cell_km2)
                acc.add_year_weighted(year_idx, "pf", stats)
            else:
                acc.add_pf_count(year_idx, int(pf_above.sum()))

        # ── Method A: SDM ──
        if sp.null_passed and sp.parsed is not None:
            env = {
                "elevation": static_ele_bs.astype(np.float64),
                "dST":       static_dst_bs.astype(np.float64),
                "landcover": lc.astype(np.float64),
                "dPF":       dpf_vals,
                "dSF":       dsf_vals,
                "pf_buffer": pfb_vals,
                "sf_buffer": sfb_vals,
            }
            if clim_cache_bs is not None:
                for bio_var in clim_cache_bs:
                    env[bio_var] = (
                        clim_cache_bs[bio_var][:, year_idx]
                        .astype(np.float64))

            valid = np.ones(n_active_bs, dtype=bool)
            for v in env.values():
                valid &= np.isfinite(v)

            if valid.any():
                env_valid = {k: v[valid] for k, v in env.items()}
                dynamic_fm = compute_feature_matrix(
                    sp.parsed, env_valid, feat_class_bs["dynamic"])
                pred = predict_from_partial(
                    static_partials_bs[valid], dynamic_fm,
                    feat_class_bs["dynamic_lambdas"], sp.parsed)
                sdm_above_valid = pred > sp.threshold
                sdm_above = np.zeros(n_active_bs, dtype=bool)
                sdm_above[valid] = sdm_above_valid
                if use_sampling_bs:
                    stats = weighted_area_stats(
                        sdm_above, acc.sample_weights,
                        acc.sample_strata,
                        acc.samp_N_h, acc.samp_n_h,
                        sp.mean_cell_km2)
                    acc.add_year_weighted(year_idx, "sdm", stats)
                else:
                    acc.add_sdm_count(year_idx, int(sdm_above.sum()))
            else:
                if use_sampling_bs:
                    acc.add_year_weighted(
                        year_idx, "sdm",
                        {"area": 0, "se": 0,
                         "ci_lo": 0, "ci_hi": 0})

        # ── Extinction check (same logic as standard mode) ──
        extinct_lc  = False
        extinct_pf  = True
        extinct_sdm = True
        threshold_area = (extinction_threshold_frac_bs
                          * sp.area_eoo_km2)
        if use_sampling_bs:
            extinct_lc = acc.lc_area[year_idx] < threshold_area
            if sp.dpf_state == "dpf<1km":
                extinct_pf = acc.pf_area[year_idx] < threshold_area
            if sp.null_passed:
                extinct_sdm = acc.sdm_area[year_idx] < threshold_area
        else:
            mcka = sp.mean_cell_km2
            extinct_lc = (acc.lc_counts[year_idx] * mcka
                          ) < threshold_area
            if sp.dpf_state == "dpf<1km":
                extinct_pf = (acc.pf_counts[year_idx] * mcka
                              ) < threshold_area
            if sp.null_passed and acc.sdm_counts is not None:
                extinct_sdm = (acc.sdm_counts[year_idx] * mcka
                               ) < threshold_area
        if extinct_lc and extinct_pf and extinct_sdm:
            sp_extinct = True

    # -- Write per-realization CSVs --
    results = acc.finalize()
    results["areas"].to_csv(areas_csv, index=False)
    results["stats"].to_csv(stats_csv, na_rep="")

    return (r_idx, time.time() - t_real, True)


def write_presence_gpkg(presence_bool_full, transform, crs, out_path):
    """Vectorize a binary presence raster and write as a GeoPackage.

    Equivalent to R's terra::as.polygons() on a binary raster.

    Parameters
    ----------
    presence_bool_full : 2D uint8 ndarray (nrow × ncol)
        Full-grid raster: 1 = present, 0 = absent/nodata.
        Only pixels == 1 are polygonised.
    transform : affine.Affine
        Georeferencing transform (from dem_aligned.tif).
    crs : rasterio.crs.CRS
        Coordinate reference system.
    out_path : str
        Destination .gpkg path (parent directory must exist).

    Notes
    -----
    Uses rasterio.features.shapes() to convert connected regions of
    value==1 into GeoJSON-like polygon dicts, then writes via geopandas.
    Only the presence (value==1) polygons are kept; absent/nodata pixels
    are discarded so files for sparse species stay small.
    """
    try:
        import geopandas as gpd
        from shapely.geometry import shape
    except ImportError as exc:
        raise ImportError(
            "geopandas and shapely are required for --presence_format gpkg. "
            "Install with: pip install geopandas shapely"
        ) from exc

    mask = (presence_bool_full == 1).astype(np.uint8)
    shapes = list(rasterio.features.shapes(mask, mask=mask, transform=transform))
    if not shapes:
        # Species present nowhere this year — write empty layer so the file
        # exists and downstream tools don't have to special-case missing files.
        gdf = gpd.GeoDataFrame({"presence": []}, geometry=[], crs=crs)
    else:
        geoms = [shape(geom) for geom, val in shapes if int(val) == 1]
        gdf = gpd.GeoDataFrame(
            {"presence": np.ones(len(geoms), dtype=np.int8)},
            geometry=geoms,
            crs=crs,
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    gdf.to_file(out_path, driver="GPKG")


class ProgressTracker:
    """Per-species per-climate progress checkpoint.

    Writes one CSV row per completed year immediately after that year's
    accumulator values are committed.  On the next run the file is read back
    and used to:
      - restore AreaAccumulator state for already-finished years
      - set per-method extinction flags so extinct methods are skipped
      - fast-forward the year loop to the first unfinished year

    File location: {out_dir}/{climate}/progress_{species}.csv

    Columns
    -------
    year            : int  — calendar year (e.g. 2023)
    lc_area         : float — LC area km²  (NaN if method not applicable)
    pf_area         : float — PF area km²  (NaN if not applicable)
    sdm_area        : float — SDM area km² (NaN if not applicable)
    lc_extinct      : 0/1
    pf_extinct      : 0/1
    sdm_extinct     : 0/1

    Notes
    -----
    Standard-error values are NOT checkpointed.  On resume, years loaded
    from the progress file are backfilled into AreaAccumulator with se=0.
    This is only relevant in sampling mode; final stats may show se=0 for
    resumed years, but area estimates are exact.
    """

    COLUMNS = ["year",
               "lc_area", "pf_area", "sdm_area",
               "lc_extinct", "pf_extinct", "sdm_extinct"]

    def __init__(self, path):
        self.path = path
        self._file = None
        self._writer = None

    # ── Writing ──────────────────────────────────────────────────────────────

    def open_for_append(self):
        """Open the progress file for appending (creates with header if new)."""
        is_new = not os.path.exists(self.path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._file = open(self.path, "a", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.COLUMNS)
        if is_new:
            self._writer.writeheader()
            self._file.flush()

    def write_year(self, year, lc_area, pf_area, sdm_area,
                   lc_extinct, pf_extinct, sdm_extinct):
        """Append one row and flush immediately (safe against kill signals)."""
        if self._writer is None:
            raise RuntimeError("call open_for_append() first")
        self._writer.writerow({
            "year":        year,
            "lc_area":     "" if lc_area is None else f"{lc_area:.6f}",
            "pf_area":     "" if pf_area is None else f"{pf_area:.6f}",
            "sdm_area":    "" if sdm_area is None else f"{sdm_area:.6f}",
            "lc_extinct":  int(lc_extinct),
            "pf_extinct":  int(pf_extinct),
            "sdm_extinct": int(sdm_extinct),
        })
        self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None

    def delete(self):
        """Remove the progress file after a successful complete run."""
        self.close()
        if os.path.exists(self.path):
            os.remove(self.path)
            print(f"  Progress file deleted (run complete): {self.path}",
                  flush=True)

    # ── Reading ───────────────────────────────────────────────────────────────

    @classmethod
    def load(cls, path):
        """Read an existing progress file.

        Returns
        -------
        rows : list[dict]
            One dict per completed year, keys matching COLUMNS.
            Numeric fields are already cast to float/int.
        Returns an empty list if the file does not exist.
        """
        if not os.path.exists(path):
            return []
        rows = []
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append({
                    "year":        int(row["year"]),
                    "lc_area":     float(row["lc_area"])
                                   if row["lc_area"] != "" else None,
                    "pf_area":     float(row["pf_area"])
                                   if row["pf_area"] != "" else None,
                    "sdm_area":    float(row["sdm_area"])
                                   if row["sdm_area"] != "" else None,
                    "lc_extinct":  bool(int(row["lc_extinct"])),
                    "pf_extinct":  bool(int(row["pf_extinct"])),
                    "sdm_extinct": bool(int(row["sdm_extinct"])),
                })
        return rows


def main():
    parser = argparse.ArgumentParser(
        description="Single-species Zarr forecast with backoff")
    parser.add_argument("--species", required=True,
                        help="Species name (e.g. Eleutherodactylus_amadeus)")
    parser.add_argument("--climate", default="noclim",
                        choices=["noclim", "ssp126", "ssp585"])
    parser.add_argument("--stack_dir", default="results/stacks")
    parser.add_argument("--export_dir", default=None,
                        help="Species export dir (default: {out_dir}/export)")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--sample_n", type=int, default=50000,
                        help="Sample size (0 = exhaustive)")
    parser.add_argument("--tile_mode", action="store_true",
                        help="Process EOO cells one Zarr spatial tile at a "
                             "time instead of loading all cells at once. "
                             "Recommended for species with very large ranges "
                             "where the full (n_cells × n_years) cache would "
                             "exceed available RAM. Each tile is fed to "
                             "extract_cells() independently — perfectly "
                             "aligned with the Zarr chunk layout — and results "
                             "accumulated across tiles. Peak RAM is O(one tile "
                             "× n_years × n_vars) regardless of EOO size. "
                             "Not supported in bootstrap mode.")
    parser.add_argument("--tile_factor", type=int, default=1,
                        help="Grouping factor for tile mode (default 1 = one "
                             "Zarr chunk per tile, i.e. 256×256 px). Factor N "
                             "merges N×N chunks into a single tile, reducing "
                             "the number of extract_cells() calls by N² at the "
                             "cost of proportionally more RAM per tile. Ignored "
                             "when --tile_mode is not set. Example RAM per tile "
                             "for 100 yrs × 5 vars × float64: factor 1 ≈ 26 MB, "
                             "factor 2 ≈ 105 MB, factor 4 ≈ 419 MB, "
                             "factor 8 ≈ 1.7 GB.")
    parser.add_argument("--save_presence", action="store_true",
                        help="Write per-pixel presence outputs (forces "
                             "exhaustive prediction). Format controlled by "
                             "--presence_format.")
    parser.add_argument("--presence_format", default="tif",
                        choices=["tif", "gpkg"],
                        help="Output format for presence data: 'tif' = single "
                             "multi-band GeoTIFF (one band per saved year, "
                             "default), 'gpkg' = one GeoPackage per method per "
                             "year (all applicable methods written; no files "
                             "produced for post-extinction years).")
    parser.add_argument("--presence_years", default="every:10",
                        help="Which years to save to the presence raster: "
                             "'all', 'every:N', or comma-separated absolute "
                             "years (default 'every:10')")
    parser.add_argument("--presence_dir", default=None,
                        help="Output dir for presence TIFs "
                             "(default: {out_dir}/{climate}/presence)")
    parser.add_argument("--presence_zarr", action="store_true",
                        help="Write per-pixel presence as a packed-bit Zarr "
                             "store (one group per species) instead of/in "
                             "addition to --save_presence's GPKG/TIF output. "
                             "Forces --sample_n 0. Independent of "
                             "--save_presence — both can be set together.")
    parser.add_argument("--presence_zarr_dir", default=None,
                        help="Output dir for the presence Zarr store "
                             "(default: {out_dir}/{climate}/presence_zarr)")
    parser.add_argument("--presence_agg", type=int, default=32,
                        help="Aggregation factor for the Zarr store's Layer 2 "
                             "subpixel-count grid (default 32, i.e. 960 m at "
                             "30 m native resolution).")
    parser.add_argument("--presence_block", type=int, default=2_000_000,
                        help="Chunked-extract block size (EOO cells per "
                             "block), used only when --presence_zarr is set "
                             "AND n_eoo exceeds this. When triggered, the "
                             "dynamic env cache is extracted and predicted "
                             "in blocks — each block fetched ONCE for all "
                             "years, unlike --tile_mode which re-fetches "
                             "every tile on every year — so a wide-ranging "
                             "species never holds the full (n_eoo x n_years "
                             "x n_vars) cache in RAM and never re-reads the "
                             "same chunk redundantly. Rounded down to a "
                             "multiple of 8. Ignored for GPKG/TIF output "
                             "(--save_presence keeps using --tile_mode).")
    parser.add_argument("--presence_workers", type=int, default=1,
                        help="Chunked path only: number of processes to run "
                             "cell-blocks in parallel (default 1 = serial). "
                             "Blocks are independent, so this scales predict "
                             "time ~linearly with cores. Uses a fork-based "
                             "ProcessPoolExecutor; BLAS threads are capped "
                             "to 1/process (see top of file) to avoid "
                             "oversubscription — set --cpus-per-task to at "
                             "least this many in the SLURM wrapper.")
    parser.add_argument("--bootstrap_lc_dir", default=None,
                        help="Root dir of bootstrap landcover realization subdirs "
                             "(simulation__1/ … simulation__100/). "
                             "Triggers bootstrap mode; standard Zarr path is "
                             "skipped entirely.")
    parser.add_argument("--realization_idx", type=int, default=-1,
                        help="Which realization to run (1-indexed, matching "
                             "simulation__N dir names). -1 = run all realizations "
                             "found in bootstrap_lc_dir (default -1).")
    parser.add_argument("--bootstrap_buf_km", type=float, default=15.0,
                        help="Buffer around EOO bounding box (km) used when "
                             "computing derived variables on-the-fly in bootstrap "
                             "mode (default 15.0).")
    parser.add_argument("--bootstrap_workers", type=int, default=1,
                        help="Bootstrap mode only: max number of realizations "
                             "to run concurrently via a fork-based "
                             "ProcessPoolExecutor (default 1 = serial, matching "
                             "the old behavior). The ACTUAL worker count used is "
                             "capped further by --bootstrap_mem_budget_gb and "
                             "this species' buffered slice size -- see "
                             "_estimate_bootstrap_workers(). Set --cpus-per-task "
                             "to at least this many in the SLURM wrapper.")
    parser.add_argument("--bootstrap_mem_budget_gb", type=float, default=80.0,
                        help="Bootstrap mode only: approximate RAM budget (GB) "
                             "for the realization worker pool, used to cap "
                             "concurrent workers down for species with very "
                             "large buffered EOO slices (e.g. island-wide "
                             "species) so one --mem value in the sbatch script "
                             "is safe for every species in a taxon. Leave "
                             "headroom below the SLURM --mem request for the "
                             "parent process and OS overhead.")
    parser.add_argument("--no_resume", action="store_true",
                        help="Ignore any existing progress file and start the "
                             "year loop from scratch (progress file is "
                             "overwritten). Does not affect the skip-if-done "
                             "check for final output files.")
    parser.add_argument("--no_skip_done", action="store_true",
                        help="Run the species even if result_areas and "
                             "result_stats output files already exist. "
                             "Existing outputs will be overwritten.")
    args = parser.parse_args()

    if args.bootstrap_lc_dir and args.save_presence:
        print("ERROR: --bootstrap_lc_dir and --save_presence cannot be used "
              "together (presence outputs are not supported in bootstrap mode).",
              flush=True)
        sys.exit(1)

    if args.bootstrap_lc_dir and args.presence_zarr:
        print("ERROR: --bootstrap_lc_dir and --presence_zarr cannot be used "
              "together (presence outputs are not supported in bootstrap mode).",
              flush=True)
        sys.exit(1)

    # --save_presence / --presence_zarr are incompatible with stratified sampling
    if (args.save_presence or args.presence_zarr) and args.sample_n > 0:
        print("  NOTICE: --save_presence/--presence_zarr require exhaustive "
              "prediction; forcing --sample_n 0", flush=True)
        args.sample_n = 0

    t_start = time.time()
    sample_n = args.sample_n
    export_dir = args.export_dir or os.path.join(args.out_dir, "export")
    mode = "sampled" if sample_n > 0 else "exhaustive"

    print(f"forecast_zarr.py — species: {args.species} | "
          f"climate: {args.climate} | mode: {mode}", flush=True)

    # ─── 1. Load species config ───
    t0 = time.time()
    suffix = f"_{args.climate}" if args.climate != "noclim" else ""
    json_path = os.path.join(export_dir, f"{args.species}{suffix}_model.json")
    npz_path = os.path.join(export_dir, f"{args.species}{suffix}_eoo_idx.npz")
    if not os.path.exists(json_path):
        print(f"ERROR: {json_path} not found")
        sys.exit(1)
    sp = SpeciesConfig(args.species, json_path, npz_path=npz_path)
    print(f"  Species loaded: n_eoo={sp.n_eoo_cells}, "
          f"null_passed={sp.null_passed}, dpf={sp.dpf_state}, "
          f"threshold={sp.threshold} [{time.time()-t0:.1f}s]", flush=True)

    # ─── 2. Load grid metadata ───
    t0 = time.time()
    grid = load_grid_metadata(args.stack_dir)
    print(f"  Grid: {grid.nrow}x{grid.ncol}, {grid.n_years} years "
          f"[{time.time()-t0:.1f}s]", flush=True)

    # ─── Skip-if-done check ───
    clim_out_dir = os.path.join(args.out_dir, args.climate)
    areas_csv   = os.path.join(clim_out_dir, f"result_areas_{sp.name}.csv")
    stats_csv   = os.path.join(clim_out_dir, f"result_stats_{sp.name}.csv")
    progress_path = os.path.join(clim_out_dir, f"progress_{sp.name}.csv")

    if not args.no_skip_done:
        if os.path.exists(areas_csv) and os.path.exists(stats_csv):
            print(f"  SKIP: output files already exist for "
                  f"{sp.name} × {args.climate} — pass --no_skip_done to rerun.",
                  flush=True)
            return

    rows = sp.eoo_cells_row
    cols = sp.eoo_cells_col
    n_eoo = sp.n_eoo_cells
    use_sampling = (sample_n > 0 and n_eoo > sample_n)

    print(f"  EOO bbox: rows=[{rows.min()},{rows.max()}] "
          f"cols=[{cols.min()},{cols.max()}]", flush=True)

    # ─── Bootstrap mode ────────────────────────────────────────────────────────
    # Entered only when --bootstrap_lc_dir is supplied.  Standard mode is
    # completely untouched — no shared state, no refactoring, early return.
    if args.bootstrap_lc_dir:
        import re as _re

        # ── Discover realization indices ──
        if args.realization_idx >= 1:
            realization_indices = [args.realization_idx]
        else:
            real_dirs = sorted(
                [d for d in os.listdir(args.bootstrap_lc_dir)
                 if _re.match(r"simulation__\d+$", d)],
                key=lambda d: int(d.split("__")[1]))
            realization_indices = [int(d.split("__")[1]) for d in real_dirs]
            if not realization_indices:
                print(f"ERROR: no simulation__N dirs found in "
                      f"{args.bootstrap_lc_dir}", flush=True)
                sys.exit(1)
        n_real = len(realization_indices)
        print(f"  Bootstrap: {n_real} realization(s) "
              f"[{realization_indices[0]}..{realization_indices[-1]}]",
              flush=True)

        # ── Pixel size from first TIF ──
        first_tif = _bootstrap_lc_path(
            args.bootstrap_lc_dir, realization_indices[0], grid.year_start)
        if not os.path.exists(first_tif):
            print(f"ERROR: first bootstrap TIF not found: {first_tif}",
                  flush=True)
            sys.exit(1)
        with rasterio.open(first_tif) as _src:
            pixel_size_m = abs(_src.transform.a)
        print(f"  Pixel size: {pixel_size_m:.2f} m", flush=True)

        # Precompute focal kernel once — same pixel_size_m for all years/realizations
        focal_kernel_bs = _make_focal_kernel(pixel_size_m)
        print(f"  Focal kernel: {focal_kernel_bs.shape[0]}×{focal_kernel_bs.shape[1]} px "
              f"(r={focal_kernel_bs.shape[0]//2} px = "
              f"{focal_kernel_bs.shape[0]//2 * pixel_size_m:.0f} m)", flush=True)

        # ── EOO bbox + buffer (used for all TIF reads and derived var ops) ──
        row_min, row_max, col_min, col_max = sp.eoo_bbox
        buf_px = int(args.bootstrap_buf_km * 1000.0 / pixel_size_m)
        r0 = max(0, row_min - buf_px)
        r1 = min(grid.nrow, row_max + buf_px + 1)
        c0 = max(0, col_min - buf_px)
        c1 = min(grid.ncol, col_max + buf_px + 1)
        bs_window = rasterio.windows.Window(
            col_off=c0, row_off=r0, width=c1 - c0, height=r1 - r0)
        print(f"  Buffered slice: rows=[{r0},{r1-1}] cols=[{c0},{c1-1}] "
              f"({r1-r0}×{c1-c0} px, buf={buf_px}px="
              f"{args.bootstrap_buf_km:.1f}km)", flush=True)

        # ── Stratified sample (from realization 1, year_start — fixed for
        #    all realizations so uncertainty is not confounded with sampling) ──
        t0 = time.time()
        samp_info = None
        use_sampling_bs = (sample_n > 0 and n_eoo > sample_n)
        if use_sampling_bs:
            strata_tif = _bootstrap_lc_path(
                args.bootstrap_lc_dir, realization_indices[0], grid.year_start)
            lc_strata_slice = with_backoff(
                _read_lc_window, strata_tif, bs_window)
            strata = lc_strata_slice[rows - r0, cols - c0].astype(int)
            unique_s, counts_s = np.unique(strata, return_counts=True)
            print(f"  Strata (r={realization_indices[0]}, "
                  f"yr={grid.year_start}): "
                  f"{dict(zip(unique_s.tolist(), counts_s.tolist()))} "
                  f"[{time.time()-t0:.1f}s]", flush=True)
            samp_info = stratified_sample(strata, sample_n)
            active_idx_bs = samp_info["idx"]
            active_rows_bs = rows[active_idx_bs]
            active_cols_bs = cols[active_idx_bs]
            n_active_bs = len(active_idx_bs)
            print(f"  Sampled {n_active_bs} from {n_eoo}", flush=True)
        else:
            active_rows_bs = rows
            active_cols_bs = cols
            n_active_bs = n_eoo
            print(f"  Exhaustive: {n_active_bs} cells", flush=True)

        # Local coordinates within the buffered slice (constant for all years
        # and realizations — only recomputed once here)
        alr = active_rows_bs - r0   # active local rows
        alc = active_cols_bs - c0   # active local cols

        # ── Bioclim Zarr for climate scenarios (same data across realizations) ──
        clim_cache_bs = None
        if args.climate != "noclim":
            t0_clim = time.time()
            bio_vars_set = set()
            if sp.parsed is not None:
                for feat in sp.parsed.features:
                    if feat.var1.startswith("bio_"):
                        bio_vars_set.add(feat.var1)
                    if feat.var2 is not None and feat.var2.startswith("bio_"):
                        bio_vars_set.add(feat.var2)
            bio_vars_bs = tuple(sorted(bio_vars_set,
                                       key=lambda x: int(x.split("_")[1])))
            if len(bio_vars_bs) > 0:
                clim_dir_bs = os.path.join(args.stack_dir, args.climate)
                clim_ext_bs = with_backoff(
                    ZarrExtractor, clim_dir_bs, variables=bio_vars_bs)
                clim_cache_bs = with_backoff(
                    clim_ext_bs.extract_cells, active_rows_bs, active_cols_bs)
                print(f"  Climate Zarr: {len(bio_vars_bs)} vars "
                      f"[{time.time()-t0_clim:.1f}s]", flush=True)

        # ── Static data — same as standard mode, loaded once ──
        t0 = time.time()
        static_ele_bs, static_dst_bs = load_static_data(
            args.stack_dir, active_rows_bs, active_cols_bs)
        print(f"  Static data [{time.time()-t0:.1f}s]", flush=True)

        # ── Static partial sums — constant across all realizations ──
        t0 = time.time()
        static_partials_bs = None
        feat_class_bs = None
        if sp.null_passed and sp.parsed is not None:
            feat_class_bs = sp.feat_class
            valid_s = np.isfinite(static_ele_bs) & np.isfinite(static_dst_bs)
            static_partials_bs = np.zeros(n_active_bs, dtype=np.float64)
            if len(feat_class_bs["static"]) > 0 and valid_s.any():
                senv = {"elevation": static_ele_bs[valid_s],
                        "dST": static_dst_bs[valid_s]}
                sfm = compute_feature_matrix(
                    sp.parsed, senv, feat_class_bs["static"])
                static_partials_bs[valid_s] = (
                    sfm @ feat_class_bs["static_lambdas"])
            print(f"  Static partials: {int(valid_s.sum())}/{n_active_bs} "
                  f"valid [{time.time()-t0:.1f}s]", flush=True)

        clim_out_dir_bs = os.path.join(args.out_dir, args.climate)
        os.makedirs(clim_out_dir_bs, exist_ok=True)
        extinction_threshold_frac_bs = 0.01

        # ─── Realization dispatch ──────────────────────────────────────────
        # Skip-if-exists check happens per-realization inside
        # _compute_bootstrap_realization (resumability), but we also filter
        # here so the printed summary and worker count reflect only the
        # actual remaining work.
        def _real_done(r_idx):
            a = os.path.join(clim_out_dir_bs,
                             f"result_areas_{sp.name}_r{r_idx:03d}.csv")
            s = os.path.join(clim_out_dir_bs,
                             f"result_stats_{sp.name}_r{r_idx:03d}.csv")
            return os.path.exists(a) and os.path.exists(s)

        todo = [r for r in realization_indices if not _real_done(r)]
        n_skip = n_real - len(todo)
        if n_skip:
            print(f"  {n_skip}/{n_real} realization(s) already done — "
                  f"skipping.", flush=True)
        if not todo:
            print(f"  All {n_real} realization(s) already done. Nothing to do.",
                  flush=True)
            t_total = time.time() - t_start
            print(f"\nforecast_zarr.py bootstrap complete — "
                  f"{sp.name} × {args.climate}")
            print(f"  Total: {t_total:.1f}s ({t_total/60:.1f} min)")
            return

        n_slice_px = (r1 - r0) * (c1 - c0)
        n_workers = _estimate_bootstrap_workers(
            n_slice_px, args.bootstrap_mem_budget_gb, args.bootstrap_workers)
        n_workers = min(n_workers, len(todo))
        print(f"  Slice: {n_slice_px:,} px -> {n_workers} worker(s) "
              f"(--bootstrap_workers {args.bootstrap_workers}, "
              f"--bootstrap_mem_budget_gb {args.bootstrap_mem_budget_gb:.0f})",
              flush=True)

        globals()["_BS_CTX"] = {
            "sp": sp,
            "n_years": grid.n_years,
            "year_start": grid.year_start,
            "clim_out_dir_bs": clim_out_dir_bs,
            "use_sampling_bs": use_sampling_bs,
            "n_active_bs": n_active_bs,
            "feat_class_bs": feat_class_bs,
            "static_partials_bs": static_partials_bs,
            "static_ele_bs": static_ele_bs,
            "static_dst_bs": static_dst_bs,
            "clim_cache_bs": clim_cache_bs,
            "alr": alr,
            "alc": alc,
            "pixel_size_m": pixel_size_m,
            "focal_kernel_bs": focal_kernel_bs,
            "bootstrap_lc_dir": args.bootstrap_lc_dir,
            "extinction_threshold_frac_bs": extinction_threshold_frac_bs,
            "samp_info": samp_info,
            "bs_window": bs_window,
        }

        n_done = 0
        if n_workers > 1:
            ctx = mp.get_context("fork")
            with ProcessPoolExecutor(max_workers=n_workers,
                                     mp_context=ctx) as pool:
                for r_idx, elapsed, wrote in pool.map(
                        _compute_bootstrap_realization, todo):
                    n_done += 1
                    tag = f"{elapsed:.1f}s" if wrote else "skipped (race)"
                    print(f"  [{n_done}/{len(todo)}] Realization {r_idx}: "
                          f"{tag}", flush=True)
        else:
            for r_idx in todo:
                _, elapsed, wrote = _compute_bootstrap_realization(r_idx)
                n_done += 1
                tag = f"{elapsed:.1f}s" if wrote else "skipped (race)"
                print(f"  [{n_done}/{len(todo)}] Realization {r_idx}: "
                      f"{tag}", flush=True)

        t_total = time.time() - t_start
        print(f"\nforecast_zarr.py bootstrap complete — "
              f"{sp.name} × {args.climate}")
        print(f"  Realizations: {n_real} total, {n_skip} already done, "
              f"{len(todo)} computed this run ({n_workers} workers)")
        print(f"  Total: {t_total:.1f}s ({t_total/60:.1f} min)")
        return  # ← standard mode is NOT reached

    # ─── Standard mode (unchanged from here) ──────────────────────────────────

    # ─── 3. Stratified sampling ───
    t0 = time.time()
    samp_info = None
    extractor = with_backoff(ZarrExtractor, args.stack_dir)
    if use_sampling:
        # Need year-1 landcover for strata
        lc_y1 = extractor.read_cells_single_year(
            rows, cols, "landcover", 0)
        strata = lc_y1.astype(int)
        unique, counts = np.unique(strata, return_counts=True)
        print(f"  Strata: {dict(zip(unique.tolist(), counts.tolist()))}",
              flush=True)
        samp_info = stratified_sample(strata, sample_n)
        active_idx = samp_info["idx"]
        active_rows = rows[active_idx]
        active_cols = cols[active_idx]
        n_active = len(active_idx)
        print(f"  Sampled {n_active} from {n_eoo} "
              f"[{time.time()-t0:.1f}s]", flush=True)
    else:
        active_rows = rows
        active_cols = cols
        active_idx = np.arange(n_eoo)
        n_active = n_eoo
        print(f"  Exhaustive: {n_active} cells "
              f"[{time.time()-t0:.1f}s]", flush=True)

    # ─── 3b. Decide chunked-extract mode (large --presence_zarr species) ───
    # Unlike --tile_mode (which re-fetches each tile's full n-year cache on
    # EVERY year of the outer year loop — O(n_tiles x n_years) extract_cells
    # calls, each pulling all years just to use one), chunked mode fetches
    # each block ONCE and computes all its years from that single cached
    # extract — O(n_blocks) calls total. It also supports --presence_workers
    # parallelism (tile_mode does not). Only exhaustive --presence_zarr runs
    # are eligible; --save_presence GPKG/TIF output keeps using --tile_mode.
    block_size = max(8, (args.presence_block // 8) * 8)
    will_chunk = bool(args.presence_zarr) and (not use_sampling) \
        and (n_eoo > block_size)
    if will_chunk:
        print(f"  Chunked extract: n_eoo={n_eoo:,} > block={block_size:,} -> "
              f"{-(-n_eoo // block_size)} blocks (each fetched once for all "
              f"years; full cache never materialized)", flush=True)

    # ─── 4. Zarr extractor setup ───
    # Bulk mode (default): extract_cells() loads all cells × all years upfront.
    #   Peak RAM = O(n_cells × n_years × n_vars). Fine for most species.
    # Tile mode (--tile_mode): no upfront cache. EOO cells are grouped by
    #   256×256 Zarr tile; each tile is fed to extract_cells() independently
    #   inside the predict loop. Peak RAM = O(one_tile × n_years × n_vars).
    # Chunked mode (will_chunk): skipped here entirely — the block loop in
    #   section 7c does its own per-block extraction.

    use_tile_mode = args.tile_mode and not will_chunk
    t_extract = 0.0

    t0 = time.time()
    if will_chunk:
        cache = None
        print(f"  Zarr extract: deferred to chunked block loop", flush=True)
    elif not use_tile_mode:
        cache = with_backoff(extractor.extract_cells, active_rows, active_cols)
        t_extract = time.time() - t0
        print(f"  Zarr extract (bulk): {n_active} cells × {grid.n_years} yrs "
              f"× 5 vars [{t_extract:.1f}s]", flush=True)
        for vname in ("landcover", "dPF"):
            vals = cache[vname][:, 0]
            finite = vals[np.isfinite(vals)]
            if len(finite) > 0:
                print(f"    {vname} yr1: min={finite.min():.2f} "
                      f"max={finite.max():.2f} "
                      f"nan={int(np.sum(~np.isfinite(vals)))}/{len(vals)}",
                      flush=True)
    else:
        cache = None
        # Determine Zarr chunk dimensions from the first dynamic array.
        _probe = zarr.open_array(
            str(Path(args.stack_dir) / "landcover.zarr"), mode="r")
        # Shape is (n_years, nrow, ncol); chunks are (n_years, chunk_h, chunk_w)
        _chunk_h = int(_probe.chunks[1])
        _chunk_w = int(_probe.chunks[2])
        del _probe

        # Apply tile_factor: merge tile_factor × tile_factor Zarr chunks into
        # one logical tile.  Factor 1 = one chunk per tile (256×256 default);
        # factor N = N² chunks per tile (reduces loop iterations by N²).
        tf = max(1, args.tile_factor)
        _tile_h = _chunk_h * tf
        _tile_w = _chunk_w * tf

        # Pre-sort EOO cells by tile key so each tile's cells form a
        # contiguous slice. This mirrors extract_cells()'s internal logic
        # but at the outer level so we control which cells go in each call.
        _tile_row = active_rows // _tile_h
        _tile_col = active_cols // _tile_w
        _tile_keys = _tile_row.astype(np.int64) * 1_000_000 + \
                     _tile_col.astype(np.int64)
        _sort_idx = np.argsort(_tile_keys)
        _sorted_keys = _tile_keys[_sort_idx]
        _unique_keys, _tile_starts = np.unique(_sorted_keys, return_index=True)
        _tile_ends = np.append(_tile_starts[1:], n_active)
        n_tiles = len(_unique_keys)

        # tile_slices: list of index arrays into active_rows/cols, one per tile
        tile_slices = [_sort_idx[_tile_starts[i]:_tile_ends[i]]
                       for i in range(n_tiles)]
        del _sort_idx, _sorted_keys, _unique_keys, _tile_starts, _tile_ends
        del _tile_row, _tile_col, _tile_keys

        ram_per_tile_mb = (_tile_h * _tile_w * grid.n_years * 5 * 8) / 1e6
        print(f"  Tile mode: {n_active} cells across {n_tiles} tiles "
              f"({_tile_h}×{_tile_w} px, factor={tf}, "
              f"~{ram_per_tile_mb:.0f} MB/tile peak) "
              f"— cache deferred to predict loop",
              flush=True)

    # ─── 4b. Climate Zarr setup ───
    clim_cache = None
    bio_vars = ()
    clim_extractor = None
    if args.climate != "noclim":
        t0_clim = time.time()
        bio_vars_set = set()
        if sp.parsed is not None:
            for feat in sp.parsed.features:
                if feat.var1.startswith("bio_"):
                    bio_vars_set.add(feat.var1)
                if feat.var2 is not None and feat.var2.startswith("bio_"):
                    bio_vars_set.add(feat.var2)
        bio_vars = tuple(sorted(bio_vars_set,
                                key=lambda x: int(x.split("_")[1])))
        if len(bio_vars) > 0:
            clim_dir = os.path.join(args.stack_dir, args.climate)
            clim_extractor = with_backoff(
                ZarrExtractor, clim_dir, variables=bio_vars)
            if will_chunk:
                print(f"  Climate Zarr extract (chunked): "
                      f"{len(bio_vars)} vars — deferred to block loop",
                      flush=True)
            elif not use_tile_mode:
                clim_cache = with_backoff(
                    clim_extractor.extract_cells, active_rows, active_cols)
                print(f"  Climate Zarr extract (bulk): {n_active} cells × "
                      f"{grid.n_years} yrs × {len(bio_vars)} vars "
                      f"[{time.time()-t0_clim:.1f}s]", flush=True)
            else:
                print(f"  Climate Zarr extract (tile mode): "
                      f"{len(bio_vars)} vars — deferred to predict loop",
                      flush=True)
        else:
            print(f"  No bioclim features in model — "
                  f"climate Zarr extraction skipped", flush=True)

    # ─── 5. Load static data (DEM, dST) ───
    # Both modes: load EOO cells only from Zarr (no full-grid allocation).
    # Bulk mode loads all active cells now; tile mode loads per-tile inside
    # the predict loop using sliced indices into these arrays.
    t0 = time.time()
    static_ele, static_dst = load_static_data(
        args.stack_dir, active_rows, active_cols)
    print(f"  Static data [{time.time()-t0:.1f}s] "
          f"ele: [{np.nanmin(static_ele):.0f},{np.nanmax(static_ele):.0f}] "
          f"dST: [{np.nanmin(static_dst):.2f},{np.nanmax(static_dst):.2f}]",
          flush=True)

    # ─── 6. Precompute static partial sums ───
    # Bulk mode: compute for all active cells now.
    # Tile mode: computed per tile inside the predict loop (static_ele/dst
    #   are already EOO-length 1D arrays, so tile slicing is just indexing).
    t0 = time.time()
    static_partials = None
    feat_class = None
    if sp.null_passed and sp.parsed is not None:
        feat_class = sp.feat_class
        if not use_tile_mode:
            valid = np.isfinite(static_ele) & np.isfinite(static_dst)
            n_valid = int(valid.sum())
            static_partials = np.zeros(n_active, dtype=np.float64)
            if len(feat_class["static"]) > 0 and valid.any():
                valid_env = {"elevation": static_ele[valid],
                             "dST": static_dst[valid]}
                static_fm = compute_feature_matrix(sp.parsed, valid_env,
                                                   feat_class["static"])
                static_partials[valid] = static_fm @ feat_class["static_lambdas"]
            print(f"  Static partials: {n_valid}/{n_active} valid, "
                  f"{len(feat_class['static'])} static feats, "
                  f"{len(feat_class['dynamic'])} dynamic feats "
                  f"[{time.time()-t0:.1f}s]", flush=True)
            print(f"    static_partial range: "
                  f"[{static_partials[valid].min():.4f}, "
                  f"{static_partials[valid].max():.4f}]", flush=True)
        else:
            print(f"  Static partials: computed per tile in predict loop",
                  flush=True)

    # ─── 7. Initialize accumulator ───
    acc = AreaAccumulator(
        species_name=sp.name,
        n_years=grid.n_years,
        year_start=grid.year_start,
        null_passed=sp.null_passed,
        dpf_state=sp.dpf_state,
        threshold=sp.threshold or 0.0,
        mean_cell_km2=sp.mean_cell_km2,
        area_eoo_km2=sp.area_eoo_km2,
        lc_dom=sp.lc_dom,
        lc_all_formatted=sp.lc_all_formatted,
        median_dpf=float(sp.median_dpf),
        n_eoo_cells=int(n_eoo),
        use_sampling=use_sampling,
        sample_weights=samp_info["weights"] if samp_info else None,
        sample_strata=samp_info["strata"] if samp_info else None,
        samp_N_h=samp_info["N_h"] if samp_info else None,
        samp_n_h=samp_info["n_h"] if samp_info else None,
    )

    # ─── 7b. Presence Zarr writer (optional) ───
    # Uses the FULL, unsampled EOO ordering (rows/cols) — guaranteed to match
    # active_rows/active_cols 1:1 since --presence_zarr forces sample_n=0
    # above (use_sampling=False -> active_rows=rows, active_idx=arange(n_eoo)).
    pw = None
    if args.presence_zarr:
        from presence_writer import SpeciesPresenceWriter
        presence_zarr_dir = args.presence_zarr_dir or os.path.join(
            args.out_dir, args.climate, "presence_zarr")
        pw = SpeciesPresenceWriter(
            presence_zarr_dir, sp.name, rows, cols,
            n_years=grid.n_years, year_start=grid.year_start,
            ncol_native=grid.ncol, agg=args.presence_agg,
            attrs={
                "null_passed": bool(sp.null_passed),
                "dpf_state": sp.dpf_state,
                "threshold": float(sp.threshold or 0.0),
                "mean_cell_km2": float(sp.mean_cell_km2),
                "area_eoo_km2": float(sp.area_eoo_km2),
                "climate": args.climate,
            })
        print(f"  Presence Zarr: {presence_zarr_dir}/{sp.name} "
              f"(agg={args.presence_agg})", flush=True)

    # ─── 7c. Chunked block prediction (will_chunk only) ───
    # Replaces the entire year loop below: every block is fetched once and
    # all its years computed from that single extract, optionally in
    # parallel across --presence_workers processes. Populates acc (via
    # add_lc_count/add_pf_count/add_sdm_count) and pw (via place_block)
    # directly — result_areas/result_stats/presence Zarr all come out
    # identical in shape to the standard path's outputs.
    if will_chunk:
        t0 = time.time()
        n_blocks = -(-n_eoo // block_size)
        print(f"\nPredicting {grid.n_years} years × "
              f"{n_blocks} cell-blocks (chunked)...", flush=True)

        have_sdm = (sp.null_passed and sp.parsed is not None
                    and feat_class is not None)
        clim_dir_blk = (os.path.join(args.stack_dir, args.climate)
                        if bio_vars else None)

        # Read-only context shared with block workers (fork-inherited, never
        # pickled — only (c0, c1) bounds cross the process boundary, compact
        # packed results come back).
        globals()["_BLK_CTX"] = {
            "sp": sp, "feat_class": feat_class, "n_years": grid.n_years,
            "have_sdm": have_sdm,
            "agg": args.presence_agg, "ncol_coarse": pw.ncol_coarse,
            "n_coarse_cells": pw.n_coarse_cells,
            "rows": active_rows, "cols": active_cols,
            "static_ele": static_ele, "static_dst": static_dst,
            "static_partials": static_partials,
            "stack_dir": args.stack_dir, "bio_vars": bio_vars,
            "clim_dir": clim_dir_blk,
        }
        bounds = [(bi * block_size, min(n_eoo, bi * block_size + block_size))
                  for bi in range(n_blocks)]

        def _place(res, done):
            c0, bits, counts, peryear = res
            for m in bits:
                pw.place_block(m, c0, bits[m], counts[m])
            for y in range(grid.n_years):
                acc.add_lc_count(y, int(peryear["lc"][y]))
                if "pf" in peryear:
                    acc.add_pf_count(y, int(peryear["pf"][y]))
                if "sdm" in peryear:
                    acc.add_sdm_count(y, int(peryear["sdm"][y]))
            c1 = min(n_eoo, c0 + block_size)
            print(f"  block {done}/{n_blocks} cells [{c0:,}:{c1:,}] "
                  f"[{time.time() - t0:.1f}s]", flush=True)

        workers = max(1, args.presence_workers)
        if workers > 1:
            print(f"  parallel: {workers} worker processes over "
                  f"{n_blocks} blocks", flush=True)
            with ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=mp.get_context("fork")) as pool:
                for i, res in enumerate(pool.map(_compute_block, bounds), 1):
                    _place(res, i)
        else:
            for i, b in enumerate(bounds, 1):
                _place(_compute_block(b), i)

        # Replicate the standard (non-chunked) path's loop-break exactly: it
        # stops the FIRST year all applicable methods hit EXACTLY ZERO area
        # (see extinct_lc/pf/sdm = True gated on "area_yr == 0.0" below in
        # the standard loop) — NOT a 1%-of-area_eoo threshold (that ratchet
        # is applied separately, downstream, in AreaAccumulator.finalize()).
        # Using the wrong threshold here would truncate legitimate small-
        # but-nonzero years the standard path still counts. Chunked mode
        # computes every year/block eagerly, so truncate to match after
        # the fact; a method not applicable to this species (pf_counts is
        # None) counts as "already extinct" from year 0, matching how
        # extinct_pf/extinct_sdm are initialized in the standard path.
        ext_year = None
        for y in range(grid.n_years):
            ex_lc = (acc.lc_counts[y] == 0)
            ex_pf = (acc.pf_counts[y] == 0
                     if acc.pf_counts is not None else True)
            ex_sdm = (acc.sdm_counts[y] == 0
                      if acc.sdm_counts is not None else True)
            if ex_lc and ex_pf and ex_sdm:
                ext_year = y
                break
        if ext_year is not None and ext_year + 1 < grid.n_years:
            z = slice(ext_year + 1, grid.n_years)
            for arr in (acc.lc_counts, acc.pf_counts, acc.sdm_counts):
                if arr is not None:
                    arr[z] = 0
            for m in pw._methods_seen:
                pw._bits[m][z, :] = 0
                pw._counts[m][z, :] = 0
            print(f"  Extinction at {grid.year_start + ext_year}; truncated "
                  f"{grid.n_years - ext_year - 1} later years to absent",
                  flush=True)

        t_predict_chunked = time.time() - t0
        print(f"Prediction complete (chunked): {t_predict_chunked:.1f}s",
              flush=True)

    # ─── 7a. Resume from progress file (if any) ───
    # Per-method extinction flags — promoted to loop-level so extinct methods
    # are skipped on every subsequent year, not just checked at the end.
    # Defaults: pf and sdm start as "not applicable" (True = skip) unless
    # the species actually uses them; flipped to False below when applicable.
    extinct_lc  = False
    extinct_pf  = (sp.dpf_state != "dpf<1km")   # True = not applicable
    extinct_sdm = not (sp.null_passed and sp.parsed is not None)

    first_year_idx = 0  # year loop will start here; overridden on resume

    progress = ProgressTracker(progress_path)

    if not args.no_resume:
        prev_rows = ProgressTracker.load(progress_path)
    else:
        prev_rows = []
        if os.path.exists(progress_path):
            os.remove(progress_path)
            print(f"  --no_resume: cleared existing progress file", flush=True)

    if prev_rows:
        print(f"  Resuming from progress file: "
              f"{len(prev_rows)} year(s) already complete", flush=True)

        for row in prev_rows:
            yr_idx = row["year"] - grid.year_start

            # Backfill accumulator — SE is unknown for resumed years (set 0)
            if use_sampling:
                if row["lc_area"] is not None:
                    acc.add_year_weighted(yr_idx, "lc",
                                         {"area": row["lc_area"], "se": 0,
                                          "ci_lo": 0, "ci_hi": 0})
                if row["pf_area"] is not None:
                    acc.add_year_weighted(yr_idx, "pf",
                                         {"area": row["pf_area"], "se": 0,
                                          "ci_lo": 0, "ci_hi": 0})
                if row["sdm_area"] is not None:
                    acc.add_year_weighted(yr_idx, "sdm",
                                         {"area": row["sdm_area"], "se": 0,
                                          "ci_lo": 0, "ci_hi": 0})
            else:
                mcka = sp.mean_cell_km2
                if row["lc_area"] is not None:
                    acc.add_lc_count(yr_idx,
                                     int(round(row["lc_area"] / mcka)))
                if row["pf_area"] is not None:
                    acc.add_pf_count(yr_idx,
                                     int(round(row["pf_area"] / mcka)))
                if row["sdm_area"] is not None:
                    acc.add_sdm_count(yr_idx,
                                      int(round(row["sdm_area"] / mcka)))

            # Restore latest extinction flags from the most recent row
            extinct_lc  = row["lc_extinct"]
            extinct_pf  = row["pf_extinct"]
            extinct_sdm = row["sdm_extinct"]

        first_year_idx = prev_rows[-1]["year"] - grid.year_start + 1
        print(f"  Restored extinction state: "
              f"lc={extinct_lc} pf={extinct_pf} sdm={extinct_sdm}",
              flush=True)
        print(f"  Starting from year index {first_year_idx} "
              f"(calendar {grid.year_start + first_year_idx})", flush=True)

    progress.open_for_append()

    # ─── 7b. Set up presence output (optional) ───
    presence_dst = None
    presence_year_idx_set = set()
    presence_year_idx_list = []
    presence_band_of_year = {}
    presence_method = None
    n_presence_bands = 0
    presence_path = None
    # gpkg-mode state
    presence_gpkg_dir = None
    presence_raster_transform = None
    presence_raster_crs = None
    if args.save_presence:
        presence_year_idx_list = parse_presence_years(
            args.presence_years, grid.n_years, grid.year_start)
        presence_year_idx_set = set(presence_year_idx_list)

        presence_dir = args.presence_dir or os.path.join(
            args.out_dir, args.climate, "presence")

        if args.presence_format == "tif":
            # ── TIF mode (original behaviour) ──
            presence_method = select_presence_method(
                sp.null_passed, sp.dpf_state)
            presence_band_of_year = {
                yi: (i + 1) for i, yi in enumerate(presence_year_idx_list)
            }
            n_presence_bands = len(presence_year_idx_list)
            presence_path = os.path.join(
                presence_dir, f"presence_{sp.name}.tif")
            # dem_aligned.tif read for CRS/transform/profile metadata only
            # (no pixel data loaded)
            dem_path_pres = os.path.join(args.stack_dir, "dem_aligned.tif")
            presence_dst = open_presence_tif(
                presence_path, dem_path_pres, n_presence_bands)
            saved_years = [str(grid.year_start + yi)
                           for yi in presence_year_idx_list]
            print(f"  Presence raster: {presence_path}", flush=True)
            print(f"    method={presence_method} "
                  f"bands={n_presence_bands} "
                  f"years=[{saved_years[0]}..{saved_years[-1]}]", flush=True)

        else:  # gpkg mode
            # Read CRS/transform from dem_aligned.tif (metadata only, no pixels)
            dem_path_pres = os.path.join(args.stack_dir, "dem_aligned.tif")
            with rasterio.open(dem_path_pres) as _src:
                presence_raster_transform = _src.transform
                presence_raster_crs = _src.crs
            presence_gpkg_dir = presence_dir
            os.makedirs(presence_gpkg_dir, exist_ok=True)
            saved_years = [str(grid.year_start + yi)
                           for yi in presence_year_idx_list]
            # Determine which methods will produce files for this species
            _gpkg_methods = ["lc"]
            if sp.dpf_state == "dpf<1km":
                _gpkg_methods.append("pf")
            if sp.null_passed and sp.parsed is not None:
                _gpkg_methods.append("sdm")
            print(f"  Presence GeoPackages: {presence_gpkg_dir}", flush=True)
            print(f"    methods={_gpkg_methods} "
                  f"years=[{saved_years[0]}..{saved_years[-1]}]", flush=True)

    presence_written_year_idxs = set()

    def _write_presence_band(year_idx, presence_active_bool):
        """Scatter presence_active_bool (length n_active) to full grid
        and write as a single band to the open presence TIF.

        255 = nodata outside EOO, 0 = absent, 1 = present.
        """
        band_idx = presence_band_of_year[year_idx]
        buf = np.full((grid.nrow, grid.ncol), 255, dtype=np.uint8)
        buf[sp.eoo_cells_row, sp.eoo_cells_col] = 0
        if presence_active_bool.any():
            pr = presence_active_bool.astype(bool)
            buf[sp.eoo_cells_row[pr], sp.eoo_cells_col[pr]] = 1
        presence_dst.write(buf, indexes=band_idx)
        presence_dst.set_band_description(
            band_idx, str(grid.year_start + year_idx))
        presence_written_year_idxs.add(year_idx)

    def _write_presence_gpkg_method(year_idx, method_name,
                                    presence_active_bool):
        """Vectorise a presence bool vector and write a GeoPackage for one
        method × year combination.

        File naming convention:
          {presence_gpkg_dir}/presence_{species}_{method}_{year}.gpkg

        Parameters
        ----------
        year_idx : int
            0-based year index within the simulation.
        method_name : str
            One of 'lc', 'pf', 'sdm'.
        presence_active_bool : 1D bool array, length n_active
            True where the species is predicted present.
        """
        year = grid.year_start + year_idx
        fname = f"presence_{sp.name}_{method_name}_{year}.gpkg"
        out_path = os.path.join(presence_gpkg_dir, fname)

        # Scatter active-cell booleans onto the full grid (nrow × ncol)
        buf = np.zeros((grid.nrow, grid.ncol), dtype=np.uint8)
        if presence_active_bool.any():
            pr = presence_active_bool.astype(bool)
            buf[sp.eoo_cells_row[pr], sp.eoo_cells_col[pr]] = 1

        write_presence_gpkg(buf, presence_raster_transform,
                            presence_raster_crs, out_path)
        presence_written_year_idxs.add(year_idx)
        print(f"    GPKG [{method_name}] {year}: {out_path}", flush=True)

    # ─── 8. Predict loop ───
    # Outer loop: years.  Inner structure depends on mode:
    #
    # Bulk mode: cache is already in RAM. Each year slices columns with no I/O.
    #
    # Tile mode: no upfront cache. For each year, iterate over pre-computed
    #   tile_slices. For each tile, call extract_cells() on just that tile's
    #   cells (perfectly aligned with the Zarr chunk layout — all years come
    #   along for free). Accumulate lc/pf/sdm counts (and optionally bool
    #   arrays for presence output) across tiles, then commit to accumulator.
    #   Peak RAM = O(one_tile × n_years × n_vars).
    #
    #   Presence output in tile mode: if --save_presence is set, full-length
    #   bool arrays (n_active) are kept for scatter-back to the raster. Without
    #   --save_presence, only scalar counts are accumulated — no n_active arrays.

    n_years = grid.n_years
    need_bool_arrays = args.save_presence or args.presence_zarr  # raster/gpkg/zarr output

    def _all_extinct():
        return extinct_lc and extinct_pf and extinct_sdm

    t0 = time.time()
    if not will_chunk:
        print(f"\nPredicting {n_years} years "
              f"({'tile mode' if use_tile_mode else 'bulk'})...", flush=True)

    # will_chunk: section 7c already computed and wrote everything — this
    # loop is entirely skipped (empty range), matching how it skips the
    # bootstrap-mode early return above.
    for year_idx in (range(first_year_idx, n_years) if not will_chunk else ()):
        if _all_extinct():
            break

        if year_idx % 10 == 0:
            print(f"  Year {grid.year_start + year_idx} "
                  f"({year_idx + 1}/{n_years})...", flush=True)

        debug_yr = (year_idx == 0)

        if not use_tile_mode:
            # ── Bulk mode: slice columns from in-RAM cache ────────────────
            lc_raw   = cache["landcover"][:, year_idx]
            dpf_vals = cache["dPF"][:, year_idx]
            dsf_vals = cache["dSF"][:, year_idx]
            pfb_vals = cache["pf_buffer"][:, year_idx]
            sfb_vals = cache["sf_buffer"][:, year_idx]

            lc = lc_raw.copy()
            lc[(lc == 2) | (lc == 3)] = 3

            if debug_yr:
                unique_lc, lc_counts_yr = np.unique(
                    lc.astype(int), return_counts=True)
                print(f"    yr1 LC distribution: "
                      f"{dict(zip(unique_lc.tolist(), lc_counts_yr.tolist()))}",
                      flush=True)

            lc_above  = (np.isin(lc.astype(int), sp.lc_dom)
                         if not extinct_lc else None)
            pf_above  = (np.isin(lc.astype(int), [2, 3])
                         if sp.dpf_state == "dpf<1km" and not extinct_pf
                         else None)
            sdm_above = None

            if not extinct_sdm and sp.null_passed and sp.parsed is not None:
                env = {
                    "elevation":  static_ele.astype(np.float64),
                    "dST":        static_dst.astype(np.float64),
                    "landcover":  lc.astype(np.float64),
                    "dPF":        dpf_vals.astype(np.float64),
                    "dSF":        dsf_vals.astype(np.float64),
                    "pf_buffer":  pfb_vals.astype(np.float64),
                    "sf_buffer":  sfb_vals.astype(np.float64),
                }
                if clim_cache is not None:
                    for bio_var in clim_cache:
                        env[bio_var] = clim_cache[bio_var][
                            :, year_idx].astype(np.float64)

                valid = np.ones(n_active, dtype=bool)
                for v in env.values():
                    valid &= np.isfinite(v)

                if debug_yr:
                    n_nan_pv = {k: int((~np.isfinite(v)).sum())
                                for k, v in env.items()}
                    nans = {k: v for k, v in n_nan_pv.items() if v > 0}
                    print(f"    SDM: {int(valid.sum())}/{n_active} valid"
                          + (" NaNs: " + str(nans) if nans else ""),
                          flush=True)

                if valid.any():
                    env_valid = {k: v[valid] for k, v in env.items()}
                    dynamic_fm = compute_feature_matrix(
                        sp.parsed, env_valid, feat_class["dynamic"])
                    pred = predict_from_partial(
                        static_partials[valid], dynamic_fm,
                        feat_class["dynamic_lambdas"], sp.parsed)
                    sdm_above_valid = pred > sp.threshold
                    sdm_above = np.zeros(n_active, dtype=bool)
                    sdm_above[valid] = sdm_above_valid
                    if debug_yr:
                        print(f"    SDM pred: min={pred.min():.4f} "
                              f"max={pred.max():.4f} mean={pred.mean():.4f} "
                              f"threshold={sp.threshold} "
                              f"above={int(sdm_above_valid.sum())}/{int(valid.sum())}",
                              flush=True)
                else:
                    sdm_above = np.zeros(n_active, dtype=bool)
                    if debug_yr:
                        print(f"    SDM: all NaN, area=0", flush=True)

        else:
            # ── Tile mode: one extract_cells() call per tile ──────────────
            # Accumulators for this year across all tiles.
            # Scalar counts are always kept (cheap).
            # Full bool arrays only allocated when presence output is needed.
            lc_count_yr  = 0 if not extinct_lc else None
            pf_count_yr  = (0 if sp.dpf_state == "dpf<1km"
                            and not extinct_pf else None)
            sdm_count_yr = (0 if not extinct_sdm and sp.null_passed
                            and sp.parsed is not None else None)

            if need_bool_arrays:
                lc_above  = (np.zeros(n_active, dtype=bool)
                             if lc_count_yr is not None else None)
                pf_above  = (np.zeros(n_active, dtype=bool)
                             if pf_count_yr is not None else None)
                sdm_above = (np.zeros(n_active, dtype=bool)
                             if sdm_count_yr is not None else None)
            else:
                lc_above = pf_above = sdm_above = None

            for t_idx in tile_slices:
                t_rows = active_rows[t_idx]
                t_cols = active_cols[t_idx]

                # Fetch all years for this tile's cells in one aligned read
                t0_io = time.time()
                t_cache = with_backoff(
                    extractor.extract_cells, t_rows, t_cols)
                t_extract += time.time() - t0_io

                # Slice this year from the tile cache
                t_lc_raw = t_cache["landcover"][:, year_idx]
                t_lc = t_lc_raw.copy()
                t_lc[(t_lc == 2) | (t_lc == 3)] = 3

                if lc_count_yr is not None:
                    t_lc_above = np.isin(t_lc.astype(int), sp.lc_dom)
                    lc_count_yr += int(t_lc_above.sum())
                    if need_bool_arrays:
                        lc_above[t_idx] = t_lc_above

                if pf_count_yr is not None:
                    t_pf_above = np.isin(t_lc.astype(int), [2, 3])
                    pf_count_yr += int(t_pf_above.sum())
                    if need_bool_arrays:
                        pf_above[t_idx] = t_pf_above

                if sdm_count_yr is not None:
                    t_ele = static_ele[t_idx]
                    t_dst = static_dst[t_idx]
                    t_env = {
                        "elevation":  t_ele.astype(np.float64),
                        "dST":        t_dst.astype(np.float64),
                        "landcover":  t_lc.astype(np.float64),
                        "dPF":        t_cache["dPF"][:, year_idx].astype(
                                          np.float64),
                        "dSF":        t_cache["dSF"][:, year_idx].astype(
                                          np.float64),
                        "pf_buffer":  t_cache["pf_buffer"][:, year_idx].astype(
                                          np.float64),
                        "sf_buffer":  t_cache["sf_buffer"][:, year_idx].astype(
                                          np.float64),
                    }
                    if clim_extractor is not None and len(bio_vars) > 0:
                        t0_io = time.time()
                        t_clim = with_backoff(
                            clim_extractor.extract_cells, t_rows, t_cols)
                        t_extract += time.time() - t0_io
                        for bio_var in bio_vars:
                            t_env[bio_var] = t_clim[bio_var][
                                :, year_idx].astype(np.float64)

                    t_valid = np.ones(len(t_rows), dtype=bool)
                    for v in t_env.values():
                        t_valid &= np.isfinite(v)

                    if t_valid.any():
                        env_valid = {k: v[t_valid]
                                     for k, v in t_env.items()}

                        # Static partial sums for this tile
                        t_sp = np.zeros(len(t_rows), dtype=np.float64)
                        if len(feat_class["static"]) > 0:
                            s_env = {
                                "elevation": t_ele[t_valid],
                                "dST":       t_dst[t_valid],
                            }
                            sfm = compute_feature_matrix(
                                sp.parsed, s_env, feat_class["static"])
                            t_sp[t_valid] = sfm @ feat_class["static_lambdas"]

                        dynamic_fm = compute_feature_matrix(
                            sp.parsed, env_valid, feat_class["dynamic"])
                        pred = predict_from_partial(
                            t_sp[t_valid], dynamic_fm,
                            feat_class["dynamic_lambdas"], sp.parsed)
                        t_sdm_above = np.zeros(len(t_rows), dtype=bool)
                        t_sdm_above[t_valid] = pred > sp.threshold
                        sdm_count_yr += int(t_sdm_above.sum())
                        if need_bool_arrays:
                            sdm_above[t_idx] = t_sdm_above

                del t_cache  # release this tile's memory before next tile

            if debug_yr:
                if lc_count_yr is not None:
                    print(f"    yr1 LC above: {lc_count_yr} cells", flush=True)
                if sdm_count_yr is not None:
                    print(f"    yr1 SDM above: {sdm_count_yr} cells", flush=True)

        # ── Accumulate results ────────────────────────────────────────────

        lc_area_yr  = None
        pf_area_yr  = None
        sdm_area_yr = None

        # Method C: LC-only
        if not extinct_lc:
            if use_tile_mode:
                lc_count = lc_count_yr
            else:
                lc_count = int(lc_above.sum()) if lc_above is not None else 0
            if use_sampling:
                # sampling mode uses bool arrays regardless of tile_mode
                stats = weighted_area_stats(
                    lc_above, acc.sample_weights, acc.sample_strata,
                    acc.samp_N_h, acc.samp_n_h, sp.mean_cell_km2)
                acc.add_year_weighted(year_idx, "lc", stats)
                lc_area_yr = stats["area"]
                if debug_yr:
                    print(f"    LC: area={stats['area']:.2f} "
                          f"se={stats['se']:.2f}", flush=True)
            else:
                acc.add_lc_count(year_idx, lc_count)
                lc_area_yr = lc_count * sp.mean_cell_km2
                if debug_yr:
                    print(f"    LC: {lc_count} cells, "
                          f"area={lc_area_yr:.2f} km2", flush=True)
            if lc_area_yr == 0.0:
                extinct_lc = True
                print(f"  LC extinct at year "
                      f"{grid.year_start + year_idx}", flush=True)

        # Method B: PF-only
        if sp.dpf_state == "dpf<1km" and not extinct_pf:
            if use_tile_mode:
                pf_count = pf_count_yr
            else:
                pf_count = int(pf_above.sum()) if pf_above is not None else 0
            if use_sampling:
                stats = weighted_area_stats(
                    pf_above, acc.sample_weights, acc.sample_strata,
                    acc.samp_N_h, acc.samp_n_h, sp.mean_cell_km2)
                acc.add_year_weighted(year_idx, "pf", stats)
                pf_area_yr = stats["area"]
                if debug_yr:
                    print(f"    PF: area={stats['area']:.2f} "
                          f"se={stats['se']:.2f}", flush=True)
            else:
                acc.add_pf_count(year_idx, pf_count)
                pf_area_yr = pf_count * sp.mean_cell_km2
                if debug_yr:
                    print(f"    PF: {pf_count} cells, "
                          f"area={pf_area_yr:.2f} km2", flush=True)
            if pf_area_yr == 0.0:
                extinct_pf = True
                print(f"  PF extinct at year "
                      f"{grid.year_start + year_idx}", flush=True)

        # Method A: SDM
        if sp.null_passed and sp.parsed is not None and not extinct_sdm:
            if use_tile_mode:
                sdm_count = sdm_count_yr
            else:
                sdm_count = (int(sdm_above.sum())
                             if sdm_above is not None else 0)
            if use_sampling:
                stats = weighted_area_stats(
                    sdm_above, acc.sample_weights, acc.sample_strata,
                    acc.samp_N_h, acc.samp_n_h, sp.mean_cell_km2)
                acc.add_year_weighted(year_idx, "sdm", stats)
                sdm_area_yr = stats["area"]
                if debug_yr:
                    print(f"    SDM: area={stats['area']:.2f} "
                          f"se={stats['se']:.2f}", flush=True)
            else:
                if sdm_count > 0:
                    acc.add_sdm_count(year_idx, sdm_count)
                else:
                    if use_sampling:
                        acc.add_year_weighted(year_idx, "sdm",
                                              {"area": 0, "se": 0,
                                               "ci_lo": 0, "ci_hi": 0})
                sdm_area_yr = sdm_count * sp.mean_cell_km2
                if debug_yr:
                    print(f"    SDM: {sdm_count} cells, "
                          f"area={sdm_area_yr:.2f} km2", flush=True)
            if sdm_area_yr == 0.0:
                extinct_sdm = True
                print(f"  SDM extinct at year "
                      f"{grid.year_start + year_idx}", flush=True)

        # ── Presence output ──
        if args.save_presence and year_idx in presence_year_idx_set:
            if args.presence_format == "tif":
                if presence_method == "sdm":
                    pres_vec = (sdm_above if sdm_above is not None
                                else np.zeros(n_active, dtype=bool))
                elif presence_method == "pf":
                    pres_vec = (pf_above if pf_above is not None
                                else np.zeros(n_active, dtype=bool))
                else:
                    pres_vec = (lc_above if lc_above is not None
                                else np.zeros(n_active, dtype=bool))
                _write_presence_band(year_idx, pres_vec)
            else:
                if lc_above is not None:
                    _write_presence_gpkg_method(year_idx, "lc", lc_above)
                if pf_above is not None:
                    _write_presence_gpkg_method(year_idx, "pf", pf_above)
                if sdm_above is not None:
                    _write_presence_gpkg_method(year_idx, "sdm", sdm_above)

        # ── Presence Zarr output (independent of --save_presence) ──
        # lc_above/pf_above/sdm_above are complete, full-EOO-order bool
        # arrays at this point in both bulk and tile mode (None when that
        # method is not applicable or already extinct this year — simply
        # not written, which the store correctly reads back as all-absent).
        if pw is not None:
            if lc_above is not None:
                pw.add_year("lc", year_idx, lc_above)
            if pf_above is not None:
                pw.add_year("pf", year_idx, pf_above)
            if sdm_above is not None:
                pw.add_year("sdm", year_idx, sdm_above)

        # ── Write progress checkpoint ──
        progress.write_year(
            year=grid.year_start + year_idx,
            lc_area=lc_area_yr,
            pf_area=pf_area_yr,
            sdm_area=sdm_area_yr,
            lc_extinct=extinct_lc,
            pf_extinct=extinct_pf,
            sdm_extinct=extinct_sdm,
        )

    # End of year loop
    progress.close()

    if will_chunk:
        t_predict = t_predict_chunked  # already printed in section 7c
    else:
        t_predict = time.time() - t0
        print(f"Prediction complete: {t_predict:.1f}s", flush=True)

    # Finalize presence output (TIF padding)
    if args.save_presence and args.presence_format == "tif" \
            and presence_dst is not None:
        unwritten = [yi for yi in presence_year_idx_list
                     if yi not in presence_written_year_idxs]
        if unwritten:
            pad_buf = np.full((grid.nrow, grid.ncol), 255, dtype=np.uint8)
            pad_buf[sp.eoo_cells_row, sp.eoo_cells_col] = 0
            for yi in unwritten:
                b = presence_band_of_year[yi]
                presence_dst.write(pad_buf, indexes=b)
                presence_dst.set_band_description(
                    b, str(grid.year_start + yi))
            print(f"  Padded {len(unwritten)} post-extinction bands "
                  f"with absent", flush=True)
        presence_dst.update_tags(
            METHOD=presence_method,
            SPECIES=sp.name,
            CLIMATE=args.climate,
            SAVED_YEARS=",".join(str(grid.year_start + yi)
                                 for yi in presence_year_idx_list),
        )
        presence_dst.close()
        print(f"  Wrote: {presence_path}", flush=True)

    if args.save_presence and args.presence_format == "gpkg":
        n_written = len(presence_written_year_idxs)
        n_skipped = len(presence_year_idx_set) - n_written
        print(f"  GeoPackages written: {n_written} year(s) "
              f"({n_skipped} skipped — post-extinction)", flush=True)

    if pw is not None:
        pw_path = pw.close()
        print(f"  Presence Zarr written: {pw_path} "
              f"(methods={pw._methods_seen})", flush=True)

    # ─── 9. Finalize and write outputs ───
    os.makedirs(clim_out_dir, exist_ok=True)
    results = acc.finalize()
    results["areas"].to_csv(areas_csv, index=False)
    results["stats"].to_csv(stats_csv, na_rep="")
    print(f"  Wrote: {areas_csv}", flush=True)
    print(f"  Wrote: {stats_csv}", flush=True)

    # Delete progress file now that final outputs exist
    progress.delete()

    # ─── Summary ───
    t_total = time.time() - t_start
    print(f"\nforecast_zarr.py complete — {sp.name} × {args.climate}")
    print(f"  Zarr extraction: {t_extract:.1f}s")
    print(f"  Prediction:      {t_predict:.1f}s")
    print(f"  Total:           {t_total:.1f}s ({t_total/60:.1f} min)")


if __name__ == "__main__":
    main()
