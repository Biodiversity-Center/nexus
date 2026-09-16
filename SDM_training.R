# train_WXG2.R
# Fit a Maxent SDM for ONE species, run null-model validation, and save all
# training outputs.  Designed to be called once per species (e.g. by Snakemake
# or directly from the CLI).
#
# USAGE:
#   Rscript scripts/train_WXG2.R \
#     --species    Boana_heilprini \
#     --climate    noclim \
#     --occurrence_csv /opt/data/HispaniolaFrogData_v9_6-18-24_rev-10-27-24.csv \
#     --data_dir   /opt/data \
#     --out_dir    results
#
# --climate accepts exactly one of: noclim, ssp126, ssp585
#   noclim  — no climate layers used at all (elevation/dST/landcover/dPF/dSF/
#             pf_buffer/sf_buffer only), matches original behavior.
#   ssp126  — trained on wc_30s_{year}_ssp126.tif bioclim layers at each
#             occurrence year (falling back to the 1985 raster for any
#             occurrence year < 1985, since no climate data exists before
#             1985 for either scenario).
#   ssp585  — same as above but wc_30s_{year}_ssp585.tif.
#
# INPUTS  (via --data_dir):
#   landcover/hindcast_1492_1995/    }
#   landcover/observation_1996_2022/ } rasters for years with occurrences
#   landcover/forecast_2023_2122/    }
#   Input_variables/DEM.tif
#   Input_variables/distanceST.tif
#   Climate_data/                    (only if climate != noclim)
#
# OUTPUTS (written to --out_dir), suffixed by scenario
# ("" for noclim, "_ssp126" for ssp126, "_ssp585" for ssp585):
#   models/{species}{suffix}_maxent.rds           fitted dismo Maxent model object
#   training/{species}{suffix}_sdmdata.rds        presence+absence env data table
#   training/{species}{suffix}_presvals.rds       non-dedup'd presence env values
#   training/{species}{suffix}_evallist.rds       evaluation (threshold, AUC, CBI)
#   training/{species}{suffix}_null.rds           null-test result (pass/fail, q95 AUC)
#   export/{species}{suffix}_model.json           Python-readable model export
#   export/{species}{suffix}_eoo_mask.tif
#   export/{species}{suffix}_eoo_idx.npz
#
# SKIP LOGIC:
#   If all outputs for a given (species, scenario) pair already exist, the
#   script exits immediately, so running it twice is safe (idempotent). This
#   is now safe across scenarios too, since ssp126 and ssp585 no longer share
#   filenames with each other or with the old undifferentiated "_climate" run.
#
# NOTE ON PRE-EXISTING "_climate" OUTPUTS:
#   Older runs of train_WXG.R produced {species}_climate_* files. Those are
#   NOT touched or reused by this script — they were trained on ssp126 layers
#   but are ambiguous about it. This script always writes fresh
#   {species}_ssp126_* / {species}_ssp585_* files.

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
options(java.parameters = "-Xmx64g")

library(data.table)
library(dismo)
library(terra)
library(predicts)
library(tictoc)
library(enmSdmX)
library(rJava)
library(foreach)
library(doParallel)

# locate utils.R relative to this script so it works from any working dir
get_script_path <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("--file=", cmd_args, value = TRUE)
  
  if (length(file_arg) > 0) {
    # If run via Rscript
    return(dirname(sub("--file=", "", file_arg)))
  } else if (!is.null(sys.frames()[[1]]$ofile)) {
    # If run via source()
    return(dirname(sys.frames()[[1]]$ofile))
  } else {
    # Fallback to current working directory
    return(".")
  }
}

script_dir <- get_script_path()
source(file.path(script_dir, "utils.R"))

# ---------------------------------------------------------------------------
# 1. Parse command-line arguments (parsed once via utils.R::parse_cli)
# ---------------------------------------------------------------------------
.argv <- parse_cli()

species   <- get_arg(.argv, "species")
climate   <- get_arg(.argv, "climate",   "noclim")
data_dir  <- get_arg(.argv, "data_dir",  "/opt/data")
stack_dir <- get_arg(.argv, "stack_dir", "results/stacks")
out_dir   <- get_arg(.argv, "out_dir",   "results")
occ_csv   <- get_arg(.argv, "occurrence_csv",
                     file.path(data_dir, "HispaniolaFrogData_v9_6-18-24_rev-10-27-24.csv"))

if (!climate %in% c("noclim", "ssp126", "ssp585"))
  stop("--climate must be 'noclim', 'ssp126', or 'ssp585' (got: ", climate, ")")

cat("//////////////////\n")
cat("train_WXG2.R — species:", species, "| climate:", climate, "\n")
cat("data_dir:", data_dir, "| out_dir:", out_dir, "\n")
cat("//////////////////\n")

# ---------------------------------------------------------------------------
# 2. Define output paths and skip if already done
# ---------------------------------------------------------------------------
model_dir    <- file.path(out_dir, "models")
training_dir <- file.path(out_dir, "training")
for (d in c(model_dir, training_dir)) if (!dir.exists(d)) dir.create(d, recursive = TRUE)

# Suffix: scenario-specific for climate-trained models ("_ssp126"/"_ssp585"),
# "" for noclim. Unlike train_WXG.R, ssp126 and ssp585 no longer collide.
out_suffix   <- if (climate != "noclim") paste0("_", climate) else ""

model_path   <- file.path(model_dir,    paste0(species, out_suffix, "_maxent.rds"))
sdmdata_path <- file.path(training_dir, paste0(species, out_suffix, "_sdmdata.rds"))
presvals_path<- file.path(training_dir, paste0(species, out_suffix, "_presvals.rds"))
evallist_path<- file.path(training_dir, paste0(species, out_suffix, "_evallist.rds"))
null_path    <- file.path(training_dir, paste0(species, out_suffix, "_null.rds"))

export_dir   <- file.path(out_dir, "export")
json_path    <- file.path(export_dir, paste0(species, out_suffix, "_model.json"))
eoo_path     <- file.path(export_dir, paste0(species, out_suffix, "_eoo_mask.tif"))
npz_path     <- file.path(export_dir, paste0(species, out_suffix, "_eoo_idx.npz"))

# If all outputs exist (including Python exports), exit now
all_outputs <- c(model_path, sdmdata_path, presvals_path, evallist_path, null_path,
                 json_path, eoo_path, npz_path)
if (all(file.exists(all_outputs))) {
  cat("All outputs exist for", species, "— skipping.\n")
  quit(status = 0)
}

# ---------------------------------------------------------------------------
# 3. Load and filter occurrence data
# ---------------------------------------------------------------------------
tic("Section 3: load occurrences")
dat     <- fread(occ_csv)
dat$sp  <- paste(dat$Genus, dat$Species, sep = "_")
dat     <- dat[sp == species]
if (nrow(dat) == 0) stop("No occurrences found for species: ", species)

sp.col   <- "sp"
year.col <- "Decimal_Year"
lat.col  <- "LAT_BEST"
lon.col  <- "LONG_BEST"
dat[[year.col]] <- floor(dat[[year.col]])   # round to integer year

years <- sort(unique(dat[[year.col]]))
cat("Species:", species, "| occurrences:", nrow(dat), "| years:", length(years), "\n")
toc()

# ---------------------------------------------------------------------------
# 4. Load environmental rasters for occurrence years
# ---------------------------------------------------------------------------
tic("Section 4: load rasters")
lc_dirs <- c(
  file.path(data_dir, "landcover/hindcast_1492_1995"),
  file.path(data_dir, "landcover/observation_1996_2022"),
  file.path(data_dir, "landcover/forecast_2023_2122")
)

# Single NFS directory listing, then filter in-memory (saves ~12 NFS RPCs)
cat("Loading landcover rasters for", length(years), "years...\n")
all_lc_files <- dir(lc_dirs, full.names = TRUE)
year_pat     <- paste(years, collapse = "|")

land_files <- grep(paste0("(", year_pat, ")\\.tif$"), all_lc_files, value = TRUE)
cat(length(years), "years;", length(land_files), "landcover files.\n")
land     <- rast(land_files)
names(land) <- paste0("landcover", regmatches(basename(land_files), regexpr("[0-9]{4}", basename(land_files))))

dPF_files <- grep(paste0("(", year_pat, ")_dPF_round\\.tif$"), all_lc_files, value = TRUE)
cat(length(years), "years;", length(dPF_files), "dPF files.\n")
dPF_r    <- rast(dPF_files)
names(dPF_r) <- paste0("dPF", regmatches(basename(dPF_files), regexpr("[0-9]{4}", basename(dPF_files))))

dSF_files <- grep(paste0("(", year_pat, ")_dSF_round\\.tif$"), all_lc_files, value = TRUE)
cat(length(years), "years;", length(dSF_files), "dSF files.\n")
dSF_r    <- rast(dSF_files)
names(dSF_r) <- paste0("dSF", regmatches(basename(dSF_files), regexpr("[0-9]{4}", basename(dSF_files))))

pfb_files <- grep(paste0("(", year_pat, ")_pf_600m"), all_lc_files, value = TRUE)
cat(length(years), "years;", length(pfb_files), "pf_600m files.\n")
pfb_r    <- rast(pfb_files)
names(pfb_r) <- paste0("pf_buffer", regmatches(basename(pfb_files), regexpr("[0-9]{4}", basename(pfb_files))))

sfb_files <- grep(paste0("(", year_pat, ")_sf_600m"), all_lc_files, value = TRUE)
cat(length(years), "years;", length(sfb_files), "sf_600m files.\n")
sfb_r    <- rast(sfb_files)
names(sfb_r) <- paste0("sf_buffer", regmatches(basename(sfb_files), regexpr("[0-9]{4}", basename(sfb_files))))

dST      <- rast(file.path(data_dir, "Input_variables/distanceST.tif")); names(dST) <- "dST"
ele      <- rast(file.path(data_dir, "Input_variables/DEM.tif"));        names(ele) <- "ele"

env <- c(ele, dST, land, dPF_r, dSF_r, pfb_r, sfb_r)

# Add climate layers (if applicable)
if (climate != "noclim") {
  if (!climate %in% c("ssp126", "ssp585"))
    stop("--climate must be 'noclim', 'ssp126', or 'ssp585'")
  # Climate files: wc_30s_{year}_{scenario}.tif
  clim_years <- years
  if (any(years < 1985) & !(1985 %in% years))
    clim_years <- sort(unique(c(years, 1985)))
  clim_files <- file.path(data_dir, "Climate_data",
                           paste0("wc_30s_", clim_years, "_", climate, ".tif"))
  clim_files <- clim_files[file.exists(clim_files)]
  if (length(clim_files) == 0)
    stop("No climate files found for scenario: ", climate)
  # Load each climate file and name bands as bio_X_YYYY
  clim_list <- list()
  for (cf in clim_files) {
    yr <- regmatches(basename(cf), regexpr("[0-9]{4}", basename(cf)))
    r <- rast(cf)
    # Band names from TIF (e.g., bio_1, bio_2, ...) — append year suffix
    names(r) <- paste0(names(r), "_", yr)
    crs(r) <- crs(ele)
    clim_list <- c(clim_list, list(r))
  }
  clim <- do.call(c, clim_list)
  env  <- c(env, clim)
}
gc()
cat(nlyr(env), "total environmental layers.\n")
toc()

# ---------------------------------------------------------------------------
# 5. Extract presence values (time-matched per year)
# ---------------------------------------------------------------------------
tic("Section 5: extract presence values")
if (!file.exists(presvals_path)) {
  cordp <- vect(dat, geom = c(lon.col, lat.col), crs = "EPSG:4326", keepgeom = TRUE)
  cordp <- project(cordp, env)
  cat("Extracting presence env values per year...\n")
  presvals <- foreach(y = years, .combine = "rbind") %do% {
    cat("  year", y, "\r")
    cordp.y   <- cordp[values(cordp)[[year.col]] == y, ]
    env.n.y   <- c("ele", "dST", names(env)[grep(paste0(y, "$"), names(env))])
    if (climate != "noclim" & y < 1985)
      env.n.y <- c(env.n.y, names(env)[grep("bio_\\d+_1985$", names(env))])
    # Sort points by cell index for sequential disk reads (NFS speedup)
    cell_ids  <- terra::cellFromXY(env[[1]], terra::crds(cordp.y))
    cordp.y   <- cordp.y[order(cell_ids), ]
    tmp       <- terra::extract(env[[env.n.y]], cordp.y, bind = TRUE)
    names(tmp)<- gsub("\\d{4}$", "", names(tmp))
    names(tmp)<- gsub("_$", "",   names(tmp))
    tmp
  }
  cat("\n")
  presvals <- sort(presvals, v = sp.col)
  presvals$landcover <- landcover_merge(presvals$landcover)  # merge PW & PD → PF
  saveRDS(presvals, presvals_path)
  cat("Wrote:", presvals_path, "\n")
} else {
  presvals <- readRDS(presvals_path)
  cat("Loaded presvals from:", presvals_path, "\n")
}
toc()

# ---------------------------------------------------------------------------
# 6. Sample background points + extract env values → build sdmdata
# ---------------------------------------------------------------------------
tic("Section 6: background sample + extract")
if (!file.exists(sdmdata_path)) {
  # Deduplicate by species × location × year before background sampling
  presvals.dedup <- unique(as.data.table(presvals), by = c(sp.col, lat.col, lon.col, year.col))
  presvals.dedup <- vect(presvals.dedup, geom = c(lon.col, lat.col), crs = "EPSG:4326", keepgeom = TRUE)
  presvals.dedup <- project(presvals.dedup, env)

  mask_layer <- subst(land[[1]], 0, NA)
  crs_occ    <- crs(presvals.dedup)
  qabsence   <- 50     # pseudo-absence multiplier
  n.pres     <- nrow(presvals.dedup)
  n.abs      <- min(max(n.pres * qabsence, 3000), 10000)

  cat("Sampling", n.abs, "background points within 50 km buffer...\n")
  set.seed(0)
  x    <- terra::aggregate(buffer(presvals.dedup, width = 50000))
  mask <- mask(mask_layer, x)
  bg   <- predicts::backgroundSample(mask, n.abs, excludep = TRUE, tryf = 500)
  corda<- vect(bg, crs = crs_occ)
  corda<- cbind(corda, bg)

  # assign species name and sample years in same proportions as presences
  year_pool <- rep(values(presvals.dedup)[[year.col]], ceiling(n.abs / n.pres))[1:nrow(corda)]
  corda[[sp.col]]   <- species
  corda[[year.col]] <- year_pool
  names(corda)      <- c(lon.col, lat.col, sp.col, year.col)

  # extract env values for background points
  cat("Extracting background env values per year...\n")
  absvals <- foreach(y = years, .combine = "rbind") %do% {
    cat("  year", y, "\r")
    corda.y   <- corda[values(corda)[[year.col]] == y, ]
    env.n.y   <- c("ele", "dST", names(env)[grep(paste0(y, "$"), names(env))])
    if (climate != "noclim" & y < 1985)
      env.n.y <- c(env.n.y, names(env)[grep("bio_\\d+_1985$", names(env))])
    # Sort points by cell index for sequential disk reads (NFS speedup)
    cell_ids  <- terra::cellFromXY(env[[1]], terra::crds(corda.y))
    corda.y   <- corda.y[order(cell_ids), ]
    tmp       <- terra::extract(env[[env.n.y]], corda.y, bind = TRUE)
    names(tmp)<- gsub("\\d{4}$", "", names(tmp))
    names(tmp)<- gsub("_$", "",   names(tmp))
    tmp
  }
  cat("\n")
  absvals <- sort(absvals, v = sp.col)
  absvals$landcover <- landcover_merge(absvals$landcover)  # merge PW & PD → PF

  # Build combined presence/absence table
  sdm_pres <- data.table(
    species    = values(presvals.dedup)[[sp.col]],
    lat        = values(presvals.dedup)[[lat.col]],
    lng        = values(presvals.dedup)[[lon.col]],
    pb         = 1L,
    year       = values(presvals.dedup)[[year.col]],
    elevation  = presvals.dedup$ele,
    dST        = presvals.dedup$dST,
    landcover  = presvals.dedup$landcover,
    dPF        = presvals.dedup$dPF,
    dSF        = presvals.dedup$dSF,
    pf_buffer  = presvals.dedup$pf_buffer,
    sf_buffer  = presvals.dedup$sf_buffer
  )
  if (climate != "noclim")
    sdm_pres <- cbind(sdm_pres,
      as.data.table(presvals.dedup[, grep("^bio_", names(presvals.dedup))]))

  sdm_abs <- as.data.table(absvals)
  setnames(sdm_abs, c(sp.col, lon.col, lat.col, year.col, "ele"),
                    c("species", "lng", "lat", "year", "elevation"),
                    skip_absent = TRUE)
  sdm_abs$pb <- 0L

  sdmdata <- rbind(sdm_pres, sdm_abs)
  saveRDS(sdmdata, sdmdata_path)
  cat("Wrote:", sdmdata_path, "\n")
  gc()
} else {
  sdmdata <- readRDS(sdmdata_path)
  cat("Loaded sdmdata from:", sdmdata_path, "\n")
}
toc()

sdmdata$landcover <- as.factor(as.character(sdmdata$landcover))

# ---------------------------------------------------------------------------
# 7. Fit Maxent model
# ---------------------------------------------------------------------------
tic("Section 7: fit Maxent")
if (!file.exists(model_path)) {
  cat("Fitting Maxent for", species, "...\n")
  maxFile    <- file.path(model_dir, paste0(species, out_suffix))
  model_data <- sdmdata[, !c("year", "lat", "lng")]

  mm <- tryCatch({
    set.seed(1)
    dismo::maxent(
      x = model_data[, grep("elevation|dST|landcover|dPF|dSF|pf_buffer|sf_buffer|bio",
                            names(model_data)), with = FALSE],
      p = model_data$pb,
      removeDuplicates = FALSE,
      path = maxFile,
      factors = "landcover",
      jackknife = TRUE,
      args = c("-J", "-P", "-h",
               "writebackgroundpredictions=true",
               "outputformat=cloglog",
               "writeplotdata=TRUE")
    )
  }, error = function(e) {
    cat("ERROR fitting Maxent:", conditionMessage(e), "\n"); NULL
  })
  if (is.null(mm)) stop("Maxent failed for species: ", species)
  saveRDS(mm, model_path)
  cat("Wrote:", model_path, "\n")
  gc()
} else {
  mm <- readRDS(model_path)
  cat("Loaded model from:", model_path, "\n")
}
toc()

# ---------------------------------------------------------------------------
# 8. Null test (50 random-label permutations, FORK parallelism)
# ---------------------------------------------------------------------------
tic("Section 8: null test")
if (!file.exists(null_path)) {
  n_cores   <- min(as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "1")), 50L)
  cat("Running null test (50 reps,", n_cores, "cores) for", species, "...\n")

  null_data <- rbind(mm@presence, mm@absence)
  n_pres    <- nrow(mm@presence)

  cl <- parallel::makeCluster(n_cores, type = "PSOCK")
  parallel::clusterEvalQ(cl, {
    options(java.parameters = "-Xmx4g")
    library(rJava)
    library(dismo)
  })
  doParallel::registerDoParallel(cl)

  null_auc <- foreach(r = 1:50, .combine = "c",
                      .export = c("null_data", "n_pres")) %dopar% {
    i    <- sample(nrow(null_data), n_pres)
    pres <- null_data[i, ]
    absc <- null_data[-i, ]
    d    <- data.frame(rbind(pres, absc))
    v    <- c(rep(1L, nrow(pres)), rep(0L, nrow(absc)))
    m    <- dismo::maxent(d, v)
    dismo::evaluate(pres, absc, m)@auc
  }

  parallel::stopCluster(cl)

  null_q95  <- quantile(null_auc, 0.95, na.rm = TRUE)
  # Compute training AUC by evaluating the model on its own training data
  # (avoids depending on the exact row-name in mm@results, which varies by dismo version)
  train_auc <- evaluate(p = predict(mm, mm@presence),
                        a = predict(mm, mm@absence))@auc
  passed    <- isTRUE(train_auc > null_q95)

  null_result  <- list(
    null_auc   = null_auc,
    null_q95   = null_q95,
    train_auc  = train_auc,
    passed     = passed,
    species    = species
  )
  saveRDS(null_result, null_path)
  cat("Null test result for", species, "— passed:", passed,
      "(train AUC:", round(train_auc, 3), "> null q95:", round(null_q95, 3), ")\n")
  cat("Wrote:", null_path, "\n")
} else {
  null_result <- readRDS(null_path)
  cat("Loaded null result from:", null_path, "(passed:", null_result$passed, ")\n")
}
toc()

# ---------------------------------------------------------------------------
# 9. Evaluation (AUC, CBI, threshold) — only for species that passed null test
# ---------------------------------------------------------------------------
tic("Section 9: evaluation")
if (!file.exists(evallist_path)) {
  if (!null_result$passed) {
    cat("Species", species, "failed the null test; skipping detailed evaluation.\n")
    # Save a minimal eval entry so downstream scripts can check null status
    eval_entry <- list(model = mm, threshold = NULL, CBI = NULL,
                       eval = NULL, species = species,
                       null_passed = FALSE)
    saveRDS(eval_entry, evallist_path)
    cat("Wrote minimal evallist (null failed):", evallist_path, "\n")
    # Don't quit — fall through to section 10 to create export files
  }

  cat("Evaluating model for", species, "...\n")

  # Reuse already-extracted env values from sdmdata (no raster I/O needed)
  env_cols  <- grep("elevation|dST|landcover|dPF|dSF|pf_buffer|sf_buffer|bio",
                    names(sdmdata), value = TRUE)
  pres_data <- sdmdata[pb == 1, ..env_cols]
  abs_data  <- sdmdata[pb == 0, ..env_cols]
  pvals_all <- data.table(maxent = predict(mm, pres_data), pb = 1L)
  avals_all <- data.table(maxent = predict(mm, abs_data),  pb = 0L)

  eval_obj  <- evaluate(p = pvals_all$maxent, a = avals_all$maxent)
  cbi       <- enmSdmX::evalContBoyce(pres = na.omit(pvals_all$maxent),
                                      contrast = na.omit(avals_all$maxent))
  thresh    <- dismo::threshold(eval_obj)

  eval_entry <- list(
    model      = mm,
    eval       = eval_obj,
    threshold  = thresh,
    CBI        = cbi,
    species    = species,
    null_passed= TRUE
  )
  saveRDS(eval_entry, evallist_path)
  cat("Wrote:", evallist_path, "\n")
} else {
  cat("Evallist already exists:", evallist_path, "\n")
}
toc()

# ---------------------------------------------------------------------------
# 10. Export for Python forecast pipeline (JSON + EOO mask GeoTIFF)
# ---------------------------------------------------------------------------
tic("Section 10: export")
if (!dir.exists(export_dir)) dir.create(export_dir, recursive = TRUE)

if (!file.exists(json_path) || !file.exists(eoo_path) || !file.exists(npz_path)) {
  cat("Exporting Python-readable model + EOO mask...\n")
  source(file.path(script_dir, "maxent_lambdas.R"))

  # Load needed objects if not in memory
  if (!exists("null_result")) null_result <- readRDS(null_path)
  if (!exists("presvals"))    presvals    <- readRDS(presvals_path)
  if (!exists("sdmdata"))     sdmdata     <- readRDS(sdmdata_path)
  sdmdata$landcover <- as.factor(as.character(sdmdata$landcover))

  null_passed_export <- null_result$passed

  # Parse lambdas and compute threshold
  threshold_export <- NULL
  lambdas_export   <- NULL
  if (null_passed_export) {
    if (!exists("mm"))         mm         <- readRDS(model_path)
    if (!exists("eval_entry")) eval_entry <- readRDS(evallist_path)
    threshold_export <- eval_entry$threshold$spec_sens
    parsed <- parse_lambdas(mm@lambdas)

    # Build features list for JSON
    feat_list <- lapply(parsed$features, function(f) {
      list(
        name    = f$name,
        type    = f$type,
        var1    = f$var1,
        var2    = if (is.na(f$var2)) NULL else f$var2,
        lambda_ = f$lambda,
        fmin    = f$fmin,
        fmax    = f$fmax,
        knot    = if (is.na(f$knot)) NULL else f$knot,
        level   = if (is.na(f$level)) NULL else f$level
      )
    })
    lambdas_export <- list(
      features = feat_list,
      lpn      = parsed$lpn,
      dn       = parsed$dn,
      entropy  = parsed$entropy,
      n_training = parsed$n_training
    )
  }

  # EOO construction (same as forecast.R)
  dem_path_export <- file.path(stack_dir, "dem_aligned.tif")
  if (!file.exists(dem_path_export))
    dem_path_export <- file.path(data_dir, "Input_variables/dem_mosaic.tif")

  ele_export <- rast(dem_path_export); names(ele_export) <- "elevation"
  z_export   <- vect(sdmdata[pb == 1], geom = c("lng", "lat"), crs = "EPSG:4326")
  z_export   <- project(z_export, ele_export)
  z_buff_export <- terra::convHull(terra::aggregate(buffer(z_export, 3000)))

  elev_buf   <- 100
  ele_min_e  <- min(z_export$elevation, na.rm = TRUE) - elev_buf
  ele_max_e  <- max(z_export$elevation, na.rm = TRUE) + elev_buf
  ele_export <- crop(ele_export, ext(z_buff_export))
  ele_mask_e <- clamp(ele_export, lower = ele_min_e, upper = ele_max_e, values = FALSE)
  ele_mask_e <- ele_mask_e != 0
  ele_mask_e[ele_mask_e != 0] <- 1; ele_mask_e[ele_mask_e == 0] <- NA
  eoo_rast_e <- mask(ele_mask_e, z_buff_export)

  # Cell area: DEM is Albers Equal Area (metres), so all cells have identical area.
  # No latitude correction needed — equal-area projection preserves area by definition.
  res_m           <- res(eoo_rast_e)
  mean_cell_km2_e <- (res_m[1] / 1000) * (res_m[2] / 1000)
  eoo_cells_e     <- which(!is.na(terra::values(eoo_rast_e)[, 1]))
  n_eoo_e         <- length(eoo_cells_e)
  area_eoo_e      <- n_eoo_e * mean_cell_km2_e

  # Compute global row/col indices via integer offset (no 42M-element XY round-trip)
  ref_rast   <- rast(dem_path_export)
  ref_ncol   <- ncol(ref_rast)
  col_offset <- as.integer(round((xmin(eoo_rast_e) - xmin(ref_rast)) / xres(ref_rast)))
  row_offset <- as.integer(round((ymax(ref_rast)   - ymax(eoo_rast_e)) / yres(ref_rast)))
  crop_ncol  <- ncol(eoo_rast_e)
  local_row  <- as.integer((eoo_cells_e - 1L) %/% crop_ncol)
  local_col  <- as.integer((eoo_cells_e - 1L) %%  crop_ncol)
  eoo_rows_0 <- local_row + row_offset
  eoo_cols_0 <- local_col + col_offset
  eoo_global_cells <- (eoo_rows_0 * ref_ncol) + eoo_cols_0 + 1L  # 1-based for TIF write
  cat("Computed", length(eoo_rows_0), "global EOO cell indices\n")

  # Write EOO mask TIF (kept for backward compat, not needed by Python)
  if (!file.exists(eoo_path)) {
    eoo_full <- ref_rast[[1]]
    terra::values(eoo_full) <- 0L
    eoo_full[eoo_global_cells] <- 1L
    terra::writeRaster(eoo_full, eoo_path, datatype = "INT1U",
                       overwrite = TRUE, gdal = c("COMPRESS=DEFLATE"))
    cat("Wrote EOO mask:", eoo_path, "\n")
  }

  # Presvals summary
  dpf_median_e <- median(presvals$dPF, na.rm = TRUE)
  dpf_state_e  <- ifelse(dpf_median_e < 1000, "dpf<1km", "dpf>1km")
  lc_tab_e     <- table(presvals$landcover)
  lc_dom_e     <- lc.dom.nPF.assigner(lc_tab_e)
  lc_code_names_e <- c("1"="Developed","2"="PrimaryWetForest","3"="PrimaryDryForest",
                        "4"="SecondaryForest","5"="ShrubGrass","6"="Water",
                        "7"="Wetland","8"="Other")
  la_e <- lc_tab_e
  names(la_e) <- lc_code_names_e[names(la_e)]
  lc_all_fmt <- paste(names(la_e), la_e, sep=":", collapse=";")

  # Save EOO indices as .npz via binary transfer (no CSV text serialization)
  rows_bin <- tempfile(fileext = ".bin")
  cols_bin <- tempfile(fileext = ".bin")
  writeBin(eoo_rows_0, rows_bin, size = 4L, endian = "little")
  writeBin(eoo_cols_0, cols_bin, size = 4L, endian = "little")
  py_script <- tempfile(fileext = ".py")
  writeLines(c(
    "import numpy as np",
    paste0("rows = np.fromfile('", rows_bin, "', dtype='<i4')"),
    paste0("cols = np.fromfile('", cols_bin, "', dtype='<i4')"),
    paste0("np.savez_compressed('", npz_path, "', rows=rows, cols=cols)")
  ), py_script)
  system2("python3", py_script)
  unlink(c(rows_bin, cols_bin, py_script))
  cat("Wrote EOO index npz:", npz_path, "\n")

  # Build export object (no row/col indices — those are in .npz)
  export_obj <- list(
    species          = species,
    climate_scenario = climate,   # noclim / ssp126 / ssp585 — records which
                                   # scenario's layers actually trained this
                                   # model (absent from the old train_WXG.R
                                   # export, which is what caused the
                                   # ssp126/ssp585 ambiguity).
    null_passed = null_passed_export,
    threshold   = threshold_export,
    lambdas     = lambdas_export,
    eoo = list(
      mean_cell_km2 = mean_cell_km2_e,
      area_eoo_km2  = area_eoo_e,
      n_eoo_cells   = n_eoo_e
    ),
    presvals = list(
      median_dPF         = dpf_median_e,
      dpf_state          = dpf_state_e,
      lc_dom             = as.integer(unname(lc_dom_e)),
      lc_all_formatted   = lc_all_fmt
    )
  )

  jsonlite::write_json(export_obj, json_path, auto_unbox = TRUE, pretty = TRUE, digits = NA)
  cat("Wrote model JSON:", json_path, "\n")
} else {
  cat("Python exports already exist for", species, "\n")
}
toc()

cat("//////////////////\n")
cat("train_WXG2.R complete for", species, "| climate:", climate, "\n")
cat("//////////////////\n")
