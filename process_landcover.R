# process landcover layers
# Melanie Tietje

# Process landcover layers for buffer and distances to classes.
# Note: Some of the files get seriously big. Creating 6 digit numbers plus
# decimals in each cell in resulting layers will increase the file size
# significantly! Out files can be up to 700MB for common classes like SF
# Note 2: This is set up for parallel processing on a Windows machine!

library(data.table)
library(ggplot2)
theme_set(theme_classic())
library(sf)
library(mapview)
library(dismo)
library(terra)
library(tictoc)
library(snow)
library(parallel)

# obs_folder = "E:/observation_1_8-20-2024/"
obs_folder = '/scratch/zhz18039/fah20002/LCM_diversity/results/lc_map_for_sharing/'

# hind_folder = "E:/hindcast_1_8-20-2024/"
hind_folder = '/scratch/zhz18039/fah20002/LCM_diversity/results/land_change_modelling/publish_v1/hindcast/overwrite_v1/elevation_slope/'

# fore_folder = "E:/forecast_1_8-20-2024/"
fore_folder = '/scratch/zhz18039/fah20002/LCM_diversity/results/land_change_modelling/publish_v1/forecast/simulation_v1/'
# Cluster settings (these are further modified in the script)

total_memory = 128
available_cores <- detectCores()


# functions ------------------------------------------------------------------
get_distance_PF = function(x){
  tmp = terra::rast(x) # read raster
  tmp = tmp %in% c(2,3) # turn logical
  tmp = as.numeric(tmp) # turn binary
  tmp = terra::subst(tmp, 0, NA) # replace 0 with NA
  res = terra::distance(tmp) # get distances to cells with value 3
  values(res) = round(values(res),-1)
  out = gsub("\\.tif", "_dPF_round.tif", x) # build name for output file
  terra::writeRaster(res, out, overwrite=T) # write result
  gc()
}

get_distance_SF = function(x){
  tmp = terra::rast(x) # read raster
  tmp = tmp==4 # turn logical
  tmp = as.numeric(tmp) # turn binary
  tmp = terra::subst(tmp, 0, NA) # replace 0 with NA
  res = terra::distance(tmp) # get distances to cells with value 3
  values(res) = round(values(res),-1)
  out = gsub("\\.tif", "_dSF_round.tif", x) # build name for output file
  terra::writeRaster(res, out, overwrite=T) # write result
  gc()
}

get_buffer_PF = function(x){
  # x = name of a .tif to read
  # class = numeric indicating the class you want the buffer calculated for
  tmp = terra::rast(x) # read raster
  tmp = tmp %in% class # turn logical
  tmp = as.numeric(tmp) # turn binary
  res = terra::focal(tmp, w=41, fun="sum", expand=T, silent=F) # get 600m buffer
  values(res) = round(values(res),-1)
  out = gsub("\\.tif", paste0("_pf_600m.tif"), x) # build name for output file
  terra::writeRaster(res, out, overwrite=T) # write result
  gc()
}

get_buffer_SF = function(x){
  # x = name of a .tif to read
  # class = numeric indicating the class you want the buffer calculated for
  tmp = terra::rast(x) # read raster
  tmp = tmp %in% class # turn logical
  tmp = as.numeric(tmp) # turn binary
  res = terra::focal(tmp, w=41, fun="sum", expand=T, silent=F) # get 600m buffer
  values(res) = round(values(res),-1)
  out = gsub("\\.tif", paste0("_sf_600m.tif"), x) # build name for output file
  terra::writeRaster(res, out, overwrite=T) # write result
  gc()
}

# OBSERVATION --------------------------------------------------------------------

### Distance to PF and SF -----------------------------------------------------

## parallel: send filenames to the workers, read data there, process data  there, write on disk there
files = dir(obs_folder, full.names = T, pattern = "\\.tif")

# make cluster
memory_per_process = 10 # GB
mem_limit <- total_memory * 1024 * 1024 * 1024 # 128GB in bytes
node_mem_usage <- memory_per_process * 1024 * 1024 * 1024 # Approximate memory usage per node, 2GB as an example
max_nodes <- floor(mem_limit / node_mem_usage)
cl <- makeCluster(min(available_cores, max_nodes)-2, type = "SOCK")


# run PF
tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_distance_PF"))
result <- parLapply(cl, files, get_distance_PF)
toc() # 417 sec for 64 layers

# run SF
tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_distance_SF"))
result <- parLapply(cl, files, get_distance_SF)
toc() 

stopCluster(cl)

### Buffer 600m PF and SF  ----------------------------------------------------------

## focal neighbors (moving window, 600m radius: 1200 diam = 40) 

# make cluster
memory_per_process = 20 # GB
mem_limit <- total_memory * 1024 * 1024 * 1024 # 128GB in bytes
node_mem_usage <- memory_per_process * 1024 * 1024 * 1024 # Approximate memory usage per node, 2GB as an example
max_nodes <- floor(mem_limit / node_mem_usage)
cl <- makeCluster(min(available_cores, max_nodes)-2, type = "SOCK")

# run PF
tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_buffer_PF"))
result <- parLapply(cl, files, get_buffer_PF)
toc() # xx? sec for 64 layers

# run SF
tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_buffer_SF"))
result <- parLapply(cl, files, get_buffer_SF)
toc() 

stopCluster(cl)

# HINDCAST --------------------------------------------------------------------

# ## Years needed ----------------------------------------------------------------
# 
# dat = fread('../../DATA/Hispaniola_ranges/HispaniolaFrogData_v9_6-18-24.csv')
# dat$species_binom = paste(dat$Genus, dat$Species, sep="_")
# dat = dat[species_binom %in% names(which(table(dat$species_binom)>=3)), ]
#  
# frog_years = names(table(round(dat$Decimal_Year)))
frog_years = c(1500:1995)



### Distance to PF and SF -----------------------------------------------------

## parallel: send filenames to the workers, read data there, process data  there, write on disk there

files = dir(hind_folder, full.names = T, pattern = "[0-9]{4}\\.tif")
files = files[grepl(paste0(frog_years, collapse="|"), files)]


# make cluster
memory_per_process = 20 # GB
mem_limit <- total_memory * 1024 * 1024 * 1024 # 128GB in bytes
node_mem_usage <- memory_per_process * 1024 * 1024 * 1024 # Approximate memory usage per node, 2GB as an example
max_nodes <- floor(mem_limit / node_mem_usage)
cl <- makeCluster(min(available_cores, max_nodes)-2, type = "SOCK")


# run PF
tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_distance_PF"))
result <- parLapply(cl, files, get_distance_PF)
toc() # 417 sec for 64 layers

# run SF
tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_distance_SF"))
result <- parLapply(cl, files, get_distance_SF)
toc() 

stopCluster(cl)


### Buffer 600m PF and SF  ----------------------------------------------------------

## focal neighbors (moving window, 600m radius: 1200 diam = 40) 

# make cluster
memory_per_process = 20 # GB
mem_limit <- total_memory * 1024 * 1024 * 1024 # 128GB in bytes
node_mem_usage <- memory_per_process * 1024 * 1024 * 1024 # Approximate memory usage per node, 2GB as an example
max_nodes <- floor(mem_limit / node_mem_usage)
cl <- makeCluster(min(available_cores, max_nodes), type = "SOCK")



# run PF

# exclude files that exist already, no need to rerun them
ex = dir(hind_folder, pattern = "PF_600m\\.tif", full.names = F)
existing_years = regmatches(ex, regexpr("[0-9]{4}", ex))
files_in = files[!grepl(paste0(existing_years, collapse="|"), files)] # careful with forecast! the path name includes a year too


tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_buffer_PF"))
result <- parLapply(cl, files_in, get_buffer_PF)
toc() # xx? sec for 64 layers

# run SF

ex = dir(hind_folder, pattern = "SF_600m\\.tif", full.names = F)
existing_years = regmatches(ex, regexpr("[0-9]{4}", ex))
files_in = files[!grepl(paste0(existing_years, collapse="|"), files)] # careful with forecast! the path name includes a year too

tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_buffer_SF"))
result <- parLapply(cl, files_in, get_buffer_SF)
toc() 

stopCluster(cl)









# FORECAST --------------------------------------------------------------------

## Years needed ----------------------------------------------------------------

forecast_years = c(2023:2122)



### Distance to PF and SF -----------------------------------------------------

## parallel: send filenames to the workers, read data there, process data  there, write on disk there

files = dir(fore_folder, full.names = T, pattern = "simulation_v1_[0-9]{4}\\.tif")
files = files[grepl(paste0(forecast_years, collapse="|"), files)]

# make cluster
memory_per_process = 20 # GB
mem_limit <- total_memory * 1024 * 1024 * 1024 # 128GB in bytes
node_mem_usage <- memory_per_process * 1024 * 1024 * 1024 # Approximate memory usage per node, 2GB as an example
max_nodes <- floor(mem_limit / node_mem_usage)
cl <- makeCluster(min(available_cores, max_nodes), type = "SOCK")


# run PF (ca 20minutes on 6 cores)
tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_distance_PF"))
result <- parLapply(cl, files, get_distance_PF)
toc() 

# run SF
tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_distance_SF"))
result <- parLapply(cl, files, get_distance_SF)
toc() 

stopCluster(cl)



### Buffer 600m PF and SF  ----------------------------------------------------------

## focal neighbors (moving window, 600m radius: 1200 diam = 40) 

# make cluster
memory_per_process = 20 # GB
mem_limit <- total_memory * 1024 * 1024 * 1024 # 128GB in bytes
node_mem_usage <- memory_per_process * 1024 * 1024 * 1024 # Approximate memory usage per node, 2GB as an example
max_nodes <- floor(mem_limit / node_mem_usage)
cl <- makeCluster(min(available_cores, max_nodes)-2, type = "SOCK")


# exclude files that exist already, no need to rerun them
ex = dir(fore_folder, pattern = "PF_600m\\.tif", full.names = F)
existing_years = regmatches(ex, regexpr("[0-9]{4}", ex))
existing_years = paste0(existing_years, ".tif")
files_in = files[!grepl(paste0(existing_years, collapse="|"), files)] # careful with forecast! the path name includes a year too


# run PF
tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_buffer"))
result <- parLapply(cl, files_in, get_buffer, class=c(2,3))
toc() # xx? sec for 64 layers

# run SF
tic()
clusterEvalQ(cl, library(terra))
clusterExport(cl, c("get_buffer"))
result <- parLapply(cl, files, get_buffer, class=4)
toc() 

stopCluster(cl)



