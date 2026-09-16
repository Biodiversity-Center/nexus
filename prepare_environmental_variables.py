
import re, os
from os.path import join, basename
import rasterio
import numpy as np
from scipy.ndimage import distance_transform_edt, generic_filter
import gc
import scriptconfig as scfg
import time
from numba import jit

"""
python3 process_landcover.py \
    --rank=1 \
    --n_cores=1 \
    --lc_folder='/LCresults/lc_map_for_sharing/' \
    --out_folder='/preprocessing'

"""
class SDM(scfg.DataConfig):
    """
    The docstring will be the description in the CLI help
    """
    rank = scfg.Value(1, help='number of rank')
    n_cores = scfg.Value(1, help='number of cores')
    lc_folder = scfg.Value('/LCresults/lc_map_for_sharing/', type=str, help='folder that forecasted LC map is stored')
    out_folder = scfg.Value('/preprocessing', type=str, help='folder that output will be stored')
    max_year = scfg.Value('2122', help='maximum year to process')
    min_year = scfg.Value('2023', help='minimum year to process')
    
def main(cmdline=1, **kwargs):
    config = SDM.cli(cmdline=cmdline, data=kwargs, strict=True)
    print(config)
    
    rank = config['rank']
    n_cores = config['n_cores']
    lc_folder = config['fore_lc_folder']
    out_folder = config['out_folder']
    max_year = config['max_year']
    min_year = config['min_year']
    
    os.makedirs(out_folder, exist_ok=True)
    lc_folders = collect_tif_files(lc_folder, min_year, max_year)
    lc_folders.sort()
    lc_tif_list = lc_folders 
    print(f'Total number of images to process: {len(lc_tif_list)}')
        
    # HPC parallel processing
    count_block = len(lc_tif_list)
    each_core_block = int(np.ceil(count_block / n_cores))
    for i in range(0, each_core_block):
        index = rank - 1 + i * n_cores
        if index > count_block - 1:
            print('this is the last running task')
            continue
        
        # print(f'start processing...{lc_tif_list[index]}')
        start_time = time.time()        
        get_distance(lc_tif_list[index], 'pf', out_folder)
        get_distance(lc_tif_list[index], 'sf', out_folder)
        end_time = time.time()
        print(f'processing get_distance finished in {end_time - start_time} seconds')
        start_time = time.time()
        get_buffer(lc_tif_list[index], 'pf', 600, out_folder)
        get_buffer(lc_tif_list[index], 'sf', 600, out_folder)
        end_time = time.time()      
        print(f'processing get_buffer finished in {end_time - start_time} seconds')


def collect_tif_files(fore_lc_folder, min_year, max_year):
    tif_files = []
    
    # Iterate through all subdirectories in the fore_lc_folder
    for root, dirs, files in os.walk(fore_lc_folder):
        for dir_name in dirs:
            if dir_name.startswith('simulation'):
                sim_folder_path = os.path.join(root, dir_name)
                for file in os.listdir(sim_folder_path):
                    if file.endswith('.tif'):
                        year = file.split('_')[-1][:-4]
                        if int(year) >= int(min_year) and int(year) <= int(max_year):
                            tif_files.append(os.path.join(sim_folder_path, file))
    return tif_files

    
def get_distance(lc_tif_path, forest_type, out_folder):
    # build name for output file
    if forest_type == 'pf':
        out = re.sub(r'\.tif$', '_dPF_round.tif', lc_tif_path)
        out = join(out_folder, basename(out))
    else:    
        out = re.sub(r'\.tif$', '_dSF_round.tif', lc_tif_path)    
        out = join(out_folder, basename(out))    
    
    if not os.path.exists(out):
        # read raster    
        with rasterio.open(lc_tif_path) as src:
            tmp = src.read(1)
            transform = src.transform
            profile = src.profile       
        
        if forest_type == 'pf':            
            tmp = np.isin(tmp, [2, 3]).astype(np.float32)
        else:
            tmp = np.isin(tmp, 4).astype(np.float32)
        tmp[tmp == 0] = np.nan # replace 0 with NA (NaN in numpy)      
        res = distance_transform_edt(np.isnan(tmp)) * transform[0] # get distances to cells with value 3
        res = np.round(res, -1) # round values

        # write result
        profile.update(dtype=rasterio.int32, count=1, compress='lzw')
        with rasterio.open(out, 'w', **profile) as dst:
            dst.write(res.astype(rasterio.int32), 1)
        
        gc.collect()        
    else:
        print(f'{out} already exists')
    return None


@jit(nopython=True)
def custom_sum(values):
    """Custom sum function that returns np.nan if all values are np.nan."""
    if np.all(np.isnan(values)):
        return np.nan
    return np.nansum(values)


def get_buffer(lc_tif_path, forest_type, buffer_distance, out_folder):
    
    if forest_type == 'pf':
        out = re.sub(r'\.tif$', f'_{forest_type}_{buffer_distance}m.tif', lc_tif_path)
        out = join(out_folder, basename(out))
    else:        
        out = re.sub(r'\.tif$', f'_{forest_type}_{buffer_distance}m.tif', lc_tif_path)
        out = join(out_folder, basename(out))
        
    if not os.path.exists(out):
        # build name for output file    
        # out = join(out_folder, basename(out))    
        
        # read raster
        with rasterio.open(lc_tif_path) as src:
            tmp = src.read(1)
            transform = src.transform
            profile = src.profile

        if forest_type == 'pf':
            tmp = np.isin(tmp, [2,3]).astype(np.float32)            
        else:
            tmp = np.isin(tmp, [4]).astype(np.float32)
            
        tmp[tmp == 0] = np.nan
        
        # get 600m buffer (assuming 41x41 window corresponds to 600m)
        res = generic_filter(tmp, custom_sum, size=41, mode='constant')
        res[res == np.nan] = 0
        # round values
        res = np.round(res, -1)
        res[res < 0] = 0
        
        
        # write result
        profile.update(dtype=rasterio.int32, count=1, compress='lzw')
        with rasterio.open(out, 'w', **profile) as dst:
            dst.write(res.astype(rasterio.int32), 1)

        gc.collect()
    else:
        print(f'{out} already exists')
    return None
    
if __name__ == "__main__":
    main()