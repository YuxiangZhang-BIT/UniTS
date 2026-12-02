import os
import tqdm
import numpy as np
import datetime as dt
import multiprocessing
import numpy as np
import h5py
import h5py
import numpy as np
import xarray as xr
import pandas as pd

def process_time(data_path_list,h5_path,thread_id):
    if thread_id==0:
        data_path_list=tqdm.tqdm(data_path_list)
    s2_bands = ["B02", "B03", "B04", "B8A"]
    eobs_vars = ['fg', 'hu', 'pp', 'qq', 'rr', 'tg', 'tn', 'tx']
    eobs_agg = ['mean', 'min', 'max']
    static_vars = ['nasa_dem', 'alos_dem', 'cop_dem', 'esawc_lc', 'geom_cls']
    dl_cloudmask = True
    eobs_mean = xr.DataArray(data = [8.90661030749754, 2.732927619847993, 77.54440854529798, 1014.330962704611, 126.47924227500346, 1.7713217310829938, 4.770701430461286, 13.567999825718509], coords = {'variable': ['eobs_tg', 'eobs_fg', 'eobs_hu', 'eobs_pp', 'eobs_qq', 'eobs_rr', 'eobs_tn', 'eobs_tx']}) 
    eobs_std = xr.DataArray(data = [9.75620252236597, 1.4870108944469236, 13.511387994026359, 10.262645403460999, 97.05522895011327, 4.147967261223076, 9.044987677752898, 11.08198777356161], coords = {'variable': ['eobs_tg', 'eobs_fg', 'eobs_hu', 'eobs_pp', 'eobs_qq', 'eobs_rr', 'eobs_tn', 'eobs_tx']}) 

    # The variances of esawc_lc and geom_cls here have been changed. The variances have been set to the maximum values among these categories, thereby normalizing the data to between 0 and 1
    static_mean = xr.DataArray(data = [0.0, 0.0, 0.0, 0.0, 0.0], coords = {'variable': ['nasa_dem', 'alos_dem', 'cop_dem', 'esawc_lc', 'geom_cls']})
    static_std = xr.DataArray(data = [500.0, 500.0, 500.0, 100.0, 10.0], coords = {'variable': ['nasa_dem', 'alos_dem', 'cop_dem', 'esawc_lc', 'geom_cls']})
    # landcover ["forest", "shrub", "grass", "crop"]: [10, 20, 30, 40]
    min_lc = 10
    max_lc = 40
    noise_image_num=20
    for filepath in data_path_list:
        file_name = filepath.split('/')[-1]
        tile_name = filepath.split('/')[-2]
        if not os.path.exists(os.path.join(h5_path, tile_name)):
            os.makedirs(os.path.join(h5_path, tile_name))

        with xr.open_dataset(filepath) as minicube:
            # sen2arr-sentinel-2 RGBN, most of the parts with values greater than 1 are clouds
            sen2arr = minicube[[f"s2_{b}" for b in s2_bands]].to_array("band").isel(time = slice(4,None,5)).transpose("time", "band", "lat", "lon").values
            sen2arr[np.isnan(sen2arr)] = 0.0 # Fill NaNs!!
            sen2arr[sen2arr<0] = 0
            sen2arr[sen2arr>1] = 1  # T,4,H,W

            if dl_cloudmask:
                sen2mask = minicube.s2_dlmask.where(minicube.s2_dlmask > 0, 4*(~minicube.s2_SCL.isin([1,2,4,5,6,7]))).isel(time = slice(4,None,5)).transpose("time", "lat", "lon").values[:, None, ...]
                sen2mask[np.isnan(sen2mask)] = 4.
            else:
                sen2mask = minicube[["s2_mask"]].to_array("band").isel(time = slice(4,None,5)).transpose("time", "band", "lat", "lon").values
                sen2mask[np.isnan(sen2mask)] = 4.
            sen2mask = (sen2mask < 1.0).astype(bool)

            # E-OBS weather station data
            eobs = ((minicube[[f'eobs_{v}' for v in eobs_vars]].to_array("variable") - eobs_mean)/eobs_std).transpose("time", "variable")
            eobsarr = []
            if "mean" in eobs_agg:
                eobsarr.append(eobs.coarsen(time = 5, coord_func = "max").mean())
            if "min" in eobs_agg:
                eobsarr.append(eobs.coarsen(time = 5, coord_func = "max").min())
            if "max" in eobs_agg:
                eobsarr.append(eobs.coarsen(time = 5, coord_func = "max").max())
            eobsarr = np.concatenate(eobsarr, axis = 1)
            eobsarr[np.isnan(eobsarr)] = 0. 

            # Elevation map DEM
            staticarr = ((minicube[static_vars].to_array("variable") - static_mean)/static_std).transpose("variable", "lat", "lon").values
            staticarr[np.isnan(staticarr)] = 0. 

            # Select the land cover mask related to vegetation
            lc = minicube[['esawc_lc']].to_array("variable").transpose("variable", "lat", "lon").values
            lc[np.isnan(lc)] = 0
            lc = ((lc >= min_lc).astype(bool) & (lc <= max_lc).astype(bool))   # 1,H,W
            lc = lc[np.newaxis, ...].repeat(sen2mask.shape[0], 0)  # T,1,H,W

            # Merge the cloud mask and the land cover mask mask
            mask = (sen2mask & lc).astype(bool)  # T,1,H,W

            # Replace all cloud-covered areas with the average value of past images
            sen2arr_past = sen2arr[:-noise_image_num, ...] # t1,4,h,w
            sen2mask_past = sen2mask[:-noise_image_num, ...].repeat(sen2arr_past.shape[1], 1)  
            sen2arr_past = sen2arr_past * sen2mask_past
            sen2arr_past_mean = np.sum(sen2arr_past, axis=0)/(np.sum(sen2mask_past, axis=0)+1e-8) 
            sen2arr_past_mean = sen2arr_past_mean[np.newaxis, ...].repeat(sen2mask.shape[0], 0)
            sen2arr = sen2arr*sen2mask + sen2arr_past_mean*(1-sen2mask)    

            # Replace all non-vegetated pixels in the images with the average of non-vegetated pixels at all times
            sen2arr_non_vege_mean = np.mean(sen2arr, axis=0, keepdims=True).repeat(sen2mask.shape[0], 0) 
            lc_mask = lc.repeat(sen2mask.shape[1], 1)
            sen2arr = sen2arr * lc_mask + sen2arr_non_vege_mean * (1-lc_mask)

            lon_lat = [float(minicube['lon'][sen2mask.shape[-2]//2].values), float(minicube['lat'][sen2mask.shape[-1]//2].values)]
            sen2_time = minicube['time'].isel(time=slice(0, minicube['time'].shape[0], 5))
            timestamp=[pd.to_datetime(sen2_time[i]["time"].values).date() for i in range(len(sen2_time))]
            position_days = [(date - dt.date(date.year, 1, 1)).days for date in timestamp]
            minicube.close() 

        h5_data_path = os.path.join(h5_path,tile_name,file_name.replace('.nc', '.h5'))
        with h5py.File(h5_data_path, 'w') as h5_file:
            h5_file.create_dataset('eobsarr', data=eobsarr)
            h5_file.create_dataset('lon_lat', data=lon_lat)
            h5_file.create_dataset('mask', data=mask)
            h5_file.create_dataset('position_days', data=position_days)
            h5_file.create_dataset('sen2arr', data=sen2arr)
            h5_file.create_dataset('staticarr', data=staticarr)
        print(f"Data Save in {h5_path}")
        
    return

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/lustre1/g/geog_geors/yxzhang/data/earthnet2021x/train")
    parser.add_argument("--data_path", type=str, default="data_split/GreenEarth_train_path.txt")
    parser.add_argument("--save_path", type=str, default="./earthnet2021x/train_h5")
    parser.add_argument("--num_threads", type=int, default=0)
    args=parser.parse_args()

    root = args.root
    data_path = args.data_path
    save_path = args.save_path
    num_threads = args.num_threads
    data_path_list = []
    with open(data_path, 'r', encoding='utf-8') as file:
        for line in file:
            data_path_list.append(os.path.join(root, line.strip())) 
    if num_threads==0:
        process_time(data_path_list,save_path,0)
    else:
        train_data_process=multiprocessing.Pool(num_threads)
        for i in range(num_threads):
            start_id=i*len(data_path_list)//num_threads
            end_id=(i+1)*len(data_path_list)//num_threads
            train_data_process.apply_async(process_time,args=(data_path_list[start_id:end_id],
                                                         save_path,i))
        train_data_process.close()
        train_data_process.join()