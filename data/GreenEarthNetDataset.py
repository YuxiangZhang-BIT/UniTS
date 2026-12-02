import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import os
import h5py

class GreenEarthNetDataset(Dataset):
    def __init__(self, 
                root,
                data_path,
                clip_nframe,
                img_size = 128,
                fp16 = False,
                split='train'):

        self.root = root
        self.filepaths = self._read_path(data_path)
        self.type = torch.float16 if fp16 else torch.float32
        self.clip_nframe = clip_nframe
        self.split = split

    def _read_path(self, txt_file):
        data_list = []
        with open(txt_file, 'r', encoding='utf-8') as file:
            for line in file:
                data_list.append(os.path.join(self.root, line.strip())) 
        return data_list
    
    def transforms(self, results):
        def to_tensor(array):
            t,c,h,w = array.shape
            array = np.transpose(array.reshape(t*c,h,w),(1,2,0))
            transform_image = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5]*c*t, std=[0.5]*c*t, inplace=True)
            ])
            array = transform_image(array).view(t,c,h,w)
            return array
        
        aug_array = [results['y'], results['masks']]
        results['y'], results['masks'] = aug_array
        results['y'] = to_tensor(results['y'].copy())
        results['cond_eobs'] = torch.from_numpy(results['cond_eobs'].copy())
        results['cond_dem'] = torch.from_numpy(results['cond_dem'].copy())
        results['masks'] = torch.from_numpy(results['masks'].copy())

        return results


    def mean_filter_with_mask(self, image_series, mask):
        image_series_pad = torch.cat([image_series[0:1,...], image_series, image_series[-1:,...]], dim=0)
        image_series_mean = (image_series_pad[:-2,...] + image_series_pad[2:,...]) / 2
        image_series[mask==0] = image_series_mean[mask==0]

        return image_series
    
    def get_results(self, idx):
        filepath = self.filepaths[idx]
        with h5py.File(filepath, 'r') as f:
            all_data = [np.array(f[key]) for key in f.keys()]
            eobsarr, lon_lat, mask, position_days, sen2arr, staticarr = all_data[0], all_data[1], all_data[2], all_data[3], all_data[4], all_data[5]
            total_frames = sen2arr.shape[0]
            frame_num = min(self.clip_nframe, total_frames)
            starting_idx = np.random.randint(0, total_frames - frame_num + 1)
            frame_idx = list(range(starting_idx, starting_idx + frame_num))
            metadata = {'position_days': torch.tensor(position_days[frame_idx], dtype=self.type), 'lon_lat': torch.tensor(lon_lat, dtype=self.type)}
            results = {
                "y": sen2arr,
                "masks": mask,
                "cond_eobs": eobsarr,
                "cond_dem": staticarr,
            }
            results = self.transforms(results)
            results['y'] = self.mean_filter_with_mask(results['y'], results['masks'].repeat(1,4,1,1))

            return {
                "y": results['y'][frame_idx].to(self.type),
                "x": results['y'][frame_idx].to(self.type),
                "masks": results['masks'][frame_idx].to(self.type),
                "cond_eobs": results['cond_eobs'][frame_idx].to(self.type),
                "cond_dem": results['cond_dem'].to(self.type),
                "metadata": metadata,
                "filepath": filepath
            }
            # return {
            #     "y": torch.tensor(results['y'][frame_idx], dtype=self.type),
            #     "x": torch.tensor(results['y'][frame_idx], dtype=self.type),
            #     "masks": torch.tensor(results['masks'][frame_idx], dtype=self.type),
            #     "cond_meso": torch.tensor(results['cond_meso'][frame_idx], dtype=self.type),
            #     "cond_stat": torch.tensor(results['cond_stat'], dtype=self.type),
            #     "metadata": metadata,
            #     "filepath": filepath
            # }
    
    def __len__(self,):
        return len(self.filepaths)
    
    def __getitem__(self, idx):
        if self.split == 'test':
            self.clip_nframe = 1000
        try:
            if os.path.exists(self.filepaths[idx]):
                results = self.get_results(idx)
            else:
                print(f"file {self.filepaths[idx]} not exist")
            torch.cuda.empty_cache() 
            if idx % 100 == 0:
                import gc
                gc.collect()
            return results
        except (RuntimeError, Exception, BaseException) as e:
                print(e, " : ", self.filepaths[idx])
                raise
        # while(True):
        #     try:
        #         results = self.get_results(idx)
        #     except (RuntimeError, Exception, BaseException) as e:
        #         print(e, " : ", self.filepaths[idx])
        #         raise

    
if __name__ == '__main__':

    root = '/lustre1/g/geog_geors/yxzhang/data/earthnet2021x/iid_h5'
    data_path = '/home/yxzhang7/code/cloud_rm/Official_VegeDiff/data_path_file/iid_path_file_h5.txt'
    dataset_train = GreenEarthNetDataset(root, data_path, clip_nframe=20, split='train')
    dataloader = torch.utils.data.DataLoader(dataset_train, batch_size=8, shuffle=True, num_workers=4, pin_memory=True)

    for pdx, samples in enumerate(dataloader): 
        print(samples['metadata'])

    