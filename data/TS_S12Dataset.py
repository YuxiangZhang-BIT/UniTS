import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import csv
# from utils import *
from data.utils import *

class TS_S12Dataset(Dataset):
    def __init__(self, root, data_path, clip_nframe, size=None, split='train', rescale=True, miss_rate=None):
        self.size = size
        self.root = root
        self.clip_nframe = clip_nframe
        self.interpolation = Image.BICUBIC
        self.split = split
        self.rescale = rescale
        self.miss_rate = miss_rate
        self.items_s1, self.items_s2, self.items_cldmsk = self._read_path(data_path)
        self.transform = transforms.Compose([
            transforms.Resize(size, interpolation=Image.BICUBIC),
            transforms.CenterCrop(size)
        ])

    def _read_path(self, csv_file):
        vid_list_s1, vid_list_s2, vid_list_cldmsk = [], [], []
        with open(csv_file, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                vid_list_s1.append(os.path.join(self.root, row['s1_path']))
                vid_list_s2.append(os.path.join(self.root, row['s2_path']))
                vid_list_cldmsk.append(os.path.join(self.root, row['cldmsk_path']))
        return vid_list_s1, vid_list_s2, vid_list_cldmsk
    
    def __len__(self):
        return len(self.items_s1)

    def __skip_sample__(self, idx):
        if idx == len(self.items_s1) - 1:
            return self.__getitem__(0)
        else:
            return self.__getitem__(idx+1)

    def get_h5_frames(self, curv, modality):
        if modality == 'mask':
            frames = read_time_slices_h5(curv, 1000, time_dim=0, channel_last=True)
            metadata = None
        else:
            frames, metadata = read_time_slices_h5_metadata(curv, self.clip_nframe, time_dim=0, channel_last=True)
        
        frames = self.transform(torch.tensor(frames, dtype=torch.float).permute(0,3,1,2))
        if modality in ('s1', 's2'):
            frames = normalize_sen2_L2(frames, min_val=None, max_val=None)

        return frames, metadata

    def select_random_masks(self, mask, num_frames):
        T = mask.shape[0]
        indices = torch.randperm(T)[:num_frames]
        selected_frames = torch.index_select(mask, 0, indices)
        return selected_frames
    
    def select_fixed_masks(self, mask, num_frames):
        # Select the cloud mask from cldmsk based on a fixed seed
        torch.manual_seed(42)
        T = mask.shape[0]
        indices = torch.randperm(T)[:num_frames]
        # indices = torch.arange(0, num_frames)
        selected_frames = torch.index_select(mask, 0, indices)
        return selected_frames

    def select_miss_rate_masks(self, mask, num_frames, miss_rate=0.4):
        torch.manual_seed(42)
        num_miss_frames = int(num_frames * miss_rate)
        miss_indices = torch.randperm(num_frames)[:num_miss_frames]
        
        selected_frames = mask.clone()
        selected_frames[miss_indices] = 1
        
        return selected_frames
    
    def __getitem__(self, idx):
        try:
            if self.split == 'test':
                self.clip_nframe = 1000 # select all the frames
            curv_s1, curv_s2, curv_cldmsk = self.items_s1[idx], self.items_s2[idx], self.items_cldmsk[idx]
            frames_s1, _ = self.get_h5_frames(curv_s1, 's1')
            frames_s2, meta_s2 = self.get_h5_frames(curv_s2, 's2')
            frames_cldmsk, _ = self.get_h5_frames(curv_cldmsk, 'mask') # 0-cloud free, 1-cloud cover
        except Exception as e:
            print(f"Failed with Exception: {e}")
            # raise RuntimeError
            return self.__skip_sample__(idx)

        if self.split == 'train':
            if frames_s1.shape[0] < self.clip_nframe:
                pad_len = self.clip_nframe-frames_s1.shape[0]
                if pad_len <= frames_s1.shape[0]:
                    frames_s1 = torch.cat([frames_s1, frames_s1[-pad_len:]], dim=0)
                    frames_s2 = torch.cat([frames_s2, frames_s2[-pad_len:]], dim=0)
                else:
                    tmp_frames_s1 = [frames_s1]
                    tmp_frames_s2 = [frames_s2]
                    for i in range(pad_len // frames_s1.shape[0]):
                        tmp_frames_s1.append(frames_s1)
                        tmp_frames_s2.append(frames_s2)
                    tmp_frames_s1 = torch.cat(tmp_frames_s1, dim=0)
                    tmp_frames_s2 = torch.cat(tmp_frames_s2, dim=0)
                    if pad_len % frames_s1.shape[0] != 0:
                        frames_s1 = torch.cat([tmp_frames_s1, frames_s1[-(pad_len % frames_s1.shape[0]):]], dim=0)
                        frames_s2 = torch.cat([tmp_frames_s2, frames_s2[-(pad_len % frames_s2.shape[0]):]], dim=0)
                    else:
                        frames_s1 = tmp_frames_s1
                        frames_s2 = tmp_frames_s2
                    assert frames_s1.shape[0] == self.clip_nframe, f'Invalid frame shape {frames_s1.shape}'
            masks = self.select_random_masks(frames_cldmsk, self.clip_nframe)
        else:
            self.clip_nframe = frames_s2.shape[0]
            if self.miss_rate:
                frames_cldmsk = torch.zeros(self.clip_nframe, 1, frames_s2.shape[-2], frames_s2.shape[-1])
                masks = self.select_miss_rate_masks(frames_cldmsk, self.clip_nframe, self.miss_rate)
            else:
                masks = self.select_fixed_masks(frames_cldmsk, self.clip_nframe)
        
        if masks.shape[0] < self.clip_nframe:
            pad_len = self.clip_nframe-masks.shape[0]
            torch.manual_seed(42)
            indices = torch.randperm(masks.shape[0])[:pad_len]
            pad_masks = torch.index_select(masks, 0, indices)
            masks = torch.cat([masks, pad_masks], dim=0)

        masks = torch.where(masks > 0, 1.0, masks)
        masks = torch.where(masks < 0, 0.0, masks)
        masks = torch.where(torch.isnan(masks), 1.0, masks)
        frames_s2wmsk = frames_s2.clone()
        flag = (masks == 1).expand_as(frames_s2wmsk)
        frames_s2wmsk[flag] = 1   
        coverage_per_f = torch.mean(masks, dim=(1, 2, 3))
        coverage_seq = torch.sum(coverage_per_f > 0)/torch.numel(coverage_per_f)

        if self.rescale:
            return {
                'cond': frames_s1 * 2. - 1.,
                'y': frames_s2[:,[1,2,3,4,5,6,7,8,11,12,],:,:] * 2. - 1.,
                'x': frames_s2wmsk[:,[1,2,3,4,5,6,7,8,11,12,],:,:] * 2. - 1.,
                'masks': masks,
                'coverage_seq': coverage_seq,
                'metadata': meta_s2,
                'name': curv_s2,
            }
        else:
            return {
                'cond': frames_s1,
                'y': frames_s2[:,[1,2,3,4,5,6,7,8,11,12,],:,:],
                'x': frames_s2wmsk[:,[1,2,3,4,5,6,7,8,11,12,],:,:],
                'masks': masks,
                'coverage_seq': coverage_seq,
                'metadata': meta_s2,
                'name': curv_s2,
            }


if __name__ == '__main__':

    root = '/lustre1/g/geog_geors/yxzhang/data/allclear'
    data_path = 'data_split/TS_S12_train.csv'
    dataset_train = TS_S12Dataset(root, data_path, clip_nframe=8, size=128, split='test', rescale=True, miss_rate=0.3)
    dataloader = torch.utils.data.DataLoader(dataset_train)

    for pdx, samples in enumerate(dataloader): 
        print(samples['metadata'])
        log_trans_mp4_eval(samples['x'].permute(0,2,1,3,4), samples['x'].permute(0,2,1,3,4), torch.cat((samples['y'], samples['cond']), dim=2).permute(0,2,1,3,4), 1, '', 'acrmcld', [])