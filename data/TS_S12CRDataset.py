import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import csv
# from utils import *
from data.utils import *

class TS_S12CRDataset(Dataset):
    def __init__(self, root, data_path, clip_nframe, size=None, split='train', rescale=True):
        self.size = size
        self.root = root
        self.clip_nframe = clip_nframe
        self.interpolation = Image.BICUBIC
        self.split = split
        self.rescale = rescale
        self.items_s1, self.items_s2, self.items_s2wcld = self._read_path(data_path)
        self.transform = transforms.Compose([
            transforms.Resize(size, interpolation=Image.BICUBIC),
            transforms.CenterCrop(size)
        ])
            
    def _read_path(self, csv_file):
        vid_list_s1, vid_list_s2, vid_list_wcld = [], [], []
        with open(csv_file, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                vid_list_s1.append(os.path.join(self.root, row['s1_path']))
                vid_list_s2.append(os.path.join(self.root, row['s2_path']))
                vid_list_wcld.append(os.path.join(self.root, row['wcld_path']))
        return vid_list_s1, vid_list_s2, vid_list_wcld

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
    
    def __getitem__(self, idx):
        try:
            if self.split == 'test':
                self.clip_nframe = 1000 # select all the frames
            curv_s1, curv_s2, curv_s2wcld = self.items_s1[idx], self.items_s2[idx], self.items_s2wcld[idx]
            frames_s1, _ = self.get_h5_frames(curv_s1, 's1')
            frames_s2, meta_s2 = self.get_h5_frames(curv_s2, 's2')
            frames_s2wcld, _ = self.get_h5_frames(curv_s2wcld, 's2')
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
                    frames_s2wcld = torch.cat([frames_s2wcld, frames_s2wcld[-pad_len:]], dim=0)
                else:
                    tmp_frames_s1 = [frames_s1]
                    tmp_frames_s2 = [frames_s2]
                    tmp_frames_s2wcld = [frames_s2wcld]
                    for i in range(pad_len // frames_s1.shape[0]):
                        tmp_frames_s1.append(frames_s1)
                        tmp_frames_s2.append(frames_s2)
                        tmp_frames_s2wcld.append(frames_s2wcld)
                    tmp_frames_s1 = torch.cat(tmp_frames_s1, dim=0)
                    tmp_frames_s2 = torch.cat(tmp_frames_s2, dim=0)
                    tmp_frames_s2wcld = torch.cat(tmp_frames_s2wcld, dim=0)
                    if pad_len % frames_s1.shape[0] != 0:
                        frames_s1 = torch.cat([tmp_frames_s1, frames_s1[-(pad_len % frames_s1.shape[0]):]], dim=0)
                        frames_s2 = torch.cat([tmp_frames_s2, frames_s2[-(pad_len % frames_s2.shape[0]):]], dim=0)
                        frames_s2wcld = torch.cat([tmp_frames_s2wcld, frames_s2wcld[-(pad_len % frames_s2wcld.shape[0]):]], dim=0)
                    else:
                        frames_s1 = tmp_frames_s1
                        frames_s2 = tmp_frames_s2
                        frames_s2wcld = tmp_frames_s2wcld
            masks = torch.zeros_like(frames_s2[:,0]).unsqueeze(1) 
        else:
            masks = torch.zeros_like(frames_s2[:,0]).unsqueeze(1) 

        if self.rescale:
            return {
                'cond': frames_s1 * 2. - 1.,
                'y': frames_s2[:,[1,2,3,4,5,6,7,8,11,12,],:,:] * 2. - 1.,
                'x': frames_s2wcld[:,[1,2,3,4,5,6,7,8,11,12,],:,:] * 2. - 1.,
                'masks': masks,
                'metadata': meta_s2,
                'name': curv_s2,
            }
        else:
            return {
                'cond': frames_s1,
                'y': frames_s2[:,[1,2,3,4,5,6,7,8,11,12,],:,:],
                'x': frames_s2wcld[:,[1,2,3,4,5,6,7,8,11,12,],:,:],
                'masks': masks,
                'metadata': meta_s2,
                'name': curv_s2,
            }


if __name__ == '__main__':

    root = '/lustre1/g/geog_geors/yxzhang/data/allclear'
    data_path = 'data_split/TS_S12CR_train.csv'
    dataset_train = TS_S12CRDataset(root, data_path, clip_nframe=8, size=128, split='test', rescale=True)
    dataloader = torch.utils.data.DataLoader(dataset_train)

    for pdx, samples in enumerate(dataloader): 
        print(samples['metadata'])
        log_trans_mp4_eval(samples['x'].permute(0,2,1,3,4), samples['x'].permute(0,2,1,3,4), torch.cat((samples['y'], samples['cond']), dim=2).permute(0,2,1,3,4), 1, '', 'acrmcld', [])