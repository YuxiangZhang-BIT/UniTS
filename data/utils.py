import os
import random
import sys
from datetime import datetime, timedelta
from glob import glob
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import gdown
from einops import rearrange
import torchvision
import imageio
import einops
from matplotlib.cm import get_cmap
import h5py
import datetime as dt
from pyproj import Proj

def percentile_normalization(
    img,
    lower: float = 2,
    upper: float = 98,
    axis: int = None,
) :
    """Applies percentile normalization to an input image.

    Specifically, this will rescale the values in the input such that values <= the
    lower percentile value will be 0 and values >= the upper percentile value will be 1.
    Using the 2nd and 98th percentile usually results in good visualizations.

    Args:
        img: image to normalize
        lower: lower percentile in range [0,100]
        upper: upper percentile in range [0,100]
        axis: Axis or axes along which the percentiles are computed. The default
            is to compute the percentile(s) along a flattened version of the array.

    Returns:
        normalized version of ``img``

    .. versionadded:: 0.2
    """
    assert lower < upper
    lower_percentile = np.percentile(img, lower, axis=axis)
    upper_percentile = np.percentile(img, upper, axis=axis)
    img_normalized: np.typing.NDArray[np.int_] = np.clip(
        (img - lower_percentile) / (upper_percentile - lower_percentile + 1e-5), 0, 1
    )
    # img_normalized = (img_normalized - np.min(img_normalized, axis=(0, 1))) / (
    #     np.max(img_normalized, axis=(0, 1)) - np.min(img_normalized, axis=(0, 1))
    # )
    return img_normalized

def percentile_normalization_perframes(
    img,
    lower: float = 2,
    upper: float = 98,
    axis: int = None,
) :
    """Applies percentile normalization to an input image.

    Specifically, this will rescale the values in the input such that values <= the
    lower percentile value will be 0 and values >= the upper percentile value will be 1.
    Using the 2nd and 98th percentile usually results in good visualizations.

    Args:
        img: image to normalize
        lower: lower percentile in range [0,100]
        upper: upper percentile in range [0,100]
        axis: Axis or axes along which the percentiles are computed. The default
            is to compute the percentile(s) along a flattened version of the array.

    Returns:
        normalized version of ``img``

    .. versionadded:: 0.2
    """
    #  img - t, h, w, c
    assert lower < upper
    tmp = []
    for i in range(img.shape[0]):

        lower_percentile = np.percentile(img[i], lower, axis=axis)
        upper_percentile = np.percentile(img[i], upper, axis=axis)
        img_normalized: np.typing.NDArray[np.int_] = np.clip(
            (img[i] - lower_percentile) / (upper_percentile - lower_percentile + 1e-5), 0, 1
        )
        tmp.append(img_normalized[None,:])
    img_normalized_all = np.concatenate(tmp, axis=0)

    return img_normalized_all

def normalize_sen2_L2(time_series_tensor, min_val=0, max_val=10000):
    """
        time_series_tensor: (F, C, H, W)
    """
    if min_val is None:
        min_val = time_series_tensor.min()
    if max_val is None:
        max_val = time_series_tensor.max()

    device = time_series_tensor.device
    min_val = min_val.to(device)
    max_val = max_val.to(device)
    normalized = (time_series_tensor - min_val) / (max_val - min_val + 1e-6)

    return normalized

def read_time_slices_h5(h5_path, frame_num=16, time_dim=0, channel_last=False):
    with h5py.File(h5_path, 'r') as f:
        dataset = f['data']
        total_frames = dataset.shape[time_dim]
        frame_num = min(frame_num, total_frames)
        starting_idx = np.random.randint(0, total_frames - frame_num + 1)
        frame_idx = list(range(starting_idx, starting_idx + frame_num))
        frames = np.array(dataset[frame_idx])
    del dataset
    if channel_last:
        frames=frames.transpose(0,2,3,1)
    return frames

def read_time_slices_h5_metadata(h5_path, frame_num=16, time_dim=0, channel_last=False):
    with h5py.File(h5_path, 'r') as f:
        dataset = f['data']
        total_frames = dataset.shape[time_dim]
        frame_num = min(frame_num, total_frames)
        starting_idx = np.random.randint(0, total_frames - frame_num + 1)
        frame_idx = list(range(starting_idx, starting_idx + frame_num))
        frames = np.array(dataset[frame_idx])
        timestamp = [np.array(f[i])[frame_idx] for i in f.keys() if 'timestamp' in i][0]
        dates = [dt.datetime(int(year.decode("utf-8")), int(month.decode("utf-8")), int(day.decode("utf-8"))).date() for year, month, day in timestamp]
        position_days = torch.tensor([(date - dt.date(date.year, 1, 1)).days for date in dates])
        lon_lat = conver_transforms(np.array(f['data']), np.array(f['projection']), np.array(f['geotransform']))
    del dataset
    if channel_last:
        frames=frames.transpose(0,2,3,1)
    metadata = {'position_days': position_days, 'lon_lat': torch.tensor(lon_lat), 'first_day': str(dates[0])}
    return frames, metadata

def is_valid_lon_lat(lon, lat):
    return -180 <= lon <= 180 and -90 <= lat <= 90

def conver_transforms(dataset, projection, geotransform):
    im_width = dataset.shape[1]  # 注意：shape[0] 是高度，shape[1] 是宽度
    im_height = dataset.shape[0]
    
    # 解析 UTM 分带和南北半球
    projection_str = projection.item().decode('utf-8') if hasattr(projection, 'item') else projection
    zone_start = projection_str.find('UTM zone ') + len('UTM zone ')
    zone_end = projection_str.find('GEOGCS') - 2
    zone_str = projection_str[zone_start:zone_end]  # 如 "18S"
    
    zone_id = int(zone_str[:-1])  # 提取数字部分（如 "18"）
    south = zone_str[-1].upper() == 'S'  # 检查是否为南半球
    
    # 初始化 UTM 投影
    p = Proj(proj='utm', zone=zone_id, ellps='WGS84', south=south, preserve_units=True)
    
    # 计算图像中心点的UTM坐标
    center_x = geotransform[0] + (geotransform[1] * im_width) / 2  # 中心点X
    center_y = geotransform[3] + (geotransform[5] * im_height) / 2  # 中心点Y
    
    # 将中心点UTM坐标转换为经纬度
    center_lon, center_lat = p(center_x, center_y, inverse=True)
    assert is_valid_lon_lat(center_lon, center_lat), f"非法经纬度: {center_lon}, {center_lat}"
    return [center_lon, center_lat]

def resize_video(video, size=(512, 512)):
    # video: (b, c, t, h, w)
    resize_video_transform = torchvision.transforms.Resize(size)
    t = video.shape[2]
    video = rearrange(video, 'b c t h w -> (b t) c h w')
    video = resize_video_transform(video)
    video = rearrange(video, '(b t) c h w -> b c t h w', t=t)
    return video
    
def log_videos_mp4(gts, predictions, it, logger=None, modality=None):
    

    samples = resize_video(predictions).contiguous() # 64 x 64 spatial resolution
    orig_video = resize_video(gts).contiguous() # 64 x 64 spatial resolution
    # samples = resize_video(predictions.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    # orig_video = resize_video(gts.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    print('orig_video min, max:', orig_video.min(), orig_video.max())
    samples = samples.cpu() # (b, c, t, hs, ws)
    orig_video = orig_video.cpu()
    if modality in ('acsen2', 'acsen2stnorm', 'acsen2wcld'):
        videos = einops.rearrange(percentile_normalization(samples[:,[2,1,0],:,:]), 'b c t h w -> b t h w c')
        # videos = einops.rearrange(percentile_normalization(samples[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        # videos = videos.type(torch.uint8)
        orig_videos = einops.rearrange(percentile_normalization(orig_video[:,[2,1,0],:,:]), 'b c t h w -> b t h w c')
        # orig_videos = einops.rearrange(percentile_normalization(orig_video[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        # orig_videos = orig_videos.type(torch.uint8)
    elif modality in ('acsen1', 'acsen1stnorm', 'acsen1db', 's1o'):
        videos = einops.rearrange(np.tile(samples[:,[1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        videos = torch.tensor(videos)
        orig_videos = einops.rearrange(np.tile(orig_video[:,[1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        orig_videos = torch.tensor(orig_videos)
        # videos = einops.rearrange(percentile_normalization(np.tile(samples[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255
        # videos = torch.tensor(videos).type(torch.uint8)
        # orig_videos = einops.rearrange(percentile_normalization(np.tile(orig_video[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255.
        # orig_videos = torch.tensor(orig_videos).type(torch.uint8)
    elif modality in ('s2', 's2tar'):
        videos = einops.rearrange(samples[:,[3,2,1],:,:], 'b c t h w -> b t h w c')
        videos = torch.tensor(videos)
        orig_videos = einops.rearrange(orig_video[:,[3,2,1],:,:], 'b c t h w -> b t h w c')
        orig_videos = torch.tensor(orig_videos)
    elif modality in ('s1s2'):
        videos = einops.rearrange(samples[:,[3,2,1],:,:], 'b c t h w -> b t h w c')
        videos = torch.tensor(videos)
        orig_videos = einops.rearrange(orig_video[:,[3,2,1],:,:], 'b c t h w -> b t h w c')
        orig_videos = torch.tensor(orig_videos)
        s1_videos = einops.rearrange(np.tile(samples[:,[-1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        s1_videos = torch.tensor(s1_videos)
        s1_orig_videos = einops.rearrange(np.tile(orig_video[:,[-1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        s1_orig_videos = torch.tensor(s1_orig_videos)

    print('orig_video norm min, max:', orig_videos.min(), orig_videos.max())
    print('videos norm min, max:', videos.min(), videos.max())
    if modality in ('s1s2'):
        videos = torch.cat((s1_videos, videos), dim=3)
        orig_videos = torch.cat((s1_orig_videos, orig_videos), dim=3)
    for j, video in enumerate(videos):
        # if batch_idx * batch_size + j >= num_samples:
        #     break
        batch_size = video.shape[0]
        print(f'Processing video {it + j}...')
        # video_path = os.path.join(logger.logdir, f'{it + j}.mp4')
        video_path = os.path.join(logger, f'{it + j}.mp4')
        video_tmp, orig_tmp = [], []
        for i in range(orig_videos.shape[1]):
            video_tmp.append((percentile_normalization(video[i])* 255.).unsqueeze(0).type(torch.uint8))
            orig_tmp.append((percentile_normalization(orig_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
        video_tmp = torch.cat(video_tmp, dim=0)
        orig_tmp = torch.cat(orig_tmp, dim=0)
        imageio.mimwrite(video_path, torch.cat((video_tmp,orig_tmp), dim=2).numpy(), fps=1)
        # self.save_video(video, video_path)
        # imageio.mimwrite(video_path, torch.cat((orig_videos[j],video), dim=2).numpy(), fps=1)
        # imageio.mimwrite(video_path, torch.cat((normalize_min_max(orig_videos[j]),normalize_min_max(video)), dim=2).numpy().astype(np.uint8), fps=1)
        # imageio.mimwrite(video_path, torch.cat((percentile_normalization(orig_videos[j])* 255.,percentile_normalization(video)* 255.), dim=2).numpy().astype(np.uint8), fps=1)

def log_trans_mp4(gts, predictions, conditions, it, logger=None, modality=None):
    

    samples = resize_video(predictions).contiguous() # 64 x 64 spatial resolution
    orig_video = resize_video(gts).contiguous() # 64 x 64 spatial resolution
    cond_video = resize_video(conditions).contiguous() # 64 x 64 spatial resolution
    # samples = resize_video(predictions.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    # orig_video = resize_video(gts.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    print('orig_video min, max:', orig_video.min(), orig_video.max())
    samples = samples.cpu() # (b, c, t, hs, ws)
    orig_video = orig_video.cpu()
    cond_video = cond_video.cpu()
    if modality == 'acsen2':
        # videos = einops.rearrange(percentile_normalization(samples[:,[2,1,0],:,:],10,85), 'b c t h w -> b t h w c') * 255.
        videos = einops.rearrange(percentile_normalization(samples[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        videos = videos.type(torch.uint8)
        # orig_videos = einops.rearrange(percentile_normalization(orig_video[:,[2,1,0],:,:],10,85), 'b c t h w -> b t h w c') * 255.
        orig_videos = einops.rearrange(percentile_normalization(orig_video[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        orig_videos = orig_videos.type(torch.uint8)
        cond_videos = einops.rearrange(percentile_normalization(np.tile(cond_video[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255
        cond_videos = torch.tensor(cond_videos).type(torch.uint8)
    elif modality == 'acsen1':
        videos = einops.rearrange(percentile_normalization(np.tile(samples[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255
        videos = torch.tensor(videos).type(torch.uint8)
        orig_videos = einops.rearrange(percentile_normalization(np.tile(orig_video[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255.
        orig_videos = torch.tensor(orig_videos).type(torch.uint8)
        cond_videos = einops.rearrange(percentile_normalization(cond_video[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        cond_videos = cond_videos.type(torch.uint8)

    print('orig_video norm min, max:', orig_videos.min(), orig_videos.max())
    for j, video in enumerate(videos):
        # if batch_idx * batch_size + j >= num_samples:
        #     break
        batch_size = video.shape[0]
        print(f'Processing video {it + j}...')
        video_path = os.path.join(logger, f'{it + j}.mp4')
        # self.save_video(video, video_path)
        imageio.mimwrite(video_path, torch.cat((cond_videos[j],video,orig_videos[j]), dim=2).numpy(), fps=1)

def log_trans_mp4_stnorm(gts, predictions, conditions, it, logger=None, modality=None):
    

    samples = resize_video(predictions).contiguous() # 64 x 64 spatial resolution
    orig_video = resize_video(gts).contiguous() # 64 x 64 spatial resolution
    cond_video = resize_video(conditions).contiguous() # 64 x 64 spatial resolution
    # samples = resize_video(predictions.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    # orig_video = resize_video(gts.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    print('orig_video min, max:', orig_video.min(), orig_video.max())
    samples = samples.cpu() # (b, c, t, hs, ws)
    orig_video = orig_video.cpu()
    cond_video = cond_video.cpu()
    if modality == 'acsen2':
        videos = einops.rearrange(percentile_normalization(samples[:,[2,1,0],:,:],10,85), 'b c t h w -> b t h w c') * 255.
        # videos = einops.rearrange(percentile_normalization(samples[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        videos = videos.type(torch.uint8)
        orig_videos = einops.rearrange(percentile_normalization(orig_video[:,[2,1,0],:,:],10,85), 'b c t h w -> b t h w c') * 255.
        # orig_videos = einops.rearrange(percentile_normalization(orig_video[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        orig_videos = orig_videos.type(torch.uint8)
        cond_videos = einops.rearrange(np.tile(cond_video[:,[1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        cond_videos = torch.tensor(cond_videos)
    elif modality == 'acsen1':
        videos = einops.rearrange(percentile_normalization(np.tile(samples[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255
        videos = torch.tensor(videos).type(torch.uint8)
        orig_videos = einops.rearrange(percentile_normalization(np.tile(orig_video[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255.
        orig_videos = torch.tensor(orig_videos).type(torch.uint8)
        cond_videos = einops.rearrange(percentile_normalization(cond_video[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        cond_videos = cond_videos.type(torch.uint8)

    print('orig_video norm min, max:', orig_videos.min(), orig_videos.max())
    for j, video in enumerate(videos):
        # if batch_idx * batch_size + j >= num_samples:
        #     break
        batch_size = video.shape[0]
        print(f'Processing video {it + j}...')
        video_path = os.path.join(logger, f'{it + j}.mp4')
        # self.save_video(video, video_path)
        imageio.mimwrite(video_path, torch.cat(((percentile_normalization(cond_videos[j])* 255.).type(torch.uint8),video,orig_videos[j]), dim=2).numpy(), fps=1)
        
def log_trans_mp4_eval(gts, predictions, conditions, it, logger=None, modality=None, mask=None):
    
    print('orig_video min, max:', gts.min(), gts.max())
    print('predictions min, max:', predictions.min(), predictions.max())
    samples = resize_video(predictions).contiguous() # 64 x 64 spatial resolution
    orig_video = resize_video(gts).contiguous() # 64 x 64 spatial resolution
    cond_video = resize_video(conditions).contiguous() # 64 x 64 spatial resolution
    # samples = resize_video(predictions.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    # orig_video = resize_video(gts.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    # print('orig_video min, max:', orig_video.min(), orig_video.max())
    samples = samples.cpu() # (b, c, t, hs, ws)
    orig_video = orig_video.cpu()
    cond_video = cond_video.cpu()
    if modality == 'acsen2':
        videos = einops.rearrange(samples[:,[2,1,0],:,:],'b c t h w -> b t h w c')
        # videos = einops.rearrange(percentile_normalization(samples[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        # videos = videos.type(torch.uint8)
        orig_videos = einops.rearrange(orig_video[:,[2,1,0],:,:],'b c t h w -> b t h w c')
        # orig_videos = einops.rearrange(percentile_normalization(orig_video[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        # orig_videos = orig_videos.type(torch.uint8)
        cond_videos = einops.rearrange(np.tile(cond_video[:,[1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        cond_videos = torch.tensor(cond_videos)
    elif modality == 'acsen1':
        videos = einops.rearrange(percentile_normalization(np.tile(samples[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255
        videos = torch.tensor(videos).type(torch.uint8)
        orig_videos = einops.rearrange(percentile_normalization(np.tile(orig_video[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255.
        orig_videos = torch.tensor(orig_videos).type(torch.uint8)
        cond_videos = einops.rearrange(percentile_normalization(cond_video[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        cond_videos = cond_videos.type(torch.uint8)
    elif modality in ('acrmcld', 'accldmsk'):
        # videos = einops.rearrange(samples[:,[3,2,1],:,:],'b c t h w -> b t h w c')
        # orig_videos = einops.rearrange(orig_video[:,[3,2,1],:,:],'b c t h w -> b t h w c')
        # s1_cond_videos = einops.rearrange(np.tile(cond_video[:,[-1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        # s1_cond_videos = torch.tensor(s1_cond_videos)
        # s2wcld_cond_videos = einops.rearrange(cond_video[:,[3,2,1],:,:,:], 'b c t h w -> b t h w c')
        # s2wcld_cond_videos = torch.tensor(s2wcld_cond_videos)
        # cond_videos = torch.cat((s1_cond_videos, s2wcld_cond_videos), dim=3)
        videos = einops.rearrange(samples[:,[2,1,0],:,:],'b c t h w -> b t h w c')
        orig_videos = einops.rearrange(orig_video[:,[2,1,0],:,:],'b c t h w -> b t h w c')
        s1_cond_videos = einops.rearrange(np.tile(cond_video[:,[-1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        s1_cond_videos = torch.tensor(s1_cond_videos)
        s2wcld_cond_videos = einops.rearrange(cond_video[:,[2,1,0],:,:,:], 'b c t h w -> b t h w c')
        s2wcld_cond_videos = torch.tensor(s2wcld_cond_videos)
        cond_videos = torch.cat((s1_cond_videos, s2wcld_cond_videos), dim=3)
        if len(mask) > 0:
            mask = einops.rearrange(resize_video(mask).contiguous(), 'b c t h w -> b t h w c')
    elif modality in ('actrans'):
        videos = einops.rearrange(samples[:,[2,1,0],:,:],'b c t h w -> b t h w c')
        orig_videos = einops.rearrange(orig_video[:,[2,1,0],:,:],'b c t h w -> b t h w c')
        s1_cond_videos = einops.rearrange(np.tile(cond_video[:,[-1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        cond_videos = torch.tensor(s1_cond_videos)
    elif modality == 'earthx':
        videos = einops.rearrange(samples[:,[2,1,0],:,:],'b c t h w -> b t h w c')
        orig_videos = einops.rearrange(orig_video[:,[2,1,0],:,:],'b c t h w -> b t h w c')
        s1_cond_videos = einops.rearrange(cond_video[:,[-1],:,:,:], 'b c t h w -> b t h w c').squeeze(-1)
        s1_cond_videos = torch.tensor(s1_cond_videos)
        s2wcld_cond_videos = einops.rearrange(cond_video[:,[-2],:,:,:], 'b c t h w -> b t h w c').squeeze(-1)
        s2wcld_cond_videos = torch.tensor(s2wcld_cond_videos)
        # cond_videos = torch.cat((s1_cond_videos, s2wcld_cond_videos), dim=3)

    print('orig_video norm min, max:', orig_videos.min(), orig_videos.max())
    print('videos norm min, max:', videos.min(), videos.max())
    # print('cond_videos norm min, max:', cond_videos.min(), cond_videos.max())
    for j, video in enumerate(videos):
        # if batch_idx * batch_size + j >= num_samples:
        #     break
        batch_size = video.shape[0]
        print(f'Processing video {it + j}...')
        video_path = os.path.join(logger, f'{it + j}.mp4')
        # self.save_video(video, video_path)
        # if mask is not None:
        if len(mask) > 0:
            
            # tmp = (percentile_normalization(orig_videos[j])* 255.).type(torch.uint8)
            # flag = (mask[j] == 1).expand_as(tmp)
            # tmp[flag] = 255
            # s1_tmp = (percentile_normalization(s1_cond_videos[j])* 255.).type(torch.uint8)
            # cond_video = torch.cat((s1_tmp, tmp), dim=2)
            # imageio.mimwrite(video_path, torch.cat((cond_video,
            #                                         (percentile_normalization(video)* 255.).type(torch.uint8),
            #                                         (percentile_normalization(orig_videos[j])* 255.).type(torch.uint8)), dim=2).numpy(), fps=1)

            tmp, s1_tmp,video_tmp, orig_tmp = [], [], [], []
            for i in range(s1_cond_videos.shape[1]):
                tmp.append((percentile_normalization(s2wcld_cond_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
                # s1_tmp.append((cm.viridis(percentile_normalization(s1_cond_videos[j][i]))* 255.).unsqueeze(0).type(torch.uint8))
                s1_tmp.append((percentile_normalization(s1_cond_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
                video_tmp.append((percentile_normalization(video[i])* 255.).unsqueeze(0).type(torch.uint8))
                orig_tmp.append((percentile_normalization(orig_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))

            # tmp = torch.cat(tmp, dim=0)
            s1_tmp = torch.cat(s1_tmp, dim=0)
            video_tmp = torch.cat(video_tmp, dim=0)
            orig_tmp = torch.cat(orig_tmp, dim=0)
            flag = (mask[j] == 1).expand_as(orig_tmp)
            tmp = orig_tmp.clone()
            tmp[flag] = 255
            cond_video = torch.cat((s1_tmp, tmp), dim=2)
            imageio.mimwrite(video_path, torch.cat((cond_video,video_tmp,orig_tmp), dim=2).numpy(), fps=1)


        elif modality == 'actrans':
            s1_tmp,video_tmp, orig_tmp = [], [], []
            for i in range(cond_videos.shape[1]):
                s1_tmp.append((percentile_normalization(cond_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
                video_tmp.append((percentile_normalization(video[i])* 255.).unsqueeze(0).type(torch.uint8))
                orig_tmp.append((percentile_normalization(orig_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
            s1_tmp = torch.cat(s1_tmp, dim=0)
            video_tmp = torch.cat(video_tmp, dim=0)
            orig_tmp = torch.cat(orig_tmp, dim=0)
            imageio.mimwrite(video_path, torch.cat((s1_tmp,video_tmp,orig_tmp), dim=2).numpy(), fps=1)
        elif modality == 'earthx':
            cmap = get_cmap('viridis') # viridis  jet
            tmp, s1_tmp,video_tmp, orig_tmp = [], [], [], []
            for i in range(s2wcld_cond_videos.shape[1]):
                tmp.append(torch.tensor(cmap(percentile_normalization(s2wcld_cond_videos[j][i]))[:, :, :3]* 255.).unsqueeze(0).type(torch.uint8))
                s1_tmp.append(torch.tensor(cmap(percentile_normalization(s1_cond_videos[j][i]))[:, :, :3]* 255.).unsqueeze(0).type(torch.uint8))
                video_tmp.append((percentile_normalization(video[i])* 255.).unsqueeze(0).type(torch.uint8))
                orig_tmp.append((percentile_normalization(orig_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))

            tmp = torch.cat(tmp, dim=0)
            s1_tmp = torch.cat(s1_tmp, dim=0)
            video_tmp = torch.cat(video_tmp, dim=0)
            orig_tmp = torch.cat(orig_tmp, dim=0)
            cond_video = torch.cat((s1_tmp, tmp), dim=2)
            imageio.mimwrite(video_path, torch.cat((cond_video,video_tmp,orig_tmp), dim=2).numpy(), fps=1)
        else:
            # print('No mask provided, saving without mask...')
            # print('cond_videos[j]-video', cond_videos[j]-video)
            # imageio.mimwrite(video_path, torch.cat(((percentile_normalization(cond_videos[j])* 255.).type(torch.uint8),
            #                                         (percentile_normalization(video)* 255.).type(torch.uint8),
            #                                         (percentile_normalization(orig_videos[j])* 255.).type(torch.uint8)), dim=2).numpy(), fps=1)
            tmp, s1_tmp,video_tmp, orig_tmp = [], [], [], []
            for i in range(s2wcld_cond_videos.shape[1]):
                tmp.append((percentile_normalization(s2wcld_cond_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
                s1_tmp.append((percentile_normalization(s1_cond_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
                video_tmp.append((percentile_normalization(video[i])* 255.).unsqueeze(0).type(torch.uint8))
                orig_tmp.append((percentile_normalization(orig_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
            tmp = torch.cat(tmp, dim=0)
            s1_tmp = torch.cat(s1_tmp, dim=0)
            video_tmp = torch.cat(video_tmp, dim=0)
            orig_tmp = torch.cat(orig_tmp, dim=0)
            cond_video = torch.cat((s1_tmp, tmp), dim=2)
            imageio.mimwrite(video_path, torch.cat((cond_video,video_tmp,orig_tmp), dim=2).numpy(), fps=1)
def log_LST_mp4_eval(gts, predictions, conditions, it, logger=None, modality=None, mask=None, name=None):
    
    def denorm(x, min_val=180, max_val=350):
        out = (x * (max_val - min_val + 1e-6)) + min_val
        return out
    cmap = get_cmap('RdYlBu_r') # viridis  jet
    # cmap.set_bad(color='white') 
    print('orig_video min, max:', gts.min(), gts.max())
    print('predictions min, max:', predictions.min(), predictions.max())
    samples = resize_video(predictions).contiguous() # 64 x 64 spatial resolution
    orig_video = resize_video(gts).contiguous() # 64 x 64 spatial resolution
    cond_video = resize_video(conditions).contiguous() # 64 x 64 spatial resolution
    # samples = resize_video(predictions.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    # orig_video = resize_video(gts.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    # print('orig_video min, max:', orig_video.min(), orig_video.max())
    samples = samples.cpu() # (b, c, t, hs, ws)
    orig_video = orig_video.cpu()
    cond_video = cond_video.cpu()
    if modality == 'acsen2':
        videos = einops.rearrange(samples[:,[2,1,0],:,:],'b c t h w -> b t h w c')
        # videos = einops.rearrange(percentile_normalization(samples[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        # videos = videos.type(torch.uint8)
        orig_videos = einops.rearrange(orig_video[:,[2,1,0],:,:],'b c t h w -> b t h w c')
        # orig_videos = einops.rearrange(percentile_normalization(orig_video[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        # orig_videos = orig_videos.type(torch.uint8)
        cond_videos = einops.rearrange(np.tile(cond_video[:,[1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        cond_videos = torch.tensor(cond_videos)
    elif modality == 'acsen1':
        videos = einops.rearrange(percentile_normalization(np.tile(samples[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255
        videos = torch.tensor(videos).type(torch.uint8)
        orig_videos = einops.rearrange(percentile_normalization(np.tile(orig_video[:,[1],:,:,:], (1, 3, 1, 1, 1))), 'b c t h w -> b t h w c') * 255.
        orig_videos = torch.tensor(orig_videos).type(torch.uint8)
        cond_videos = einops.rearrange(percentile_normalization(cond_video[:,[2,1,0],:,:]), 'b c t h w -> b t h w c') * 255.
        cond_videos = cond_videos.type(torch.uint8)
    elif modality in ('acrmcld', 'accldmsk'):
        # videos = einops.rearrange(samples[:,[3,2,1],:,:],'b c t h w -> b t h w c')
        # orig_videos = einops.rearrange(orig_video[:,[3,2,1],:,:],'b c t h w -> b t h w c')
        # s1_cond_videos = einops.rearrange(np.tile(cond_video[:,[-1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        # s1_cond_videos = torch.tensor(s1_cond_videos)
        # s2wcld_cond_videos = einops.rearrange(cond_video[:,[3,2,1],:,:,:], 'b c t h w -> b t h w c')
        # s2wcld_cond_videos = torch.tensor(s2wcld_cond_videos)
        # cond_videos = torch.cat((s1_cond_videos, s2wcld_cond_videos), dim=3)
        videos = einops.rearrange(samples, 'b c t h w -> b t h w c').squeeze(-1)
        orig_videos = einops.rearrange(orig_video,'b c t h w -> b t h w c').squeeze(-1)
        s1_cond_videos = einops.rearrange(np.tile(cond_video[:,[-1],:,:,:], (1, 3, 1, 1, 1)), 'b c t h w -> b t h w c')
        s1_cond_videos = torch.tensor(s1_cond_videos)
        # s1_cond_videos = einops.rearrange(cond_video[:,[1],:,:,:], 'b c t h w -> b t h w c').squeeze(-1)
        s2wcld_cond_videos = einops.rearrange(cond_video[:,[0],:,:,:], 'b c t h w -> b t h w c').squeeze(-1)
        s2wcld_cond_videos = torch.tensor(s2wcld_cond_videos)
        # cond_videos = torch.cat((s1_cond_videos, s2wcld_cond_videos), dim=3)
        if len(mask) > 0:
            mask = einops.rearrange(resize_video(mask).contiguous(), 'b c t h w -> b t h w c')

    print('orig_video norm min, max:', orig_videos.min(), orig_videos.max())
    print('videos norm min, max:', videos.min(), videos.max())
    # print('cond_videos norm min, max:', cond_videos.min(), cond_videos.max())
    for j, video in enumerate(videos):
        # if batch_idx * batch_size + j >= num_samples:
        #     break
        batch_size = video.shape[0]
        print(f'Processing video {it + j}...')
        video_path = os.path.join(logger, f'{it + j}.mp4')
        # self.save_video(video, video_path)
        # if mask is not None:
        if len(mask) > 0:

            tmp, s1_tmp,video_tmp, orig_tmp = [], [], [], []
            for i in range(s1_cond_videos.shape[1]):
                # tmp.append(torch.tensor(cmap(percentile_normalization(s2wcld_cond_videos[j][i]))[:, :, :3]* 255.).unsqueeze(0).type(torch.uint8))
                # s1_tmp.append((cm.viridis(percentile_normalization(s1_cond_videos[j][i]))* 255.).unsqueeze(0).type(torch.uint8))
                s1_tmp.append((percentile_normalization(s1_cond_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
                video_tmp.append(torch.tensor(cmap(masked_normalize(video[i]))[:, :, :3]* 255.).unsqueeze(0).type(torch.uint8))
                orig_tmp.append(torch.tensor(cmap(masked_normalize(orig_videos[j][i]))[:, :, :3]* 255.).unsqueeze(0).type(torch.uint8))

            # tmp = torch.cat(tmp, dim=0)
            s1_tmp = torch.cat(s1_tmp, dim=0)
            video_tmp = torch.cat(video_tmp, dim=0)
            orig_tmp = torch.cat(orig_tmp, dim=0)
            flag = (mask[j] == 1).expand_as(orig_tmp)
            tmp = orig_tmp.clone()
            tmp[flag] = 255
            cond_video = torch.cat((s1_tmp, tmp), dim=2)
            if name is not None:
                import h5py
                with h5py.File(os.path.join(name.replace('roi', 'gen')), 'w') as h5_file:
                    h5_file.create_dataset('prediction', data=denorm(masked_normalize(video)).detach().numpy())
                    h5_file.create_dataset('gt', data=denorm(masked_normalize(orig_videos)).detach().numpy())
                    # flag = (mask[j] == 1).expand_as(orig_videos)
                    # tmp = orig_videos.clone()
                    # tmp[flag] = 255
                    # h5_file.create_dataset('gt_wcld', data=tmp.detach().numpy())
            imageio.mimwrite(video_path, torch.cat((cond_video,video_tmp,orig_tmp), dim=2).numpy(), fps=1)

    # import matplotlib.pyplot as plt


    # print(f"LST数据形状: {lst_data.shape}")
    # print(f"数据类型: {lst_data.dtype}")
    # print(f"数据范围: {np.nanmin(lst_data)} - {np.nanmax(lst_data)}")

    # # 为每一层生成PNG图像
    # for i in range(lst_data.shape[0]):
    #     # 提取第i层并压缩维度 (1, 600, 600) -> (600, 600)
    #     layer_data = np.squeeze(lst_data[i, :, :, :])  # 或者使用 lst_data[i, 0, :, :]

    #     # 创建图像
    #     plt.figure(figsize=(10, 10))

    #     cmap = plt.get_cmap('RdYlBu_r')
    #     cmap.set_bad(color='white')  # 设置 NaN 值的颜色为白色

    #     im = plt.imshow(layer_data, cmap=cmap, vmin=250, vmax=300)

    #     # 添加颜色条
    #     cbar = plt.colorbar(im, label='LST (K)', shrink=0.8)
    #     cbar.set_label('LST (K)', fontsize=12)
    #     cbar.ax.tick_params(labelsize=10)

    #     plt.title(f'LST Layer {i+1}', fontsize=14)
    #     plt.axis('off')  # 隐藏坐标轴

    #     # 保存图像
    #     output_file = os.path.join(output_dir, f'layer_{i+1:02d}.png')
    #     plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    #     plt.close()

    #     print(f"已保存: {output_file}")

    # print("所有图像已成功保存！")

def log_trans_seg_eval(gts, predictions, conditions, it, logger=None, modality='seg'):
    
    print('orig_video min, max:', gts.min(), gts.max())
    print('cond_video min, max:', conditions.min(), conditions.max())
    samples = resize_video(predictions).contiguous() # 64 x 64 spatial resolution
    orig_video = resize_video(gts).contiguous() # 64 x 64 spatial resolution
    cond_video = resize_video(conditions).contiguous() # 64 x 64 spatial resolution
    # samples = resize_video(predictions.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    # orig_video = resize_video(gts.clamp(0., 1.)).contiguous() # 64 x 64 spatial resolution
    samples = samples.cpu() # (b, c, t, hs, ws)
    orig_video = orig_video.cpu()
    cond_video = cond_video.cpu()

    if modality == 'seg':
        videos = einops.rearrange(samples,'b c t h w -> b t h w c')
        orig_videos = einops.rearrange(orig_video,'b c t h w -> b t h w c')
        cond_videos = einops.rearrange(cond_video[:,[0,1,2],:,:],'b c t h w -> b t h w c')
    elif modality == 'seg_ac':
        videos = einops.rearrange(samples,'b c t h w -> b t h w c')
        orig_videos = einops.rearrange(orig_video,'b c t h w -> b t h w c')
        cond_videos = einops.rearrange(cond_video[:,[2,1,0],:,:],'b c t h w -> b t h w c')
    elif modality == 'segtrans':
        videos = einops.rearrange(samples[:,[0,1,2],:,:],'b c t h w -> b t h w c')
        orig_videos = einops.rearrange(orig_video[:,[0,1,2],:,:],'b c t h w -> b t h w c')
        cond_videos = einops.rearrange(cond_video,'b c t h w -> b t h w c')

    print('orig_video norm min, max:', orig_videos.min(), orig_videos.max())
    print('videos norm min, max:', videos.min(), videos.max())
    print('cond_videos norm min, max:', cond_videos.min(), cond_videos.max())
    for j, video in enumerate(videos):
        # if batch_idx * batch_size + j >= num_samples:
        #     break
        batch_size = video.shape[0]
        print(f'Processing video {it + j}...')
        video_path = os.path.join(logger, f'{it + j}.mp4')

        tmp, video_tmp, orig_tmp = [], [], []
        for i in range(cond_videos.shape[1]):
            if modality == 'seg' or modality == 'seg_ac':
                tmp.append((percentile_normalization(cond_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
                video_tmp.append((video[i]).unsqueeze(0).type(torch.uint8))
                orig_tmp.append((orig_videos[j][i]).unsqueeze(0).type(torch.uint8))
            elif modality == 'segtrans':
                tmp.append(cond_videos[j][i].unsqueeze(0).type(torch.uint8))
                video_tmp.append((percentile_normalization(video[i])* 255.).unsqueeze(0).type(torch.uint8))
                orig_tmp.append((percentile_normalization(orig_videos[j][i])* 255.).unsqueeze(0).type(torch.uint8))
            # video_tmp.append((video[i]* 255.).unsqueeze(0).type(torch.uint8))
            # orig_tmp.append((orig_videos[j][i]* 255.).unsqueeze(0).type(torch.uint8))
        tmp = torch.cat(tmp, dim=0)
        video_tmp = torch.cat(video_tmp, dim=0)
        orig_tmp = torch.cat(orig_tmp, dim=0)
        if modality == 'seg_ac':
            imageio.mimwrite(video_path, torch.cat((tmp,video_tmp), dim=2).numpy(), fps=1)
        else:
            imageio.mimwrite(video_path, torch.cat((tmp,video_tmp,orig_tmp), dim=2).numpy(), fps=1)
    
class Logger(object):
    """Reference: https://gist.github.com/gyglim/1f8dfb1b5c82627ae3efcfbbadb9f514"""

    def __init__(self, fn, path='./results', resume=False):
        self.path = path
        if not os.path.exists(self.path):
            os.mkdir(self.path)

        logdir = self._make_dir(fn)
        if not os.path.exists(logdir):
            os.mkdir(logdir)

        # if len(glob((logdir+'/*.pth'))) != 0 and not resume:
        #     raise ValueError(
        #         f"Results directory {logdir} already exists and is not empty. Set resume=True to resume training.")

        self.set_dir(logdir)

    def _make_dir(self, fn):
        # today = datetime.today().strftime("%y%m%d")
        logdir = os.path.join(self.path, fn + '/')
        return logdir

    def set_dir(self, logdir, log_fn='log.txt'):
        self.logdir = logdir
        if not os.path.exists(logdir):
            os.mkdir(logdir)
        self.writer = SummaryWriter(logdir)
        self.log_file = open(os.path.join(logdir, log_fn), 'a')

    def log(self, string):
        self.log_file.write('[%s] %s' % (datetime.now(), string) + '\n')
        self.log_file.flush()

        print('[%s] %s' % (datetime.now(), string))
        sys.stdout.flush()

    def log_dirname(self, string):
        self.log_file.write('%s (%s)' % (string, self.logdir) + '\n')
        self.log_file.flush()

        print('%s (%s)' % (string, self.logdir))
        sys.stdout.flush()

    def scalar_summary(self, tag, value, step):
        """Log a scalar variable."""
        self.writer.add_scalar(tag, value, step)

    def image_summary(self, tag, images, step):
        """Log a list of images."""
        self.writer.add_image(tag, images, step)

    def video_summary(self, tag, videos, step):
        self.writer.add_video(tag, videos, step, fps=16)

    def histo_summary(self, tag, values, step):
        """Log a histogram of the tensor of values."""
        self.writer.add_histogram(tag, values, step, bins='auto')


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.value = 0
        self.average = 0
        self.sum = 0
        self.count = 0

    def reset(self):
        self.value = 0
        self.average = 0
        self.sum = 0
        self.count = 0

    def update(self, value, n=1):
        self.value = value
        self.sum += value * n
        self.count += n
        self.average = self.sum / self.count


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def file_name(args):
    fn = f'{args.exp}_{args.id}_{args.data}'
    fn += f'_{args.seed}'
    return fn


def download(id, fname, root=os.path.expanduser('~/.cache/video-diffusion')):
    os.makedirs(root, exist_ok=True)
    destination = os.path.join(root, fname)

    if os.path.exists(destination):
        return destination

    gdown.download(id=id, output=destination, quiet=False)
    return destination


def setup_distibuted_training(args, rank):
    temp_dir = './'
    if args.n_gpus >= 1:
        init_file = os.path.abspath(os.path.join(temp_dir, '.torch_distributed_init'))
        if os.name == 'nt':  # Windows
            init_method = 'file:///' + init_file.replace('\\', '/')
            torch.distributed.init_process_group(backend='gloo', init_method=init_method, rank=rank,
                                                 world_size=args.n_gpus)
        else:  # Unix
            init_method = f'file://{init_file}'
            os.environ[
                'TORCH_NCCL_BLOCKING_WAIT'] = '0'  # eval is performed on a single GPU, this avoids timeout from other waiting processes
            torch.distributed.init_process_group(backend='nccl', init_method=init_method, rank=rank,
                                                 world_size=args.n_gpus,
                                                 timeout=timedelta(seconds=10000))


def setup_logger(args, rank):
    if rank == 0:
        fn = file_name(args)
        logger = Logger(fn, path=args.output, resume=args.resume)
        logger.log(args)
        logger.log(f'Log path: {logger.logdir}')
    else:
        logger = None

    if logger is None:
        log_ = print
    else:
        log_ = logger.log

    return log_, logger


def resume_training(diffusion_model, opt, scheduler, save_dir, log, args, last_it):
    # Extract last it number from the model name considering that the last model is model_last.pth
    all_models = glob(os.path.join(save_dir, 'ema_model_*0.pth'))
    if len(all_models) > 0:
        last_it = max([int(os.path.basename(x).split('_')[2].split('.')[0]) for x in all_models])
    log(f"Resuming from iteration {last_it}")

    diff_model_ckpt = torch.load(os.path.join(save_dir, f'ema_model_{last_it}.pth'))
    diffusion_model.load_state_dict(diff_model_ckpt)
    del diff_model_ckpt

    if not args.no_sched:
        opt_ckpt = torch.load(os.path.join(save_dir, 'opt_last.pth'))
        opt.load_state_dict(opt_ckpt)
        del opt_ckpt

    if os.path.exists(os.path.join(save_dir, 'scheduler_last.pth')) and not args.no_sched:
        sched_ckpt = torch.load(os.path.join(save_dir, 'scheduler_last.pth'))
        scheduler.load_state_dict(sched_ckpt)
        del sched_ckpt
    log(f"Lr: : {scheduler.get_lr()[0]}")

    return last_it
