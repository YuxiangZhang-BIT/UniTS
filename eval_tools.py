import math
import matplotlib
import os
import torch
from matplotlib import pyplot as plt
from torch import Tensor, nn
from typing import Any, Dict, List, Literal, Optional, Tuple
from einops import rearrange, repeat

def infer_sequence(
        model, sample, batch: Dict[str, Any], temporal_window: int, device, task: str
) -> Tensor | Tuple[Tensor, Tensor]:
    """
    Multi-frame prediction with sliding-window for satellite image time series.

    Assumption: `batch` consists of a single sample.
    """
    if task in ('seg'):
        x = batch['y']
        cond = batch['cond']
    else:
        x = batch['x']
        cond = batch['cond']

    if temporal_window is None or x.shape[1] <= temporal_window:
        # Process the entire sequence in one go
        zs = torch.randn(x.shape, device=device)
        if task in ('reconstruction', 'cloudremoval'):
            sample_model_kwargs = dict(task=task, cond=torch.cat((x, cond), dim=2).to(device), 
                                date=batch['metadata']['position_days'].to(device),
                                lon_lat=batch['metadata']['lon_lat'].to(device))
        elif task in ('seg'):
            sample_model_kwargs = dict(task=task, cond=cond.to(device))
        y_pred = sample(zs, model, **sample_model_kwargs)[-1]
    else:
        t_start = 0
        t_end = temporal_window
        t_max = x.shape[1]
        cloud_coverage = torch.mean(batch['masks'], dim=(0, 2, 3, 4))
        reached_end = False

        zs = torch.randn(x[:, t_start:t_end].shape, device=device)
        while not reached_end:
            zs = torch.randn(x[:, t_start:t_end].shape, device=device)
            if task in ('reconstruction', 'cloudremoval'):
                sample_model_kwargs = dict(task=task, cond=torch.cat((x[:, t_start:t_end], cond[:, t_start:t_end]), dim=2).to(device), 
                                    date=batch['metadata']['position_days'][:, t_start:t_end].to(device),
                                    lon_lat=batch['metadata']['lon_lat'].to(device))
            elif task in ('seg'):
                sample_model_kwargs = dict(task=task, cond=cond[:, t_start:t_end].to(device))
            y_pred_chunk = sample(zs, model, **sample_model_kwargs)[-1]

            if t_start == 0:
                # Initialize the full-length output sequence
                B, T, _, H, W = x.shape
                C = y_pred_chunk.shape[2]
                y_pred = torch.zeros((B, T, C, H, W), device=device)

                y_pred[:, t_start:t_end] = y_pred_chunk

                # Move the temporal window
                t_start_old = t_start
                t_end_old = t_end
                t_start, t_end = move_temporal_window_next(t_start, t_max, temporal_window, cloud_coverage)
            else:
                # Find the indices of those frames that have been processed by both the previous and the current
                # temporal window
                t_candidates = torch.Tensor(
                    list(set(torch.arange(t_start_old, t_end_old).tolist()) & set(
                        torch.arange(t_start, t_end).tolist()))
                ).long().to(device)

                # Find the frame for which the difference between the previous and the current prediction is
                # the lowest:
                # use this frame to switch from the previous imputation results to the current imputation results
                error = torch.mean(
                    torch.abs(y_pred[:, t_candidates] - y_pred_chunk[:, t_candidates - t_start]),
                    dim=(0, 2, 3, 4)
                )
                t_switch = error.argmin().item() + t_start
                y_pred[:, t_switch:t_end] = y_pred_chunk[:, (t_switch - t_start)::]

                if t_end == t_max:
                    reached_end = True
                else:
                    # Move the temporal window
                    t_start_old = t_start
                    t_end_old = t_end
                    t_start, t_end = move_temporal_window_next(
                        t_start_old, t_max, temporal_window, cloud_coverage
                    )

    return y_pred

def ar_infer_sequence(
        model, sample, batch: Dict[str, Any], temporal_window: int, temporal_pred_window: int, device, task: str
) -> Tensor | Tuple[Tensor, Tensor]:
    """
    Autoregressive multi-frame prediction with sliding-window for satellite image time series.

    Assumption: `batch` consists of a single sample.
    """
    x = batch['y']
    B, t_max, C, H, W = x.shape
    cond = batch['y'][:, :temporal_pred_window]

    if temporal_window is None or t_max <= temporal_pred_window:
        # Process the entire sequence in one go
        zs = torch.randn(x.shape, device=device)
        if task in ('forecasting'):
            sample_model_kwargs = dict(task=task, cond=cond.to(device), 
                                date=batch['metadata']['position_days'][:, temporal_pred_window:].to(device),
                                lon_lat=batch['metadata']['lon_lat'].to(device))
        elif task in ('forecastingGE'):
            sample_model_kwargs = dict(task=task, cond=cond.to(device), 
                                date=batch['metadata']['position_days'][:, temporal_pred_window:].to(device),
                                lon_lat=batch['metadata']['lon_lat'].to(device),
                                cond_eobs=batch['cond_eobs'].to(device),
                                cond_dem=batch['cond_dem'].to(device),
                                )
        y_pred = sample(zs, model, **sample_model_kwargs)[-1]
        y_pred = y_pred[:, temporal_window:]
    else:
        t_start = temporal_window
        t_end = temporal_window + temporal_pred_window
        zs = torch.randn((B,temporal_window+temporal_pred_window,C,H,W), device=device)
        if task in ('forecasting'):
            sample_model_kwargs = dict(task=task, cond=cond.to(device), 
                                date=batch['metadata']['position_days'][:, t_start:t_end].to(device),
                                lon_lat=batch['metadata']['lon_lat'].to(device))
        elif task in ('forecastingGE'):
            sample_model_kwargs = dict(task=task, cond=cond.to(device), 
                                date=batch['metadata']['position_days'][:, t_start:t_end].to(device),
                                lon_lat=batch['metadata']['lon_lat'].to(device),
                                cond_eobs=batch['cond_eobs'][:, :t_end].to(device),
                                cond_dem=batch['cond_dem'].to(device),
                                )
        y_pred = sample(zs, model, **sample_model_kwargs)[-1]
        y_pred = y_pred[:, temporal_window:]
        while y_pred.size(1) < (t_max-temporal_window):
            zs = torch.randn((B,temporal_window+temporal_pred_window,C,H,W), device=device)
            t_start += temporal_pred_window
            t_end += temporal_pred_window
            if t_end > t_max:
                # print(f't_start: {t_start}, t_end: {t_end}, t_max: {t_max},')
                r = t_end - t_max
                date = batch['metadata']['position_days'][:, t_start:]
                date = torch.cat([date, repeat(date[:,-1].unsqueeze(1), 'b 1 -> b r', r=r)], dim=1)
                if task in ('forecasting'):
                    sample_model_kwargs = dict(task=task, cond=y_pred[:, -temporal_window:].to(device), 
                                        date=date.to(device),
                                        lon_lat=batch['metadata']['lon_lat'].to(device))
                elif task in ('forecastingGE'):
                    cond_eobs = batch['cond_eobs'][:, t_start:]
                    cond_eobs = torch.cat([cond_eobs, repeat(cond_eobs[:,-1].unsqueeze(1), 'b 1 d-> b r d', r=r)], dim=1)
                    sample_model_kwargs = dict(task=task, cond=y_pred[:, -temporal_window:].to(device), 
                                        date=date.to(device),
                                        lon_lat=batch['metadata']['lon_lat'].to(device),
                                        cond_eobs=cond_eobs.to(device),
                                        cond_dem=batch['cond_dem'].to(device),
                                        )
                t_end = t_max
            else:
                if task in ('forecasting'):
                    sample_model_kwargs = dict(task=task, cond=y_pred[:, -temporal_window:].to(device), 
                                        date=batch['metadata']['position_days'][:, t_start:t_end].to(device),
                                        lon_lat=batch['metadata']['lon_lat'].to(device))
                elif task in ('forecastingGE'):
                    sample_model_kwargs = dict(task=task, cond=y_pred[:, -temporal_window:].to(device), 
                                        date=batch['metadata']['position_days'][:, t_start:t_end].to(device),
                                        lon_lat=batch['metadata']['lon_lat'].to(device),
                                        cond_eobs=batch['cond_eobs'][:, t_start-temporal_window:t_end].to(device),
                                        cond_dem=batch['cond_dem'].to(device),
                                        )
            new_y_pred = sample(zs, model, **sample_model_kwargs)[-1]
            new_y_pred = new_y_pred[:, temporal_window:]
            y_pred = torch.cat([y_pred, new_y_pred], dim=1)
        if y_pred.size(1) > t_max-temporal_window:
            y_pred = y_pred[:, :(t_max-temporal_window)]

    return y_pred

def move_temporal_window_end(t_max: int, temporal_window: int) -> Tuple[int, int]:
    """
    Moves the temporal window for evaluation such that the last frame of the temporal window coincides with the
    last frame of the image sequence.

    Args:
        t_max:              int, sequence length of the image sequence
        temporal_window:    int, length of the subsequence passed to U-TILISE for processing

    Returns:
        t_start:            int, frame index, start of the subsequence
        t_end:              int, frame index, end of the subsequence
    """

    t_start = t_max - temporal_window
    t_end = t_max

    return t_start, t_end


def move_temporal_window_next(
        t_start: int, t_max: int, temporal_window: int, cloud_coverage: Tensor
) -> Tuple[int, int]:
    """
    Moves the temporal window for evaluation by half of the temporal window size (= stride).
    If the first frame within the new temporal window is cloudy (cloud coverage above 10%), the temporal window is
    shifted by at most half the stride (backward or forward) such that the first frame is as least cloudy as
    possible.

    Args:
        t_start:            int, frame index, start of the subsequence for processing
        t_max:              int, frame index, t_max - 1 is the last frame of the subsequence for processing
        temporal_window:    int, length of the subsequence passed to U-TILISE for processing
        cloud_coverage:     torch.Tensor, (T,), cloud coverage [-] per frame

    Returns:
        t_start:            int, frame index, start of the subsequence
        t_end:              int, frame index, end of the subsequence
    """

    stride = temporal_window // 2
    t_start += stride

    if t_start + temporal_window > t_max:
        # Reduce the stride such that the end of the temporal window coincides with the end of the entire sequence
        t_start, t_end = move_temporal_window_end(t_max, temporal_window)
    else:
        # Check if the start of the next temporal window is mostly cloud-free
        if cloud_coverage[t_start] <= 0.1:
            # Keep the default stride and ensure that the temporal window does not exceed the sequence length
            t_end = t_start + temporal_window
            if t_end > t_max:
                t_start, t_end = move_temporal_window_end(t_max, temporal_window)
        else:
            # Find the least cloudy frame within [t_start + stride - dt, t_start + stride + dt]
            dt = math.ceil(stride / 2)
            left = max(0, t_start - dt)
            right = min(t_start + dt + 1, t_max)

            # Frame(s) with the lowest cloud coverage within [t_start + stride - dt, t_start + stride + dt]
            t_candidates = (cloud_coverage[left:right] == cloud_coverage[left:right].min()).nonzero(as_tuple=True)[
                               0] + left

            # Take the frame closest to the standard stride
            t_start = t_candidates[torch.abs(t_candidates - t_start).argmin()].item()

            # Ensure that the temporal window does not exceed the sequence length
            t_end = t_start + temporal_window
            if t_end > t_max:
                t_start, t_end = move_temporal_window_end(t_max, temporal_window)

    return t_start, t_end
