
"""
A minimal training script for UniTS using PyTorch DDP.
"""
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from collections import OrderedDict
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging
import os
import yaml
from transport import create_transport, Sampler
from train_utils import parse_transport_args
import wandb_utils
from model.UniTS import UniTS_S_4 as UniTS
from model.UniTS_GreenEarth import UniTS_S_4 as UniTS_GE
from data.TS_S12Dataset import TS_S12Dataset
from data.TS_S12CRDataset import TS_S12CRDataset
from data.SCDDataset import DynamicEarthNet, Muds
from data.GreenEarthNetDataset import GreenEarthNetDataset
from data.utils import *
from data.metrics import EvalMetrics
from data.scd_metrics import SCDMetric
from prodict import Prodict
from tqdm import tqdm
from eval_tools import infer_sequence, ar_infer_sequence
import config_utils


#################################################################################
#                             Training Helper Functions                         #
#################################################################################

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)

def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag

def cleanup():
    """
    End DDP training.
    """
    dist.destroy_process_group()

def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger

def print_stats(stats, compute_metrics, print_only_masked=False):
    prefix = compute_metrics.prefix

    if print_only_masked is False:
        print('\nMetrics computed over all pixels:')
        for k, v in stats.items():
            if 'occluded_input_pixels' in k or 'observed_input_pixels' in k:
                pass
            else:
                metric = k.replace(prefix, '')
                print(f'{metric.upper()}: {v}')

    if compute_metrics.eval_occluded_observed:
        print('\nMetrics computed over all masked input pixels:')
        for k, v in stats.items():
            if 'occluded_input_pixels' in k:
                metric = k.replace(prefix, '').replace('_occluded_input_pixels', '').replace('_images', '')
                print(f'{metric.upper()}: {v}')

        if print_only_masked is False:
            print('\nMetrics computed over all observed input pixels:')
            for k, v in stats.items():
                if 'observed_input_pixels' in k:
                    metric = k.replace(prefix, '').replace('_observed_input_pixels', '').replace('_images', '')
                    print(f'{metric.upper()}: {v}')

def print_seg_stats(stats):
    print('\nSCD metrics computed over all samples:')
    for k, v in stats.items():
        print(f'{k.upper()}: {v}')

def evaluate(transport_sampler, model_fn, val_loader, device, rank, args):

    args_metrics = {
        'masked_metrics': True,
        'sam_units': 'deg',
        'eval_occluded_observed': True,
        'mae': True, 'rmse': True, 'mse': False, 'ssim': True, 'psnr': True, 'sam': True
    }

    def _initialize_stats(args_metrics):
        stats = Prodict()
        eval_occluded_observed = args_metrics.get('eval_occluded_observed', True)

        for metric, val in args_metrics.items():
            if metric in ['masked_metrics', 'sam_units', 'eval_occluded_observed']:
                pass
            elif val:
                metric_name = f'{metric}' if (
                        args_metrics['masked_metrics'] and 'ssim' not in metric
                ) else metric
                stats[metric_name] = AverageMeter()

                if eval_occluded_observed and 'ssim' not in metric:
                    stats[f'{metric_name}_occluded_input_pixels'] = AverageMeter()
                    stats[f'{metric_name}_observed_input_pixels'] = AverageMeter()

                if eval_occluded_observed and 'ssim' in metric:
                    stats[f'{metric_name}_images_occluded_input_pixels'] = AverageMeter()
                    stats[f'{metric_name}_images_observed_input_pixels'] = AverageMeter()
        return stats
    
    stats = _initialize_stats(args_metrics)
    compute_metrics = EvalMetrics(args_metrics)

    sample_fn = transport_sampler.sample_ode() # default to ode sampling
    task, data_name = args.data.split('_')
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, leave=False)):
            if i > args.num_samples:
                break
            if task in ('forecasting'):
                y_pred = ar_infer_sequence(model_fn, sample_fn, batch, args.params.temporal_n_frames, args.params.temporal_pred_frames, device, task).cpu()
            else:
                y_pred = infer_sequence(model_fn, sample_fn, batch, args.params.temporal_n_frames, device, task).cpu()
            if args.params.rescale:
                y_pred = (y_pred + 1.) / 2. 
                batch['y'] = (batch['y'] + 1.) / 2. 
            else:
                y_pred = y_pred.clamp_(0., 1.)
                batch['y'] = batch['y'].clamp_(0., 1.)

            metrics = compute_metrics(batch, y_pred, flag=task)

            for key, value in metrics.items():
                stats[key].update(value)

    # Average metrics over all samples
    for metric in stats.keys():
        stats[metric] = stats[metric].average
    if rank == 0:
        print_stats(stats, compute_metrics)

    return stats

def evaluate_GreenEarth(transport_sampler, model_fn, val_loader, device, rank, args):

    args_metrics = {
        'masked_metrics': True,
        'sam_units': 'deg',
        'eval_occluded_observed': True,
        'mae': True, 'rmse': True, 'mse': False, 'ssim': True, 'psnr': True, 'sam': True
    }

    def _initialize_stats(args_metrics):
        stats = Prodict()
        eval_occluded_observed = args_metrics.get('eval_occluded_observed', True)

        for metric, val in args_metrics.items():
            if metric in ['masked_metrics', 'sam_units', 'eval_occluded_observed']:
                pass
            elif val:
                metric_name = f'{metric}' if (
                        args_metrics['masked_metrics'] and 'ssim' not in metric
                ) else metric
                stats[metric_name] = AverageMeter()

                if eval_occluded_observed and 'ssim' not in metric:
                    stats[f'{metric_name}_occluded_input_pixels'] = AverageMeter()
                    stats[f'{metric_name}_observed_input_pixels'] = AverageMeter()

                if eval_occluded_observed and 'ssim' in metric:
                    stats[f'{metric_name}_images_occluded_input_pixels'] = AverageMeter()
                    stats[f'{metric_name}_images_observed_input_pixels'] = AverageMeter()
        return stats
    
    stats = _initialize_stats(args_metrics)
    ndvi_stats = _initialize_stats(args_metrics)
    compute_metrics = EvalMetrics(args_metrics)

    sample_fn = transport_sampler.sample_ode() # default to ode sampling
    task, data_name = args.data.split('_')
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, leave=False)):
            if i > args.num_samples:
                break
            y_pred = ar_infer_sequence(model_fn, sample_fn, batch, args.params.temporal_n_frames, args.params.temporal_pred_frames, device, task).cpu()
            if args.params.rescale:
                y_pred = torch.clamp(y_pred, -1.0, 1.0)
                batch['y'] = torch.clamp(batch['y'], -1.0, 1.0)
                y_pred = (y_pred + 1.) / 2. 
                batch['y'] = (batch['y'] + 1.) / 2. 
            else:
                y_pred = y_pred.clamp_(0., 1.)
                batch['y'] = batch['y'].clamp_(0., 1.)

            metrics = compute_metrics(batch, y_pred, flag=task)

            pred_red, pred_nir = y_pred[:,:,2,:,:], y_pred[:,:,3,:,:]
            target_red, target_nir = batch['y'][:,:,2,:,:], batch['y'][:,:,3,:,:]
            pred_ndvi = (pred_nir - pred_red)/(pred_nir + pred_red + 1e-8) 
            target_ndvi = (target_nir - target_red)/(target_nir + target_red + 1e-8)
            batch['y'] = target_ndvi.unsqueeze(2)
            metrics_ndvi = compute_metrics(batch, pred_ndvi.unsqueeze(2), flag=task)

            for key, value in metrics.items():
                stats[key].update(value)
            for key, value in metrics_ndvi.items():
                ndvi_stats[key].update(value)

    # Average metrics over all samples
    for metric in stats.keys():
        stats[metric] = stats[metric].average
    for metric in ndvi_stats.keys():
        ndvi_stats[metric] = ndvi_stats[metric].average
    if rank == 0:
        print('\nRGBN stats:')
        print_stats(stats, compute_metrics)
        print('\nNDVI stats:')
        print_stats(ndvi_stats, compute_metrics)

    return stats

def evaluate_seg(transport_sampler, model_fn, val_loader, device, rank, args):

    compute_seg_metrics = SCDMetric(num_classes=args.params.num_classes, 
                                    class_names=args.params.class_names,
                                    ignore_index=args.params.ignore_index)

    sample_fn = transport_sampler.sample_ode() # default to ode sampling
    task, data_name = args.data.split('_')
    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_loader, leave=False)):
            if i > args.num_samples:
                break
            y_pred = infer_sequence(model_fn, sample_fn, batch, args.params.temporal_n_frames, device, task).cpu()
            if args.params.rescale:
                y_pred = (y_pred + 1.) / 2. 
                batch['y'] = (batch['y'] + 1.) / 2. 
            else:
                y_pred = y_pred.clamp_(0., 1.)
                batch['y'] = batch['y'].clamp_(0., 1.)

            pred = torch.argmax(y_pred, dim=2)
            gt = torch.argmax(batch['y'], dim=2)
            compute_seg_metrics.update(pred, gt)

    # Average metrics over all samples
    seg_metrics = compute_seg_metrics.compute()
    if rank == 0:
        print_seg_stats(seg_metrics)

    return seg_metrics

#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):

    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup DDP:
    dist.init_process_group("nccl")
    assert args.global_batch_size % dist.get_world_size() == 0, f"Batch size must be divisible by world size."
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")
    local_batch_size = int(args.global_batch_size // dist.get_world_size())

    task, data_name = args.data.split('_')
    # Setup an experiment folder:
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = args.model.replace("/", "-") 
        experiment_name = f"{model_string_name}-{args.data}-{experiment_index:03d}-" \
                        f"{args.path_type}-{args.prediction}-{args.loss_weight}"
        experiment_dir = f"{args.results_dir}/{experiment_name}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")

        if args.wandb:
            entity = os.environ["ENTITY"]
            project = os.environ["PROJECT"]
            wandb_utils.initialize(args, entity, experiment_name, project)
    else:
        logger = create_logger(None)
        experiment_dir = ''

    config_file = os.path.join(experiment_dir, 'config.yaml')
    config_utils.write_config(args, config_file)

    # Create model and dataset:
    if task in ('reconstruction', 'cloudremoval'):
        model = UniTS(
            input_size=args.input_size,
            in_channels=args.params.in_channels,
            out_channels=args.params.out_channels,
            cond_in_channels=args.params.cond_in_channels,
            num_frames=args.params.temporal_n_frames,
            attention_mode=args.params.attention_mode,
        )
        if data_name == 'TS-S12':
            dataset_train = TS_S12Dataset(args.root, args.train_data_path, args.params.temporal_n_frames, size=args.input_size, split='train', rescale=args.params.rescale)
            dataset_val = TS_S12Dataset(args.root, args.test_data_path, args.params.temporal_n_frames, size=args.input_size, split='test', rescale=args.params.rescale)
        elif data_name == 'TS-S12CR':
            dataset_train = TS_S12CRDataset(args.root, args.train_data_path, args.params.temporal_n_frames, size=args.input_size, split='train', rescale=args.params.rescale)
            dataset_val = TS_S12CRDataset(args.root, args.test_data_path, args.params.temporal_n_frames, size=args.input_size, split='test', rescale=args.params.rescale)
    elif task in ('seg'):
        model = UniTS(
            input_size=args.input_size,
            in_channels=args.params.in_channels,
            out_channels=args.params.out_channels,
            cond_in_channels=args.params.cond_in_channels,
            num_frames=args.params.temporal_n_frames,
            attention_mode=args.params.attention_mode,
            seg=True
        )
        if data_name == 'Dync':
            dataset_train = DynamicEarthNet(args.root, split='train', domain_shift=args.params.domain_shift, rescale=args.params.rescale, num_classes=args.params.num_classes, img_size=args.input_size)
            dataset_val = DynamicEarthNet(args.root, split='val', domain_shift=args.params.domain_shift, rescale=args.params.rescale, num_classes=args.params.num_classes, img_size=args.input_size)
        elif data_name == 'MUDS':
            dataset_train = Muds(args.root, split='train', domain_shift=args.params.domain_shift, rescale=args.params.rescale, num_classes=args.params.num_classes, img_size=args.input_size)
            dataset_val = Muds(args.root, split='val', domain_shift=args.params.domain_shift, rescale=args.params.rescale, num_classes=args.params.num_classes, img_size=args.input_size)
    elif task in ('forecasting'):
        model = UniTS(
            input_size=args.input_size,
            in_channels=args.params.in_channels,
            out_channels=args.params.out_channels,
            cond_in_channels=args.params.cond_in_channels,
            num_frames=args.params.temporal_n_frames,
            attention_mode=args.params.attention_mode,
            forecast=True
        )
        dataset_train = TS_S12Dataset(args.root, args.train_data_path, args.params.temporal_n_frames+args.params.temporal_pred_frames, size=args.input_size, split='train', rescale=args.params.rescale)
        dataset_val = TS_S12Dataset(args.root, args.test_data_path, args.params.temporal_n_frames+args.params.temporal_pred_frames, size=args.input_size, split='test', rescale=args.params.rescale)
    elif task in ('forecastingGE'):
        model = UniTS_GE(
            input_size=args.input_size,
            in_channels=args.params.in_channels,
            out_channels=args.params.out_channels,
            cond_in_channels=args.params.cond_in_channels,
            num_frames=args.params.temporal_n_frames,
            attention_mode=args.params.attention_mode,
            forecast=True
        )
        dataset_train = GreenEarthNetDataset(args.train_root, args.train_data_path, args.params.temporal_n_frames+args.params.temporal_pred_frames, split='train')
        dataset_val = GreenEarthNetDataset(args.test_root, args.test_data_path, args.params.temporal_n_frames+args.params.temporal_pred_frames, split='test')
    
    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    if args.ckpt is not None:
        ckpt_path = args.ckpt
        state_dict = torch.load(ckpt_path)
        model.load_state_dict(state_dict["model"])
        ema.load_state_dict(state_dict["ema"])
        del state_dict
        torch.cuda.empty_cache()
        print(f"Loaded checkpoint from {ckpt_path}")

    requires_grad(ema, False)
    
    model = DDP(model.to(device), device_ids=[rank], find_unused_parameters=True)
    transport = create_transport(
        args.path_type,
        args.prediction,
        args.loss_weight,
        args.train_eps,
        args.sample_eps
    )  # default: velocity; 
    transport_sampler = Sampler(transport)
    logger.info(f'number of params (M): %.2f % {sum(p.numel() for p in model.parameters())/ 1.e6:,}')

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)

    # Setup dataloader:
    sampler = DistributedSampler(
        dataset_train,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    loader = DataLoader(
        dataset_train,
        batch_size=local_batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    val_sampler = DistributedSampler(
        dataset_val,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=False,
        seed=args.global_seed
    )
    val_loader = DataLoader(
        dataset_val,
        batch_size=1, # 1, local_batch_size, 1-full sequence inference, the sequence lengths of each sample in TS-S12 and TS-S12CR are inconsistent
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    logger.info(f"Train Dataset contains {len(dataset_train):,} images")
    logger.info(f"Val Dataset contains {len(dataset_val):,} images")
    logger.info(f"Sampling {args.num_samples} samples for evaluation")

    # Prepare models for training:
    update_ema(ema, model.module, decay=0)  # Ensure EMA is initialized with synced weights
    model.train() 
    ema.eval()  # EMA model should always be in eval mode
    model_fn = ema.forward

    # Variables for monitoring/logging purposes:
    train_steps = 0
    log_steps = 0
    running_loss = 0
    best_val_acc = 0
    start_time = time()
    
    logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")
        for batch in loader:
            if task in ('reconstruction', 'cloudremoval'):
                x_s1, x_s2, x_s2wcld = batch['cond'], batch['y'], batch['x']
                x_s2 = x_s2.to(device)
                model_kwargs = dict(cond=torch.cat((x_s2wcld, x_s1), dim=2).to(device))
                model_kwargs = dict(task=task, cond=torch.cat((x_s2wcld, x_s1), dim=2).to(device), 
                                    date=batch['metadata']['position_days'].to(device),
                                    lon_lat=batch['metadata']['lon_lat'].to(device))
            elif task in ('seg'):
                x_s2 = batch['y'].to(device)
                model_kwargs = dict(task=task, cond=batch['cond'].to(device))
            elif task in ('forecasting'):
                x_s2 = batch['y'].to(device)
                cond = x_s2[:, :args.params.temporal_n_frames]
                model_kwargs = dict(task=task, cond=cond.to(device), 
                                    date=batch['metadata']['position_days'][:, args.params.temporal_n_frames:].to(device),
                                    cond_date=batch['metadata']['position_days'][:, :args.params.temporal_n_frames].to(device),
                                    lon_lat=batch['metadata']['lon_lat'].to(device))
            elif task in ('forecastingGE'):
                x_s2 = batch['y'].to(device)
                cond = x_s2[:, :args.params.temporal_n_frames]
                model_kwargs = dict(task=task, cond=cond.to(device), 
                                    date=batch['metadata']['position_days'][:, args.params.temporal_n_frames:].to(device),
                                    cond_date=batch['metadata']['position_days'][:, :args.params.temporal_n_frames].to(device),
                                    lon_lat=batch['metadata']['lon_lat'].to(device),
                                    cond_eobs=batch['cond_eobs'].to(device),
                                    cond_dem=batch['cond_dem'].to(device),)

            loss_dict = transport.training_losses(model, x_s2, model_kwargs)
            loss = loss_dict["loss"].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            update_ema(ema, model.module)

            # Log loss values:
            running_loss += loss.item()
            log_steps += 1
            if train_steps % args.log_every == 0:
                # Measure training speed:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                # Reduce loss history over all processes:
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                logger.info(f"(step={train_steps:07d}) Train Loss: {avg_loss:.4f}, Train Steps/Sec: {steps_per_sec:.2f}")
                if args.wandb:
                    wandb_utils.log(
                        { "train loss": avg_loss, "train steps/sec": steps_per_sec },
                        step=train_steps
                    )
                # Reset monitoring variables:
                running_loss = 0
                log_steps = 0
                start_time = time()

            # Save checkpoint:
            if train_steps % args.ckpt_every == 0 and train_steps > 0:
                if rank == 0:
                    checkpoint = {
                        "model": model.module.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "args": args
                    }
                    checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")
                dist.barrier()
            
            if train_steps % args.sample_every == 0:
            # if train_steps % args.sample_every == 0 and train_steps > 0:
                logger.info("Generating EMA samples...")
                if task in ('forecastingGE'):
                    val_stats = evaluate_GreenEarth(transport_sampler, model_fn, val_loader, device, rank, args)
                    tmp_acc = val_stats.ssim
                elif task in ('seg'):
                    val_stats = evaluate_seg(transport_sampler, model_fn, val_loader, device, rank, args)
                    tmp_acc = val_stats['miou']
                else:
                    val_stats = evaluate(transport_sampler, model_fn, val_loader, device, rank, args)
                    tmp_acc = val_stats.ssim
                if best_val_acc < tmp_acc:
                    best_val_acc = tmp_acc
                    if rank == 0:
                        # Save best checkpoint
                        checkpoint = {
                            "model": model.module.state_dict(),
                            "ema": ema.state_dict(),
                            "opt": opt.state_dict(),
                            "args": args
                        }
                        checkpoint_path = f"{checkpoint_dir}/best.pt"
                        torch.save(checkpoint, checkpoint_path)
                        logger.info(f"Saved best checkpoint to {checkpoint_path}")
                dist.barrier()
                logging.info("Generating EMA samples done.")

            train_steps += 1
    
    model.eval()  
    logger.info("Done!")
    cleanup()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default='configs/time_series_cloud_removal/TS-S12CR.yaml', help="Path to config file for all next arguments")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model", type=str, default="UniTS")
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--global-seed", type=int, default=233)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=10000)
    parser.add_argument("--sample-every", type=int, default=5000)
    parser.add_argument("--wandb", action="store_true", default=False)
    parser.add_argument("--ckpt", type=str, default=None)

    parse_transport_args(parser)
    args = parser.parse_args()

    if args.config:
        with open(args.config, "r") as f:
            yaml_config = yaml.safe_load(f)

        # Update argparse arguments with YAML values
        for key, value in yaml_config.items():
            setattr(args, key, value)
            
    from omegaconf import OmegaConf
    config = OmegaConf.load(args.diffusion_config)
    args.params = config.params
    main(args)

