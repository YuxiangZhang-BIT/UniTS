"""
Sample time series image from a pre-trained UniTS.
"""
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from copy import deepcopy
import argparse
import logging
import os
import yaml
from transport import create_transport, Sampler
from train_utils import parse_transport_args, parse_sde_args, parse_ode_args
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

@torch.no_grad()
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
        print('Metrics computed over all pixels:')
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

def evaluate(model_fn, sample_fn, test_loader, device, rank, args):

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

    task, data_name = args.data.split('_')
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, leave=False)):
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

def evaluate_GreenEarth(model_fn, sample_fn, test_loader, device, rank, args):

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

    task, data_name = args.data.split('_')
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, leave=False)):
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
        print('RGBN stats:')
        print_stats(stats, compute_metrics)
        print('\nNDVI stats:')
        print_stats(ndvi_stats, compute_metrics)

    return stats

def evaluate_seg(model_fn, sample_fn, test_loader, device, rank, args):

    compute_seg_metrics = SCDMetric(num_classes=args.params.num_classes, 
                                    class_names=args.params.class_names,
                                    ignore_index=args.params.ignore_index)

    task, data_name = args.data.split('_')
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, leave=False)):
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

def main(args):

    assert torch.cuda.is_available(), "Inference currently requires at least one GPU."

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
        # Create folder to save samples:
        model_string_name = args.model.replace("/", "-")
        ckpt_string_name = os.path.basename(args.ckpt).replace(".pt", "") if args.ckpt else "pretrained"
        if args.mode == "ODE":
            folder_name = f"{model_string_name}-{ckpt_string_name}-{task}-" \
                    f"{args.mode}-{args.num_sampling_steps}-{args.sampling_method}"
        elif args.mode == "SDE":
            folder_name = f"{model_string_name}-{ckpt_string_name}-{task}-" \
                        f"{args.mode}-{args.num_sampling_steps}-{args.sampling_method}-"\
                        f"{args.diffusion_form}-{args.last_step}-{args.last_step_size}"
        experiment_dir = f"{args.results_dir}/{folder_name}"

        os.makedirs(experiment_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
    else:
        logger = create_logger(None)
        experiment_dir = ''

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
            dataset_test = TS_S12Dataset(args.root, args.test_data_path, args.params.temporal_n_frames, size=args.input_size, split='test', rescale=args.params.rescale)
        elif data_name == 'TS-S12CR':
            dataset_test = TS_S12CRDataset(args.root, args.test_data_path, args.params.temporal_n_frames, size=args.input_size, split='test', rescale=args.params.rescale)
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
            dataset_test = DynamicEarthNet(args.root, split='val', domain_shift=args.params.domain_shift, rescale=args.params.rescale, num_classes=args.params.num_classes, img_size=args.input_size)
        elif data_name == 'MUDS':
            dataset_test = Muds(args.root, split='val', domain_shift=args.params.domain_shift, rescale=args.params.rescale, num_classes=args.params.num_classes, img_size=args.input_size)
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
        dataset_test = TS_S12Dataset(args.root, args.test_data_path, args.params.temporal_n_frames+args.params.temporal_pred_frames, size=args.input_size, split='test', rescale=args.params.rescale)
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
        dataset_test = GreenEarthNetDataset(args.test_root, args.test_data_path, args.params.temporal_n_frames+args.params.temporal_pred_frames, split='test')

    ema = deepcopy(model).to(device)
    ckpt_path = args.ckpt
    state_dict = torch.load(ckpt_path)
    model.load_state_dict(state_dict["model"])
    ema.load_state_dict(state_dict["ema"])
    del state_dict
    torch.cuda.empty_cache()
    logger.info(f"Loaded checkpoint from {ckpt_path}")

    requires_grad(ema, False)
    
    model = DDP(model.to(device), device_ids=[rank])

    # Setup sampling
    transport = create_transport(
        args.path_type,
        args.prediction,
        args.loss_weight,
        args.train_eps,
        args.sample_eps
    )  # default: velocity; 
    transport_sampler = Sampler(transport)

    logger.info(f'Using {args.mode}, sampling {args.num_sampling_steps} steps')
    if args.mode == "ODE":
        if args.likelihood:
            assert args.cfg_scale == 1, "Likelihood is incompatible with guidance"
            sample_fn = transport_sampler.sample_ode_likelihood(
                sampling_method=args.sampling_method,
                num_steps=args.num_sampling_steps,
                atol=args.atol,
                rtol=args.rtol,
            )
        else:
            sample_fn = transport_sampler.sample_ode(
                sampling_method=args.sampling_method,
                num_steps=args.num_sampling_steps,
                atol=args.atol,
                rtol=args.rtol,
                reverse=args.reverse
            )
    elif args.mode == "SDE":
        sample_fn = transport_sampler.sample_sde(
            sampling_method=args.sampling_method,
            diffusion_form=args.diffusion_form,
            diffusion_norm=args.diffusion_norm,
            last_step=args.last_step,
            last_step_size=args.last_step_size,
            num_steps=args.num_sampling_steps,
        )

    # Setup dataloader:
    test_sampler = DistributedSampler(
        dataset_test,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=False,
        seed=args.global_seed
    )
    test_loader = DataLoader(
        dataset_test,
        batch_size=1, # 1, local_batch_size, 1-full sequence inference, the sequence lengths of each sample in TS-S12 and TS-S12CR are inconsistent
        shuffle=False,
        sampler=test_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    logger.info(f"Test Dataset contains {len(dataset_test):,} images")

    model.eval() 
    ema.eval()
    model_fn = ema.forward

    logger.info("Generating EMA samples...")
    if task in ('forecastingGE'):
        evaluate_GreenEarth(model_fn, sample_fn, test_loader, device, rank, args)
    elif task in ('seg'):
        evaluate_seg(model_fn, sample_fn, test_loader, device, rank, args)
    else:
        evaluate(model_fn, sample_fn, test_loader, device, rank, args)
    dist.barrier()
    logger.info("Generating EMA samples done.")
    cleanup()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="Path to config file for all next arguments")
    parser.add_argument("--results-dir", type=str, default="samples")
    parser.add_argument("--mode", type=str, default="ODE")
    parser.add_argument("--model", type=str, default="UniTS")
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-sampling-steps", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ckpt", type=str, default=None)

    parse_transport_args(parser)
    parse_ode_args(parser) # mode == "ODE":
    # parse_sde_args(parser) # mode == "SDE":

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

