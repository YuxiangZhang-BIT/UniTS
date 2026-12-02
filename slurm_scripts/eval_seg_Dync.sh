#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --nodes=1
#SBATCH --account=geog_geors
#SBATCH --partition=c_foss_gpu
#SBATCH --qos=gpu
#SBATCH --mem-per-cpu=15G
#SBATCH --gres=gpu:1
#SBATCH --time=168:00:00
#SBATCH --output=logs/eval_UniTS_Semantic_Change_Detection_Dync.out

source activate torch2.4
cd /home/yxzhang7/code/UniTS/
nvidia-smi
pwd
module load cuda
srun python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 sample.py \
    --config configs/time_series_semantic_change_detection/Dync.yaml \
    --global-batch-size 8 --num-workers 8 --mode ODE --num-sampling-steps 10  --model UniTS \
    --results-dir ./results \
    --ckpt /lustre1/g/geog_geors/yxzhang/code/SiT-RS/model_ckpt/UniTS_Semantic_Change_Detection_Dync.pt
