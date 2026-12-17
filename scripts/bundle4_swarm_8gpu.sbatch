#!/usr/bin/env bash
# Bundle 4 (2 nodes x 4 H200 = 8 GPUs <= 10 GPU limit!):
# Hierarchical Inter-Node RDMA + Intra-Node NVLink Subagent Swarms (K=1,2,4,7)
# + M-to-N Disaggregated Serving (1P-1D, 2P-2D, 4P-4D) & AdaptivePrecisionPolicy.
#SBATCH --job-name=bonsai-bundle4-8gpu
#SBATCH --account=cw-sup
#SBATCH --partition=hpc-high
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --time=00:45:00
#SBATCH --output=logs/bundle4-8gpu-%j.log
set -euo pipefail
root=/mnt/home/jiechen7/projects/HW/bonsai
cd "$root"
export BONSAI_TOOLS="$root/../.tools"
source scripts/native_env.sh
export HF_HOME="$root/../.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export PYTHONPATH="$root/bench"
out_dir="${BONSAI_BUNDLE4_OUT:-$root/runs/bundle4-20261214}"
mkdir -p "$out_dir" "$out_dir/triton-cache"
export TRITON_CACHE_DIR="$out_dir/triton-cache"
python="$root/../.venv/bin/python"

mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${nodes[0]}"
export MASTER_PORT=$((24000 + SLURM_JOB_ID % 20000))

srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpu-bind=none nvidia-smi topo -m > "$out_dir/topology.txt" || true
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpu-bind=none nvidia-smi \
    --query-gpu=index,name,uuid,driver_version,memory.total,clocks.sm --format=csv > "$out_dir/hardware.csv"

srun --nodes=2 --ntasks=8 --ntasks-per-node=4 --cpu-bind=none \
    "$python" scripts/cluster/bundle4_swarm_driver.py \
    --gpus-per-node 4 --out-dir "$out_dir"
echo "BUNDLE4_COMPLETE"
