#!/usr/bin/env bash
# Bundle 3 (2x1 H200 = 2 GPUs): Two-tier streaming (Tier 3A chunk pipeline + Tier 3B
# StreamingDynamicCache prefill overlap) + chunk granularity + 25..400 Gb/s crossover sweep.
#SBATCH --job-name=bonsai-bundle3
#SBATCH --account=cw-sup
#SBATCH --partition=hpc-high
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/bundle3-%j.log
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
out_dir="${BONSAI_BUNDLE3_OUT:-$root/runs/bundle3-20261214}"
mkdir -p "$out_dir" "$out_dir/triton-cache"
export TRITON_CACHE_DIR="$out_dir/triton-cache"
python="$root/../.venv/bin/python"

mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
port=$((23000 + SLURM_JOB_ID % 20000))
srun --nodes=2 --ntasks=2 --cpu-bind=none nvidia-smi \
    --query-gpu=name,uuid,driver_version,memory.total,clocks.sm --format=csv > "$out_dir/hardware.csv"

receiver_log="$out_dir/receiver.log"
srun --exclusive --nodes=1 --ntasks=1 --nodelist="${nodes[1]}" --cpu-bind=none \
    "$python" scripts/cluster/bundle3_streaming_driver.py \
    --role receiver --listen "0.0.0.0:$port" --device cuda:0 --out-dir "$out_dir" > "$receiver_log" 2>&1 &
receiver_pid=$!
cleanup() { kill "$receiver_pid" 2>/dev/null || true; wait "$receiver_pid" 2>/dev/null || true; }
trap cleanup EXIT
ready=false
for ((attempt=0; attempt<120; attempt++)); do
    if grep -q '^READY ' "$receiver_log"; then ready=true; break; fi
    kill -0 "$receiver_pid" 2>/dev/null || { cat "$receiver_log"; exit 1; }
    sleep 1
done
[[ "$ready" == true ]] || { cat "$receiver_log"; exit 1; }

srun --exclusive --nodes=1 --ntasks=1 --nodelist="${nodes[0]}" --cpu-bind=none \
    "$python" scripts/cluster/bundle3_streaming_driver.py \
    --role sender --receiver "${nodes[1]}:$port" --device cuda:0 --out-dir "$out_dir"
wait "$receiver_pid"
trap - EXIT
echo "BUNDLE3_COMPLETE"
