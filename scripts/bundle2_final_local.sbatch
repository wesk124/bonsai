#!/usr/bin/env bash
# Bundle 2C (1x H200, array %2 => max 2 GPUs): 900-prompt local conditions
# (local_bf16:bf16, local_roundtrip:int8, local_roundtrip:int4) on 1 GPU (zero idle receiver!).
#SBATCH --job-name=bonsai-b2-local
#SBATCH --account=cw-sup
#SBATCH --partition=hpc-high
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --array=0-8%2
#SBATCH --output=logs/b2-local-%A_%a.log
set -euo pipefail
root=/mnt/home/jiechen7/projects/HW/bonsai
cd "$root"
run_dir=${BONSAI_RUN_DIR:?Set BONSAI_RUN_DIR to a validated immutable freeze_run.py output}
backend=${BONSAI_CODEC_BACKEND:-triton_packed_v2}
export BONSAI_TOOLS="$root/../.tools"
source "$run_dir/source/scripts/native_env.sh"
export HF_HOME="$root/../.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export PYTHONPATH="$run_dir/source/bench"
export TRITON_CACHE_DIR="$run_dir/triton-cache"
python="$root/../.venv/bin/python"
"$python" "$run_dir/source/scripts/verify_frozen_run.py" "$run_dir" --require-native

tasks=(niah_single_2 niah_multikey_1 niah_multiquery)
caps=(4096 8192 16384)
index=${SLURM_ARRAY_TASK_ID:?}
task=${tasks[$((index % 3))]}
cap=${caps[$(((index / 3 + index % 3) % 3))]}
mkdir -p "$run_dir/results_local" "$run_dir/logs" "$run_dir/triton-cache"
"$python" -m bonsai_bench.runner --codec-backend "$backend" --warmup-samples 3 \
    --manifest "$run_dir/data/ruler/final/$cap/$task.jsonl" \
    --out "$run_dir/results_local/$cap-$task.jsonl" \
    --device cuda:0 \
    --condition local_bf16:bf16 --condition local_roundtrip:int8 --condition local_roundtrip:int4
echo "LOCAL_CELL_PASS cap=$cap task=$task"
