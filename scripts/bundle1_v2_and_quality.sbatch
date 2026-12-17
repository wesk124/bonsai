#!/usr/bin/env bash
# Bundle 1 (1x H200): 95 GPU codec tests + 27-cache Triton v2 benchmark +
# continuous PPL & layer sensitivity + ceiling-breaking hard RULER / 32K / 64K quality suite.
#SBATCH --job-name=bonsai-bundle1
#SBATCH --account=cw-sup
#SBATCH --partition=hpc-high
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/bundle1-%j.log
set -euo pipefail
root=/mnt/home/jiechen7/projects/HW/bonsai
cd "$root"
export BONSAI_TOOLS="$root/../.tools"
source scripts/native_env.sh
export HF_HOME="$root/../.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8
export PYTHONPATH="$root/bench"
out_dir="${BONSAI_BUNDLE1_OUT:-$root/runs/bundle1-20261214}"
mkdir -p "$out_dir" "$out_dir/triton-cache"
export TRITON_CACHE_DIR="$out_dir/triton-cache"
python="$root/../.venv/bin/python"

nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,clocks.sm --format=csv > "$out_dir/hardware.csv"

echo "=== [1/2] Running all 95 H200 GPU codec tests (triton_packed_v1 + triton_packed_v2) ==="
"$python" -m pytest -v bench/tests/test_fused.py bench/tests/test_fused_v2.py

echo "=== [2/2] Running single-GPU Qwen3-4B Triton v2 benchmark + PPL/sensitivity + stress quality ==="
"$python" scripts/cluster/bundle1_driver.py --out-dir "$out_dir" --device cuda:0
echo "BUNDLE1_COMPLETE"
