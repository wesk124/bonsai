#!/usr/bin/env bash
# Bundle 2B (2x1 H200, array %3 => max 6 GPUs): 900-prompt remote RDMA matrix
# (transfer:bf16, transfer:int8, transfer:int4, text_refill:bf16) using triton_packed_v2 + persistent arena.
# Local conditions run separately on 1x H200 (bundle2_final_local.sbatch) so Node 1 never sits idle!
#SBATCH --job-name=bonsai-b2-remote
#SBATCH --account=cw-sup
#SBATCH --partition=hpc-high
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --array=0-8%3
#SBATCH --output=logs/b2-remote-%A_%a.log
set -euo pipefail
root=/mnt/home/jiechen7/projects/HW/bonsai
cd "$root"
run_dir=${BONSAI_RUN_DIR:?Set BONSAI_RUN_DIR to a validated immutable freeze_run.py output}
backend=${BONSAI_CODEC_BACKEND:-triton_packed_v2}
arena_bytes=${BONSAI_ARENA_BYTES:-2684354560}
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

mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
tasks=(niah_single_2 niah_multikey_1 niah_multiquery)
caps=(4096 8192 16384)
index=${SLURM_ARRAY_TASK_ID:?}
task=${tasks[$((index % 3))]}
cap=${caps[$(((index / 3 + index % 3) % 3))]}
port=$((22000 + SLURM_JOB_ID % 25000))
mkdir -p "$run_dir/results_remote" "$run_dir/logs" "$run_dir/triton-cache"
srun --nodes=2 --ntasks=2 --cpu-bind=none nvidia-smi \
    --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$run_dir/logs/remote-hw-$index-$SLURM_JOB_ID.csv"
receiver_log="$run_dir/logs/remote-receiver-$index-$SLURM_JOB_ID.log"
srun --exclusive --nodes=1 --ntasks=1 --nodelist="${nodes[1]}" --cpu-bind=none \
    "$python" -m bonsai_bench.worker --listen "0.0.0.0:$port" \
    --codec-backend "$backend" --arena-bytes "$arena_bytes" --consume-cache \
    --device cuda:0 --transport fabric-lib --once > "$receiver_log" 2>&1 &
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
    "$python" -m bonsai_bench.runner --codec-backend "$backend" --arena-bytes "$arena_bytes" \
    --warmup-samples 3 \
    --manifest "$run_dir/data/ruler/final/$cap/$task.jsonl" \
    --out "$run_dir/results_remote/$cap-$task.jsonl" \
    --receiver "${nodes[1]}:$port" --transport fabric-lib --device cuda:0 \
    --condition transfer:bf16 --condition transfer:int8 --condition transfer:int4 \
    --condition text_refill:bf16
wait "$receiver_pid"
trap - EXIT
echo "REMOTE_CELL_PASS cap=$cap task=$task"
