#!/usr/bin/env bash
# Bundle 2A (2x1 H200, max 2 GPUs): 3-block 6-way causal ablation on the 9-prompt pilot manifest.
# Isolates: PyTorch ref -> Triton v1 -> Triton v1+Arena -> Triton v2 -> Triton v2+Arena -> Triton v2+Arena+ConsumeCache.
#SBATCH --job-name=bonsai-b2-ablate
#SBATCH --account=cw-sup
#SBATCH --partition=hpc-high
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --array=0-2%1
#SBATCH --output=logs/b2-ablation-%A_%a.log
set -euo pipefail
root=/mnt/home/jiechen7/projects/HW/bonsai
cd "$root"
run_dir=${BONSAI_RUN_DIR:?Set BONSAI_RUN_DIR to a validated immutable freeze_run.py output}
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
port=$((21000 + SLURM_JOB_ID % 25000))
block=${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$run_dir/ablation" "$run_dir/logs" "$run_dir/triton-cache"
srun --cpu-bind=none --label nvidia-smi \
    --query-gpu=name,uuid,driver_version,memory.total,pstate,clocks.sm,power.limit \
    --format=csv > "$run_dir/logs/ablation-block-$block-hardware.csv"

# 6 causal ablation arms: label|codec_backend|arena_bytes|consume_cache_flag
mapfile -t arms < <("$python" -c '
import random, sys
arms = [
    "pytorch_ref|pytorch_packed_v1|0|0",
    "triton_v1_perreq|triton_packed_v1|0|0",
    "triton_v1_arena|triton_packed_v1|2684354560|0",
    "triton_v2_perreq|triton_packed_v2|0|0",
    "triton_v2_arena|triton_packed_v2|2684354560|0",
    "triton_v2_arena_consume|triton_packed_v2|2684354560|1",
]
random.Random(20261214 + int(sys.argv[1])).shuffle(arms)
print("\n".join(arms))
' "$block")

"$python" -c 'import json,os,sys; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps({"block":int(sys.argv[2]),"arms":sys.argv[3:],"job_id":os.environ["SLURM_JOB_ID"],"node_list":os.environ["SLURM_JOB_NODELIST"]},indent=2)+"\n")' \
    "$run_dir/ablation/block-$block-order.json" "$block" "${arms[@]}"

for arm in "${arms[@]}"; do
    IFS='|' read -r label backend arena consume <<< "$arm"
    receiver_log="$run_dir/logs/ablation-b$block-$label-receiver.log"
    extra_worker=()
    if [[ "$consume" == "1" ]]; then extra_worker+=(--consume-cache); fi
    srun --exclusive --nodes=1 --ntasks=1 --nodelist="${nodes[1]}" --cpu-bind=none \
        "$python" -m bonsai_bench.worker --listen "0.0.0.0:$port" \
        --codec-backend "$backend" --arena-bytes "$arena" "${extra_worker[@]}" \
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
        "$python" -m bonsai_bench.runner --codec-backend "$backend" --arena-bytes "$arena" \
        --manifest "$run_dir/data/ruler/pilot-smoke.jsonl" \
        --out "$run_dir/ablation/block-$block-$label.jsonl" --warmup-samples 9 \
        --receiver "${nodes[1]}:$port" --transport fabric-lib --device cuda:0 \
        --condition transfer:bf16 --condition transfer:int8 --condition transfer:int4 \
        --condition text_refill:bf16
    wait "$receiver_pid"
    trap - EXIT
    echo "ABLATION_ARM_PASS block=$block label=$label"
done
echo "ABLATION_BLOCK_PASS block=$block"
