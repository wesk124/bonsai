# Bonsai

**Bonsai** is a four-stage, zero-copy KV-cache compression, streaming, and broadcast pipeline for multi-GPU LLM inference over real `fabric-lib` GPUDirect RDMA (400 Gbps InfiniBand) and intra-node NVLink (900 GB/s). It decouples compute-heavy prompt reading (prefill) from latency-sensitive token generation (decode) and enables shared working memory across multi-agent GPU teams.

Evaluated on real 2–8× NVIDIA H200 GPUs with **`Qwen/Qwen3-4B-Instruct-2507`** (36 layers, 4:1 GQA, BF16 weights and live decode cache).

## Four-Stage Architecture

1. **One-Pass Asymmetric 4-Bit Packing (`bench/bonsai_bench/fused_v2.py`):** Batched Triton kernel (`triton_packed_v2`) packs 32 BF16 values (64 B) into 20 B (−68.7% wire bytes) in GPU registers with `0.0 MiB` extra sender RAM, isolating persistent vertical Key outlier columns while grouping Values along channels.
2. **Startup-Pinned 3-Slot RDMA Ring Arena (`bench/bonsai_bench/arena.py`, `crates/bonsai-py/src/lib.rs`):** Pre-registers reusable GPU buffers (`59.5 MiB` for 1-layer streaming; 38.4× smaller than a 2,285 MiB BF16 buffer) once at startup, eliminating per-request `ibv_reg_mr` OS page-locking (`4.6 ms` avg / `171 ms` p95 → `0.00 ms` reg / `34.0 ms` p95).
3. **Dual-Lane Prefill-Overlapped Streaming (`bench/bonsai_bench/streaming.py`):** Subclasses HuggingFace's `DynamicCache` (`StreamingDynamicCache`) with zero model edits so Layer *i* compresses and streams via GPUDirect RDMA Write + hardware `IMM` counter while the GPU computes Layer *i+1*.
4. **In-Place Unpacking & Zero-Clone Adoption (`bench/bonsai_bench/continuation.py`):** Dequantizes arriving layers directly into the live BF16 `DynamicCache` (`4.3 ms` total; `0.33 ms/layer`) and transfers tensor pointers (`consume_cache=True`, `0.02 ms`), removing the legacy `10.5 ms` post-ACK `.clone()` copy.

For multi-agent swarms spanning two 4-GPU nodes (`bench/bonsai_bench/swarm.py`), Bonsai adds **encode-once two-level RDMA + NVLink broadcast**.

## Key Measured Results (NVIDIA H200)

| Benchmark | Baseline | Bonsai 4-Bit | Gain | Quality / Resource Note |
| :--- | ---: | ---: | ---: | :--- |
| 16K Sequential (`n=300`, vs. PyTorch INT4) | 144.5 / 171.0 ms | **32.9 / 34.0 ms** | **4.39×** | 6,300/6,300 exact token-ID parity |
| 16K Sequential (`n=300`, vs. Opt. BF16) | 56.9 / 58.3 ms | **32.9 / 34.0 ms** | **42.1% faster** | 0.0 MiB extra sender RAM |
| 16K Streamed (`Tier 3B`, `lpc=1`) | 55.0 ms (BF16 seq) | **0.61 ms exposed** | **90× faster** | 59.5 MiB ring (38.4× smaller), −0.12 ms dilation |
| 32K Congested Link (25 Gbps emulated) | 1,514.6 ms (BF16) | **12.01 ms exposed** | **126× faster** | Exact token parity verified |
| 8K Essay Fluency (vs. symmetric `atom-kv4`) | +83.24 PPL (34.4%) | **+0.0156 PPL (98.0%)** | **5,352× cleaner** | 98.3% hard 16K recovery (vs. 97.3% BF16), 100% up to 64K |
| 7-Agent 8-GPU Swarm (Star / Indep. Prefill) | 354.3 / 1,255.1 ms | **39.81 ms** (0.69 GiB IB) | **8.9× / 31.5×** | 7/7 exact recovery; 12.8× less IB; 4.67× fewer GPU-s |
| 8-GPU `4P-4D` Adaptive Serving | 71.2 handoffs/s | **131.6 handoffs/s** | **1.85×** | 42% less IB load (38.7 ms p95) |

## Reports & Documentation

- **Final Project Report:** [report/bonsai_report_v2.pdf](report/bonsai_report_v2.pdf) ([LaTeX source](report/bonsai_report_v2.tex), [figure generator](report/make_report_figures.py))
- **Presentation Deck:** [report/bonsai_slide.pdf](report/bonsai_slide.pdf)
- **Technical Campaign Reports:** [docs/PAPER_V3_DRAFT.md](docs/PAPER_V3_DRAFT.md), [docs/NEXT_PHASE_PLAN.md](docs/NEXT_PHASE_PLAN.md), [docs/PAPER_FUSED_DRAFT.md](docs/PAPER_FUSED_DRAFT.md), [docs/PAPER_DRAFT.md](docs/PAPER_DRAFT.md)
- **Architecture & Cluster Guides:** [docs/HLD.md](docs/HLD.md), [docs/LLD.md](docs/LLD.md), [docs/BUILD.md](docs/BUILD.md), [docs/CLUSTER.md](docs/CLUSTER.md), [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md)

## Reproduce & Test

Use Python 3.11 (`../.venv`, PyTorch 2.8.0, Transformers 4.56.2) and Rust 1.91.0 (see [docs/CLUSTER.md](docs/CLUSTER.md)):

```bash
# Unit tests (Python + Rust workspace)
PYTHONPATH=bench ../.venv/bin/python -m pytest tests bench/tests -q
cargo +1.91.0 test --workspace

# Re-run v3 H200 evaluation bundles (Slurm, <=8 GPUs)
sbatch scripts/bundle1_v2_and_quality.sbatch      # 1x H200: kernel parity, hard 16K-64K RULER, 8K PPL
sbatch scripts/bundle2_ablation.sbatch            # 2x H200: 6-way causal ablation
sbatch scripts/bundle2_final_remote.sbatch        # 2x H200: 900-prompt remote RDMA matrix
sbatch scripts/bundle2_final_local.sbatch         # 1x H200: 900-prompt local parity matrix
sbatch scripts/bundle3_streaming.sbatch           # 2x H200: prefill-overlapped streaming & 25-400G regimes
sbatch scripts/bundle4_swarm_8gpu.sbatch          # 8x H200: multi-agent swarms & 4P-4D adaptive serving

# Aggregate all v3 results and regenerate report figures
../.venv/bin/python scripts/analyze_v3_campaign.py
../.venv/bin/python report/make_report_figures.py
```

`scripts/native_env.sh` sets `expandable_segments:False` before Python starts; transfer runs never fall back to host staging or TCP. Historical baseline campaigns (`runs/final-20261107`, `runs/fused-20261108`, `results/analysis-final`) remain untouched alongside the v3 bundles (`runs/bundle{1,3,4}-20261214`, `runs/fused-final-20261214`, `results/analysis-v3`).
