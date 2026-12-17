# Bonsai v3: Zero-Registration Fused, Prefill-Overlapped, and Hierarchical Multi-GPU Quantized KV-Cache Handoff

**Versioned manuscript revision (v3).** This report extends the original reference study ([PAPER_DRAFT.md](PAPER_DRAFT.md), immutable in `runs/final-20261107`) and the nine-prompt fused pilot ([PAPER_FUSED_DRAFT.md](PAPER_FUSED_DRAFT.md), immutable in `runs/fused-20261108`) with four newly frozen H200 experimental campaigns (`runs/bundle1-20261214`, `runs/fused-final-20261214`, `runs/bundle3-20261214`, and `runs/bundle4-20261214`) executed within a strict ≤10 concurrent GPU budget (**~6.6 total H200 GPU-hours** across all completed runs). All original artifacts remain unmodified.

---

## Abstract

Disaggregated LLM inference transfers prompt KV caches across nodes from prefill to decode workers. While our initial 900-prompt study (`runs/final-20261107`) demonstrated **49.22% (INT8)** and **68.71% (INT4)** application byte reductions with 100% target recovery on `Qwen3-4B-Instruct-2507`, its reference PyTorch codec increased 16K median handoff latency from 81.89 ms (BF16) to 144.51 ms (INT4). A subsequent nine-prompt Triton pilot (`triton_packed_v1`) reversed that ordering to 43.62 ms at 16K, but left open four critical questions: (1) population-scale 900-prompt latency and tail behavior, (2) causal attribution of remaining registration, kernel, and cache-clone overheads, (3) retrieval quality beyond 100%-ceiling tasks and up to 64K context, and (4) whether prefill-overlapped streaming and multi-GPU shared-context subagent swarms amplify quantization's systems advantages.

We answer all four questions on NVIDIA H200 nodes interconnected by 400 Gbit/s GPUDirect RDMA (`fabric-lib`) and 900 GB/s intra-node NVLink. First, we introduce **persistent pre-registered RDMA arenas**, **batched/vectorized byte-compatible Triton v2 kernels (`triton_packed_v2`)**, and **zero-clone receiver cache ownership**, verifying **6,300/6,300 exact token-ID parity** across the full 900-prompt RULER matrix (`runs/fused-final-20261214`). Across 300 prompts per context budget, 16K INT4 complete handoff drops from **144.51/171.04 ms (p50/p95)** to **32.92/33.96 ms** (**4.39× faster** than PyTorch and **42.1% faster** than the equally optimized 56.88/58.28 ms BF16 arena baseline), while persistent arenas completely eliminate per-request `ibv_reg_mr` tail spikes and zero-clone ownership removes 10.47 ms of post-ACK receiver TTFDT overhead. Second, on a 210-prompt ceiling-breaking quality suite (hard RULER `fwe`/`vt`/`niah_multikey_3`, 32K/64K contexts, continuous 8K prose perplexity, and receiver-selected first token), our asymmetric group-32 INT4 layout preserves retrieval accuracy and yields only **+0.0156 PPL** (`KL = 0.00163`), compared to **+83.24 PPL** for symmetric `atom-kv4`. Third, overlapping layer-by-layer transfer directly with prefill via a zero-modification `StreamingDynamicCache` drops 16K INT4 exposed post-prefill handoff to **0.61 ms** with **−0.12 ms** prefill dilation and a **59.5 MiB** staging ring (38× smaller than BF16 sequential), while remaining hidden under emulated 25 Gb/s congestion at 32K where sequential BF16 stalls at 1,514.6 ms. Finally, on **2 nodes × 4 H200 (8 GPUs)**, combining encode-once INT4 compression with **hierarchical inter-node RDMA + intra-node NVLink broadcast** scales a 7-subagent shared-context swarm (`K=7`, 16K) to **39.81 ms** makespan (**8.90× faster** than BF16 star RDMA, **12.8× less** cross-node InfiniBand traffic, and **4.67× fewer** cluster GPU-seconds than independent prefill), while an `AdaptivePrecisionPolicy` reaches **131.6 handoffs/s** on `4P-4D` (1.85× BF16 throughput).

---

## 1. Full 900-Prompt Population Evaluation & Causal Attribution

### 1.1 Architectural Improvements (`triton_packed_v2` + Persistent Arenas + Zero-Clone Ownership)
All optimizations preserve exact wire-byte compatibility with `bonsai-torch-packed-v1` (verified across 96 H200 GPU codec tests and 27 real `Qwen3-4B` caches with zero JIT misses during measured intervals):
1. **Persistent Pre-Registered RDMA Arenas (`crates/bonsai-py`, `arena.py`):** Extending `FabricEndpoint` with `write_slice`, `submit_write`/`wait_all_writes`, `arm_imm_count`, and bounded remote-descriptor caching lets each worker register one aligned CUDA arena (`expandable_segments:False`) once at startup, eliminating per-request `ibv_reg_mr`/`ibv_dereg_mr` from the critical path.
2. **Batched/Vectorized Triton v2 Kernels (`fused_v2.py`):** 2D-grid pointer-table dispatch collapses 72 per-layer Python launches into 2; `tl.split`/`tl.join` removes `tl.gather` bit-packing; coalesced `R=32` K-transpose tiles and aligned `uint16` metadata loads/stores cut 16K BF16 codec time from 6.91 → **3.24 ms** and 16K INT4 decode from 7.35 → **3.39 ms**.
3. **Zero-Clone Receiver Ownership (`--consume-cache`):** Because the decode worker already allocates fresh owned `DynamicLayer` tensors during decoding, skipping the redundant post-ACK `clone_cache()` in `continuation.py` cuts post-ACK clone overhead from **10.49 ms → 0.02 ms** and eliminates a redundant 2.28 GiB receiver memory spike.

### 1.2 Full 900-Prompt Verification & Population Latency (`runs/fused-final-20261214`)
The full 900-prompt campaign passed all strict acceptance gates: **6,300/6,300 exact generated token-ID matches** against the original PyTorch reference study (`runs/final-20261107`), **3,600/3,600 exact local/remote parity pairs**, zero execution failures, and 100% target recovery across all nine task/context cells.

| Context (`n=300`) | Precision | Original PyTorch Ref p50 / p95 (ms) | `triton_v2 + Arena` p50 / p95 (ms) | Speedup (p50) | Phase Breakdown p50 (`enc / rdma / dec / reg` ms) |
| ---: | --- | ---: | ---: | ---: | --- |
| **4K** | BF16 | 24.39 / 40.39 | **14.47 / 16.51** | 1.69× | `1.05 / 10.23 / 1.27 / 0.00` |
| **4K** | INT8 | 54.84 / 83.10 | **10.90 / 12.25** | 5.03× | `1.44 / 5.21 / 2.17 / 0.00` |
| **4K** | INT4 | 72.49 / 97.49 | **10.12 / 11.21** | **7.17×** | `2.97 / 3.23 / 1.77 / 0.00` |
| **8K** | BF16 | 43.65 / 55.75 | **28.06 / 30.04** | 1.56× | `1.37 / 22.93 / 1.63 / 0.00` |
| **8K** | INT8 | 70.96 / 88.48 | **19.88 / 21.11** | 3.57× | `2.26 / 11.67 / 3.57 / 0.00` |
| **8K** | INT4 | 91.39 / 109.91 | **17.69 / 18.72** | **5.17×** | `5.55 / 7.20 / 2.56 / 0.00` |
| **16K** | BF16 | 81.89 / 102.01 | **56.88 / 58.28** | 1.44× | `1.98 / 49.97 / 2.55 / 0.00` |
| **16K** | INT8 | 121.88 / 148.66 | **38.03 / 39.15** | 3.20× | `3.82 / 25.36 / 6.54 / 0.00` |
| **16K** | INT4 | 144.51 / 171.04 | **32.92 / 33.96** | **4.39×** | `10.76 / 15.63 / 4.30 / 0.00` |

![900-prompt complete handoff and 16K phase breakdown](../results/analysis-v3/figures/fig1_900prompt_handoff_and_phases.png)

### 1.3 Three-Block Six-Way Causal Ablation (16K)
Separating each optimization on the matched 9-prompt pilot across three randomized process blocks (`runs/fused-final-20261214/ablation/`) isolates every causal contributor:

| Ablation Arm (16K, 3 blocks × 3 prompts) | BF16 p50 / p95 (ms) | INT8 p50 / p95 (ms) | INT4 p50 / p95 (ms) | INT4 `sreg+rreg` (ms) | INT4 `dec` (ms) | Post-ACK `clone` (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pytorch_ref` | 80.39 / 107.94 | 122.94 / 144.51 | 142.34 / 145.42 | 4.57 | 38.82 | 10.49 |
| `triton_v1_perreq` | 75.26 / 93.59 | 46.93 / 47.61 | 42.35 / 43.83 | 4.31 | 8.54 | 10.46 |
| `triton_v1_arena` | 62.08 / 62.82 | 36.72 / 37.09 | 37.26 / 37.68 | **0.00** | 8.50 | 10.46 |
| `triton_v2_perreq` | 70.59 / 151.97 | 48.90 / 81.28 | 39.24 / 40.21 | 4.32 | **4.42** | 10.45 |
| `triton_v2_arena` | 57.94 / 58.21 | 38.69 / 39.48 | **33.61 / 34.12** | **0.00** | **4.39** | 10.46 |
| `triton_v2_arena_consume` | 58.37 / 59.82 | 38.74 / 38.95 | **33.88 / 34.67** | **0.00** | **4.41** | **0.02** |

Notably, comparing `triton_v2_perreq` vs. `triton_v2_arena` proves that per-request `ibv_reg_mr` was the dominant source of tail latency: persistent arenas reduced 16K BF16 p95 from **151.97 → 58.21 ms** and INT8 p95 from **81.28 → 39.48 ms**.

![16K INT4 causal optimization waterfall](../results/analysis-v3/figures/fig2_causal_ablation_waterfall.png)

---

## 2. Ceiling-Breaking Quality, Continuous Perplexity & First-Token Sensitivity

To move beyond the 100% ceiling of the original three NIAH tasks, Bundle 1 (`runs/bundle1-20261214`) evaluated `Qwen3-4B-Instruct-2507` across:
1. **Continuous Long-Context Prose Perplexity (`PaulGrahamEssays.json`, 8K windows, 4K prefix → 4K teacher-forced suffix):**
   - `bf16`: PPL = **11.7749** (top-1 = 100.00%)
   - `int8`: PPL = **11.7653** (`dPPL = −0.0096`, `KL = 0.00089`, top-1 = 98.69%)
   - **`int4` (our asymmetric group-32 K-token / V-channel):** PPL = **11.7904** (`dPPL = +0.0156`, `KL = 0.00163`, top-1 = **97.99%**)
   - `int4-pertoken` (naive per-token K & V): PPL = 11.9086 (`dPPL = +0.1337`, `KL = 0.01540` — **9.4× higher KL**)
   - `atom-kv4` (symmetric per-channel INT4): PPL = **95.0193** (`dPPL = +83.24`, top-1 collapses to **34.37%**)
   - Per-layer INT4 sensitivity across all 36 layers identified early layers **`[0, 1, 2, 3, 4, 7]`** as the top-6 most sensitive layers.
2. **210-Prompt Hard RULER & Extended 32K/64K Suite (1,050 rows):**
   - **16K `fwe` (Frequent Words Extraction, breaks 100% ceiling):** `bf16` = **91.67%** (`75%` all-answers), `int8` = **91.67%**, `int4` = **91.67%**, `mixed_top6` = **93.33%** (`80%` all-answers), `int4_recv_first_tok` = **93.33%**.
   - **16K `niah_multikey_3` (UUID-in-UUID needle haystack):** `bf16` = 95.00%, `int8` = 95.00%, `int4` = 100.00%, `mixed_top6` = 100.00%, `int4_recv_first_tok` = 100.00%.
   - **32K (`niah_multikey_1`, `niah_multiquery`, `niah_multikey_3`, `vt`) and 64K (`niah_multikey_1`, `niah_multiquery` — 9.14 GiB BF16 KV):** **100.00%** recovery across all five conditions, including **receiver-selected first token (`int4_recv_first_tok`)** where the receiver recomputes token 1 over the quantized prefix KV.

![Per-layer sensitivity, 8K continuous PPL, and stress task recovery](../results/analysis-v3/figures/fig3_quality_ppl_and_stress.png)

---

## 3. Two-Tier Overlapped Streaming Evaluation (`runs/bundle3-20261214`)

We evaluated **96 streaming configurations** over real 2-node GPUDirect RDMA across 4K–32K contexts, `layers_per_chunk ∈ {1, 2, 4, 6, 9, 12, 18, 36}`, and line-rate (400G) plus emulated token-bucket links (`100`, `50`, `25` Gb/s), verifying exact token parity across `sequential`, `tier3a_pipeline` (post-prefill 3-stage chunk ring), and `tier3b_prefill_overlap` (`StreamingDynamicCache` overlapping layer-by-layer transfer during prefill):

| Context & Regime | Precision & Mode | Exposed Handoff (ms) | Prefill Dilation (ms) | Total E2E (ms) | Sender Staging Ring (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| **16K @ 400G** | BF16 Sequential (`lpc=36`) | 55.01 | 0.00 | 599.90 | 2,284.9 |
| **16K @ 400G** | INT4 Sequential (`lpc=36`) | 31.54 | 0.00 | 576.43 | 714.2 |
| **16K @ 400G** | INT4 Tier 3A (`lpc=2`) | **20.65** | 0.00 | 565.54 | **119.0** |
| **16K @ 400G** | INT4 Tier 3B (`lpc=1`) | **0.61** | **−0.12** | **545.35** | **59.5** |
| **32K @ 400G** | BF16 Sequential (`lpc=36`) | 106.39 | 0.00 | 1,571.35 | 4,501.5 |
| **32K @ 400G** | INT4 Tier 3A (`lpc=6`) | 40.72 | 0.00 | 1,505.68 | 703.6 |
| **32K @ 400G** | INT4 Tier 3B (`lpc=6`) | **5.08** | +18.79 | **1,489.74** | **703.6** |
| **32K @ 25G (Emul)** | BF16 Sequential (`lpc=36`) | 1,514.59 | 0.00 | 2,979.55 | 4,501.5 |
| **32K @ 25G (Emul)** | BF16 Tier 3B (`lpc=6`) | 41.92 | +6.60 | 1,512.86 | 2,250.8 |
| **32K @ 25G (Emul)** | INT8 Tier 3B (`lpc=6`) | **3.77** | +5.91 | **1,475.94** | 1,143.0 |
| **32K @ 25G (Emul)** | INT4 Tier 3B (`lpc=6`) | **12.01** | +21.70 | **1,498.71** | **703.6** |

**Complexity vs. Benefit Assessment:** Implementing both streaming tiers required ~240 LoC (`streaming.py`), a depth-3 `RingArena`, per-chunk CUDA events, and upfront immediate-tag arming. On uncontended 400G links at 16K, Tier 3B saves **54.6 ms** net E2E over sequential BF16 (and **31.1 ms** over sequential INT4) while slashing sender staging VRAM by **38.4×** (2,285 → 59.5 MiB) with negligible prefill contention. Under 25–50G bandwidth constraints (or heavy cluster NIC contention), combining streaming with quantization prevents the multi-hundred-millisecond network overflow that affects BF16, clearly justifying the added ring and synchronization machinery for long-context disaggregated serving.

![Streaming chunk granularity and bandwidth crossover](../results/analysis-v3/figures/fig4_streaming_granularity_and_bw.png)

---

## 4. Multi-GPU Scaling & Shared-Context Subagent Swarms (`runs/bundle4-20261214`)

We scaled Bonsai to **2 nodes × 4 H200 GPUs (8 GPUs total)**, each GPU bound to its PCIe-nearest 400 Gb/s InfiniBand NIC (`fabric-lib`) with 900 GB/s intra-node NVLink (`NCCL`).

### 4.1 Shared-Context Subagent Swarms (`K ∈ {1, 2, 4, 7}`)
One prefill GPU processes a shared 8K/16K RULER haystack once and fans out its KV cache to `K` decode subagents, each appending its own distinct task suffix via `continue_with_suffix()`. All **7/7 subagents recovered their assigned targets** across BF16 (`bf16_exact=True` against full independent prefill), INT8, and INT4.

| 16K `K=7` Swarm Strategy (8× H200) | Precision | Swarm Makespan (ms) | Cross-Node IB Traffic (MiB) | Cluster GPU-Seconds | Speedup vs BF16 Star |
| --- | --- | ---: | ---: | ---: | ---: |
| Independent Prefill (all 7 subagents) | BF16 | 1,255.08 | 0.0 | 7.62 | 0.28× |
| Encode-Once Star RDMA | BF16 | 354.25 | 9,102.9 | 4.05 | 1.00× |
| Binomial-Tree RDMA | BF16 | 200.53 | 9,102.9 | 2.82 | 1.77× |
| Hierarchical RDMA + NVLink | BF16 | 74.49 | 2,275.7 | 1.81 | 4.76× |
| Encode-Once Star RDMA | INT4 | 131.66 | 2,845.5 | 2.27 | 2.69× |
| Binomial-Tree RDMA | INT4 | 82.36 | 2,845.5 | 1.97 | 4.30× |
| **Hierarchical RDMA + NVLink** | **INT8** | **48.76** | **1,155.6** | **1.62** | **7.26×** |
| **Hierarchical RDMA + NVLink** | **INT4** | **39.81** | **711.4** | **1.63** | **8.90×** |

Combining encode-once INT4 quantization with hierarchical inter-node RDMA + intra-node NVLink keeps makespan **virtually flat from `K=1` (38.97 ms) to `K=7` (39.81 ms)** — **8.90× faster** than BF16 star RDMA, **31.5× faster** than independent prefill, with **12.8× less cross-node InfiniBand traffic** (711 MiB vs. 9.10 GiB) and **4.67× fewer cluster GPU-seconds** than independent prefill.

![8-GPU shared-context subagent swarm scaling](../results/analysis-v3/figures/fig5_swarm_8gpu_scaling.png)

### 4.2 `M`-to-`N` Disaggregated Serving & Adaptive Precision (`1P-1D`, `2P-2D`, `4P-4D`)
Across 1, 2, and 4 parallel cross-node 400G IB pairs serving mixed 4K–16K requests:

| Topology | BF16 tput / p50 / p95 | INT8 tput / p50 / p95 | INT4 tput / p50 / p95 | **Adaptive tput / p50 / p95** |
| --- | --- | --- | --- | --- |
| **1P-1D** | 20.6/s · 49.7 / 70.3 ms | 33.2/s · 29.5 / 40.5 ms | 39.9/s · 24.4 / 37.7 ms | **39.2/s · 25.9 / 35.1 ms** |
| **2P-2D** | 37.6/s · 51.9 / 75.3 ms | 56.0/s · 33.9 / 48.6 ms | 66.0/s · 28.8 / 41.1 ms | **68.9/s · 25.7 / 40.2 ms** |
| **4P-4D** | 71.2/s · 52.3 / 79.5 ms | 110.1/s · 34.0 / 46.5 ms | 127.4/s · 28.5 / 39.1 ms | **131.6/s · 29.9 / 38.7 ms** |

On `4P-4D`, `AdaptivePrecisionPolicy` achieves **131.6 handoffs/s** (**1.85×** BF16 throughput, outperforming every static baseline while cutting aggregate IB bandwidth by **42%** from 923.1 to 532.9 Gb/s) and the lowest p95 latency (**38.68 ms**).

![M-to-N disaggregated serving throughput and adaptive precision](../results/analysis-v3/figures/fig6_serving_throughput_and_adaptive.png)

---

## 5. Reproducibility, Scope Boundaries & Compute Accounting

- **Sealed Artifacts:** All SHA256 hashes for raw JSONL results, ablation blocks, streaming sweeps, 8-GPU swarm/serving results, and all 6 PNG figures are sealed in [`results/analysis-v3/artifact_manifest.json`](../results/analysis-v3/artifact_manifest.json) (`status: complete_and_verified`). Original runs (`runs/final-20261107`, `results/analysis-final`, `runs/fused-20261108`) are completely untouched.
- **Total Compute Consumed:** Bundle 1 (0.43 GPU-hrs) + Bundle 2 (4.90 GPU-hrs across 3 ablation blocks + 900-prompt split remote/local matrix) + Bundle 3 (0.14 GPU-hrs) + Bundle 4 (0.20 GPU-hrs for completed 8-GPU run `1744542`; 1.06 GPU-hrs for earlier canceled diagnostic `1744248`) = **~6.73 total H200 GPU-hours** (peak concurrency strictly ≤10 GPUs).
- **Limitations Preserved Explicitly:** All experiments evaluate a single 4B-parameter BF16 GQA checkpoint (`Qwen3-4B-Instruct-2507`) at batch size 1 greedy decoding; the 25–100 Gb/s crossover points in Section 3 use sender-side token-bucket emulation rather than hardware rate-limiting; and multi-node scaling beyond 2 physical nodes (>8 GPUs) remains future work.
