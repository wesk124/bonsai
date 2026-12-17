# Bonsai — Next-Phase Execution Plan (Compute-Conserving & Multi-GPU Swarm Roadmap)

**Derived from:** `KV Cache Transfer_progress_report.md`, [FUSED_CODEC.md](FUSED_CODEC.md), [PAPER_FUSED_DRAFT.md](PAPER_FUSED_DRAFT.md), [EXECUTION_PLAN.md](EXECUTION_PLAN.md), and [HLD.md](HLD.md).  
**Verified Cluster Hardware (`sinfo -p hpc-high`):** 80 nodes, each **8× NVIDIA H200** (`gpu:h200:8`, 141 GiB HBM3e, 4.8 TB/s), 128 CPUs, ~2 TiB RAM, 900 GB/s intra-node NVLink/NVSwitch, and 400 Gbit/s GPUDirect RDMA InfiniBand NICs (`fabric-lib`).  
**Pinned Software Baseline:** `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`), PyTorch 2.8.0, Transformers 4.56.2, Triton 3.4.0, `bonsai-torch-packed-v1`.

---

## 0. Baseline Audit & Compute-Conservation Principles

### Verified 16K Fused Pilot Breakdown (`runs/fused-20261108/analysis/summary.md`)

| 16K Metric (`triton_packed_v1`) | BF16 | INT8 | INT4 | Primary Bottleneck Identified |
| --- | ---: | ---: | ---: | --- |
| Wire frame size (MiB) | 2,284.84 | 1,160.28 | 714.21 | INT4 cuts wire volume by **68.71%** |
| Complete handoff p50 / p95 (ms) | 79.76 / 95.85 | 49.03 / 55.56 | 43.62 / 47.80 | INT4 is **45.2% faster** than fused BF16 |
| Encode + Decode p50 (ms) | 2.93 + 6.33 = **9.26** | 4.24 + 4.74 = **8.98** | 10.37 + 8.59 = **18.96** | 72 separate launches + byte-level decode loads (>10× HBM floor) |
| Est. RDMA wire time @ ~367 Gb/s | ~52.2 ms | ~26.5 ms | ~16.3 ms | Based on verified 367.35 Gb/s goodput ([REGISTRATION_DIAGNOSIS.md](REGISTRATION_DIAGNOSIS.md)) |
| **Residual** (MR reg + alloc + TCP + sync) | **~18.3 ms** | **~13.6 ms** | **~8.4 ms** | Per-request `ibv_reg_mr`/`ibv_dereg_mr` on both peers! |
| Sender / Receiver extra peak VRAM (MiB) | 2,285 / 4,590 | 1,160 / 3,465 | 714 / 3,019 | Full-frame staging + post-ACK `clone_cache()` double-copy |
| Prefill compute (`text_refill` p50) | ~575 ms | ~575 ms | ~575 ms | **~16 ms/layer** across 36 layers — massive overlap window |

### Four Compute-Conservation Rules (Cutting Total Budget from ~51 to **~13–15 H200 GPU-Hours**)
Empirical timing from `sacct` shows the entire original 900-prompt campaign (`1294381`) used only **~5.4 GPU-hours**, and each 3-block paired pilot (`1306078`) used **~0.24 GPU-hours/block**. We conserve GPU-hours without sacrificing rigor via four rules:

1. **Single-GPU First, Always:** All codec kernel dev (`triton_packed_v2`), 61+ GPU unit tests, 27 actual-model integrity checks, and the entire ceiling-breaking quality stress suite (hard RULER tasks, 32K/64K, PPL, layer sensitivity, mixed precision, receiver-first-token) run on **1× H200** because `local_roundtrip` is bit-identical to RDMA transfer. All Rust/control-plane/pipeline logic tests run on **CPU (`LoopbackTransport`)** on the login node (0 GPU-hours).
2. **Build Phase 2 *Before* the Full 900-Prompt Campaign (Never Run 900 Prompts Twice):** Develop and validate persistent RDMA arenas + `triton_packed_v2` first on 1 GPU + a 10-minute 2-GPU smoke check. Then execute **one** frozen 900-prompt campaign with full phase instrumentation, paired with a compact 3-block causal ablation (`PyTorch ref` vs `Triton v1` vs `Triton v1 + Arena` vs `Triton v2 + Arena`).
3. **Eliminate Idle Receiver GPUs in the 900-Prompt Matrix:** In `final_matrix.sbatch`, the 3 local conditions (`local_bf16`, `local_roundtrip:int8`, `local_roundtrip:int4`) leave Node 1's H200 idle. Split the 900-prompt run cleanly into (a) a **2-GPU RDMA job** running only the 3 transfer conditions + `text_refill` (or transfer-only, verifying exact parity against `runs/final-20261107`'s 900 local predictions) and (b) a **1-GPU job** for local fused timing/parity — cutting 900-prompt compute to **~3.0–3.5 GPU-hours total**.
4. **Bundle Compatible Sweeps Into Persistent Loaded Sessions:** Load `Qwen3-4B`, warm Triton JIT, and initialize `FabricEndpoint` **once per Slurm bundle**, sweeping multiple configurations back-to-back in a single job. For Phase 4, **2 nodes × 4 H200s (8 GPUs)** lets us benchmark hierarchical RDMA+NVLink swarms, pure-RDMA cross-node fan-out, AND `2P-6D`/`4P-4D` disaggregated serving inside **one 20–30 minute session**!

---

## 1. Execution Architecture & Phase Dependencies

```mermaid
flowchart LR
    B0["Step 0 (CPU / Login)\nCode & Protocol Prep\n(0 GPU-hrs)"]
    B1["Bundle 1 (1x H200, ~1.5 GPU-hrs)\nTriton v2 Tests + Ceiling-Breaking\nQuality & 32K/64K Suite"]
    B2["Bundle 2 (2x1 H200 + 1x H200, ~3.5 GPU-hrs)\nFull 900-Prompt Fused Campaign\n+ 3-Block Causal Ablation"]
    B3["Bundle 3 (2x1 H200, ~2.0 GPU-hrs)\nTwo-Tier Streaming (Chunk Pipeline\n+ Prefill Overlap) & BW Sweep"]
    B4["Bundle 4 (2x4 H200 + opt. 2x8 H200, ~4.5-6.5 GPU-hrs)\nHierarchical NVLink+RDMA Subagent Swarms\n+ M-to-N Adaptive Disaggregated Serving"]
    B5["Phase 5 (CPU / Login)\nSealed Manifests, 6 Figures\n& PAPER_V3_DRAFT.md"]

    B0 --> B1
    B1 --> B2
    B2 --> B3
    B2 --> B4
    B3 --> B4
    B3 --> B5
    B4 --> B5
```

---

## 2. Phase A (Code & Prep): Persistent RDMA Arenas, Triton v2 & Granular Phase Instrumentation

**Compute Cost:** 0 GPU-hours (CPU compilation, `cargo test`, `LoopbackTransport` tests, and `pytest` CPU suite on login node).

### A.1 Granular Single-Host Phase Instrumentation
Extend `bench/bonsai_bench/runner.py` and `bench/bonsai_bench/worker.py` with backward-compatible `phase_timings` (strictly single-host monotonic clocks — never subtracting timestamps across hosts):
- **Sender phases:** `encode_ms`, `request_to_grant_ms`, `src_register_ms`, `rdma_write_ms`, `src_unregister_ms`, `write_done_to_ack_ms`, `handoff_ack_ms`.
- **Receiver phases:** `alloc_ms`, `sink_register_ms`, `wait_imm_ms`, `decode_ms`, `cache_adopt_ms`, `sink_unregister_ms`, `post_ack_clone_ms`, `first_decode_step_ms` (**TTFDT**).

### A.2 Persistent Pre-Registered RDMA Arenas (`bonsai-py` + `transport.py`)
Eliminate per-request `ibv_reg_mr`/`ibv_dereg_mr` (~8–18 ms overhead and tail-latency spikes) and unlock slice-level async RDMA for streaming and swarm broadcast:
1. **Extend `crates/bonsai-py/src/lib.rs` (`FabricEndpoint`)** (keeping legacy methods intact):
   - `arm_imm_count(tag: u32, expected_count: u32)` -> arms `fabric-lib` counter for multi-chunk / multi-sender arrivals.
   - `disarm_imm(tag: u32)` -> explicit abort cleanup.
   - `write_slice(handle, src_offset, descriptor, dst_offset, length, imm: Option<u32>, timeout)` -> RDMA-writes any sub-slice of a pre-registered arena to any remote arena sub-slice.
   - `submit_write(...) -> u64` + `wait_write(ticket: u64, timeout)` -> non-blocking async RDMA submission onto the Tokio runtime so CUDA encode/decode and multi-peer writes overlap with NIC DMA.
2. **Add `bench/bonsai_bench/arena.py`:**
   - Allocates one contiguous aligned CUDA `uint8` arena per worker at startup (`expandable_segments:False` enforced), registers it **once** via `register_source` / `register_sink` (or dual-registered for swarm relays that both receive and forward!), and exchanges the base `MemoryRegionDescriptor` once during connection setup.
   - Supports fixed-size **ring-slot leases** `(slot_offset, slot_len, epoch_tag)` with abort-quarantine semantics matching [HLD.md](HLD.md).
3. **Zero-Allocation Codec Hooks & Receiver `consume_cache`:**
   - Add `encode_cache_into(cache, precision, out_slice)` and `decode_cache_from(in_slice, metadata, device)` to `bench/bonsai_bench/fused.py`.
   - Add `consume_cache: bool = False` to `continue_from_prefill()` in `bench/bonsai_bench/continuation.py`, skipping the redundant post-ACK `clone_cache()` (~2.3 GiB saved, ~10–15 ms shaved off receiver TTFDT when the receiver already owns a fresh `DynamicCache`).

### A.3 Triton Codec v2 (`triton_packed_v2`, 100% Byte-Compatible with `bonsai-torch-packed-v1`)
Close the >10× gap between current 16K INT4 codec time (18.96 ms) and H200's 4.8 TB/s HBM3e floor (~0.6–1.5 ms) while maintaining **exact bit/byte compatibility**:
1. **Group-Centric Vectorized Decode (`_decode_v2`):** Tile Triton programs by quantization group (`R` groups × `G` elements) instead of 1 thread per output element. Load each group's FP16 `scale` and `zero_point` **once per group** (32× fewer metadata loads), load `G/2` packed INT4 bytes once coalesced, unpack low/high nibbles in registers, dequantize with `enable_fp_fusion=False`, and write coalesced outputs (transposed in SRAM for `TOKEN_AXIS=True` keys).
2. **Gather-Free Vectorized Packing (`_encode_v2`):** Replace `tl.gather` on flattened `(R*C,)` arrays with vectorized `[R, G // 2, 2]` reshape/split bit-packing for standard even group sizes (`G=32`, `G=128`), keeping the general fallback for arbitrary group sizes.
3. **Batched Multi-Layer Dispatch (72 Launches -> 2 Launches):** Pass device pointer tables (`K_ptrs[L]`, `V_ptrs[L]`, `offsets[L]`) and index `layer = tl.program_id(1)` across a 2D grid `(blocks_per_tensor, num_layers)`, collapsing 36 K + 36 V Python launches into **2 total kernel launches** per cache!

**Projected 16K Sequential Target (pre-streaming):**
- **INT4:** `43.62 ms` -> **~22–25 ms** (~16.3 ms RDMA + ~4–5 ms encode/decode + ~2 ms control) — **~3.2× faster than fused BF16 (79.8 ms)** and **~6× faster than original PyTorch INT4 (144.5 ms)**.
- **BF16 (fair competitive baseline with arena + v2):** `79.76 ms` -> **~58–62 ms**.

---

## 3. Bundle 1 (1× H200, ~1.5 GPU-Hours): Triton v2 Verification & Ceiling-Breaking Quality Stress Suite

**Why bundled on 1 GPU:** Zero multi-node waste; validates both `triton_packed_v2` correctness/speed and breaks the 100% accuracy ceiling of the original 3 NIAH tasks in one job.

### 3.1 `triton_packed_v2` Correctness & Microbenchmark Gate
- Run the full **61-test H200 codec suite** (`test_fused.py`, extended to verify `triton_packed_v2 == triton_packed_v1 == pytorch_packed_v1` byte-for-byte, including unaligned views, uneven groups, rounding midpoints, and invalid inputs).
- Run the **27 actual-model Qwen3-4B cache integrity & timing microbenchmark** across 4K/8K/16K (confirming zero JIT misses during timed regions and measuring encode+decode speedup over `triton_packed_v1`).

### 3.2 Ceiling-Breaking Quality & Sensitivity Suite (Improving Progress Report ¶19)
Because all 7 conditions hit 100% on `niah_single_2`, `niah_multikey_1`, and `niah_multiquery` (leaving the 2 pp non-inferiority bound statistically inconclusive at `−5.72` pp), run a compact single-GPU quality stress suite using bit-identical `local_roundtrip`:
1. **Harder Pinned RULER Tasks** (`third_party/RULER`, 50–100 prompts/cell at 8K & 16K):
   - `niah_multivalue`, `vt` (variable tracking), `cwe` (common word extraction), `fwe` (frequent word extraction), and `qa_1`/`qa_2` (SQuAD/HotpotQA).
2. **Extended Context Lengths (32K & 64K):**
   - Evaluate retrieval quality on `niah_multikey_1`, `niah_multiquery`, and `vt` at **32K** (BF16 KV = 4.57 GiB, INT4 = 1.43 GiB) and **64K** (BF16 KV = 9.14 GiB, INT4 = 2.86 GiB).
3. **Continuous Quality Signals & First-Token Sensitivity:**
   - Run `python -m bonsai_bench.ppl` on `Qwen3-4B-Instruct-2507` (WikiText-2 & C4, 4K–16K) to report continuous NLL/PPL deltas and KL-divergence.
   - Add a **receiver-selected first-token** evaluation (re-evaluating the final prompt token over the quantized prefix KV so quantization *can* affect token 1 — directly closing the protocol boundary noted in [PAPER_FUSED_DRAFT.md](PAPER_FUSED_DRAFT.md)).
4. **Per-Layer Sensitivity & `mixed_int8_int4` (`PrecisionMap`):**
   - Run `ppl.py --layer-sensitivity int4` across all 36 layers of `Qwen3-4B` to rank sensitive layers (typically early/late layers) and evaluate a protected `mixed_int8_int4` preset (~36% of BF16 bytes) on any hard task or 32K/64K cell where pure INT4 drops >1 pp.

---

## 4. Bundle 2 (2×1 H200 + 1× H200, ~3.5 GPU-Hours): Full 900-Prompt Fused Evaluation & Causal Ablation

**Accomplishes Progress Report ¶19** while conserving compute by running the 900-prompt matrix **once** on the finalized byte-compatible fused stack (`runs/fused-final-YYYYMMDD`):

### 4.1 3-Block Paired Causal Ablation (~0.7 GPU-Hours, 2 nodes × 1 H200)
Using the frozen 9-prompt pilot manifest across 3 fresh randomized process blocks, isolate every optimization's causal contribution (closing the attribution gap in [PAPER_FUSED_DRAFT.md](PAPER_FUSED_DRAFT.md)):
1. `pytorch_packed_v1` (original reference)
2. `pytorch_packed_v1 + direct_layer_adoption` (isolates `DynamicCache.update` copy elimination)
3. `triton_packed_v1` (progress-report v2 baseline, per-request MR)
4. `triton_packed_v1 + persistent_arena` (isolates `ibv_reg_mr` elimination)
5. `triton_packed_v2 + persistent_arena` (isolates batched + vectorized kernels)
6. `triton_packed_v2 + persistent_arena + consume_cache` (full end-to-end TTFDT impact)

### 4.2 Full 900-Prompt Frozen Campaign (~2.8 GPU-Hours Split Execution)
- **Split to avoid idle receiver GPU:**
  - **2-Node RDMA Array (`transfer:bf16`, `transfer:int8`, `transfer:int4`, `text_refill:bf16`):** 900 unique prompts × 4 remote conditions = 3,600 remote rows (2,700 native RDMA transfers + 900 text refills), with granular `phase_timings` and `--warmup-samples 3` (~2.0 GPU-hours across all 9 array cells!).
  - **1-Node Local Array (`local_bf16`, `local_roundtrip:int8`, `local_roundtrip:int4`):** 900 unique prompts × 3 local conditions = 2,700 local rows on 1 H200 (~0.8 GPU-hours!), merged with provenance verification into the complete 6,300-row campaign!
- **Acceptance Gate (`finalize_campaign.py --compare-baseline runs/final-20261107`):**
  - 6,300/6,300 successful predictions, 0 failures, 3,600/3,600 exact local/remote token-ID matches.
  - **6,300/6,300 exact cross-campaign token-ID parity** against the original PyTorch reference study (`runs/final-20261107`), establishing population-level 900-prompt latency, phase breakdown, and memory distributions!

---

## 5. Bundle 3 (2×1 H200, ~2.0 GPU-Hours): Two-Tier Overlapped Streaming Evaluation

**Accomplishes & elevates Progress Report ¶21** (*"transferring completed portions of the cache while later portions are still being written... evaluate whether the improvement justifies the additional buffering and synchronization complexity"*).

```mermaid
flowchart TD
    subgraph T3A["Tier 3A: Post-Prefill 3-Stage Chunk Pipeline (KV-Store / Prefix-Hit Mode)"]
        A1["Prefill All 36 Layers (~575 ms)"] --> A2["Chunk 0: Encode -> Async RDMA -> Decode"]
        A2 -. "overlapped in 2-3 slot ring" .-> A3["Chunk 1..G-1 + Trailer -> Ready ACK"]
    end

    subgraph T3B["Tier 3B: Prefill-Overlapped Layer Streaming (StreamingDynamicCache)"]
        B0["Parallel Slot Lease\n(before Layer 0)"] -. "SlotGrant" .-> B2
        B1["Compute Stream:\nPrefill Layer 0 -> Layer 1 -> ... -> Layer 35 + LM Head"]
        B2["Transfer Stream (low prio):\nEncode Group c -> Async RDMA Write + Imm(c)"]
        B3["Receiver Decode Stream:\nWait Imm(c) -> Decode Group c -> DynamicLayer"]
        B1 -- "CUDA Event per Layer Group" --> B2
        B2 -- "RDMA WRITE + Imm" --> B3
    end
```

### 5.1 Implementation (`bench/bonsai_bench/streaming.py`)
- **Tier 3A — Post-Prefill 3-Stage Chunk Pipeline:** Partition the 36 layers into `G` layer groups (`layers_per_chunk ∈ {1, 2, 4, 6, 9, 12, 18, 36}`) using a fixed-size **pre-registered ring buffer** (depth `D = 2` or `3`, constant ~64–128 MiB extra VRAM regardless of 16K/32K/64K context!). Sender encodes group `c` on `encode_stream` -> async `write_slice(..., imm = base_tag + c)` -> receiver wakes on `wait_imm(base_tag + c)` and decodes group `c` on `decode_stream` while group `c+1` is in transit.
- **Tier 3B — Prefill-Overlapped Layer Streaming (`StreamingDynamicCache`):**
  - Subclass Hugging Face's `DynamicCache` — **zero modifications to `transformers` model code**.
  - Fire `LeaseSlot` over TCP in parallel with layer 0 prefill (exact per-layer wire sizes are deterministic from `(input_len, precision)` before prefill starts).
  - Inside `StreamingDynamicCache.update(k, v, layer_idx)`: on the final layer of each group `c`, record a CUDA event on the compute stream and enqueue `(c, k_list, v_list, evt)` to a background transfer worker that encodes on a low-priority `transfer_stream` into the pre-registered ring and submits `write_slice(..., imm = base_tag + c)` while prefill immediately advances to layer `l+1`!
  - After layer 35 + LM head finishes, send the final group + 256-byte trailer (`first_token`). Because 16K prefill takes ~575 ms (~16 ms/layer) while 1 INT4 layer takes only ~0.7 ms (encode + RDMA + decode), **~95–97% of the handoff hides completely behind prefill**, dropping exposed post-prefill handoff latency from **~24–43 ms down to ~2–4 ms**!

### 5.2 Bundled 1-Session Evaluation Matrix (~2.0 GPU-Hours on 2×1 H200)
Run all four streaming evaluations back-to-back in a single loaded 2-node job (`runs/streaming-YYYYMMDD`):
1. **Parity & Safety Gate:** Verify 100% exact token-ID match (`Tier 3A == Tier 3B == Sequential`) + fault-injection test for mid-prefill abort & slot quarantine.
2. **Chunk Granularity Sweep:** `layers_per_chunk ∈ {1, 2, 4, 6, 9, 12, 18, 36}` at 4K, 8K, 16K, and 32K (measuring exposed handoff, **prefill compute dilation**, **net total TTFDT = Prefill + Exposed Handoff + First Decode**, and peak extra VRAM).
3. **Bandwidth-Constrained Crossover Sweep:** Using `bonsai-dataplane`'s token-bucket `Throttle` at `{400, 100, 50, 25} Gb/s` across `{4K, 8K, 16K, 32K}`.
   - *Key hypothesis tested:* At 25–50 Gb/s (or under 8× cluster NIC contention), BF16 transfer (~400–800 ms) overflows prefill and stalls decode, whereas INT4 (~125–250 ms) remains **100% hidden behind prefill**!
4. **Honest Complexity vs. Benefit Audit:** Report added LoC, synchronization primitives (CUDA events, ring semaphores, immediate tags), prefill dilation percentage, and exact regimes where streaming beats sequential enough to justify its operational complexity.

---

## 6. Bundle 4 (2×4 H200 = 8 GPUs, + Optional 2×8 H200 = 16 GPUs Hero Run, ~4.5–6.5 GPU-Hours): Multi-GPU Scaling & Hierarchical Subagent Swarms

**Accomplishes & elevates Progress Report ¶21** (*"how well this scales beyond two GPUs and whether supporting subagent swarms that share the same context would be feasible"*), leveraging `hpc-high`'s **8× H200 per node (NVLink + 400 Gb/s IB)** architecture to achieve maximum technical impact per GPU-hour!

```mermaid
flowchart TD
    subgraph N0["Node 0 (4 or 8 x H200, 900 GB/s NVLink)"]
        P0["GPU 0: Prefill + Encode ONCE\n(INT4: 714 MiB)"]
        N0D1["GPU 1: Subagent 1\n(NVLink <1 ms -> Decode + Suffix 1)"]
        N0D2["GPU 2: Subagent 2\n(NVLink <1 ms -> Decode + Suffix 2)"]
        N0D3["GPU 3: Subagent 3\n(NVLink <1 ms -> Decode + Suffix 3)"]
        P0 == "NVLink (quantized)" ==> N0D1
        P0 == "NVLink (quantized)" ==> N0D2
        P0 == "NVLink (quantized)" ==> N0D3
    end

    subgraph N1["Node 1 (4 or 8 x H200, 900 GB/s NVLink)"]
        N1R0["GPU 0: Node-1 Relay + Subagent 4\n(Decode + Forward INT4 over NVLink)"]
        N1D1["GPU 1: Subagent 5\n(NVLink <1 ms -> Decode + Suffix 5)"]
        N1D2["GPU 2: Subagent 6\n(NVLink <1 ms -> Decode + Suffix 6)"]
        N1D3["GPU 3: Subagent 7\n(NVLink <1 ms -> Decode + Suffix 7)"]
        N1R0 == "NVLink (quantized)" ==> N1D1
        N1R0 == "NVLink (quantized)" ==> N1D2
        N1R0 == "NVLink (quantized)" ==> N1D3
    end

    P0 -- "1x Inter-Node GPUDirect RDMA\n(714 MiB INT4: ~16.5 ms)" --> N1R0
```

### 6.1 Shared-Context Subagent Swarm Design (`bench/bonsai_bench/swarm.py`)
1. **True Divergent-Suffix Continuation (`continue_with_suffix` in `continuation.py`):**
   - Prefill GPU processes one shared long context (8K, 16K, or 32K document/haystack) once.
   - Each of the `K` subagent GPUs receives the shared KV cache, appends its own distinct 64–512 token role/question suffix (incremental prefill attending over the reconstructed cache), and decodes independently in parallel.
   - **Swarm RULER Benchmark:** Pack `K` distinct needles/queries into a shared 16K/32K haystack and assign each subagent a distinct target query, verifying **exact output-token parity** against local `prefill(shared_prefix + suffix_i)` for every subagent!
2. **Four Swarm Fan-Out Strategies Compared Inside ONE 2-Node × 4-H200 (8-GPU) Allocation:**
   By toggling intra-node NVLink vs. RDMA-only paths on the exact same 8-GPU allocation (zero extra model loads!), we directly benchmark `K ∈ {1, 2, 4, 7}` across:
   - **Baseline A — Independent Subagent Prefill:** Every subagent prefills the full 16K prefix + its suffix (`(K+1) × 575 ms` total GPU compute).
   - **Strategy B — Encode-Once Flat RDMA Star (`BF16` vs `INT8` vs `INT4`):** GPU 0 encodes once and RDMA-writes sequentially/concurrently to all `K` peers (demonstrating single-NIC `O(K)` saturation: `7 × 2.28 GiB = 16 GiB ≈ 350 ms` for BF16 vs. `~110 ms` for INT4).
   - **Strategy C — Quantized Pure-RDMA Binomial-Tree / Chunk-Pipelined Chain:** Decode peers forward the **still-compressed INT4 frame** over RDMA in `O(log2(K+1))` hops (or `O(1 + K/G)` chunk-pipelined chain) while concurrently decoding locally (`~55–65 ms` for `K=7`).
   - **Strategy D (Flagship Multi-GPU-Per-Node Innovation) — Hierarchical Inter-Node RDMA + Intra-Node NVLink Quantized Broadcast:**
     - Node 0 GPU 0 encodes INT4 **once** (`~4 ms`), pushes **1× RDMA write** to Node 1 GPU 0 (`~16.5 ms`) *concurrently* with intra-node NVLink broadcast to Node 0 GPUs `1..3` (`<1 ms` over 900 GB/s NVLink via `torch.cuda.comm` / IPC / NCCL!).
     - Node 1 GPU 0 immediately relays the compact INT4 frame over Node 1's NVLink (`<1 ms`) to Node 1 GPUs `1..3` while all 8 GPUs decode in parallel (`~4 ms`)!
     - **Projected Result (`K=7` on 8× H200, or optional `K=15` on 2×8 = 16× H200 hero run!):** **~25–30 ms total swarm readiness** across 8–16 GPUs — **~12× faster than BF16 star fan-out**, **~4× faster than pure-RDMA INT4 star**, and **>15× fewer cluster GPU-seconds than independent prefill**, while keeping inter-node IB traffic **68.7% lower** than hierarchical BF16!
   - **Optional Streaming + Swarm Combo:** Overlap layer-by-layer prefill streaming (Phase 3B) directly into the hierarchical swarm so all `K=7` (or `15`) subagents finish receiving the 16K context **within ~5 ms of Node 0 finishing prefill**!

### 6.2 `M`-to-`N` Disaggregated Serving & Adaptive Precision (Same 2×4 H200 Session!)
Immediately after the swarm sweep (reusing the same loaded 8 H200 workers in the same Slurm job!):
1. **Multi-Worker Disaggregated Topologies via `bonsai-ctl` (`crates/bonsai-control`):**
   - Sweep `1P-1D`, `2P-2D`, `4P-4D` (4 cross-node NIC pairs simultaneously!), and asymmetric `2P-6D` under closed-loop & Poisson concurrent arrivals (mixed 4K / 8K / 16K prompts).
   - Measure aggregate throughput (req/s, tokens/s), p50/p95/p99 TTFDT, and real multi-flow fabric contention.
2. **Calibrate & Validate `AdaptivePrecisionPolicy` (`crates/bonsai-control/src/policy.rs`):**
   - Fit the `CostModel` to Phases 1–3 empirical timings (`R²`/MAPE check).
   - Verify automatic switching: `BF16`/`INT8` for short/idle requests -> `INT4`/`Mixed` for long prompts, congested links, and `K ≥ 2` swarm fan-outs; compare Adaptive against static configs on the **Quality–Latency–Throughput Pareto frontier**.

---

## 7. Phase 5 (CPU / Login): Artifact Sealing, Figures & Paper v3 Integration

1. **Strict Artifact Isolation:** Never overwrite `runs/final-20261107`, `results/analysis-final`, or `runs/fused-20261108`. Seal every new run via `freeze_run.py` + SHA256 artifact manifests:
   - `runs/stress-quality-YYYYMMDD` (Bundle 1)
   - `runs/fused-final-YYYYMMDD` (Bundle 2)
   - `runs/streaming-YYYYMMDD` (Bundle 3)
   - `runs/swarm-scale-YYYYMMDD` (Bundle 4)
2. **Six Publication-Grade PNG Figures & `docs/PAPER_V3_DRAFT.md`:**
   - **Fig 1:** Full 900-prompt latency & memory distributions (`PyTorch ref` vs `Triton v1` vs `Triton v2 + Arena`) with stacked single-host phase breakdown.
   - **Fig 2:** End-to-end latency waterfall at 16K (`144.5 ms -> 43.6 ms -> ~23 ms -> ~3 ms exposed with prefill overlap`).
   - **Fig 3:** Ceiling-breaking quality suite (Hard RULER tasks, 32K/64K, PPL, receiver-first-token, and `mixed_int8_int4` recovery).
   - **Fig 4:** Streaming latency, prefill dilation, and VRAM vs. `layers_per_chunk` + bandwidth crossover heatmap (`25..400 Gb/s` × `4K..32K`).
   - **Fig 5:** Multi-GPU Subagent Swarm scaling (`K = 1, 2, 4, 7 [, 15]`): Independent Prefill vs. BF16 Star vs. INT4 Star vs. INT4 RDMA Tree vs. **INT4 Hierarchical RDMA+NVLink** (makespan, per-subagent TTFDT, GPU-seconds saved).
   - **Fig 6:** `M`-to-`N` disaggregated serving throughput & p99 TTFDT under contention + `AdaptivePrecisionPolicy` Pareto frontier.

---

## 8. Consolidated Compute-Conserving Slurm Budget

| Bundle | Slurm Shape (`hpc-high`) | Wall Time | GPU-Hours | What It Completes |
| --- | --- | ---: | ---: | --- |
| **Phase A** | Login node (CPU) | — | **0.0** | Rust `bonsai-py` slice/async API, arena manager, `triton_packed_v2`, phase timers, `StreamingDynamicCache`, swarm & suffix code |
| **Bundle 1** | 1 node × 1 H200 | ~90 min | **~1.5** | 61+ Triton v2 GPU tests, 27-cache benchmark, hard RULER tasks, 32K/64K eval, PPL + layer sensitivity + `mixed_int8_int4` |
| **Bundle 2** | 2×1 H200 (transfer array + 3 ablation blocks) + 1×1 H200 (local array) | ~60 min (array) | **~3.5** | Full 900-prompt fused campaign (6,300 predictions, exact parity vs `final-20261107`) + 6-way causal ablation |
| **Bundle 3** | 2 nodes × 1 H200 (1 bundled job) | ~60 min | **~2.0** | Tier 3A chunk pipeline + Tier 3B prefill-overlapped streaming + chunk granularity & `25..400 Gb/s` crossover sweeps |
| **Bundle 4** | 2 nodes × 4 H200s = 8 GPUs (1 bundled job) | ~35 min | **~4.7** | `K=1,2,4,7` subagent swarms (4 strategies incl. Hierarchical RDMA+NVLink) + `2P-6D`/`4P-4D` serving + Adaptive policy |
| **Bundle 4b** *(optional hero)* | 2 nodes × 8 H200s = 16 GPUs | ~10 min | **~2.7** | 16-GPU (`1P -> 15D`) hierarchical RDMA+NVLink subagent swarm hero demonstration |
| **Total** | | | **~11.7 GPU-hrs** *(14.4 w/ 16-GPU hero)* | **>70% compute reduction** vs. unbundled runs while achieving every goal + multi-GPU NVLink/RDMA swarm scaling |

---

## 9. Risk Register & Early-Stop Guardrails

- **Pre-flight before every multi-GPU job:** Every bundle runs a 30-second smoke gate (1 prompt, verify exact token parity & zero `ibv_reg_mr` errors) before launching the full sweep — preventing wasted GPU-hours on misconfigured runs.
- **Resumable JSONL checkpoints:** Every runner supports `--resume` with provenance fingerprint checks; if a Slurm wall limit hits, zero completed rows are lost.
- **Prefill contention guardrail (Phase 3B):** If `transfer_stream` dilates prefill compute by more than the handoff savings at `layers_per_chunk=1`, sweep coarser bursts (`4–9` layers) and report the exact crossover honestly.
- **NVLink / P2P availability check (Bundle 4):** Verify `torch.cuda.can_device_access_peer(i, j)` and `nvidia-smi topo -m` at startup of Bundle 4; if cross-GPU P2P requires NCCL/IPC handles across separate worker processes, use `torch.distributed` NCCL process group per node for intra-node broadcast and `fabric-lib` exclusively for inter-node RDMA!
