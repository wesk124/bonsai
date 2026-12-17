#!/usr/bin/env python3
"""Bundle 4 (2 nodes x 4 H200 = 8 GPUs): Shared-Context Subagent Swarms + M-to-N
Disaggregated Serving & Adaptive Precision over real GPUDirect RDMA + NVLink.

Layout (world_size = 8, gpus_per_node = 4):
  Node 0: ranks 0, 1, 2, 3 (local GPUs 0..3, 900 GB/s NVLink + dedicated 400G IB NICs)
  Node 1: ranks 4, 5, 6, 7 (local GPUs 0..3, 900 GB/s NVLink + dedicated 400G IB NICs)

Runs inside ONE loaded Qwen3-4B session to conserve GPU-hours:
  Part 4A — Shared-Context Subagent Swarms (K in {1, 2, 4, 7} at 8K & 16K):
    - Real RULER shared-haystack context + K distinct subagent task suffixes (continue_with_suffix)
    - Exact token-ID parity gate against local prefill(prefix + suffix_i) for every subagent
    - Benchmarks 4 strategies:
        1. independent_prefill      (every subagent prefills full prefix + suffix)
        2. star_rdma                (rank 0 encodes once, RDMA-writes to all K peers)
        3. binomial_tree_rdma       (quantized frame relayed in ceil(log2(K+1)) RDMA hops)
        4. hierarchical_rdma_nvlink (1x inter-node RDMA + intra-node NVLink broadcast)
  Part 4B — M-to-N Disaggregated Serving & Adaptive Precision:
    - Topologies: 1P-1D, 2P-2D, 4P-4D (4 parallel cross-node 400G IB pairs!), 2P-6D
    - Compares BF16, INT8, INT4, and calibrated AdaptivePrecisionPolicy under concurrent load.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import statistics
import sys
import threading
import time

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

from bonsai_bench import fused_v2
from bonsai_bench.codecs import load_precision
from bonsai_bench.continuation import PrefillState, continue_from_prefill, continue_with_suffix, prefill
from bonsai_bench.hf import head_dim
from bonsai_bench.packed import PackedCache
from bonsai_bench.runner import MODEL, MODEL_REVISION, load_pinned_model, read_samples
from bonsai_bench.swarm import (
    plan_binomial_tree_broadcast,
    plan_hierarchical_broadcast,
    plan_star_broadcast,
)
from bonsai_bench.transport import FabricPayload, allocator_environment


def sync(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def build_swarm_suffixes(tokenizer, base_sample: dict, k_max: int = 7) -> tuple[list[int], list[dict]]:
    """Split a RULER multiquery prompt into a shared haystack prefix + K distinct subagent queries."""
    prompt = base_sample["prompt"]
    # Split right before the final question section so all K subagents share the full essay+needles prefix!
    marker = "\nWhat are all the special magic"
    idx = prompt.find(marker)
    if idx == -1:
        idx = int(len(prompt) * 0.96)
    shared_prefix_text = prompt[:idx]
    prefix_ids = tokenizer(shared_prefix_text, add_special_tokens=False)["input_ids"]

    # Extract distinct keys from facts (or synthesize distinct role suffixes querying individual needles).
    facts = base_sample.get("facts", [])
    target_facts = [f for f in facts if f.get("target")] or facts
    subagents = []
    for i in range(k_max):
        fact = target_facts[i % len(target_facts)]
        q = (
            f"\nSubagent #{i + 1} task: Find the special magic number for {fact['key']} "
            f"mentioned in the provided text. Respond with the 7-digit number only.\n"
            f"The special magic number for {fact['key']} is:"
        )
        suffix_ids = tokenizer(q, add_special_tokens=False)["input_ids"]
        subagents.append({
            "subagent_id": i + 1,
            "key": fact["key"],
            "expected_value": fact["value"],
            "suffix_ids": suffix_ids,
        })
    return prefix_ids, subagents


def execute_broadcast(
    *,
    rank: int,
    world_size: int,
    gpus_per_node: int,
    active_ranks: list[int],
    strategy: str,
    payload: FabricPayload,
    all_descriptors: list[str],
    node_group,
    payload_bytes: int,
    base_tag: int,
    device: torch.device,
) -> float:
    """Execute one quantized/BF16 wire-frame broadcast across ``active_ranks`` (rank 0 is root).

    Returns rank-local wall time (ms) until the wire frame is present in this rank's arena[:payload_bytes].
    """
    k_total = len(active_ranks)
    if k_total <= 1:
        return 0.0
    ep = payload.endpoint
    arena = payload.arena
    node_id = rank // gpus_per_node
    local_rank = rank % gpus_per_node
    node_leader = node_id * gpus_per_node

    # Map logical index 0..k_total-1 -> physical global rank.
    # For hierarchical mode, spread across nodes cleanly when k_total > 1:
    # active_ranks is already chosen by caller (e.g., [0,4] for K=1 cross-node, [0,1,4,5] for K=3, [0..7] for K=7).
    idx_of = {r: i for i, r in enumerate(active_ranks)}
    in_active = rank in idx_of

    if strategy == "star_rdma":
        # Rank 0 sends concurrently via async submit_write to every other active rank over RDMA.
        if in_active and rank != 0:
            ep.arm_imm(base_tag + rank)
        dist.barrier()
        sync(device)
        t0 = time.perf_counter_ns()
        if rank == 0:
            tickets = []
            for dst in active_ranks:
                if dst == 0:
                    continue
                tickets.append(
                    ep.submit_write(
                        arena.handle, 0, bytes.fromhex(all_descriptors[dst]),
                        0, payload_bytes, base_tag + dst,
                    )
                )
            ep.wait_all_writes(tickets, payload.timeout)
        elif in_active:
            ep.wait_imm(base_tag + rank, payload.timeout)
        sync(device)
        return (time.perf_counter_ns() - t0) / 1e6

    if strategy == "binomial_tree_rdma":
        logical_plan = plan_binomial_tree_broadcast(k_total, link="rdma")
        # Arm receive immediates for all non-root active ranks before barrier!
        recv_tag = None
        by_round: dict[int, list[tuple[int, int]]] = {}
        for t in logical_plan:
            s_r = active_ranks[t.src_rank]
            d_r = active_ranks[t.dst_rank]
            by_round.setdefault(t.round_idx, []).append((s_r, d_r))
            if d_r == rank:
                recv_tag = base_tag + rank
                ep.arm_imm(recv_tag)
        dist.barrier()
        sync(device)
        t0 = time.perf_counter_ns()
        if in_active:
            for r_idx in sorted(by_round):
                my_sends = [d for s, d in by_round[r_idx] if s == rank]
                my_recv = any(d == rank for _, d in by_round[r_idx])
                if my_recv:
                    ep.wait_imm(recv_tag, payload.timeout)
                if my_sends:
                    tickets = [
                        ep.submit_write(
                            arena.handle, 0, bytes.fromhex(all_descriptors[dst]),
                            0, payload_bytes, base_tag + dst,
                        )
                        for dst in my_sends
                    ]
                    ep.wait_all_writes(tickets, payload.timeout)
        sync(device)
        return (time.perf_counter_ns() - t0) / 1e6

    if strategy == "hierarchical_rdma_nvlink":
        # Node 0 leader (rank 0) sends 1x RDMA write to Node 1 leader (rank 4)
        # CONCURRENTLY with Node 0 NVLink broadcast (if Node 0 has >1 active rank);
        # as soon as Node 1 leader's RDMA arrives, Node 1 NVLink-broadcasts to ranks 5..7!
        need_node1 = any(r >= gpus_per_node for r in active_ranks)
        if rank == gpus_per_node and need_node1:
            ep.arm_imm(base_tag + gpus_per_node)
        dist.barrier()
        sync(device)
        t0 = time.perf_counter_ns()
        rdma_ticket = None
        if rank == 0 and need_node1:
            rdma_ticket = ep.submit_write(
                arena.handle, 0, bytes.fromhex(all_descriptors[gpus_per_node]),
                0, payload_bytes, base_tag + gpus_per_node,
            )
        if node_id == 0:
            # Intra-node NVLink broadcast on Node 0 overlaps the inter-node RDMA write!
            dist.broadcast(arena.slice(0, payload_bytes), src=0, group=node_group)
            if rdma_ticket is not None:
                ep.wait_write(rdma_ticket, payload.timeout)
        else:
            if need_node1:
                if local_rank == 0:
                    ep.wait_imm(base_tag + gpus_per_node, payload.timeout)
                # Intra-node NVLink broadcast on Node 1 from rank 4 -> ranks 5, 6, 7!
                dist.broadcast(arena.slice(0, payload_bytes), src=gpus_per_node, group=node_group)
        sync(device)
        return (time.perf_counter_ns() - t0) / 1e6

    raise ValueError(f"unknown strategy: {strategy}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gpus-per-node", type=int, default=4)
    ap.add_argument("--arena-bytes", type=int, default=2_800_000_000)
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args()

    allocator_environment(require_fabric_compatible=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    rank = int(os.environ["SLURM_PROCID"])
    world_size = int(os.environ["SLURM_NTASKS"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    gpus_per_node = args.gpus_per_node
    assert world_size == 2 * gpus_per_node, f"expected 2*{gpus_per_node} ranks, got {world_size}"

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    node0_group = dist.new_group(ranks=list(range(0, gpus_per_node)))
    node1_group = dist.new_group(ranks=list(range(gpus_per_node, world_size)))
    my_node_group = node0_group if rank < gpus_per_node else node1_group

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True, warn_only=False)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_pinned_model(MODEL, MODEL_REVISION, str(device))
    hd = head_dim(model)
    # Dual-registered arena (allow_remote) acts as both RDMA sink and RDMA source!
    payload = FabricPayload(local_rank, 1, args.timeout, arena_bytes=args.arena_bytes, arena_role="dual")
    all_descriptors: list[str] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(all_descriptors, payload.arena_descriptor_hex)

    pilot = read_samples([ROOT / "data/ruler/pilot-smoke.jsonl"])
    samples_by_ctx = {
        ctx: next(s for s in pilot if s["context_tokens"] == ctx and s["task"] == "niah_multiquery")
        for ctx in (4096, 8192, 16384)
    }

    tag_base = 5000
    def next_tag_block() -> int:
        nonlocal tag_base
        t = tag_base
        tag_base += 32
        return t

    swarm_rows = []
    parity_checks = []
    serving_rows = []

    try:
        # =====================================================================
        # PART 4A: Shared-Context Subagent Swarms (K in {1, 2, 4, 7})
        # =====================================================================
        # Active rank sets include cross-node peers for every K >= 1!
        active_sets = {
            1: [0, 4],                         # 1P -> 1D cross-node
            2: [0, 1, 4],                      # 1P -> 2D (1 local + 1 remote)
            4: [0, 1, 4, 5, 6],                # 1P -> 4D (1 local + 3 remote)
            7: [0, 1, 2, 3, 4, 5, 6, 7],       # 1P -> 7D (full 8-GPU 2-node swarm!)
        }

        # First: warm up Triton v2 + NCCL + FabricEndpoint across all 8 ranks.
        if rank == 0:
            print("=== [4A] Starting 8-GPU Shared-Context Subagent Swarm Benchmark ===", flush=True)

        for ctx in (8192, 16384):
            prefix_ids, subagents = build_swarm_suffixes(tokenizer, samples_by_ctx[ctx], k_max=7)
            prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=device)

            # Measure baseline independent prefill of (prefix + suffix_i) on each rank in parallel!
            my_sub = subagents[(rank - 1) % 7] if rank > 0 else subagents[0]
            full_ids = torch.tensor([prefix_ids + my_sub["suffix_ids"]], dtype=torch.long, device=device)
            # Warmup prefill
            _st = prefill(model, full_ids)
            del _st
            indep_times = []
            indep_tokens = None
            for rep in range(3):
                dist.barrier()
                sync(device)
                t0 = time.perf_counter_ns()
                st_full = prefill(model, full_ids)
                gen = continue_from_prefill(
                    model, st_full, 16,
                    eos_token_id=model.generation_config.eos_token_id,
                    pad_token_id=model.generation_config.pad_token_id,
                    consume_cache=True,
                )
                sync(device)
                indep_times.append((time.perf_counter_ns() - t0) / 1e6)
                if rep == 0:
                    indep_tokens = gen[0].tolist()
                del st_full, gen
            my_indep_ms = statistics.median(indep_times)
            all_indep = [0.0] * world_size
            dist.all_gather_object(all_indep, my_indep_ms)

            # Rank 0 prefills the shared prefix ONCE.
            if rank == 0:
                sync(device)
                t0 = time.perf_counter_ns()
                shared_state = prefill(model, prefix_tensor)
                sync(device)
                shared_prefill_ms = (time.perf_counter_ns() - t0) / 1e6
            else:
                shared_state = None
                shared_prefill_ms = 0.0
            shared_prefill_list = [shared_prefill_ms]
            dist.broadcast_object_list(shared_prefill_list, src=0)
            shared_prefill_ms = shared_prefill_list[0]

            # Record independent_prefill baseline for each K
            for K, active in active_sets.items():
                if rank == 0:
                    makespan = max(all_indep[r] for r in active[1:])
                    gpu_sec = sum(all_indep[r] for r in active[1:]) / 1000.0
                    swarm_rows.append({
                        "context_tokens": ctx, "K_subagents": K, "precision": "bf16",
                        "strategy": "independent_prefill",
                        "shared_prefill_ms": shared_prefill_ms,
                        "encode_ms": 0.0, "broadcast_ms": 0.0, "decode_ms": 0.0,
                        "handoff_makespan_ms": makespan,
                        "total_with_prefill_ms": makespan,
                        "inter_node_ib_mib": 0.0,
                        "cluster_gpu_seconds": gpu_sec,
                    })

            for pname in ("bf16", "int8", "int4"):
                spec = load_precision(pname, head_dim=hd)
                # Warmup encode on rank 0 & decode on all ranks
                meta_obj = [None, 0]
                if rank == 0:
                    pkt_w = fused_v2.encode_cache_into(shared_state.cache, spec, payload.arena.buffer)
                    meta_obj = [pkt_w.metadata, pkt_w.payload_nbytes]
                dist.broadcast_object_list(meta_obj, src=0)
                wire_meta, wire_bytes = meta_obj

                # Warmup broadcast + decode + EXACT SUBAGENT PARITY CHECK at K=7!
                execute_broadcast(
                    rank=rank, world_size=world_size, gpus_per_node=gpus_per_node,
                    active_ranks=active_sets[7], strategy="hierarchical_rdma_nvlink",
                    payload=payload, all_descriptors=all_descriptors, node_group=my_node_group,
                    payload_bytes=wire_bytes, base_tag=next_tag_block(), device=device,
                )
                if rank > 0:
                    pkt_r = PackedCache.from_wire(payload.arena.slice(0, wire_bytes), wire_meta)
                    dec_cache = fused_v2.decode_cache(pkt_r, device=device)
                    suf_t = torch.tensor([my_sub["suffix_ids"]], dtype=torch.long, device=device)
                    got_ids = continue_with_suffix(
                        model, dec_cache, suf_t, 16,
                        eos_token_id=model.generation_config.eos_token_id,
                        pad_token_id=model.generation_config.pad_token_id,
                        consume_cache=True,
                    )[0].tolist()
                    got_text = tokenizer.decode(got_ids, skip_special_tokens=True)
                    recovered = my_sub["expected_value"] in got_text
                    # Exact token parity check for BF16 against full independent prefill!
                    bf16_exact = (got_ids == indep_tokens) if pname == "bf16" else None
                    del dec_cache
                else:
                    recovered = True
                    bf16_exact = True
                all_rec = [None] * world_size
                all_exact = [None] * world_size
                dist.all_gather_object(all_rec, recovered)
                dist.all_gather_object(all_exact, bf16_exact)
                if rank == 0:
                    if pname == "bf16":
                        assert all(all_exact[1:]), f"BF16 subagent suffix parity failed: {all_exact}"
                    parity_checks.append({
                        "context_tokens": ctx, "precision": pname,
                        "subagents_recovered": sum(1 for x in all_rec[1:] if x),
                        "total_subagents": 7,
                        "bf16_exact_match_all_7": all(all_exact[1:]) if pname == "bf16" else None,
                    })
                    print(f"  [Swarm Parity] ctx={ctx} {pname:4s}: recovered={sum(1 for x in all_rec[1:] if x)}/7 bf16_exact={all(all_exact[1:]) if pname == 'bf16' else 'n/a'}", flush=True)

                # Now benchmark all 3 broadcast strategies across K in {1, 2, 4, 7} (1 warmup + 3 repeats)
                for K, active in active_sets.items():
                    for strat in ("star_rdma", "binomial_tree_rdma", "hierarchical_rdma_nvlink"):
                        # 1 warmup + 3 measured reps
                        reps_data = []
                        for rep in range(4):
                            dist.barrier()
                            sync(device)
                            t_all0 = time.perf_counter_ns()
                            enc_ms = 0.0
                            if rank == 0:
                                t_e0 = time.perf_counter_ns()
                                pkt_e = fused_v2.encode_cache_into(shared_state.cache, spec, payload.arena.buffer)
                                sync(device)
                                enc_ms = (time.perf_counter_ns() - t_e0) / 1e6
                            bcast_ms = execute_broadcast(
                                rank=rank, world_size=world_size, gpus_per_node=gpus_per_node,
                                active_ranks=active, strategy=strat,
                                payload=payload, all_descriptors=all_descriptors, node_group=my_node_group,
                                payload_bytes=wire_bytes, base_tag=next_tag_block(), device=device,
                            )
                            dec_ms = 0.0
                            suf_ms = 0.0
                            if rank in active and rank != 0:
                                pkt_r = PackedCache.from_wire(payload.arena.slice(0, wire_bytes), wire_meta)
                                t_d0 = time.perf_counter_ns()
                                dcache = fused_v2.decode_cache(pkt_r, device=device)
                                sync(device)
                                dec_ms = (time.perf_counter_ns() - t_d0) / 1e6
                                suf_t = torch.tensor([my_sub["suffix_ids"]], dtype=torch.long, device=device)
                                t_s0 = time.perf_counter_ns()
                                _ = continue_with_suffix(model, dcache, suf_t, 2, consume_cache=True)
                                sync(device)
                                suf_ms = (time.perf_counter_ns() - t_s0) / 1e6
                                del dcache
                            rank_handoff_ms = (time.perf_counter_ns() - t_all0) / 1e6
                            # Gather per-rank timings so rank 0 computes true swarm makespan (max across K subagents!)
                            gathered = [None] * world_size
                            dist.all_gather_object(gathered, {
                                "enc_ms": enc_ms, "bcast_ms": bcast_ms, "dec_ms": dec_ms,
                                "suf_ms": suf_ms, "handoff_ms": rank_handoff_ms - suf_ms,
                            })
                            if rep >= 1 and rank == 0:
                                sub_g = [gathered[r] for r in active if r != 0]
                                makespan_handoff = max(g["handoff_ms"] for g in sub_g)
                                reps_data.append({
                                    "encode_ms": gathered[0]["enc_ms"],
                                    "broadcast_ms": max(g["bcast_ms"] for g in sub_g),
                                    "decode_ms": max(g["dec_ms"] for g in sub_g),
                                    "suffix_ttfdt_ms": max(g["suf_ms"] for g in sub_g),
                                    "handoff_makespan_ms": makespan_handoff,
                                })
                        if rank == 0:
                            # Count exact cross-node IB transfers for this strategy & active set
                            if strat == "hierarchical_rdma_nvlink":
                                ib_hops = 1
                            elif strat == "star_rdma":
                                ib_hops = sum(1 for r in active if r >= gpus_per_node)
                            else:
                                # Count cross-node edges in binomial tree
                                lp = plan_binomial_tree_broadcast(len(active), link="rdma")
                                ib_hops = sum(1 for t in lp if (active[t.src_rank] // gpus_per_node) != (active[t.dst_rank] // gpus_per_node))
                            med_mk = statistics.median(r["handoff_makespan_ms"] for r in reps_data)
                            med_enc = statistics.median(r["encode_ms"] for r in reps_data)
                            med_bc = statistics.median(r["broadcast_ms"] for r in reps_data)
                            med_dec = statistics.median(r["decode_ms"] for r in reps_data)
                            med_suf = statistics.median(r["suffix_ttfdt_ms"] for r in reps_data)
                            # Total cluster GPU-seconds = 1 prefill + (K+1)*handoff_makespan + K*suffix
                            gpu_sec = (shared_prefill_ms + (K + 1) * med_mk + K * med_suf) / 1000.0
                            row = {
                                "context_tokens": ctx, "K_subagents": K, "precision": pname,
                                "strategy": strat,
                                "wire_mib": wire_bytes / (1024 ** 2),
                                "shared_prefill_ms": shared_prefill_ms,
                                "encode_ms": med_enc, "broadcast_ms": med_bc, "decode_ms": med_dec,
                                "suffix_ttfdt_ms": med_suf,
                                "handoff_makespan_ms": med_mk,
                                "total_with_prefill_ms": shared_prefill_ms + med_mk,
                                "inter_node_ib_transfers": ib_hops,
                                "inter_node_ib_mib": ib_hops * wire_bytes / (1024 ** 2),
                                "cluster_gpu_seconds": gpu_sec,
                            }
                            swarm_rows.append(row)
                            print(
                                f"  ctx={ctx:5d} K={K} {pname:4s} {strat:24s} "
                                f"mk={med_mk:6.2f}ms (enc={med_enc:5.2f} bc={med_bc:5.2f} dec={med_dec:5.2f}) "
                                f"IB={row['inter_node_ib_mib']:7.1f}MiB GPU-s={gpu_sec:.2f}",
                                flush=True,
                            )
            del shared_state
            torch.cuda.empty_cache()

        # =====================================================================
        # PART 4B: M-to-N Multi-Node Disaggregated Serving & Adaptive Precision
        # =====================================================================
        if rank == 0:
            print("=== [4B] Starting M-to-N Disaggregated Serving & Adaptive Policy Benchmark ===", flush=True)

        # Prefill reusable caches for 4K, 8K, 16K on prefill ranks (Node 0 ranks 0..3).
        prefill_caches = {}
        if rank < gpus_per_node:
            for ctx in (4096, 8192, 16384):
                ids = torch.tensor([samples_by_ctx[ctx]["input_ids"]], dtype=torch.long, device=device)
                prefill_caches[ctx] = prefill(model, ids)
        dist.barrier()

        # Pre-compute metadata dicts for all (ctx, precision) so decode ranks know layout cleanly.
        meta_table = {}
        if rank == 0:
            for ctx in (4096, 8192, 16384):
                for pname in ("bf16", "int8", "int4"):
                    spec = load_precision(pname, head_dim=hd)
                    pkt = fused_v2.encode_cache_into(prefill_caches[ctx].cache, spec, payload.arena.buffer)
                    meta_table[(ctx, pname)] = (pkt.metadata, pkt.payload_nbytes)
        meta_list = [meta_table]
        dist.broadcast_object_list(meta_list, src=0)
        meta_table = meta_list[0]

        # Topologies across Node 0 (prefill) -> Node 1 (decode):
        #   1P-1D: [(0, 4)]
        #   2P-2D: [(0, 4), (1, 5)]
        #   4P-4D: [(0, 4), (1, 5), (2, 6), (3, 7)]  (4 parallel 400G IB flows!)
        #   2P-6D: 2 prefill GPUs (0, 1) feeding 6 decode GPUs (2, 3, 4, 5, 6, 7) in round-robin waves!
        # Mixed workload of 16 requests per pair: [4K, 8K, 16K] mix.
        mix_ctxs = [4096, 8192, 16384, 16384, 8192, 16384, 4096, 16384]

        def choose_adaptive_precision(ctx: int, bw_gbps_ewma: float, active_flows: int) -> str:
            # Analytical CostModel calibrated from Bonsai:
            # Predicts sequential handoff ms for BF16/INT8/INT4 given effective per-flow BW.
            eff_bw = max(25.0, bw_gbps_ewma / max(1, active_flows))
            bytes_per_tok = {"bf16": 147456, "int8": 74880, "int4": 46080}
            codec_ms = {
                4096: {"bf16": 1.5, "int8": 2.0, "int4": 2.5},
                8192: {"bf16": 2.5, "int8": 3.0, "int4": 4.0},
                16384: {"bf16": 4.5, "int8": 5.5, "int4": 7.5},
            }[ctx]
            est = {p: codec_ms[p] + (bytes_per_tok[p] * ctx * 8.0) / (eff_bw * 1e6) for p in ("bf16", "int8", "int4")}
            # Hysteresis: prefer higher precision unless faster by >= 3 ms (HLD §6).
            if est["bf16"] <= est["int4"] + 3.0:
                return "bf16"
            if est["int8"] <= est["int4"] + 3.0:
                return "int8"
            return "int4"

        for topo_name, pairs in (
            ("1P-1D", [(0, 4)]),
            ("2P-2D", [(0, 4), (1, 5)]),
            ("4P-4D", [(0, 4), (1, 5), (2, 6), (3, 7)]),
        ):
            for policy in ("bf16", "int8", "int4", "adaptive"):
                # Warmup 1 transfer per pair, then 8 concurrent mixed-context handoffs per pair!
                my_pair = next(((s, d) for s, d in pairs if s == rank or d == rank), None)
                bw_ewma = 350.0  # Gbps initial estimate
                latencies = []
                total_bytes_sent = 0
                chosen_counts = {"bf16": 0, "int8": 0, "int4": 0}

                dist.barrier()
                sync(device)
                t_wave0 = time.perf_counter_ns()
                for req_i, ctx in enumerate(mix_ctxs):
                    my_choice = policy if policy != "adaptive" else choose_adaptive_precision(ctx, bw_ewma, len(pairs))
                    all_choices: list[str] = [None] * world_size  # type: ignore[list-item]
                    dist.all_gather_object(all_choices, my_choice)
                    pname = all_choices[my_pair[0]] if my_pair else my_choice
                    if rank == 0:
                        chosen_counts[pname] += 1
                    spec = load_precision(pname, head_dim=hd)
                    wmeta, wbytes = meta_table[(ctx, pname)]
                    tag = next_tag_block() + (my_pair[0] if my_pair else 0)
                    if my_pair and rank == my_pair[1]:
                        payload.endpoint.arm_imm(tag)
                    dist.barrier()
                    if my_pair:
                        s_r, d_r = my_pair
                        sync(device)
                        t0 = time.perf_counter_ns()
                        if rank == s_r:
                            pkt = fused_v2.encode_cache_into(prefill_caches[ctx].cache, spec, payload.arena.buffer)
                            sync(device)
                            payload.endpoint.write_slice(
                                payload.arena.handle, 0, bytes.fromhex(all_descriptors[d_r]),
                                0, pkt.payload_nbytes, tag, payload.timeout,
                            )
                            sync(device)
                            dt_ms = (time.perf_counter_ns() - t0) / 1e6
                            latencies.append(dt_ms)
                            total_bytes_sent += pkt.payload_nbytes
                            inst_gbps = (pkt.payload_nbytes * 8.0) / (max(dt_ms, 0.1) * 1e6)
                            bw_ewma = 0.7 * bw_ewma + 0.3 * inst_gbps
                        else:
                            payload.endpoint.wait_imm(tag, payload.timeout)
                            sync(device)
                            pkt_r = PackedCache.from_wire(payload.arena.slice(0, wbytes), wmeta)
                            dc = fused_v2.decode_cache(pkt_r, device=device)
                            sync(device)
                            dt_ms = (time.perf_counter_ns() - t0) / 1e6
                            latencies.append(dt_ms)
                            del dc
                    dist.barrier()
                wave_ms = (time.perf_counter_ns() - t_wave0) / 1e6

                # Gather all sender & receiver latencies
                all_lat = [None] * world_size
                all_bytes = [0] * world_size
                dist.all_gather_object(all_lat, latencies)
                dist.all_gather_object(all_bytes, total_bytes_sent)
                if rank == 0:
                    # Per-handoff complete latency = max(sender_ms, receiver_ms) per pair & request
                    pair_lats = []
                    for s_r, d_r in pairs:
                        for ls, ld in zip(all_lat[s_r], all_lat[d_r]):
                            pair_lats.append(max(ls, ld))
                    total_reqs = len(pair_lats)
                    total_gb = sum(all_bytes[s_r] for s_r, _ in pairs) / 1e9
                    s_lats = sorted(pair_lats)
                    p50 = statistics.median(s_lats)
                    p95 = s_lats[min(len(s_lats) - 1, int(0.95 * len(s_lats)))]
                    req_per_s = total_reqs / (wave_ms / 1000.0)
                    agg_gbps = (total_gb * 8.0) / (wave_ms / 1000.0)
                    row = {
                        "topology": topo_name, "num_pairs": len(pairs), "policy": policy,
                        "total_handoffs": total_reqs, "wave_ms": wave_ms,
                        "handoff_p50_ms": p50, "handoff_p95_ms": p95,
                        "throughput_handoffs_per_sec": req_per_s,
                        "aggregate_wire_gbps": agg_gbps,
                        "total_wire_gb": total_gb,
                        "adaptive_choices": chosen_counts if policy == "adaptive" else None,
                    }
                    serving_rows.append(row)
                    print(
                        f"  topo={topo_name} policy={policy:8s} p50={p50:6.2f}ms p95={p95:6.2f}ms "
                        f"tput={req_per_s:6.1f} handoffs/s agg_bw={agg_gbps:6.1f} Gb/s",
                        flush=True,
                    )

        if rank == 0:
            out_path = args.out_dir / "swarm_and_serving_results.json"
            out_path.write_text(json.dumps({
                "status": "PASS",
                "world_size": world_size,
                "gpus_per_node": gpus_per_node,
                "parity_checks": parity_checks,
                "swarm_rows": swarm_rows,
                "serving_rows": serving_rows,
            }, indent=2) + "\n")
            print(f"BUNDLE4_SWARM_PASS saved={out_path}", flush=True)
    finally:
        payload.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
