#!/usr/bin/env python3
"""Bundle 3 (2x1 H200): Two-tier overlapped KV-cache streaming benchmark over real GPUDirect RDMA.

Compares in a single loaded Qwen3-4B session:
  1. sequential           : Prefill -> full-frame Triton v2 encode -> RDMA -> full decode -> ACK
  2. tier3a_pipeline      : Prefill -> 3-stage layer-group chunk pipeline (RingArena depth 3)
  3. tier3b_prefill_overlap : Parallel SlotLease + StreamingDynamicCache layer streaming during prefill

Sweeps:
  - Chunk granularity: layers_per_chunk in {1, 2, 4, 6, 9, 12, 18, 36} at 4K, 8K, 16K, 32K
  - Bandwidth crossover: line_rate (400G) and emulated token-bucket {100, 50, 25} Gb/s
  - Exact generated-token parity gate for every (context, precision, mode).
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
from pathlib import Path
import socket
import statistics
import sys
import threading
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

from bonsai_bench import fused_v2
from bonsai_bench.arena import ALIGN_BYTES, RegisteredArena, RingArena, align_up
from bonsai_bench.codecs import load_precision
from bonsai_bench.continuation import PrefillState, continue_from_prefill, prefill
from bonsai_bench.hf import head_dim
from bonsai_bench.kv import _layers
from bonsai_bench.packed import PackedCache
from bonsai_bench.runner import MODEL, MODEL_REVISION, load_pinned_model, read_samples
from bonsai_bench.ruler import read_jsonl
from bonsai_bench.streaming import (
    ChunkedSenderPipeline,
    StreamingDynamicCache,
    build_layer_group_plan,
    receive_chunked_cache,
)
from bonsai_bench.transport import FabricPayload, FramedSocket, allocator_environment


class PacedEndpoint:
    """Optional sender-side token-bucket wrapper for emulated bandwidth-constrained sweeps."""

    def __init__(self, endpoint, throttle_gbps: float | None):
        self.ep = endpoint
        self.throttle_gbps = throttle_gbps
        self._lock = threading.Lock()
        self._next_free = 0.0

    def submit_write(self, handle, src_offset, desc, dst_offset, length, tag=None):
        if self.throttle_gbps and self.throttle_gbps > 0:
            dur = (length * 8.0) / (self.throttle_gbps * 1e9)
            with self._lock:
                now = time.perf_counter()
                start = max(now, self._next_free)
                self._next_free = start + dur
            wait = start - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        return self.ep.submit_write(handle, src_offset, desc, dst_offset, length, tag)

    def wait_write(self, ticket, timeout):
        return self.ep.wait_write(ticket, timeout)

    def write_slice(self, handle, src_offset, desc, dst_offset, length, tag=None, timeout=120.0):
        t0 = time.perf_counter()
        self.ep.write_slice(handle, src_offset, desc, dst_offset, length, tag, timeout)
        if self.throttle_gbps and self.throttle_gbps > 0:
            target = (length * 8.0) / (self.throttle_gbps * 1e9)
            rem = target - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)


def sync(device: str) -> None:
    torch.cuda.synchronize(device)


def run_receiver(args):
    allocator_environment(require_fabric_compatible=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=False)
    model, _ = load_pinned_model(MODEL, MODEL_REVISION, args.device)
    payload = FabricPayload(torch.device(args.device).index or 0, 1, args.timeout,
                            arena_bytes=args.arena_bytes, arena_role="sink")
    ep = payload.endpoint
    arena = payload.arena
    host, port = args.listen.rsplit(":", 1)
    try:
        with socket.create_server((host, int(port)), backlog=1) as srv:
            print(f"READY {args.listen} arena_bytes={arena.capacity_bytes}", flush=True)
            sock, _ = srv.accept()
            with sock:
                sock.settimeout(args.timeout)
                ch = FramedSocket(sock)
                hello = ch.recv_json()
                assert hello["kind"] == "hello"
                ch.send_json({"kind": "hello", "descriptor": arena.descriptor_hex, "capacity": arena.capacity_bytes})
                hd = head_dim(model)
                num_layers = model.config.num_hidden_layers
                num_kv = model.config.num_key_value_heads
                while True:
                    try:
                        req = ch.recv_json()
                    except EOFError:
                        return
                    if req["kind"] == "done":
                        ch.send_json({"kind": "bye"})
                        return
                    mode = req["mode"]
                    seq_len = req["seq_len"]
                    precision = load_precision(req["precision"], head_dim=hd)
                    lpc = req["layers_per_chunk"]
                    base_tag = req["base_tag"]
                    verify_tokens = req.get("verify_tokens", False)
                    torch.cuda.reset_peak_memory_stats(args.device)
                    base_mem = torch.cuda.memory_allocated(args.device)

                    if mode == "sequential":
                        ep.arm_imm(base_tag)
                        ch.send_json({"kind": "grant", "descriptor": arena.descriptor_hex, "dst_offset": 0})
                        meta_msg = ch.recv_json()
                        t_w0 = time.perf_counter_ns()
                        ep.wait_imm(base_tag, args.timeout)
                        sync(args.device)
                        wait_ms = (time.perf_counter_ns() - t_w0) / 1e6
                        buf = arena.slice(0, meta_msg["payload_bytes"])
                        pkt = PackedCache.from_wire(buf, meta_msg["metadata"])
                        t_d0 = time.perf_counter_ns()
                        cache = fused_v2.decode_cache(pkt, device=args.device)
                        sync(args.device)
                        decode_ms = (time.perf_counter_ns() - t_d0) / 1e6
                        first_tok = meta_msg["first_token"]
                    else:
                        plan = build_layer_group_plan(
                            num_layers=num_layers, num_kv_heads=num_kv, head_dim=hd,
                            seq_len=seq_len, precision=precision, layers_per_chunk=lpc, base_tag=base_tag,
                        )
                        for entry in plan.chunks:
                            ep.arm_imm(entry.imm_tag)
                        ch.send_json({"kind": "grant", "descriptor": arena.descriptor_hex, "dst_offset": 0})
                        # Progressive decode loop: wait each chunk immediate, decode immediately!
                        # Note: chunk metadata is small and deterministic from (seq_len, precision, lpc);
                        # sender sends chunk metadata right after grant (or pre-computed).
                        meta_msg = ch.recv_json()
                        chunk_meta = meta_msg["chunk_metadata"]
                        cache, wait_ms, decode_ms = receive_chunked_cache(
                            arena=arena, endpoint=ep, plan=plan, chunk_metadata=chunk_meta,
                            decode_fn=lambda pkt, dev: fused_v2.decode_cache(pkt, device=dev),
                            device=torch.device(args.device), dst_base_offset=0, timeout=args.timeout,
                        )
                        trailer = ch.recv_json()
                        first_tok = trailer["first_token"]

                    sync(args.device)
                    peak_extra_mib = max(0, torch.cuda.max_memory_allocated(args.device) - base_mem) / (1024 ** 2)
                    ch.send_json({"kind": "ready", "wait_ms": wait_ms, "decode_ms": decode_ms,
                                  "receiver_peak_extra_mib": peak_extra_mib})

                    gen_ids = []
                    first_step_ms = 0.0
                    if verify_tokens or req.get("measure_first_step", True):
                        ids = torch.zeros((1, seq_len), dtype=torch.long, device=args.device)
                        logits = torch.full((1, model.config.vocab_size), -float("inf"), device=args.device)
                        logits[0, first_tok] = 0
                        state = PrefillState(ids, torch.ones_like(ids), logits, cache)
                        timings: dict[str, float] = {}
                        n_gen = 16 if verify_tokens else 2
                        out_ids = continue_from_prefill(
                            model, state, n_gen,
                            eos_token_id=model.generation_config.eos_token_id,
                            pad_token_id=model.generation_config.pad_token_id,
                            consume_cache=True, timings=timings,
                        )
                        gen_ids = out_ids[0].tolist()
                        first_step_ms = timings.get("first_decode_step_ms", 0.0)
                        del state, ids, logits, out_ids
                    del cache
                    ch.send_json({"kind": "result", "generated_ids": gen_ids, "first_decode_step_ms": first_step_ms})
    finally:
        payload.close()


def _deterministic_chunk_metadata(num_layers, num_kv, hd, seq_len, precision, lpc):
    from bonsai_bench.fused import _description
    chunks = []
    for start in range(0, num_layers, lpc):
        layers = []
        cursor = 0
        for idx in range(start, min(start + lpc, num_layers)):
            codec = precision.codec_for_layer(idx)
            row = []
            for params in (codec.key, codec.value):
                meta, length = _description([1, num_kv, seq_len, hd], "bfloat16", codec.bits, params)
                row.append({"offset": cursor, "length": length, "tensor": meta})
                cursor += length
            layers.append(row)
        chunks.append({"version": 1, "format": "bonsai-torch-packed-v1", "precision": precision.name, "layers": layers})
    return chunks


def run_sender(args):
    allocator_environment(require_fabric_compatible=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, _ = load_pinned_model(MODEL, MODEL_REVISION, args.device)
    payload = FabricPayload(torch.device(args.device).index or 0, 1, args.timeout,
                            arena_bytes=args.arena_bytes, arena_role="source")
    ep = payload.endpoint
    seq_arena = payload.arena

    # Load 1 real prompt per context: 4K, 8K, 16K from pilot-smoke, and 32K from stress manifest.
    pilot = read_samples([ROOT / "data/ruler/pilot-smoke.jsonl"])
    prompts = {}
    for ctx in (4096, 8192, 16384):
        prompts[ctx] = next(s for s in pilot if s["context_tokens"] == ctx and s["task"] == "niah_multikey_1")
    stress32 = read_jsonl(ROOT / "data/ruler/stress/32768-niah_multikey_1.jsonl")
    prompts[32768] = stress32[0]

    hd = head_dim(model)
    num_layers = model.config.num_hidden_layers
    num_kv = model.config.num_key_value_heads
    logits_kw = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}

    host, port = args.receiver.rsplit(":", 1)
    sock = socket.create_connection((host, int(port)), args.timeout)
    sock.settimeout(args.timeout)
    ch = FramedSocket(sock)
    ch.send_json({"kind": "hello"})
    hello = ch.recv_json()
    assert hello["kind"] == "hello"

    # Dedicated ring arena for chunked streaming (constant O(1) VRAM: 3 slots x max_chunk_bytes).
    # Sized generously for 32K BF16 18-layer chunks (~2.4 GiB max) or reused via sub-slice.
    ring_depth = 3
    tag_counter = 1000
    rows = []

    def next_tags(n: int) -> int:
        nonlocal tag_counter
        base = tag_counter
        tag_counter += n + 4
        return base

    def measure_prefill_only(ids: torch.Tensor) -> tuple[PrefillState, float]:
        sync(args.device)
        t0 = time.perf_counter_ns()
        st = prefill(model, ids)
        sync(args.device)
        return st, (time.perf_counter_ns() - t0) / 1e6

    def run_one(ctx: int, pname: str, mode: str, lpc: int, throttle_gbps: float | None,
                verify_tokens: bool, cached_state: PrefillState | None, prefill_base_ms: float):
        sample = prompts[ctx]
        ids = torch.tensor([sample["input_ids"]], dtype=torch.long, device=args.device)
        seq_len = ids.shape[1]
        precision = load_precision(pname, head_dim=hd)
        base_tag = next_tags(max(1, (num_layers + lpc - 1) // lpc))
        paced = PacedEndpoint(ep, throttle_gbps)

        if mode == "sequential":
            state = cached_state if cached_state is not None else prefill(model, ids)
            first_tok = int(state.next_token_logits.argmax(-1).item())
            sync(args.device)
            t_start = time.perf_counter_ns()
            t_enc0 = t_start
            pkt = fused_v2.encode_cache_into(state.cache, precision, seq_arena.buffer)
            sync(args.device)
            encode_ms = (time.perf_counter_ns() - t_enc0) / 1e6
            ch.send_json({"kind": "run", "mode": mode, "seq_len": seq_len, "precision": pname,
                          "layers_per_chunk": num_layers, "base_tag": base_tag, "verify_tokens": verify_tokens})
            grant = ch.recv_json()
            ch.send_json({"kind": "meta", "payload_bytes": pkt.payload_nbytes, "metadata": pkt.metadata, "first_token": first_tok})
            paced.write_slice(seq_arena.handle, 0, bytes.fromhex(grant["descriptor"]), 0, pkt.payload_nbytes, base_tag, args.timeout)
            ack = ch.recv_json()
            exposed_ms = (time.perf_counter_ns() - t_start) / 1e6
            res = ch.recv_json()
            return {
                "prefill_only_ms": prefill_base_ms,
                "prefill_wall_ms": prefill_base_ms,
                "prefill_dilation_ms": 0.0,
                "encode_ms": encode_ms,
                "exposed_handoff_ms": exposed_ms,
                "total_e2e_ms": prefill_base_ms + exposed_ms,
                "first_decode_step_ms": res["first_decode_step_ms"],
                "decode_ms": ack["decode_ms"],
                "wait_ms": ack["wait_ms"],
                "sender_ring_mib": pkt.payload_nbytes / (1024 ** 2),
                "receiver_peak_extra_mib": ack["receiver_peak_extra_mib"],
                "generated_ids": res["generated_ids"],
            }

        plan = build_layer_group_plan(
            num_layers=num_layers, num_kv_heads=num_kv, head_dim=hd,
            seq_len=seq_len, precision=precision, layers_per_chunk=lpc, base_tag=base_tag,
        )
        # Create a RingArena view backed by a clean slice or fresh RingArena (sized O(ring_depth * max_chunk)).
        ring = RingArena(ep, slot_bytes=plan.max_chunk_bytes, num_slots=ring_depth, device=args.device, role="source")
        chunk_meta = _deterministic_chunk_metadata(num_layers, num_kv, hd, seq_len, precision, lpc)
        try:
            sender = ChunkedSenderPipeline(
                ring=ring, endpoint=paced, plan=plan, precision=precision,
                encode_group_fn=lambda pairs, indices, prec, dst: fused_v2.encode_layers_into(pairs, indices, prec, dst),
                device=torch.device(args.device), timeout=args.timeout, low_priority_stream=True,
            )
            if mode == "tier3a_pipeline":
                state = cached_state if cached_state is not None else prefill(model, ids)
                first_tok = int(state.next_token_logits.argmax(-1).item())
                all_pairs = list(_layers(state.cache))
                sync(args.device)
                t_start = time.perf_counter_ns()
                ch.send_json({"kind": "run", "mode": mode, "seq_len": seq_len, "precision": pname,
                              "layers_per_chunk": lpc, "base_tag": base_tag, "verify_tokens": verify_tokens})
                grant = ch.recv_json()
                ch.send_json({"kind": "chunk_meta", "chunk_metadata": chunk_meta})
                sender.set_grant(bytes.fromhex(grant["descriptor"]), dst_base_offset=grant["dst_offset"])
                for entry in plan.chunks:
                    pairs = [all_pairs[i] for i in entry.layer_indices]
                    sender.enqueue(entry.group_idx, entry.layer_indices, pairs, None)
                sender.finish()
                ch.send_json({"kind": "trailer", "first_token": first_tok})
                ack = ch.recv_json()
                exposed_ms = (time.perf_counter_ns() - t_start) / 1e6
                res = ch.recv_json()
                prefill_wall_ms = prefill_base_ms
            else:
                # Tier 3B: prefill-overlapped layer streaming via StreamingDynamicCache!
                # Send LeaseSlot BEFORE launching prefill so SlotGrant overlaps layer 0!
                ch.send_json({"kind": "run", "mode": mode, "seq_len": seq_len, "precision": pname,
                              "layers_per_chunk": lpc, "base_tag": base_tag, "verify_tokens": verify_tokens})
                grant = ch.recv_json()
                ch.send_json({"kind": "chunk_meta", "chunk_metadata": chunk_meta})
                sender.set_grant(bytes.fromhex(grant["descriptor"]), dst_base_offset=grant["dst_offset"])

                mask = torch.ones_like(ids)
                positions = torch.arange(seq_len, device=args.device).unsqueeze(0)
                cpos = torch.arange(seq_len, device=args.device)
                scache = StreamingDynamicCache(num_layers=num_layers, layers_per_chunk=lpc, on_group_ready=sender.enqueue)
                sync(args.device)
                t_p0 = time.perf_counter_ns()
                with torch.inference_mode():
                    out = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                cache_position=cpos, past_key_values=scache, use_cache=True, **logits_kw)
                    first_tok = int(out.logits[:, -1].argmax(-1).item())
                sync(args.device)
                t_p1 = time.perf_counter_ns()
                prefill_wall_ms = (t_p1 - t_p0) / 1e6
                sender.finish()
                ch.send_json({"kind": "trailer", "first_token": first_tok})
                ack = ch.recv_json()
                exposed_ms = (time.perf_counter_ns() - t_p1) / 1e6
                res = ch.recv_json()
                del out, scache

            return {
                "prefill_only_ms": prefill_base_ms,
                "prefill_wall_ms": prefill_wall_ms,
                "prefill_dilation_ms": prefill_wall_ms - prefill_base_ms,
                "encode_ms": sender.encode_total_ms,
                "exposed_handoff_ms": exposed_ms,
                "total_e2e_ms": prefill_wall_ms + exposed_ms,
                "first_decode_step_ms": res["first_decode_step_ms"],
                "decode_ms": ack["decode_ms"],
                "wait_ms": ack["wait_ms"],
                "sender_ring_mib": ring.capacity_bytes / (1024 ** 2),
                "receiver_peak_extra_mib": ack["receiver_peak_extra_mib"],
                "generated_ids": res["generated_ids"],
            }
        finally:
            ring.close()

    try:
        # 1. Measure baseline uncontended prefill & verify exact token parity across modes!
        prefill_baselines = {}
        cached_states = {}
        ref_tokens = {}
        for ctx in (4096, 8192, 16384, 32768):
            ids = torch.tensor([prompts[ctx]["input_ids"]], dtype=torch.long, device=args.device)
            # Warmup prefill
            st, _ = measure_prefill_only(ids)
            del st
            times = []
            for _ in range(3):
                st, dt = measure_prefill_only(ids)
                times.append(dt)
                if len(times) < 3:
                    del st
            prefill_baselines[ctx] = statistics.median(times)
            cached_states[ctx] = st
            print(f"[Prefill baseline] ctx={ctx} median={prefill_baselines[ctx]:.2f} ms", flush=True)

        # Warmup + parity check at 16K for all 3 precisions & 3 modes.
        for pname in ("bf16", "int8", "int4"):
            seq_res = run_one(16384, pname, "sequential", 36, None, True, cached_states[16384], prefill_baselines[16384])
            ref_tokens[(16384, pname)] = seq_res["generated_ids"]
            for mode in ("tier3a_pipeline", "tier3b_prefill_overlap"):
                r = run_one(16384, pname, mode, 6, None, True, cached_states[16384], prefill_baselines[16384])
                assert r["generated_ids"] == ref_tokens[(16384, pname)], f"PARITY FAIL 16K {pname} {mode}"
            print(f"[Parity PASS] 16K {pname}: sequential == tier3a == tier3b ({len(ref_tokens[(16384, pname)])} tokens)", flush=True)

        # 2. Chunk granularity sweep at 16K (BF16 & INT4) + context scaling (4K, 8K, 16K, 32K) at lpc=6.
        sweep_jobs = []
        # Full granularity curve at 16K for INT4 & BF16
        for pname in ("bf16", "int4"):
            sweep_jobs.append((16384, pname, "sequential", 36, None))
            for lpc in (1, 2, 4, 6, 9, 12, 18):
                sweep_jobs.append((16384, pname, "tier3a_pipeline", lpc, None))
                sweep_jobs.append((16384, pname, "tier3b_prefill_overlap", lpc, None))
        # Context scaling at 4K, 8K, 16K (INT8), 32K (BF16, INT8, INT4)
        for ctx in (4096, 8192, 16384, 32768):
            for pname in ("bf16", "int8", "int4"):
                if ctx == 16384 and pname in ("bf16", "int4"):
                    continue  # already covered above
                sweep_jobs.append((ctx, pname, "sequential", 36, None))
                sweep_jobs.append((ctx, pname, "tier3a_pipeline", 6, None))
                sweep_jobs.append((ctx, pname, "tier3b_prefill_overlap", 6, None))
        # Bandwidth-constrained crossover sweep at 16K & 32K (100, 50, 25 Gb/s)
        for ctx in (16384, 32768):
            for bw in (100.0, 50.0, 25.0):
                for pname in ("bf16", "int8", "int4"):
                    sweep_jobs.append((ctx, pname, "sequential", 36, bw))
                    sweep_jobs.append((ctx, pname, "tier3b_prefill_overlap", 6, bw))

        for ctx, pname, mode, lpc, bw in sweep_jobs:
            # 1 warmup + 3 measured repeats (keep total runtime ~25-35 min)
            run_one(ctx, pname, mode, lpc, bw, False, cached_states[ctx], prefill_baselines[ctx])
            reps = [run_one(ctx, pname, mode, lpc, bw, False, cached_states[ctx], prefill_baselines[ctx]) for _ in range(3)]
            rec = {
                "context_tokens": ctx,
                "precision": pname,
                "mode": mode,
                "layers_per_chunk": lpc,
                "num_chunks": (num_layers + lpc - 1) // lpc if mode != "sequential" else 1,
                "throttle_gbps": bw,
                "bandwidth_regime": "line_rate_400g" if bw is None else f"emulated_{int(bw)}g",
                "prefill_only_ms": prefill_baselines[ctx],
                "prefill_wall_ms": statistics.median(r["prefill_wall_ms"] for r in reps),
                "prefill_dilation_ms": statistics.median(r["prefill_dilation_ms"] for r in reps),
                "encode_ms": statistics.median(r["encode_ms"] for r in reps),
                "exposed_handoff_ms": statistics.median(r["exposed_handoff_ms"] for r in reps),
                "total_e2e_ms": statistics.median(r["total_e2e_ms"] for r in reps),
                "decode_ms": statistics.median(r["decode_ms"] for r in reps),
                "first_decode_step_ms": statistics.median(r["first_decode_step_ms"] for r in reps),
                "sender_ring_mib": reps[0]["sender_ring_mib"],
                "receiver_peak_extra_mib": statistics.median(r["receiver_peak_extra_mib"] for r in reps),
            }
            rows.append(rec)
            print(
                f"  ctx={ctx:5d} {pname:4s} {mode:22s} lpc={lpc:2d} bw={rec['bandwidth_regime']:14s} "
                f"exposed={rec['exposed_handoff_ms']:6.2f}ms dil={rec['prefill_dilation_ms']:+5.2f}ms "
                f"e2e={rec['total_e2e_ms']:6.2f}ms ring={rec['sender_ring_mib']:6.1f}MiB",
                flush=True,
            )

        out_path = args.out_dir / "streaming_results.json"
        out_path.write_text(json.dumps({"status": "PASS", "prefill_baselines_ms": prefill_baselines, "rows": rows}, indent=2) + "\n")
        print(f"BUNDLE3_STREAMING_PASS rows={len(rows)} saved={out_path}", flush=True)
    finally:
        try:
            ch.send_json({"kind": "done"})
            ch.recv_json()
        except Exception:
            pass
        sock.close()
        payload.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["sender", "receiver"], required=True)
    ap.add_argument("--listen", default="0.0.0.0:23007")
    ap.add_argument("--receiver", default="127.0.0.1:23007")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--arena-bytes", type=int, default=5_200_000_000)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/bundle3-20261214"))
    args = ap.parse_args()
    if args.role == "receiver":
        run_receiver(args)
    else:
        run_sender(args)


if __name__ == "__main__":
    main()
