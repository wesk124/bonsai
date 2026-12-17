"""CPU-portable tests for Phase A components: persistent arenas, ring buffers,
triton_packed_v2 backend registration, granular phase timers, consume_cache,
divergent-suffix continuation, StreamingDynamicCache, chunked pipeline, and
hierarchical multi-GPU swarm broadcast planners.
"""
from __future__ import annotations

import ctypes
import threading
import pytest
import torch
import transformers

from bonsai_bench import packed
from bonsai_bench.arena import RegisteredArena, RingArena, align_up
from bonsai_bench.codec_backend import BACKENDS, get_codec_backend
from bonsai_bench.codecs import load_precision
from bonsai_bench.continuation import continue_from_prefill, continue_with_suffix, prefill
from bonsai_bench.streaming import (
    ChunkedSenderPipeline,
    StreamingDynamicCache,
    build_layer_group_plan,
    receive_chunked_cache,
)
from bonsai_bench.swarm import (
    plan_binomial_tree_broadcast,
    plan_hierarchical_broadcast,
    plan_star_broadcast,
    validate_broadcast_plan,
)


class LoopbackFabricMock:
    """In-process CPU mock implementing FabricEndpoint's slice/async/imm contract."""

    def __init__(self):
        self._lock = threading.Lock()
        self._regions: dict[int, tuple[int, int]] = {}  # handle -> (ptr, length)
        self._imm_events: dict[int, threading.Event] = {}
        self._imm_counts: dict[int, int] = {}
        self._tickets: dict[int, threading.Event] = {}
        self._next_ticket = 1

    def register_source(self, ptr: int, length: int) -> int:
        with self._lock:
            assert ptr not in self._regions
            self._regions[ptr] = (ptr, length)
        return ptr

    def register_sink(self, ptr: int, length: int) -> tuple[int, bytes]:
        handle = self.register_source(ptr, length)
        return handle, handle.to_bytes(8, "little")

    def unregister(self, handle: int) -> None:
        with self._lock:
            self._regions.pop(handle)

    def arm_imm(self, tag: int) -> None:
        self.arm_imm_count(tag, 1)

    def arm_imm_count(self, tag: int, count: int) -> None:
        with self._lock:
            assert tag not in self._imm_events
            self._imm_events[tag] = threading.Event()
            self._imm_counts[tag] = count

    def disarm_imm(self, tag: int) -> None:
        with self._lock:
            self._imm_events.pop(tag, None)
            self._imm_counts.pop(tag, None)

    def wait_imm(self, tag: int, timeout: float) -> None:
        with self._lock:
            ev = self._imm_events[tag]
        if not ev.wait(timeout=timeout):
            raise TimeoutError(f"imm {tag} timed out")
        self.disarm_imm(tag)

    def write_slice(self, handle: int, src_offset: int, descriptor: bytes, dst_offset: int,
                    length: int, tag: int | None = None, timeout: float = 10.0) -> None:
        dst_handle = int.from_bytes(descriptor, "little")
        with self._lock:
            src_ptr, src_len = self._regions[handle]
            dst_ptr, dst_len = self._regions[dst_handle]
            assert 0 <= src_offset and src_offset + length <= src_len
            assert 0 <= dst_offset and dst_offset + length <= dst_len
        ctypes.memmove(dst_ptr + dst_offset, src_ptr + src_offset, length)
        if tag is not None:
            with self._lock:
                if tag in self._imm_counts:
                    self._imm_counts[tag] -= 1
                    if self._imm_counts[tag] <= 0:
                        self._imm_events[tag].set()

    def submit_write(self, handle: int, src_offset: int, descriptor: bytes, dst_offset: int,
                     length: int, tag: int | None = None) -> int:
        done = threading.Event()
        with self._lock:
            ticket = self._next_ticket
            self._next_ticket += 1
            self._tickets[ticket] = done

        def _worker():
            self.write_slice(handle, src_offset, descriptor, dst_offset, length, tag=tag)
            done.set()

        threading.Thread(target=_worker, daemon=True).start()
        return ticket

    def wait_write(self, ticket: int, timeout: float) -> None:
        with self._lock:
            done = self._tickets.pop(ticket)
        if not done.wait(timeout=timeout):
            raise TimeoutError("mock write timed out")


@pytest.fixture(scope="module")
def tiny_qwen():
    torch.manual_seed(17)
    cfg = transformers.Qwen3Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=128,
        attention_dropout=0,
        eos_token_id=None,
        pad_token_id=0,
    )
    cfg._attn_implementation = "eager"
    return transformers.Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()


def test_triton_v2_registered_and_rejects_cpu():
    assert "triton_packed_v2" in BACKENDS
    mod = get_codec_backend("triton_packed_v2")
    x = torch.zeros(1, 1, 1, 32)
    with pytest.raises(ValueError, match="requires CUDA"):
        mod.encode_cache(((x, x),), load_precision("bf16"))


def test_registered_arena_and_ring_backpressure():
    ep = LoopbackFabricMock()
    arena = RegisteredArena(ep, 500, device="cpu", role="sink")
    assert arena.capacity_bytes == align_up(500)
    assert arena.descriptor is not None
    view = arena.slice(0, 128)
    assert view.numel() == 128
    with pytest.raises(ValueError, match="out of bounds"):
        arena.slice(arena.capacity_bytes - 16, 32)
    arena.close()
    with pytest.raises(RuntimeError, match="closed"):
        arena.slice(0, 16)

    ring = RingArena(ep, slot_bytes=300, num_slots=2, device="cpu", role="source")
    s0, off0, _ = ring.acquire_slot()
    s1, off1, _ = ring.acquire_slot()
    assert s0 != s1 and off0 != off1
    assert ring.in_flight_slots == 2
    with pytest.raises(TimeoutError):
        ring.acquire_slot(timeout=0.02)
    ring.release_slot(s0)
    assert ring.in_flight_slots == 1
    ring.release_slot(s1)
    ring.close()


def test_consume_cache_and_divergent_suffix_match_full_prefill(tiny_qwen):
    prefix = torch.tensor([[3, 7, 4, 8, 5, 11, 19]], dtype=torch.long)
    suffix_a = torch.tensor([[13, 29, 31]], dtype=torch.long)
    suffix_b = torch.tensor([[2, 41, 43, 53]], dtype=torch.long)

    # Full prefill baselines for two different subagents sharing the same prefix.
    full_a = prefill(tiny_qwen, torch.cat([prefix, suffix_a], dim=1))
    full_b = prefill(tiny_qwen, torch.cat([prefix, suffix_b], dim=1))
    expected_a = continue_from_prefill(tiny_qwen, full_a, 5)
    expected_b = continue_from_prefill(tiny_qwen, full_b, 5)

    # Verify consume_cache=True produces identical tokens and records timings.
    timings: dict[str, float] = {}
    consumed_a = continue_from_prefill(tiny_qwen, full_a, 5, consume_cache=True, timings=timings)
    assert torch.equal(consumed_a, expected_a)
    assert "post_ack_clone_ms" in timings and "first_decode_step_ms" in timings

    # Shared prefix prefill once -> two divergent subagent continuations.
    shared = prefill(tiny_qwen, prefix)
    got_a = continue_with_suffix(tiny_qwen, shared.cache, suffix_a, 5, consume_cache=False)
    got_b = continue_with_suffix(tiny_qwen, shared.cache, suffix_b, 5, consume_cache=True)
    assert torch.equal(got_a, expected_a)
    assert torch.equal(got_b, expected_b)


@pytest.mark.parametrize("precision_name", ["bf16", "int8", "int4"])
@pytest.mark.parametrize("layers_per_chunk", [1, 2, 4])
def test_streaming_dynamic_cache_and_chunked_pipeline_end_to_end(tiny_qwen, precision_name, layers_per_chunk):
    ids = torch.tensor([[3, 7, 4, 8, 5, 11, 19, 23, 29]], dtype=torch.long)
    seq_len = ids.shape[1]
    precision = load_precision(precision_name, head_dim=32)

    # Reference sequential prefill + local roundtrip.
    ref_state = prefill(tiny_qwen, ids)
    ref_packet = packed.encode_cache(ref_state.cache, precision)
    ref_decoded = packed.decode_cache(ref_packet, device="cpu")
    ref_tokens = continue_from_prefill(tiny_qwen, ref_state.replace_cache(ref_decoded), 5)

    # Tier 3B: StreamingDynamicCache overlaps prefill with chunked encode + loopback RDMA + progressive decode.
    plan = build_layer_group_plan(
        num_layers=4,
        num_kv_heads=1,
        head_dim=32,
        seq_len=seq_len,
        precision=precision,
        layers_per_chunk=layers_per_chunk,
        base_tag=100,
    )
    ep = LoopbackFabricMock()
    src_ring = RingArena(ep, slot_bytes=plan.max_chunk_bytes, num_slots=2, device="cpu", role="source")
    dst_arena = RegisteredArena(ep, plan.total_aligned_bytes, device="cpu", role="sink")

    # Arm all chunk immediate tags before publishing grant (data-plane invariant).
    for entry in plan.chunks:
        ep.arm_imm(entry.imm_tag)

    def encode_group(pairs, indices, prec, dst_slice):
        pkt = packed.encode_cache(pairs, prec)
        dst_slice[:pkt.payload_nbytes].copy_(pkt.buffer)
        return packed.PackedCache(dst_slice[:pkt.payload_nbytes], pkt.metadata)

    sender = ChunkedSenderPipeline(
        ring=src_ring,
        endpoint=ep,
        plan=plan,
        precision=precision,
        encode_group_fn=encode_group,
        device=torch.device("cpu"),
    )
    sender.set_grant(dst_arena.descriptor, dst_base_offset=0)

    stream_cache = StreamingDynamicCache(
        num_layers=4,
        layers_per_chunk=layers_per_chunk,
        on_group_ready=sender.enqueue,
    )
    with torch.inference_mode():
        out = tiny_qwen(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            position_ids=torch.arange(seq_len).unsqueeze(0),
            cache_position=torch.arange(seq_len),
            past_key_values=stream_cache,
            use_cache=True,
        )
    chunk_meta = sender.finish()
    assert sender.rdma_submit_count == len(plan.chunks)

    recv_cache, _, _ = receive_chunked_cache(
        arena=dst_arena,
        endpoint=ep,
        plan=plan,
        chunk_metadata=chunk_meta,
        decode_fn=lambda pkt, dev: packed.decode_cache(pkt, device=dev),
        device=torch.device("cpu"),
    )
    stream_state = ref_state.replace_cache(recv_cache)
    stream_tokens = continue_from_prefill(tiny_qwen, stream_state, 5, consume_cache=True)
    assert torch.equal(stream_tokens, ref_tokens)
    assert torch.equal(out.logits[:, -1], ref_state.next_token_logits)
    src_ring.close()
    dst_arena.close()


@pytest.mark.parametrize("num_ranks", [1, 2, 4, 7, 8, 16])
def test_swarm_broadcast_plans_valid_and_optimal(num_ranks):
    star = plan_star_broadcast(num_ranks)
    validate_broadcast_plan(num_ranks, star)
    assert len(star) == max(0, num_ranks - 1)

    tree = plan_binomial_tree_broadcast(num_ranks)
    validate_broadcast_plan(num_ranks, tree)
    if num_ranks > 1:
        max_round = max(t.round_idx for t in tree)
        assert max_round == (num_ranks - 1).bit_length() - 1


@pytest.mark.parametrize("nodes,gpus", [(2, 4), (2, 8), (4, 4)])
def test_hierarchical_nvlink_rdma_swarm_plan(nodes, gpus):
    plan = plan_hierarchical_broadcast(nodes, gpus)
    validate_broadcast_plan(nodes * gpus, plan)
    rdma_transfers = [t for t in plan if t.link == "rdma"]
    nvlink_transfers = [t for t in plan if t.link == "nvlink"]
    # Exactly 1 inter-node RDMA transfer per remote node (huge IB savings!).
    assert len(rdma_transfers) == nodes - 1
    assert len(nvlink_transfers) == nodes * (gpus - 1)
