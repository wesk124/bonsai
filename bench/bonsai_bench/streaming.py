"""Two-tier overlapped KV-cache streaming: post-prefill chunk pipelining (Tier 3A)
and prefill-overlapped layer-by-layer streaming via StreamingDynamicCache (Tier 3B).

Both tiers reuse the exact bonsai-torch-packed-v1 per-tensor wire representation
and deterministic pre-prefill chunk byte planning so receiver slots can be leased
and armed before prefill finishes.
"""
from __future__ import annotations

import dataclasses
import math
import queue
import threading
import time
from typing import Any, Callable

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from .arena import ALIGN_BYTES, RingArena, align_up
from .codecs import Precision, TOKEN
from .packed import PackedCache, _DTYPES


@dataclasses.dataclass(frozen=True)
class ChunkPlanEntry:
    group_idx: int
    layer_indices: tuple[int, ...]
    payload_bytes: int
    dst_offset: int
    imm_tag: int


@dataclasses.dataclass(frozen=True)
class LayerGroupPlan:
    num_layers: int
    layers_per_chunk: int
    seq_len: int
    precision_name: str
    chunks: tuple[ChunkPlanEntry, ...]
    total_aligned_bytes: int
    max_chunk_bytes: int
    base_tag: int


def _tensor_encoded_bytes(shape: tuple[int, int, int, int], dtype_name: str, bits: int, params) -> int:
    b, h, t, d = shape
    if bits == 16:
        elem_size = torch.empty((), dtype=_DTYPES[dtype_name]).element_size()
        return b * h * t * d * elem_size
    g = params.group_size
    if params.axis == TOKEN:
        count = b * h * d * (math.ceil(t / g) * g)
    else:
        count = b * h * t * (math.ceil(d / g) * g)
    qb = math.ceil(count * bits / 8)
    sc = count // g
    return qb + sc * (2 if params.symmetric else 4)


def build_layer_group_plan(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    precision: Precision,
    layers_per_chunk: int,
    base_tag: int,
    batch_size: int = 1,
    dtype_name: str = "bfloat16",
) -> LayerGroupPlan:
    """Deterministically plan chunk offsets and immediate tags before prefill starts."""
    if num_layers <= 0 or layers_per_chunk <= 0 or seq_len <= 0:
        raise ValueError("num_layers, layers_per_chunk, and seq_len must be positive")
    shape = (batch_size, num_kv_heads, seq_len, head_dim)
    chunks: list[ChunkPlanEntry] = []
    cursor = 0
    max_chunk = 0
    for group_idx, start in enumerate(range(0, num_layers, layers_per_chunk)):
        indices = tuple(range(start, min(start + layers_per_chunk, num_layers)))
        chunk_bytes = 0
        for idx in indices:
            codec = precision.codec_for_layer(idx)
            chunk_bytes += _tensor_encoded_bytes(shape, dtype_name, codec.bits, codec.key)
            chunk_bytes += _tensor_encoded_bytes(shape, dtype_name, codec.bits, codec.value)
        chunks.append(
            ChunkPlanEntry(
                group_idx=group_idx,
                layer_indices=indices,
                payload_bytes=chunk_bytes,
                dst_offset=cursor,
                imm_tag=base_tag + group_idx,
            )
        )
        max_chunk = max(max_chunk, chunk_bytes)
        cursor += align_up(chunk_bytes, ALIGN_BYTES)
    return LayerGroupPlan(
        num_layers=num_layers,
        layers_per_chunk=layers_per_chunk,
        seq_len=seq_len,
        precision_name=precision.name,
        chunks=tuple(chunks),
        total_aligned_bytes=cursor,
        max_chunk_bytes=max_chunk,
        base_tag=base_tag,
    )


class StreamingDynamicCache(DynamicCache):
    """DynamicCache subclass that emits a callback as soon as each layer group finishes prefill.

    Requires zero modifications to Hugging Face Transformers model code: pass an
    instance as ``past_key_values=StreamingDynamicCache(...)`` into ``model(...)``.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        layers_per_chunk: int,
        on_group_ready: Callable[[int, tuple[int, ...], list[tuple[torch.Tensor, torch.Tensor]], Any], None],
    ):
        super().__init__()
        if num_layers <= 0 or layers_per_chunk <= 0:
            raise ValueError("num_layers and layers_per_chunk must be positive")
        self._num_layers = num_layers
        self._layers_per_chunk = layers_per_chunk
        self._on_group_ready = on_group_ready
        self._pending_indices: list[int] = []
        self._pending_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._group_idx = 0
        self.layer_ready_ns: list[int] = []

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
        k, v = super().update(key_states, value_states, layer_idx, cache_kwargs)
        self.layer_ready_ns.append(time.perf_counter_ns())
        self._pending_indices.append(layer_idx)
        self._pending_pairs.append((k, v))
        is_group_end = (
            len(self._pending_indices) == self._layers_per_chunk
            or layer_idx == self._num_layers - 1
        )
        if is_group_end:
            event = None
            if k.device.type == "cuda":
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(k.device))
            group_idx = self._group_idx
            indices = tuple(self._pending_indices)
            pairs = list(self._pending_pairs)
            self._group_idx += 1
            self._pending_indices.clear()
            self._pending_pairs.clear()
            self._on_group_ready(group_idx, indices, pairs, event)
        return k, v


class ChunkedSenderPipeline:
    """Overlaps group encoding on a dedicated CUDA stream with async RDMA ring writes."""

    def __init__(
        self,
        *,
        ring: RingArena,
        endpoint,
        plan: LayerGroupPlan,
        precision: Precision,
        encode_group_fn: Callable[[list[tuple[torch.Tensor, torch.Tensor]], list[int], Precision, torch.Tensor], PackedCache],
        device: torch.device,
        timeout: float = 120.0,
        low_priority_stream: bool = True,
    ):
        self.ring = ring
        self.endpoint = endpoint
        self.plan = plan
        self.precision = precision
        self.encode_group_fn = encode_group_fn
        self.device = torch.device(device)
        self.timeout = timeout
        self._stream = (
            torch.cuda.Stream(device=self.device, priority=-1 if not low_priority_stream else 0)
            if self.device.type == "cuda"
            else None
        )
        self._queue: queue.Queue = queue.Queue()
        self._grant_ready = threading.Event()
        self._dst_descriptor: bytes | None = None
        self._dst_base_offset: int = 0
        self._error: BaseException | None = None
        self._in_flight: list[tuple[int, int]] = []  # (ticket, slot_idx)
        self.chunk_metadata: list[dict] = [None] * len(plan.chunks)  # type: ignore[list-item]
        self.encode_total_ms: float = 0.0
        self.rdma_submit_count: int = 0
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def set_grant(self, descriptor: bytes, dst_base_offset: int = 0) -> None:
        self._dst_descriptor = descriptor
        self._dst_base_offset = dst_base_offset
        self._grant_ready.set()

    def enqueue(
        self,
        group_idx: int,
        layer_indices: tuple[int, ...],
        pairs: list[tuple[torch.Tensor, torch.Tensor]],
        ready_event: Any,
    ) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put((group_idx, layer_indices, pairs, ready_event))

    def _reclaim_oldest_if_full(self) -> None:
        if len(self._in_flight) >= self.ring.num_slots:
            ticket, slot_idx = self._in_flight.pop(0)
            self.endpoint.wait_write(ticket, self.timeout)
            self.ring.release_slot(slot_idx)

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                group_idx, layer_indices, pairs, ready_event = item
                entry = self.plan.chunks[group_idx]
                self._reclaim_oldest_if_full()
                slot_idx, src_offset, slot_view = self.ring.acquire_slot(timeout=self.timeout)
                t0 = time.perf_counter_ns()
                if self._stream is not None:
                    with torch.cuda.stream(self._stream):
                        if ready_event is not None:
                            self._stream.wait_event(ready_event)
                        packet = self.encode_group_fn(pairs, list(layer_indices), self.precision, slot_view)
                    self._stream.synchronize()
                else:
                    packet = self.encode_group_fn(pairs, list(layer_indices), self.precision, slot_view)
                self.encode_total_ms += (time.perf_counter_ns() - t0) / 1e6
                if packet.payload_nbytes != entry.payload_bytes:
                    raise RuntimeError(
                        f"planned chunk {group_idx} bytes ({entry.payload_bytes}) != actual ({packet.payload_nbytes})"
                    )
                self.chunk_metadata[group_idx] = packet.metadata
                if not self._grant_ready.wait(timeout=self.timeout):
                    raise TimeoutError("timed out waiting for receiver SlotGrant during streaming")
                ticket = self.endpoint.submit_write(
                    self.ring.handle,
                    src_offset,
                    self._dst_descriptor,
                    self._dst_base_offset + entry.dst_offset,
                    entry.payload_bytes,
                    entry.imm_tag,
                )
                self._in_flight.append((ticket, slot_idx))
                self.rdma_submit_count += 1
        except BaseException as exc:
            self._error = exc

    def finish(self) -> list[dict]:
        """Drain all queued chunks and wait for every in-flight RDMA write to complete."""
        self._queue.put(None)
        self._worker.join(timeout=self.timeout)
        if self._worker.is_alive():
            self.ring.quarantine()
            raise TimeoutError("streaming sender worker did not terminate before timeout")
        if self._error is not None:
            self.ring.quarantine()
            raise self._error
        try:
            for ticket, slot_idx in self._in_flight:
                self.endpoint.wait_write(ticket, self.timeout)
                self.ring.release_slot(slot_idx)
            self._in_flight.clear()
        except Exception:
            self.ring.quarantine()
            raise
        return self.chunk_metadata


def receive_chunked_cache(
    *,
    arena,
    endpoint,
    plan: LayerGroupPlan,
    chunk_metadata: list[dict],
    decode_fn: Callable[[PackedCache, torch.device], Any],
    device: torch.device,
    dst_base_offset: int = 0,
    timeout: float = 120.0,
) -> tuple[DynamicCache, float, float]:
    """Wait for each layer-group immediate in arrival order and decode progressively.

    Assumes the caller has already armed ``entry.imm_tag`` for every chunk in ``plan``
    before sending ``SlotGrant``. Returns ``(cache, wait_total_ms, decode_total_ms)``.
    """
    device = torch.device(device)
    decode_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
    all_layers: list[DynamicLayer] = []
    wait_total_ms = 0.0
    decode_total_ms = 0.0

    for entry, meta in zip(plan.chunks, chunk_metadata):
        t_w0 = time.perf_counter_ns()
        endpoint.wait_imm(entry.imm_tag, timeout)
        wait_total_ms += (time.perf_counter_ns() - t_w0) / 1e6

        buf = arena.slice(dst_base_offset + entry.dst_offset, entry.payload_bytes)
        packet = PackedCache.from_wire(buf, meta)
        t_d0 = time.perf_counter_ns()
        if decode_stream is not None:
            with torch.cuda.stream(decode_stream):
                sub_cache = decode_fn(packet, device)
            decode_stream.synchronize()
        else:
            sub_cache = decode_fn(packet, device)
        decode_total_ms += (time.perf_counter_ns() - t_d0) / 1e6
        all_layers.extend(sub_cache.layers)

    cache = DynamicCache()
    cache.layers = all_layers
    return cache, wait_total_ms, decode_total_ms
