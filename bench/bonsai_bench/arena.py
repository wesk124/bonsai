"""Persistent pre-registered GPU/host arenas and ring buffers for RDMA handoff.

Pre-registering a single aligned CUDA arena at worker startup removes per-request
ibv_reg_mr / ibv_dereg_mr latency and allocator jitter from the handoff critical path,
while enabling zero-copy sub-slice RDMA writes for chunk pipelining, prefill-overlapped
layer streaming, and multi-GPU swarm broadcast.
"""
from __future__ import annotations

import queue
import threading
import torch

ALIGN_BYTES = 256


def align_up(n: int, alignment: int = ALIGN_BYTES) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError("alignment must be a positive power of two")
    return (n + alignment - 1) & ~(alignment - 1)


class RegisteredArena:
    """One contiguous uint8 buffer registered once with a FabricEndpoint."""

    def __init__(self, endpoint, capacity_bytes: int, *, device="cuda:0", role: str = "source"):
        if capacity_bytes <= 0:
            raise ValueError("arena capacity_bytes must be positive")
        if role not in ("source", "sink", "dual"):
            raise ValueError(f"invalid arena role: {role!r}")
        aligned = align_up(capacity_bytes, ALIGN_BYTES)
        self.endpoint = endpoint
        self.device = torch.device(device)
        self.role = role
        self.capacity_bytes = aligned
        self.buffer = torch.empty(aligned, dtype=torch.uint8, device=self.device)
        self.descriptor: bytes | None = None
        self.descriptor_hex: str | None = None
        self.quarantined = False
        self._closed = False
        ptr = int(self.buffer.data_ptr())
        if role == "source":
            self.handle = endpoint.register_source(ptr, aligned)
        else:
            # In fabric-lib verbs, allow_remote (sink) MRs also hold a valid local
            # handle (lkey) and may act as both RDMA sink and RDMA source (dual relay).
            self.handle, desc = endpoint.register_sink(ptr, aligned)
            self.descriptor = bytes(desc)
            self.descriptor_hex = self.descriptor.hex()

    def slice(self, offset: int, length: int) -> torch.Tensor:
        if offset < 0 or length <= 0 or offset + length > self.capacity_bytes:
            raise ValueError(
                f"arena slice [{offset}, {offset + length}) out of bounds for capacity {self.capacity_bytes}"
            )
        if self.quarantined or self._closed:
            raise RuntimeError("cannot slice a closed or quarantined arena")
        return self.buffer[offset:offset + length]

    def quarantine(self) -> None:
        """Retain storage and MR until process exit after an uncertain RDMA failure."""
        self.quarantined = True

    def close(self) -> None:
        if self._closed or self.quarantined:
            return
        self.endpoint.unregister(self.handle)
        self._closed = True


class RingArena(RegisteredArena):
    """Fixed-slot pre-registered ring buffer with blocking backpressure.

    Used by chunk-pipelined and prefill-overlapped streaming transfers so
    staging VRAM stays O(ring_depth * chunk_bytes) regardless of context length.
    """

    def __init__(
        self,
        endpoint,
        slot_bytes: int,
        num_slots: int,
        *,
        device="cuda:0",
        role: str = "source",
    ):
        if slot_bytes <= 0 or num_slots <= 0:
            raise ValueError("slot_bytes and num_slots must be positive")
        self.slot_bytes = align_up(slot_bytes, ALIGN_BYTES)
        self.num_slots = num_slots
        super().__init__(endpoint, self.slot_bytes * num_slots, device=device, role=role)
        self._free: queue.Queue[int] = queue.Queue(maxsize=num_slots)
        self._in_use: set[int] = set()
        self._lock = threading.Lock()
        for idx in range(num_slots):
            self._free.put(idx)

    def acquire_slot(self, timeout: float = 120.0) -> tuple[int, int, torch.Tensor]:
        if self.quarantined or self._closed:
            raise RuntimeError("cannot acquire from a closed or quarantined ring arena")
        try:
            idx = self._free.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError("timed out waiting for a free staging ring slot") from exc
        with self._lock:
            self._in_use.add(idx)
        offset = idx * self.slot_bytes
        return idx, offset, self.slice(offset, self.slot_bytes)

    def release_slot(self, slot_idx: int) -> None:
        with self._lock:
            if slot_idx not in self._in_use:
                raise ValueError(f"ring slot {slot_idx} is not currently acquired")
            self._in_use.remove(slot_idx)
        self._free.put(slot_idx)

    @property
    def in_flight_slots(self) -> int:
        with self._lock:
            return len(self._in_use)
