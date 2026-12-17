"""Counted TCP control and real fabric-lib GPU payload transfers.

TCP payload transport is diagnostic only. Selecting fabric-lib never falls
back to TCP, host staging, or a simulated completion.
"""
from __future__ import annotations

import json
import os
import re
import socket
import struct
import time
import torch

from .arena import RegisteredArena


def allocator_environment(*, require_fabric_compatible=False):
    """Read before CUDA initialization; reject the reproduced large-MR failure."""
    values = {key: os.environ.get(key) for key in
              ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "CUDA_MODULE_LOADING")}
    if require_fabric_compatible:
        for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
            if re.search(r"(?:^|,)\s*expandable_segments\s*:\s*True\s*(?:,|$)", values[key] or "", re.I):
                raise RuntimeError(f"{key} enables expandable_segments, which failed large GPU MR "
                                   "registration on this fabric; source scripts/native_env.sh "
                                   "before starting Python")
    return values


class FramedSocket:
    def __init__(self, sock: socket.socket, max_frame_bytes: int = 1 << 34):
        self.sock = sock
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.max_frame_bytes = max_frame_bytes
        self.sent_bytes = self.received_bytes = 0

    def send_blob(self, data: bytes) -> None:
        if len(data) > self.max_frame_bytes:
            raise ValueError("frame exceeds configured size limit")
        self.sock.sendall(struct.pack("!Q", len(data)) + data)
        self.sent_bytes += 8 + len(data)

    def _read(self, count: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < count:
            chunk = self.sock.recv(min(count - len(chunks), 8 << 20))
            if not chunk:
                raise EOFError("peer closed an incomplete frame")
            chunks.extend(chunk)
            self.received_bytes += len(chunk)
        return bytes(chunks)

    def recv_blob(self) -> bytes:
        length, = struct.unpack("!Q", self._read(8))
        if length > self.max_frame_bytes:
            raise ValueError("peer frame exceeds configured size limit")
        return self._read(length)

    def send_json(self, value: dict) -> None:
        self.send_blob(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())

    def recv_json(self) -> dict:
        value = json.loads(self.recv_blob())
        if not isinstance(value, dict):
            raise ValueError("control frame must be a JSON object")
        if value.get("kind") == "error":
            raise RuntimeError("receiver: " + value["error"])
        return value

    @property
    def total_bytes(self):
        return self.sent_bytes + self.received_bytes


def validate_buffer(buffer: torch.Tensor, *, cuda: bool = False):
    if buffer.dtype != torch.uint8 or buffer.ndim != 1 or not buffer.is_contiguous():
        raise ValueError("transport requires contiguous one-dimensional uint8")
    if cuda and buffer.device.type != "cuda":
        raise ValueError("fabric-lib benchmark requires a CUDA buffer; no host fallback")
    if not buffer.numel():
        raise ValueError("cannot register an empty buffer")


class FabricPayload:
    """A thin wrapper around Bonsai's Rust fabric-lib adapter.

    All tensor storage stays alive through completion. The receiver arms its
    immediate before publishing the remote memory descriptor. When arena_bytes > 0,
    a single aligned CUDA arena is registered once at startup to avoid per-request
    ibv_reg_mr / ibv_dereg_mr latency.
    """
    name = "fabric-lib"

    def __init__(self, cuda_device: int, nets_per_gpu: int = 1, timeout: float = 120,
                 *, arena_bytes: int = 0, arena_role: str = "source"):
        import os
        try:
            import bonsai
            endpoint = bonsai.FabricEndpoint
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("fabric-lib requested but Bonsai FabricEndpoint is unavailable; "
                               "build crates/bonsai-py with --features fabric") from exc
        cpus = sorted(os.sched_getaffinity(0))
        self.cuda_device = cuda_device
        self.endpoint = endpoint(cuda_device, nets_per_gpu, cpus[0], cpus[-1])
        self.timeout = timeout
        self.registered_bytes = 0
        self.quarantine = []
        self.arena: RegisteredArena | None = None
        if arena_bytes > 0:
            self.arena = RegisteredArena(
                self.endpoint, arena_bytes, device=f"cuda:{cuda_device}", role=arena_role
            )
            self.registered_bytes += self.arena.capacity_bytes

    @property
    def arena_mode(self) -> str:
        return "persistent" if self.arena is not None else "per_request"

    @property
    def arena_descriptor_hex(self) -> str | None:
        return self.arena.descriptor_hex if self.arena is not None else None

    def close(self) -> None:
        if self.arena is not None and not self.arena.quarantined:
            cap = self.arena.capacity_bytes
            self.arena.close()
            self.registered_bytes = max(0, self.registered_bytes - cap)

    def prepare_receive(self, buffer: torch.Tensor, tag: int) -> dict:
        validate_buffer(buffer, cuda=True)
        t0 = time.perf_counter_ns()
        handle, descriptor = self.endpoint.register_sink(buffer.data_ptr(), buffer.numel())
        t1 = time.perf_counter_ns()
        try:
            self.endpoint.arm_imm(tag)
        except Exception:
            self.endpoint.unregister(handle)
            raise
        t2 = time.perf_counter_ns()
        self.registered_bytes += buffer.numel()
        return {
            "handle": handle,
            "descriptor": bytes(descriptor).hex(),
            "tag": tag,
            "persistent": False,
            "sink_register_ms": (t1 - t0) / 1e6,
            "arm_imm_ms": (t2 - t1) / 1e6,
        }

    def prepare_receive_arena(self, length: int, tag: int, *, dst_offset: int = 0) -> tuple[torch.Tensor, dict]:
        if self.arena is None or self.arena.descriptor_hex is None:
            raise RuntimeError("persistent sink arena is not initialized")
        view = self.arena.slice(dst_offset, length)
        t0 = time.perf_counter_ns()
        self.endpoint.arm_imm(tag)
        t1 = time.perf_counter_ns()
        grant = {
            "handle": self.arena.handle,
            "descriptor": self.arena.descriptor_hex,
            "tag": tag,
            "dst_offset": dst_offset,
            "persistent": True,
            "sink_register_ms": 0.0,
            "arm_imm_ms": (t1 - t0) / 1e6,
        }
        return view, grant

    def wait_receive(self, grant: dict):
        self.endpoint.wait_imm(grant["tag"], self.timeout)

    def release_receive(self, grant: dict, length: int) -> float:
        if grant.get("persistent"):
            return 0.0
        t0 = time.perf_counter_ns()
        self.endpoint.unregister(grant["handle"])
        t1 = time.perf_counter_ns()
        self.registered_bytes -= length
        return (t1 - t0) / 1e6

    def send(self, buffer: torch.Tensor, grant: dict) -> dict:
        validate_buffer(buffer, cuda=True)
        dst_offset = int(grant.get("dst_offset", 0))
        descriptor = bytes.fromhex(grant["descriptor"])
        if self.arena is not None and buffer.untyped_storage().data_ptr() == self.arena.buffer.untyped_storage().data_ptr():
            src_offset = int(buffer.data_ptr() - self.arena.buffer.data_ptr())
            t0 = time.perf_counter_ns()
            try:
                self.endpoint.write_slice(
                    self.arena.handle, src_offset, descriptor, dst_offset,
                    buffer.numel(), grant["tag"], self.timeout,
                )
            except Exception:
                self.arena.quarantine()
                self.quarantine.append((self.arena.buffer, self.arena.handle))
                raise
            t1 = time.perf_counter_ns()
            return {"src_register_ms": 0.0, "rdma_write_ms": (t1 - t0) / 1e6, "src_unregister_ms": 0.0}

        t0 = time.perf_counter_ns()
        handle = self.endpoint.register_source(buffer.data_ptr(), buffer.numel())
        t1 = time.perf_counter_ns()
        self.registered_bytes += buffer.numel()
        try:
            if dst_offset == 0:
                self.endpoint.write(handle, descriptor, buffer.numel(), grant["tag"], self.timeout)
            else:
                self.endpoint.write_slice(handle, 0, descriptor, dst_offset, buffer.numel(), grant["tag"], self.timeout)
        except Exception:
            self.quarantine.append((buffer, handle))
            raise
        else:
            t2 = time.perf_counter_ns()
            self.endpoint.unregister(handle)
            t3 = time.perf_counter_ns()
            self.registered_bytes -= buffer.numel()
            return {
                "src_register_ms": (t1 - t0) / 1e6,
                "rdma_write_ms": (t2 - t1) / 1e6,
                "src_unregister_ms": (t3 - t2) / 1e6,
            }

    def send_slice(self, src_offset: int, length: int, descriptor_hex: str, dst_offset: int, tag: int | None = None) -> float:
        if self.arena is None:
            raise RuntimeError("send_slice requires a persistent arena")
        t0 = time.perf_counter_ns()
        try:
            self.endpoint.write_slice(
                self.arena.handle, src_offset, bytes.fromhex(descriptor_hex),
                dst_offset, length, tag, self.timeout,
            )
        except Exception:
            self.arena.quarantine()
            self.quarantine.append((self.arena.buffer, self.arena.handle))
            raise
        return (time.perf_counter_ns() - t0) / 1e6

    def submit_slice(self, src_offset: int, length: int, descriptor_hex: str, dst_offset: int, tag: int | None = None) -> int:
        if self.arena is None:
            raise RuntimeError("submit_slice requires a persistent arena")
        return self.endpoint.submit_write(
            self.arena.handle, src_offset, bytes.fromhex(descriptor_hex),
            dst_offset, length, tag,
        )

    def wait_write(self, ticket: int) -> None:
        try:
            self.endpoint.wait_write(ticket, self.timeout)
        except Exception:
            if self.arena is not None:
                self.arena.quarantine()
                self.quarantine.append((self.arena.buffer, self.arena.handle))
            raise

    def wait_all_writes(self, tickets: list[int]) -> None:
        try:
            self.endpoint.wait_all_writes(tickets, self.timeout)
        except Exception:
            if self.arena is not None:
                self.arena.quarantine()
                self.quarantine.append((self.arena.buffer, self.arena.handle))
            raise


class TcpDiagnosticPayload:
    name = "tcp_diagnostic"
    registered_bytes = 0
    arena = None
    arena_mode = "per_request"
    arena_descriptor_hex = None

    def close(self) -> None:
        return None

    def send(self, buffer: torch.Tensor, channel: FramedSocket) -> dict:
        validate_buffer(buffer)
        t0 = time.perf_counter_ns()
        channel.send_blob(buffer.cpu().numpy().tobytes())
        return {
            "src_register_ms": 0.0,
            "rdma_write_ms": (time.perf_counter_ns() - t0) / 1e6,
            "src_unregister_ms": 0.0,
        }

    def receive(self, length: int, channel: FramedSocket, device):
        data = channel.recv_blob()
        if len(data) != length:
            raise ValueError("TCP diagnostic payload length mismatch")
        return torch.frombuffer(bytearray(data), dtype=torch.uint8).clone().to(device)
