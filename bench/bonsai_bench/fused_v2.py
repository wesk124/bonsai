"""Triton v2 batched & vectorized GPU KV codec, byte-compatible with bonsai-torch-packed-v1.

Key improvements over triton_packed_v1 (fused.py) while preserving exact wire bytes
and bit-identical reconstructed BF16/FP32 tensors:
  1. Group-centric vectorized decode (_decode_v2_batched): loads FP16 scale/offset
     once per group (32x-128x fewer metadata loads) and reads packed INT4 bytes once
     via tl.join/reshape with coalesced output stores (register transpose for K).
  2. Gather-free vectorized INT4 packing (_encode_v2_batched): uses tl.split on
     [R, G // 2, 2] instead of tl.gather for power-of-two even group sizes (e.g. G=32).
  3. 2D batched multi-layer dispatch: collapses 2 * num_layers (72 for Qwen3-4B)
     Python kernel launches into 1 batched launch per compatible tensor group (2 total
     for uniform K/V precisions).
  4. Zero-allocation encode_cache_into + per-layer-group encode/decode helpers for
     persistent RDMA arenas and overlapped chunk/layer streaming.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .codecs import HEAD_DIM, TOKEN, Precision, QuantParams
from .fused import (
    _check,
    _cuda,
    _decode as _decode_v1,
    _description,
    _encode as _encode_v1,
    _load_half,
    _raw_decode as _raw_decode_v1,
    _raw_encode as _raw_encode_v1,
)
from .kv import _layers
from .packed import PackedCache, _DTYPES, _validate_buffer

BACKEND = "triton_packed_v2"
_RUNTIME_BATCHED = ["T", "H", "S0", "S1", "S2", "S3", "NG", "SC", "QB", "N"]

_TL_DTYPES = {
    "bfloat16": tl.bfloat16,
    "float16": tl.float16,
    "float32": tl.float32,
    "float64": tl.float64,
}


def _is_pow2_even(g: int) -> bool:
    return g >= 2 and (g & (g - 1)) == 0


@triton.jit(do_not_specialize=_RUNTIME_BATCHED)
def _encode_v2_batched(
    Ptrs, Offs, B, Error,
    T, H, S0, S1, S2, S3, NG, SC, QB, N,
    D: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
    BITS: tl.constexpr, SYM: tl.constexpr, TOKEN_AXIS: tl.constexpr,
    DTYPE: tl.constexpr, META_ALIGNED: tl.constexpr,
):
    """Batched 2D-grid fused quantize+pack for power-of-two even group sizes G.

    Grid: (programs_per_tensor, num_tensors).
    Preserves exact FP32 reciprocal scale rounding, ties-to-even quantization,
    edge padding, and low-nibble-first INT4 packing of bonsai-torch-packed-v1.
    """
    layer = tl.program_id(1)
    x_ptr = tl.cast(tl.load(Ptrs + layer), tl.pointer_type(DTYPE))
    OFF = tl.load(Offs + layer)

    rr = tl.arange(0, R)
    cc = tl.arange(0, G)
    if TOKEN_AXIS:
        # Coalesced [token, channel] loads; wire groups are [channel, token].
        tiles = tl.cdiv(D, R)
        pid = tl.program_id(0)
        channel = (pid % tiles) * R + rr
        rest = pid // tiles
        tg, bh = rest % NG, rest // NG
        gi = (bh * D + channel) * NG + tg
        valid = channel < D
        token = tl.minimum(tg * G + cc, T - 1)
        offset = (bh // H) * S0 + (bh % H) * S1 + token[:, None] * S2 + channel[None, :] * S3
        x = tl.load(x_ptr + offset, valid[None, :], other=0).to(tl.float32).trans()
    else:
        gi = tl.program_id(0) * R + rr
        valid = gi < SC
        bh = gi // (T * NG)
        token = (gi // NG) % T
        channel = tl.minimum((gi % NG)[:, None] * G + cc[None, :], D - 1)
        offset = (bh // H)[:, None] * S0 + (bh % H)[:, None] * S1 + token[:, None] * S2 + channel * S3
        x = tl.load(x_ptr + offset, valid[:, None], other=0).to(tl.float32)

    active = valid[:, None]
    bad_input = tl.sum(tl.sum((active & ~(tl.abs(x) < float("inf"))).to(tl.int32), 1), 0)
    if SYM:
        maxq: tl.constexpr = (1 << (BITS - 1)) - 1
        bound = tl.max(tl.abs(x), 1)
        inverse = tl.full((R,), 1.0 / maxq, tl.float32)
        scale = (bound * inverse).to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
        z = tl.full((R,), 0.0, tl.float32)
    else:
        maxq: tl.constexpr = (1 << BITS) - 1
        low = tl.min(x, 1)
        high = tl.max(x, 1)
        inverse = tl.full((R,), 1.0 / maxq, tl.float32)
        scale = ((high - low) * inverse).to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
        z = low.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)

    bad_meta = tl.sum((valid & (~(tl.abs(scale) < float("inf")) | ~(tl.abs(z) < float("inf")))).to(tl.int32), 0)
    if bad_input | bad_meta:
        tl.atomic_or(Error, tl.where(bad_input != 0, 1, 0) | tl.where(bad_meta != 0, 2, 0))

    safe = tl.where(scale == 0, 1.0, scale)
    if SYM:
        q = libdevice.nearbyint(tl.div_rn(x, safe[:, None]))
        q = tl.minimum(tl.maximum(q, -maxq), maxq)
    else:
        q = libdevice.nearbyint(tl.div_rn(x - z[:, None], safe[:, None]))
        q = tl.minimum(tl.maximum(q, 0), maxq)
    q = tl.where(active & (scale[:, None] != 0), q, 0).to(tl.int32)

    if BITS == 8:
        tl.store(B + OFF + gi[:, None] * G + cc[None, :], q.to(tl.uint8), active)
    else:
        # Gather-free vectorized low/high nibble packing via reshape + split.
        lowq, highq = tl.split(q.reshape((R, G // 2, 2)))
        packed = (lowq & 15) | ((highq & 15) << 4)
        pair = tl.arange(0, G // 2)
        tl.store(B + OFF + gi[:, None] * (G // 2) + pair[None, :], packed.to(tl.uint8), valid[:, None])

    sbits = scale.to(tl.float16).to(tl.uint16, bitcast=True)
    if META_ALIGNED:
        s_ptr = (B + OFF + QB).to(tl.pointer_type(tl.uint16))
        tl.store(s_ptr + gi, sbits, valid)
        if not SYM:
            zbits = z.to(tl.float16).to(tl.uint16, bitcast=True)
            z_ptr = (B + OFF + QB + SC * 2).to(tl.pointer_type(tl.uint16))
            tl.store(z_ptr + gi, zbits, valid)
    else:
        tl.store(B + OFF + QB + gi * 2, sbits.to(tl.uint8), valid)
        tl.store(B + OFF + QB + gi * 2 + 1, (sbits >> 8).to(tl.uint8), valid)
        if not SYM:
            zbits = z.to(tl.float16).to(tl.uint16, bitcast=True)
            tl.store(B + OFF + QB + SC * 2 + gi * 2, zbits.to(tl.uint8), valid)
            tl.store(B + OFF + QB + SC * 2 + gi * 2 + 1, (zbits >> 8).to(tl.uint8), valid)


@triton.jit(do_not_specialize=_RUNTIME_BATCHED)
def _decode_v2_batched(
    Ptrs, Offs, B, Error,
    T, H, NG, SC, QB, N,
    D: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
    BITS: tl.constexpr, SYM: tl.constexpr, TOKEN_AXIS: tl.constexpr,
    DTYPE: tl.constexpr, META_ALIGNED: tl.constexpr,
):
    """Batched 2D-grid group-centric vectorized unpack+dequantize.

    Loads FP16 scale/zero once per group and packed INT4 bytes once coalesced.
    For TOKEN_AXIS=True (K), transposes [R_channels, G_tokens] -> [G_tokens, R_channels]
    in registers so output HBM stores are 100% coalesced along channels.
    """
    layer = tl.program_id(1)
    y_ptr = tl.cast(tl.load(Ptrs + layer), tl.pointer_type(DTYPE))
    OFF = tl.load(Offs + layer)

    rr = tl.arange(0, R)
    cc = tl.arange(0, G)
    if TOKEN_AXIS:
        tiles = tl.cdiv(D, R)
        pid = tl.program_id(0)
        channel = (pid % tiles) * R + rr
        rest = pid // tiles
        tg, bh = rest % NG, rest // NG
        gi = (bh * D + channel) * NG + tg
        valid = channel < D
        token = tg * G + cc
        elem_valid = valid[:, None] & (token[None, :] < T)
    else:
        gi = tl.program_id(0) * R + rr
        valid = gi < SC
        bh = gi // (T * NG)
        token = (gi // NG) % T
        dg = gi % NG
        channel = dg[:, None] * G + cc[None, :]
        elem_valid = valid[:, None] & (channel < D)

    safe_gi = tl.where(valid, gi, 0)
    if META_ALIGNED:
        s_ptr = (B + OFF + QB).to(tl.pointer_type(tl.uint16))
        scale = tl.load(s_ptr + safe_gi, valid, other=0).to(tl.float16, bitcast=True).to(tl.float32)
        if SYM:
            z = tl.full((R,), 0.0, tl.float32)
        else:
            z_ptr = (B + OFF + QB + SC * 2).to(tl.pointer_type(tl.uint16))
            z = tl.load(z_ptr + safe_gi, valid, other=0).to(tl.float16, bitcast=True).to(tl.float32)
    else:
        scale = _load_half(B, OFF + QB + safe_gi * 2)
        if SYM:
            z = tl.full((R,), 0.0, tl.float32)
        else:
            z = _load_half(B, OFF + QB + SC * 2 + safe_gi * 2)

    bad = valid & (~(tl.abs(scale) < float("inf")) | ~(tl.abs(z) < float("inf")))
    if tl.sum(bad.to(tl.int32), 0):
        tl.atomic_or(Error, 2)

    if BITS == 4:
        pair = tl.arange(0, G // 2)
        packed = tl.load(B + OFF + safe_gi[:, None] * (G // 2) + pair[None, :], valid[:, None], other=0).to(tl.int32)
        low = packed & 15
        high = (packed >> 4) & 15
        code = tl.join(low, high).reshape((R, G))
    else:
        code = tl.load(B + OFF + safe_gi[:, None] * G + cc[None, :], valid[:, None], other=0).to(tl.int32)

    if SYM:
        code = tl.where(code >= (1 << (BITS - 1)), code - (1 << BITS), code)

    # Keep multiply and add separate (enable_fp_fusion=False) to match reference bits.
    out = code.to(tl.float32) * scale[:, None]
    if not SYM:
        out = out + z[:, None]

    if TOKEN_AXIS:
        out_t = out.trans()
        y_off = (bh * T + token[:, None]) * D + channel[None, :]
        tl.store(y_ptr + y_off, out_t, elem_valid.trans())
    else:
        y_off = (bh[:, None] * T + token[:, None]) * D + channel
        tl.store(y_ptr + y_off, out, elem_valid)


@triton.jit(do_not_specialize=["N"])
def _raw_encode_batched(
    Ptrs, Offs, B, N,
    E: tl.constexpr, BLOCK: tl.constexpr, DTYPE: tl.constexpr, ALIGNED: tl.constexpr,
):
    layer = tl.program_id(1)
    x_ptr = tl.cast(tl.load(Ptrs + layer), tl.pointer_type(DTYPE))
    OFF = tl.load(Offs + layer)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x_ptr + i, i < N, other=0)
    if ALIGNED:
        out = (B + OFF).to(tl.pointer_type(DTYPE))
        tl.store(out + i, value, i < N)
    else:
        if E == 2:
            raw = value.to(tl.uint16, bitcast=True)
        elif E == 4:
            raw = value.to(tl.uint32, bitcast=True)
        else:
            raw = value.to(tl.uint64, bitcast=True)
        for byte in tl.static_range(E):
            tl.store(B + OFF + i * E + byte, (raw >> (byte * 8)).to(tl.uint8), i < N)


@triton.jit(do_not_specialize=["N"])
def _raw_decode_batched(
    Ptrs, Offs, B, N,
    E: tl.constexpr, BLOCK: tl.constexpr, DTYPE: tl.constexpr, ALIGNED: tl.constexpr,
):
    layer = tl.program_id(1)
    y_ptr = tl.cast(tl.load(Ptrs + layer), tl.pointer_type(DTYPE))
    OFF = tl.load(Offs + layer)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if ALIGNED:
        src = (B + OFF).to(tl.pointer_type(DTYPE))
        tl.store(y_ptr + i, tl.load(src + i, i < N, other=0), i < N)
    else:
        if E == 2:
            raw = tl.full((BLOCK,), 0, tl.uint16)
        elif E == 4:
            raw = tl.full((BLOCK,), 0, tl.uint32)
        else:
            raw = tl.full((BLOCK,), 0, tl.uint64)
        for byte in tl.static_range(E):
            raw |= tl.load(B + OFF + i * E + byte, i < N, other=0).to(raw.dtype) << (byte * 8)
        tl.store(y_ptr + i, raw.to(DTYPE, bitcast=True), i < N)


def _row_tile_and_warps(g: int) -> tuple[int, int]:
    # Target ~1024 elements/CTA to maximize H200 coalescing without register spills.
    if g <= 32:
        return 32, 4
    if g <= 128:
        return 8, 4
    return max(1, min(4, 1024 // g)), 4


def _encode_work(work: list[tuple[torch.Tensor, dict, int]], buffer: torch.Tensor, device: torch.device) -> None:
    quantized = any(m["bits"] != 16 for _, m, _ in work)
    error = torch.zeros((), dtype=torch.int32, device=device) if quantized else None

    # Group tensors that share shape, strides, dtype, and codec params for 2D batched launch.
    raw_groups: dict[tuple, list[tuple[torch.Tensor, dict, int]]] = defaultdict(list)
    quant_groups: dict[tuple, list[tuple[torch.Tensor, dict, int]]] = defaultdict(list)
    fallbacks: list[tuple[torch.Tensor, dict, int]] = []

    base_ptr = buffer.data_ptr()
    for x, m, offset in work:
        if m["bits"] == 16:
            if x.is_contiguous():
                aligned = (base_ptr + offset) % x.element_size() == 0
                key = (m["dtype"], x.numel(), x.element_size(), aligned)
                raw_groups[key].append((x, m, offset))
            else:
                fallbacks.append((x, m, offset))
        else:
            g = m["group_size"]
            if _is_pow2_even(g):
                meta_aligned = ((base_ptr + offset + m["quant_bytes"]) % 2 == 0)
                key = (
                    tuple(m["shape"]),
                    tuple(x.stride()),
                    m["dtype"],
                    m["bits"],
                    m["symmetric"],
                    m["axis"],
                    g,
                    m["scale_count"],
                    m["quant_bytes"],
                    meta_aligned,
                )
                quant_groups[key].append((x, m, offset))
            else:
                fallbacks.append((x, m, offset))

    for (dtype_name, numel, elem_size, aligned), items in raw_groups.items():
        ptrs = torch.tensor([x.data_ptr() for x, _, _ in items], dtype=torch.int64, device=device)
        offs = torch.tensor([off for _, _, off in items], dtype=torch.int64, device=device)
        grid = (triton.cdiv(numel, 1024), len(items))
        _raw_encode_batched[grid](ptrs, offs, buffer, numel, elem_size, 1024, _TL_DTYPES[dtype_name], aligned)

    for key, items in quant_groups.items():
        (b, h, t, d), strides, dtype_name, bits, sym, axis, g, sc, qb, meta_aligned = key
        token_axis = axis == TOKEN
        ng = triton.cdiv(t if token_axis else d, g)
        r, warps = _row_tile_and_warps(g)
        programs = b * h * ng * triton.cdiv(d, r) if token_axis else triton.cdiv(sc, r)
        ptrs = torch.tensor([x.data_ptr() for x, _, _ in items], dtype=torch.int64, device=device)
        offs = torch.tensor([off for _, _, off in items], dtype=torch.int64, device=device)
        grid = (programs, len(items))
        _encode_v2_batched[grid](
            ptrs, offs, buffer, error,
            t, h, *strides, ng, sc, qb, b * h * t * d,
            d, g, r, bits, sym, token_axis, _TL_DTYPES[dtype_name], meta_aligned,
            num_warps=warps,
            enable_fp_fusion=False,
        )

    for x, m, offset in fallbacks:
        b, h, t, d = m["shape"]
        if m["bits"] == 16:
            _raw_encode_v1[(triton.cdiv(x.numel(), 1024),)](
                x, buffer, t, h, *x.stride(), offset, x.numel(), d, x.element_size(), 1024, x.is_contiguous()
            )
        else:
            g, sc = m["group_size"], m["scale_count"]
            ng = triton.cdiv(t if m["axis"] == TOKEN else d, g)
            r = 8
            programs = b * h * ng * triton.cdiv(d, r) if m["axis"] == TOKEN and g % 2 == 0 else triton.cdiv(sc, r)
            _encode_v1[(programs,)](
                x, buffer, error, t, h, *x.stride(), ng, sc, m["quant_bytes"], offset, x.numel(),
                d, g, triton.next_power_of_2(g), r, m["bits"], m["symmetric"], m["axis"] == TOKEN,
                enable_fp_fusion=False,
            )

    if quantized:
        _check(error)


def _decode_work(work: list[tuple[dict, int]], buffer: torch.Tensor, target: torch.device) -> list[torch.Tensor]:
    quantized = any(m["bits"] != 16 for m, _ in work)
    error = torch.zeros((), dtype=torch.int32, device=target) if quantized else None
    tensors: list[torch.Tensor] = [
        torch.empty(m["shape"], dtype=_DTYPES[m["dtype"]], device=target) for m, _ in work
    ]

    raw_groups: dict[tuple, list[tuple[torch.Tensor, dict, int]]] = defaultdict(list)
    quant_groups: dict[tuple, list[tuple[torch.Tensor, dict, int]]] = defaultdict(list)
    fallbacks: list[tuple[torch.Tensor, dict, int]] = []

    base_ptr = buffer.data_ptr()
    for out, (m, offset) in zip(tensors, work):
        if m["bits"] == 16:
            aligned = (base_ptr + offset) % out.element_size() == 0
            key = (m["dtype"], out.numel(), out.element_size(), aligned)
            raw_groups[key].append((out, m, offset))
        else:
            g = m["group_size"]
            if _is_pow2_even(g):
                meta_aligned = ((base_ptr + offset + m["quant_bytes"]) % 2 == 0)
                key = (
                    tuple(m["shape"]),
                    m["dtype"],
                    m["bits"],
                    m["symmetric"],
                    m["axis"],
                    g,
                    m["scale_count"],
                    m["quant_bytes"],
                    meta_aligned,
                )
                quant_groups[key].append((out, m, offset))
            else:
                fallbacks.append((out, m, offset))

    for (dtype_name, numel, elem_size, aligned), items in raw_groups.items():
        ptrs = torch.tensor([y.data_ptr() for y, _, _ in items], dtype=torch.int64, device=target)
        offs = torch.tensor([off for _, _, off in items], dtype=torch.int64, device=target)
        grid = (triton.cdiv(numel, 1024), len(items))
        _raw_decode_batched[grid](ptrs, offs, buffer, numel, elem_size, 1024, _TL_DTYPES[dtype_name], aligned)

    for key, items in quant_groups.items():
        (b, h, t, d), dtype_name, bits, sym, axis, g, sc, qb, meta_aligned = key
        token_axis = axis == TOKEN
        ng = triton.cdiv(t if token_axis else d, g)
        r, warps = _row_tile_and_warps(g)
        programs = b * h * ng * triton.cdiv(d, r) if token_axis else triton.cdiv(sc, r)
        ptrs = torch.tensor([y.data_ptr() for y, _, _ in items], dtype=torch.int64, device=target)
        offs = torch.tensor([off for _, _, off in items], dtype=torch.int64, device=target)
        grid = (programs, len(items))
        _decode_v2_batched[grid](
            ptrs, offs, buffer, error,
            t, h, ng, sc, qb, b * h * t * d,
            d, g, r, bits, sym, token_axis, _TL_DTYPES[dtype_name], meta_aligned,
            num_warps=warps,
            enable_fp_fusion=False,
        )

    for out, m, offset in fallbacks:
        b, h, t, d = m["shape"]
        if m["bits"] == 16:
            _raw_decode_v1[(triton.cdiv(out.numel(), 1024),)](
                buffer, out, offset, out.numel(), out.element_size(), 1024, base_ptr % out.element_size() == 0
            )
        else:
            g = m["group_size"]
            ng = triton.cdiv(t if m["axis"] == TOKEN else d, g)
            _decode_v1[(triton.cdiv(out.numel(), 1024),)](
                buffer, out, error, t, h, ng, m["scale_count"], m["quant_bytes"], offset, out.numel(),
                d, g, m["bits"], m["symmetric"], m["axis"] == TOKEN, 1024,
                enable_fp_fusion=False,
            )

    if quantized:
        _check(error)
    return tensors


def encode_cache(cache: Any, precision: Precision) -> PackedCache:
    return encode_cache_into(cache, precision, None)


def encode_cache_into(cache: Any, precision: Precision, destination: torch.Tensor | None) -> PackedCache:
    pairs = list(_layers(cache))
    return encode_layers_into(pairs, list(range(len(pairs))), precision, destination)


def encode_layers_into(
    layer_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    layer_indices: list[int],
    precision: Precision,
    destination: torch.Tensor | None = None,
) -> PackedCache:
    """Encode an arbitrary slice of layers (e.g., one streaming chunk) into a wire buffer."""
    if len(layer_pairs) != len(layer_indices) or not layer_pairs:
        raise ValueError("layer_pairs and layer_indices must be nonempty and equal length")
    work, layers, cursor, device = [], [], 0, None
    for idx, pair in zip(layer_indices, layer_pairs):
        codec = precision.codec_for_layer(idx)
        if codec.atom_exact:
            raise ValueError("atom-kv4-exact is not a wire codec")
        row = []
        for x, params in zip(pair, (codec.key, codec.value)):
            current = _cuda(x.device)
            if device is not None and device != current:
                raise ValueError("all KV tensors must be on the same CUDA device")
            device = current
            meta, length = _description(x.shape, str(x.dtype).removeprefix("torch."), codec.bits, params)
            row.append({"offset": cursor, "length": length, "tensor": meta})
            work.append((x, meta, cursor))
            cursor += length
        layers.append(row)
    with torch.cuda.device(device):
        if destination is None:
            buffer = torch.empty(cursor, dtype=torch.uint8, device=device)
        else:
            if destination.dtype != torch.uint8 or destination.ndim != 1 or not destination.is_contiguous():
                raise ValueError("destination must be a contiguous 1D uint8 tensor")
            if _cuda(destination.device) != device:
                raise ValueError("destination buffer must be on the same CUDA device as the KV cache")
            if destination.numel() < cursor:
                raise ValueError(f"destination buffer ({destination.numel()} B) smaller than encoded chunk ({cursor} B)")
            buffer = destination[:cursor]
        _encode_work(work, buffer, device)
    return PackedCache(buffer, {"version": 1, "format": "bonsai-torch-packed-v1", "precision": precision.name, "layers": layers})


def decode_cache(packet: PackedCache, device: Any = None, as_legacy: bool = False):
    _validate_buffer(packet)
    if packet.metadata.get("format") != "bonsai-torch-packed-v1":
        raise ValueError("unsupported cache packet format")
    target = _cuda(packet.buffer.device if device is None else device)
    work, cursor = [], 0
    for layer in packet.metadata["layers"]:
        if len(layer) != 2:
            raise ValueError("cache layer must contain K and V")
        for section in layer:
            m = section["tensor"]
            params = None if m["bits"] == 16 else QuantParams(m["group_size"], m["axis"], m["symmetric"])
            expected, length = _description(m["shape"], m["dtype"], m["bits"], params)
            if m != expected or section["offset"] != cursor or section["length"] != length or cursor + length > packet.buffer.numel():
                raise ValueError("invalid cache section metadata or bounds")
            work.append((m, cursor))
            cursor += length
    if cursor != packet.buffer.numel() or not work:
        raise ValueError("invalid empty cache or trailing payload bytes")
    with torch.cuda.device(target):
        buffer = packet.buffer.to(target)
        tensors = _decode_work(work, buffer, target)
    pairs = tuple(zip(tensors[::2], tensors[1::2]))
    if as_legacy:
        return pairs
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicLayer
    cache = DynamicCache()
    for k, v in pairs:
        layer = DynamicLayer()
        layer.keys, layer.values = k, v
        layer.dtype, layer.device = k.dtype, k.device
        cache.layers.append(layer)
    return cache
