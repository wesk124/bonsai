"""GPU byte-compatibility and zero-allocation arena tests for triton_packed_v2."""
from __future__ import annotations

import copy
import pytest
import torch

pytest.importorskip("triton")
from bonsai_bench import fused, fused_v2, packed
from bonsai_bench.codecs import Codec, Precision, QuantParams, HEAD_DIM, TOKEN, load_precision

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")


def _assert_v2_matches_reference(cache, precision):
    ref = packed.encode_cache(cache, precision)
    v1 = fused.encode_cache(cache, precision)
    v2 = fused_v2.encode_cache(cache, precision)
    assert v2.metadata_bytes() == ref.metadata_bytes()
    assert v2.wire_nbytes == ref.wire_nbytes
    assert torch.equal(v2.buffer, ref.buffer), (precision.name, "v2 != ref")
    assert torch.equal(v2.buffer, v1.buffer), (precision.name, "v2 != v1")

    # Also check zero-allocation encode_cache_into with an offset view inside an arena.
    arena = torch.empty(ref.payload_nbytes + 512, dtype=torch.uint8, device="cuda")
    v2_into = fused_v2.encode_cache_into(cache, precision, arena[256:])
    assert v2_into.buffer.data_ptr() == arena[256:].data_ptr()
    assert torch.equal(v2_into.buffer, ref.buffer)

    expected = packed.decode_cache(ref, as_legacy=True)
    for source in (ref, v2, v2_into):
        out = fused_v2.decode_cache(source, as_legacy=True)
        for layer, ((k, v), (rk, rv)) in enumerate(zip(out, expected)):
            assert torch.equal(k, rk) and torch.equal(v, rv), precision.name
            assert k.is_contiguous() and v.is_contiguous()
            assert k.data_ptr() != cache[layer][0].data_ptr()
            assert not torch._C._is_alias_of(k, source.buffer)

    # DynamicCache ownership & subsequent update check.
    dc = fused_v2.decode_cache(v2)
    assert len(dc.layers) == len(cache)
    k0, v0 = cache[0]
    dc.update(torch.zeros_like(k0[:, :, :1, :]), torch.zeros_like(v0[:, :, :1, :]), 0)
    assert dc.layers[0].keys.shape[2] == k0.shape[2] + 1


@GPU
@pytest.mark.parametrize("precision", ["bf16", "int8", "int4", "int4-pertoken", "atom-kv4"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tail,strided", [(False, False), (True, True)])
def test_v2_full_frame_and_batched_layers_equality(precision, dtype, tail, strided):
    torch.manual_seed(81)
    t, d = (35, 35) if tail else (64, 128)
    layers = []
    for _ in range(4):
        if strided:
            k = torch.randn(2, t * 2, 3, d * 2, device="cuda", dtype=dtype)[:, ::2, :, ::2].permute(0, 2, 1, 3)
            v = torch.randn(2, 3, t * 2, d * 3, device="cuda", dtype=dtype)[:, :, ::2, ::3]
        else:
            k = torch.randn(2, 3, t, d, device="cuda", dtype=dtype)
            v = torch.randn_like(k)
        layers.append((k, v))
    _assert_v2_matches_reference(tuple(layers), load_precision(precision, head_dim=d))


@GPU
@pytest.mark.parametrize("g,axis,bits,symmetric", [(1, HEAD_DIM, 4, False), (3, HEAD_DIM, 4, True),
                                                  (3, TOKEN, 4, False), (6, TOKEN, 4, False),
                                                  (3, TOKEN, 8, True), (32, TOKEN, 8, False)])
def test_v2_odd_groups_fallback_and_mixed_precision(g, axis, bits, symmetric):
    torch.manual_seed(19)
    p = QuantParams(g, axis, symmetric)
    q = Codec("custom", bits, p, p)
    bf16 = load_precision("bf16").default
    precision = Precision("mixed", q, ((1, 2, bf16),))
    x = torch.randn(1, 1, 5, 7, device="cuda").bfloat16()
    _assert_v2_matches_reference(((x, x.transpose(-1, -2)), (x, x)), precision)


@GPU
@pytest.mark.parametrize("offset", [1, 2, 3, 7])
def test_v2_unaligned_received_buffer_views(offset):
    torch.manual_seed(99)
    x = torch.randn(1, 2, 37, 64, device="cuda", dtype=torch.bfloat16)
    for prec in ("bf16", "int8", "int4"):
        ref = packed.encode_cache(((x, x), (x, x)), load_precision(prec, head_dim=64))
        backing = torch.empty(ref.payload_nbytes + 32, dtype=torch.uint8, device="cuda")
        view = backing[offset:offset + ref.payload_nbytes]
        view.copy_(ref.buffer)
        pkt = packed.PackedCache(view, copy.deepcopy(ref.metadata))
        out = fused_v2.decode_cache(pkt, as_legacy=True)
        expected = packed.decode_cache(ref, as_legacy=True)
        for (k, v), (rk, rv) in zip(out, expected):
            assert torch.equal(k, rk) and torch.equal(v, rv)


@GPU
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 1e10])
def test_v2_invalid_input_rejected(value):
    good = torch.zeros((1, 2, 32, 64), device="cuda")
    bad = good.clone()
    bad[..., 0] = value
    with pytest.raises(ValueError, match="nonfinite|overflows"):
        fused_v2.encode_cache(((good, good), (bad, good)), load_precision("int4", head_dim=64))


@GPU
def test_v2_encode_layers_into_chunk_matches_full():
    torch.manual_seed(7)
    layers = [(torch.randn(1, 2, 48, 64, device="cuda", dtype=torch.bfloat16),
               torch.randn(1, 2, 48, 64, device="cuda", dtype=torch.bfloat16)) for _ in range(4)]
    prec = load_precision("int4", head_dim=64)
    chunk0 = fused_v2.encode_layers_into(layers[:2], [0, 1], prec)
    chunk1 = fused_v2.encode_layers_into(layers[2:], [2, 3], prec)
    ref0 = packed.encode_cache(tuple(layers[:2]), prec)
    ref1 = packed.encode_cache(tuple(layers[2:]), prec)
    assert torch.equal(chunk0.buffer, ref0.buffer)
    assert torch.equal(chunk1.buffer, ref1.buffer)
