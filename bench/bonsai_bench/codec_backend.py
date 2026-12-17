"""Explicit, lazy selection of wire-compatible cache implementations."""
from importlib import import_module

DEFAULT_BACKEND = "pytorch_packed_v1"
BACKENDS = (DEFAULT_BACKEND, "triton_packed_v1", "triton_packed_v2")

_MODULES = {
    DEFAULT_BACKEND: "packed",
    "triton_packed_v1": "fused",
    "triton_packed_v2": "fused_v2",
}


def get_codec_backend(name=DEFAULT_BACKEND):
    """Never silently substitute an implementation in a measured run."""
    if name not in _MODULES:
        raise ValueError(f"unknown codec backend: {name}")
    return import_module(f"bonsai_bench.{_MODULES[name]}")
