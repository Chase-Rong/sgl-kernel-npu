"""Ascend 950 external planner and V4 sparse attention bindings."""

from ._library import load_ops as _load_ops

__all__ = ["load_host", "load_fsa"]
_LIBRARY = "libsgl_fsa_extension.so"
_OVERRIDE = "SGLANG_NPU_FSA_EXTENSION"


def load_host():
    """Return host KV allocation, registration and transfer operators."""
    return _load_ops("sgl_hisparse_host", _LIBRARY, _OVERRIDE)


def load_fsa():
    """Return the external planner and V4 sparse attention operators."""
    return _load_ops("sgl_fsa", _LIBRARY, _OVERRIDE)
