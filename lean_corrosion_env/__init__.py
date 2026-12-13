"""Lean corrosion environment: predict and rank corrosion inhibitors against real measurements."""

__all__ = ["CorrosionTaskset"]


def __getattr__(name):
    # Lazy, so that the data tools work without `verifiers` installed.
    if name == "CorrosionTaskset":
        from .vf_taskset import CorrosionTaskset
        return CorrosionTaskset
    raise AttributeError(name)
