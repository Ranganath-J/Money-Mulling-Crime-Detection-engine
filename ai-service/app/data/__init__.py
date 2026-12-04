"""Synthetic heterogeneous financial transaction graph generator for money-muling detection."""

from typing import Any

__all__ = [
    "DATASET_VERSION_PREFIX",
    "GENERATOR_VERSION",
    "MULE_PATTERNS",
    "NORMAL_ARCHETYPES",
    "generate_dataset",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import generator

        return getattr(generator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
