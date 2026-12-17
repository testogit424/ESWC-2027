"""Reasoner backends and their registry.

    from rdf_nesy.backends import get_backend
    backend = get_backend("deepproblog")       # or "enumeration", "scallop", or one you registered
"""
from __future__ import annotations

from .base import Backend, Session

_FACTORIES = {}


def register(name: str, factory) -> None:
    """Make a backend available by name. `factory` is a Backend subclass or a function returning a Backend."""
    _FACTORIES[name] = factory


def get_backend(name: str, **options) -> Backend:
    if name not in _FACTORIES:
        raise ValueError(f"Unknown backend {name}; choose one of {', '.join(sorted(_FACTORIES))}")
    return _FACTORIES[name](**options)


def names() -> list[str]:
    return sorted(_FACTORIES)


def _deepproblog(**options):
    from .deepproblog import DeepProbLogBackend
    return DeepProbLogBackend(**options)


def _enumeration(**options):
    from .enumeration import EnumerationBackend
    return EnumerationBackend(**options)


def _scallop(**options):
    from .scallop import ScallopBackend
    return ScallopBackend(**options)


register("deepproblog", _deepproblog)
register("enumeration", _enumeration)
register("scallop", _scallop)

__all__ = ["Backend", "Session", "get_backend", "names", "register"]
