"""The plug-in interface. A reasoner joins the framework by implementing two classes.

    class MyBackend(Backend):
        name = "mine"
        def session(self, program, *, cache=False) -> Session: ...
        def version(self) -> str: ...

    class MySession(Session):
        def probabilities(self, query, targets) -> list[float]: ...   # exact or approximate inference
        def train_step(self, goals) -> float: ...                      # optional: learn from target statements

The framework hands the backend a `Program`: rules in the backend's own language, `Binding`s (relation + rows or frozen
distributions + network) and facts read from the graph, all as neutral `logic` terms. The backend translates them
into its own syntax; the graph side (relations, retrieval, checks, publication) is shared by every backend.
Register a backend with `register(MyBackend())` or `rdf_nesy.backends.register`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from ..logic import Atom
from ..program import Program


class Session(ABC):
    """A program loaded into a reasoner, with its networks and inputs."""

    @abstractmethod
    def probabilities(self, query: Atom, targets: Sequence[Atom]) -> list[float]:
        """Solve `query` (it may contain variables) and return the probability of each ground target, 0 if not derived."""

    def train_step(self, goals: Sequence[Atom]) -> float:
        """One optimiser step that raises the probability of each goal statement; returns the loss."""
        raise NotImplementedError(f"{type(self).__name__} does not train")

    def train(self) -> None:
        """Put the networks in training mode."""

    def eval(self) -> None:
        """Put the networks in evaluation mode."""


class Backend(ABC):
    name: str = ""

    @abstractmethod
    def session(self, program: Program, *, cache: bool = False) -> Session:
        """Load a program. `cache` lets the backend reuse compiled circuits across repeated queries."""

    def version(self) -> str:
        return "unknown"
