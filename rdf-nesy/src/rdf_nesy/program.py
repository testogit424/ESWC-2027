"""What a backend receives: rules in its own language, neural bindings, and facts read from the graph.

    Program(rules=..., bindings=[Binding(relation, rows, module, optimizer)], facts=graph_facts(store, query, "p"))

A `Binding` attaches a network (or frozen distributions) to a relation and to the rows it reads; its anchors give the
input keys (C1). `Conclusions` pairs reasoner atoms with the RDF statements they stand for, so answers can be
published (C2 back to RDF, C4).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .distributions import Distributions
from .logic import Atom
from .relation import NeuralRelation, Rows


@dataclass
class Binding:
    relation: NeuralRelation
    data: Rows | Distributions       # rows → network inputs; distributions → frozen predictions
    module: Any = None               # torch.nn.Module; None with Distributions (identity)
    optimizer: Any = None            # torch optimizer for training
    source: str | None = None        # name of the input source in the reasoner; default "<relation>_inputs"

    @property
    def name(self) -> str:
        return self.source or f"{self.relation.name}_inputs"

    @property
    def frozen(self) -> bool:
        return isinstance(self.data, Distributions)

    def key(self) -> dict:
        return self.data.key()


@dataclass
class Program:
    rules: Any                                  # rule text in the backend's language, or a callable (enumeration)
    bindings: Sequence[Binding] = ()
    facts: Sequence[Atom] = field(default_factory=list)

    def binding(self, name: str) -> Binding:
        for b in self.bindings:
            if b.name == name:
                return b
        raise KeyError(f"no binding named {name}")


_INT = re.compile(r"[+-]?\d+")
_FLOAT = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")


def constant(value: str):
    """A SPARQL value as a reasoner constant: integers and decimals as numbers, everything else as a symbol."""
    if value is None:
        raise ValueError("unbound value")
    if _INT.fullmatch(value):
        return int(value)
    if _FLOAT.fullmatch(value):
        return float(value)
    return value


def graph_facts(store, query: str, predicate: str, convert: Callable = constant) -> list[Atom]:
    """One fact per SPARQL solution: `SELECT ?d WHERE { mnist:primes mnist:contains ?d }` → prime_digit(2), ..."""
    return [Atom(predicate, tuple(convert(v) for v in row)) for row in sorted(store.select(query), key=str)]


@dataclass
class Conclusions:
    """Reasoner atoms and the RDF statements (subject IRI, predicate IRI, object N-Triples term) they stand for."""
    pairs: list = field(default_factory=list)

    def add(self, atom: Atom, subject: str, predicate: str, obj: str) -> None:
        self.pairs.append((atom, (subject, predicate, obj)))

    @property
    def atoms(self) -> list[Atom]:
        return [a for a, _ in self.pairs]

    def annotations(self, probabilities: Sequence[float], *, skip_zero: bool = True):
        if len(probabilities) != len(self.pairs):
            raise ValueError(f"{len(probabilities)} probabilities for {len(self.pairs)} conclusions")
        return [(s, p, o, float(v)) for (_, (s, p, o)), v in zip(self.pairs, probabilities)
                if not (skip_zero and v == 0.0)]
