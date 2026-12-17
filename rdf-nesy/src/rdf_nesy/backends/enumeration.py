"""Exact inference by enumerating possible worlds, in plain Python: the reference backend.

The rules are a Python function `rules(world, facts) -> iterable of Atom`, where `world` maps every `Input` to the
output constant it takes in that world. Each anchor is one choice (C1), so a world assigns an IRI one value however
often it is mentioned. The cost is the product of the output counts, so this backend is for small problems, tests
and checking other backends; it does not train.
"""
from __future__ import annotations

import itertools
from typing import Sequence

from ..logic import Atom, Input
from ..program import Program
from .base import Backend, Session

MAX_WORLDS = 1_000_000


class EnumerationSession(Session):
    def __init__(self, program: Program):
        if not callable(program.rules):
            raise TypeError("the enumeration backend takes rules as a Python function")
        self.program = program
        choices = []
        for b in program.bindings:
            if not b.frozen:
                raise TypeError("the enumeration backend reasons over frozen distributions only")
            constants = b.relation.constants()
            for anchor, row in zip(b.data.anchors, b.data.probabilities):
                choices.append((Input(b.name, anchor), [(c, float(p)) for c, p in zip(constants, row) if p != 0.0]))
        size = 1
        for _, outcomes in choices:
            size *= max(len(outcomes), 1)
        if size > MAX_WORLDS:
            raise ValueError(f"{size} possible worlds; the enumeration backend stops at {MAX_WORLDS}")
        self.choices = choices
        self._cache = None

    def _distribution(self):
        if self._cache is None:
            totals = {}
            inputs = [i for i, _ in self.choices]
            for combination in itertools.product(*(outcomes for _, outcomes in self.choices)):
                weight = 1.0
                for _, p in combination:
                    weight *= p
                world = {i: c for i, (c, _) in zip(inputs, combination)}
                for derived in set(self.program.rules(world, self.program.facts)):
                    totals[derived] = totals.get(derived, 0.0) + weight
            self._cache = totals
        return self._cache

    def probabilities(self, query: Atom, targets: Sequence[Atom]) -> list[float]:
        totals = self._distribution()
        return [totals.get(t, 0.0) for t in targets]


class EnumerationBackend(Backend):
    name = "enumeration"

    def session(self, program: Program, *, cache: bool = False) -> EnumerationSession:
        return EnumerationSession(program)

    def version(self) -> str:
        from .. import __version__
        return f"rdf-nesy enumeration {__version__}"
