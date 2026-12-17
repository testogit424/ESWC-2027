"""Scallop as a backend: renders the program as Scallop text and runs it with scallopy.

STATUS: the rendering is covered by tests; running needs `scallopy`, which is not on PyPI (install it from the Scallop
releases) and has not been run with this framework yet. Training is not implemented. Treat this module as the
starting point for the Scallop backend, not as a finished one.

Rendering of a program with a `digit` binding over two anchors and prime facts:

    type digit(usize, i32)
    rel digit = {0.1::(0, 0); 0.9::(0, 1)}          one disjunction per anchor: one choice per IRI (C1)
    rel digit = {...}
    rel prime_digit = {(2), (3), (5), (7)}
    <rules, in Scallop>

An `Input` becomes the anchor's integer id (its row, offset per binding). Scallop relations are flat, so goals and
targets must not contain compound arguments; write the rules with flat relations (e.g. `answer_sum(x, y, s)`).
"""
from __future__ import annotations

from typing import Sequence

from ..logic import Atom, Input, Var
from ..program import Program
from .base import Backend, Session


def _value(value, ids):
    if isinstance(value, Input):
        return str(ids[(value.source, value.anchor)])
    if isinstance(value, (Atom, Var)):
        raise TypeError("Scallop relations are flat: no compound terms or variables in facts and targets")
    if isinstance(value, bool):
        raise TypeError("booleans are not supported")
    if isinstance(value, (int, float)):
        return repr(value)
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def input_ids(program: Program) -> dict:
    ids, offset = {}, 0
    for b in program.bindings:
        for k, anchor in enumerate(b.data.anchors):
            ids[(b.name, anchor)] = offset + k
        offset += len(b.data.anchors)
    return ids


def render(program: Program) -> str:
    if not isinstance(program.rules, str):
        raise TypeError("Scallop rules are Scallop text")
    ids = input_ids(program)
    lines = []
    for b in program.bindings:
        if not b.frozen:
            raise NotImplementedError("the Scallop backend reasons over frozen distributions only (no training yet)")
        constants = b.relation.constants()
        kind = "i32" if all(isinstance(c, int) for c in constants) else "String"
        lines.append(f"type {b.relation.name}(usize, {kind})")
        for anchor, row in zip(b.data.anchors, b.data.probabilities):
            i = ids[(b.name, anchor)]
            facts = "; ".join(f"{float(p)!r}::({i}, {_value(c, ids)})" for c, p in zip(constants, row) if p != 0.0)
            lines.append(f"rel {b.relation.name} = {{{facts}}}")
    by_predicate = {}
    for fact in program.facts:
        by_predicate.setdefault(fact.predicate, []).append(fact)
    for predicate, facts in by_predicate.items():
        tuples = ", ".join("(" + ", ".join(_value(a, ids) for a in f.args) + ")" for f in facts)
        lines.append(f"rel {predicate} = {{{tuples}}}")
    return "\n".join(lines) + "\n" + program.rules.strip("\n") + "\n"


class ScallopSession(Session):
    def __init__(self, program: Program, provenance: str, k: int):
        try:
            import scallopy
        except ImportError as error:
            raise ImportError("the Scallop backend needs scallopy (see the Scallop releases)") from error
        self.program = program
        self.text = render(program)
        self.ids = input_ids(program)
        self.provenance, self.k = provenance, k
        self._scallopy = scallopy
        self._results = None

    def _run(self, predicates):
        context = self._scallopy.ScallopContext(provenance=self.provenance, k=self.k)
        context.add_program(self.text)
        context.run()
        return {p: {tuple(t): float(prob) for prob, t in context.relation(p)} for p in predicates}

    def probabilities(self, query: Atom, targets: Sequence[Atom]) -> list[float]:
        predicates = sorted({t.predicate for t in targets})
        if self._results is None or not set(predicates) <= set(self._results):
            self._results = self._run(predicates)
        out = []
        for t in targets:
            key = tuple(self.ids[(a.source, a.anchor)] if isinstance(a, Input) else a for a in t.args)
            out.append(self._results[t.predicate].get(key, 0.0))
        return out


class ScallopBackend(Backend):
    name = "scallop"

    def __init__(self, provenance: str = "topkproofs", k: int = 1000):
        self.provenance, self.k = provenance, k

    def session(self, program: Program, *, cache: bool = False) -> ScallopSession:
        return ScallopSession(program, self.provenance, self.k)

    def version(self) -> str:
        try:
            from importlib.metadata import version
            return f"scallopy {version('scallopy')}"
        except Exception:
            return "scallopy not installed"
