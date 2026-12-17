"""A backend-neutral way to write goals, facts and conclusions; each backend translates it into its own syntax.

    Atom("digit", (Input("images", "http://mnist/img/3"), 7))     digit(<input of img/3>, 7)
    Atom("answer", (x, y, Atom("sum", (5,))))                       compound arguments, where the backend has them
    Var("A")                                                        a variable in a query

Arguments are `Input` (the network input of one anchor IRI: C1, every mention of the IRI is the same choice),
`Atom`, `Var`, int, float, or str (a symbol constant).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Input:
    source: str   # the binding (see program.Binding) whose rows hold the input
    anchor: str   # the anchor IRI


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Atom:
    predicate: str
    args: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "args", tuple(self.args))

    def __str__(self):
        return self.predicate + (f"({', '.join(map(_text, self.args))})" if self.args else "")


def atom(predicate: str, *args) -> Atom:
    return Atom(predicate, args)


def _text(value):
    if isinstance(value, Input):
        return f"input({value.source}, <{value.anchor}>)"
    if isinstance(value, Var):
        return value.name
    return str(value)


def inputs_of(value) -> list[Input]:
    """Every Input inside a term, in order of appearance."""
    if isinstance(value, Input):
        return [value]
    if isinstance(value, Atom):
        return [i for arg in value.args for i in inputs_of(arg)]
    return []
