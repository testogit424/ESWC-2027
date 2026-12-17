"""DeepProbLog as a backend.

Rendering: one neural predicate per binding, then the graph facts, then the rules (ProbLog text):

    nn(digit_net,[X],Y,[0,1,2,3,4,5,6,7,8,9]) :: digit(X,Y).
    prime_digit(2). prime_digit(3). ...
    <rules>

An `Input(source, iri)` becomes `tensor(source(k))`, where k is the IRI's position in the binding's rows, so every
mention of one IRI is one neural choice (C1). Frozen distributions are served through an identity network.
"""
from __future__ import annotations

import re
from typing import Sequence

from ..logic import Atom, Input, Var
from ..program import Program
from .base import Backend, Session

_ATOM = re.compile(r"[a-z][A-Za-z0-9_]*")


def _constant_text(value) -> str:
    if isinstance(value, bool):
        raise TypeError("booleans are not ProbLog constants")
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    return text if _ATOM.fullmatch(text) else "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _term_text(value) -> str:
    if isinstance(value, Atom):
        return value.predicate + (f"({','.join(_term_text(a) for a in value.args)})" if value.args else "")
    if isinstance(value, Var):
        return value.name
    if isinstance(value, Input):
        raise TypeError("inputs only occur in goals, not in rendered facts")
    return _constant_text(value)


def render(program: Program) -> str:
    """The ProbLog text DeepProbLog loads."""
    if not isinstance(program.rules, str):
        raise TypeError("DeepProbLog rules are ProbLog text")
    lines = []
    for b in program.bindings:
        outputs = ",".join(_constant_text(c) for c in b.relation.constants())
        lines.append(f"nn({b.relation.network_name},[X],Y,[{outputs}]) :: {b.relation.name}(X,Y).")
    if program.facts:
        lines.append(" ".join(f"{_term_text(f)}." for f in program.facts))
    return "\n" + "\n".join(lines) + "\n" + program.rules.strip("\n") + "\n"


class _TensorSource:
    def __init__(self, rows):
        import torch
        self.rows = torch.tensor(rows, dtype=torch.float64)

    def __getitem__(self, arguments):
        return self.rows[int(arguments[0])]


class DeepProbLogSession(Session):
    def __init__(self, program: Program, cache: bool):
        from deepproblog.engines import ExactEngine
        from deepproblog.model import Model
        from deepproblog.network import Network
        from deepproblog.train import TrainObject
        from torch import nn

        self.program = program
        self.cache = cache
        self.text = render(program)
        networks = []
        for b in program.bindings:
            network = Network(b.module if b.module is not None else nn.Identity(), b.relation.network_name,
                              batching=True)
            if b.optimizer is not None:
                network.optimizer = b.optimizer
            networks.append(network)
        self.model = Model(self.text, networks, load=False)
        self.model.set_engine(ExactEngine(self.model), cache=cache)
        self._keys = {}
        for b in program.bindings:
            self.model.add_tensor_source(b.name, _TensorSource(b.data.features))
            self._keys[b.name] = b.key()
        self._trainer = TrainObject(self.model)
        self._terms = {}

    def term(self, value):
        """A neutral term as a ProbLog term."""
        from problog.logic import Constant, Term, Var as PVar
        if isinstance(value, Atom):
            cached = self._terms.get(value)
            if cached is None:
                cached = Term(value.predicate, *(self.term(a) for a in value.args))
                self._terms[value] = cached
            return cached
        if isinstance(value, Input):
            keys = self._keys.get(value.source)
            if keys is None:
                raise KeyError(f"no binding named {value.source}")
            if value.anchor not in keys:
                raise KeyError(f"{value.anchor} has no row in binding {value.source}")
            return Term("tensor", Term(value.source, Constant(keys[value.anchor])))
        if isinstance(value, Var):
            return PVar(value.name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return Constant(value)
        return Term(str(value))

    def probabilities(self, query: Atom, targets: Sequence[Atom]) -> list[float]:
        from deepproblog.query import Query
        result = self.model.solve([Query(self.term(query))])[0].result
        return [float(result.get(self.term(t), 0.0)) for t in targets]

    def query(self, goal: Atom):
        """A training goal as a DeepProbLog query. With the circuit cache on, as in DeepProbLog's own MNIST example,
        its inputs become placeholders p0, p1, ... with a substitution, so one compiled circuit serves every goal of
        the same shape. A goal naming one input twice stays ground: the placeholder circuit would treat the two
        mentions as two independent choices and break C1."""
        from deepproblog.query import Query
        from problog.logic import Term
        if not self.cache:
            return Query(self.term(goal))
        inputs = []

        def collect(value):
            if isinstance(value, Input):
                inputs.append(value)
            elif isinstance(value, Atom):
                for a in value.args:
                    collect(a)
        collect(goal)
        if not inputs or len(set(inputs)) != len(inputs):
            return Query(self.term(goal))
        placeholder = {i: Term(f"p{k}") for k, i in enumerate(inputs)}

        def template(value):
            if isinstance(value, Input):
                return placeholder[value]
            if isinstance(value, Atom):
                return Term(value.predicate, *(template(a) for a in value.args))
            return self.term(value)
        return Query(template(goal), substitution={placeholder[i]: self.term(i) for i in inputs})

    def train_step(self, goals: Sequence[Atom]) -> float:
        self.model.optimizer.zero_grad()
        loss = self._trainer.get_loss([self.query(g) for g in goals], self.model.solver.semiring.cross_entropy)
        self.model.optimizer.step()
        return float(loss)

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()


class DeepProbLogBackend(Backend):
    name = "deepproblog"

    def session(self, program: Program, *, cache: bool = False) -> DeepProbLogSession:
        return DeepProbLogSession(program, cache)

    def version(self) -> str:
        try:
            from importlib.metadata import version
            return f"deepproblog {version('deepproblog')}"
        except Exception:
            return "deepproblog unknown"
