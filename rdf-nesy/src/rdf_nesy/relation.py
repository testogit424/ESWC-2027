"""Neural relations: which graph resources a network predicts for, from which features, into which RDF terms.

A `NeuralRelation` states the first three mapping decisions once, for every backend:

C1  one prediction per anchor: the `anchor` pattern binds the resources (one row, one choice per IRI, however often
    the IRI occurs later);
C2  outputs are RDF terms: `outputs` lists them in the network's output order, and `constants` names them in the
    reasoner;
C3  the training target is a graph statement: the object of `label` on the anchor, one of the outputs.

`fetch` retrieves the rows by SPARQL. The default `pivot` query asks for one row per (anchor, property) and assembles
the matrix in NumPy; `star` asks for one row per anchor with one variable per feature, as Kolibrie lowers its own
programs. External stores plan wide star joins very slowly (pyoxigraph 0.5 needed 12 s for 160 patterns over ten
resources), so `pivot` is the default.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .terms import XSD_INTEGER, compact, datatype, is_iri, lexical, prologue

SHAPES = ("pivot", "star")


@dataclass(frozen=True)
class NeuralRelation:
    name: str                       # predicate in the reasoner, e.g. "digit"
    anchor: str                     # SPARQL group pattern binding ?{variable}, e.g. "?sample mnist:split mnist:train ."
    features: tuple[str, ...]       # property IRIs, in network input order
    outputs: tuple[str, ...]        # N-Triples terms, in network output order
    label: str | None = None        # property IRI whose object is the training target
    variable: str = "sample"
    network: str | None = None      # the network's name in the reasoner; default "<name>_net"
    symbols: tuple | None = None    # the outputs' constants in the reasoner; default from the terms
    prefixes: dict = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "features", tuple(self.features))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError(f"{self.name}: the outputs contain a duplicate term")
        if len(set(self.features)) != len(self.features):
            raise ValueError(f"{self.name}: the features contain a duplicate property")
        if self.symbols is not None and len(self.symbols) != len(self.outputs):
            raise ValueError(f"{self.name}: {len(self.symbols)} symbols for {len(self.outputs)} outputs")

    @property
    def network_name(self) -> str:
        return self.network or f"{self.name}_net"

    def selecting(self, anchor: str, *, label: str | None = None) -> "NeuralRelation":
        """The same relation over other anchors, e.g. the evaluation split instead of the training split."""
        return replace(self, anchor=anchor, label=label)

    # --- C2: outputs <-> reasoner constants ------------------------------------------------------------------------
    def constants(self) -> tuple:
        """xsd:integer outputs become integers, IRIs their lower-cased local name, other literals their text."""
        if self.symbols is not None:
            return tuple(self.symbols)
        values = []
        for term in self.outputs:
            if datatype(term) == XSD_INTEGER:
                values.append(int(lexical(term)))
            elif is_iri(term):
                local = lexical(term).rstrip("/#").replace("#", "/").rsplit("/", 1)[-1]
                values.append(local[:1].lower() + local[1:])
            else:
                values.append(lexical(term))
        if len(set(values)) != len(values):
            raise ValueError(f"{self.name}: two outputs map to the same constant; pass symbols")
        return tuple(values)

    def output_index(self, value: str) -> int:
        """Position of an output given its lexical value (as SPARQL returns it)."""
        index = self._lexical_index().get(value)
        if index is None:
            raise ValueError(f"{self.name}: {value!r} is not one of the declared outputs")
        return index

    def _lexical_index(self):
        cache = self.__dict__.get("_lex")
        if cache is None:
            cache = {lexical(term): k for k, term in enumerate(self.outputs)}
            object.__setattr__(self, "_lex", cache)
        return cache

    # --- SPARQL ----------------------------------------------------------------------------------------------------
    def pivot_query(self) -> str:
        v = self.variable
        return (f"{prologue(self.prefixes)}SELECT ?{v} ?property ?value WHERE {{\n    {self.anchor}\n"
                f"    ?{v} ?property ?value .\n}}")

    def star_query(self, labels: bool = False) -> str:
        v = self.variable
        names = " ".join(f"?f{j}" for j in range(len(self.features)))
        patterns = "\n    ".join(f"?{v} {compact(p, self.prefixes)} ?f{j} ." for j, p in enumerate(self.features))
        label = f"\n    ?{v} {compact(self.label, self.prefixes)} ?label ." if labels else ""
        return (f"{prologue(self.prefixes)}SELECT ?{v} {names}{' ?label' if labels else ''} WHERE {{\n"
                f"    {self.anchor}\n    {patterns}{label}\n}}")

    def fetch(self, store, *, labels: bool = False, shape: str = "pivot") -> "Rows":
        """The anchors (sorted by IRI), their feature matrix and, when asked, their targets as output indices."""
        if labels and not self.label:
            raise ValueError(f"{self.name}: no label property declared")
        if shape == "pivot":
            return self._from_pivot(store.columns(self.pivot_query()), labels)
        if shape == "star":
            return self._from_star(store.select(self.star_query(labels)), labels)
        raise ValueError(f"Unknown query shape {shape}; choose one of {', '.join(SHAPES)}")

    def _from_star(self, rows, labels):
        rows = sorted(rows, key=lambda row: row[0])
        width = len(self.features)
        features = np.array([[float(v) for v in row[1:1 + width]] for row in rows],
                            dtype=np.float64).reshape(len(rows), width)
        targets = [self.output_index(row[1 + width]) for row in rows] if labels else None
        return Rows(self, [row[0] for row in rows], features, targets)

    def _from_pivot(self, columns, labels):
        anchors, props, values = columns if columns else ([], [], [])
        anchor_id, prop_id = {}, {}
        aid = np.fromiter((anchor_id.setdefault(x, len(anchor_id)) for x in anchors), dtype=np.int64, count=len(anchors))
        pid = np.fromiter((prop_id.setdefault(x, len(prop_id)) for x in props), dtype=np.int64, count=len(props))
        column = {feature: j for j, feature in enumerate(self.features)}
        LABEL, OTHER = -1, -2
        role = np.array([column.get(p, LABEL if p == self.label else OTHER) for p in prop_id], dtype=np.int64)
        col = role[pid] if len(pid) else pid
        values = np.asarray(values, dtype=object)
        is_feature = col >= 0
        width = len(self.features)
        names = list(anchor_id)
        count = np.bincount(aid[is_feature] * width + col[is_feature], minlength=len(names) * width).reshape(-1, width)
        if count.size and (count != 1).any():
            k, j = map(int, np.argwhere(count != 1)[0])
            # A star join would silently drop a resource with a missing feature; refuse instead.
            raise ValueError(f"{names[k]} has {int((count[k] > 0).sum())} of {width} feature properties"
                             + (f" ({self.features[j]} given {int(count[k, j])} times)" if count[k, j] > 1 else ""))
        features = np.empty((len(names), width), dtype=np.float64)
        features[aid[is_feature], col[is_feature]] = values[is_feature].astype(np.float64)
        order = sorted(range(len(names)), key=names.__getitem__)
        ordered = [names[k] for k in order]
        features = features[order] if names else features
        if not labels:
            return Rows(self, ordered, features, None)
        target = {}
        for k, value in zip(aid[col == LABEL].tolist(), values[col == LABEL].tolist()):
            if target.setdefault(k, value) != value:
                raise ValueError(f"{names[k]} has two different {self.label} values")
        missing = [names[k] for k in order if k not in target]
        if missing:
            raise ValueError(f"{len(missing)} resources have no {self.label}, e.g. {missing[0]}")
        return Rows(self, ordered, features, [self.output_index(target[k]) for k in order])


@dataclass
class Rows:
    relation: NeuralRelation
    anchors: list            # IRIs, sorted; an IRI's position is its input key (C1)
    features: np.ndarray     # float64, one row per anchor, columns in relation.features order
    targets: list | None     # output index per anchor, from relation.label, when fetched

    def key(self) -> dict:
        return {anchor: k for k, anchor in enumerate(self.anchors)}

    def __len__(self):
        return len(self.anchors)
