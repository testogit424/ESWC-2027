"""Triple stores behind one small interface: load N-Triples, SPARQL SELECT, SPARQL update.

oxigraph (pyoxigraph, a Rust store with RDF-star) is the default; rdflib (pure Python, no RDF-star) is the usual RDF
library in Python. Rows come back as lexical values: IRIs without brackets, literals without quotes or datatype.
Any object with the same methods can be passed wherever a store is expected.
"""
from __future__ import annotations

import csv
import io
import sys
from typing import Protocol, Sequence

STORES = ("oxigraph", "rdflib")


class Store(Protocol):
    name: str
    rdf_star: bool  # False: annotations use rdf:Statement reification instead of quoted triples

    def load(self, lines: Sequence[str]) -> None: ...
    def select(self, query: str) -> list[tuple]: ...
    def columns(self, query: str) -> list[list[str]]: ...
    def update(self, sparql: str) -> None: ...
    def __len__(self) -> int: ...
    def version(self) -> str: ...


class OxigraphStore:
    name = "oxigraph"
    rdf_star = True

    def __init__(self):
        import pyoxigraph
        self._ox = pyoxigraph
        self.store = pyoxigraph.Store()

    def load(self, lines):
        if lines:
            self.store.bulk_load("\n".join(lines).encode(), format=self._ox.RdfFormat.N_TRIPLES)

    def select(self, query):
        return [tuple(None if value is None else value.value for value in row) for row in self.store.query(query)]

    def columns(self, query):
        """A large SELECT as one list per variable, through the store's own CSV writer: much faster than one Python
        object per binding. CSV gives IRIs and literal values without brackets or quotes."""
        data = self.store.query(query).serialize(format=self._ox.QueryResultsFormat.CSV).decode("utf-8")
        reader = csv.reader(io.StringIO(data, newline=""))
        header = next(reader, None)
        rows = list(reader)
        return [list(column) for column in zip(*rows)] if rows else [[] for _ in header or []]

    def update(self, sparql):
        self.store.update(sparql)

    def __len__(self):
        return len(self.store)

    @staticmethod
    def version():
        import pyoxigraph
        return f"pyoxigraph {pyoxigraph.__version__}"


class RdflibStore:
    name = "rdflib"
    rdf_star = False

    def __init__(self):
        from rdflib import Graph
        self.graph = Graph()

    def load(self, lines):
        if lines:
            self.graph.parse(data="\n".join(lines), format="nt")

    def select(self, query):
        # rdflib's pyparsing grammar recurses once per triple pattern; wide star queries need headroom.
        sys.setrecursionlimit(max(sys.getrecursionlimit(), 100000))
        return [tuple(None if value is None else str(value) for value in row) for row in self.graph.query(query)]

    def columns(self, query):
        rows = self.select(query)
        return [list(column) for column in zip(*rows)] if rows else []

    def update(self, sparql):
        self.graph.update(sparql)

    def __len__(self):
        return len(self.graph)

    @staticmethod
    def version():
        import rdflib
        return f"rdflib {rdflib.__version__}"


def open_store(name: str = "oxigraph") -> Store:
    if name == "oxigraph":
        return OxigraphStore()
    if name == "rdflib":
        return RdflibStore()
    raise ValueError(f"Unknown store {name}; choose one of {', '.join(STORES)}")
