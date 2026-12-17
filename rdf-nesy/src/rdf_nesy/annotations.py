"""C4: conclusions go back into the graph as probability annotations, which SPARQL then reads.

With RDF-star (oxigraph) a conclusion is annotated as Kolibrie does it:  << ?q mnist:sum 5 >> prob:value 0.42 .
Without it (rdflib) the same statement is a standard rdf:Statement reification carrying prob:value.
"""
from __future__ import annotations

from .terms import PROB, RDF, double, iri


def publish(store, rows) -> None:
    """rows: (subject IRI, predicate IRI, object as an N-Triples term, probability)."""
    rows = list(rows)
    if not rows:
        return
    if store.rdf_star:
        body = " ".join(f"<< {iri(s)} {iri(p)} {o} >> <{PROB}value> {double(v)} ." for s, p, o, v in rows)
    else:
        body = " ".join(f"_:r{k} <{RDF}type> <{RDF}Statement> ; <{RDF}subject> {iri(s)} ; <{RDF}predicate> {iri(p)} ; "
                        f"<{RDF}object> {o} ; <{PROB}value> {double(v)} ." for k, (s, p, o, v) in enumerate(rows))
    store.update(f"INSERT DATA {{ {body} }}")


def query(predicate: str, rdf_star: bool = True) -> str:
    """The SPARQL a client runs to read the annotations of one predicate: ?s ?o ?p."""
    if rdf_star:
        return f"SELECT ?s ?o ?p WHERE {{ << ?s {iri(predicate)} ?o >> <{PROB}value> ?p . }}"
    return (f"SELECT ?s ?o ?p WHERE {{ ?r <{RDF}subject> ?s ; <{RDF}predicate> {iri(predicate)} ; "
            f"<{RDF}object> ?o ; <{PROB}value> ?p . }}")


def read(store, predicate: str) -> dict:
    """{(subject, lexical object): probability} for one predicate."""
    return {(s, o): float(p) for s, o, p in store.select(query(predicate, store.rdf_star))}
