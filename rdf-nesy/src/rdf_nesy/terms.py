"""RDF terms as N-Triples text, the one spelling every part of the framework exchanges.

An IRI is `<http://...>`, a literal `"text"` or `"text"^^<datatype>`. SPARQL results come back as lexical values (IRI
without brackets, literal without quotes or datatype), which `lexical` gives for any term.
"""
from __future__ import annotations

XSD = "http://www.w3.org/2001/XMLSchema#"
XSD_INTEGER = XSD + "integer"
XSD_DOUBLE = XSD + "double"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
PROB = "http://www.w3.org/ns/prob#"  # prob:value, the annotation Kolibrie publishes


def iri(value: str) -> str:
    return f"<{value}>"


def literal(text: str, datatype: str | None = None) -> str:
    escaped = str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return f'"{escaped}"' + (f"^^<{datatype}>" if datatype else "")


def integer(value: int) -> str:
    return literal(int(value), XSD_INTEGER)


def double(value: float) -> str:
    # repr is the shortest text that reads back as the same float, so probabilities round-trip exactly.
    return literal(repr(float(value)), XSD_DOUBLE)


def is_iri(term: str) -> bool:
    return term.startswith("<") and term.endswith(">")


def lexical(term: str) -> str:
    """The value SPARQL returns for a term: the IRI itself, or the literal's text."""
    if is_iri(term):
        return term[1:-1]
    if not term.startswith('"'):
        raise ValueError(f"not an N-Triples term: {term!r}")
    end = term.rindex('"')
    return term[1:end].replace("\\n", "\n").replace("\\r", "\r").replace('\\"', '"').replace("\\\\", "\\")


def datatype(term: str) -> str | None:
    if is_iri(term) or "^^<" not in term:
        return None
    return term[term.rindex("^^<") + 3:-1]


def compact(value: str, prefixes: dict[str, str]) -> str:
    """`mnist:p0` for http://mnist/p0 when a prefix covers it, else `<...>`."""
    for name, base in prefixes.items():
        local = value[len(base):]
        if value.startswith(base) and local and all(c.isalnum() or c in "_-" for c in local):
            return f"{name}:{local}"
    return iri(value)


def prologue(prefixes: dict[str, str]) -> str:
    return "".join(f"PREFIX {name}: <{base}>\n" for name, base in prefixes.items())
