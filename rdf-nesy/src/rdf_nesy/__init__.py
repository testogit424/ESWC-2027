"""rdf-nesy: connect RDF knowledge graphs to neurosymbolic reasoners.

The graph side is shared by every reasoner:

    relation.NeuralRelation   which resources a network predicts for (C1), into which RDF terms (C2), trained on which
                              statement (C3); `fetch` retrieves the rows by SPARQL
    distributions             predictions per anchor, checked (sum to one, one distribution per IRI)
    program                   Program / Binding / graph_facts / Conclusions: what a reasoner receives and returns
    annotations               conclusions back into the graph as RDF-star prob:value annotations (C4)
    store                     oxigraph or rdflib behind one interface

The reasoner side is a plug-in (`backends`): DeepProbLog, an exact enumeration reference, Scallop (rendering only so
far), or your own `Backend` subclass.
"""
__version__ = "0.1.0"

from .annotations import publish, read  # noqa: E402
from .distributions import Distributions, predict  # noqa: E402
from .logic import Atom, Input, Var, atom  # noqa: E402
from .program import Binding, Conclusions, Program, graph_facts  # noqa: E402
from .relation import NeuralRelation, Rows  # noqa: E402
from .store import open_store  # noqa: E402

__all__ = ["Atom", "Binding", "Conclusions", "Distributions", "Input", "NeuralRelation", "Program", "Rows", "Var",
           "atom", "graph_facts", "open_store", "predict", "publish", "read"]
