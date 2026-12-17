# rdf-nesy

Connect an RDF knowledge graph to a neurosymbolic reasoner, and put the reasoner's answers back into the graph.

The graph side is written once: which resources a network predicts for, from which features, into which RDF terms,
trained on which statements, and how conclusions are published. The reasoner is a plug-in. DeepProbLog works today,
and a plain-Python exact reference is included for checking. Scallop renders programs but has not been run yet.
You can add your own reasoner by implementing two methods.

## The four mapping decisions

| | Decision | Where it lives |
|---|---|---|
| C1 | Which query results are one prediction? | `NeuralRelation.anchor`: one row and one choice per anchor IRI. `Input(source, iri)` in goals, so every mention of an IRI is the same choice |
| C2 | Which RDF terms are the outputs? | `NeuralRelation.outputs` (N-Triples terms, network order), and `constants()` for their names in the reasoner |
| C3 | Which statement is the training target? | `NeuralRelation.label`: the object of this property must be one of the outputs, otherwise it is refused |
| C4 | How do results return to the graph? | `Conclusions` (reasoner atom ↔ triple) and `annotations.publish`: `<< s p o >> prob:value p` with RDF-star, `rdf:Statement` reification without it |

## Layout

```
src/rdf_nesy/
  terms.py          N-Triples terms (iri, integer, double, lexical, ...)
  store.py          oxigraph (default, RDF-star) or rdflib behind one interface
  relation.py       NeuralRelation + Rows: SPARQL retrieval (pivot or star query), checks
  distributions.py  per-anchor predictions: sum to one, one distribution per IRI; predict() with a torch module
  logic.py          backend-neutral Atom / Input / Var
  program.py        Program, Binding, graph_facts, Conclusions: what a backend receives and returns
  annotations.py    publish / read prob:value annotations
  backends/
    base.py         the plug-in interface: Backend, Session
    deepproblog.py  DeepProbLog 2.1.0 (2.0.6 also works): training and exact inference
    enumeration.py  exact possible-world enumeration in Python (reference; small problems, no training)
    scallop.py      Scallop: renders programs (tested); execution through scallopy not yet run
  examples/mnist.py MNIST addition: the graph Kolibrie builds, term for term, with rules per backend
tests/              24 tests
```

## Example: reasoning over a pair of MNIST images

```python
from rdf_nesy import Binding, Distributions, Input, Program, annotations, open_store
from rdf_nesy.backends import get_backend
from rdf_nesy.examples import mnist

store = open_store("oxigraph")
store.load(mnist.knowledge_triples() + mnist.pair_triples(mnist.pair_term(0), mnist.image_term(3), mnist.image_term(8)))
(q, left_iri, right_iri), = store.select(mnist.PAIRS)

relation = mnist.digit_relation("eval")
frozen = Distributions.from_mapping(relation, {left_iri: p_left, right_iri: p_right})   # 10 probabilities each
program = Program(mnist.DEEPPROBLOG_RULES, [Binding(relation, frozen, source="images")], mnist.prime_facts(store))

left, right = Input("images", left_iri), Input("images", right_iri)
conclusions = mnist.deepproblog_conclusions(q, left, right)
session = get_backend("deepproblog").session(program, cache=True)
values = session.probabilities(mnist.deepproblog_query(left, right), conclusions.atoms)

annotations.publish(store, conclusions.annotations(values))
annotations.read(store, mnist.SUM)        # {(q, "11"): 0.73, ...} read back by SPARQL-star
```

## Example: training from the graph

```python
from rdf_nesy import Atom, predict

relation = mnist.digit_relation("train")
rows = relation.fetch(store, labels=True)                  # SPARQL → features + targets (C1-C3)
program = Program(mnist.DEEPPROBLOG_RULES, [Binding(relation, rows, module, optimizer, source="images")],
                  mnist.prime_facts(store))
session = get_backend("deepproblog").session(program)
goals = [Atom("digit", (Input("images", a), y)) for a, y in zip(rows.anchors, rows.targets)]
session.train()
for batch in batches(goals):
    session.train_step(batch)
inputs = mnist.digit_relation("eval").fetch(store)          # ML.PREDICT inputs
predictions = predict(module, inputs)                       # Distributions, ready to publish or reason over
```

## Example: training from pair sums only

No image has a label. Each training pair carries its observed sum on `mnist:observedSum`; the target
`?q mnist:sum ?s` is what the addition rule concludes, so the goal is `addition(X, Y, s)` (DeepProbLog's own
MNIST addition task). A pair of one image with itself names one input twice, so it stays one choice (C1).

```python
store.load(mnist.observed_pair_triples(mnist.train_pair_term(0), mnist.train_image(0), mnist.train_image(1), 7))
rows = mnist.digit_relation("train").fetch(store)           # features only: there are no labels to read
session = get_backend("deepproblog").session(program, cache=True)
goals = [mnist.sum_goal("images", x, y, s) for _, x, y, s in mnist.observed_pairs(store)]
```

With `cache=True`, training goals take DeepProbLog's placeholder form (`addition(p0,p1,7)` plus a substitution),
so one compiled circuit serves every goal of the same shape; a goal naming one input twice stays ground.

## Adding a reasoner

```python
from rdf_nesy.backends import Backend, Session, register

class MySession(Session):
    def __init__(self, program): ...                   # render program.rules, bindings, facts in your syntax
    def probabilities(self, query, targets): ...       # probability of each ground target
    def train_step(self, goals): ...                   # optional

class MyBackend(Backend):
    name = "mine"
    def session(self, program, *, cache=False):
        return MySession(program)

register("mine", MyBackend)
```

The backend receives neutral terms. An `Input(source, iri)` is the network input of one anchor: give it one identity
in your reasoner (DeepProbLog uses `tensor(source(k))`, Scallop an integer id), so that C1 holds. Rules are written in
the backend's own language. The graph side (relations, retrieval, checks, publication) does not change.

## Install and test

```
pip install "<this folder>[deepproblog]"
python -m pytest -q
```

Python 3.10–3.12. The core needs numpy, pyoxigraph and rdflib. Each reasoner is an extra: DeepProbLog (2.1.0; 2.0.x rounds
probabilities within 1e-5 of 0 or 1) and PyTorch via `[deepproblog]`. scallopy is not on PyPI, so install it from the Scallop releases.

Note on query shapes: `fetch(shape="star")` asks for one row per anchor with one variable per feature, as Kolibrie
does. External stores plan wide star joins very slowly: pyoxigraph 0.5 took 12 s for 160 patterns over ten
resources, and rdflib 125 s for the full 786-pattern MNIST query over 300 images. The default `pivot` shape asks for
one row per (anchor, property) and builds the matrix in NumPy.

Benchmarks against Kolibrie live in [`../experiments`](../experiments) (`adapters/deepproblog_kg`), not here.
