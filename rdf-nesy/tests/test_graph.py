"""The graph side: terms, retrieval (C1-C3), distributions and annotations (C4), on both stores."""
import numpy as np
import pytest

from rdf_nesy import Distributions, NeuralRelation, open_store, publish, read
from rdf_nesy.store import STORES
from rdf_nesy.terms import double, integer, iri, lexical, literal

EX = "http://example.org/"
COLOURS = tuple(iri(EX + c) for c in ("Red", "Green", "Blue"))


def relation(**kw):
    return NeuralRelation(name="colour", anchor="?item ex:kind ex:Item .", features=(EX + "a", EX + "b", EX + "c"),
                          outputs=COLOURS, label=EX + "colour", variable="item", prefixes={"ex": EX}, **kw)


def items(store, rows, labels=None, drop=None):
    lines = []
    for i, row in enumerate(rows):
        s = iri(f"{EX}item/{i}")
        lines.append(f"{s} {iri(EX + 'kind')} {iri(EX + 'Item')} .")
        if labels is not None:
            lines.append(f"{s} {iri(EX + 'colour')} {COLOURS[labels[i]]} .")
        for name, value in zip("abc", row):
            if (i, name) != drop:
                lines.append(f"{s} {iri(EX + name)} {literal(repr(float(value)))} .")
    store.load(lines)


def test_terms_round_trip():
    assert lexical(integer(5)) == "5"
    assert lexical(iri(EX + "x")) == EX + "x"
    assert lexical(literal('say "hi"\n')) == 'say "hi"\n'
    assert float(lexical(double(0.1))) == 0.1


def test_constants_from_outputs():
    assert relation().constants() == ("red", "green", "blue")
    digits = NeuralRelation(name="d", anchor="?sample ?p ?o .", features=(EX + "a",),
                            outputs=tuple(integer(k) for k in range(3)))
    assert digits.constants() == (0, 1, 2)
    assert digits.network_name == "d_net"
    with pytest.raises(ValueError, match="duplicate"):
        NeuralRelation(name="d", anchor="", features=(EX + "a",), outputs=(integer(1), integer(1)))


@pytest.mark.parametrize("store_name", STORES)
@pytest.mark.parametrize("shape", ["pivot", "star"])
def test_rows_round_trip(store_name, shape):
    data = np.random.default_rng(0).random((6, 3))
    store = open_store(store_name)
    items(store, data, labels=[0, 1, 2, 0, 1, 2])
    rows = relation().fetch(store, labels=True, shape=shape)
    assert rows.anchors == sorted(f"{EX}item/{i}" for i in range(6))
    order = [int(a.rsplit("/", 1)[1]) for a in rows.anchors]
    assert np.array_equal(rows.features, data[order])
    assert rows.targets == [[0, 1, 2, 0, 1, 2][i] for i in order]


def test_missing_feature_is_refused():
    store = open_store()
    items(store, np.ones((2, 3)), labels=[0, 1], drop=(1, "b"))
    with pytest.raises(ValueError, match="2 of 3 feature properties"):
        relation().fetch(store, labels=True)


def test_label_outside_outputs_is_refused():
    store = open_store()
    items(store, np.ones((1, 3)))
    store.load([f"{iri(EX + 'item/0')} {iri(EX + 'colour')} {iri(EX + 'Purple')} ."])
    with pytest.raises(ValueError, match="not one of the declared outputs"):
        relation().fetch(store, labels=True)


def test_distributions_are_checked():
    rel = relation()
    with pytest.raises(ValueError, match="sums to"):
        Distributions(rel, ["x"], [[0.5, 0.2, 0.2]])
    with pytest.raises(ValueError, match="two different distributions"):
        Distributions(rel, ["x", "x"], [[1, 0, 0], [0, 1, 0]])
    d = Distributions(rel, ["x"], [[0.25, 0.75, 0.0]])
    assert d.annotations(EX + "colour") == [("x", EX + "colour", COLOURS[0], 0.25), ("x", EX + "colour", COLOURS[1], 0.75)]


@pytest.mark.parametrize("store_name", STORES)
def test_annotations_round_trip(store_name):
    store = open_store(store_name)
    publish(store, [(EX + "q", EX + "sum", integer(5), 0.42), (EX + "q", EX + "kind", iri(EX + "even"), 1e-05)])
    assert read(store, EX + "sum") == {(EX + "q", "5"): 0.42}
    assert read(store, EX + "kind") == {(EX + "q", EX + "even"): 1e-05}
