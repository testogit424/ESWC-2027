"""The MNIST mapping is Kolibrie's, term for term."""
import numpy as np
import pytest

from rdf_nesy import open_store
from rdf_nesy.examples import mnist
from rdf_nesy.store import STORES


def images(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.round(rng.integers(0, 256, size=(n, 784)) * (rng.random((n, 784)) < .3) / 255, 6)


def test_pixel_literal_matches_rust_display():
    assert mnist.pixel_literal(0.0) == '"0"'
    assert mnist.pixel_literal(1.0) == '"1"'
    assert mnist.pixel_literal(round(1 / 255, 6)) == '"0.003922"'
    for k in range(256):
        value = round(k / 255, 6)
        assert float(mnist.pixel_literal(value)[1:-1]) == value


def test_image_has_786_triples():
    lines = mnist.image_triples(mnist.train_image(0), images(1)[0], "train", 3)
    assert len(lines) == 786
    assert lines[1] == '<http://mnist/train/00000000> <http://mnist/label> "3"^^<http://www.w3.org/2001/XMLSchema#integer> .'


@pytest.mark.parametrize("store_name", STORES)
def test_training_rows_round_trip(store_name):
    data = images(5)
    store = open_store(store_name)
    lines = []
    for i, row in enumerate(data):
        lines += mnist.image_triples(mnist.train_image(i), row, "train", i % 10)
    store.load(lines)
    rows = mnist.digit_relation("train").fetch(store, labels=True)
    assert rows.anchors == [mnist.train_image(i) for i in range(5)]
    assert np.array_equal(rows.features, data)
    assert rows.targets == [0, 1, 2, 3, 4]


def test_star_query_is_kolibries_shape():
    text = mnist.digit_relation("train").star_query(labels=True)
    assert text.count("?sample mnist:p") == 784
    assert "?sample mnist:split mnist:train ." in text and "?sample mnist:label ?label ." in text


@pytest.mark.parametrize("store_name", STORES)
def test_observed_sums_round_trip(store_name):
    store = open_store(store_name)
    lines = []
    for i, row in enumerate(images(4)):
        lines += mnist.image_triples(mnist.train_image(i), row, "train")   # sums only: no mnist:label
    pairs = [(0, 1, 7), (2, 2, 8), (3, 0, 4)]
    for k, (a, b, s) in enumerate(pairs):
        lines += mnist.observed_pair_triples(mnist.train_pair_term(k), mnist.train_image(a), mnist.train_image(b), s)
    store.load(lines)
    got = mnist.observed_pairs(store)
    assert got == [(mnist.train_pair_term(k), mnist.train_image(a), mnist.train_image(b), s)
                   for k, (a, b, s) in enumerate(pairs)]
    goal = mnist.sum_goal("images", *got[1][1:])
    assert goal.args[0] == goal.args[1] and goal.args[2] == 8   # a self-pair names one input twice (C1)
    # Training images carry no label in this setting, so asking for labels is refused
    with pytest.raises(ValueError, match="no http://mnist/label"):
        mnist.digit_relation("train").fetch(store, labels=True)
    assert len(mnist.digit_relation("train").fetch(store)) == 4


def test_prime_facts_come_from_the_graph():
    store = open_store()
    store.load(mnist.knowledge_triples())
    assert [f.args for f in mnist.prime_facts(store)] == [(2,), (3,), (5,), (7,)]
    with pytest.raises(ValueError, match="no mnist:primes"):
        mnist.prime_facts(open_store())
