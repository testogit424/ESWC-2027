"""The reasoner side: every backend gets the same Program; DeepProbLog and the enumeration reference must agree."""
import numpy as np
import pytest

from rdf_nesy import Atom, Binding, Distributions, Input, Program, Var, open_store
from rdf_nesy.backends import Backend, Session, get_backend, names, register
from rdf_nesy.backends import deepproblog as dpl_backend
from rdf_nesy.backends import scallop as scallop_backend
from rdf_nesy.examples import mnist

torch = pytest.importorskip("torch")
pytest.importorskip("deepproblog")


def pair_program(probabilities, a, b, rules):
    rel = mnist.digit_relation("eval")
    images = sorted({mnist.image_term(a), mnist.image_term(b)})
    dist = Distributions(rel, images, [probabilities[int(i.rsplit("/", 1)[1])] for i in images])
    store = open_store()
    store.load(mnist.knowledge_triples())
    left, right = Input("images", mnist.image_term(a)), Input("images", mnist.image_term(b))
    return Program(rules, [Binding(rel, dist, source="images")], mnist.prime_facts(store)), left, right


@pytest.mark.parametrize("a,b", [(0, 1), (1, 1)])
def test_deepproblog_matches_enumeration(a, b):
    # Smooth distributions: DeepProbLog 2.0.6 rounds probabilities within 1e-5 of 0 or 1, so avoid those.
    p = np.random.default_rng(3).dirichlet(np.ones(10) * 5, size=2)
    program, left, right = pair_program(p, a, b, mnist.DEEPPROBLOG_RULES)
    conclusions = mnist.deepproblog_conclusions(mnist.pair_term(0), left, right)
    session = get_backend("deepproblog").session(program, cache=True)
    session.eval()
    with torch.no_grad():
        got = session.probabilities(mnist.deepproblog_query(left, right), conclusions.atoms)
    reference, _, _ = pair_program(p, a, b, mnist.enumeration_rules)
    expected = get_backend("enumeration").session(reference).probabilities(None, conclusions.atoms)
    assert max(abs(x - y) for x, y in zip(got, expected)) < 1e-12
    if a == b:  # one image on both sides is one choice (C1): odd sums are impossible
        assert all(got[s] == 0.0 for s in range(1, 19, 2))
    assert got[-1] == 0.0  # contradiction
    assert abs(sum(got[:19]) - 1) < 1e-12


def test_deepproblog_program_text():
    p = np.full((2, 10), 0.1)
    program, _, _ = pair_program(p, 0, 1, mnist.DEEPPROBLOG_RULES)
    text = dpl_backend.render(program)
    assert text.splitlines()[1] == "nn(digit_net,[X],Y,[0,1,2,3,4,5,6,7,8,9]) :: digit(X,Y)."
    assert "prime_digit(2). prime_digit(3). prime_digit(5). prime_digit(7)." in text


def test_deepproblog_trains_from_graph_targets():
    torch.manual_seed(0)
    rel = mnist.digit_relation("train")
    rng = np.random.default_rng(0)
    store = open_store()
    lines = []
    for i in range(8):
        lines += mnist.image_triples(mnist.train_image(i), np.round(rng.random(784), 6), "train", i % 10)
    store.load(lines)
    rows = rel.fetch(store, labels=True)
    module = torch.nn.Sequential(torch.nn.Linear(784, 10), torch.nn.Softmax(dim=-1)).double()
    optimizer = torch.optim.Adam(module.parameters(), lr=0.01)
    session = get_backend("deepproblog").session(Program(mnist.DEEPPROBLOG_RULES,
                                                         [Binding(rel, rows, module, optimizer, source="images")], []))
    goals = [Atom("digit", (Input("images", a), y)) for a, y in zip(rows.anchors, rows.targets)]
    session.train()
    losses = [session.train_step(goals) for _ in range(30)]
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("cache", [False, True])
def test_deepproblog_trains_from_observed_sums(cache):
    torch.manual_seed(0)
    rel = mnist.digit_relation("train")
    rng = np.random.default_rng(1)
    store = open_store()
    lines = mnist.knowledge_triples()
    for i in range(6):
        lines += mnist.image_triples(mnist.train_image(i), np.round(rng.random(784), 6), "train")
    for k, (a, b, s) in enumerate([(0, 1, 5), (2, 3, 9), (4, 4, 6), (5, 0, 3)]):
        lines += mnist.observed_pair_triples(mnist.train_pair_term(k), mnist.train_image(a), mnist.train_image(b), s)
    store.load(lines)
    rows = rel.fetch(store)
    module = torch.nn.Sequential(torch.nn.Linear(784, 10), torch.nn.Softmax(dim=-1)).double()
    optimizer = torch.optim.Adam(module.parameters(), lr=0.01)
    program = Program(mnist.DEEPPROBLOG_RULES, [Binding(rel, rows, module, optimizer, source="images")],
                      mnist.prime_facts(store))
    session = get_backend("deepproblog").session(program, cache=cache)
    goals = [mnist.sum_goal("images", x, y, s) for _, x, y, s in mnist.observed_pairs(store)]
    queries = [session.query(g) for g in goals]
    # With the cache, distinct-input goals share one placeholder template; the self-pair (third) stays ground
    assert [bool(q.substitution) for q in queries] == ([cache, cache, False, cache])
    if cache:
        assert str(queries[0].query) == "addition(p0,p1,5)"
    session.train()
    losses = [session.train_step(goals) for _ in range(30)]
    assert losses[-1] < losses[0]
    # The self-pair is one choice: an odd sum for it has probability zero
    session.eval()
    image = Input("images", mnist.train_image(4))
    with torch.no_grad():
        odd, even = session.probabilities(Atom("addition", (image, image, Var("S"))),
                                          [Atom("addition", (image, image, 7)), Atom("addition", (image, image, 6))])
    assert odd == 0.0 and even > 0.0


def test_unknown_anchor_is_refused():
    p = np.full((2, 10), 0.1)
    program, left, _ = pair_program(p, 0, 1, mnist.DEEPPROBLOG_RULES)
    session = get_backend("deepproblog").session(program)
    with pytest.raises(KeyError, match="has no row"):
        session.probabilities(Atom("digit", (Input("images", mnist.image_term(9)), Var("D"))), [])


def test_scallop_rendering():
    p = np.zeros((2, 10))
    p[0, 3], p[0, 5], p[1, 2] = 0.25, 0.75, 1.0
    program, _, _ = pair_program(p, 0, 1, mnist.SCALLOP_RULES)
    lines = scallop_backend.render(program).splitlines()
    assert lines[:4] == ["type digit(usize, i32)", "rel digit = {0.25::(0, 3); 0.75::(0, 5)}", "rel digit = {1.0::(1, 2)}",
                         "rel prime_digit = {(2), (3), (5), (7)}"]


def test_custom_backend_plugs_in():
    class Constant(Session):
        def __init__(self, program):
            self.program = program

        def probabilities(self, query, targets):
            return [0.5 for _ in targets]

    class ConstantBackend(Backend):
        name = "constant"

        def session(self, program, *, cache=False):
            return Constant(program)

    register("constant", ConstantBackend)
    assert "constant" in names()
    assert get_backend("constant").session(Program("")).probabilities(None, [Atom("x")]) == [0.5]
