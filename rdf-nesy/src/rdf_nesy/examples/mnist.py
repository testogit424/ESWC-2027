"""MNIST addition as a knowledge graph, term for term as Kolibrie builds it
(kolibrie/examples/sparql_syntax/ml_train/mnist_program.rs), and its rules for each backend.

Graph: an image is one resource with 786 triples: mnist:split, mnist:label (training images only) and 784 pixel
properties mnist:p0 .. mnist:p783 in row-major order, each a plain literal holding pixel/255 as Rust prints an f64.
A pair is a resource with mnist:left and mnist:right. The domain fact is mnist:primes mnist:contains 2, 3, 5, 7.
Answers are published as << ?q mnist:sum "s"^^xsd:integer >> and << ?q mnist:answer mnist:even >> prob:value p.
"""
from __future__ import annotations

import numpy as np

from ..logic import Atom, Input, Var
from ..program import Conclusions, graph_facts
from ..relation import NeuralRelation
from ..terms import integer, iri

MNIST = "http://mnist/"
PREFIXES = {"mnist": MNIST}
FEATURE_COUNT = 784


def term(local: str) -> str:
    return MNIST + local


SPLIT, LABEL, DIGIT = term("split"), term("label"), term("digit")
SUM, ANSWER, LEFT, RIGHT = term("sum"), term("answer"), term("left"), term("right")
OBSERVED_SUM = term("observedSum")
PRIMES, CONTAINS = term("primes"), term("contains")
FEATURES = tuple(term(f"p{j}") for j in range(FEATURE_COUNT))
PRIME_DIGITS = (2, 3, 5, 7)
# (local name of the RDF object of `?q mnist:answer ?kind`, the answer's name in the rules), in Kolibrie's order.
ANSWER_KINDS = (("even", "even"), ("prime", "prime"), ("evenOrPrime", "even_or_prime"),
                ("evenAndPrime", "even_and_prime"), ("repeatEven", "repeat_even"), ("contradiction", "contradiction"))


def digit_relation(split: str = "train") -> NeuralRelation:
    """NEURAL RELATION mnist:digit: one prediction per image of a split, 784 pixel features, digits 0-9 as
    xsd:integer outputs, trained on mnist:label (training split)."""
    return NeuralRelation(name="digit", anchor=f"?sample mnist:split mnist:{split} .", features=FEATURES,
                          outputs=tuple(integer(d) for d in range(10)), label=LABEL if split == "train" else None,
                          variable="sample", network="digit_net", prefixes=PREFIXES)


# --- graph construction ---------------------------------------------------------------------------------------------
def train_image(index: int) -> str:
    return term(f"train/{index:08}")


def eval_image(name: str, index: int) -> str:
    return term(f"eval/{name}/{index:05}")


def image_term(index: int) -> str:
    return term(f"img/{index}")


def pair_term(index: int) -> str:
    return term(f"q/{index}")


_PIXEL_TEXT: dict = {}


def pixel_literal(value: float) -> str:
    """A pixel as Kolibrie writes it, `pixel.to_string()` of an f64: shortest round-trip digits, no exponent, no
    trailing ".0" (0.0 is "0", 1.0 is "1"). MNIST has 256 distinct values, so the text is cached."""
    text = _PIXEL_TEXT.get(value)
    if text is None:
        text = np.format_float_positional(value, unique=True, trim="-")
        if float(text) != value:
            raise ValueError(f"pixel {value!r} does not survive its literal {text}")
        _PIXEL_TEXT[value] = text
    return f'"{text}"'


def image_triples(image: str, pixels, split: str, label: int | None = None) -> list[str]:
    """N-Triples lines of one image: Kolibrie's load_image."""
    subject = iri(image)
    lines = [f"{subject} {iri(SPLIT)} {iri(term(split))} ."]
    if label is not None:
        lines.append(f"{subject} {iri(LABEL)} {integer(label)} .")
    values = pixels.tolist() if hasattr(pixels, "tolist") else list(pixels)
    if len(values) != FEATURE_COUNT:
        raise ValueError(f"{image} has {len(values)} pixels, expected {FEATURE_COUNT}")
    lines.extend(f"{subject} <{feature}> {pixel_literal(value)} ." for feature, value in zip(FEATURES, values))
    return lines


def knowledge_triples() -> list[str]:
    return [f"{iri(PRIMES)} {iri(CONTAINS)} {integer(d)} ." for d in PRIME_DIGITS]


def pair_triples(query: str, left: str, right: str) -> list[str]:
    return [f"{iri(query)} {iri(LEFT)} {iri(left)} .", f"{iri(query)} {iri(RIGHT)} {iri(right)} ."]


def train_pair_term(index: int) -> str:
    return term(f"trainpair/{index:08}")


def observed_pair_triples(query: str, left: str, right: str, observed_sum: int) -> list[str]:
    """A training pair with its observed sum, as Kolibrie loads it for sums-only training. The sum sits on
    mnist:observedSum, so the target `?q mnist:sum ?s` is derived by the rules and scored, never asserted (C3)."""
    return pair_triples(query, left, right) + [f"{iri(query)} {iri(OBSERVED_SUM)} {integer(observed_sum)} ."]


# --- reading the graph back -----------------------------------------------------------------------------------------
PAIRS = "PREFIX mnist: <http://mnist/>\nSELECT ?q ?x ?y WHERE { ?q mnist:left ?x . ?q mnist:right ?y . }"
PRIME_QUERY = "PREFIX mnist: <http://mnist/>\nSELECT ?d WHERE { mnist:primes mnist:contains ?d . }"


def prime_facts(store) -> list[Atom]:
    facts = graph_facts(store, PRIME_QUERY, "prime_digit")
    if not facts:
        raise ValueError("the graph states no mnist:primes mnist:contains facts")
    return sorted(facts, key=lambda f: f.args)


OBSERVED_PAIRS = ("PREFIX mnist: <http://mnist/>\nSELECT ?q ?x ?y ?s WHERE {\n"
                  "    ?q mnist:observedSum ?s .\n    ?q mnist:left ?x .\n    ?q mnist:right ?y .\n}")


def observed_pairs(store) -> list[tuple[str, str, str, int]]:
    """The sums-only training data, read from the graph: (pair IRI, left image IRI, right image IRI, observed sum),
    sorted by pair IRI. A pair with two sums or two images on one side is refused."""
    rows = sorted(store.select(OBSERVED_PAIRS), key=lambda row: row[0])
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("a training pair has more than one left image, right image or observed sum")
    return [(q, x, y, int(s)) for q, x, y, s in rows]


def sum_goal(source: str, left: str, right: str, observed_sum: int) -> Atom:
    """C3 for sums: the target `?q mnist:sum ?s` is concluded by the addition rule, so the goal is addition(X,Y,s).
    Both sides are Input(source, iri): a self-pair names one choice twice (C1), so only even sums are possible."""
    return Atom("addition", (Input(source, left), Input(source, right), observed_sum))


# --- DeepProbLog ----------------------------------------------------------------------------------------------------
# The neural predicate and the prime_digit facts are generated: the first from digit_relation(), the second from
# the graph. What remains are the rules.
DEEPPROBLOG_RULES = """
addition(X,Y,S) :- digit(X,A), digit(Y,B), S is A+B.
even(X) :- digit(X,D), 0 is D mod 2.
prime(X) :- digit(X,D), prime_digit(D).
even_or_prime(X) :- even(X).
even_or_prime(X) :- prime(X).
even_and_prime(X) :- even(X), prime(X).
repeat_even(X) :- even(X), even(X).
contradiction(X) :- digit(X,2), digit(X,3).
answer(X,Y,sum(S)) :- addition(X,Y,S).
answer(X,_,even) :- even(X).
answer(X,_,prime) :- prime(X).
answer(X,_,even_or_prime) :- even_or_prime(X).
answer(X,_,even_and_prime) :- even_and_prime(X).
answer(X,_,repeat_even) :- repeat_even(X).
answer(X,_,contradiction) :- contradiction(X).
"""


def deepproblog_query(left: Input, right: Input) -> Atom:
    return Atom("answer", (left, right, Var("Answer")))


def deepproblog_conclusions(query: str, left: Input, right: Input) -> Conclusions:
    """The 25 answers of one pair in protocol order (19 sums, then the six kinds) and the triples they stand for."""
    out = Conclusions()
    for s in range(19):
        out.add(Atom("answer", (left, right, Atom("sum", (s,)))), query, SUM, integer(s))
    for kind, name in ANSWER_KINDS:
        out.add(Atom("answer", (left, right, name)), query, ANSWER, iri(term(kind)))
    return out


# --- enumeration (reference) ----------------------------------------------------------------------------------------
def enumeration_rules(world: dict, facts) -> list[Atom]:
    """The same rules in Python, for the enumeration backend: what holds in one world."""
    primes = {f.args[0] for f in facts if f.predicate == "prime_digit"}
    derived = []
    for x, a in world.items():
        even, prime = a % 2 == 0, a in primes
        kinds = {"even": even, "prime": prime, "even_or_prime": even or prime, "even_and_prime": even and prime,
                 "repeat_even": even, "contradiction": False}  # one digit is never both 2 and 3
        for y, b in world.items():
            derived.append(Atom("answer", (x, y, Atom("sum", (a + b,)))))
            derived.extend(Atom("answer", (x, y, name)) for name, holds in kinds.items() if holds)
    return derived


# --- Scallop (rendering tested, execution not yet run) --------------------------------------------------------------
SCALLOP_RULES = """
rel answer_sum(x, y, a + b) = digit(x, a), digit(y, b)
rel even(x) = digit(x, d), d % 2 == 0
rel prime(x) = digit(x, d), prime_digit(d)
rel answer_kind(x, "even") = even(x)
rel answer_kind(x, "prime") = prime(x)
rel answer_kind(x, "even_or_prime") = even(x)
rel answer_kind(x, "even_or_prime") = prime(x)
rel answer_kind(x, "even_and_prime") = even(x), prime(x)
rel answer_kind(x, "repeat_even") = even(x), even(x)
rel answer_kind(x, "contradiction") = digit(x, 2), digit(x, 3)
"""


def scallop_conclusions(query: str, left: Input, right: Input) -> Conclusions:
    out = Conclusions()
    for s in range(19):
        out.add(Atom("answer_sum", (left, right, s)), query, SUM, integer(s))
    for kind, name in ANSWER_KINDS:
        out.add(Atom("answer_kind", (left, name)), query, ANSWER, iri(term(kind)))
    return out
