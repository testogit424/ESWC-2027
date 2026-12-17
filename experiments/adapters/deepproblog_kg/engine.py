"""Benchmark Studio's two requests (ML_PROTOCOL.md), answered by DeepProbLog over the MNIST knowledge graph.

The mapping between graph and reasoner is the rdf-nesy framework (a separate package); this file only runs the
Studio's protocol on it, times every phase and checks the results:

train:  populate the graph with the training images, fetch the training rows by SPARQL, train DeepProbLog on them,
        populate the evaluation images, fetch the prediction inputs by SPARQL, predict. With sums-only supervision the
        images carry no label; each training pair is a resource with mnist:left, mnist:right and mnist:observedSum
        (as Kolibrie loads it), the pairs come back by SPARQL and become addition(X,Y,s) goals.
reason: per pair, a fresh graph with the pair and the prime facts; the program facts and the query come from the graph,
        DeepProbLog solves it, the answers are published as annotations and read back by SPARQL.

The network, initialisation, optimiser, loss, batching, shuffling and inference are the Studio's DeepProbLog backend
(mnist_compare.deepproblog_backend), so the graph path is the only difference from that engine.
"""
from __future__ import annotations

import platform
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import rdf_nesy
from rdf_nesy import Atom, Binding, Distributions, Input, Program, annotations, open_store
from rdf_nesy.backends import get_backend
from rdf_nesy.examples import mnist
from rdf_nesy.terms import lexical

from mnist_compare.deepproblog_backend import MLP
from mnist_compare.metrics import distribution
from mnist_compare.quality import Monitor

PROTOCOL_VERSION = 1
SOURCE = "images"   # name of the input source in the DeepProbLog program
PROTOCOL_NAMES = [name for _, name in mnist.ANSWER_KINDS]


def _versions(store, backend):
    return {"rdf_nesy": rdf_nesy.__version__, "rdf_nesy_path": str(Path(rdf_nesy.__file__).parent),
            "backend": backend.version(), "store": store.version(), "torch": torch.__version__,
            "python": platform.python_version()}


def train(request, output_dir, store_name="oxigraph", shape="pivot"):
    seed = request["seed"]
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    monitor = Monitor(request, start)
    backend = get_backend("deepproblog")
    sums = request.get("supervision", "digits") == "sums"
    cache = request.get("training_cache", "off")
    if cache not in ("off", "native"):
        raise ValueError("training_cache must be off or native")
    if sums and request.get("train_labels"):
        raise ValueError("sums-only training must not receive digit labels")

    # The training images as triples, the way Kolibrie's adapter loads them before running its program.
    population_start = perf_counter()
    store = open_store(store_name)
    lines = []
    labels = [None]*len(request["train_images"]) if sums else request["train_labels"]
    for i, (pixels, label) in enumerate(zip(request["train_images"], labels, strict=True)):
        lines.extend(mnist.image_triples(mnist.train_image(i), pixels, "train", None if label is None else int(label)))
    if sums:
        for k, ((a, b), s) in enumerate(zip(request["train_pairs"], request["train_sums"], strict=True)):
            lines.extend(mnist.observed_pair_triples(mnist.train_pair_term(k), mnist.train_image(a),
                                                     mnist.train_image(b), int(s)))
    lines.extend(mnist.knowledge_triples())
    store.load(lines)
    del lines
    train_population_s = perf_counter()-population_start

    module = MLP()
    optimizer = torch.optim.Adam(module.parameters(), lr=request["learning_rate"])
    facts = mnist.prime_facts(store)
    relation = mnist.digit_relation("train")

    data_fetch_start = perf_counter()
    rows = relation.fetch(store, labels=not sums, shape=shape)
    pairs = mnist.observed_pairs(store) if sums else None
    data_fetch_s = perf_counter()-data_fetch_start

    # native: DeepProbLog's own MNIST example, one cached circuit per goal shape (as the built-in engine)
    session = backend.session(Program(mnist.DEEPPROBLOG_RULES, [Binding(relation, rows, module, optimizer, SOURCE)],
                                      facts), cache=cache == "native")
    if sums:
        # C3 for sums: the target ?q mnist:sum ?s is concluded by the addition rule, s read from mnist:observedSum.
        goals = [mnist.sum_goal(SOURCE, x, y, s) for _, x, y, s in pairs]
    else:
        # C3: the target statement ?sample mnist:digit ?label, one goal per training row, label read from the graph.
        digits = relation.constants()
        goals = [Atom("digit", (Input(SOURCE, a), digits[y])) for a, y in zip(rows.anchors, rows.targets)]
    prepare_s = perf_counter()-start

    start = perf_counter()
    order = list(range(len(goals)))
    rng = random.Random(seed)
    batch_size = request["batch_size"]

    def validate(epoch):
        if monitor.policy:
            module.eval()
            with torch.no_grad():
                values = torch.tensor(request["validation_images"], dtype=torch.float64)
                probabilities = torch.cat([module(batch) for batch in values.split(batch_size)]).tolist()
            monitor.observe(probabilities, request["validation_labels"], epoch)

    validate(0)
    for epoch in range(request["epochs"]):
        if monitor.stop():
            break
        rng.shuffle(order)
        session.train()
        completed = True
        for offset in range(0, len(order), batch_size):
            if monitor.expired():
                completed = False
                break
            session.train_step([goals[i] for i in order[offset:offset+batch_size]])
            monitor.steps += 1
        validate(epoch + 1 if completed else epoch)
    train_s = perf_counter()-start
    quality = monitor.result() if monitor.policy else None
    torch.save(module.state_dict(), Path(output_dir)/"model.pt")
    module.eval()

    # Not timed: the graph must have handed over exactly the request's pixels and labels, in the request's order.
    expected = np.asarray(request["train_images"], dtype=np.float64)
    if rows.anchors != [mnist.train_image(i) for i in range(len(expected))]:
        raise RuntimeError("the training rows do not cover the training images in order")
    retrieval_error = float(np.max(np.abs(rows.features - expected))) if len(expected) else 0.0
    if sums:
        wanted = [(mnist.train_pair_term(k), mnist.train_image(a), mnist.train_image(b), int(s))
                  for k, ((a, b), s) in enumerate(zip(request["train_pairs"], request["train_sums"]))]
        same_targets = pairs == wanted
    else:
        same_targets = rows.targets == [int(y) for y in request["train_labels"]]
    if retrieval_error != 0.0 or not same_targets:
        raise RuntimeError(f"graph retrieval changed the training data (max pixel difference {retrieval_error})")

    # ML.PREDICT: the evaluation images go into the graph, their inputs come back by SPARQL.
    eval_start = perf_counter()
    lines = []
    for name, images in request["eval_images"].items():
        for i, pixels in enumerate(images):
            lines.extend(mnist.image_triples(mnist.eval_image(name, i), pixels, "eval"))
    store.load(lines)
    del lines
    eval_population_s = perf_counter()-eval_start
    graph_triples = len(store)

    input_start = perf_counter()
    inputs = mnist.digit_relation("eval").fetch(store, shape=shape)
    prediction_input_s = perf_counter()-input_start

    inference_start = perf_counter()
    position = inputs.key()
    graph_predictions = {}
    with torch.no_grad():
        for name, images in request["eval_images"].items():
            anchors = [mnist.eval_image(name, i) for i in range(len(images))]
            missing = [a for a in anchors if a not in position]
            if missing:
                raise RuntimeError(f"no prediction input for {missing[0]}")
            values = torch.tensor(inputs.features[[position[a] for a in anchors]], dtype=torch.float64)
            graph_predictions[name] = [p for batch in values.split(batch_size) for p in module(batch).tolist()]
    neural_inference_s = perf_counter()-inference_start

    # Direct inference with the same model, rows and batching: the latency the Studio reports for every engine.
    predictions, times, inference_s = {}, {}, {}
    max_difference = 0.0
    with torch.no_grad():
        for name, images in request["eval_images"].items():
            values = torch.tensor(images, dtype=torch.float64)
            module(values[:batch_size])
            outputs, elapsed = [], []
            set_start = perf_counter()
            for batch in values.split(batch_size):
                t = perf_counter()
                probs = module(batch).tolist()
                elapsed.append(perf_counter()-t)
                outputs.extend(probs)
            inference_s[name] = perf_counter()-set_start
            times[name] = elapsed
            max_difference = max(max_difference, float(np.max(np.abs(np.asarray(outputs)-np.asarray(graph_predictions[name])))))
            predictions[name] = graph_predictions[name]
    if max_difference != 0.0:
        raise RuntimeError(f"graph-fed and direct predictions differ by {max_difference}")

    return {"backend": "deepproblog-kg", "prepare_s": prepare_s, "train_s": train_s, "training_control": quality,
            "data_fetch_s": data_fetch_s, "learning_s": train_s,
            "phase_labels": {
                "data_fetch": f"SPARQL training-row query ({shape}) on {store.name} and row conversion"
                              + (", and the SPARQL query for training pairs and their observed sums" if sums else "")
                              + ", inside prepare_s",
                "learning": "epoch loop: shuffling, grounding, circuit compilation, gradients and optimizer updates",
                "other_fit": "RDF population of training images, prime facts from the graph, network, optimizer, "
                             "DeepProbLog model, engine and goal construction",
                "eval_population": "RDF population of evaluation images, outside fit"},
            "probabilities": predictions, "inference_batch_s": times, "inference_s": inference_s,
            "eval_population_s": eval_population_s,
            "program_timings": {"training_population_s": train_population_s, "data_fetch_s": data_fetch_s,
                                "prediction_input_s": prediction_input_s, "neural_inference_s": neural_inference_s},
            "syntax_vs_direct_max_abs_diff": max_difference,
            "retrieval_max_abs_diff": retrieval_error,
            "graph_triples": graph_triples,
            "metadata": {"protocol_version": PROTOCOL_VERSION,
                         "supervision": ("pair sums only from mnist:observedSum, as addition(X,Y,s) goals "
                                         "(DeepProbLog cross-entropy, mean over the batch)" if sums else
                                         "individual digit labels from mnist:label (DeepProbLog cross-entropy, mean over the batch)"),
                         "training_cache": cache,
                         "execution_scope": "graph population, SPARQL training rows, DeepProbLog training, graph population "
                                            "of evaluation images, SPARQL prediction inputs, prediction",
                         "prediction_protocol": "probabilities from the SPARQL-fed rows; neural inference timing is direct "
                                                "prediction with the same model, rows and batching (difference must be 0)",
                         "preprocessing": "pixels/255 as RDF literals in Kolibrie's spelling; features mnist:p0..p783 in "
                                          "row-major order; labels the xsd:integer digits 0..9",
                         "store": store.name, "query_shape": shape, "seed": seed,
                         "versions": _versions(store, backend), "threads": torch.get_num_threads()},
            "dtype": "float64"}


def reason(request, store_name="oxigraph"):
    probabilities = distribution(request["probabilities"], 10)
    backend = get_backend("deepproblog")
    relation = mnist.digit_relation("eval")
    answers, cold, warm, reads, phases = [], [], [], [], []
    reasoning_start = perf_counter()
    with torch.no_grad():
        for index, (a, b) in enumerate(request["pairs"]):
            if not (0 <= a < len(probabilities) and 0 <= b < len(probabilities)):
                raise ValueError("invalid pair index")
            start = perf_counter()
            store = open_store(store_name)
            store.load(mnist.knowledge_triples()
                       + mnist.pair_triples(mnist.pair_term(index), mnist.image_term(a), mnist.image_term(b)))
            # The graph is read back: which images the pair links, and the domain facts.
            (q, left_iri, right_iri), = store.select(mnist.PAIRS)
            facts = mnist.prime_facts(store)
            row_of = {mnist.image_term(i): i for i in (a, b)}
            images = sorted({left_iri, right_iri})   # C1: one choice per image IRI, also for a self-pair
            frozen = Distributions(relation, images, probabilities[[row_of[iri] for iri in images]])
            session = backend.session(Program(mnist.DEEPPROBLOG_RULES, [Binding(relation, frozen, source=SOURCE)], facts),
                                      cache=True)
            session.eval()
            left, right = Input(SOURCE, left_iri), Input(SOURCE, right_iri)
            conclusions = mnist.deepproblog_conclusions(q, left, right)
            query = mnist.deepproblog_query(left, right)
            input_s = perf_counter()-start

            def solve():
                return session.probabilities(query, conclusions.atoms)

            solve_start = perf_counter()
            values = solve()
            solve_s = perf_counter()-solve_start
            publish_start = perf_counter()
            annotations.publish(store, conclusions.annotations(values))
            publish_s = perf_counter()-publish_start
            cold.append(perf_counter()-start)
            for _ in range(request["repeats"]):
                t = perf_counter()
                solve()
                warm.append(perf_counter()-t)

            read_start = perf_counter()
            published = {**{(mnist.SUM, k): v for k, v in annotations.read(store, mnist.SUM).items()},
                         **{(mnist.ANSWER, k): v for k, v in annotations.read(store, mnist.ANSWER).items()}}
            reads.append(perf_counter()-read_start)
            for (_, (s, p, o)), value in zip(conclusions.pairs, values):
                got = published.get((p, (s, lexical(o))), 0.0)
                if got != value:
                    raise RuntimeError(f"annotation for {s} {p} {o} reads {got}, expected {value}")
            phases.append({"input_preparation_s": input_s, "logical_inference_s": solve_s,
                           "result_publication_s": publish_s})
            answers.append({"sum": values[:19], **dict(zip(PROTOCOL_NAMES, values[19:]))})
    reasoning_s = perf_counter()-reasoning_start
    return {"backend": "deepproblog-kg", "answers": answers, "cold_bundle_s": cold, "warm_bundle_s": warm,
            "reasoning_s": reasoning_s, "annotation_query_bundle_s": reads, "reasoning_phases": phases,
            "metadata": {"protocol_version": PROTOCOL_VERSION,
                         "execution_scope": "per pair: a fresh graph with the pair and mnist:primes facts; program facts "
                                            "and query generated from it; DeepProbLog exact inference over frozen digit "
                                            "distributions",
                         "cold_operation": "graph construction, SPARQL reads of the pair and prime facts, program generation, "
                                           "DeepProbLog grounding, compilation and evaluation, publication of the "
                                           "non-zero answers as annotations",
                         "warm_operation": "DeepProbLog solve of the same query with its circuit cache",
                         "annotation_operation": "SPARQL reread of the published prob:value annotations, reported separately",
                         "store": store_name, "versions": {"rdf_nesy": rdf_nesy.__version__,
                                                           "backend": backend.version()},
                         "threads": torch.get_num_threads()}}


def run(request, output_dir, threads, store_name="oxigraph", shape="pivot"):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if request["action"] == "train":
        return train(request, output_dir, store_name, shape)
    if request["action"] == "reason":
        return reason(request, store_name)
    raise ValueError("Unknown action")
