"""Executed in a fresh worker process, using DeepProbLog's exact engine."""
from __future__ import annotations

import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from deepproblog.engines import ExactEngine
from deepproblog.model import Model
from deepproblog.network import Network
from deepproblog.query import Query
from deepproblog.train import TrainObject
from problog.logic import Constant, Term, Var

from .metrics import distribution
from .quality import Monitor


PROGRAM = """
nn(digit_net,[X],D,[0,1,2,3,4,5,6,7,8,9]) :: digit(X,D).
addition(X,Y,S) :- digit(X,A), digit(Y,B), S is A+B.
even(X) :- digit(X,D), 0 is D mod 2.
prime_digit(2). prime_digit(3). prime_digit(5). prime_digit(7).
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


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 32),
                                    nn.ReLU(), nn.Linear(32, 10), nn.Softmax(dim=-1)).double()
        # Match Kolibrie's initialization distribution, not PyTorch's default.
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.uniform_(layer.weight, -(2/layer.in_features)**.5, (2/layer.in_features)**.5)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.layers(x)


class Source:
    def __init__(self, rows):
        self.rows = torch.tensor(rows, dtype=torch.float64)

    def __getitem__(self, arguments):
        return self.rows[int(arguments[0])]


def tensor(index, name="images"):
    return Term("tensor", Term(name, Constant(int(index))))


def make_model(network, source, *, cache):
    model = Model(PROGRAM, [network], load=False)
    model.set_engine(ExactEngine(model), cache=cache)
    model.add_tensor_source("images", source)
    return model


def train(request, output_dir):
    seed = request["seed"]
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    monitor = Monitor(request, start)
    module = MLP()
    network = Network(module, "digit_net", batching=True)
    network.optimizer = torch.optim.Adam(module.parameters(), lr=request["learning_rate"])
    data_fetch_start = perf_counter()
    source = Source(request["train_images"])
    data_fetch_s = perf_counter()-data_fetch_start
    # off: Kolibrie recompiles training lineage, so DeepProbLog compiles every query anew as well.
    # native: DeepProbLog's own MNIST example. Queries name their images through placeholder
    # terms and a substitution, so one cached circuit serves every query of the same shape.
    native = request.get("training_cache", "off") == "native"
    if request.get("training_cache", "off") not in ("off", "native"):
        raise ValueError("training_cache must be off or native")
    model = make_model(network, source, cache=native)
    trainer = TrainObject(model)
    if request.get("supervision", "digits") == "sums":
        # DeepProbLog's own MNIST addition protocol: only addition(X,Y,S) is observed for each pair
        if request.get("train_labels"):
            raise ValueError("sums-only training must not receive digit labels")
        queries = []
        for (a, b), s in zip(request["train_pairs"], request["train_sums"], strict=True):
            if native and a != b:
                queries.append(Query(Term("addition", Term("p0"), Term("p1"), Constant(int(s))),
                                     substitution={Term("p0"): tensor(a), Term("p1"): tensor(b)}))
            else:
                # A self-pair stays ground: the shared circuit for addition(p0,p1,S) would treat
                # its two occurrences as two independent digits
                queries.append(Query(Term("addition", tensor(a), tensor(b), Constant(int(s)))))
    elif native:
        queries = [Query(Term("digit", Term("p0"), Constant(int(y))), substitution={Term("p0"): tensor(i)})
                   for i, y in enumerate(request["train_labels"])]
    else:
        queries = [Query(Term("digit", tensor(i), Constant(int(y)))) for i, y in enumerate(request["train_labels"])]
    prepare_s = perf_counter()-start
    start = perf_counter()
    order = list(range(len(queries)))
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
        model.train()
        completed = True
        for offset in range(0, len(order), batch_size):
            if monitor.expired():
                completed = False
                break
            model.optimizer.zero_grad()
            trainer.get_loss([queries[i] for i in order[offset:offset+batch_size]], model.solver.semiring.cross_entropy)
            model.optimizer.step()
            monitor.steps += 1
        validate(epoch + 1 if completed else epoch)
    train_s = perf_counter()-start
    quality = monitor.result() if monitor.policy else None
    torch.save(module.state_dict(), Path(output_dir)/"model.pt")
    module.eval()
    predictions, times, inference_s = {}, {}, {}
    with torch.no_grad():
        for name, images in request["eval_images"].items():
            inputs = torch.tensor(images, dtype=torch.float64)
            module(inputs[:batch_size])
            outputs, elapsed = [], []
            set_start = perf_counter()
            for batch in inputs.split(batch_size):
                start = perf_counter()
                probs = module(batch)
                # Include materializing portable probabilities in both backends.
                values = probs.tolist()
                elapsed.append(perf_counter()-start)
                outputs.extend(values)
            inference_s[name] = perf_counter()-set_start
            predictions[name], times[name] = outputs, elapsed
    return {"backend": "deepproblog", "prepare_s": prepare_s, "train_s": train_s, "training_control": quality,
            "data_fetch_s": data_fetch_s, "learning_s": train_s,
            "phase_labels": {"data_fetch": "training-image tensor construction from request pixels, inside prepare_s",
                             "learning": "epoch loop: shuffling, grounding, circuit compilation, gradients and optimizer updates",
                             "other_fit": "network, optimizer, DeepProbLog model, engine and query construction"},
            "probabilities": predictions, "inference_batch_s": times, "inference_s": inference_s, "dtype": "float64"}


def reason(request):
    probabilities = distribution(request["probabilities"], 10)
    # A neural predicate returning the supplied distribution isolates reasoning
    # from neural implementation differences. Identity is deliberate, not a mock solver.
    answers, cold, warm = [], [], []
    names = ["even", "prime", "even_or_prime", "even_and_prime", "repeat_even", "contradiction"]
    reasoning_start = perf_counter()
    with torch.no_grad():
        for a, b in request["pairs"]:
            # Fresh engine per bundle: repeated pairs cannot accidentally be warm.
            start = perf_counter()
            rows = probabilities[[a]] if a == b else probabilities[[a, b]]
            model = make_model(Network(nn.Identity(), "digit_net", batching=True), Source(rows), cache=True)
            model.eval()
            left, right = tensor(0), tensor(0 if a == b else 1)
            terms = [Term("answer", left, right, Term("sum", Constant(s))) for s in range(19)]
            terms.extend(Term("answer", left, right, Term(name)) for name in names)
            # One multi-answer query shares grounding and compilation across
            # the bundle, like Kolibrie's single rule materialization.
            queries = [Query(Term("answer", left, right, Var("Answer")))]

            def solve():
                result = model.solve(queries)[0].result
                return [float(result.get(t, 0.0)) for t in terms]

            values = solve()
            cold.append(perf_counter()-start)
            for _ in range(request["repeats"]):
                start = perf_counter()
                solve()
                warm.append(perf_counter()-start)
            answers.append({"sum": values[:19], **dict(zip(names, values[19:]))})
    reasoning_s = perf_counter()-reasoning_start
    return {"backend": "deepproblog",
            "answers": answers, "cold_bundle_s": cold, "warm_bundle_s": warm, "reasoning_s": reasoning_s}


def run(request, output_dir, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if request["action"] == "train":
        return train(request, output_dir)
    if request["action"] == "reason":
        return reason(request)
    if request["action"] == "scale":
        from .deepproblog_scale import scale
        return scale(request)
    raise ValueError("Unknown worker action")
