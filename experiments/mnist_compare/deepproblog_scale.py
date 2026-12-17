"""DeepProbLog's side of the scalability test: the sum of k images from frozen digit distributions."""
from __future__ import annotations

from time import perf_counter

import torch
from torch import nn
from deepproblog.engines import ExactEngine
from deepproblog.model import Model
from deepproblog.network import Network
from deepproblog.query import Query
from problog.logic import Constant, Term, Var

from .deepproblog_backend import Source, tensor
from .metrics import distribution


def program(k, chained):
    """sum_k(X1..Xk, S). `flat`: one clause over all k digits (10^k proofs). `chained`: one partial sum per image."""
    xs = [f"X{j}" for j in range(1, k+1)]
    lines = ["nn(digit_net,[X],D,[0,1,2,3,4,5,6,7,8,9]) :: digit(X,D)."]
    if chained:
        lines.append("part1(X1,S) :- digit(X1,S).")
        for j in range(2, k+1):
            lines.append(f"part{j}({','.join(xs[:j])},S) :- part{j-1}({','.join(xs[:j-1])},P), digit(X{j},A), S is P+A.")
        lines.append(f"sum_k({','.join(xs)},S) :- part{k}({','.join(xs)},S).")
    else:
        digits = ", ".join(f"digit(X{j},A{j})" for j in range(1, k+1))
        lines.append(f"sum_k({','.join(xs)},S) :- {digits}, S is {'+'.join(f'A{j}' for j in range(1, k+1))}.")
    return "\n".join(lines)


def scale(request):
    groups = request["groups"]
    k = len(groups[0])
    if k == 0 or any(len(g) != k for g in groups) or request["repeats"] < 1:
        raise ValueError("scale needs groups of one size k >= 1 and repeats >= 1")
    chained = request.get("encoding", "flat") == "chained"
    text = program(k, chained)
    probabilities = distribution(request["probabilities"], 10)
    answers, cold, warm = [], [], []
    reasoning_start = perf_counter()
    with torch.no_grad():
        for group in groups:
            # Fresh engine per query, as in the pair replays: the first solve is cold
            start = perf_counter()
            model = Model(text, [Network(nn.Identity(), "digit_net", batching=True)], load=False)
            model.set_engine(ExactEngine(model), cache=True)
            model.add_tensor_source("images", Source(probabilities[list(group)]))
            model.eval()
            images = [tensor(j) for j in range(k)]
            terms = [Term("sum_k", *images, Constant(s)) for s in range(9*k+1)]
            queries = [Query(Term("sum_k", *images, Var("S")))]

            def solve():
                result = model.solve(queries)[0].result
                return [float(result.get(t, 0.0)) for t in terms]

            values = solve()
            cold.append(perf_counter()-start)
            for _ in range(request["repeats"]):
                start = perf_counter()
                solve()
                warm.append(perf_counter()-start)
            answers.append({"sum": values})
    return {"backend": "deepproblog", "answers": answers, "cold_bundle_s": cold, "warm_bundle_s": warm,
            "reasoning_s": perf_counter()-reasoning_start,
            "metadata": {"k": k, "encoding": "chained" if chained else "flat", "program": text,
                         "cold_operation": "model and ExactEngine construction, grounding, circuit compilation and evaluation of sum_k(...,S)",
                         "warm_operation": "solve again with DeepProbLog's circuit cache"}}
