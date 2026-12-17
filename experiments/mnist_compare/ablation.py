"""Choice-identity ablation: what goes wrong when every occurrence of an image gets its own prediction.

The correct mapping gives an image one choice, however often queries mention it. The usual glue-code mistake keys a
tensor by its position in a query instead, so an image used twice becomes two independent predictions. Kolibrie can
make that mistake on purpose without changing the engine, by giving each occurrence its own anchor with the same
pixels or distribution.

Reasoning: frozen digit distributions, both identities, against exact enumeration. The mistake only matters when one
query depends on the same image more than once, so the workloads are pairs with a growing share of self-pairs, and
joint queries over two pairs that share an image.

Training: sums only, with a growing share of self-pairs. With the correct identity a self-pair's sum fixes its digit
(sum 4 means 2); with copies it does not.
"""
from __future__ import annotations

from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np

from .data import fingerprint, load_bundle, read_json, write_json
from .metrics import classification, distribution
from .runner import binary_path, execute, metadata

IDENTITIES = ("shared", "per_occurrence")
TOLERANCE = 1e-7


def reference(probabilities, pairs):
    """Exact answers with one choice per image: the sum distribution of one pair, or the joint sums of two."""
    images = sorted({i for pair in pairs for i in pair})
    position = {image: n for n, image in enumerate(images)}
    width = 19 if len(pairs) == 1 else 19*19 + 1
    values = np.zeros(width)
    for digits in product(range(10), repeat=len(images)):
        weight = np.prod([probabilities[image][d] for image, d in zip(images, digits)])
        sums = [digits[position[a]] + digits[position[b]] for a, b in pairs]
        if len(pairs) == 1:
            values[sums[0]] += weight
        else:
            values[19*sums[0] + sums[1]] += weight
            values[-1] += weight if sums[0] == sums[1] else 0.0
    return values


def pair_workload(count, images, share, seed):
    """`count` single-pair queries, of which round(share*count) pair an image with itself."""
    rng = np.random.default_rng([seed, round(share*1000)])
    selves = round(share*count)
    queries = []
    for n in range(count):
        if n < selves:
            a = int(rng.integers(images))
            queries.append([[a, a]])
        else:
            a, b = (int(x) for x in rng.choice(images, size=2, replace=False))
            queries.append([[a, b]])
    return queries


def joint_workload(count, images, seed):
    """`count` queries over two pairs that share their left image: (a, b) and (a, c)."""
    rng = np.random.default_rng([seed, 7])
    return [[[int(a), int(b)], [int(a), int(c)]] for a, b, c in (rng.choice(images, size=3, replace=False) for _ in range(count))]


def score(values, expected, joint):
    """Largest error, whether the most likely answer changed, and probability on answers the reference rules out."""
    values, expected = np.asarray(values), np.asarray(expected)
    outcomes = slice(0, 19*19) if joint else slice(0, 19)
    row = {"max_abs_error": float(np.max(np.abs(values - expected))),
           "argmax_changed": bool(np.argmax(values[outcomes]) != np.argmax(expected[outcomes])),
           "impossible_mass": float(values[outcomes][expected[outcomes] == 0].sum())}
    if joint:
        row["same_sum_error"] = float(abs(values[-1] - expected[-1]))
    return row


def summarize(scored):
    return {"queries": len(scored), "max_abs_error": max(r["max_abs_error"] for r in scored),
            "mean_abs_error_of_worst_answer": float(np.mean([r["max_abs_error"] for r in scored])),
            "argmax_changed_share": float(np.mean([r["argmax_changed"] for r in scored])),
            "mean_impossible_mass": float(np.mean([r["impossible_mass"] for r in scored])),
            **({"max_same_sum_error": max(r["same_sum_error"] for r in scored)} if "same_sum_error" in scored[0] else {})}


def training_pairs(count, labels, share):
    """Consecutive images form pairs; a fixed random round(share*N) of them pair their left image with itself."""
    pairs = [[2*k, 2*k+1] for k in range(count//2)]
    rng = np.random.default_rng(12345)
    for k in rng.choice(len(pairs), size=round(share*len(pairs)), replace=False):
        pairs[k] = [pairs[k][0], pairs[k][0]]
    return pairs, [labels[a] + labels[b] for a, b in pairs]


def run_ablation(args):
    binary_path(args.kolibrie_bin)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    shares = sorted(set(args.shares))
    if any(not 0 <= s <= 1 for s in shares):
        raise ValueError("Self-pair shares must lie between 0 and 1")
    config = {"identities": list(IDENTITIES), "self_pair_shares": shares, "queries": args.queries,
              "parts": list(args.parts), "threads": args.threads, "workload_seed": args.workload_seed,
              "oracle": "exhaustive enumeration with one choice per image", "oracle_absolute_tolerance": TOLERANCE}
    report = {"schema_version": 1, "kind": "ablation", "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
              "config": config, "environment": metadata(args.threads), "reasoning": [], "training": []}
    write_json(out/"ablation.json", report)

    if "reasoning" in args.parts:
        request = read_json(args.input)
        probabilities = distribution(request["probabilities"], 10)
        config.update(probabilities=str(Path(args.input).resolve()), probability_fingerprint=fingerprint(request["probabilities"]))
        workloads = [(f"pairs, {round(s*100)}% self-pairs", s, False,
                      pair_workload(args.queries, len(probabilities), s, args.workload_seed)) for s in shares]
        workloads.append(("two pairs sharing an image", None, True, joint_workload(args.queries, len(probabilities), args.workload_seed)))
        for name, share, joint, queries in workloads:
            expected = [reference(probabilities, q) for q in queries]
            for identity in IDENTITIES:
                print(f"Checking {identity} identity · {name}", flush=True)
                result = execute("kolibrie", {"action": "ablate", "probabilities": probabilities.tolist(), "queries": queries,
                                              "identity": identity},
                                 out/"reasoning"/f"{'joint' if joint else f'self-{round(share*100):02d}'}-{identity}",
                                 args.threads, args.kolibrie_bin, args.timeout)
                scored = [score(a["values"], e, joint) for a, e in zip(result["answers"], expected, strict=True)]
                report["reasoning"].append({"workload": name, "self_pair_share": share, "joint": joint, "identity": identity,
                                            **summarize(scored), "exact": max(r["max_abs_error"] for r in scored) <= TOLERANCE})
                write_json(out/"ablation.json", report)

    if "training" in args.parts:
        data = load_bundle(args.dataset)
        count = min(args.train_count, len(data["train_labels"]))
        config.update(dataset=str(Path(args.dataset).resolve()), dataset_fingerprint=data["fingerprint"], train_images=count,
                      epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate, seeds=list(args.seeds),
                      training="sums only; consecutive training images form pairs, a fixed share pair an image with itself")
        labels = data["train_labels"][:count]
        for share in shares:
            pairs, sums = training_pairs(count, labels, share)
            # Without self-pairs the two identities train on identical graphs
            for identity in IDENTITIES if share > 0 else ("shared",):
                for seed in args.seeds:
                    print(f"Training kolibrie, {identity} identity, {round(share*100)}% self-pairs, seed {seed}", flush=True)
                    request = {"action": "train", "train_images": data["train_images"][:count], "supervision": "sums",
                               "train_pairs": pairs, "train_sums": sums, "identity": identity,
                               "eval_images": {"clean": data["eval_images"]["clean"]}, "seed": seed, "epochs": args.epochs,
                               "batch_size": args.batch_size, "learning_rate": args.learning_rate}
                    trained = execute("kolibrie", request, out/"training"/f"self-{round(share*100):02d}-{identity}"/f"seed-{seed}",
                                      args.threads, args.kolibrie_bin, args.timeout)
                    recognition = classification(trained["probabilities"]["clean"], data["test_labels"])
                    report["training"].append({"self_pair_share": share, "identity": identity, "seed": seed,
                                               "self_pairs": sum(a == b for a, b in pairs), "pairs": len(pairs),
                                               "digit_accuracy": recognition["accuracy"], "nll": recognition["nll"],
                                               "fit_s": trained["prepare_s"] + trained["train_s"]})
                    write_json(out/"ablation.json", report)
    report["status"] = "complete"
    write_json(out/"ablation.json", report)
    print(f"Finished: {out/'ablation.json'}")
    return 0
