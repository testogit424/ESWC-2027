"""Metrics and independent probability oracles; no reasoning-engine dependencies."""
from __future__ import annotations

import numpy as np


def distribution(rows, classes=None):
    p = np.asarray(rows, dtype=np.float64)
    if p.ndim != 2 or len(p) == 0 or (classes is not None and p.shape[1] != classes):
        raise ValueError("Expected a nonempty matrix of class probabilities")
    if not np.isfinite(p).all() or np.any(p < -1e-10) or np.any(p > 1 + 1e-10):
        raise ValueError("Probabilities must be finite and in [0,1]")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-7, rtol=0):
        raise ValueError("Class probabilities do not sum to one")
    return p


def classification(probabilities, labels, bins=15):
    p = distribution(probabilities)
    y = np.asarray(labels, dtype=np.int64)
    if y.shape != (len(p),) or np.any(y < 0) or np.any(y >= p.shape[1]):
        raise ValueError("Labels do not match the probability matrix")
    pred = p.argmax(axis=1)
    correct = pred == y
    confidence = p.max(axis=1)
    confusion = np.zeros((p.shape[1], p.shape[1]), dtype=int)
    np.add.at(confusion, (y, pred), 1)
    tp = confusion.diagonal()
    support = confusion.sum(axis=1)
    denom = support + confusion.sum(axis=0)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom != 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp, dtype=float), where=support != 0)
    bin_ids = np.minimum((confidence * bins).astype(int), bins - 1)
    calibration = []
    ece = 0.0
    for b in range(bins):
        selected = bin_ids == b
        if selected.any():
            acc, conf = float(correct[selected].mean()), float(confidence[selected].mean())
            ece += float(selected.mean()) * abs(acc - conf)
            calibration.append({"bin": b, "count": int(selected.sum()), "accuracy": acc, "confidence": conf})
    one_hot = np.eye(p.shape[1])[y]
    return {
        "n": len(p), "accuracy": float(correct.mean()),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy_present_classes": float(recall[support > 0].mean()),
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean()),
        "brier": float(np.square(p - one_hot).sum(axis=1).mean()),
        "ece_15_bins": ece, "calibration": calibration,
        "per_class_recall": recall.tolist(), "class_support": support.tolist(),
        "confusion_matrix": confusion.tolist(),
    }


def latency(seconds, items=None):
    t = np.asarray(seconds, dtype=float)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any(t < 0):
        raise ValueError("Invalid latency samples")
    result = {"observations": len(t), "total_s": float(t.sum()),
              "median_ms": float(np.median(t) * 1000), "p95_ms": float(np.quantile(t, .95) * 1000)}
    if items is not None:
        result["items_per_s"] = float(items / t.sum()) if t.sum() > 0 else None
    return result


def oracle(probabilities, pairs):
    """Enumerate independent digits, preserving identity when an image repeats."""
    p = distribution(probabilities, 10)
    answers = []
    for a, b in pairs:
        if not 0 <= a < len(p) or not 0 <= b < len(p):
            raise ValueError("Pair index outside probability table")
        sums = np.zeros(19)
        if a == b:
            sums[::2] = p[a]
        else:
            for x in range(10):
                for y in range(10):
                    sums[x+y] += p[a, x] * p[b, y]
        even = float(p[a, [0, 2, 4, 6, 8]].sum())
        prime = float(p[a, [2, 3, 5, 7]].sum())
        answers.append({"sum": sums.tolist(), "even": even, "prime": prime,
                        "even_or_prime": even + prime - float(p[a, 2]),
                        "even_and_prime": float(p[a, 2]), "repeat_even": even, "contradiction": 0.0})
    return answers


def answer_errors(actual, expected):
    """The largest absolute error within each pair's answers."""
    if len(actual) != len(expected) or not actual:
        raise ValueError("Missing reasoning answers")
    errors = []
    for got, want in zip(actual, expected):
        if set(got) != set(want):
            raise ValueError("Reasoning answer fields differ")
        worst = 0.0
        for name in want:
            a, b = np.asarray(got[name], dtype=float), np.asarray(want[name], dtype=float)
            if a.shape != b.shape or not np.isfinite(a).all():
                raise ValueError("Malformed reasoning answer")
            worst = max(worst, float(np.abs(a-b).max()))
        errors.append(worst)
    return errors


def max_answer_error(actual, expected):
    return max(answer_errors(actual, expected))


def reasoning_metrics(answers, probabilities, pairs, labels=None):
    error = max_answer_error(answers, oracle(probabilities, pairs))
    result = {"oracle_max_abs_error": error, "semantics_pass": error <= 1e-7,
              "sum_mass_max_error": max(abs(sum(a["sum"])-1) for a in answers)}
    if labels is not None:
        result["addition"] = reasoning_classification([a["sum"] for a in answers], [labels[a]+labels[b] for a, b in pairs])
        for name, predicate in {
            "even": lambda x: x % 2 == 0,
            "prime": lambda x: x in {2, 3, 5, 7},
            "even_or_prime": lambda x: x % 2 == 0 or x in {2, 3, 5, 7},
        }.items():
            result[name] = reasoning_classification([[1-a[name], a[name]] for a in answers],
                                          [int(predicate(labels[a])) for a, _ in pairs])
    return result


def reasoning_classification(probabilities, labels):
    try:
        return classification(probabilities, labels)
    except ValueError as exc:
        # Preserve engine failures as experimental findings. Never silently
        # renormalize engine answers or fabricate probability-quality scores.
        p = np.asarray(probabilities, dtype=float)
        if p.ndim != 2 or len(p) != len(labels) or not np.isfinite(p).all():
            raise
        return {"n": len(p), "accuracy": float((p.argmax(1) == np.asarray(labels)).mean()),
                "probability_metrics_unavailable": str(exc)}


def paired_accuracy_interval(a, b, labels, seed=0, resamples=2000):
    """Paired example bootstrap, conditional on these trained models."""
    pa, pb = distribution(a), distribution(b)
    if pa.shape != pb.shape:
        raise ValueError("Paired predictions must have identical shapes")
    y = np.asarray(labels)
    delta = (pa.argmax(1) == y).astype(float) - (pb.argmax(1) == y)
    rng = np.random.default_rng(seed)
    draws = [float(rng.choice(delta, size=len(delta), replace=True).mean()) for _ in range(resamples)]
    return {"difference_a_minus_b": float(delta.mean()),
            "bootstrap_95_percent_interval": np.quantile(draws, [.025, .975]).tolist(),
            "scope": "paired test examples, conditional on these trained models; not seed variance"}
