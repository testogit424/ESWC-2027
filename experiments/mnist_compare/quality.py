"""Validation-only stopping, with explicit censoring and cooperative budget boundaries."""
from time import perf_counter

import numpy as np

from .metrics import distribution


def policy(mode="epochs", target=None, budget=None):
    if mode not in {"epochs", "target", "budget"}:
        raise ValueError("Unknown stopping mode")
    if target is not None and (not np.isfinite(target) or not 0 <= target <= 1):
        raise ValueError("Validation accuracy target must be in [0, 1]")
    if budget is not None and (not np.isfinite(budget) or budget <= 0):
        raise ValueError("Training budget must be positive and finite")
    if mode == "target" and target is None:
        raise ValueError("Target stopping requires a validation accuracy target")
    if mode == "budget" and budget is None:
        raise ValueError("Budget stopping requires a training budget")
    return {"version": 1, "mode": mode, "target_accuracy": target, "budget_s": budget,
            "clock": "fit wall time including setup and validation; excludes test evaluation and checkpoint writing",
            "budget_boundary": "minibatch; in-flight work may overrun",
            "validation_cadence": "initial model, every epoch, and final partial epoch"}


class Monitor:
    def __init__(self, request, started):
        self.policy = request.get("training_control")
        self.started = started
        self.checkpoints = []
        self.steps = 0
        self.epochs = 0
        self.time_to_target = None
        self.validation_probabilities = None

    def elapsed(self):
        return perf_counter() - self.started

    def expired(self):
        budget = self.policy["budget_s"] if self.policy else None
        return budget is not None and self.elapsed() >= budget

    def observe(self, probabilities, labels, epoch):
        probabilities = distribution(probabilities, 10)
        labels = np.asarray(labels)
        if labels.shape != (len(probabilities),) or np.any(labels < 0) or np.any(labels >= 10):
            raise ValueError("Validation labels do not match predictions")
        accuracy = float((probabilities.argmax(axis=1) == labels).mean())
        self.validation_probabilities = probabilities.tolist()
        elapsed = self.elapsed()
        self.epochs = epoch
        self.checkpoints.append({"elapsed_s": elapsed, "epoch": epoch, "steps": self.steps,
                                 "validation_accuracy": accuracy})
        target = self.policy["target_accuracy"]
        budget = self.policy["budget_s"]
        if (self.time_to_target is None and target is not None and accuracy >= target
                and (budget is None or elapsed <= budget)):
            self.time_to_target = elapsed

    def stop(self):
        return self.expired() or (self.policy and self.policy["mode"] == "target" and self.time_to_target is not None)

    def result(self):
        elapsed = self.elapsed()
        budget = self.policy["budget_s"]
        return {"version": 1, "elapsed_s": elapsed, "steps": self.steps, "epochs_completed": self.epochs,
                "stop_reason": "target" if self.policy["mode"] == "target" and self.time_to_target is not None else
                               "budget" if budget is not None and elapsed >= budget else "epoch_limit",
                "checkpoints": self.checkpoints, "validation_probabilities": self.validation_probabilities,
                "time_to_target_s": self.time_to_target,
                "target_reached": self.time_to_target is not None,
                "censored": self.policy["target_accuracy"] is not None and self.time_to_target is None,
                "budget_exhausted": budget is not None and elapsed >= budget,
                "budget_overrun_s": max(0., elapsed - budget) if budget is not None else None}


def validate_result(result, control):
    """Do not silently score an old adapter that ignored the stopping request."""
    quality = result.get("training_control")
    if not quality or quality.get("version") != 1 or not quality.get("checkpoints"):
        raise ValueError("Engine does not support validation stopping protocol v1; update its adapter")
    points = quality["checkpoints"]
    previous = -1.
    for point in points:
        elapsed, accuracy = point["elapsed_s"], point["validation_accuracy"]
        if not np.isfinite(elapsed) or elapsed < 0 or elapsed < previous or not np.isfinite(accuracy) or not 0 <= accuracy <= 1:
            raise ValueError("Invalid validation checkpoint")
        previous = elapsed
    elapsed = quality["elapsed_s"]
    if not np.isfinite(elapsed) or elapsed < previous:
        raise ValueError("Invalid quality elapsed time")
    target, budget = control["target_accuracy"], control["budget_s"]
    if quality.get("stop_reason") not in {"target", "budget", "epoch_limit"}:
        raise ValueError("Invalid training stop reason")
    reached = next((p["elapsed_s"] for p in points if target is not None and p["validation_accuracy"] >= target
                    and (budget is None or p["elapsed_s"] <= budget)), None)
    quality.update(time_to_target_s=reached, target_reached=reached is not None,
                   mode=control["mode"], target_accuracy=target, budget_s=budget,
                   censored=target is not None and reached is None,
                   budget_exhausted=budget is not None and elapsed >= budget,
                   budget_overrun_s=max(0., elapsed-budget) if budget is not None else None)
    return quality
