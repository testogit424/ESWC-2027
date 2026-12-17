"""Predicted distributions per anchor: what a network says about each resource, in the relation's output order.

The checks are the ones Kolibrie's engine makes: every row sums to one, and one anchor cannot receive two different
distributions (the same IRI must be the same choice everywhere, C1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .relation import NeuralRelation, Rows

TOLERANCE = 1e-6


@dataclass
class Distributions:
    relation: NeuralRelation
    anchors: list
    probabilities: np.ndarray   # (anchors, outputs), float64

    def __post_init__(self):
        self.probabilities = np.asarray(self.probabilities, dtype=np.float64)
        expected = (len(self.anchors), len(self.relation.outputs))
        if self.probabilities.shape != expected:
            raise ValueError(f"{self.relation.name}: probabilities of shape {self.probabilities.shape}, expected {expected}")
        if (self.probabilities < 0).any():
            raise ValueError(f"{self.relation.name}: negative probability")
        sums = self.probabilities.sum(axis=1)
        if len(sums) and np.abs(sums - 1).max() > TOLERANCE:
            k = int(np.abs(sums - 1).argmax())
            raise ValueError(f"{self.relation.name}: the distribution of {self.anchors[k]} sums to {sums[k]}")
        seen = {}
        for k, anchor in enumerate(self.anchors):
            j = seen.setdefault(anchor, k)
            if j != k and not np.array_equal(self.probabilities[j], self.probabilities[k]):
                raise ValueError(f"{self.relation.name}: {anchor} received two different distributions")

    @classmethod
    def from_mapping(cls, relation: NeuralRelation, values: dict) -> "Distributions":
        anchors = sorted(values)
        return cls(relation, anchors, np.asarray([values[a] for a in anchors], dtype=np.float64))

    def key(self) -> dict:
        return {anchor: k for k, anchor in enumerate(self.anchors)}

    @property
    def features(self) -> np.ndarray:
        """Frozen distributions feed a reasoner as inputs of an identity network."""
        return self.probabilities

    def select(self, anchors) -> "Distributions":
        key = self.key()
        missing = [a for a in anchors if a not in key]
        if missing:
            raise KeyError(f"no distribution for {missing[0]}")
        unique = sorted(set(anchors))
        return Distributions(self.relation, unique, self.probabilities[[key[a] for a in unique]])

    def annotations(self, predicate: str):
        """(anchor, predicate, output term, probability) for every non-zero probability, ready for `annotations.publish`."""
        return [(anchor, predicate, term, float(p)) for anchor, row in zip(self.anchors, self.probabilities)
                for term, p in zip(self.relation.outputs, row) if p != 0.0]

    def __len__(self):
        return len(self.anchors)


def predict(module, rows: Rows, *, batch_size: int = 1024) -> Distributions:
    """Run a PyTorch module over fetched rows (ML.PREDICT)."""
    import torch
    with torch.no_grad():
        values = torch.tensor(rows.features, dtype=torch.float64)
        out = [module(batch) for batch in values.split(batch_size)] if len(values) else []
        probabilities = torch.cat(out).numpy() if out else np.zeros((0, len(rows.relation.outputs)))
    return Distributions(rows.relation, list(rows.anchors), probabilities)
