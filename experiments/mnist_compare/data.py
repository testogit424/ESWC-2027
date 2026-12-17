"""Portable, fingerprinted bundles so both systems see exactly the same pixels."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_idx(root, stem, images):
    candidates = [Path(root)/stem, Path(root)/(stem+".gz"),
                  Path(root)/stem.replace("-idx", ".idx"),
                  Path(root)/"MNIST"/"raw"/stem, Path(root)/"MNIST"/"raw"/(stem+".gz")]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"MNIST file {stem} is missing in {root}; use prepare --download or supply IDX files")
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    if len(raw) < (16 if images else 8):
        raise ValueError(f"Truncated IDX header: {path}")
    magic, count = struct.unpack_from(">II", raw)
    if magic != (2051 if images else 2049) or count == 0:
        raise ValueError(f"Invalid MNIST IDX file: {path}")
    if images:
        rows, columns = struct.unpack_from(">II", raw, 8)
        if (rows, columns) != (28, 28) or len(raw) != 16+count*784:
            raise ValueError(f"Invalid MNIST image dimensions/length: {path}")
        return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, 784), hashlib.sha256(raw).hexdigest()
    if len(raw) != 8+count:
        raise ValueError(f"Invalid MNIST label count: {path}")
    labels = np.frombuffer(raw, dtype=np.uint8, offset=8)
    if np.any(labels > 9):
        raise ValueError("Invalid digit labels")
    return labels, hashlib.sha256(raw).hexdigest()


def prepare(root, train_count, test_count, pairs, seed, noise_sigma, download=False, validation_count=0):
    if min(train_count, test_count, pairs) <= 0 or not np.isfinite(noise_sigma) or noise_sigma < 0:
        raise ValueError("Counts must be positive and noise sigma nonnegative")
    if download:
        from torchvision.datasets import MNIST
        MNIST(root=str(root), train=True, download=True)
        MNIST(root=str(root), train=False, download=True)
    loaded = [load_idx(root, stem, image) for stem, image in [
        ("train-images-idx3-ubyte", True), ("train-labels-idx1-ubyte", False),
        ("t10k-images-idx3-ubyte", True), ("t10k-labels-idx1-ubyte", False)]]
    tx, ty, vx, vy = [x[0] for x in loaded]
    if validation_count < 0 or len(tx) != len(ty) or len(vx) != len(vy) or train_count + validation_count > len(tx) or test_count > len(vx):
        raise ValueError("Counts exceed dataset size or image/label counts disagree")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tx))
    # Reserve validation from the end: training prefixes stay nested as their size changes.
    ti, vi = order[:train_count], rng.permutation(len(vx))[:test_count]
    train = np.round(tx[ti].astype(float)/255, 6)
    clean = np.round(vx[vi].astype(float)/255, 6)
    noisy = np.round(np.clip(clean+rng.normal(0, noise_sigma, clean.shape), 0, 1), 6)
    shifted = np.zeros_like(clean.reshape(-1, 28, 28))
    shifted[:, 2:, 2:] = clean.reshape(-1, 28, 28)[:, :-2, :-2]
    pair_ids = rng.integers(0, test_count, size=(pairs, 2)).tolist()
    # Include identity/correlation tests in every workload.
    pair_ids[0] = [0, 0]
    if pairs > 1 and test_count > 1:
        pair_ids[1] = [0, 1]
    payload = {"schema_version": 1, "source": "MNIST", "selection_seed": seed,
               "source_sha256": [v[1] for v in loaded], "train_indices": ti.tolist(), "test_indices": vi.tolist(),
               "preprocessing": "28x28 grayscale; flattened row-major; pixels / 255 rounded to 6 decimals",
               "noise_sigma": noise_sigma, "shift_pixels_down_right": 2,
               "train_images": train.tolist(), "train_labels": ty[ti].astype(int).tolist(),
               "eval_images": {"clean": clean.tolist(), "noise": noisy.tolist(), "shift": shifted.reshape(-1, 784).tolist()},
               "test_labels": vy[vi].astype(int).tolist(), "pairs": pair_ids}
    if validation_count:
        indices = order[-validation_count:]
        payload.update(schema_version=2, validation_indices=indices.tolist(),
                       validation_images=np.round(tx[indices].astype(float)/255, 6).tolist(),
                       validation_labels=ty[indices].astype(int).tolist())
    payload["fingerprint"] = fingerprint(payload)
    return payload


def load_bundle(path):
    bundle = read_json(path)
    digest = bundle.pop("fingerprint")
    if fingerprint(bundle) != digest:
        raise ValueError("Dataset fingerprint mismatch: bundle was modified")
    bundle["fingerprint"] = digest
    if bundle["schema_version"] not in (1, 2) or not bundle["train_images"] or not bundle["test_labels"]:
        raise ValueError("Invalid dataset bundle")
    if bundle["schema_version"] == 2:
        indices = bundle["validation_indices"]
        if (not indices or len(indices) != len(set(indices)) or set(indices) & set(bundle["train_indices"])
                or len(indices) != len(bundle["validation_images"]) or len(indices) != len(bundle["validation_labels"])):
            raise ValueError("Invalid or overlapping validation split")
    return bundle
