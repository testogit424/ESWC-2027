"""Reasoning scalability: time to answer the sum of k images, for growing k, from frozen digit distributions.

Each engine answers the same queries: for every k, `queries` groups of k distinct test images, and for every group the
full distribution of the sum of their digits (9k + 1 values). Two rule encodings are measured. `flat` is the addition
rule written for k images, one rule joining all k digits, so it has 10^k groundings. `chained` adds one image at a
time through partial sums, about 100 k^2 groundings. An engine stops at the first k that exceeds the time or memory
limit; the larger k are recorded as not attempted.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import fingerprint, read_json, write_json
from .metrics import distribution, latency
from .runner import binary_path, execute, metadata

ENCODINGS = ("flat", "chained")
TOLERANCE = 1e-7


def oracle(probabilities, group):
    """The exact distribution of the sum of the group's digits, by convolution."""
    total = np.array([1.0])
    for index in group:
        total = np.convolve(total, probabilities[index])
    return total


def groups_for(k, count, images, seed):
    rng = np.random.default_rng([seed, k])
    return [sorted(rng.choice(images, size=k, replace=False).tolist()) for _ in range(count)]


def run_scale(args, labels):
    request = read_json(args.input)
    probabilities = distribution(request["probabilities"], 10)
    if args.k_from < 1 or args.k_to < args.k_from or args.k_to > len(probabilities):
        raise ValueError("Choose 1 <= smallest k <= largest k <= number of images")
    backends = [b for b in args.backend_list]
    if "kolibrie" in backends:
        binary_path(args.kolibrie_bin)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    ks = list(range(args.k_from, args.k_to+1))
    config = {"k": ks, "queries": args.queries, "encodings": list(args.encodings), "repeats": args.repeats,
              "time_limit_s": args.limit_s, "memory_limit_gib": args.memory_gib, "threads": args.threads,
              "group_seed": args.group_seed, "oracle_absolute_tolerance": TOLERANCE,
              "probabilities": str(Path(args.input).resolve()), "probability_fingerprint": fingerprint(request["probabilities"])}
    report = {"schema_version": 1, "kind": "scaling", "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
              "config": config, "labels": labels, "environment": metadata(args.threads), "rows": []}
    write_json(out/"scale.json", report)
    groups = {k: groups_for(k, args.queries, len(probabilities), args.group_seed) for k in ks}
    for encoding in args.encodings:
        for backend in backends:
            stopped = None
            for k in ks:
                row = {"backend": backend, "engine": labels.get(backend, backend), "encoding": encoding, "k": k,
                       "queries": args.queries}
                if stopped:
                    report["rows"].append({**row, "status": "not attempted", "reason": stopped})
                    continue
                print(f"Scaling {backend} · {encoding} · k = {k}", flush=True)
                job = {"action": "scale", "probabilities": probabilities.tolist(), "groups": groups[k],
                       "encoding": encoding, "repeats": args.repeats}
                try:
                    result = execute(backend, job, out/f"{backend}-{encoding}"/f"k-{k:02d}", args.threads, args.kolibrie_bin,
                                     args.limit_s, memory_limit=args.memory_gib*2**30)
                except TimeoutError:
                    stopped = f"k = {k} took longer than {args.limit_s} s"
                    report["rows"].append({**row, "status": "time limit", "reason": stopped})
                except MemoryError:
                    stopped = f"k = {k} needed more than {args.memory_gib} GiB"
                    report["rows"].append({**row, "status": "memory limit", "reason": stopped})
                except Exception as exc:  # a crash ends this engine's series, not the experiment
                    stopped = f"k = {k} failed: {str(exc).splitlines()[0]}"
                    report["rows"].append({**row, "status": "failed", "reason": stopped})
                else:
                    errors = [float(np.max(np.abs(np.array(answer["sum"]) - oracle(probabilities, group))))
                              if len(answer["sum"]) == 9*k+1 else float("inf")
                              for answer, group in zip(result["answers"], groups[k], strict=True)]
                    error = max(errors)
                    phases = result.get("reasoning_phases") or []
                    row.update(status="ok", max_abs_error=error, exact=error <= TOLERANCE,
                               cold=latency(result["cold_bundle_s"]), warm=latency(result["warm_bundle_s"]),
                               peak_rss_mib=result["process"]["sampled_peak_rss_bytes"]/2**20,
                               derived_facts=phases[0].get("derived_facts") if phases else None,
                               metadata=result.get("metadata"))
                    report["rows"].append(row)
                write_json(out/"scale.json", report)
    report["status"] = "complete"
    write_json(out/"scale.json", report)
    print(f"Finished: {out/'scale.json'}")
    return 0
