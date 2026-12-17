from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .data import fingerprint, load_bundle, prepare, read_json, write_json
from .metrics import (answer_errors, classification, latency, max_answer_error, oracle, paired_accuracy_interval,
                      reasoning_metrics)
from .engines import load as load_engines, selected as selected_backends
from .runner import binary_path, execute, metadata
from .quality import policy, validate_result


def backends(args, needs):
    """The engines this command runs, the first being the one every other is compared with."""
    args.engine_table = load_engines(getattr(args, "engines", None))
    return selected_backends(args.backend, args.engine_table, needs)


def labels_of(args):
    return {**{"kolibrie": "Kolibrie", "deepproblog": "DeepProbLog"},
            **{k: e.get("label", k) for k, e in getattr(args, "engine_table", {}).items()}}


def reason_request(probabilities, pairs, repeats):
    return {"action": "reason", "probabilities": probabilities, "pairs": pairs, "repeats": repeats}


PROTOCOL_KEYS = ["protocol_version", "supervision", "execution_scope", "prediction_protocol",
                 "cold_operation", "warm_operation", "annotation_operation"]
KOLIBRIE_PROTOCOL = {"version": 3, "training": "TRAIN NEURAL RELATION in a Kolibrie program",
                     "prediction": "ML.PREDICT OUTPUT ?digit DISTRIBUTION",
                     "reasoning": "reference RULE program, one execution per pair",
                     "warm_operation": "probability recovery from retained SDD provenance"}


def reason_one(backend, request, folder, args, labels=None):
    output = execute(backend, request, folder, args.threads, args.kolibrie_bin, args.timeout, getattr(args, "engine_table", {}))
    output["metrics"] = reasoning_metrics(output["answers"], request["probabilities"], request["pairs"], labels)
    output["timing"] = {"cold": latency(output["cold_bundle_s"]), "warm": latency(output["warm_bundle_s"])}
    if "annotation_query_bundle_s" in output:
        output["timing"]["annotation_query"] = latency(output["annotation_query_bundle_s"])
    write_json(Path(folder)/"result.json", output)
    return output


def phase_timings(trained, reasoned, end_to_end_s):
    # Added engines need not split their fit time into data fetch and learning; missing phases stay unavailable.
    fit_s = trained["prepare_s"] + trained["train_s"]
    fetch, learning = trained.get("data_fetch_s"), trained.get("learning_s")
    return {"fit_s": fit_s, "data_fetch_s": fetch, "learning_s": learning,
            "other_fit_s": None if fetch is None or learning is None else fit_s - fetch - learning,
            "phase_labels": trained.get("phase_labels"), "inference_s": trained.get("inference_s"),
            "reasoning_s": reasoned["reasoning_s"], "end_to_end_s": end_to_end_s}


def adapter_protocol(trained, reasoned):
    protocol = {}
    for stage, output in [("train", trained), ("reason", reasoned)]:
        metadata = output.get("metadata") or {}
        selected = {key: metadata[key] for key in PROTOCOL_KEYS if key in metadata}
        if selected:
            protocol[stage] = selected
    return protocol or None


def program_phases(trained, reasoned):
    pairs = reasoned.get("reasoning_phases") or []
    if trained.get("program_timings") is None and not pairs:
        return None
    return {"training_program": trained.get("program_timings"),
            "eval_population_s": trained.get("eval_population_s"),
            "reasoning_parse_s": reasoned.get("parse_s"),
            "reasoning_per_pair_median_s": {key: float(np.median([pair[key] for pair in pairs])) for key in (pairs[0] if pairs else {})},
            "annotation_query": latency(reasoned["annotation_query_bundle_s"]) if reasoned.get("annotation_query_bundle_s") else None}


# What each pair of the check's fixture is there to catch, in the order of its pairs.
CHECK_CASES = ["Two certain digits", "One certain image used twice", "One uniform image used twice",
               "A uniform and a random distribution", "Two random distributions", "Two other random distributions",
               "A near-certain image used twice (0.999996 / 0.000004)", "A near-certain and a uniform image"]


def check(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(17)
    probabilities = np.concatenate([np.eye(10), np.full((1, 10), .1), rng.dirichlet(np.ones(10), size=4),
                                    [[.999996, .000004]+[0.0]*8]]).tolist()
    pairs = [[2, 3], [2, 2], [10, 10], [10, 11], [11, 12], [13, 14], [15, 15], [15, 10]]
    request = reason_request(probabilities, pairs, args.repeats)
    outputs = {}
    for backend in backends(args, ["reason"]):
        print(f"Checking {backend} exact reasoning", flush=True)
        outputs[backend] = reason_one(backend, request, out/backend, args)
    report = {"schema_version": 1, "kind": "semantic_check", "environment": metadata(args.threads),
              "probability_fingerprint": fingerprint(request), "results": outputs}
    expected = oracle(probabilities, pairs)
    errors = {backend: answer_errors(output["answers"], expected) for backend, output in outputs.items()}
    report["cases"] = [{"name": name, "pair": pair, "errors": {backend: errors[backend][index] for backend in errors}}
                       for index, (name, pair) in enumerate(zip(CHECK_CASES, pairs))]
    report["labels"] = labels_of(args)
    first, *others = list(outputs)
    if others:
        # Every engine against the first; the old single number is kept for Kolibrie against DeepProbLog.
        report["cross_backend_errors"] = {b: max_answer_error(outputs[first]["answers"], outputs[b]["answers"]) for b in others}
        if list(outputs) == ["kolibrie", "deepproblog"]:
            report["cross_backend_max_abs_error"] = report["cross_backend_errors"]["deepproblog"]
    report["passed"] = all(x["metrics"]["semantics_pass"] for x in outputs.values())
    write_json(out/"check.json", report)
    print(f"Semantic checks {'PASS' if report['passed'] else 'FAIL'}: {out/'check.json'}")
    return 0 if report["passed"] else 2


def run(args):
    sizes = getattr(args, "sample_sizes", None)
    if not sizes:
        return run_one(args)
    data = load_bundle(args.dataset)
    if len(set(sizes)) != len(sizes) or any(n > len(data["train_labels"]) for n in sizes):
        raise ValueError("Sample sizes must be unique and within the training split")
    if not data.get("validation_labels"):
        raise ValueError("Sample efficiency requires a prepared validation split")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifests, paths, codes = [], [], []
    for count in sorted(sizes):
        child = argparse.Namespace(**vars(args))
        child.out, child.train_limit, child.sample_sizes = str(out/f"samples-{count}"), count, None
        codes.append(run_one(child))
        paths.append(Path(child.out)/"run.json")
        manifests.append(read_json(paths[-1]))
    combined = {**manifests[0], "runs": [r for m in manifests for r in m["runs"]],
                "train_count": max(sizes), "dataset_fingerprint": data["fingerprint"],
                "paired_comparisons": [p for m in manifests for p in m["paired_comparisons"]],
                "sample_sizes": sorted(sizes), "sample_manifests": [p.relative_to(out).as_posix() for p in paths],
                "semantics_pass": all(code == 0 for code in codes)}
    combined["config"] = {**combined["config"], "sample_sizes": sorted(sizes)}
    combined["experiment_id"] = fingerprint([m["experiment_id"] for m in manifests])
    write_json(out/"run.json", combined)
    report_files(paths, out/"report.md")
    return max(codes)


def run_one(args):
    data = load_bundle(args.dataset)
    parent_fingerprint = data["fingerprint"]
    count = getattr(args, "train_limit", len(data["train_labels"]))
    if count != len(data["train_labels"]):
        data = {**data, **{k: data[k][:count] for k in ("train_images", "train_labels", "train_indices")}}
        data["fingerprint"] = fingerprint({k: v for k, v in data.items() if k != "fingerprint"})
    control = policy(getattr(args, "stopping", "epochs"), getattr(args, "target_accuracy", None),
                     getattr(args, "training_budget_s", None))
    requested = control["mode"] != "epochs" or control["target_accuracy"] is not None or control["budget_s"] is not None
    if requested and not data.get("validation_labels"):
        raise ValueError("Quality stopping requires validation data; prepare a new bundle with --validation-count")
    control = control if data.get("validation_labels") else None
    selected = backends(args, ["train", "reason"])
    sums = getattr(args, "supervision", "digits") == "sums"
    if sums:
        added = [b for b in selected if b not in ("kolibrie", "deepproblog")
                 and "sums" not in args.engine_table.get(b, {}).get("supervision", ["digits"])]
        if added:
            raise ValueError("Training on pair sums needs an engine that declares \"sums\" in its supervision; deselect "
                             + ", ".join(labels_of(args)[b] for b in added))
        if requested:
            raise ValueError("Training on pair sums uses fixed epochs: validation stopping would read digit labels")
        if count < 2:
            raise ValueError("Training on pair sums needs at least two training images")
    # Sums-only supervision pairs consecutive images of the (already shuffled) training split
    train_pairs = [[2*k, 2*k+1] for k in range(count//2)] if sums else None
    train_sums = [data["train_labels"][a]+data["train_labels"][b] for a, b in train_pairs] if sums else None
    if requested and "kolibrie" in selected:
        raise ValueError("Kolibrie's existing adapter supports fixed epochs only; select another engine for validation-target or time-budget stopping")
    if "kolibrie" in selected:
        binary_path(args.kolibrie_bin)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = {"epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
              "architecture": [784, 64, 32, 10], "optimizer": "Adam", "dtype": "float64",
              "training_circuit_cache": ("DeepProbLog: on, one cached circuit per query shape (its MNIST example); "
                                         "Kolibrie compiles every training example anew"
                                         if getattr(args, "training_cache", "off") == "native" else
                                         "off: both engines compile every training example anew"),
              "reasoning_repeats": args.repeats,
              "threads": args.threads,
              "supervision": (f"pair sums only: consecutive training images form {len(train_pairs)} pairs, and the engines "
                              "receive each pair's sum and no digit label") if sums else "individual digit labels"}
    config["oracle_absolute_tolerance"] = 1e-7
    config["training_control"] = control
    if "kolibrie" in selected:
        config["kolibrie_protocol"] = {**KOLIBRIE_PROTOCOL, "training": "TRAIN NEURAL RELATION with TARGET { ?q mnist:sum ?s } "
                                       "derived by the N3 addition rule"} if sums else KOLIBRIE_PROTOCOL
    experiment_id = fingerprint({"dataset": data["fingerprint"], "config": config})
    config["engines"] = {b: {"label": labels_of(args)[b], **({"command": args.engine_table[b]["argv"]} if b in args.engine_table else {})}
                         for b in selected}
    manifest = {"schema_version": 4, "kind": "benchmark", "status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_family": parent_fingerprint, "validation_count": len(data.get("validation_labels", [])),
                "dataset_fingerprint": data["fingerprint"], "dataset_source": data["source"],
                "train_count": len(data["train_labels"]), "test_count": len(data["test_labels"]),
                "supervision": "sums" if sums else "digits", "train_pair_count": len(train_pairs) if sums else None,
                "pair_count": len(data["pairs"]), "experiment_id": experiment_id,
                "config": config, "environment": metadata(args.threads), "runs": [], "paired_comparisons": [],
                "limitations": ["Seeds control each implementation separately; weights and shuffle orders are not identical across languages.",
                    ("Pair-sum supervision only: no engine sees a digit label of a training image; digit labels are used only to compute the sums and to score test predictions."
                     if sums else "Digit supervision only; addition is evaluated, not used for training."),
                    "Recognition timing is neural inference; reasoning timing uses precomputed distributions.",
                    "Cold/warm reasoning measures the public adapter operations, not matching internal compiler phases.",
                    "RSS and CPU usage are sampled over the full worker lifetime.",
                    "Do not attribute speed differences across different hosts to the reasoning system alone."]}
    write_json(out/"run.json", manifest)
    all_pass = True
    for seed_index, seed in enumerate(args.seeds):
        raw = {}
        # Alternate order to reduce systematic thermal/order bias.
        for backend in selected[::1 if seed_index % 2 == 0 else -1]:
            print(f"Training {backend}, seed {seed}", flush=True)
            supervision = {"supervision": "sums", "train_pairs": train_pairs, "train_sums": train_sums} if sums \
                else {"train_labels": data["train_labels"]}
            request = {"action": "train", "train_images": data["train_images"], **supervision,
                       "eval_images": data["eval_images"], "seed": seed,
                       "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate}
            if backend != "kolibrie":
                # DeepProbLog's circuit cache; engines without one ignore the field
                request["training_cache"] = getattr(args, "training_cache", "off")
            folder = out/f"seed-{seed}"/backend
            backend_control = control if backend != "kolibrie" else None
            if backend_control:
                request.update(training_control=backend_control, validation_images=data["validation_images"],
                               validation_labels=data["validation_labels"])
            end_to_end_start = perf_counter()
            trained = execute(backend, request, folder/"train", args.threads, args.kolibrie_bin, args.timeout, args.engine_table)
            quality = validate_result(trained, backend_control) if backend_control else None
            if quality and "validation_probabilities" in quality:
                quality["validation"] = classification(quality["validation_probabilities"], data["validation_labels"])
            raw[backend] = trained
            recognition = {name: classification(p, data["test_labels"]) for name, p in trained["probabilities"].items()}
            request = reason_request(trained["probabilities"]["clean"], data["pairs"], args.repeats)
            print(f"Evaluating {backend} reasoning, seed {seed}", flush=True)
            reasoned = reason_one(backend, request, folder/"reason", args, data["test_labels"])
            end_to_end_s = perf_counter()-end_to_end_start
            raw[backend]["reasoning"] = reasoned
            all_pass &= reasoned["metrics"]["semantics_pass"]
            entry = {"backend": backend, "seed": seed, "recognition": recognition, "reasoning": reasoned["metrics"],
                     "sample_count": count, "quality": quality,
                     "prepare_s": trained["prepare_s"], "train_s": trained["train_s"],
                     **phase_timings(trained, reasoned, end_to_end_s),
                     "inference": {name: latency(times, len(data["test_labels"])) for name, times in trained["inference_batch_s"].items()},
                     "reasoning_timing": reasoned["timing"], "training_worker": trained["process"],
                     "reasoning_worker": reasoned["process"],
                     "binary_sha256": trained.get("binary_sha256"),
                     "adapter_protocol": adapter_protocol(trained, reasoned),
                     "adapter_metadata": {"train": trained.get("metadata"), "reason": reasoned.get("metadata")},
                     "program_phases": program_phases(trained, reasoned),
                     "syntax_vs_direct_max_abs_diff": trained.get("syntax_vs_direct_max_abs_diff"),
                     "rust_oracle_max_abs_error": reasoned.get("rust_oracle_max_abs_error"),
                     "robustness_accuracy_drop": {name: recognition["clean"]["accuracy"]-m["accuracy"] for name, m in recognition.items() if name != "clean"}}
            manifest["runs"].append(entry)
            write_json(out/"run.json", manifest)
        reference = selected[0]
        for other in selected[1:]:
            # Run every other engine on the *same* probabilities as the first. The first's own result is reused.
            shared = raw[reference]["probabilities"]["clean"]
            folder = out/f"seed-{seed}"/f"shared-probabilities-{other}"
            frozen = reason_one(other, reason_request(shared, data["pairs"], args.repeats), folder, args, data["test_labels"])
            error = max_answer_error(raw[reference]["reasoning"]["answers"], frozen["answers"])
            all_pass &= frozen["metrics"]["semantics_pass"] and error <= 1e-7
            comparison = {"seed": seed, "reference": reference, "engine": other,
                "sample_count": count,
                "recognition_accuracy": paired_accuracy_interval(shared, raw[other]["probabilities"]["clean"], data["test_labels"], seed),
                "frozen_reasoning_max_abs_error": error, "frozen_metrics": frozen["metrics"],
                "frozen_reasoning_timing": {reference: raw[reference]["reasoning"]["timing"], other: frozen["timing"]}}
            if (reference, other) == ("kolibrie", "deepproblog"):
                comparison["frozen_deepproblog_metrics"] = frozen["metrics"]  # the name earlier readers of run.json use
            manifest["paired_comparisons"].append(comparison)
            write_json(out/"run.json", manifest)
    manifest["semantics_pass"] = bool(all_pass)
    manifest["status"] = "complete"
    write_json(out/"run.json", manifest)
    report_files([out/"run.json"], out/"report.md")
    print(f"Finished: {out/'report.md'}; strict probability checks {'PASS' if all_pass else 'FAIL (see report)'}")
    return 0 if all_pass else 2


def reason(args):
    request = read_json(args.input)
    if request.get("action") != "reason":
        raise ValueError("Use a saved reason/request.json containing frozen digit probabilities and pairs")
    if args.repeats is not None:
        request["repeats"] = args.repeats
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for backend in backends(args, ["reason"]):
        results[backend] = reason_one(backend, request, out/backend, args)
    passed = all(r["metrics"]["semantics_pass"] for r in results.values())
    write_json(out/"reason.json", {"schema_version": 1, "kind": "frozen_reasoning", "environment": metadata(args.threads),
                                   "labels": labels_of(args),
                                   "input_fingerprint": fingerprint(request), "results": results, "passed": passed})
    print(f"Frozen reasoning {'PASS' if passed else 'FAIL'}: {out/'reason.json'}")
    return 0 if passed else 2


def report_files(paths, output):
    # A sample sweep is a collection of distinct experiments, never repeated seeds in one group.
    expanded = []
    for path in paths:
        children = read_json(path).get("sample_manifests")
        expanded.extend([Path(path).parent/child for child in children] if children else [Path(path)])
    paths = expanded
    groups = {}
    for path in paths:
        manifest = read_json(path)
        if manifest.get("kind") != "benchmark":
            raise ValueError(f"Expected a benchmark run.json: {path}")
        if manifest.get("status") != "complete":
            raise ValueError(f"Incomplete benchmark; inspect its worker logs: {path}")
        env = manifest["environment"]
        # Hosts, source revisions and dependency environments must not be pooled.
        environment_id = fingerprint({k: env[k] for k in ["host_fingerprint", "source_fingerprint", "packages", "python", "rustc"]})
        for row in manifest["runs"]:
            protocol = fingerprint(row["adapter_protocol"]) if row.get("adapter_protocol") else None
            key = (manifest["experiment_id"], environment_id, row["backend"], row.get("binary_sha256"), protocol)
            group = groups.setdefault(key, {"manifest": manifest, "rows": {}})
            if row["seed"] in group["rows"]:
                raise ValueError(f"Duplicate seed {row['seed']} for {row['backend']} in the same experiment/environment")
            group["rows"][row["seed"]] = row
    lines = ["# MNIST comparison", "", "Each row is a separate experiment, machine, source/dependency environment and backend. Different machines are never pooled.", "",
             "Mean ± sample standard deviation across seeds. A single seed has no variance estimate. Accuracy is a fraction.", "",
             "| Experiment | Host | Backend | Seeds | Digit accuracy | Macro F1 | NLL | Brier | ECE | Addition accuracy | Fit seconds | Peak RSS MiB | Semantics |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]

    def stats(values):
        values = list(values)
        text = f"{np.mean(values):.4f}"
        return text + (f" ± {np.std(values, ddof=1):.4f}" if len(values) > 1 else " (n=1)")

    for (experiment, environment_id, backend, _, _), group in groups.items():
        manifest, rows = group["manifest"], list(group["rows"].values())
        metrics = [r["recognition"]["clean"] for r in rows]
        values = [experiment[:8]+"/"+environment_id[:8], manifest["environment"]["host"]["hostname"].replace("|", " "), backend, str(len(rows))]
        values.extend(stats(m[key] for m in metrics) for key in ["accuracy", "macro_f1", "nll", "brier", "ece_15_bins"])
        values.extend([stats(r["reasoning"]["addition"]["accuracy"] for r in rows), stats(r["fit_s"] for r in rows),
                       stats(r["training_worker"]["sampled_peak_rss_bytes"]/2**20 for r in rows),
                       "PASS" if all(r["reasoning"]["semantics_pass"] for r in rows) else "FAIL"])
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "Fit time includes backend setup and training. Dataset download, Rust compilation, worker startup and JSON I/O are excluded.", "",
                  "## Robustness and latency", "",
                  "| Experiment/environment | Backend | Noise accuracy | Shift accuracy | Clean images/s | Cold reasoning median ms | Warm reasoning median ms |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for (experiment, environment_id, backend, _, _), group in groups.items():
        rows = list(group["rows"].values())
        values = [experiment[:8]+"/"+environment_id[:8], backend]
        values.extend(stats(r["recognition"][name]["accuracy"] for r in rows) for name in ["noise", "shift"])
        values.append(stats(r["inference"]["clean"]["items_per_s"] for r in rows))
        values.extend(stats(r["reasoning_timing"][phase]["median_ms"] for r in rows) for phase in ["cold", "warm"])
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "Reasoning latency is per bundle of 25 answers. The two adapters have different caching/evaluation machinery; see README for timing boundaries.", "",
                  "## Phase timing", "",
                  "| Experiment/environment | Backend | Fit s | Data fetch s | Learning s | Other fit s | Clean inference s | Reasoning s | End-to-end s |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])

    def phase(rows, value):
        values = [value(r) for r in rows]
        return "unavailable" if any(v is None for v in values) else stats(values)

    for (experiment, environment_id, backend, _, _), group in groups.items():
        rows = list(group["rows"].values())
        values = [experiment[:8]+"/"+environment_id[:8], backend, stats(r["fit_s"] for r in rows)]
        values.extend(phase(rows, lambda r, key=key: r.get(key)) for key in ["data_fetch_s", "learning_s", "other_fit_s"])
        values.append(phase(rows, lambda r: r.get("inference_s", {}).get("clean")))
        values.extend(phase(rows, lambda r, key=key: r.get(key)) for key in ["reasoning_s", "end_to_end_s"])
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["",
                  "- **Data fetch** is backend-specific preparation of training inputs. Kolibrie: RDF/SPARQL training-row query and row conversion, inside train seconds. DeepProbLog: training-image tensor construction, inside setup seconds.",
                  "- **Learning** is the epoch loop: shuffling, grounding/feature parsing, circuit compilation, gradients and optimizer updates.",
                  "- **Other fit** is fit seconds minus data fetch and learning: RDF population, declaration parsing, row sorting and model initialization (Kolibrie), or network, model, engine and query construction (DeepProbLog).",
                  "- **Clean inference** is the absolute time for all clean evaluation batches after one untimed warm-up batch. **Reasoning** is the total for all reasoning bundles, including cold and warm repeats.",
                  "- **End-to-end** runs from training worker launch through reasoning metrics, including worker startup, JSON serialization and intervening evaluation. It excludes dataset acquisition, compilation and cross-backend comparisons.",
                  "- Version 1 manifests did not record these phases; they are shown as unavailable, not zero.", "",
                  "## Kolibrie program phases", "",
                  "| Experiment/environment | Backend | Parse s | Training s | Prediction input s | ML.PREDICT inference s | Prediction publication s | Pair inference ms | Pair probability recovery ms | Pair publication ms | Annotation query median ms |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])

    def program_phase(rows, value):
        return phase(rows, lambda r: value(r["program_phases"]) if r.get("program_phases") else None)

    for (experiment, environment_id, backend, _, _), group in groups.items():
        if backend != "kolibrie":
            continue
        rows = list(group["rows"].values())
        values = [experiment[:8]+"/"+environment_id[:8], backend]
        values.extend(program_phase(rows, lambda p, key=key: (p.get("training_program") or {}).get(key))
                      for key in ["parse_s", "training_s", "prediction_input_s", "neural_inference_s", "prediction_publication_s"])
        values.extend(program_phase(rows, lambda p, key=key: None if key not in p["reasoning_per_pair_median_s"] else 1000*p["reasoning_per_pair_median_s"][key])
                      for key in ["logical_inference_s", "probability_recovery_s", "result_publication_s"])
        values.append(program_phase(rows, lambda p: (p.get("annotation_query") or {}).get("median_ms")))
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["",
                  "- **Parse** compiles the training/prediction program. **Training** is TRAIN NEURAL RELATION inside the program, including lowering and artifact staging. **Prediction input** is the ML.PREDICT INPUT SELECT and feature conversion; **ML.PREDICT inference** is the forward passes inside the program; **prediction publication** validates the distributions into the snapshot.",
                  "- Pair columns are medians over pairs of one RULE-program execution: joint SDD fixpoint, probability recovery for every published hypothesis, and result publication with RDF-star annotations.",
                  "- **Annotation query** rereads published `prob:value` annotations through SPARQL-star. It is a separate metric; warm reasoning is probability recovery from retained provenance.",
                  "- Manifests without these fields show them as unavailable, not zero.", "",
                  "## Matched probability checks", ""])
    for path in paths:
        manifest = read_json(path)
        comparisons = manifest.get("paired_comparisons", [])
        if comparisons:
            error = max(r["frozen_reasoning_max_abs_error"] for r in comparisons)
            lines.append(f"- {Path(path).as_posix()}: maximum cross-engine absolute probability error {error:.3g}; "
                         f"{'PASS' if manifest.get('semantics_pass') else 'FAIL'}. Paired recognition intervals are in run.json.")
        else:
            lines.append(f"- {Path(path).as_posix()}: only one backend was run; no direct paired comparison.")
    lines.extend(["", "## Interpretation", "",
                  "- Recognition: accuracy, per-class recall/F1 and confusion matrices describe different error patterns.",
                  "- Probability quality: lower negative log likelihood (NLL), Brier score and calibration error (ECE) are better; ECE is sensitive to sample size and bins.",
                  "- Reasoning: addition/category accuracy measures the full learned result. Oracle errors test logical probability semantics independently of classifier quality.",
                  "- Robustness: noise and a two-pixel shift use the same labels and corruptions for both systems. These are stress tests, not proof of generalization to real photographs.",
                  "- Cost: inspect setup/training time, inference batch median/p95/throughput, cold/warm reasoning and sampled worker RSS in run.json.",
                  "- Matched frozen probabilities isolate reasoning; they are evaluated on both backends when --backend both is used.",
                  "- Paired bootstrap intervals in run.json quantify test-example uncertainty for fixed models. Seed mean/std quantify training variability; they are not interchangeable.",
                  "- Use only validation observations for tuning and stopping. Test metrics are final held-out evaluation, never stopping inputs.",
                  "- Compare speed primarily on the same host and thread count; compilation and downloads are outside measured phases.",
                  "- Training uses digit labels; this experiment does not evaluate learning solely from addition labels.", ""])
    from .quality_report import append_quality_report
    append_quality_report(paths, output, lines)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text("\n".join(lines), encoding="utf-8")


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def seed_value(value):
    value = int(value)
    if not 0 <= value < 2**63:
        raise argparse.ArgumentTypeError("seed must be in [0, 2**63)")
    return value


def parser():
    p = argparse.ArgumentParser(description="Compare Kolibrie and DeepProbLog on MNIST recognition and exact reasoning")
    commands = p.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Create a shared, fingerprinted MNIST bundle")
    prep.add_argument("--data-dir", default="data")
    prep.add_argument("--out", required=True)
    prep.add_argument("--download", action="store_true")
    prep.add_argument("--train-count", type=positive, default=300)
    prep.add_argument("--test-count", type=positive, default=100)
    prep.add_argument("--validation-count", type=positive, default=100, help="Held out from training IDX files")
    prep.add_argument("--pairs", type=positive, default=20)
    prep.add_argument("--seed", type=seed_value, default=42)
    prep.add_argument("--noise-sigma", type=float, default=.15)
    for name, help_text in [("run", "Train and evaluate on the same prepared data"),
                            ("check", "Check exact semantics on known probability fixtures, no MNIST needed"),
                            ("reason", "Replay frozen probabilities on another system or machine")]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--backend", nargs="+", default=["both"],
                         help="kolibrie, deepproblog, both, or ids from --engines; the first is the reference")
        cmd.add_argument("--engines", help="JSON list of added engines: id, label, argv, stages (see ML_PROTOCOL.md)")
        cmd.add_argument("--out", required=True, help="New output directory; existing results are never overwritten")
        cmd.add_argument("--kolibrie-bin", help="Path to a release-built mnist_compare executable")
        cmd.add_argument("--threads", type=positive, default=1)
        cmd.add_argument("--repeats", type=positive, default=3)
        cmd.add_argument("--timeout", type=positive, default=1800, help="Seconds per worker")
        if name == "run":
            cmd.add_argument("--dataset", required=True)
            cmd.add_argument("--seeds", nargs="+", type=seed_value, default=[0, 1, 2])
            cmd.add_argument("--epochs", type=positive, default=3)
            cmd.add_argument("--batch-size", type=positive, default=16)
            cmd.add_argument("--learning-rate", type=float, default=.001)
            cmd.add_argument("--stopping", choices=["epochs", "target", "budget"], default="epochs")
            cmd.add_argument("--target-accuracy", type=float, help="Predefined validation digit accuracy in [0,1]")
            cmd.add_argument("--training-budget-s", type=float, help="Fit wall-time budget, checked at minibatch boundaries")
            cmd.add_argument("--sample-sizes", nargs="+", type=positive, help="Nested labelled training subset sizes")
            cmd.add_argument("--training-cache", choices=["off", "native"], default="off",
                             help="off: DeepProbLog compiles every training query anew, as Kolibrie does; native: "
                                  "DeepProbLog caches one circuit per query shape, as its own MNIST example does")
            cmd.add_argument("--supervision", choices=["digits", "sums"], default="digits",
                             help="digits: one label per training image; sums: consecutive training images form pairs and "
                                  "the engines receive only each pair's sum (DeepProbLog's MNIST addition protocol)")
        if name == "reason":
            cmd.add_argument("--input", required=True)
            cmd.set_defaults(repeats=None)
    scale = commands.add_parser("scale", help="Reasoning time against k: the sum of k images from frozen probabilities")
    scale.add_argument("--backend", nargs="+", default=["both"], help="kolibrie, deepproblog or both")
    scale.add_argument("--out", required=True, help="New output directory")
    scale.add_argument("--input", required=True, help="A saved reason/request.json with the digit probabilities")
    scale.add_argument("--kolibrie-bin", help="Path to a release-built mnist_compare executable")
    scale.add_argument("--k-from", type=positive, default=2)
    scale.add_argument("--k-to", type=positive, default=8)
    scale.add_argument("--queries", type=positive, default=5, help="Groups of k images per k")
    scale.add_argument("--encodings", nargs="+", choices=["flat", "chained"], default=["flat", "chained"])
    scale.add_argument("--repeats", type=positive, default=3)
    scale.add_argument("--limit-s", type=positive, default=300, help="Time limit per engine and k, worker startup included")
    scale.add_argument("--memory-gib", type=float, default=12, help="Memory limit per engine and k")
    scale.add_argument("--group-seed", type=seed_value, default=0)
    scale.add_argument("--threads", type=positive, default=1)
    ablation = commands.add_parser("ablation", help="Choice identity: one prediction per image against one per occurrence")
    ablation.add_argument("--out", required=True, help="New output directory")
    ablation.add_argument("--kolibrie-bin", help="Path to a release-built mnist_compare executable")
    ablation.add_argument("--parts", nargs="+", choices=["reasoning", "training"], default=["reasoning", "training"])
    ablation.add_argument("--input", help="Reasoning: a saved reason/request.json with the digit probabilities")
    ablation.add_argument("--dataset", help="Training: the prepared dataset bundle")
    ablation.add_argument("--shares", nargs="+", type=float, default=[0, .1, .25, .5], help="Shares of self-pairs, 0 to 1")
    ablation.add_argument("--queries", type=positive, default=100, help="Queries per reasoning workload")
    ablation.add_argument("--workload-seed", type=seed_value, default=0)
    ablation.add_argument("--train-count", type=positive, default=3000, help="Training images; consecutive ones form pairs")
    ablation.add_argument("--seeds", nargs="+", type=seed_value, default=[0, 1, 2, 3, 4])
    ablation.add_argument("--epochs", type=positive, default=3)
    ablation.add_argument("--batch-size", type=positive, default=2)
    ablation.add_argument("--learning-rate", type=float, default=.001)
    ablation.add_argument("--threads", type=positive, default=1)
    ablation.add_argument("--timeout", type=positive, default=1800, help="Seconds per worker")
    report = commands.add_parser("report", help="Aggregate runs while separating hosts and configurations")
    report.add_argument("inputs", nargs="+")
    report.add_argument("--out", required=True)
    return p


def main():
    args = parser().parse_args()
    try:
        if args.command == "prepare":
            if Path(args.out).exists():
                raise ValueError("Output bundle already exists")
            bundle = prepare(args.data_dir, args.train_count, args.test_count, args.pairs, args.seed, args.noise_sigma, args.download, args.validation_count)
            write_json(args.out, bundle)
            print(f"Prepared {args.out}; fingerprint {bundle['fingerprint']}")
            return
        if args.command == "report":
            report_files(args.inputs, args.out)
            print(f"Wrote {args.out}")
            return
        if args.command == "run" and (not np.isfinite(args.learning_rate) or args.learning_rate <= 0 or len(set(args.seeds)) != len(args.seeds)):
            raise ValueError("Learning rate must be positive and finite; seeds must be unique")
        if args.command == "ablation":
            if "reasoning" in args.parts and not args.input:
                raise ValueError("The reasoning ablation needs --input, a saved reason/request.json")
            if "training" in args.parts and not args.dataset:
                raise ValueError("The training ablation needs --dataset")
            from .ablation import run_ablation
            raise SystemExit(run_ablation(args))
        if args.command == "scale":
            from .scale import run_scale
            unknown = set(args.backend) - {"both", "kolibrie", "deepproblog"}
            if unknown:
                raise ValueError("The scalability test runs Kolibrie and DeepProbLog only")
            args.backend_list = [b for b in ["kolibrie", "deepproblog"] if "both" in args.backend or b in args.backend]
            raise SystemExit(run_scale(args, {"kolibrie": "Kolibrie", "deepproblog": "DeepProbLog"}))
        code = {"run": run, "check": check, "reason": reason}[args.command](args)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    raise SystemExit(code)


if __name__ == "__main__":
    main()
