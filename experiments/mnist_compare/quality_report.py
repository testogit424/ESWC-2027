"""Portable quality reports and SVG plots without optional plotting dependencies."""
from html import escape
from pathlib import Path

from .data import fingerprint, read_json


def pareto(points, costs):
    """Indices not strictly dominated: maximize accuracy, minimize every supplied cost."""
    return [i for i, p in enumerate(points) if not any(
        q["accuracy"] >= p["accuracy"] and all(q[k] <= p[k] for k in costs)
        and (q["accuracy"] > p["accuracy"] or any(q[k] < p[k] for k in costs))
        for j, q in enumerate(points) if i != j)]


def plot(path, points, cost, title, xlabel, engines, frontier=False):
    """`engines` fixes each engine's colour across every plot of a family."""
    width, height, left, top = 850, 440, 80, 55
    xmax = max((p[cost] for p in points), default=1) or 1
    xmax *= 1.08
    x = lambda value: left + value / xmax * 530
    y = lambda value: top + (1-value)*310
    colors = ["#2563eb", "#db2777", "#059669", "#9333ea", "#d97706"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             # Absolute lengths: Flet's SVG renderer (flutter_svg) cannot draw percentages and shows nothing.
             f'<rect width="{width}" height="{height}" fill="white"/>',
             '<g font-family="sans-serif" font-size="12" fill="#334155">',
             f'<text x="80" y="25" font-size="17">{escape(title)}</text>']
    for i in range(6):
        value = i/5
        parts += [f'<path d="M80 {y(value):.2f} H610" stroke="#e2e8f0"/>',
                  f'<text x="42" y="{y(value)+4:.2f}">{value:.1f}</text>',
                  f'<text x="{x(xmax*value):.2f}" y="385" text-anchor="middle">{xmax*value:.3g}</text>']
    if frontier:
        front = sorted((points[i] for i in pareto(points, [cost])), key=lambda p: p[cost])
        coords = " ".join(f'{x(p[cost]):.2f},{y(p["accuracy"]):.2f}' for p in front)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="#334155" stroke-dasharray="5 4"/>')
    for p in points:
        color = colors[engines.index(p["backend"]) % len(colors)]
        note = "; reasoning mismatch" if p["mismatch"] else ""
        title_text = escape(f'{p["backend"]}; seed {p["seed"]}; n={p["sample_count"]}; accuracy={p["accuracy"]:.4f}; {cost}={p[cost]:.5g}{note}')
        # Hollow: the run's reasoning missed the exact-oracle check. The plotted measurements do not depend on it.
        style = f'fill="white" stroke="{color}" stroke-width="2"' if p["mismatch"] else f'fill="{color}" fill-opacity=".7"'
        parts.append(f'<circle cx="{x(p[cost]):.2f}" cy="{y(p["accuracy"]):.2f}" r="5" {style}><title>{title_text}</title></circle>')
    legend = [(engine, f'fill="{colors[i % len(colors)]}"') for i, engine in enumerate(engines)]
    if any(p["mismatch"] for p in points):
        legend.append(("reasoning mismatch", 'fill="white" stroke="#334155" stroke-width="2"'))
    for i, (name, style) in enumerate(legend):
        parts += [f'<circle cx="640" cy="{65+i*25}" r="5" {style}/>',
                  f'<text x="652" y="{69+i*25}">{escape(name)}</text>']
    parts += [f'<text x="345" y="419" text-anchor="middle">{escape(xlabel)}</text>',
              '<text x="18" y="210" transform="rotate(-90 18 210)" text-anchor="middle">Held-out digit accuracy</text>',
              '</g></svg>']
    path.write_text("\n".join(parts), encoding="utf-8")


def append_quality_report(paths, output, lines):
    manifests = [read_json(path) for path in paths]
    # Every run of a validation-split experiment: an adapter without the stopping extension (Kolibrie)
    # has no checkpoints, but its held-out quality and cost belong in the same comparison.
    runs = [(m, r) for m in manifests if m["config"].get("training_control") for r in m["runs"]]
    if not runs:
        return
    lines += ["", "## Achieved quality", "",
              "Targets use validation accuracy only. All accuracy, calibration and task-success columns below use the separate test set. "
              "Task success is exact digit-sum accuracy on the fixed pairs. Censored runs remain in the table; no success-only mean is reported.", "",
              "| Engine | Seed | Labels | Policy | Validation target | Budget s | Target reached | Time to target s | Observed fit s | Stop | Budget overrun s | Test accuracy | NLL | Brier | ECE | Task success |",
              "|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    def number(v):
        return "—" if v is None else f"{v:.5g}"
    for m, r in runs:
        q, c, metric = r["quality"], m["config"]["training_control"], r["recognition"]["clean"]
        state = "reached" if q and q["target_reached"] else "censored" if q and q["censored"] else "not requested"
        timing = ([number(q["time_to_target_s"]), number(q["elapsed_s"]), q["stop_reason"], number(q["budget_overrun_s"])]
                  if q else ["—", "—", "fixed epochs", "—"])
        cells = [r["backend"], str(r["seed"]), str(r["sample_count"]), c["mode"], number(c["target_accuracy"]), number(c["budget_s"]), state, *timing]
        cells += [number(metric[k]) for k in ("accuracy", "nll", "brier", "ece_15_bins")]
        cells += [number(r["reasoning"]["addition"]["accuracy"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Budgets include setup and validation. They are cooperative: an in-flight minibatch or validation pass can overrun; "
              "the actual elapsed time and overrun are shown. An epoch-limit stop before the budget expires is not a completed fixed-budget measurement. "
              "A target first observed after the budget is censored. Validation cadence limits the resolution of time to target. "
              "*fixed epochs* marks an adapter without the stopping extension, such as Kolibrie's: it has no validation checkpoints "
              "and joins only epoch-limit experiments, so its held-out quality is compared at the same epoch limit.", "",
              "## Quality / cost trade-offs", "",
              "Plots separate dataset families, stopping policies, hosts, dependencies and source environments. "
              "Each point is one seed. Dashed lines mark observed pairwise Pareto frontiers (higher quality, lower cost), "
              "not statistical evidence of superiority. Hollow markers are runs whose reasoning missed the exact-oracle check; "
              "digit accuracy, latency and memory do not depend on reasoning, so those runs stay in the plots and frontiers, labelled. "
              "Sample plots keep validation/test data fixed and vary nested labelled subsets."]
    families = {}
    for m, r in runs:
        config = {k: v for k, v in m["config"].items() if k not in {"engines", "sample_sizes"}}
        env = m["environment"]
        family = fingerprint({"dataset": m.get("dataset_family", m["dataset_fingerprint"]), "config": config,
                              "environment": {k: env[k] for k in ("host_fingerprint", "source_fingerprint", "packages", "python", "rustc")}})
        families.setdefault(family, []).append((m, r))
    folder = Path(output).parent/(Path(output).stem + "-quality")
    folder.mkdir(parents=True, exist_ok=True)
    for family, group in families.items():
        # A replaced executable or adapter protocol is a distinct plotted engine variant.
        variants = {}
        for m, r in group:
            identity = fingerprint({"protocol": r.get("adapter_protocol"), "binary": r.get("binary_sha256"),
                                    "command": m["config"].get("engines", {}).get(r["backend"], {}).get("command")})[:8]
            variants.setdefault(r["backend"], set()).add(identity)
        def engine_label(m, r):
            if len(variants[r["backend"]]) == 1:
                return r["backend"]
            identity = fingerprint({"protocol": r.get("adapter_protocol"), "binary": r.get("binary_sha256"),
                                    "command": m["config"].get("engines", {}).get(r["backend"], {}).get("command")})[:8]
            return f'{r["backend"]} [{identity}]'
        points = [{"backend": engine_label(m, r), "seed": r["seed"], "sample_count": r["sample_count"],
                   "accuracy": r["recognition"]["clean"]["accuracy"], "latency": r["inference"]["clean"]["median_ms"],
                   "memory": r["training_worker"]["sampled_peak_rss_bytes"]/2**20,
                   "mismatch": not r["reasoning"]["semantics_pass"]} for m, r in group]
        engines = list(dict.fromkeys(p["backend"] for p in points))
        # Trade-offs are compared at equal sample counts; curves across counts are separate.
        for count in sorted({p["sample_count"] for p in points}):
            same = [p for p in points if p["sample_count"] == count]
            for cost, label in [("latency", "Neural inference median ms / batch"), ("memory", "Sampled training worker peak RSS MiB")]:
                path = folder/f"{family[:12]}-{count}-{cost}.svg"
                plot(path, same, cost, f"Quality vs {cost} · {count} labels · {family[:8]}", label, engines, True)
                lines += ["", f"![Quality versus {cost}]({folder.name}/{path.name})"]
            frontier = [same[i] for i in pareto(same, ["latency", "memory"])]
            lines += ["", f"Observed joint quality/latency/memory frontier, {count} labels: " +
                      ", ".join(f'{p["backend"]} seed {p["seed"]}' + (" (reasoning mismatch)" if p["mismatch"] else "")
                                for p in frontier) + "."]
        path = folder/f"{family[:12]}-samples.svg"
        plot(path, points, "sample_count", f"Sample efficiency · {family[:8]}", "Labelled training examples", engines)
        lines += ["", f"![Sample efficiency]({folder.name}/{path.name})"]
