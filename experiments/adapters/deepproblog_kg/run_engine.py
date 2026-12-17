"""Benchmark Studio entry point for DeepProbLog + knowledge graph.

    python run_engine.py REQUEST RESULT [THREADS] [--store oxigraph|rdflib] [--query pivot|star]

Needs the rdf-nesy framework importable in the Python that runs it (installed, or its src folder on a .pth path).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent))  # the Studio, for mnist_compare


def main(argv=None):
    parser = argparse.ArgumentParser(prog="deepproblog-kg", description=__doc__)
    parser.add_argument("request")
    parser.add_argument("result")
    parser.add_argument("threads", nargs="?", type=int, default=1)
    parser.add_argument("--store", choices=("oxigraph", "rdflib"), default="oxigraph")
    parser.add_argument("--query", choices=("pivot", "star"), default="pivot",
                        help="pivot: one row per pixel (default); star: one row per image with 784 variables, as "
                             "Kolibrie queries (very slow on external stores)")
    args = parser.parse_args(argv)
    try:
        import rdf_nesy  # noqa: F401
    except ImportError:
        sys.exit("DeepProbLog + knowledge graph needs the rdf-nesy framework in this Python environment. "
                 "Install it (pip install <rdf-nesy folder>) into the environment set for this engine.")
    from engine import run
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    result = run(request, Path(args.result).parent, args.threads, args.store, args.query)
    Path(args.result).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
