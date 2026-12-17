"""Engines besides Kolibrie and DeepProbLog: any command that answers the same two requests (see ML_PROTOCOL.md).

An engines file is a JSON list of {"id", "label", "argv", "stages"}. Each argument of argv may contain {request},
{result}, {threads}, {work} (the engine's output folder) and {python} (the interpreter running this harness, so that
a Windows virtual environment is used rather than the base Python its launcher starts); they are filled in for every
request. "stages" lists
what the engine can do: "train" (learn digits, then give class distributions) and "reason" (answer the 25 questions
of each pair from given distributions). A run needs both; the semantic check and frozen replays need "reason".
"""
from __future__ import annotations
import sys
from pathlib import Path

from .data import read_json

BUILT_IN = ("kolibrie", "deepproblog")
STAGES = ("train", "reason")


def load(path):
    """{id: engine} from an engines file; empty without one."""
    if not path:
        return {}
    engines = {}
    for engine in read_json(path):
        if engine["id"] in BUILT_IN or engine["id"] == "both":
            raise ValueError(f"An added engine cannot be called {engine['id']}")
        if not engine.get("argv"):
            raise ValueError(f"Engine {engine['id']} has no command")
        unknown = set(engine.get("stages", STAGES)) - set(STAGES)
        if unknown:
            raise ValueError(f"Engine {engine['id']}: unknown stages {sorted(unknown)}")
        engines[engine["id"]] = {"stages": list(STAGES), **engine}
    return engines


def command(engine, request_path, result_path, threads):
    values = {"request": str(request_path), "result": str(result_path), "threads": str(threads),
              "work": str(Path(result_path).parent), "python": sys.executable}
    argv = []
    for argument in engine["argv"]:
        for key, value in values.items():
            argument = argument.replace("{" + key + "}", value)
        argv.append(argument)
    return argv


def selected(names, engines, needs):
    """The backends to run, in the order given: 'both' is Kolibrie then DeepProbLog. Every one must exist and offer
    the stages the command needs."""
    order = []
    for name in names:
        for backend in (BUILT_IN if name == "both" else [name]):
            if backend not in BUILT_IN and backend not in engines:
                raise ValueError(f"Unknown engine {backend}; add it to the engines file")
            missing = [s for s in needs if backend in engines and s not in engines[backend]["stages"]]
            if missing:
                raise ValueError(f"{engines[backend].get('label', backend)} cannot {' or '.join(missing)}; "
                                 "this experiment needs it")
            if backend not in order:
                order.append(backend)
    if not order:
        raise ValueError("Choose at least one engine")
    return order
