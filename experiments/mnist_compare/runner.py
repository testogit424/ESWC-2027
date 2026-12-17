"""Subprocess isolation, resource measurements, and provenance."""
from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter, sleep

import psutil

from .data import fingerprint, read_json, write_json


def command_output(args, cwd=None):
    try:
        return subprocess.check_output(args, cwd=cwd, text=True, stderr=subprocess.DEVNULL, timeout=20).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def repository():
    configured = os.environ.get("KOLIBRIE_REPO")
    config = Path(__file__).resolve().parents[1]/"benchmark.local.json"
    if not configured and config.is_file():
        configured = read_json(config).get("kolibrie_repo")
        if configured and not Path(configured).is_absolute():
            configured = config.parent/configured
    if configured:
        root = Path(configured).expanduser().resolve()
        if not (root/"kolibrie"/"Cargo.toml").is_file():
            raise ValueError(f"Configured Kolibrie repository does not contain kolibrie/Cargo.toml: {root}")
        return root
    for root in Path(__file__).resolve().parents:
        if (root/"kolibrie"/"Cargo.toml").is_file():
            return root
    raise RuntimeError("Set KOLIBRIE_REPO, configure benchmark.local.json, or pass --kolibrie-bin")


def metadata(threads):
    try:
        repo = repository()
    except RuntimeError:
        repo = None
    packages = {}
    for package in ["deepproblog", "problog", "pysdd", "torch", "torchvision", "numpy", "psutil"]:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    host = {"hostname": platform.node(), "platform": platform.platform(), "cpu": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total}
    return {"host": host, "host_fingerprint": fingerprint(host), "python": sys.version,
            "packages": packages, "threads": threads, "device": "cpu",
            "rustc": command_output(["rustc", "--version"]),
            "git_commit": command_output(["git", "rev-parse", "HEAD"], repo) if repo else None,
            "git_dirty": bool(command_output(["git", "status", "--porcelain"], repo)) if repo else None,
            "source_fingerprint": source_fingerprint(repo)}


def source_fingerprint(repo):
    # Hash the source of the actual stack, including uncommitted edits.
    import hashlib
    h = hashlib.sha256()
    if repo is not None:
        for folder in ["shared", "datalog", "ml", "kolibrie"]:
            for path in sorted((repo/folder).rglob("*")):
                if path.is_file() and path.suffix in {".rs", ".toml"}:
                    h.update(path.relative_to(repo).as_posix().encode())
                    h.update(path.read_bytes())
        h.update((repo/"Cargo.lock").read_bytes())
    # Include the actual benchmark sources even when installed outside the Rust checkout.
    package = Path(__file__).resolve().parent
    for path in sorted(package.rglob("*.py")):
        h.update(("benchmark/"+path.relative_to(package).as_posix()).encode())
        h.update(path.read_bytes())
    project_file = package.parent/"pyproject.toml"
    if project_file.is_file():
        h.update(project_file.read_bytes())
    return h.hexdigest()


def binary_path(explicit=None):
    if explicit:
        binary = Path(explicit).resolve()
    else:
        binary = repository()/"target"/"release"/"examples"/("mnist_compare.exe" if os.name == "nt" else "mnist_compare")
    if not binary.is_file():
        raise FileNotFoundError("Build the Rust adapter first: cargo build --release -p kolibrie --features ml --example mnist_compare")
    return binary


def execute(backend, request, output_dir, threads, binary=None, timeout=1800, engines=None, memory_limit=None):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    request_path, result_path = output_dir/"request.json", output_dir/"result.json"
    write_json(request_path, request)
    engines = engines or {}
    if backend == "kolibrie":
        binary = binary_path(binary)
        command = [str(binary), str(request_path), str(result_path)]
    elif backend in engines:
        # An added engine: the command from the engines file, with this request's files filled in.
        from .engines import command as engine_command
        command = engine_command(engines[backend], request_path, result_path, threads)
    else:
        command = [sys.executable, "-m", "mnist_compare.worker", str(request_path), str(result_path), str(threads)]
    env = os.environ.copy()
    # Adapters launched as scripts must import this harness, even if their Python has an older copy installed.
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"]:
        env[key] = str(threads)
    env["PYTHONHASHSEED"] = str(request.get("seed", 0) % (2**32))
    started = perf_counter()
    peak = 0
    samples = 0
    cpu_by_process = {}
    with (output_dir/"worker.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        observer = psutil.Process(process.pid)
        try:
            while process.poll() is None:
                if perf_counter()-started > timeout:
                    raise TimeoutError(f"{backend} exceeded {timeout}s; see {output_dir/'worker.log'}")
                try:
                    # A Windows venv python.exe may be only a launcher. Include
                    # descendants so we measure the actual neural runtime.
                    rss = 0
                    for member in [observer, *observer.children(recursive=True)]:
                        try:
                            rss += member.memory_info().rss
                            times = member.cpu_times()
                            identity = (member.pid, member.create_time())
                            cpu_by_process[identity] = max(cpu_by_process.get(identity, 0), times.user+times.system)
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
                    peak = max(peak, rss)
                    if memory_limit and rss > memory_limit:
                        raise MemoryError(f"{backend} used more than {memory_limit/2**30:.1f} GiB; see {output_dir/'worker.log'}")
                    samples += 1
                except psutil.NoSuchProcess:
                    pass
                sleep(.01)
        finally:
            if process.poll() is None:
                try:
                    for child in reversed(observer.children(recursive=True)):
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            pass
                except psutil.NoSuchProcess:
                    pass
                process.kill()
            process.wait()
    if process.returncode:
        raise RuntimeError(f"{backend} exited with {process.returncode}; see {output_dir/'worker.log'}")
    result = read_json(result_path)
    result["process"] = {"wall_s": perf_counter()-started, "sampled_peak_rss_bytes": peak,
                         "sampled_cpu_s": sum(cpu_by_process.values()), "rss_samples": samples, "sampling_interval_s": .01,
                         "scope": "worker process tree including launcher/startup/setup/serialization; summed RSS can double-count shared pages and is sampled, not exact peak"}
    if backend in engines:
        result["engine_command"] = command
    if backend == "kolibrie":
        import hashlib
        result["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    write_json(result_path, result)
    return result
