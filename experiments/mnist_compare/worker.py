"""Worker entry point keeps neural runtimes out of the measurement controller."""
from pathlib import Path
import sys

from .data import read_json, write_json


def main():
    from .deepproblog_backend import run
    request, result, threads = sys.argv[1:]
    write_json(result, run(read_json(request), Path(result).parent, int(threads)))


if __name__ == "__main__":
    main()
