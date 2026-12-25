"""Import compatible MessagePack weights without modifying their bytes."""
import argparse
from pathlib import Path

from flax import serialization


def import_model(source, destination):
    destination = Path(destination)
    if destination.suffix != ".model":
        raise ValueError("Expected a .model destination")
    payload = Path(source).read_bytes()
    state = serialization.msgpack_restore(payload)
    required = {"cutoff", "modules", "variables", "preprocessing"}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("Missing model configuration or parameters")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("xb") as f:
        f.write(payload)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        print(import_model(args.source, args.destination))
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
