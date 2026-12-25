"""GPU timing by kernel name, including custom calls expanding into multiple launches."""

import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np


def analyze(d):
    with gzip.open(next(d.rglob("*.trace.json.gz"))) as stream:
        ev = json.load(stream)["traceEvents"]
    kernels = [x for x in ev if x.get("pid") == 1 and "dur" in x]
    assert len(kernels) % 12 == 0
    n = len(kernels) // 12
    count = sum(e.get("name", "").startswith("cuGraphLaunch") for e in ev)
    print(
        d.name,
        n,
        "events per step",
        count,
        "graph launches",
        sum("cuda_graph_node_id" in e["args"] for e in kernels) / 12,
        "captured",
    )
    times = collections.Counter()
    for i in range(n):
        group = kernels[i::n]
        assert len({v["name"] for v in group}) == 1
        times[group[0]["name"]] += np.mean([v["dur"] for v in group])
    print("ms", sum(times.values()) / 1e3)
    for name, t in times.items():
        if any(x in name for x in ["lode", "aggregate", "qk", "coord", "potential"]):
            print(name[:88], round(t, 3))
    print("top", [(k[:38], round(v, 2)) for k, v in times.most_common(8)])


for root in sys.argv[1:]:
    for d in sorted(Path(root).iterdir()):
        if (d / "plugins").exists():
            analyze(d)
