"""Compare saved batch predictions against their CPU and paired GPU references."""

import pickle
import sys
from pathlib import Path

import numpy as np
from bench import validate

source, *paths = sys.argv[1:]
with open(source, "rb") as stream:
    rows = pickle.load(stream)
n = np.array([len(r["species"]) for r, _ in rows])
cases = [np.load(Path(path) / "pred.npz") for path in paths]
for i, j in ((0, 1), (0, 2), (1, 2)):
    de = abs(cases[i]["e"] - cases[j]["e"]) * 1000 / n
    df = abs(cases[i]["f"] - cases[j]["f"]) * 1000
    print(
        i,
        j,
        de.max(),
        df.mean(),
        np.percentile(df, 99),
        df.max(),
        np.argmax(de),
        np.searchsorted(n.cumsum(), np.argmax(df) // 3, side="right"),
    )
    validate([de.max(), df.mean(), np.percentile(df, 99), df.max()])
