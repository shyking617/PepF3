"""Select validation records from trusted local dataset pickles."""

import pickle
import sys

import numpy as np

manifest, output, *files = sys.argv[1:]
with open(manifest) as source:
    data = np.genfromtxt(source, delimiter=",", names=True, dtype=None, encoding="utf8")
    records = [None] * len(data["dataset_index"])
    for fid, file in enumerate(files):
        with open(file, "rb") as f:
            dataset = pickle.load(f)
        for i in np.flatnonzero(data["fidelity"] == fid):
            row = dataset[data["split"][i]][int(data["dataset_index"][i])]
            records[i] = (row, fid)
        del dataset
if None in records:
    raise ValueError("missing dataset for fidelity")
with open(output, "xb") as f:
    pickle.dump(records, f)
