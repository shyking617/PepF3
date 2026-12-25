"""Optional fixed-graph inference. Importing PepF3 never loads the CUDA library."""

import hashlib
import json

import jax
import numpy as np

# Hash the architecture, including the preprocessing and energy definitions.
# Weights are deliberately excluded. Each program owns its parameter snapshot.
_ARCHITECTURES = {
    "13176aff5d037948b15440eaccf84e4c7ba926ed8d09dbb130f2174a6ccc4c6d",
    "855429a7c24d9cbe73dd84d0f3e72e48b3fbdbdc5090c02d2496546a8b7e6eb9",
}
DEFAULT_TAG = "cache+mean+lr+xyz+phi+qk"


def _unsupported(model, x):
    devices = jax.local_devices()
    if len(devices) != 1 or "A100" not in devices[0].device_kind or jax.config.x64_enabled:
        return "requires one visible A100 and FP32"
    config = dict(
        model._input_args,
        energy_terms=model.energy_terms,
        num_heads=model.num_heads,
        task_key=model.task_key,
    )
    weights = model.variables
    key = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
    if key not in _ARCHITECTURES:
        return "unrecognized architecture"
    if any(
        jax.numpy.issubdtype(a.dtype, jax.numpy.floating) and a.dtype != np.float32
        for a in jax.tree.leaves(weights)
    ):
        return "requires FP32 weights"
    if set(x.get("flags", {})) - {"minimum_image"} or "strain" in x:
        return "unsupported evaluation flags"
    n = len(x["species"])
    if (
        n == 0
        or n >= 2**31 // 768
        or x["coordinates"].shape != (n, 3)
        or x["coordinates"].dtype != np.float32
    ):
        return "requires nonempty FP32 coordinates"
    for name in ("graph", "graph_embed"):
        if name not in x:
            return "missing neighbor graph"
        src, dst = (np.asarray(x[name][k]) for k in ("edge_src", "edge_dst"))
        if (
            src.ndim != 1
            or src.shape != dst.shape
            or src.dtype != np.int32
            or dst.dtype != np.int32
            or src.size > 2**31 // 1024
            and name == "graph_embed"
            or src.size > 2**31 // 3
            or not src.size
            or np.any(src < 0)
            or np.any(dst < 0)
            or np.any(src > n)
            or np.any(dst > n)
            or np.any((src == n) != (dst == n))
        ):
            return "unsupported edge layout"
    try:
        from . import ops  # noqa: F401
    except (OSError, ImportError, AttributeError) as exc:
        return str(exc)
    return None


class FixedGraph:
    """Frozen mean E+F program. Rebuild after any graph, cell, metadata or weight change."""

    def __init__(self, model, inputs, backend):
        if backend not in ("auto", "cuda", "jax"):
            raise ValueError("backend must be auto, cuda or jax")
        if any(k.startswith("_fast_") for k in inputs):
            raise ValueError("use original preprocessed inputs")
        x = jax.device_put(inputs)
        self.reason = "explicit JAX" if backend == "jax" else _unsupported(model, x)
        if self.reason and backend == "cuda":
            raise ValueError(self.reason)
        self.backend = "jax" if self.reason else "cuda"
        from .deploy import prepare

        with jax.default_matmul_precision("highest"):
            self._fn, (self._variables, self._inputs) = prepare(
                model, x, "base" if self.reason else DEFAULT_TAG, checked=True
            )

    def energy_and_forces(self, coordinates=None):
        """Return (energy, forces) in model units, preserving input padding."""
        x = self._inputs
        if coordinates is not None:
            if isinstance(coordinates, jax.core.Tracer):
                raise TypeError("use the original potential for differentiation")
            if (
                coordinates.shape != x["coordinates"].shape
                or coordinates.dtype != x["coordinates"].dtype
            ):
                raise ValueError("coordinates must retain shape and dtype")
            x = dict(x, coordinates=coordinates)
        with jax.default_matmul_precision("highest"):
            return self._fn(self._variables, x)
