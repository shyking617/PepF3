"""Frozen-weight mean E+F for a moving, single-system MD trajectory."""

import jax
import jax.numpy as jnp
import numpy as np

from . import DEFAULT_TAG, _unsupported
from .deploy import prepare


def dynamic_csr(graph, n, *, layout="general"):
    """Index current edge IDs, excluding padding at n. Never cache IDs across steps."""

    def rows(key):
        counts = jnp.bincount(key, length=n + 1)
        ptr = jnp.concatenate((jnp.zeros(1, jnp.int32), jnp.cumsum(counts[:n])))
        # Include the sentinel n in the sort key's range.
        order = jnp.argsort(key.astype(jnp.uint16) if n < 65536 else key, stable=True)
        return ptr, order

    ptr, ids = rows(graph["edge_src"])
    if layout == "general":
        return ptr, ids, *rows(graph["edge_dst"])
    # GraphGenerator always concatenates (i,j) and (j,i), including padding.
    # This also holds after a CPU capacity repair. GraphFilter has a different layout.
    if layout == "root":
        half, odd = divmod(len(ids), 2)
        if odd:
            raise ValueError("Expected two equal halves in the root graph")
    elif layout == "filtered":
        # GraphFilter compacts the identical distance masks of both halves
        # in order, then pads ONCE. Only the active prefix is mirrored.
        half = ptr[-1] // 2
    else:
        raise ValueError(f"Unknown edge layout {layout}")
    reverse = jnp.where(ids < half, ids + half, ids - half)
    if layout == "filtered":
        reverse = jnp.where(ids < ptr[-1], reverse, ids)
    return ptr, ids, ptr, reverse


def md_gradient(model, x, backend, *, eligible):
    """Return None to use the regular gradient function, or require CUDA explicitly."""
    if backend == "jax":
        return None
    if backend not in ("auto", "cuda"):
        raise ValueError("inference_backend must be auto, jax or cuda")
    if not eligible:
        reason = "requires single-device fixed-cell mean E+F without extra outputs"
    elif jax.config.jax_default_matmul_precision != "highest":
        reason = "requires matmul_prec highest"
    else:
        reason = _unsupported(model, x)
    if reason:
        if backend == "cuda":
            raise ValueError(f"CUDA MD unavailable: {reason}")
        print(f"# Using JAX MD: {reason}")
        return None

    # _unsupported has verified the complete preprocessing configuration.
    # An asymmetric filter would require the general two-sort implementation.
    short_layout = (
        "general" if model.preprocessing.layers[1].remove_hydrogens else "filtered"
    )
    ef, (variables, cached) = prepare(
        model, jax.device_put(x), DEFAULT_TAG + "+endpoint", checked=True, dynamic=True
    )
    static = {
        k: cached[k]
        for k in (
            "species_embedding",
            "_fast_proj",
            "fidelity_atom_embedding",
            "_fast_init",
            "_fast_update",
        )
    }
    n = len(x["species"])
    if "cells" in x and len(x["cells"]) == 1:
        box = np.asarray(x["cells"][0])
        if np.array_equal(box, np.diag(np.diag(box))):
            static["_fast_diagonal"] = None

    # GraphFilter compacts all live edges before padding. A small working
    # shape avoids applying dense layers to the whole reserve for growth.
    initial = np.count_nonzero(np.asarray(x["graph_embed"]["edge_src"]) < n)
    limit = max(1, int(initial * 1.01) + 1)

    def compute(current, long):
        short = dynamic_csr(current["graph_embed"], n, layout=short_layout)
        inputs = dict(
            current,
            **static,
            _fast_lr=long,
            _fast_xyz=long,
            _fast_phi=long,
            _fast_qk=short,
            _fast_bias=short,
        )
        energy, forces = ef(variables, inputs)
        return energy, {"coordinates": -forces}, {}

    @jax.jit
    def evaluate(_, current):
        # Also check capacity changes after neighbor overflow, before launching FFI.
        if (
            len(current["graph_embed"]["edge_src"]) > 2**31 // 1024
            or len(current["graph"]["edge_src"]) > 2**31 // 3
        ):
            raise ValueError("MD edge capacity exceeds CUDA index limits")
        long = dynamic_csr(current["graph"], n, layout="root")
        short = current["graph_embed"]
        if limit >= len(short["edge_src"]) or short_layout != "filtered":
            return compute(current, long)

        def compact():
            graph = dict(short)
            for key in ("edge_src", "edge_dst", "d12", "filter_indices"):
                graph[key] = graph[key][:limit]
            return compute(dict(current, graph_embed=graph), long)

        # A sentinel here proves that every remaining slot is padding.
        # Keep the original graph for the next integration step.
        return jax.lax.cond(
            short["edge_src"][limit] == n, compact, lambda: compute(current, long)
        )

    print("# Using CUDA MD: mean E+F with dynamic CSR")
    return evaluate


def fused_skin(x, diagonal=False):
    """Build both symmetric cutoff graphs with shared ranks and one scatter."""
    g, h = x["graph"], x["graph_embed"]
    src, dst, shifts = (
        g[k] for k in ("edge_src_skin", "edge_dst_skin", "pbc_shifts_skin")
    )
    xyz = x["coordinates"]
    vec = xyz.at[dst].get(mode="fill", fill_value=7.5) - xyz.at[src].get(
        mode="fill", fill_value=0.0
    )
    vec = vec + (
        shifts * jnp.diag(x["cells"][0]) if diagonal else shifts @ x["cells"][0]
    )
    d = jnp.sum(vec**2, axis=-1)

    def spec(a):
        return jax.ShapeDtypeStruct(a.shape, a.dtype)

    long, short = spec(g["edge_src"]), spec(h["edge_src"])
    blocks = (len(src) + 255) // 256
    sizes = (
        long,
        long,
        spec(g["d12"]),
        spec(g["pbc_shifts"]),
        short,
        short,
        spec(h["d12"]),
        short,
        jax.ShapeDtypeStruct((2, blocks + 1), jnp.int32),
    )
    a, b, r, image, c, e, t, idx, counts = jax.ffi.ffi_call("pep3_skin", sizes)(
        xyz, src, dst, shifts, d
    )
    root = dict(
        g,
        edge_src=a,
        edge_dst=b,
        d12=r,
        pbc_shifts=image,
        overflow=g["overflow"] | (counts[0, -1] > len(a) // 2),
    )
    child = dict(
        h,
        edge_src=c,
        edge_dst=e,
        d12=t,
        filter_indices=idx,
        overflow=h["overflow"] | (counts[1, -1] > len(c) // 2),
    )
    return dict(x, graph=root, graph_embed=child)
