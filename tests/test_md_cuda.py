"""Optional operator checks on an A100 with the native extension built."""

from pathlib import Path

import jax
import numpy as np
import pytest

from pepf3.inference import md
from pepf3.models.preprocessing import GraphFilter, GraphGenerator
from pepf3.utils.spherical_harmonics import generate_spherical_harmonics

pytestmark = pytest.mark.skipif(
    "A100" not in jax.devices()[0].device_kind
    or not (Path(md.__file__).parent / "native" / "pep3.so").exists(),
    reason="requires an A100 and the compiled kernels",
)


def check_pullback(fn, ref, *args):
    def evaluate(op):
        value, pull = jax.vjp(op, *args)
        g = np.random.default_rng(56).normal(size=value.shape).astype("f")
        return (value, *pull(g))

    for actual, expected in zip(evaluate(fn), evaluate(ref)):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-5)


@pytest.mark.parametrize("heads", [16, 24, 32, 48])
def test_attention(heads):
    from pepf3.inference.ops import csr, md_score

    rng = np.random.default_rng(1)
    src, dst = rng.integers(0, 9, (2, 43), dtype="i")
    rows = csr(src, dst, 9)
    q, k = rng.normal(size=(2, 9, heads, 16)).astype("f")
    w = rng.normal(size=(len(src), 1, 16)).astype("f")
    check_pullback(
        lambda *x: md_score(*x, src, dst, *rows),
        lambda q, k, w: (q[src] * (k[dst] * w)).sum(-1),
        q,
        k,
        w,
    )


@pytest.mark.parametrize("heads", [8, 16])
def test_film(heads):
    from pepf3.inference.ops import csr, film_bias, scalar_ref

    rng = np.random.default_rng(42)
    src, dst = rng.integers(0, 9, (2, 123), dtype="i")
    src[-1] = dst[-1] = 9
    rows = csr(src, dst, 9)
    a, v, f, b = [
        rng.standard_normal(s).astype("f")
        for s in (
            (len(src), heads, 1),
            (9, heads, 16),
            (len(src), 32 * heads),
            32 * heads,
        )
    ]
    check_pullback(
        lambda *x: film_bias(*x, b, src, dst, *rows),
        lambda a, v, f: scalar_ref(a, v, f + b, src, dst),
        a,
        v,
        f,
    )


def test_spherical():
    from pepf3.inference.ops import sh

    x = np.random.default_rng(73).uniform(-1, 1, (257, 3)).astype("f")
    check_pullback(sh, generate_spherical_harmonics(3, normalize=False), x)


@pytest.mark.parametrize("skew", [False, True])
def test_skin(skew):
    from pepf3.inference import ops  # noqa: F401

    root = GraphGenerator(7.5)
    child = GraphFilter(3.5, "graph", "graph_embed")
    xyz = np.zeros((6, 3), "f")
    xyz[:, 0] = [0, 3.5, 7.5, 2, 5, 19]
    m = 65921
    src = np.zeros(m, "i")
    dst = np.resize(np.arange(1, 6, dtype="i"), m)
    src[-1] = dst[-1] = 6
    shift = np.zeros((m, 3), "f")
    shift[dst == 5, 0] = -1
    box = np.eye(3, dtype="f") * 20
    if skew:
        box[0, 1] = 1

    def graph(n):
        return {
            "edge_src": np.zeros(n, "i"),
            "d12": np.zeros(n, "f"),
            "overflow": False,
        }

    for half, cap in [(m, m), (m, 13), (1, m)]:
        x = jax.device_put(
            {
                "species": np.ones(6, "i"),
                "coordinates": xyz,
                "cells": box[None],
                "graph": dict(
                    graph(half * 2),
                    edge_src_skin=src,
                    edge_dst_skin=dst,
                    pbc_shifts_skin=shift,
                    pbc_shifts=np.zeros((2 * half, 3), "f"),
                ),
                "graph_embed": graph(cap),
            }
        )
        got = jax.jit(lambda z: md.fused_skin(z, not skew))(x)
        expected = jax.jit(lambda z: child.update_skin(root.update_skin(z)))(x)
        for name, key in (("graph", "pbc_shifts"), ("graph_embed", "filter_indices")):
            if name == "graph_embed" and half == 1:
                continue  # discarded on root overflow
            for k in ("edge_src", "edge_dst", "d12", "overflow", key):
                np.testing.assert_array_equal(got[name][k], expected[name][k])
