"""Check the single-device neighbor layout without needing CUDA or weights."""

import jax
import numpy as np
import pytest

from pepf3.inference.md import dynamic_csr, md_gradient


def test_md_backend_selection():
    assert md_gradient(None, {}, "jax", eligible=True) is None
    assert md_gradient(None, {}, "auto", eligible=False) is None
    with pytest.raises(ValueError, match="CUDA MD unavailable"):
        md_gradient(None, {}, "cuda", eligible=False)
    with pytest.raises(ValueError, match="inference_backend"):
        md_gradient(None, {}, "invalid", eligible=True)


@pytest.mark.parametrize("n", [6, 65536])
@pytest.mark.parametrize("layout", ["root", "filtered", "general"])
def test_dynamic_rows(n, layout):
    run = jax.jit(lambda graph: dynamic_csr(graph, n, layout=layout))
    for step in (0, 1):
        src = np.array([0, 0, 2, n - 1, step, n], np.int32)
        dst = np.array([1, 1, 0, 3, 3, n], np.int32)
        if layout == "root":
            src, dst = np.r_[src, dst], np.r_[dst, src]
        if layout == "filtered":
            k = 5 - step
            src, dst = (
                np.r_[src[:k], dst[:k], np.full(11 - 2 * k, n, "i")],
                np.r_[dst[:k], src[:k], np.full(11 - 2 * k, n, "i")],
            )
        sp, si, dp, di = jax.device_get(run({"edge_src": src, "edge_dst": dst}))
        for key, ptr, ids in ((src, sp, si), (dst, dp, di)):
            np.testing.assert_array_equal(
                np.diff(ptr), np.bincount(key, minlength=n + 1)[:n]
            )
            np.testing.assert_array_equal(
                np.sort(ids[: ptr[-1]]), np.flatnonzero(key < n)
            )
            np.testing.assert_array_equal(key[ids[: ptr[-1]]], np.sort(key[key < n]))


def test_md_reserve_growth(monkeypatch):
    """Force both branches without the CUDA plugin or a checkpoint."""
    from types import SimpleNamespace

    from pepf3.inference import md

    def graph(live):
        src = np.array([0, 1] * (live // 2) + [2] * (10 - live), dtype="i")
        return {
            "edge_src": src,
            "edge_dst": np.where(src == 2, 2, 1 - src),
            "filter_indices": np.arange(10, dtype="i"),
            "d12": np.ones(10, "f"),
        }

    def fake_prepare(*args, **kwargs):
        def ef(_, x):
            # Return the number of edges processed and the number of live edges.
            return x["graph_embed"]["edge_src"].size, x["_fast_qk"][0][-1]

        cache = dict.fromkeys(
            (
                "species_embedding",
                "_fast_proj",
                "fidelity_atom_embedding",
                "_fast_init",
                "_fast_update",
            )
        )
        return ef, (None, cache)

    monkeypatch.setattr(md, "_unsupported", lambda *a: None)
    monkeypatch.setattr(md, "prepare", fake_prepare)
    layer = SimpleNamespace(remove_hydrogens=False)
    model = SimpleNamespace(preprocessing=SimpleNamespace(layers=[None, layer]))
    x = {"species": np.ones(2, "i"), "graph": graph(10), "graph_embed": graph(4)}
    with jax.default_matmul_precision("highest"):
        evaluate = md.md_gradient(model, x, "cuda", eligible=True)
        for live, work in [(4, 5), (8, 10), (10, 10), (2, 5)]:
            energy, grad, _ = evaluate(None, dict(x, graph_embed=graph(live)))
            assert energy == work
            assert grad["coordinates"] == -live
