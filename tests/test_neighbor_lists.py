import jax.numpy as jnp
import numpy as np
import pytest

from pepf3.models.preprocessing import GraphAngularExtension, GraphGenerator


@pytest.mark.parametrize("mode,lengths", [
    ("free", None),
    ("minimum_image", [12, 13, 14]),
    ("images", [12, 13, 14]),
    ("images", [3, 6, 9]),
    ("skew", [12, 13, 14]),
])
def test_cpu_neighbor_pairs_match_dense_images(mode, lengths):
    rng = np.random.default_rng(17)
    n = 263
    coords = rng.uniform(-15, 15, (n, 3)).astype(np.float32)
    cutoff, skin = 2., .5
    coords[:6] = [[0, 0, 0], [0, 0, 0], [cutoff, 0, 0],
                  [np.nextafter(np.float32(cutoff), 0, dtype=np.float32), 0, 0],
                  [cutoff + skin, 0, 0], [-12, 0, 0]]
    inputs = dict(coordinates=coords, natoms=np.array([n]), batch_index=np.zeros(n, np.int32))
    src, dst = np.triu_indices(n, 1)
    vec = coords[dst] - coords[src]
    shifts = None
    if lengths:
        cell = np.diag(lengths).astype(np.float32)
        if mode == "skew":
            cell[1, 0] = 2.
        inv = np.linalg.inv(cell)
        inputs.update(cells=cell[None], reciprocal_cells=inv[None])
        if mode == "minimum_image":
            inputs["flags"] = {"minimum_image": True}
            shifts = -np.round(vec @ inv)
            vec = vec + shifts @ cell
        else:
            image = -np.floor(coords @ inv)
            wrapped = coords + image @ cell
            repeats = np.ceil((cutoff + skin) * np.linalg.norm(inv, axis=0)).astype(int)
            offsets = np.array(np.meshgrid(*[np.arange(-i, i + 1) for i in repeats]),
                               dtype=np.float32).T.reshape(-1, 3)
            vec = ((wrapped[dst] - wrapped[src])[:, None] + offsets @ cell).reshape(-1, 3)
            shifts = (offsets[None] + (image[dst] - image[src])[:, None]).reshape(-1, 3)
            src, dst = np.repeat(src, len(offsets)), np.repeat(dst, len(offsets))

    layer = GraphGenerator(cutoff)
    state = layer.init().copy({"nblist_skin": skin})
    _, result, sizes = layer(state, inputs, return_state_update=True)
    graph = result["graph"]
    assert "npairs" in sizes and "npairs_skin" in sizes
    d2 = (vec ** 2).sum(axis=-1)
    for suffix, radius in [("", cutoff), ("_skin", cutoff + skin)]:
        valid = d2 < radius ** 2
        i, j = graph["edge_src" + suffix], graph["edge_dst" + suffix]
        if not suffix:
            i, j = i[:len(i)//2], j[:len(j)//2]
        count = valid.sum()
        np.testing.assert_array_equal(i[:count], src[valid])
        np.testing.assert_array_equal(j[:count], dst[valid])
        assert (i[count:] == n).all() and (j[count:] == n).all()
        if shifts is not None:
            np.testing.assert_array_equal(graph["pbc_shifts" + suffix][:count], shifts[valid])
        if not suffix:
            np.testing.assert_array_equal(graph["d12"][:count], d2[valid])


def test_angular_graph_resizes_when_real_neighbors_exceed_capacity():
    layer = GraphAngularExtension(add_neigh=2)
    state = layer.init().copy({"max_neigh": 2, "nangles": 20})
    src = np.repeat(np.arange(4), 3)
    inputs = {"species": jnp.ones(4, dtype=jnp.int32),
              "graph": {"edge_src": jnp.array([*src, 4, 4], dtype=jnp.int32)}}
    graph = layer.process(state, inputs)
    assert graph["graph"]["angle_overflow"]
    state, _, rebuilt, resized = layer.check_reallocate(state, graph)
    assert resized
    assert state["max_neigh"] >= 3
    assert not rebuilt["graph"]["angle_overflow"]
    centers = rebuilt["graph"]["central_atom"]
    np.testing.assert_array_equal(np.bincount(centers[centers < 4]), [3, 3, 3, 3])


def test_angle_edge_order_with_equal_and_padded_indices():
    src = np.array([3, 0, 2, 1, 0, 3, 4, 2, 3, 1, 4, 1, 0], np.int32)
    n, width = 4, 4
    layer = GraphAngularExtension()
    state = layer.init().copy({"max_neigh": width, "nangles": 16})
    inputs = {"species": jnp.ones(n, dtype=jnp.int32), "graph": {"edge_src": jnp.asarray(src)}}
    out = layer.process(state, inputs)["graph"]

    order = np.argsort(src, kind="stable")
    dense = np.full((n, width), len(src))
    for offset, edge in enumerate(order):
        if src[edge] < n:
            dense[src[edge], offset % width] = edge
    a, b = np.triu_indices(width, 1)
    left, right = dense[:, a].ravel(), dense[:, b].ravel()
    valid = (left < len(src)) & (right < len(src))
    for key, expected in (("angle_src", left[valid]), ("angle_dst", right[valid])):
        np.testing.assert_array_equal(out[key][:valid.sum()], expected)
        assert (out[key][valid.sum():] == len(src)).all()
