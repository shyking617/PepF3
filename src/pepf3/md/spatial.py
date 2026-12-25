"""Slab-decomposed neighbor search for fixed periodic MD cells."""

from itertools import product
from math import prod

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from ..models.preprocessing import BlockIndexer, GraphFilter, GraphGenerator, SpeciesIndexer


def spatial_plan(parallel, layers, data, skin):
    """Return None when the usual graph builder is needed."""
    if (skin <= 0 or "cells" not in data or "minimum_image" not in data.get("flags", {})
            or len(data["natoms"]) != 1 or "alch_group" in data
            or int(data["natoms"][0]) != len(data["coordinates"])
            or not layers or type(layers[0]) is not GraphGenerator
            or any(type(x) not in (GraphFilter, BlockIndexer, SpeciesIndexer)
                   for x in layers[1:])
            or any(getattr(x, "k_space", False) for x in layers)):
        return None
    root = layers[0]
    if "keep_graph" in data[root.graph_key]:
        return None
    reciprocal = np.asarray(data["reciprocal_cells"][0])
    # A displacement of length r can change fractional component i by at
    # most r * norm(reciprocal[:, i]), even for a skew cell.
    lengths = 1. / np.linalg.norm(reciprocal, axis=0)
    if not np.all(np.isfinite(lengths)) or not np.all(lengths > 0):
        return None
    radius = root.cutoff + skin
    # Each bin spans at least one search radius. Three bins along every
    # dimension make the +1 and -1 periodic neighbors distinct.
    grid = np.floor(lengths / radius).astype(int)
    order = np.argsort(-grid)
    grid = grid[order]
    mesh = parallel.rows.mesh if parallel is not None else None
    devices = mesh.size if mesh is not None else 1
    grid[0] -= grid[0] % devices
    n = len(data["coordinates"])
    if min(grid) < 3 or prod(map(int, grid)) > n:
        return None
    plan = _CellList(mesh, root.graph_key, radius, tuple(map(int, grid)), order, data)
    # Avoid oversized padded tiles in sparse or highly inhomogeneous systems.
    candidates = prod(plan.grid) * 14 * plan.initial_capacity**2
    if candidates >= n * (n - 1) // 2 or candidates // devices >= 2**31:
        return None
    return plan


class _CellList:
    def __init__(self, mesh, key, radius, grid, order, data):
        self.key, self.radius, self.grid, self.order = key, radius, grid, order
        cell = np.asarray(data["cells"][0])
        self.diagonal = np.array_equal(cell, np.diag(np.diag(cell)))
        self.initial_capacity = self.capacity(data)
        if mesh is None:
            self.devices = 1
            self.search = self._search
            return
        self.devices = mesh.size
        self.search = jax.shard_map(
            self._search, mesh=mesh, in_specs=(P("interactions"), P(), P(), P(), P()),
            out_specs=P(), check_vma=False,
        )

    def capacity(self, data):
        frac = np.asarray(data["coordinates"]) @ np.asarray(data["reciprocal_cells"][0])
        bins = np.floor((frac[:, self.order] % 1) * self.grid).astype(int) % self.grid
        peak = np.bincount(np.ravel_multi_index(bins.T, self.grid)).max()
        return int(peak + max(4, (peak + 7) // 8))

    def _search(self, bins, coords, box, inverse, buffer):
        # Each slab owns all same-plane pairs and the pairs going forward
        # along the split axis. Only the first plane of IDs crosses a boundary.
        axis = "interactions"
        ring = [(i, (i - 1) % self.devices) for i in range(self.devices)]
        halo = bins[:1] if self.devices == 1 else jax.lax.ppermute(bins[:1], axis, ring)
        forward = jnp.concatenate((bins[1:], halo))
        n = coords.shape[0]
        width = bins.shape[-1]
        src = bins.reshape(-1, width, 1)

        def tiles(planes, offsets, include_self):
            neighbors = [jnp.roll(planes, offset, (1, 2)) for offset in offsets]
            dst = jnp.concatenate(neighbors, axis=-1).reshape(len(src), 1, -1)
            vec = coords[dst] - coords[src]
            if self.diagonal:
                vec -= jnp.rint(vec * jnp.diag(inverse)) * jnp.diag(box)
            else:
                vec -= jnp.rint(vec @ inverse) @ box
            keep = jnp.sum(vec**2, axis=-1) < self.radius**2
            keep &= (src < n) & (dst < n)
            if include_self:
                keep &= (jnp.arange(dst.shape[-1]) >= width) | (src < dst)
            return keep, dst

        # Independent same-plane work can execute during the halo transfer.
        inside = tiles(bins, [(0, 0), (0, 1), (1, -1), (1, 0), (1, 1)], True)
        across = tiles(forward, product((-1, 0, 1), repeat=2), False)
        mask, dst = [jnp.concatenate(pair, axis=-1) for pair in zip(inside, across)]
        # Reserve disjoint output ranges using actual per-rank counts. A dense
        # slab may use more than its nominal share of the global capacity.
        index = jnp.cumsum(mask.reshape(-1), dtype=jnp.int32)
        if self.devices == 1:
            counts, start = index[-1], 0
        else:
            counts = jax.lax.all_gather(index[-1], axis)
            start = jnp.sum(jnp.where(jnp.arange(self.devices) < jax.lax.axis_index(axis),
                                      counts, 0))
        size = len(buffer)
        slots = jnp.where(mask, index.reshape(mask.shape) - 1 + start, size)
        lo, hi = jnp.minimum(src, dst), jnp.maximum(src, dst)

        def collect(values):
            local = jnp.zeros(size, jnp.int32).at[slots].set(values, mode="drop")
            return local if self.devices == 1 else jax.lax.psum(local, axis)

        # Zero denotes padding (a valid pair always has hi > 0).
        if n <= 46340:
            pairs = collect(lo * n + hi)
            lo, hi = pairs // n, pairs % n
        else:
            lo, hi = collect(lo), collect(hi)
        return jnp.where(hi > 0, lo, n), jnp.where(hi > 0, hi, n), counts.sum() > size

    def rebuild(self, data, capacity):
        """Replace the half skin list. The ordinary skin update builds all active edges."""
        coords = data["coordinates"]
        cell, reciprocal = data["cells"][0], data["reciprocal_cells"][0]
        frac = (coords @ reciprocal)[:, self.order]
        grid = jnp.asarray(self.grid, jnp.int32)
        ijk = jnp.floor((frac % 1) * grid).astype(jnp.int32) % grid
        ids = jnp.ravel_multi_index(ijk.T, self.grid, mode="clip")
        counts = jnp.bincount(ids, length=prod(self.grid))
        offsets = jnp.cumsum(counts) - counts
        column = jnp.arange(capacity)
        atoms = jnp.argsort(ids).astype(jnp.int32)
        bins = jnp.where(
            column < counts[:, None], atoms[offsets[:, None] + column], len(coords)
        )
        graph = data[self.key]
        src, dst, overflow = self.search(
            bins.reshape(*self.grid, capacity), coords, cell, reciprocal,
            graph["edge_src_skin"],
        )
        shifts = -jnp.rint((coords[dst] - coords[src]) @ reciprocal)
        graph = dict(graph, edge_src_skin=src, edge_dst_skin=dst, pbc_shifts_skin=shifts,
                     overflow=overflow | (counts.max() > capacity))
        return {**data, self.key: graph}
