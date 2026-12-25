"""Partition one trajectory's interaction graph over local JAX devices."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from ..models.embeddings.percet import PERCET
from ..models.misc.nets import BlockIndexNet
from ..models.preprocessing import BlockIndexer, GraphFilter, GraphGenerator


# Split only active neighbor and angle rows, preserving global index values.
# Coordinates, skin buffers, capacities and overflow flags stay replicated.
_INTERACTION_ROWS = (
    "edge_src", "edge_dst", "pbc_shifts", "d12", "filter_indices",
    "angle_src", "angle_dst", "central_atom",
)


class GraphParallelism:
    """Keep a global graph for rebuilds and split its rows inside the force JIT."""

    def __init__(self, devices, graph_keys):
        if len(set(devices)) != len(devices):
            raise ValueError("Multi-device MD requires distinct devices")
        if not graph_keys:
            raise ValueError("Multi-device MD requires a model with a neighbor graph")
        self.atom_plan = None
        mesh = Mesh(np.asarray(devices), ("interactions",))
        self.replicated = NamedSharding(mesh, PartitionSpec())
        self.rows = NamedSharding(mesh, PartitionSpec("interactions"))
        self.graph_keys = tuple(graph_keys)

        # Replicated GPU scatter reductions can differ by a few ulps. Broadcast
        # one copy of the *global* energy and gradients before the next kick
        # or barostat update so those differences cannot accumulate over time.
        def broadcast(values):
            first = jax.lax.axis_index("interactions") == 0
            selected = jax.tree.map(lambda x: jnp.where(first, x, 0), values)
            return jax.lax.psum(selected, "interactions")

        self.synchronize = jax.shard_map(
            broadcast, mesh=mesh, in_specs=PartitionSpec(), out_specs=PartitionSpec(),
        )

    def partition(self, conformation):
        # Constraints inside jit allow uneven shard sizes. Keep the original
        # logical shapes so padding sentinels and parent graph indices stay valid.
        data = dict(conformation)
        for key in self.graph_keys:
            graph = dict(data[key])
            for field in _INTERACTION_ROWS:
                if graph.get(field) is not None:
                    graph[field] = jax.lax.with_sharding_constraint(graph[field], self.rows)
            data[key] = graph
        return data

    def prepare_atoms(self, model, data):
        """Specialize fixed-composition, single-system PERCET trajectories."""
        self.atom_plan = None
        if len(data["natoms"]) != 1 or "recompute_species_index" in data.get("flags", {}):
            return
        blocks = {layer.output_key for layer in model.preprocessing.layers
                  if isinstance(layer, BlockIndexer)}
        keys = {params.get("block_index_key") for layer, params in model.modules.layers
                if layer is PERCET} & blocks
        if not keys:
            return
        self.atom_plan = _AtomPlan(self.rows, data, keys, model.preprocessing.layers)

    def evaluate(self, gradient, variables, data):
        inputs = self.partition(data)
        if self.atom_plan is None:
            return gradient(variables, inputs)
        return self.atom_plan.evaluate(gradient, variables, data, inputs)


def _local_indices(indices, natoms, count):
    """Convert global chemical block indices to equally sized local lists."""
    width = (natoms + count - 1) // count
    indices = np.asarray(indices)
    chunks = []
    for start in range(0, count * width, width):
        valid = (indices >= start) & (indices < min(start + width, natoms))
        chunks.append(indices[valid] - start)
    capacity = max(map(len, chunks))
    # BlockIndexNet drops writes at the out-of-bounds index 'width'.
    return np.concatenate([np.pad(x, (0, capacity - len(x)), constant_values=width)
                           for x in chunks])


class _AtomPlan:
    def __init__(self, rows, data, keys, layers):
        self.rows = rows
        self.natoms = len(data["species"])
        count = rows.mesh.size
        self.width = (self.natoms + count - 1) // count
        self.blocks = {
            key: jax.tree.map(lambda x: _local_indices(x, self.natoms, count), data[key])
            for key in keys
        }
        self.fixed = {k: data[k] for k in (
            "species", "task", "fidelity", "batch_index", "natoms", "total_charge"
        ) if k in data}
        roots = {layer.graph_key for layer in layers if isinstance(layer, GraphGenerator)}
        self.filters = [(layer.graph_key, layer.parent_graph) for layer in layers
                        if isinstance(layer, GraphFilter) and layer.parent_graph in roots]

    def _apply_block(self, next_fun, args, kwargs, context):
        # Limit the transformation to PERCET's per-atom MLPs. The unbound
        # network below has no PERCET parent and uses its normal Flax path.
        net = context.module
        if not (context.method_name == "__call__" and isinstance(net, BlockIndexNet)
                and isinstance(net.parent, PERCET) and net.parent.block_index_key in self.blocks):
            return next_fun(*args, **kwargs)
        species, features, _ = args[0]
        indices = self.blocks[net.parent.block_index_key]
        variables = net.variables
        local_net = net.clone(parent=None)

        def apply_local(local_species, x, index):
            return local_net.apply(variables, (local_species, x, index))

        apply = jax.shard_map(
            apply_local, mesh=self.rows.mesh, in_specs=(self.rows.spec,) * 3,
            out_specs=self.rows.spec, check_vma=False,
        )
        pad = self.width * self.rows.mesh.size - self.natoms
        local_outputs = apply(
            jnp.pad(species, (0, pad)), jnp.pad(features, ((0, pad), (0, 0))), indices
        )
        return local_outputs[:self.natoms]

    def evaluate(self, gradient, variables, data, inputs):
        inputs.update(self.fixed)
        if "cells" in data and "alch_group" not in data:
            for child, parent in self.filters:
                shifts = data[parent]["pbc_shifts"][data[child]["filter_indices"]]
                inputs[child]["_local_shifts"] = jax.lax.with_sharding_constraint(
                    shifts, self.rows
                )
        # Evaluate only expressions depending exclusively on closed-over
        # constants at trace time. Coordinates, cells and graphs remain dynamic.
        with nn.intercept_methods(self._apply_block), jax.ensure_compile_time_eval():
            return gradient(variables, inputs)
