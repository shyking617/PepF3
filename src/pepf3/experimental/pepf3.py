"""FP32 row-wise attention adjoints for single-GPU pepF3 force inference."""

import jax
import jax.numpy as jnp


def make_pepf3_force_function(model):
    """Return a JIT function (variables, preprocessed_inputs) -> (energy, forces).

    The experimental row kernel targets NVIDIA GPUs with the pepF3-small
    attention dimensions. Use the same preprocessing and precision as for the
    reference model. Derivatives of the returned forces use the model's native
    derivative rules.
    """
    device = jax.devices()[0]
    if device.platform != "gpu" or "NVIDIA" not in device.device_kind:
        raise ValueError("pepF3 row-wise force inference requires an NVIDIA GPU")

    def reference(variables, inputs):
        energy, forces, _ = model._energy_and_forces(variables, inputs)
        return energy, forces

    @jax.custom_jvp
    def evaluate(variables, inputs):
        return reference(variables, {**inputs, "_pepf3_row_force": None})

    @evaluate.defjvp
    def evaluate_jvp(primals, tangents):
        # Pallas implements the first adjoint only. Keep the native coordinate
        # and parameter derivatives available to callers differentiating forces.
        _, tangent = jax.jvp(reference, primals, tangents)
        return evaluate(*primals), tangent

    return jax.jit(evaluate)


def _layout(indices, n_atoms):
    # Match JAX indexed reads, including wrapped negatives and dropped
    # out-of-bounds cotangents. Put the latter in a final, unprocessed row.
    indices = jnp.where(indices < 0, indices + n_atoms, indices)
    owners = jnp.where((indices >= 0) & (indices < n_atoms), indices, n_atoms)
    order = jnp.argsort(owners, stable=False)
    counts = jnp.bincount(owners, length=n_atoms + 1)
    offsets = jnp.concatenate((jnp.zeros(1, jnp.int32), jnp.cumsum(counts[:n_atoms])))
    return order, offsets


def _node_adjoint(features, weights, cotangent, neighbor, owner, *, query):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pt

    n_atoms, n_heads, width = features.shape
    order, offsets = _layout(owner, n_atoms)
    edge_tile, head_tile = 32, 8

    def kernel(features_ref, weights_ref, cot_ref, neighbor_ref, order_ref,
               offsets_ref, out):
        atom, group = pl.program_id(0), pl.program_id(1)
        heads = group * head_tile + jnp.arange(head_tile)
        channels = jnp.arange(width)
        begin, end = offsets_ref[atom], offsets_ref[atom + 1]

        def reduce_tile(first):
            slots = first + jnp.arange(edge_tile)
            mask = slots < end
            edges = pt.load(order_ref.at[slots], mask=mask, other=0)
            nbr = pt.load(neighbor_ref.at[edges], mask=mask, other=0)
            nbr = jnp.clip(jnp.where(nbr < 0, nbr + n_atoms, nbr), 0, n_atoms - 1)
            feature_indices = (nbr[:, None, None], heads[None, :, None],
                               channels[None, None, :])
            vals = pt.load(features_ref.at[feature_indices],
                           mask=mask[:, None, None], other=0.0)
            weight = pt.load(weights_ref.at[edges[:, None], channels[None, :]],
                             mask=mask[:, None], other=0.0)[:, None, :]
            grad = pt.load(cot_ref.at[edges[:, None], heads[None, :]],
                           mask=mask[:, None], other=0.0)[:, :, None]
            products = grad * (weight * vals) if query else weight * (grad * vals)
            return jnp.sum(products, axis=0)

        n_tiles = (end - begin + edge_tile - 1) // edge_tile
        def add_tile(i, acc):
            return acc + reduce_tile(begin + i * edge_tile)

        value = jax.lax.fori_loop(1, n_tiles, add_tile, reduce_tile(begin))
        out[atom, heads[:, None], channels[None, :]] = value

    row_kernel = pl.pallas_call(
        kernel, grid=(n_atoms, n_heads // head_tile),
        out_shape=jax.ShapeDtypeStruct(features.shape, features.dtype),
        compiler_params=pt.CompilerParams(num_warps=4), name="pepf3_row_adjoint",
    )
    return row_kernel(features, weights, cotangent, neighbor, order, offsets)


def _score(q, k, weights, src, dst):
    return jnp.sum(q[src] * (weights[:, None, :] * k[dst]), axis=-1)


_row_score = jax.custom_vjp(_score)


def _score_forward(q, k, weights, src, dst):
    return _score(q, k, weights, src, dst), (q, k, weights, src, dst)


def _score_backward(saved, grad):
    q, k, weights, src, dst = saved
    dq = _node_adjoint(k, weights, grad, dst, src, query=True)
    dk = _node_adjoint(q, weights, grad, src, dst, query=False)
    dw = jnp.sum((grad[:, :, None] * q[src]) * k[dst], axis=1)
    return dq, dk, dw, None, None


_row_score.defvjp(_score_forward, _score_backward)
