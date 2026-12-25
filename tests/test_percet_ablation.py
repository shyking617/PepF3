"""Regression tests for PERCET's opt-in ablation switches."""

from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.traverse_util import flatten_dict

from pepf3.models.embeddings.percet import PERCET


SWITCHES = (
    "use_charge_film",
    "use_edge_message_film",
    "use_attention_in_edge_update",
    "use_edge_attention_bias",
)


@pytest.fixture(scope="module")
def percet_case():
    """Initialize the unchanged default on a tiny graph."""
    coordinates = jnp.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.4, 1.2, 0.0]])
    source = jnp.array([0, 0, 1, 1, 2, 2])
    target = jnp.array([1, 2, 0, 2, 0, 1])
    vectors = coordinates[target] - coordinates[source]
    graph = {
        "edge_src": source,
        "edge_dst": target,
        "vec": vectors,
        "distances": jnp.linalg.norm(vectors, axis=-1),
        "switch": jnp.ones(source.shape),
    }
    inputs = {
        "graph": graph,
        "graph_embed": graph,
        "species": jnp.array([6, 7, 8]),
        "species_embedding": jnp.eye(3),
        "total_charge": jnp.array([1.0]),
        "natoms": jnp.array([3]),
        "batch_index": jnp.zeros(3, dtype=jnp.int32),
    }
    options = {
        "_graphs_properties": {
            "graph": {"cutoff": 7.5},
            "graph_embed": {"cutoff": 3.5},
        },
        "graph_key": "graph_embed",
        "species_encoding": "species_embedding",
        "radial_basis": {"dim": 3, "basis": "bessel"},
        "dim": 8,
        "att_dim": 3,
        "scal_heads": 2,
        "tens_heads": 2,
        "lmax": 2,
        "lmax_lode": 2,
        "edge_dim": 4,
        "edge_update_hidden": (5,),
        "film_hidden": (5,),
        "charge_film_hidden": (5,),
        "att_activation": "swish",
    }
    key = jax.random.PRNGKey(0)
    default_output, default_variables = PERCET(**options).init_with_output(
        key, inputs
    )
    return options, inputs, key, default_output, default_variables


@pytest.mark.parametrize(
    ("disabled", "omitted"),
    [
        ((), ()),
        (SWITCHES[:1], ("charge_film_",)),
        (SWITCHES[:2], ("charge_film_", "scalar_film_", "tensor_film_")),
        (SWITCHES[:3], ("charge_film_", "scalar_film_", "tensor_film_")),
        (
            SWITCHES,
            ("charge_film_", "scalar_film_", "tensor_film_", "edge_bias_"),
        ),
        (SWITCHES[-1:], ("edge_bias_",)),
    ],
)
def test_ablation_parameters(percet_case, disabled, omitted):
    """Keep shared initialization and drop only the selected FiLM or bias."""
    options, inputs, key, default_output, default_variables = percet_case
    switches = {switch: switch not in disabled for switch in SWITCHES}
    module = PERCET(**options, **switches)
    output, variables = module.init_with_output(key, inputs)
    baseline = flatten_dict(default_variables["params"])
    expected = {path for path in baseline if not path[0].startswith(omitted)}
    actual = flatten_dict(variables["params"])
    assert actual.keys() == expected
    for path in expected:
        np.testing.assert_array_equal(actual[path], baseline[path])
    for name in ("embedding", "embedding_tensor", "edge_embedding"):
        assert output[name].shape == default_output[name].shape
        assert np.isfinite(output[name]).all()
        if not disabled:
            np.testing.assert_array_equal(output[name], default_output[name])


def test_mask_only_edge_update_attention_input(percet_case):
    """Masking attention channels removes their weights' effect on Eij."""
    options, inputs, _, _, variables = percet_case
    perturbed = deepcopy(variables)
    kernel = perturbed["params"]["edge_update_0"]["Layer_1"]["kernel"]
    attention_start = options["radial_basis"]["dim"] + options["edge_dim"]
    attention_width = options["scal_heads"] + options["tens_heads"] * (
        options["lmax"] + 1
    )
    attention_slice = slice(attention_start, attention_start + attention_width)
    perturbed["params"]["edge_update_0"]["Layer_1"]["kernel"] = (
        kernel.at[attention_slice].add(1.0)
    )

    for enabled in (True, False):
        module = PERCET(**options, use_attention_in_edge_update=enabled)
        original = module.apply(variables, inputs)["edge_embedding"]
        modified = module.apply(perturbed, inputs)["edge_embedding"]
        if enabled:
            assert not np.allclose(original, modified)
        else:
            np.testing.assert_array_equal(original, modified)


def test_endpoint_projection_matches_dense_values_and_gradients():
    from flax import linen as nn
    from pepf3.models.embeddings.percet import _EndpointDense

    keys = jax.random.split(jax.random.PRNGKey(7), 4)
    edge = jax.random.normal(keys[0], (7, 5))
    node = jax.random.normal(keys[1], (4, 9))
    # Include repeated endpoints and the neighbor padding sentinel.
    src = jnp.array([0, 2, 2, -1, -5, 3, 4])
    dst = jnp.array([2, 0, 3, -5, 3, -1, 4])
    dense = nn.Dense(8)
    projection = _EndpointDense(8, nn.initializers.lecun_normal())
    variables = dense.init(keys[2], jnp.concatenate((edge, node[src], node[dst]), axis=-1))
    cotangent = jax.random.normal(keys[3], (7, 8))

    def reference(params, edge, node):
        return dense.apply(params, jnp.concatenate((edge, node[src], node[dst]), axis=-1))

    def optimized(params, edge, node):
        return projection.apply(params, edge, node, src, dst)

    expected, pullback_ref = jax.vjp(reference, variables, edge, node)
    actual, pullback = jax.vjp(optimized, variables, edge, node)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    for a, b in zip(jax.tree.leaves(pullback(cotangent)), jax.tree.leaves(pullback_ref(cotangent))):
        np.testing.assert_allclose(a, b, atol=4e-6, rtol=2e-6)
    # Force training differentiates a coordinate (feature) gradient again in the weights.
    def force_loss(fn, params):
        grad_node = jax.grad(lambda x: jnp.sum(fn(params, edge, x) ** 2))(node)
        return jnp.sum(grad_node ** 2)

    lhs = jax.grad(lambda params: force_loss(reference, params))(variables)
    rhs = jax.grad(lambda params: force_loss(optimized, params))(variables)
    for a, b in zip(jax.tree.leaves(lhs), jax.tree.leaves(rhs)):
        np.testing.assert_allclose(a, b, atol=2e-4, rtol=3e-5)


def test_pepf3_fidelity_table_preserves_padding_and_gradients():
    from pepf3.models.misc.fidelity import FidelityTagEncoding

    labels = jnp.array([1, 0, 1, -1, 4, 0, 1])
    options = dict(num_fidelities=2, dim=8, hidden_dims=[5])
    table = FidelityTagEncoding(**options, activation="swish")
    # A callable activation uses the original per-atom evaluation.
    per_atom = FidelityTagEncoding(**options, activation=jax.nn.silu)
    inp = {"fidelity": labels}
    params = table.init(jax.random.PRNGKey(4), inp)
    for module in (table, per_atom):
        assert module.apply(params, inp)["fidelity_atom_embedding"].shape == (7, 8)
    fn = lambda mod, weights: mod.apply(weights, inp)["fidelity_atom_embedding"]
    np.testing.assert_allclose(fn(table, params), fn(per_atom, params), atol=1e-6)
    a = jax.grad(lambda w: jnp.square(fn(table, w)).sum())(params)
    b = jax.grad(lambda w: jnp.square(fn(per_atom, w)).sum())(params)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_allclose(x, y, rtol=2e-5, atol=2e-6)
