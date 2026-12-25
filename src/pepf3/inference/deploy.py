"""Prepare immutable, fixed-graph mean-force programs for supported PepF3 snapshots."""

from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import unfreeze

from .. import Potential
from ..models.modules import PotentialModules


def prepare(model, inputs, tag, *, checked=False, dynamic=False):
    flags = set(tag.split("+"))
    from . import _unsupported

    if flags == {"base"}:
        return jax.jit(lambda v, y: model._energy_and_forces(v, y)[:2]), (
            jax.device_put(model.variables),
            inputs,
        )
    unknown = flags - {
        "cache",
        "mean",
        "endpoint",
        "lr",
        "xyz",
        "phi",
        "qk",
        "bias",
        "film",
        "fused",
        "project",
    }
    if (
        unknown
        or len(flags & {"bias", "film", "fused", "project"}) > 1
        or ("bias" in flags and not {"cache", "qk"} <= flags)
        or ("endpoint" in flags and "cache" not in flags)
    ):
        raise ValueError(f"Invalid inference variant {tag}")
    reason = None if checked else _unsupported(model, inputs)
    if reason:
        raise ValueError(reason)
    x = dict(inputs)
    state = dict(model.to_dict())
    if flags & {"cache", "mean"}:
        state["modules"] = deepcopy(state["modules"])
    mods = state["modules"]
    p = unfreeze(state["variables"])
    state["variables"] = p
    if "mean" in flags:
        head = mods["nn_energies"]
        assert head["num_heads"] == 1 and head["output_dim"] == 64
        head["output_dim"] = 1
        layer = p["params"]["nn_energies"]["lin_out"]
        for k in ("kernel", "bias"):
            layer[k] = jnp.mean(layer[k], axis=-1, keepdims=True)
    if "cache" in flags:
        for key in PREFIX:
            del mods[key]
    x = attach(model, x, flags & {"cache", "endpoint"} if dynamic else flags)
    m = (
        Potential(**state, use_atom_padding=False)
        if flags & {"cache", "mean"}
        else model
    )

    def ef(v, y):
        return m._energy_and_forces(v, y)[:2]

    return jax.jit(ef), (m.variables, x)


PREFIX = [
    "species_encoding",
    "species_embedding",
    "static_charges",
    "concat_charge",
    "charge_embedding",
    "fidelity_tag",
]


def attach(model, x, flags):
    x = dict(x)
    if "project" in flags:
        x["_fast_weights"] = tuple(
            model.variables["params"]["embedding"][f"scalar_film_output_{i}"]
            for i in range(2)
        )
    if "cache" in flags:
        keys = PREFIX
        layers = [(c, k) for c, k in model.modules.layers if k.get("name") in keys]
        frontend = PotentialModules(layers)

        def encode(v, x):
            y = frontend.apply(v, x)
            z = y["species_embedding"]
            params = v["params"]["embedding"]
            t = z @ params["species_linear"]["kernel"]
            d = t - t.mean(-1, keepdims=True)
            xi = d * (1.0e-6 + (d * d).mean(-1, keepdims=True)) ** (-0.5)
            proj = {"xi": xi}
            for key, source in zip("qkv", ("queries_0", "keys_0", "values_0")):
                proj[key] = (xi @ params[source]["kernel"]).reshape(len(xi), -1, 16)
            result = {
                "species_embedding": z,
                "_fast_proj": proj,
                "fidelity_atom_embedding": y["fidelity_atom_embedding"],
            }
            if "endpoint" in flags:
                for name, node, layer in [
                    ("_fast_init", z, params["edge_init"]),
                    ("_fast_update", xi, params["edge_update_0"]["Layer_1"]),
                ]:
                    left, right = jnp.split(layer["kernel"][-2 * node.shape[1] :], 2)
                    result[name] = tuple(
                        jnp.split(
                            node @ jnp.concatenate((left, right), axis=1), 2, axis=1
                        )
                    )
            return result

        x.update(jax.jit(encode)(model.variables, x))
    if flags & {"lr", "xyz", "phi", "qk", "bias", "film", "fused", "project"}:
        from .ops import csr

        for g, names in [
            ("graph", {"lr", "xyz", "phi"}),
            ("graph_embed", {"qk", "bias", "film", "fused", "project"}),
        ]:
            if not flags & names:
                continue
            edge = x[g]
            idx = jax.device_put(
                csr(
                    np.asarray(edge["edge_src"]),
                    np.asarray(edge["edge_dst"]),
                    len(x["species"]),
                )
            )
            for key in flags & names:
                x["_fast_" + key] = idx[:2] if key == "film" else idx
    return x
