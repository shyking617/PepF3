"""PERCET (Persistent Edge Representations for Conditioning Equivariant Transformers).

FID: PERCET

A charge-aware equivariant Transformer in which dynamically updated edge
representations condition the attention mechanism and modulate both scalar and
tensor message propagation through feature-wise linear modulation (FiLM).
Long-range coupling uses damped multipole (LODE) kernels appended to update
components on the final layer only.
"""

import dataclasses
from typing import Callable, ClassVar, Dict, Optional, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from ...utils.activations import activation_from_str
from ...utils.atomic_units import au
from ...utils.initializers import initializer_from_str
from ...utils.periodic_table import D3_COV_RADII
from ...utils.spherical_harmonics import CG_SO3, generate_spherical_harmonics
from ..misc.e3 import ChannelMixing
from ..misc.encodings import RadialBasis, SpeciesEncoding
from ..misc.nets import BlockIndexNet, FullyConnectedNet


def _same_l_cg_norm_invariants(v_l, v_l_mixed, l, lmax_out):
    """Rotational invariants from same-order CG products ``l ⊗ l -> L``.

    Returns one ``(N, H)`` scalar per ``L = 1, ..., min(lmax_out, 2l)``.
    """
    invariants = []
    for L in range(1, min(2 * l, lmax_out) + 1):
        w3j = jnp.asarray(CG_SO3(l, l, L)) * ((2 * L + 1) ** 0.5)
        t_l = jnp.einsum("...hm,...hn,mnk->...hk", v_l, v_l_mixed, w3j)
        invariants.append((t_l**2).sum(axis=-1) / (2 * L + 1))
    return invariants


class _EndpointDense(nn.Module):
    """Dense([edge, node[src], node[dst]]) using node-sized projections."""

    features: int
    kernel_init: Callable

    @nn.compact
    def __call__(self, edge, node, src, dst, projected=None):
        edge_dim, node_dim = edge.shape[-1], node.shape[-1]
        kernel = self.param("kernel", self.kernel_init, (edge_dim + 2 * node_dim, self.features), jnp.float32)
        bias = self.param("bias", nn.initializers.zeros, (self.features,), jnp.float32)
        edge, node, kernel, bias = nn.dtypes.promote_dtype(edge, node, kernel, bias)
        edge_kernel, src_kernel, dst_kernel = jnp.split(kernel, (edge_dim, edge_dim + node_dim))
        if projected is not None:
            left, right = projected
            return edge @ edge_kernel + left[src] + right[dst] + bias
        both = jnp.concatenate((src_kernel, dst_kernel), axis=1)
        src_node, dst_node = jnp.split(node @ both, 2, axis=1)
        # Preserve JAX's boundary read and its transpose for padding indices.
        # Project the two possible out-of-range reads once, including their
        # dependence on the weights when differentiating a padded edge output.
        n = node.shape[0]
        if n == 0:
            return edge @ edge_kernel + src_node[src] + dst_node[dst] + bias
        boundary = node[jnp.array([-n - 1, n])] @ both
        low_src, low_dst = jnp.split(boundary[0], 2)
        high_src, high_dst = jnp.split(boundary[1], 2)
        left = jnp.where(src[:, None] >= n, high_src, src_node[src])
        right = jnp.where(dst[:, None] >= n, high_dst, dst_node[dst])
        left = jnp.where(src[:, None] < -n, low_src, left)
        right = jnp.where(dst[:, None] < -n, low_dst, right)
        return edge @ edge_kernel + left + right + bias


class _EdgeUpdateMLP(nn.Module):
    hidden: Sequence[int]
    features: int
    activation: str
    kernel_init: Callable

    @nn.compact
    def __call__(self, edge, node, src, dst, projected=None):
        x = _EndpointDense(self.hidden[0], self.kernel_init, name="Layer_1")(edge, node, src, dst, projected)
        for i, width in enumerate((*self.hidden[1:], self.features), start=2):
            x = activation_from_str(self.activation)(x)
            x = nn.Dense(width, kernel_init=self.kernel_init, name=f"Layer_{i}")(x)
        return x


class PERCET(nn.Module):
    """Persistent Edge Representations for Conditioning Equivariant Transformers with required LODE on the last layer."""

    _graphs_properties: Dict
    dim: int = 176
    nlayers: int = 2
    att_dim: int = 16
    scal_heads: int = 16
    tens_heads: int = 4
    lmax: int = 3
    normalize_vec: bool = True
    att_activation: str = "identity"
    activation: str = "swish"
    update_hidden: Sequence[int] = ()
    update_bias: bool = True
    positional_activation: str = "swish"
    positional_bias: bool = True
    switch_before_net: bool = False
    ignore_parity: bool = False
    additive_positional: bool = False
    layer_normalization: bool = True
    layernorm_shift: bool = True
    graph_key: str = "graph"
    embedding_key: str = "embedding"
    radial_basis: dict = dataclasses.field(
        default_factory=lambda: {"start": 0.8, "basis": "gaussian", "dim": 16}
    )
    species_encoding: str | dict = dataclasses.field(
        default_factory=lambda: {"dim": 16, "trainable": True, "encoding": "random"}
    )
    block_index_key: Optional[str] = None
    switch_cov_start: float = 0.5
    switch_cov_end: float = 0.6
    normalize_keys: bool = False
    normalize_components: bool = False
    keep_all_layers: bool = False
    kernel_init: Optional[str] = None
    cg_invariant_lmax: int = 0
    """Max CG output order for same-l tensor invariants appended to components."""

    edge_dim: int = 32
    """Dimension of persistent scalar edge embedding ``Eij``."""
    edge_update_hidden: Sequence[int] = ()
    """Hidden layers for edge update MLP; empty uses a single linear layer."""
    film_hidden: Sequence[int] = ()
    """Hidden layers for scalar and tensor FiLM MLPs."""
    edge_embedding_key: str = "edge_embedding"
    """Output key for the final edge embedding."""

    graph_lode: str = "graph"
    """Input key for the long-range neighbor graph (required)."""
    lmax_lode: int = 0
    """Maximum angular momentum for LODE multipole features."""
    lode_rshort: Optional[float] = None
    """Short-range cutoff for LODE kernels; None disables the inner window."""
    lode_dshort: float = 2.0
    """Width of the LODE short-range switch."""
    lode_extra_powers: Sequence[int] = ()
    """Extra radial powers prepended to the LODE basis."""
    a_lode: float = -1.0
    """Damping parameter. If negative, trainable with init abs(a_lode)."""
    lode_channels: int = 1
    """Number of LODE channels (must be <= tens_heads)."""

    charge_film_hidden: Sequence[int] = ()
    """Hidden dimensions of the charge-conditioning FiLM MLP."""
    total_charge_key: str = "total_charge"
    """Input key containing one total charge per system."""
    batch_index_key: str = "batch_index"
    """Input key mapping each atom to its system."""
    natoms_key: str = "natoms"
    """Input key containing the number of atoms in each system."""

    use_charge_film: bool = True
    """Modulate the scalar aggregate with the total charge per atom."""
    use_edge_message_film: bool = True
    """Use the updated edge embedding to modulate scalar and tensor messages."""
    use_attention_in_edge_update: bool = True
    """Feed attention into the edge update, or zero those input channels."""
    use_edge_attention_bias: bool = True
    """Add the persistent edge embedding's projection to the attention score."""

    FID: ClassVar[str] = "PERCET"

    def _modulate_scalar_aggregate(self, vai, xi, inputs, layer, kernel_init):
        batch_index = inputs[self.batch_index_key].astype(jnp.int32)
        natoms = inputs[self.natoms_key]
        nsys = natoms.shape[0]
        total_charge = inputs.get(
            self.total_charge_key,
            jnp.zeros((nsys,), dtype=xi.dtype),
        )
        total_charge = jnp.asarray(total_charge, dtype=xi.dtype).reshape((nsys,))
        atoms_per_system = jnp.maximum(
            jnp.asarray(natoms, dtype=xi.dtype), jnp.asarray(1.0, dtype=xi.dtype)
        )
        charge_film = (total_charge / atoms_per_system)[:, None]
        per_system = not self.charge_film_hidden or self.activation in ("swish", "silu")
        if not per_system:
            charge_film = charge_film[batch_index]

        for hidden_layer, hidden_dim in enumerate(self.charge_film_hidden):
            charge_film = nn.Dense(
                hidden_dim,
                use_bias=True,
                name=f"charge_film_hidden_{layer}_{hidden_layer}",
                kernel_init=kernel_init,
            )(charge_film)
            charge_film = activation_from_str(self.activation)(charge_film)

        charge_film = nn.Dense(
            2 * vai.shape[-1],
            use_bias=True,
            name=f"charge_film_output_{layer}",
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(charge_film)
        if per_system:
            charge_film = charge_film[batch_index]
        delta_gamma_i, beta_i = jnp.split(charge_film, 2, axis=-1)
        return (1.0 + delta_gamma_i) * vai + beta_i

    @nn.compact
    def __call__(self, inputs):
        species = inputs["species"]

        if self.layernorm_shift:

            def _layer_norm(x):
                mu = jnp.mean(x, axis=-1, keepdims=True)
                dx = x - mu
                var = jnp.mean(dx**2, axis=-1, keepdims=True)
                sig = (1.0e-6 + var) ** (-0.5)
                return dx * sig

        else:

            def _layer_norm(x):
                var = jnp.mean(x**2, axis=-1, keepdims=True)
                sig = (1.0e-6 + var) ** (-0.5)
                return x * sig

        layer_norm = _layer_norm if self.layer_normalization else (lambda x: x)
        ln_qk = _layer_norm if self.normalize_keys else (lambda x: x)
        kernel_init = initializer_from_str(self.kernel_init)

        if isinstance(self.species_encoding, str):
            Zi = inputs[self.species_encoding]
        else:
            Zi = SpeciesEncoding(**self.species_encoding)(species)

        if "_fast_proj" in inputs:
            xi = inputs["_fast_proj"]["xi"]
        else:
            xi = layer_norm(
                nn.Dense(
                    self.dim,
                    use_bias=False,
                    name="species_linear",
                    kernel_init=kernel_init,
                )(Zi)
            )

        graph = inputs[self.graph_key]
        distances = graph["distances"]
        switch = graph["switch"]
        edge_src = graph["edge_src"]
        edge_dst = graph["edge_dst"]
        vec = (
            graph["vec"] / graph["distances"][:, None]
            if self.normalize_vec
            else graph["vec"]
        )

        use_switch_cov = False
        if self.switch_cov_end > 0 and self.switch_cov_start > 0:
            use_switch_cov = True
            rc = jnp.array(D3_COV_RADII * au.ANG)[species]
            rcij = rc[edge_src] + rc[edge_dst]
            rstart = rcij * self.switch_cov_start
            rend = rcij * self.switch_cov_end
            switch_short = (distances >= rend) + 0.5 * (
                1 - jnp.cos(jnp.pi * (distances - rstart) / (rend - rstart))
            ) * (distances > rstart) * (distances < rend)
            switch = switch * switch_short

        if "_fast_bias" in inputs and self.lmax == 3:
            from ...inference.ops import sh

            Yij = sh(vec)[:, None, :]
        else:
            Yij = generate_spherical_harmonics(lmax=self.lmax, normalize=False)(vec)[
                :, None, :
            ]
        nrep = np.array([2 * l + 1 for l in range(self.lmax + 1)])
        ls = np.arange(self.lmax + 1).repeat(nrep)
        parity = jnp.array((-1) ** ls[None, None, :])
        if self.ignore_parity:
            parity = -jnp.ones_like(parity)

        Vi = 0.0

        cutoff = self._graphs_properties[self.graph_key]["cutoff"]
        radial_terms = RadialBasis(
            **{
                **self.radial_basis,
                "end": cutoff,
                "name": "RadialBasis",
            }
        )(distances)
        if self.switch_before_net:
            radial_terms = radial_terms * switch[:, None]
        elif use_switch_cov:
            radial_terms = radial_terms * switch_short[:, None]

        Eij = _EndpointDense(self.edge_dim, kernel_init, name="edge_init")(
            radial_terms, Zi, edge_src, edge_dst, inputs.get("_fast_init")
        )

        ## INITIALIZE LODE (required)
        graph_lode = inputs[self.graph_lode]
        switch_lode = graph_lode["switch"][:, None]
        edge_src_lr, edge_dst_lr = graph_lode["edge_src"], graph_lode["edge_dst"]
        r = graph_lode["distances"][:, None]
        rc = self._graphs_properties[self.graph_lode]["cutoff"]

        lmax_lr = self.lmax_lode
        equivariant_lode = lmax_lr > 0
        assert lmax_lr >= 0, f"lmax_lode must be >= 0, got {lmax_lr}"
        assert (
            lmax_lr <= self.lmax
        ), f"lmax_lode must be <= lmax for multipole interaction, got {lmax_lr} > {self.lmax}"
        nrep_lr = np.array([2 * l + 1 for l in range(lmax_lr + 1)], dtype=np.int32)
        if equivariant_lode:
            ls_lr = np.arange(lmax_lr + 1)
        else:
            ls_lr = np.array([0])

        nextra_powers = len(self.lode_extra_powers)
        if nextra_powers > 0:
            ls_lr = np.concatenate([self.lode_extra_powers, ls_lr])

        if self.a_lode > 0:
            a = self.a_lode**2
        else:
            a = (
                self.param(
                    "a_lr",
                    lambda key: jnp.asarray([-self.a_lode] * ls_lr.shape[0])[None, :],
                )
                ** 2
            )
        rc2a = rc**2 + a
        ls_lr = 0.5 * (ls_lr[None, :] + 1)
        eij_lr = (
            1.0 / (r**2 + a) ** ls_lr
            - 1.0 / rc2a**ls_lr
            + (r - rc) * rc * (2 * ls_lr) / rc2a ** (ls_lr + 1)
        ) * switch_lode

        if self.lode_rshort is not None:
            rs = self.lode_rshort
            d = self.lode_dshort
            switch_short_lr = 0.5 * (1 - jnp.cos(jnp.pi * (r - rs) / d)) * (r > rs) * (
                r < rs + d
            ) + (r >= rs + d)
            eij_lr = eij_lr * switch_short_lr

        dim_lr = 1
        if nextra_powers > 0:
            eij_lr_extra = eij_lr[:, :nextra_powers]
            eij_lr = eij_lr[:, nextra_powers:]
            dim_lr += nextra_powers

        if equivariant_lode:
            eij_lr = eij_lr.repeat(nrep_lr, axis=-1)
            Yij_lr = generate_spherical_harmonics(lmax=lmax_lr, normalize=False)(
                graph_lode["vec"] / r
            )
            dim_lr += lmax_lr
            eij_lr = eij_lr * Yij_lr
            del Yij_lr

        if self.keep_all_layers:
            xis = []

        for layer in range(self.nlayers):
            u = [radial_terms]
            if layer > 0:
                xij2 = (Vi[edge_dst] + (parity * Vi)[edge_src]) * Yij
                for l in range(self.lmax + 1):
                    u.append((xij2[:, :, l**2 : (l + 1) ** 2]).sum(axis=-1))
            ur = jnp.concatenate(u, axis=-1)
            # Keep the concatenated inputs intact for the following dense layers.
            if "_fast_bias" in inputs:
                ur = jax.lax.optimization_barrier(ur)

            w = FullyConnectedNet(
                [2 * self.att_dim, self.att_dim],
                activation=self.positional_activation,
                use_bias=self.positional_bias,
                name=f"positional_encoding_{layer}",
            )(ur).reshape(radial_terms.shape[0], 1, self.att_dim)

            nls = self.lmax + 1 if layer == 0 else 2 * (self.lmax + 1)
            n_heads = self.scal_heads + nls * self.tens_heads

            if layer == 0 and "_fast_proj" in inputs:
                proj = inputs["_fast_proj"]
                q, k, v = proj["q"], proj["k"], proj["v"]
            else:
                q = ln_qk(
                    nn.Dense(
                        n_heads * self.att_dim,
                        use_bias=False,
                        name=f"queries_{layer}",
                        kernel_init=kernel_init,
                    )(xi).reshape(
                        xi.shape[0],
                        n_heads,
                        self.att_dim,
                    )
                )
                k = nn.Dense(
                    n_heads * self.att_dim,
                    use_bias=False,
                    name=f"keys_{layer}",
                    kernel_init=kernel_init,
                )(xi).reshape(
                    xi.shape[0],
                    n_heads,
                    self.att_dim,
                )
                v = nn.Dense(
                    self.scal_heads * self.att_dim,
                    use_bias=False,
                    name=f"values_{layer}",
                    kernel_init=kernel_init,
                )(xi).reshape(xi.shape[0], self.scal_heads, self.att_dim)

            if "_fast_bias" in inputs or (layer == 1 and "_fast_qk" in inputs):
                from ...inference import ops

                score = ops.md_score if "_fast_bias" in inputs else ops.score

                scores = score(q, k, w, edge_src, edge_dst, *inputs["_fast_qk"]) / (
                    self.att_dim**0.5
                )
            elif (
                "_pepf3_row_force" in inputs
                and layer == 1
                and n_heads == 24
                and self.att_dim == 16
                and q.shape[0] > 0
                and w.shape[0] > 0
                and q.dtype == k.dtype == w.dtype == jnp.float32
                and not self.additive_positional
                and not self.normalize_keys
            ):
                from ...experimental.pepf3 import _row_score

                scores = _row_score(q, k, w[:, 0], edge_src, edge_dst) / (self.att_dim**0.5)
            else:
                if self.additive_positional:
                    wk = ln_qk(w + k[edge_dst])
                else:
                    wk = ln_qk(w * k[edge_dst])

                scores = (q[edge_src] * wk).sum(axis=-1) / (self.att_dim**0.5)
            if self.use_edge_attention_bias:
                scores = scores + nn.Dense(
                    n_heads,
                    use_bias=True,
                    name=f"edge_bias_{layer}",
                    kernel_init=kernel_init,
                )(Eij)
            act = activation_from_str(self.att_activation)
            aij = act(scores) * switch[:, None]

            edge_attention = (
                aij if self.use_attention_in_edge_update else jnp.zeros_like(aij)
            )
            edge_features = jnp.concatenate((ur, Eij, edge_attention), axis=-1)
            if "_fast_bias" in inputs:
                edge_features = jax.lax.optimization_barrier(edge_features)
            if not self.edge_update_hidden:
                delta_E = _EndpointDense(
                    self.edge_dim, kernel_init, name=f"edge_update_{layer}"
                )(edge_features, xi, edge_src, edge_dst)
            elif isinstance(self.activation, str) and self.activation.lower() == "swiglu":
                edge_msg = jnp.concatenate((edge_features, xi[edge_src], xi[edge_dst]), axis=-1)
                delta_E = FullyConnectedNet(
                    [*self.edge_update_hidden, self.edge_dim], activation=self.activation,
                    name=f"edge_update_{layer}", kernel_init=kernel_init,
                )(edge_msg)
            else:
                delta_E = _EdgeUpdateMLP(
                    self.edge_update_hidden,
                    self.edge_dim,
                    self.activation,
                    kernel_init,
                    name=f"edge_update_{layer}",
                )(
                    edge_features,
                    xi,
                    edge_src,
                    edge_dst,
                    inputs.get("_fast_update") if layer == 0 else None,
                )

            Eij = Eij + delta_E
            if self.use_edge_message_film:
                Eij_film = _layer_norm(Eij)

            aijl = aij[:, : self.tens_heads * (self.lmax + 1)].reshape(
                -1, self.tens_heads, self.lmax + 1
            ).repeat(nrep, axis=-1)
            if layer > 0:
                aijl1 = (
                    aij[
                        :,
                        self.tens_heads * (self.lmax + 1) : self.tens_heads * nls,
                    ]
                    .reshape(-1, self.tens_heads, self.lmax + 1)
                    .repeat(nrep, axis=-1)
                )
            if "_fast_bias" in inputs:
                aijl = jax.lax.optimization_barrier(aijl)
                if layer > 0:
                    aijl1 = jax.lax.optimization_barrier(aijl1)
            aij = aij[:, self.tens_heads * nls :, None]

            vij = v[edge_dst]
            if self.use_edge_message_film:
                film_scalar = Eij_film
                for hidden_layer, hidden_dim in enumerate(self.film_hidden):
                    film_scalar = nn.Dense(
                        hidden_dim,
                        use_bias=True,
                        name=f"scalar_film_hidden_{layer}_{hidden_layer}",
                        kernel_init=kernel_init,
                    )(film_scalar)
                    film_scalar = activation_from_str(self.activation)(film_scalar)
                hidden_film = film_scalar
                film_scalar = nn.Dense(
                    2 * self.scal_heads * self.att_dim,
                    use_bias=True,
                    name=f"scalar_film_output_{layer}",
                    kernel_init=nn.initializers.zeros,
                    bias_init=nn.initializers.zeros,
                )(film_scalar)
                delta_gamma, beta = jnp.split(film_scalar, 2, axis=-1)
                delta_gamma = delta_gamma.reshape(
                    -1, self.scal_heads, self.att_dim
                )
                beta = beta.reshape(-1, self.scal_heads, self.att_dim)
                vij = (1.0 + delta_gamma) * vij + beta

            if "_fast_bias" in inputs:
                from ...inference.ops import film_bias

                weights = self.variables["params"][f"scalar_film_output_{layer}"]
                vai = film_bias(
                    aij,
                    v,
                    hidden_film @ weights["kernel"],
                    weights["bias"],
                    edge_src,
                    edge_dst,
                    *inputs["_fast_bias"],
                ).reshape(len(xi), -1)
            elif "_fast_project" in inputs:
                from ...inference.ops import project

                weights = inputs["_fast_weights"][layer]
                vai = project(
                    aij,
                    v,
                    hidden_film,
                    weights["kernel"],
                    weights["bias"],
                    edge_src,
                    edge_dst,
                    *inputs["_fast_project"],
                ).reshape(len(xi), -1)
            elif "_fast_fused" in inputs:
                from ...inference.ops import fused

                vai = fused(
                    aij, v, film_scalar, edge_src, edge_dst, *inputs["_fast_fused"]
                ).reshape(len(xi), -1)
            elif "_fast_film" in inputs:
                from ...inference.ops import scalar

                vai = scalar(
                    aij, v, film_scalar, edge_src, edge_dst, *inputs["_fast_film"]
                ).reshape(len(xi), -1)
            else:
                vai = jax.ops.segment_sum(
                    aij * vij, edge_src, num_segments=xi.shape[0]
                ).reshape(xi.shape[0], -1)
            if self.use_charge_film:
                vai = self._modulate_scalar_aggregate(
                    vai, xi, inputs, layer, kernel_init
                )

            if self.use_edge_message_film:
                film_tensor = Eij_film
                for hidden_layer, hidden_dim in enumerate(self.film_hidden):
                    film_tensor = nn.Dense(
                        hidden_dim,
                        use_bias=True,
                        name=f"tensor_film_hidden_{layer}_{hidden_layer}",
                        kernel_init=kernel_init,
                    )(film_tensor)
                    film_tensor = activation_from_str(self.activation)(film_tensor)
                delta_gamma_t = nn.Dense(
                    self.tens_heads,
                    use_bias=True,
                    name=f"tensor_film_output_{layer}",
                    kernel_init=nn.initializers.zeros,
                    bias_init=nn.initializers.zeros,
                )(film_tensor)
                gamma_t = (1.0 + delta_gamma_t)[:, :, None]
                uij = aijl * gamma_t * Yij
            else:
                uij = aijl * Yij
            if layer > 0:
                uij = uij + aijl1 * Vi[edge_dst]
            Vi = Vi + jax.ops.segment_sum(uij, edge_src, num_segments=Zi.shape[0])

            si = nn.Dense(
                self.att_dim,
                use_bias=False,
                name=f"self_values_{layer}",
                kernel_init=kernel_init,
            )(xi)

            components = [si, vai]
            if self.tens_heads == 1:
                vi_mixed = Vi
                Vi2 = Vi**2
            else:
                vi_mixed = ChannelMixing(
                    self.lmax, self.tens_heads, name=f"extract_mixing_{layer}"
                )(Vi)
                Vi2 = Vi * vi_mixed
            for l in range(self.lmax + 1):
                sl = slice(l**2, (l + 1) ** 2)
                norm = 1.0 / (2 * l + 1)
                components.append((Vi2[:, :, sl]).sum(axis=-1) * norm)
                if self.cg_invariant_lmax > 0 and l >= 1:
                    for inv_l in _same_l_cg_norm_invariants(
                        Vi[:, :, sl],
                        vi_mixed[:, :, sl],
                        l,
                        self.cg_invariant_lmax,
                    ):
                        components.append(inv_l)

            ### LONG-RANGE ATTENTION, last layer only
            if layer == self.nlayers - 1:
                assert self.lode_channels <= self.tens_heads
                zj = nn.Dense(
                    self.lode_channels * dim_lr,
                    use_bias=False,
                    name=f"lode_values_{layer}",
                    kernel_init=kernel_init,
                )(xi).reshape(xi.shape[0], self.lode_channels, dim_lr)
                if "_fast_lr" in inputs:
                    from ...inference.ops import lode, params

                    out = lode(
                        graph_lode["vec"],
                        r,
                        zj,
                        params(a),
                        edge_src_lr,
                        edge_dst_lr,
                        *inputs["_fast_lr"],
                    )
                    components.append(out[:, :, :3].reshape(len(species), -1))
                    Vi_lr = out[:, :, 3:]
                else:
                    if nextra_powers > 0:
                        zj_extra = zj[:, :, :nextra_powers]
                        zj = zj[:, :, nextra_powers:]
                        xi_lr_extra = jax.ops.segment_sum(
                            eij_lr_extra[:, None, :] * zj_extra[edge_dst_lr],
                            edge_src_lr,
                            species.shape[0],
                        ).reshape(species.shape[0], -1)
                        components.append(xi_lr_extra)
                    if equivariant_lode:
                        zj = zj.repeat(nrep_lr, axis=-1)
                    Vi_lr = jax.ops.segment_sum(
                        eij_lr[:, None, :] * zj[edge_dst_lr],
                        edge_src_lr,
                        species.shape[0],
                    )
                components.append(Vi_lr[:, :, 0])
                if equivariant_lode:
                    Mi_lr = Vi[:, : self.lode_channels, : (lmax_lr + 1) ** 2] * Vi_lr
                    for l in range(1, lmax_lr + 1):
                        norm = 1.0 / (2 * l + 1)
                        components.append(
                            Mi_lr[:, :, l**2 : (l + 1) ** 2].sum(axis=-1) * norm
                        )

            components = jnp.concatenate(components, axis=-1)
            if self.normalize_components:
                components = _layer_norm(components)

            if self.block_index_key is not None:
                block_index = inputs[self.block_index_key]
                updi = BlockIndexNet(
                    output_dim=self.dim + self.tens_heads * (self.lmax + 1),
                    hidden_neurons=self.update_hidden,
                    activation=self.activation,
                    use_bias=self.update_bias,
                    name=f"update_net_{layer}",
                    kernel_init=kernel_init,
                )((species, components, block_index))
            else:
                updi = FullyConnectedNet(
                    [*self.update_hidden, self.dim + self.tens_heads * (self.lmax + 1)],
                    activation=self.activation,
                    use_bias=self.update_bias,
                    name=f"update_net_{layer}",
                    kernel_init=kernel_init,
                )(components)

            xi = layer_norm(xi + updi[:, : self.dim])
            Vi = Vi * (1 + updi[:, self.dim :]).reshape(
                -1, self.tens_heads, self.lmax + 1
            ).repeat(nrep, axis=-1)
            if self.tens_heads > 1:
                Vi = ChannelMixing(
                    self.lmax, self.tens_heads, name=f"update_mixing_{layer}"
                )(Vi)

            if self.keep_all_layers:
                xis.append(xi)

        output = {
            **inputs,
            self.embedding_key: xi,
            self.embedding_key + "_tensor": Vi,
            self.edge_embedding_key: Eij,
        }
        if self.keep_all_layers:
            output[self.embedding_key + "_layers"] = jnp.stack(xis, axis=1)
        return output
