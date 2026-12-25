from typing import Callable, ClassVar, Dict, Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen import activation as act
from flax.linen import initializers

from ...utils.activations import activation_from_str


def safe_norm(
    x: jnp.ndarray, axis: Optional[int] = None, keepdims: bool = False, eps: float = 1e-12
) -> jnp.ndarray:
    x2 = jnp.sum(x**2, axis=axis, keepdims=keepdims)
    return jnp.where(x2 == 0.0, 0.0, jnp.sqrt(x2 + eps))


class CosineCutoff(nn.Module):
    cutoff: float

    @nn.compact
    def __call__(self, distances: jnp.ndarray) -> jnp.ndarray:
        cutoffs = 0.5 * (jnp.cos(distances * jnp.pi / self.cutoff) + 1.0)
        cutoffs = cutoffs * (distances < self.cutoff).astype(jnp.float32)
        return cutoffs


class ExpNormalSmearing(nn.Module):
    cutoff: float = 5.0
    num_rbf: int = 32
    trainable: bool = False

    def setup(self):
        self.alpha = 5.0 / self.cutoff
        means, betas = self._initial_params()
        if self.trainable:
            self.means = self.param(
                "means", nn.initializers.constant(means), (self.num_rbf,)
            )
            self.betas = self.param(
                "betas", nn.initializers.constant(betas), (self.num_rbf,)
            )
        else:
            self.means = means
            self.betas = betas
        self.cutoff_fn = CosineCutoff(self.cutoff)

    def _initial_params(self) -> Tuple[jnp.ndarray, jnp.ndarray]:
        start_value = jnp.exp(-self.cutoff)
        means = jnp.linspace(start_value, 1.0, self.num_rbf)
        betas = jnp.full((self.num_rbf,), (2.0 / self.num_rbf * (1.0 - start_value)) ** -2)
        return means, betas

    def __call__(self, dist: jnp.ndarray) -> jnp.ndarray:
        dist = dist[..., jnp.newaxis]
        cutoffs = self.cutoff_fn(dist)
        return cutoffs * jnp.exp(
            (-1.0 * self.betas) * (jnp.exp(self.alpha * (-dist)) - self.means) ** 2
        )


class GaussianSmearing(nn.Module):
    cutoff: float = 5.0
    num_rbf: int = 32
    trainable: bool = False

    def setup(self):
        offset, coeff = self._initial_params()
        if self.trainable:
            self.offset = self.param(
                "offset", nn.initializers.constant(offset), (self.num_rbf,)
            )
            self.coeff = self.param("coeff", nn.initializers.constant(coeff), ())
        else:
            self.offset = offset
            self.coeff = coeff
        self.cutoff_fn = CosineCutoff(self.cutoff)

    def _initial_params(self) -> Tuple[jnp.ndarray, jnp.ndarray]:
        offset = jnp.linspace(0.0, self.cutoff, self.num_rbf)
        coeff = -0.5 / (offset[1] - offset[0]) ** 2
        return offset, coeff

    def __call__(self, dist: jnp.ndarray) -> jnp.ndarray:
        dist = dist[..., jnp.newaxis] - self.offset
        cutoffs = self.cutoff_fn(dist)
        return cutoffs * jnp.exp(self.coeff * jnp.square(dist))


def parse_rbf_fn(rbf_type: str) -> Callable[..., nn.Module]:
    name = str(rbf_type).lower()
    if name == "expnorm":
        return ExpNormalSmearing
    if name == "gauss":
        return GaussianSmearing
    raise ValueError(f"Unsupported rbf_type={rbf_type!r}. Use 'expnorm' or 'gauss'.")


class Sphere(nn.Module):
    degree: int = 2

    def __call__(self, edge_vec: jnp.ndarray) -> jnp.ndarray:
        x, y, z = edge_vec[..., 0], edge_vec[..., 1], edge_vec[..., 2]
        sh_1_0, sh_1_1, sh_1_2 = x, y, z

        if self.degree == 1:
            return jnp.stack([sh_1_0, sh_1_1, sh_1_2], axis=-1)

        sh_2_0 = jnp.sqrt(3.0) * x * z
        sh_2_1 = jnp.sqrt(3.0) * x * y
        y2 = y**2
        x2z2 = x**2 + z**2
        sh_2_2 = y2 - 0.5 * x2z2
        sh_2_3 = jnp.sqrt(3.0) * y * z
        sh_2_4 = jnp.sqrt(3.0) / 2.0 * (z**2 - x**2)

        if self.degree == 2:
            return jnp.stack(
                [sh_1_0, sh_1_1, sh_1_2, sh_2_0, sh_2_1, sh_2_2, sh_2_3, sh_2_4],
                axis=-1,
            )

        raise ValueError("This VisNet implementation currently supports l_max in {1, 2}.")


class NeighborEmbedding(nn.Module):
    num_channels: int
    cutoff: float
    num_species: int

    def setup(self):
        self.embedding = nn.Embed(self.num_species, self.num_channels)
        self.distance_proj = nn.Dense(
            features=self.num_channels,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )
        self.combine = nn.Dense(
            features=self.num_channels,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )
        self.cutoff_fn = CosineCutoff(cutoff=self.cutoff)

    def __call__(
        self,
        node_z: jnp.ndarray,
        node_feats: jnp.ndarray,
        senders: jnp.ndarray,
        receivers: jnp.ndarray,
        edge_weight: jnp.ndarray,
        edge_feats: jnp.ndarray,
    ) -> jnp.ndarray:
        c_ij = self.cutoff_fn(edge_weight)
        w_ij = self.distance_proj(edge_feats) * c_ij[:, jnp.newaxis]
        x_neighbors = self.embedding(node_z)
        x_j = x_neighbors[senders]
        node_msgs = x_j * w_ij
        aggregated_msgs = jax.ops.segment_sum(
            node_msgs, receivers, num_segments=node_feats.shape[0]
        )
        return self.combine(jnp.concatenate([node_feats, aggregated_msgs], axis=1))


class EdgeEmbedding(nn.Module):
    num_channels: int

    def setup(self):
        self.edge_proj = nn.Dense(
            features=self.num_channels,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )

    def __call__(
        self,
        senders: jnp.ndarray,
        receivers: jnp.ndarray,
        edge_attr: jnp.ndarray,
        x: jnp.ndarray,
    ) -> jnp.ndarray:
        x_j = x[senders]
        x_i = x[receivers]
        return (x_i + x_j) * self.edge_proj(edge_attr)


class VecLayerNorm(nn.Module):
    num_channels: int
    norm_type: str = "none"
    eps: float = 1e-12

    def none_norm(self, vec: jnp.ndarray) -> jnp.ndarray:
        return vec

    def rms_norm(self, vec: jnp.ndarray) -> jnp.ndarray:
        dist = jnp.sqrt(jnp.sum(vec**2, axis=1, keepdims=True) + self.eps)
        dist = jnp.clip(dist, a_min=self.eps)
        dist = jnp.sqrt(jnp.mean(dist**2, axis=-1))
        return vec / act.relu(dist).reshape(-1, 1, 1)

    def max_min_norm(self, vec: jnp.ndarray) -> jnp.ndarray:
        dist = jnp.sqrt(jnp.sum(vec**2, axis=1, keepdims=True) + self.eps)
        direct = vec / jnp.clip(dist, a_min=self.eps)
        max_val = jnp.max(dist, axis=-1, keepdims=True)
        min_val = jnp.min(dist, axis=-1, keepdims=True)
        delta = max_val - min_val + self.eps
        dist = (dist - min_val) / delta
        return act.relu(dist) * direct

    def __call__(self, vec: jnp.ndarray) -> jnp.ndarray:
        norm_type = str(self.norm_type).lower()
        if norm_type == "rms":
            norm_fn = self.rms_norm
        elif norm_type == "max_min":
            norm_fn = self.max_min_norm
        elif norm_type == "none":
            norm_fn = self.none_norm
        else:
            raise ValueError(f"Unsupported vecnorm_type={self.norm_type!r}.")

        if vec.shape[1] == 3:
            return norm_fn(vec)
        if vec.shape[1] == 8:
            vec1, vec2 = jnp.split(vec, indices_or_sections=[3], axis=1)
            vec1 = norm_fn(vec1)
            vec2 = norm_fn(vec2)
            return jnp.concatenate([vec1, vec2], axis=1)
        raise ValueError("VecLayerNorm only supports vector channels of size 3 or 8.")


class VisnetLayer(nn.Module):
    num_heads: int
    num_channels: int
    activation: str
    attn_activation: str
    cutoff: float
    vecnorm_type: str
    last_layer: bool = False

    def setup(self):
        assert self.num_channels % self.num_heads == 0, (
            f"num_channels ({self.num_channels}) must be divisible by num_heads ({self.num_heads})."
        )
        self.head_dim = self.num_channels // self.num_heads
        self.layernorm = nn.LayerNorm(epsilon=1e-05)
        self.vec_layernorm = VecLayerNorm(
            num_channels=self.num_channels, norm_type=self.vecnorm_type
        )
        self.act = activation_from_str(self.activation)
        self.attn_act = activation_from_str(self.attn_activation)
        self.cutoff_fn = CosineCutoff(self.cutoff)

        self.vec_proj = nn.Dense(
            features=self.num_channels * 3,
            use_bias=False,
            kernel_init=initializers.xavier_uniform(),
        )
        self.q_proj = nn.Dense(
            features=self.num_channels,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )
        self.k_proj = nn.Dense(
            features=self.num_channels,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )
        self.v_proj = nn.Dense(
            features=self.num_channels,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )
        self.dk_proj = nn.Dense(
            features=self.num_channels,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )
        self.dv_proj = nn.Dense(
            features=self.num_channels,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )
        self.s_proj = nn.Dense(
            features=self.num_channels * 2,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )
        self.o_proj = nn.Dense(
            features=self.num_channels * 3,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )

        if not self.last_layer:
            self.f_proj = nn.Dense(
                features=self.num_channels,
                kernel_init=initializers.xavier_uniform(),
                bias_init=initializers.zeros_init(),
            )
            self.w_src_proj = nn.Dense(
                features=self.num_channels,
                use_bias=False,
                kernel_init=initializers.xavier_uniform(),
            )
            self.w_trg_proj = nn.Dense(
                features=self.num_channels,
                use_bias=False,
                kernel_init=initializers.xavier_uniform(),
            )

    def message_fn(
        self,
        q_i: jnp.ndarray,
        k_j: jnp.ndarray,
        v_j: jnp.ndarray,
        vec_j: jnp.ndarray,
        dk: jnp.ndarray,
        dv: jnp.ndarray,
        r_ij: jnp.ndarray,
        d_ij: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        attn = (q_i * k_j * dk).sum(axis=-1)
        attn = self.attn_act(attn) * jnp.expand_dims(self.cutoff_fn(r_ij), 1)

        v_j = v_j * dv
        v_j = (v_j * jnp.expand_dims(attn, 2)).reshape(-1, self.num_channels)

        s1, s2 = jnp.split(self.act(self.s_proj(v_j)), [self.num_channels], axis=1)
        vec_j = vec_j * jnp.expand_dims(s1, 1) + jnp.expand_dims(s2, 1) * jnp.expand_dims(
            d_ij, 2
        )
        return v_j, vec_j

    def edge_update(
        self, vec_i: jnp.ndarray, vec_j: jnp.ndarray, d_ij: jnp.ndarray, f_ij: jnp.ndarray
    ) -> jnp.ndarray:
        w1 = self.vector_rejection(self.w_trg_proj(vec_i), d_ij)
        w2 = self.vector_rejection(self.w_src_proj(vec_j), -d_ij)
        w_dot = (w1 * w2).sum(axis=1)
        return self.act(self.f_proj(f_ij)) * w_dot

    def __call__(
        self,
        node_feats: jnp.ndarray,
        edge_feats: jnp.ndarray,
        vector_feats: jnp.ndarray,
        distances: jnp.ndarray,
        senders: jnp.ndarray,
        receivers: jnp.ndarray,
        d_ij: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        node_feats = self.layernorm(node_feats)
        vector_feats = self.vec_layernorm(vector_feats)

        q_feats = self.q_proj(node_feats)
        k_feats = self.k_proj(node_feats)
        v_feats = self.v_proj(node_feats)
        dk_feats = self.dk_proj(edge_feats)
        dv_feats = self.dv_proj(edge_feats)

        q_feats = jnp.reshape(q_feats, (-1, self.num_heads, self.head_dim))
        k_feats = jnp.reshape(k_feats, (-1, self.num_heads, self.head_dim))
        v_feats = jnp.reshape(v_feats, (-1, self.num_heads, self.head_dim))
        dk_feats = jnp.reshape(self.act(dk_feats), (-1, self.num_heads, self.head_dim))
        dv_feats = jnp.reshape(self.act(dv_feats), (-1, self.num_heads, self.head_dim))

        projected_vec = self.vec_proj(vector_feats)
        split_indices = np.cumsum(np.array([self.num_channels, self.num_channels]))
        vec1, vec2, vec3 = jnp.split(projected_vec, split_indices, axis=-1)
        vec_dot = jnp.sum(vec1 * vec2, axis=1)

        q_i = q_feats[receivers, :, :]
        k_j = k_feats[senders, :, :]
        v_j = v_feats[senders, :, :]
        vec_j = vector_feats[senders, :, :]

        node_msgs, vec_msgs = self.message_fn(
            q_i, k_j, v_j, vec_j, dk_feats, dv_feats, distances, d_ij
        )
        node_feats = jax.ops.segment_sum(
            node_msgs, receivers, num_segments=node_feats.shape[0]
        )
        vec_out = jax.ops.segment_sum(
            vec_msgs, receivers, num_segments=node_feats.shape[0]
        )

        o1, o2, o3 = jnp.split(self.o_proj(node_feats), split_indices, axis=1)
        dx = vec_dot * o2 + o3
        dvec = vec3 * jnp.expand_dims(o1, 1) + vec_out

        if not self.last_layer:
            df_ij = self.edge_update(vector_feats[receivers, :], vec_j, d_ij, edge_feats)
            return dx, df_ij, dvec
        return dx, jnp.zeros_like(edge_feats), dvec

    @staticmethod
    def vector_rejection(vec: jnp.ndarray, d_ij: jnp.ndarray) -> jnp.ndarray:
        vec_proj = (vec * jnp.expand_dims(d_ij, 2)).sum(axis=1, keepdims=True)
        return vec - vec_proj * jnp.expand_dims(d_ij, 2)


class VISNET(nn.Module):
    _graphs_properties: Dict

    num_layers: int = 4
    num_channels: int = 256
    l_max: int = 2
    num_heads: int = 8
    num_rbf: int = 32
    trainable_rbf: bool = False
    activation: str = "silu"
    attn_activation: str = "silu"
    vecnorm_type: str = "none"
    rbf_type: str = "expnorm"

    graph_key: str = "graph"
    embedding_key: str = "embedding"
    tensor_embedding_key: str = "tensor_embedding"

    species_encoding_key: Optional[str] = None
    num_species: Optional[int] = None
    zmax: int = 118

    FID: ClassVar[str] = "VISNET"

    def setup(self):
        cutoff = float(self._graphs_properties[self.graph_key]["cutoff"])
        n_species = self.num_species if self.num_species is not None else self.zmax + 2

        self.node_embedding = nn.Embed(n_species, self.num_channels)
        self.species_projection = nn.Dense(
            self.num_channels,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros_init(),
        )

        self.radial_embedding = parse_rbf_fn(self.rbf_type)(
            cutoff=cutoff, num_rbf=self.num_rbf, trainable=self.trainable_rbf
        )
        self.spherical_embedding = Sphere(self.l_max)
        self.neighbor_embedding = NeighborEmbedding(
            num_channels=self.num_channels, cutoff=cutoff, num_species=n_species
        )
        self.edge_embedding = EdgeEmbedding(self.num_channels)
        self.visnet_layers = [
            VisnetLayer(
                num_heads=self.num_heads,
                num_channels=self.num_channels,
                activation=self.activation,
                attn_activation=self.attn_activation,
                cutoff=cutoff,
                vecnorm_type=self.vecnorm_type,
                last_layer=i == self.num_layers - 1,
            )
            for i in range(self.num_layers)
        ]
        self.out_norm = nn.LayerNorm(epsilon=1e-05)
        self.vec_out_norm = VecLayerNorm(
            num_channels=self.num_channels, norm_type=self.vecnorm_type
        )

    @nn.compact
    def __call__(self, inputs: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        species = inputs["species"].astype(jnp.int32)
        graph = inputs[self.graph_key]

        # PepF3 graph convention:
        # edge_dst -> edge_src (message flows from neighbor to center).
        senders = graph["edge_dst"]
        receivers = graph["edge_src"]
        edge_vectors = graph["vec"]
        distances = graph.get("distances", safe_norm(edge_vectors, axis=-1))

        if self.species_encoding_key is None:
            node_feats = self.node_embedding(species)
        else:
            node_feats = self.species_projection(inputs[self.species_encoding_key])

        edge_feats = self.radial_embedding(distances)
        direction = edge_vectors / (distances[:, None] + 1e-8)
        spherical_feats = self.spherical_embedding(direction)

        node_feats = self.neighbor_embedding(
            species, node_feats, senders, receivers, distances, edge_feats
        )
        edge_feats = self.edge_embedding(senders, receivers, edge_feats, node_feats)

        vec_shape = (
            node_feats.shape[0],
            ((self.l_max + 1) ** 2) - 1,
            node_feats.shape[1],
        )
        vector_feats = jnp.zeros(vec_shape, dtype=node_feats.dtype)

        for layer in self.visnet_layers:
            diff_node_feats, diff_edge_feats, diff_vector_feats = layer(
                node_feats,
                edge_feats,
                vector_feats,
                distances,
                senders,
                receivers,
                spherical_feats,
            )
            node_feats = node_feats + diff_node_feats
            edge_feats = edge_feats + diff_edge_feats
            vector_feats = vector_feats + diff_vector_feats

        node_feats = self.out_norm(node_feats)
        vector_feats = self.vec_out_norm(vector_feats)

        return {
            **inputs,
            self.embedding_key: node_feats,
            self.tensor_embedding_key: vector_feats,
        }
