# LITEN embedding

from typing import Tuple, ClassVar, Optional
import dataclasses

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen import initializers

from ...utils.activations import activation_from_str
from ..misc.encodings import RadialBasis


def safe_norm(
    x: jnp.ndarray, axis: Optional[int] = None, keepdims: bool = False
) -> jnp.ndarray:
    """nan-safe norm."""
    x2 = jnp.sum(x**2, axis=axis, keepdims=keepdims)
    return jnp.where(x2 == 0.0, 0.0, jnp.sqrt(x2 + 1e-16))


class VecLayerNorm:
    """Vector layer normalization from original implementation."""

    def __init__(self, num_channels: int, norm_type: str = "none"):
        self.num_channels = num_channels
        self.norm_type = norm_type

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Apply vector layer normalization."""
        if self.norm_type == "none":
            return x
        elif self.norm_type == "max_min":
            max_val = jnp.max(x, axis=1, keepdims=True)
            min_val = jnp.min(x, axis=1, keepdims=True)
            scale = max_val - min_val + 1e-8
            return (x - min_val) / scale
        else:
            # Default to norm-based normalization
            norm = jnp.sqrt(jnp.sum(x**2, axis=1, keepdims=True) + 1e-8)
            return x / norm


class LITEN(nn.Module):
    """LITEN embedding module for PEPF3."""

    FID: ClassVar[str] = "LITEN"

    _graphs_properties: dict = None
    nchannels: int = 256
    nlayers: int = 9
    num_heads: int = 8
    num_rbf: int = 32
    activation: str = "silu"
    vecnorm_type: str = "none"
    cutoff: float = 5.0
    species_encoding: str = None
    max_n_neighbors: int = 100
    graph_key: str = "graph"
    output_key: str = "embedding"
    tensor_embedding_key: str = "tensor_embedding"
    species_encoding_key: str = None
    zmax: int = 119

    def setup(self):
        # Activation function
        self.act = activation_from_str(self.activation)

        # Expand distances with the standard PepF3 radial basis.
        self.radial_basis = RadialBasis(
            end=self.cutoff,
            dim=self.num_rbf,
            basis="gaussian",  # The Bessel basis is also supported.
            trainable=False,
            name="radial_basis"
        )

        # Edge embedding projection
        self.edge_embedding = nn.Dense(
            self.nchannels,
            kernel_init=initializers.xavier_uniform(),
            name="edge_embedding",
        )

        # Species encoding
        if self.species_encoding_key is not None:
            # External species encoding projection
            self.species_projection = nn.Dense(
                self.nchannels,
                kernel_init=initializers.xavier_uniform(),
                name="species_projection",
            )
        else:
            # Learnable species embedding
            self.node_embedding = nn.Embed(
                self.zmax,
                self.nchannels,
                name="species_embedding",
            )

        # Build layers
        self.layers = [
            LitenLayer(
                nchannels=self.nchannels,
                num_heads=self.num_heads,
                activation=self.activation,
                vecnorm_type=self.vecnorm_type,
                cutoff=self.cutoff,
                last_layer=(i == self.nlayers - 1),
                first_layer=(i == 0),
            )
            for i in range(self.nlayers)
        ]
        self.out_norm = nn.LayerNorm(epsilon=1e-05)

    @nn.compact
    def __call__(self, inputs):
        """Forward pass."""
        # Extract species
        species = inputs["species"]

        # Extract graph data
        graph = inputs[self.graph_key]
        senders = graph["edge_src"]
        receivers = graph["edge_dst"]
        edge_vectors = graph["vec"]  # [n_edges, 3] raw edge vectors
        distances = graph.get("distances", graph.get("d12"))

        # Reuse the switch computed during preprocessing.
        switch = graph["switch"]

        # Check if we need to normalize edge vectors
        if distances is None:
            # Calculate distances from edge vectors
            distances = safe_norm(edge_vectors, axis=-1)
            # Normalize edge vectors (unit vectors)
            edge_vectors = edge_vectors / (distances[:, None] + 1e-8)
        else:
            # Distances are provided, edge vectors are likely raw
            # We need to normalize them to unit vectors as in original implementation
            edge_vectors = edge_vectors / (distances[:, None] + 1e-8)

        # Species encoding
        if self.species_encoding_key is not None:
            # External species encoding
            encoded = inputs[self.species_encoding_key]
            node_feats = self.species_projection(encoded)
        else:
            # Learnable species embedding
            node_feats = self.node_embedding(species)

        # Build radial edge features.
        edge_feats = self.radial_basis(distances) * switch[:, None]
        edge_feats = self.edge_embedding(edge_feats)

        # Vector features initialization
        vector_feats = None

        # Pass through layers
        for layer in self.layers:
            node_feats, edge_feats, vector_feats = layer(
                node_feats=node_feats,
                edge_feats=edge_feats,
                vector_feats=vector_feats,
                distances=distances,
                switch=switch,
                senders=senders,
                receivers=receivers,
                edge_vectors=edge_vectors,
            )

        # Return output dictionary
        outputs = {**inputs}
        if self.output_key is not None:
            node_feats = self.out_norm(node_feats)
            outputs[self.output_key] = node_feats
        outputs[self.tensor_embedding_key] = vector_feats
        return outputs


class LitenLayer(nn.Module):
    """Single LiTEN layer."""

    nchannels: int
    num_heads: int
    activation: str
    vecnorm_type: str
    cutoff: float
    last_layer: bool = False
    first_layer: bool = False

    def setup(self):
        assert self.nchannels % self.num_heads == 0, (
            f"nchannels ({self.nchannels}) must be divisible by num_heads ({self.num_heads})"
        )
        self.head_dim = self.nchannels // self.num_heads

        # Activation
        self.act = activation_from_str(self.activation)

        # Normalization layers (epsilon=1e-05 to match original)
        self.layernorm = nn.LayerNorm(epsilon=1e-05)

        # VecLayerNorm
        self.vec_layernorm = VecLayerNorm(
            num_channels=self.nchannels,
            norm_type=self.vecnorm_type,
        )

        # Learnable attention scaling (xavier_uniform)
        self.alpha = self.param(
            "alpha",
            initializers.xavier_uniform(),
            (1, self.num_heads, self.head_dim),
        )

        # Linear projections (all with xavier_uniform)
        self.vec_linear = nn.Dense(
            features=self.nchannels * 2,
            use_bias=False,
            kernel_init=initializers.xavier_uniform(),
            name="vec_linear",
        )
        self.node_linear = nn.Dense(
            features=self.nchannels,
            kernel_init=initializers.xavier_uniform(),
            name="node_linear",
        )
        self.edge_linear = nn.Dense(
            features=self.nchannels,
            kernel_init=initializers.xavier_uniform(),
            name="edge_linear",
        )
        self.part_linear1 = nn.Dense(
            features=self.nchannels if self.first_layer else self.nchannels * 2,
            kernel_init=initializers.xavier_uniform(),
            name="part_linear1",
        )
        self.part_linear2 = nn.Dense(
            features=self.nchannels * 2 if self.last_layer else self.nchannels * 3,
            kernel_init=initializers.xavier_uniform(),
            name="part_linear2",
        )

        # Linear projections for edge update
        if not (self.last_layer or self.first_layer):
            self.cross_linear = nn.Dense(
                features=self.nchannels,
                use_bias=False,
                kernel_init=initializers.xavier_uniform(),
                name="cross_linear",
            )
            self.f_linear = nn.Dense(
                features=self.nchannels,
                kernel_init=initializers.xavier_uniform(),
                name="f_linear",
            )

    def message_fn(
        self,
        node_feats: jnp.ndarray,
        edge_feats: jnp.ndarray,
        vector_feats: jnp.ndarray,
        distances: jnp.ndarray,
        switch: jnp.ndarray,
        senders: jnp.ndarray,
        receivers: jnp.ndarray,
        edge_vectors: jnp.ndarray,
    ):
        """Message passing with multi-head attention."""
        edge_feats = self.act(self.edge_linear(edge_feats)).reshape(
            -1, self.num_heads, self.head_dim
        )
        node_feats = self.node_linear(node_feats).reshape(-1, self.num_heads, self.head_dim)
        attn = node_feats[receivers] + node_feats[senders] + edge_feats
        attn = self.act(attn) * self.alpha
        # Apply the graph switch to the attention scores.
        attn = attn.sum(axis=-1) * switch[:, None]
        attn = attn[:, :, None]

        n_nodes = len(node_feats)
        node_feats = node_feats[senders] * edge_feats
        node_feats = (node_feats * attn).reshape(-1, self.nchannels)

        node_sca = self.act(self.part_linear1(node_feats))[:, None]

        if self.first_layer:
            vector_feats = node_sca * edge_vectors[:, :, None]
        else:
            node_sca1, node_sca2 = jnp.split(node_sca, 2, axis=2)
            vector_feats = (
                vector_feats[senders] * node_sca1 + node_sca2 * edge_vectors[:, :, None]
            )

        node_feats = jax.ops.segment_sum(node_feats, receivers, num_segments=n_nodes)
        vector_feats = jax.ops.segment_sum(vector_feats, receivers, num_segments=n_nodes)

        return node_feats, vector_feats

    def edge_update(
        self,
        vector_feats: jnp.ndarray,
        edge_feats: jnp.ndarray,
        senders: jnp.ndarray,
        receivers: jnp.ndarray,
        edge_vectors: jnp.ndarray,
    ):
        """Edge update with quadrangle cross terms."""
        vector_feats = self.cross_linear(vector_feats)

        vec_cross_i = jnp.cross(vector_feats[senders], edge_vectors[:, :, None], axis=1)
        vec_cross_j = jnp.cross(vector_feats[receivers], edge_vectors[:, :, None], axis=1)
        sum_phi = jnp.sum(vec_cross_i * vec_cross_j, axis=1)

        diff_edge_feats = self.act(self.f_linear(edge_feats)) * sum_phi

        return diff_edge_feats

    def node_update(
        self,
        node_feats: jnp.ndarray,
        vector_feats: jnp.ndarray,
    ):
        """Node update with vector-scalar interactions."""
        vec1, vec2 = jnp.split(self.vec_linear(vector_feats), 2, axis=-1)
        vec_tri = jnp.sum(vec1 * vec2, axis=1)

        norm_vec = jnp.sqrt(jnp.sum(vec2 ** 2, axis=-2) + 1e-16)
        vec_qua = norm_vec ** 3

        node_feats = self.part_linear2(node_feats)

        if self.last_layer:
            sca1, sca2 = jnp.split(node_feats, 2, axis=1)
        else:
            sca1, sca2, sca3 = jnp.split(node_feats, 3, axis=1)

        diff_scalar = (vec_qua + vec_tri) * sca1 + sca2

        if self.last_layer:
            return diff_scalar

        diff_vector = vec1 * sca3[:, None]
        return diff_scalar, diff_vector

    def __call__(
        self,
        node_feats: jnp.ndarray,
        edge_feats: jnp.ndarray,
        vector_feats: jnp.ndarray,
        distances: jnp.ndarray,
        switch: jnp.ndarray,
        senders: jnp.ndarray,
        receivers: jnp.ndarray,
        edge_vectors: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Layer forward pass."""
        scalar_out = self.layernorm(node_feats)

        if not self.first_layer:
            vector_feats = self.vec_layernorm(vector_feats)

        scalar_out, vector_out = self.message_fn(
            scalar_out, edge_feats, vector_feats, distances, switch, senders, receivers, edge_vectors
        )

        if not (self.last_layer or self.first_layer):
            diff_edge_feats = self.edge_update(
                vector_feats, edge_feats, senders, receivers, edge_vectors
            )
            edge_feats = edge_feats + diff_edge_feats

        node_feats = node_feats + scalar_out

        if self.first_layer:
            vector_feats = vector_out
        else:
            vector_feats = vector_feats + vector_out

        diff_scalar = self.node_update(node_feats, vector_feats)

        if not self.last_layer:
            diff_scalar, diff_vector = diff_scalar
            vector_feats = vector_feats + diff_vector

        node_feats = node_feats + diff_scalar

        return node_feats, edge_feats, vector_feats
