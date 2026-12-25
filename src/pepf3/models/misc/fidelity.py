import flax.linen as nn
from typing import Sequence, Union, Callable, Optional, ClassVar
import jax
import jax.numpy as jnp

from ...utils.activations import activation_from_str


class FidelityTagEncoding(nn.Module):
    """Encode discrete fidelity IDs into atom-wise conditioning vectors.

    FID: FIDELITY_TAG_ENCODING
    """

    fidelity_key: str = "fidelity"
    output_key: str = "fidelity_atom_embedding"
    num_fidelities: int = 1
    dim: int = 128
    hidden_dims: Sequence[int] = ()
    activation: Union[str, Callable] = "silu"
    enabled: bool = True

    FID: ClassVar[str] = "FIDELITY_TAG_ENCODING"

    @nn.compact
    def __call__(self, inputs):
        if not self.enabled or self.num_fidelities <= 1:
            return inputs

        fidelity = inputs[self.fidelity_key].astype(jnp.int32)
        tabulate = self.num_fidelities + 1 < fidelity.size and self.activation in ("swish", "silu")
        ids = jnp.arange(self.num_fidelities + 1) if tabulate else fidelity
        x = jax.nn.one_hot(ids, self.num_fidelities, dtype=jnp.float32)

        for i, width in enumerate(self.hidden_dims):
            x = nn.Dense(width, use_bias=True, name=f"Hidden_{i+1}")(x)
            x = activation_from_str(self.activation)(x)

        x = nn.Dense(self.dim, use_bias=True, name="Output")(x)
        if tabulate:
            # one_hot maps every out-of-range label to the same zero vector.
            index = jnp.where((fidelity >= 0) & (fidelity < self.num_fidelities), fidelity, self.num_fidelities)
            x = x[index]
        return {**inputs, self.output_key: x}


class FidelityFusion(nn.Module):
    """Condition atom embeddings on fidelity via a residual fusion adapter.

    FID: FIDELITY_FUSION
    """

    embedding_key: str = "embedding"
    fidelity_key: str = "fidelity_atom_embedding"
    output_key: Optional[str] = None
    hidden_dims: Sequence[int] = ()
    activation: Union[str, Callable] = "silu"
    mode: str = "residual_concat"
    enabled: bool = True

    FID: ClassVar[str] = "FIDELITY_FUSION"

    @nn.compact
    def __call__(self, inputs):
        if not self.enabled:
            return inputs

        if self.mode.lower() != "residual_concat":
            raise ValueError(
                f"Unsupported fidelity fusion mode '{self.mode}'. Only 'residual_concat' is implemented."
            )

        embedding = inputs[self.embedding_key]
        fidelity_embedding = inputs[self.fidelity_key]
        x = jnp.concatenate([embedding, fidelity_embedding], axis=-1)

        for i, width in enumerate(self.hidden_dims):
            x = nn.Dense(width, use_bias=True, name=f"Hidden_{i+1}")(x)
            x = activation_from_str(self.activation)(x)

        delta = nn.Dense(embedding.shape[-1], use_bias=True, name="Output")(x)
        output_key = self.embedding_key if self.output_key is None else self.output_key
        return {**inputs, output_key: embedding + delta}
