import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pepf3.experimental.pepf3 import _row_score, _score, make_pepf3_force_function


pytestmark = pytest.mark.skipif("NVIDIA" not in jax.devices()[0].device_kind,
                                reason="the inference kernel uses Pallas on NVIDIA GPUs")


def attention_data():
    n, heads, width = 11, 24, 16
    rng = np.random.default_rng(19)
    # One row spans three tiles, one row is empty, and padded/invalid reads
    # have nonzero cotangents. Include wrapped negative and repeated indices.
    src = np.array([2] * 77 + [-1, n, -n-1, 4], np.int32)
    dst = rng.integers(0, n-1, len(src), dtype=np.int32)
    dst[-5:] = [-1, n, -n-1, 2, 4]
    shapes = [(n, heads, width), (n, heads, width), (len(src), width)]
    q, k, w = [jnp.asarray(rng.normal(size=shape), dtype=jnp.float32) for shape in shapes]
    cot = jnp.asarray(rng.normal(size=(len(src), heads)), dtype=jnp.float32)
    return q, k, w, jnp.asarray(src), jnp.asarray(dst), cot


def test_attention_pullback_handles_ragged_and_padded_rows():
    q, k, w, src, dst, cot = attention_data()

    def evaluate(score):
        def pullback(q, k, w):
            value, transpose = jax.vjp(lambda q, k, w: score(q, k, w, src, dst), q, k, w)
            return (value, *transpose(cot))
        return jax.jit(pullback)(q, k, w)

    for actual, reference in zip(evaluate(_row_score), evaluate(_score)):
        np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=1.5e-5)


def test_force_function_uses_native_derivatives_for_force_gradients():
    class Model:
        def _energy_and_forces(self, weights, data):
            score = _row_score if "_pepf3_row_force" in data else _score
            def energy(q):
                values = score(q, data["k"], weights, data["src"], data["dst"])
                return jnp.mean(values**2)
            value, derivative = jax.value_and_grad(energy)(data["q"])
            return value, -derivative, {}

    q, k, w, src, dst, _ = attention_data()
    data = dict(q=q, k=k, src=src, dst=dst)
    model = Model()
    fast = make_pepf3_force_function(model)
    def native(weights, frame):
        return model._energy_and_forces(weights, frame)[:2]

    for fn in (lambda f: jax.jvp(lambda q: f(w, {**data, "q": q})[1], (q,), (k,))[1],
               lambda f: jax.grad(lambda w: jnp.sum(f(w, data)[1] * k))(w)):
        np.testing.assert_allclose(fn(fast), fn(native), rtol=1e-5, atol=2e-6)
