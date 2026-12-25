"""Experimental SM80 inference only. Never use with training or strain."""

import ctypes
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

lib = ctypes.CDLL(str(Path(__file__).parent / "native" / "pep3.so"))
for target in (
    "film_bias",
    "film_dv",
    "att",
    "dw",
    "skin",
    "sh",
    "sh_bw",
    "projected",
    "film_bw",
    "forward",
    "backward",
    "atomic",
    "qk24",
    "qk48",
    "film8",
    "film16",
    "coords",
    "potential",
):
    name = "pep3_" + target
    jax.ffi.register_ffi_target(
        name, jax.ffi.pycapsule(getattr(lib, name)), platform="CUDA"
    )


def csr(src, dst, n):
    """Stable permutation of original IDs. Invalid endpoint edges are excluded."""

    def indices(key):
        key = np.where((src >= 0) & (src < n) & (dst >= 0) & (dst < n), key, n)
        ptr = np.concatenate(([0], np.bincount(key, minlength=n + 1)[:n].cumsum()))
        return ptr.astype("i"), np.argsort(key, kind="stable").astype("i")

    return (
        *indices(src),
        *indices(dst),
    )


def params(a):
    a = jnp.ravel(a)
    power = jnp.array([7, 9, 11, 1, 2, 3], dtype=a.dtype)
    rc = 7.5**2 + a
    return jnp.concatenate(
        (a, 1 / rc ** (0.5 * power), 7.5 * power / rc ** (0.5 * power + 1))
    )


def _forward(v, r, z, p, src, dst, sp, si, dp, di):
    assert (
        v.shape == (r.size, 3)
        and r.shape == (r.size, 1)
        and z.shape in ((len(z), 1, 6), (len(z), 4, 6))
    )
    assert p.shape == (18,) and all(a.dtype == jnp.float32 for a in (v, r, z, p))
    assert all(
        a.dtype == jnp.int32 and a.shape == (r.size,) for a in (src, dst, si, di)
    )
    assert all(a.dtype == jnp.int32 and a.shape == (len(z) + 1,) for a in (sp, dp))
    return jax.ffi.ffi_call(
        "pep3_forward", jax.ShapeDtypeStruct((len(z), z.shape[1], 12), v.dtype)
    )(v, r, z, p, src, dst, sp, si)


def _make(target):
    op = jax.custom_vjp(_forward)

    def backward(args, g):
        v, r, z, p, src, dst, _sp, _si, dp, di = args
        specs = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (z, v, r)]
        dz, dv, dr = jax.ffi.ffi_call(target, specs)(v, r, z, p, src, dst, dp, di, g)
        return (dv, dr, dz) + (None,) * 7

    op.defvjp(lambda *args: (_forward(*args), args), backward)
    return op


lode = _make("pep3_backward")
atomic = _make("pep3_atomic")


def _reduce(name, shape, *args):
    return jax.ffi.ffi_call("pep3_" + name, jax.ShapeDtypeStruct(shape, jnp.float32))(
        *args
    )


def _score(q, k, w, src, dst, *_):
    return (q[src] * (w * k[dst])).sum(-1)


score = jax.custom_vjp(_score)


def _score_bwd(args, g):
    q, k, w, src, dst, sp, si, dp, di = args
    assert (
        q.shape == k.shape
        and q.shape[1:] in ((24, 16), (48, 16))
        and w.shape == (len(src), 1, 16)
    )
    dq = _reduce(f"qk{q.shape[1]}", q.shape, g, k, w, dst, sp, si)
    dk = _reduce(f"qk{q.shape[1]}", k.shape, g, q, w, src, dp, di)
    dw = (g[..., None] * q[src] * k[dst]).sum(1, keepdims=True)
    return (dq, dk, dw) + (None,) * 6


score.defvjp(lambda *a: (_score(*a), a), _score_bwd)


def _md_score(q, k, w, src, dst, *_):
    return _reduce("att", (len(src), q.shape[1]), q, k, w, src, dst)


md_score = jax.custom_vjp(_md_score)


def _md_score_bwd(args, g):
    q, k, w, src, dst, sp, si, dp, di = args
    assert (
        q.shape == k.shape
        and q.shape[1:] in ((16, 16), (24, 16), (32, 16), (48, 16))
        and w.shape == (len(src), 1, 16)
    )
    if q.shape[1] in (16, 32):
        # First-layer Q/K are static for MD. Keep exact derivatives for operator tests.
        dq = jax.ops.segment_sum(g[..., None] * (w * k[dst]), src, len(q))
        dk = jax.ops.segment_sum(g[..., None] * q[src] * w, dst, len(k))
    else:
        dq = _reduce(f"qk{q.shape[1]}", q.shape, g, k, w, dst, sp, si)
        dk = _reduce(f"qk{q.shape[1]}", k.shape, g, q, w, src, dp, di)
    dw = _reduce("dw", w.shape, q, k, g, src, dst)
    return (dq, dk, dw) + (None,) * 6


md_score.defvjp(lambda *a: (_md_score(*a), a), _md_score_bwd)


def scalar_ref(a, v, film, src, dst):
    scale, bias = jnp.split(film, 2, -1)
    val = (1 + scale.reshape(a.shape[0], -1, 16)) * v[dst] + bias.reshape(
        a.shape[0], -1, 16
    )
    return jax.ops.segment_sum(a * val, src, len(v))


def _scalar(a, v, film, src, dst, sp, si):
    h = v.shape[1]
    assert h in (8, 16) and v.shape == (len(v), h, 16)
    assert film.shape == (len(src), 2 * h * 16) and a.shape == (len(src), h, 1)
    return _reduce(f"film{h}", v.shape, a, v, film, dst, sp, si)


scalar = jax.custom_vjp(_scalar)


def _scalar_bwd(args, g):
    a, v, film, src, dst = args
    _, pull = jax.vjp(lambda *x: scalar_ref(*x, src, dst), a, v, film)
    return pull(g) + (None,) * 4


scalar.defvjp(lambda *a: (_scalar(*a), a[:5]), _scalar_bwd)


def _diff(x, src, dst, *_):
    return x.at[dst].get(mode="fill", fill_value=7.5) - x.at[src].get(
        mode="fill", fill_value=0.0
    )


diff = jax.custom_vjp(_diff)


def _diff_bwd(args, g):
    return (_reduce("coords", (len(args[0]) - 1, 3), g, *args),) + (None,) * 6


diff.defvjp(lambda *a: (_diff(*a), a[3:]), _diff_bwd)


def _potential(a, q, src, dst, sp, si, dp, di):
    assert a.shape == src.shape and q.shape == (len(sp) - 1,)
    return _reduce("potential", q.shape, a, q, dst, sp, si)


potential = jax.custom_vjp(_potential)


def _potential_bwd(args, g):
    a, q, src, dst, _sp, _si, dp, di = args
    dq = _reduce("potential", q.shape, a, g, src, dp, di)
    da = jnp.where((src < len(q)) & (dst < len(q)), g[src] * q[dst], 0.0)
    return (da, dq) + (None,) * 6


potential.defvjp(lambda *a: (_potential(*a), a), _potential_bwd)


@jax.custom_vjp
def fused(a, v, f, src, dst, sp, si, dp, di):
    return _scalar(a, v, f, src, dst, sp, si)


def _fwd(a, v, f, src, dst, sp, si, dp, di):
    return _scalar(a, v, f, src, dst, sp, si), (a, v, f, src, dst, dp, di)


def _film_bw(args, g):
    a, v, f, src, dst, ptr, idx = args
    specs = tuple(jax.ShapeDtypeStruct(t.shape, t.dtype) for t in (a, v, f))
    grads = jax.ffi.ffi_call("pep3_film_bw", specs)(a, v, f, g, src, dst, ptr, idx)
    return tuple(grads) + (None,) * 6


fused.defvjp(_fwd, _film_bw)


def _project(a, v, x, w, b, src, dst, sp, si, dp, di):
    assert x.shape == (len(src), 32) and w.shape == (32, v.shape[1] * 32)
    return _reduce("projected", v.shape, a, v, x, w, b, dst, sp, si)


project = jax.custom_vjp(_project)


def _project_bw(args, g):
    a, v, x, w, b, src, dst, _sp, _si, dp, di = args
    film = x @ w + b
    da, dv, df, *_ = _film_bw((a, v, film, src, dst, dp, di), g)
    return (da, dv, df @ w.T) + (None,) * 8


project.defvjp(lambda *args: (_project(*args), args), _project_bw)


def _bias(a, v, film, bias, src, dst, ptr, ids, dp, di):
    return _reduce("film_bias", v.shape, a, v, film, bias, dst, ptr, ids)


film_bias = jax.custom_vjp(_bias)


def bias_bw(saved, g):
    a, v, film, bias, src, dst, _, _, dp, di = saved
    _, pull = jax.vjp(lambda a, v, z: scalar_ref(a, v, z + bias, src, dst), a, v, film)
    da, _, df = pull(g)
    dv = _reduce("film_dv", v.shape, a, g, film, bias, src, dp, di)
    return (da, dv, df) + (None,) * 7


film_bias.defvjp(lambda *a: (_bias(*a), a), bias_bw)


@jax.custom_vjp
def sh(v):
    return _reduce("sh", (len(v), 16), v)


sh.defvjp(lambda v: (sh(v), v), lambda v, g: (_reduce("sh_bw", v.shape, v, g),))
