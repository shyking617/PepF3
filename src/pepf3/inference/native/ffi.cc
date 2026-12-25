#include "xla/ffi/api/ffi.h"
#include <cuda_runtime.h>
namespace f = xla::ffi;
using F = f::Buffer<f::F32>;
using I = f::Buffer<f::S32>;
using O = f::Result<F>;
extern "C" cudaError_t launch(cudaStream_t, int, int, int, int, const float *,
                              const float *, const float *, const float *,
                              const int *, const int *, const int *,
                              const int *, const float *, float *, float *,
                              float *);
f::Error check(cudaError_t e) {
  return e == cudaSuccess ? f::Error::Success()
                          : f::Error::Internal(cudaGetErrorString(e));
}
#define INPUTS                                                                 \
  cudaStream_t stream, F v, F r, F z, F p, I src, I dst, I ptr, I ids
#define ARGS                                                                   \
  ptr.element_count() - 1, r.element_count(), z.dimensions()[1],               \
      v.typed_data(), r.typed_data(), z.typed_data(), p.typed_data(),          \
      src.typed_data(), dst.typed_data(), ptr.typed_data(), ids.typed_data()
f::Error forward(INPUTS, O out) {
  return check(
      launch(stream, 0, ARGS, nullptr, out->typed_data(), nullptr, nullptr));
}
template <int M> f::Error backward(INPUTS, F g, O dz, O dv, O dr) {
  return check(launch(stream, M, ARGS, g.typed_data(), dz->typed_data(),
                      dv->typed_data(), dr->typed_data()));
}
#define BIND                                                                   \
  f::Ffi::Bind()                                                               \
      .Ctx<f::PlatformStream<cudaStream_t>>()                                  \
      .Arg<F>()                                                                \
      .Arg<F>()                                                                \
      .Arg<F>()                                                                \
      .Arg<F>()                                                                \
      .Arg<I>()                                                                \
      .Arg<I>()                                                                \
      .Arg<I>()                                                                \
      .Arg<I>()
#define BW BIND.Arg<F>().Ret<F>().Ret<F>().Ret<F>()
#define GRAPH {f::Traits::kCmdBufferCompatible}
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_forward, forward, BIND.Ret<F>(), GRAPH);
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_backward, backward<1>, BW, GRAPH);
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_atomic, backward<3>, BW, GRAPH);
extern "C" cudaError_t reduce_edges(cudaStream_t, int, int, const float *,
                                    const float *, const float *, const int *,
                                    const int *, const int *, const int *,
                                    float *);
template <int M>
f::Error reduce(cudaStream_t s, F a, F b, F c, I o, I ptr, I ids, O y) {
  return check(reduce_edges(s, M, ptr.element_count() - 1, a.typed_data(),
                            b.typed_data(), c.typed_data(), o.typed_data(),
                            ptr.typed_data(), ids.typed_data(), nullptr,
                            y->typed_data()));
}
f::Error coords(cudaStream_t s, F a, I sp, I si, I dp, I di, O y) {
  return check(reduce_edges(s, 2, sp.element_count() - 1, a.typed_data(),
                            nullptr, nullptr, sp.typed_data(), si.typed_data(),
                            dp.typed_data(), di.typed_data(), y->typed_data()));
}
#define RED                                                                    \
  f::Ffi::Bind()                                                               \
      .Ctx<f::PlatformStream<cudaStream_t>>()                                  \
      .Arg<F>()                                                                \
      .Arg<F>()                                                                \
      .Arg<F>()                                                                \
      .Arg<I>()                                                                \
      .Arg<I>()                                                                \
      .Arg<I>()                                                                \
      .Ret<F>()
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_qk24, reduce<24>, RED, GRAPH);
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_qk48, reduce<48>, RED, GRAPH);
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_film8, reduce<8>, RED, GRAPH);
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_film16, reduce<16>, RED, GRAPH);
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_coords, coords,
                              f::Ffi::Bind()
                                  .Ctx<f::PlatformStream<cudaStream_t>>()
                                  .Arg<F>()
                                  .Arg<I>()
                                  .Arg<I>()
                                  .Arg<I>()
                                  .Arg<I>()
                                  .Ret<F>(),
                              GRAPH);
extern "C" cudaError_t potential_launch(cudaStream_t, int, const float *,
                                        const float *, const int *, const int *,
                                        const int *, float *);
f::Error potential(cudaStream_t s, F a, F q, I dst, I ptr, I ids, O y) {
  return check(potential_launch(
      s, ptr.element_count() - 1, a.typed_data(), q.typed_data(),
      dst.typed_data(), ptr.typed_data(), ids.typed_data(), y->typed_data()));
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_potential, potential,
                              f::Ffi::Bind()
                                  .Ctx<f::PlatformStream<cudaStream_t>>()
                                  .Arg<F>()
                                  .Arg<F>()
                                  .Arg<I>()
                                  .Arg<I>()
                                  .Arg<I>()
                                  .Ret<F>(),
                              GRAPH);
extern "C" cudaError_t film_backward(cudaStream_t, int, int, int, const float *,
                                     const float *, const float *,
                                     const float *, const int *, const int *,
                                     const int *, const int *, float *, float *,
                                     float *);
f::Error film_bw(cudaStream_t s, F a, F v, F film, F g, I src, I dst, I ptr,
                 I ids, O da, O dv, O df) {
  int n = ptr.element_count() - 1;
  return check(film_backward(
      s, n, src.element_count(), v.element_count() / n, a.typed_data(),
      v.typed_data(), film.typed_data(), g.typed_data(), src.typed_data(),
      dst.typed_data(), ptr.typed_data(), ids.typed_data(), da->typed_data(),
      dv->typed_data(), df->typed_data()));
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_film_bw, film_bw,
                              BIND.Ret<F>().Ret<F>().Ret<F>(), GRAPH);
extern "C" cudaError_t projected_launch(cudaStream_t, int, int, const float *,
                                        const float *, const float *,
                                        const float *, const float *,
                                        const int *, const int *, const int *,
                                        float *);
f::Error projected_fw(cudaStream_t s, F a, F v, F x, F w, F b, I dst, I ptr,
                      I ids, O out) {
  int n = ptr.element_count() - 1;
  return check(projected_launch(
      s, n, v.element_count() / n, a.typed_data(), v.typed_data(),
      x.typed_data(), w.typed_data(), b.typed_data(), dst.typed_data(),
      ptr.typed_data(), ids.typed_data(), out->typed_data()));
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_projected, projected_fw,
                              f::Ffi::Bind()
                                  .Ctx<f::PlatformStream<cudaStream_t>>()
                                  .Arg<F>()
                                  .Arg<F>()
                                  .Arg<F>()
                                  .Arg<F>()
                                  .Arg<F>()
                                  .Arg<I>()
                                  .Arg<I>()
                                  .Arg<I>()
                                  .Ret<F>(),
                              GRAPH);
using RI = f::Result<I>;
extern "C" cudaError_t skin_launch(cudaStream_t, int, int, int, int,
                                   const int *, const int *, const float *,
                                   const float *, int *, int *, float *,
                                   float *, int *, int *, float *, int *,
                                   int *);
f::Error skin(cudaStream_t stream, F x, I src, I dst, F shifts, F d, RI a, RI b,
              O dist, O images, RI c, RI e, O sd, RI filter, RI offsets) {
  auto m = src.element_count();
  if (!m || m > 0x7fffffff / 3 || !a->element_count() || !c->element_count() ||
      a->element_count() > 0x7fffffff / 3 ||
      c->element_count() > 0x7fffffff / 1024 || m != dst.element_count() ||
      shifts.element_count() != 3 * m || d.element_count() != m ||
      offsets->element_count() != 2 * ((m + 255) / 256 + 1) ||
      a->element_count() % 2 || a->element_count() != b->element_count() ||
      a->element_count() != dist->element_count() ||
      images->element_count() != 3 * a->element_count() ||
      c->element_count() != e->element_count() ||
      sd->element_count() != c->element_count() ||
      filter->element_count() != c->element_count())
    return f::Error::InvalidArgument("invalid skin buffer layout");
  return check(
      skin_launch(stream, x.element_count() / 3, m, a->element_count() / 2,
                  c->element_count(), src.typed_data(), dst.typed_data(),
                  shifts.typed_data(), d.typed_data(), a->typed_data(),
                  b->typed_data(), dist->typed_data(), images->typed_data(),
                  c->typed_data(), e->typed_data(), sd->typed_data(),
                  filter->typed_data(), offsets->typed_data()));
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_skin, skin,
                              f::Ffi::Bind()
                                  .Ctx<f::PlatformStream<cudaStream_t>>()
                                  .Arg<F>()
                                  .Arg<I>()
                                  .Arg<I>()
                                  .Arg<F>()
                                  .Arg<F>()
                                  .Ret<I>()
                                  .Ret<I>()
                                  .Ret<F>()
                                  .Ret<F>()
                                  .Ret<I>()
                                  .Ret<I>()
                                  .Ret<F>()
                                  .Ret<I>()
                                  .Ret<I>(),
                              GRAPH);
extern "C" cudaError_t att_launch(cudaStream_t, int, int, int, bool,
                                  const float *, const float *, const float *,
                                  const int *, const int *, float *);
template <bool BWFlag>
f::Error attention(cudaStream_t stream, F q, F k, F x, I src, I dst, O y) {
  auto dims = q.dimensions();
  auto m = src.element_count();
  if (dims.size() != 3 || !dims[0] || dims[2] != 16 || !m ||
      k.element_count() != q.element_count() || dst.element_count() != m ||
      x.element_count() != m * (BWFlag ? dims[1] : 16) ||
      y->element_count() != m * (BWFlag ? 16 : dims[1]))
    return f::Error::InvalidArgument("invalid attention shape");
  return check(att_launch(stream, dims[0], m, dims[1], BWFlag, q.typed_data(),
                          k.typed_data(), x.typed_data(), src.typed_data(),
                          dst.typed_data(), y->typed_data()));
}
#define AT_BIND                                                                \
  f::Ffi::Bind()                                                               \
      .Ctx<f::PlatformStream<cudaStream_t>>()                                  \
      .Arg<F>()                                                                \
      .Arg<F>()                                                                \
      .Arg<F>()                                                                \
      .Arg<I>()                                                                \
      .Arg<I>()                                                                \
      .Ret<F>()
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_att, attention<false>, AT_BIND, GRAPH);
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_dw, attention<true>, AT_BIND, GRAPH);
extern "C" cudaError_t film_bias_launch(cudaStream_t, int, int, bool,
                                        const float *, const float *,
                                        const float *, const float *,
                                        const int *, const int *, const int *,
                                        float *);
template <bool BWFlag>
f::Error film_bias(cudaStream_t stream, F a, F v, F film, F bias, I dst, I ptr,
                   I ids, O out) {
  int n = ptr.element_count() - 1, h = bias.element_count() / 32;
  if (n <= 0 || (h != 8 && h != 16) || bias.element_count() != 32 * h ||
      ids.element_count() != dst.element_count() ||
      film.element_count() != dst.element_count() * 32 * h ||
      v.element_count() != n * 16 * h ||
      a.element_count() != dst.element_count() * h ||
      out->element_count() != v.element_count())
    return f::Error::InvalidArgument("invalid FiLM shapes");
  return check(
      film_bias_launch(stream, n, h, BWFlag, a.typed_data(), v.typed_data(),
                       film.typed_data(), bias.typed_data(), dst.typed_data(),
                       ptr.typed_data(), ids.typed_data(), out->typed_data()));
}
#define FILM_BIND                                                              \
  f::Ffi::Bind()                                                               \
      .Ctx<f::PlatformStream<cudaStream_t>>()                                  \
      .Arg<F>()                                                                \
      .Arg<F>()                                                                \
      .Arg<F>()                                                                \
      .Arg<F>()                                                                \
      .Arg<I>()                                                                \
      .Arg<I>()                                                                \
      .Arg<I>()                                                                \
      .Ret<F>()
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_film_bias, film_bias<false>, FILM_BIND,
                              GRAPH);
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_film_dv, film_bias<true>, FILM_BIND, GRAPH);
extern "C" cudaError_t sh_launch(cudaStream_t, int, const float *,
                                 const float *, float *);
f::Error sh(cudaStream_t stream, F v, O y) {
  auto m = v.element_count() / 3;
  if (!m || v.element_count() != m * 3 || y->element_count() != m * 16)
    return f::Error::InvalidArgument("invalid SH shape");
  return check(sh_launch(stream, m, v.typed_data(), nullptr, y->typed_data()));
}
f::Error sh_bw(cudaStream_t stream, F v, F g, O y) {
  auto m = v.element_count() / 3;
  if (!m || v.element_count() != m * 3 || g.element_count() != m * 16 ||
      y->element_count() != m * 3)
    return f::Error::InvalidArgument("invalid SH derivative shape");
  return check(
      sh_launch(stream, m, v.typed_data(), g.typed_data(), y->typed_data()));
}
#define SH_BIND f::Ffi::Bind().Ctx<f::PlatformStream<cudaStream_t>>().Arg<F>()
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_sh, sh, SH_BIND.Ret<F>(), GRAPH);
XLA_FFI_DEFINE_HANDLER_SYMBOL(pep3_sh_bw, sh_bw, SH_BIND.Arg<F>().Ret<F>(),
                              GRAPH);
