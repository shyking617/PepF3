#include <cmath>
#include <cuda_runtime.h>

// All indices refer to original directed edge IDs, including distinct PBC
// images.
__device__ inline float sum32(float x) {
#pragma unroll
  for (int d = 16; d; d /= 2)
    x += __shfl_down_sync(0xffffffff, x, d);
  return x;
}
constexpr float root3 = 1.73205080756888f, c = 1.11803398874989f,
                b = .645497224367903f;
__device__ inline void harmonics(float x, float y, float z, float *h) {
  float X = root3 * x, Y = root3 * y, Z = root3 * z;
  h[0] = h[1] = h[2] = h[3] = 1.f;
  h[4] = X;
  h[5] = Y;
  h[6] = Z;
  h[7] = c * X * z + c * Z * x;
  h[8] = c * X * y + c * Y * x;
  h[9] = -b * X * x + 2 * b * Y * y - b * Z * z;
  h[10] = c * Y * z + c * Z * y;
  h[11] = -c * X * x + c * Z * z;
}
__device__ inline int channel(int k) { return k < 4 ? k : k < 7 ? 4 : 5; }

// p contains the six squared learned widths and the two cutoff corrections.
template <bool grad>
__device__ inline void radial(float r, const float *p, float *R, float *D) {
  float s = 1, ds = 0;
  if (r < 3.5f) {
    float t = 3.141592653589793f * (r - 1.75f) / 1.75f;
    s = .5f * (1 - cosf(t));
    if (grad)
      ds = .5f * (3.141592653589793f / 1.75f) * sinf(t);
  }
  constexpr int power[] = {7, 9, 11, 1, 2, 3};
#pragma unroll
  for (int k = 0; k < 6; k++) {
    float a = r * r + p[k];
    float v = 1.f / powf(a, 0.5f * power[k]);
    float u = v - p[k + 6] + (r - 7.5f) * p[k + 12];
    R[k] = s * u;
    if (grad)
      D[k] = ds * u + s * (p[k + 12] - power[k] * r * v / a);
  }
}

// mode 0: forward by src, 1: dz by dst, 2: edge geometry, 3: geometry + atomic
// dz
template <int mode, int C>
__global__ void
lode(int n, int ne, const float *__restrict__ v, const float *__restrict__ r,
     const float *__restrict__ z, const float *__restrict__ p, const int *src,
     const int *dst, const int *ptr, const int *order,
     const float *__restrict__ g, float *out, float *dv, float *dr) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x, lane = tid % 32,
      i = tid / 32;
  if (mode < 2 ? i >= n : tid >= ne)
    return;
  constexpr int width = mode == 0 ? 12 : 6;
  float acc[width * C] = {};
  int lo = mode < 2 ? ptr[i] + lane : tid, hi = mode < 2 ? ptr[i + 1] : tid + 1;
  for (int t = lo; t < hi; t += 32) {
    int e = mode < 2 ? order[t] : t;
    int a = src[e], j = dst[e];
    float d = r[e];
    if (mode >= 2) {
      dr[e] = dv[e * 3] = dv[e * 3 + 1] = dv[e * 3 + 2] = 0;
    }
    if ((unsigned)a >= n || (unsigned)j >= n || d <= 1.75f || d >= 7.5f)
      continue;
    float R[6], D[6], h[12];
    radial<(mode >= 2)>(d, p, R, D);
    float x = v[3 * e] / d, y = v[3 * e + 1] / d, w = v[3 * e + 2] / d;
    harmonics(x, y, w, h);
    float dh[12] = {}, dd = 0;
#pragma unroll
    for (int ch = 0; ch < C; ++ch) {
#pragma unroll
      for (int k = 0; k < 12; k++) {
        int q = channel(k);
        if (mode == 0)
          acc[ch * 12 + k] += R[q] * h[k] * z[(j * C + ch) * 6 + q];
        if (mode == 1 || mode == 3)
          acc[ch * 6 + q] += R[q] * h[k] * g[(a * C + ch) * 12 + k];
        if (mode >= 2) {
          float weight = g[(a * C + ch) * 12 + k] * z[(j * C + ch) * 6 + q];
          dh[k] += weight * R[q];
          dd += weight * h[k] * D[q];
        }
      }
    }
    if (mode == 3) {
#pragma unroll
      for (int k = 0; k < 6 * C; k++)
        atomicAdd(out + 6 * C * j + k, acc[k]);
    }
    if (mode >= 2) {
      float dx = root3 * (dh[4] + 2 * c * (w * dh[7] + y * dh[8] - x * dh[11]) -
                          2 * b * x * dh[9]);
      float dy = root3 *
                 (dh[5] + 2 * c * (x * dh[8] + w * dh[10]) + 4 * b * y * dh[9]);
      float dw =
          root3 * (dh[6] + 2 * c * (x * dh[7] + y * dh[10] + w * dh[11]) -
                   2 * b * w * dh[9]);
      dv[e * 3] = dx / d;
      dv[e * 3 + 1] = dy / d;
      dv[e * 3 + 2] = dw / d;
      dr[e] = dd - (dx * x + dy * y + dw * w) / d;
    }
  }
  if (mode < 2) {
#pragma unroll
    for (int k = 0; k < width * C; k++) {
      float u = sum32(acc[k]);
      if (!lane)
        out[width * C * i + k] = u;
    }
  }
}

template <int C>
cudaError_t run(cudaStream_t stream, int mode, int n, int ne, const float *v,
                const float *r, const float *z, const float *p, const int *src,
                const int *dst, const int *ptr, const int *order,
                const float *g, float *out, float *dv, float *dr) {
  if (ne == 0)
    return cudaMemsetAsync(out, 0, n * C * (mode ? 6 : 12) * sizeof(float),
                           stream);
#define RUN(M, L)                                                              \
  lode<M, C><<<((L) + 127) / 128, 128, 0, stream>>>(                           \
      n, ne, v, r, z, p, src, dst, ptr, order, g, out, dv, dr)
  if (mode == 0) {
    RUN(0, n * 32);
  } else if (mode == 1) {
    RUN(1, n * 32);
    RUN(2, ne);
  } else {
    auto err = cudaMemsetAsync(out, 0, n * C * 6 * sizeof(float), stream);
    if (err != cudaSuccess)
      return err;
    RUN(3, ne);
  }
  return cudaPeekAtLastError();
}

extern "C" cudaError_t launch(cudaStream_t stream, int mode, int n, int ne,
                              int channels, const float *v, const float *r,
                              const float *z, const float *p, const int *src,
                              const int *dst, const int *ptr, const int *order,
                              const float *g, float *out, float *dv,
                              float *dr) {
  auto f = channels == 1 ? run<1> : run<4>;
  return f(stream, mode, n, ne, v, r, z, p, src, dst, ptr, order, g, out, dv,
           dr);
}
// Tile one node into groups of 128 channels. Read four consecutive CSR
// entries together, accumulate in row order and mask the final partial tile.
// The transpose variant computes dV over the destination rows.
template <int H, bool film, bool transpose = false>
__global__ void aggregate(const float *g, const float *node, const float *w,
                          const int *other, const int *ptr, const int *ids,
                          float *out, const float *bias = nullptr) {
  constexpr int W = H * 16;
  constexpr int tiles = W / 128;
  int i = blockIdx.x / tiles, k = threadIdx.x + (blockIdx.x % tiles) * 128;
  float acc = 0;
  int end = ptr[i + 1];
  for (int t = ptr[i]; t < end; t += 4) {
    float vals[4], coeff[4], nodes[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      int e = ids[min(t + u, end - 1)];
      float v = node[other[e] * W + k];
      if constexpr (transpose) {
        nodes[u] = v;
        vals[u] = w[e * 2 * W + k] + bias[k];
      } else if constexpr (film)
        vals[u] = (1 + (w[e * 2 * W + k] + (bias ? bias[k] : 0))) * v +
                  (w[e * 2 * W + W + k] + (bias ? bias[W + k] : 0));
      else
        vals[u] = w[e * 16 + k % 16] * v;
      coeff[u] = g[e * H + k / 16];
    }
#pragma unroll
    for (int u = 0; u < 4; u++)
      if (t + u < end) {
        if constexpr (transpose)
          acc += (coeff[u] * nodes[u]) * (1 + vals[u]);
        else
          acc += coeff[u] * vals[u];
      }
  }
  out[i * W + k] = acc;
}
__global__ void coord(int n, const float *g, const int *sp, const int *si,
                      const int *dp, const int *di, float *out) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x % 32;
  if (i >= n)
    return;
  float x = 0, y = 0, z = 0;
  for (int k = sp[i] + t; k < sp[i + 1]; k += 32) {
    int e = si[k];
    x -= g[e * 3];
    y -= g[e * 3 + 1];
    z -= g[e * 3 + 2];
  }
  for (int k = dp[i] + t; k < dp[i + 1]; k += 32) {
    int e = di[k];
    x += g[e * 3];
    y += g[e * 3 + 1];
    z += g[e * 3 + 2];
  }
  x = sum32(x);
  y = sum32(y);
  z = sum32(z);
  if (!t) {
    out[i * 3] = x;
    out[i * 3 + 1] = y;
    out[i * 3 + 2] = z;
  }
}
extern "C" cudaError_t reduce_edges(cudaStream_t s, int op, int n,
                                    const float *a, const float *b,
                                    const float *c, const int *o,
                                    const int *ptr, const int *ids,
                                    const int *di, float *out) {
  if (op == 24)
    aggregate<24, false><<<n * 3, 128, 0, s>>>(a, b, c, o, ptr, ids, out);
  if (op == 48)
    aggregate<48, false><<<n * 6, 128, 0, s>>>(a, b, c, o, ptr, ids, out);
  if (op == 8)
    aggregate<8, true><<<n, 128, 0, s>>>(a, b, c, o, ptr, ids, out);
  if (op == 16)
    aggregate<16, true><<<n * 2, 128, 0, s>>>(a, b, c, o, ptr, ids, out);
  if (op == 2)
    coord<<<(n + 3) / 4, 128, 0, s>>>(n, a, o, ptr, ids, di, out);
  return cudaPeekAtLastError();
}
__global__ void potential(int n, const float *a, const float *q, const int *dst,
                          const int *ptr, const int *ids, float *out) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (i >= n)
    return;
  float x = 0;
  for (int k = ptr[i] + lane; k < ptr[i + 1]; k += 32) {
    int e = ids[k];
    x += a[e] * q[dst[e]];
  }
  x = sum32(x);
  if (!lane)
    out[i] = x;
}
extern "C" cudaError_t potential_launch(cudaStream_t s, int n, const float *a,
                                        const float *q, const int *dst,
                                        const int *ptr, const int *ids,
                                        float *out) {
  potential<<<(n + 3) / 4, 128, 0, s>>>(n, a, q, dst, ptr, ids, out);
  return cudaPeekAtLastError();
}

// A block consumes one edge, reducing the attention cotangent in 16-lane
// groups. The value cotangent is reduced separately in destination order.
template <bool transpose>
__global__ void film_grad(int n, const float *a, const float *v, const float *f,
                          const float *g, const int *src, const int *dst,
                          const int *ptr, const int *ids, float *da, float *dv,
                          float *df) {
  int k = threadIdx.x, W = blockDim.x, H = W / 16, h = k / 16;
  if constexpr (transpose) {
    int j = blockIdx.x;
    float val = 0;
    for (int t = ptr[j]; t < ptr[j + 1]; ++t) {
      int e = ids[t];
      val += a[e * H + h] * g[src[e] * W + k] * (1 + f[e * 2 * W + k]);
    }
    dv[j * W + k] = val;
  } else {
    int e = blockIdx.x, i = src[e], j = dst[e];
    bool ok = (unsigned)i < n && (unsigned)j < n;
    float x = ok ? v[j * W + k] : 0, u = ok ? g[i * W + k] : 0;
    float w = ok ? u * a[e * H + h] : 0;
    df[e * 2 * W + k] = w * x;
    df[e * 2 * W + W + k] = w;
    float y = ok ? u * ((1 + f[e * 2 * W + k]) * x + f[e * 2 * W + W + k]) : 0;
    for (int d = 8; d; d /= 2)
      y += __shfl_down_sync(0xffffffff, y, d, 16);
    if (k % 16 == 0)
      da[e * H + h] = y;
  }
}

extern "C" cudaError_t film_backward(cudaStream_t s, int n, int ne, int W,
                                     const float *a, const float *v,
                                     const float *f, const float *g,
                                     const int *src, const int *dst,
                                     const int *ptr, const int *ids, float *da,
                                     float *dv, float *df) {
  film_grad<false>
      <<<ne, W, 0, s>>>(n, a, v, f, g, src, dst, ptr, ids, da, dv, df);
  film_grad<true>
      <<<n, W, 0, s>>>(n, a, v, f, g, src, dst, ptr, ids, da, dv, df);
  return cudaPeekAtLastError();
}

// Project 32 hidden channels into scale and offset inside the per-node
// reduction.
__global__ void projected(const float *a, const float *v, const float *x,
                          const float *w, const float *b, const int *dst,
                          const int *ptr, const int *ids, float *out) {
  int i = blockIdx.x, k = threadIdx.x, W = blockDim.x;
  float sum = 0;
  for (int t = ptr[i]; t < ptr[i + 1]; ++t) {
    int e = ids[t];
    float gain = 0, bias = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      float r = x[e * 32 + j];
      gain += r * w[2 * W * j + k];
      bias += r * w[2 * W * j + W + k];
    }
    sum += a[e * (W / 16) + k / 16] *
           ((1 + (gain + b[k])) * v[dst[e] * W + k] + (bias + b[W + k]));
  }
  out[i * W + k] = sum;
}
extern "C" cudaError_t
projected_launch(cudaStream_t s, int n, int W, const float *a, const float *v,
                 const float *x, const float *w, const float *b, const int *dst,
                 const int *ptr, const int *ids, float *out) {
  projected<<<n, W, 0, s>>>(a, v, x, w, b, dst, ptr, ids, out);
  return cudaPeekAtLastError();
}

// Stable two-cutoff compaction. The distance predicate is computed with
// exactly the same JAX geometry as the reference skin update.
#include <cub/block/block_scan.cuh>
namespace neighbors {
constexpr int B = 256;
using Scan = cub::BlockScan<int, B>;
__global__ void counts(const float *d, int m, int *offsets) {
  int i = blockIdx.x * B + threadIdx.x;
  float x = i < m ? d[i] : 100.f;
  int l = __syncthreads_count(x < 56.25f);
  int s = __syncthreads_count(x < 12.25f);
  if (!threadIdx.x) {
    offsets[blockIdx.x] = l;
    offsets[gridDim.x + 1 + blockIdx.x] = s;
  }
}
// One independent histogram per block. Last entry contains the total.
__global__ void prefix(int *hist, int n) {
  __shared__ Scan::TempStorage storage;
  int *data = hist + blockIdx.x * (n + 1);
  int base = 0;
  for (int j = 0; j < n; j += B) {
    int i = j + threadIdx.x;
    int count = i < n ? data[i] : 0, offset, total;
    Scan(storage).ExclusiveSum(count, offset, total);
    if (i < n) {
      data[i] = base + offset;
    }
    base += total;
    __syncthreads();
  }
  if (!threadIdx.x)
    data[n] = base;
}
struct Output {
  int *src, *dst, *ss, *sd, *filter;
  float *d, *short_d;
  float3 *shift;
};
__global__ void compact(const int *src, const int *dst, const float3 *shift,
                        const float *d, int m, int half, int cap,
                        const int *offsets, Output o) {
  __shared__ Scan::TempStorage storage;
  int i = blockIdx.x * B + threadIdx.x;
  float x = i < m ? d[i] : 100.f;
  // A block has only 256 entries. Both counters fit without a carry.
  int packed = (x < 56.25f) + ((x < 12.25f) << 16), rank;
  Scan(storage).ExclusiveSum(packed, rank);
  if (!(x < 56.25f))
    return;
  int a = offsets[blockIdx.x] + (rank & 65535);
  if (a >= half)
    return;
  int u = src[i], v = dst[i];
  float3 t = shift[i];
  o.src[a] = o.dst[a + half] = u;
  o.dst[a] = o.src[a + half] = v;
  o.d[a] = o.d[a + half] = x;
  o.shift[a] = t;
  o.shift[a + half] = make_float3(-t.x, -t.y, -t.z);
  if (x < 12.25f && offsets[gridDim.x] <= half) {
    int b = offsets[gridDim.x + 1 + blockIdx.x] + (rank >> 16);
    int c = b + offsets[2 * gridDim.x + 1];
    if (b < cap) {
      o.ss[b] = u;
      o.sd[b] = v;
      o.short_d[b] = x;
      o.filter[b] = a;
    }
    if (c < cap) {
      o.ss[c] = v;
      o.sd[c] = u;
      o.short_d[c] = x;
      o.filter[c] = a + half;
    }
  }
}
__global__ void pad(int n, int half, int cap, const int *offsets, int blocks,
                    Output o) {
  int i = blockIdx.x * B + threadIdx.x;
  int a = i + offsets[blocks],
      b = i + (offsets[blocks] > half ? 0 : 2 * offsets[2 * blocks + 1]);
  if (a < half) {
    o.src[a] = o.dst[a] = o.src[a + half] = o.dst[a + half] = n;
    o.d[a] = o.d[a + half] = 56.25f;
    o.shift[a] = o.shift[a + half] = make_float3(0, 0, 0);
  }
  if (b < cap) {
    o.ss[b] = o.sd[b] = n;
    o.short_d[b] = 12.25f;
    o.filter[b] = 2 * half;
  }
}
extern "C" cudaError_t skin_launch(cudaStream_t stream, int n, int m, int half,
                                   int cap, const int *src, const int *dst,
                                   const float *shift, const float *d, int *a,
                                   int *b, float *dist, float *images, int *c,
                                   int *e, float *sd, int *filter,
                                   int *offsets) {
  int blocks = (m + B - 1) / B;
  Output o{a, b, c, e, filter, dist, sd, (float3 *)images};
  counts<<<blocks, B, 0, stream>>>(d, m, offsets);
  prefix<<<2, B, 0, stream>>>(offsets, blocks);
  compact<<<blocks, B, 0, stream>>>(src, dst, (const float3 *)shift, d, m, half,
                                    cap, offsets, o);
  pad<<<((half > cap ? half : cap) + B - 1) / B, B, 0, stream>>>(
      n, half, cap, offsets, blocks, o);
  return cudaPeekAtLastError();
}
} // namespace neighbors

// Eight adjacent heads per warp, four consecutive components per lane.
template <int H, bool Backward>
__global__ void attention(int n, int edges, const float4 *q, const float4 *k,
                          const float *x, const int *src, const int *dst,
                          float *y) {
  int lane = threadIdx.x % 32;
  int e = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (e >= edges)
    return;
  // Match JAX gather on the padded endpoint n.
  int i = min(src[e], n - 1), j = min(dst[e], n - 1);
  int part = lane % 4;
  float4 w = {};
  if constexpr (!Backward)
    w = ((const float4 *)x)[4 * e + part];
  float4 acc = {};
#pragma unroll
  for (int h = lane / 4; h < H; h += 8) {
    float4 a = q[(i * H + h) * 4 + part], b = k[(j * H + h) * 4 + part];
    if constexpr (Backward) {
      float g = x[e * H + h];
      acc.x += (g * a.x) * b.x;
      acc.y += (g * a.y) * b.y;
      acc.z += (g * a.z) * b.z;
      acc.w += (g * a.w) * b.w;
    } else {
      float s = a.x * (w.x * b.x) + a.y * (w.y * b.y) + a.z * (w.z * b.z) +
                a.w * (w.w * b.w);
      s += __shfl_down_sync(0xffffffff, s, 2);
      s += __shfl_down_sync(0xffffffff, s, 1);
      if (!part)
        y[e * H + h] = s;
    }
  }
  if constexpr (Backward) {
#pragma unroll
    for (int step = 16; step >= 4; step /= 2) {
      acc.x += __shfl_down_sync(0xffffffff, acc.x, step);
      acc.y += __shfl_down_sync(0xffffffff, acc.y, step);
      acc.z += __shfl_down_sync(0xffffffff, acc.z, step);
      acc.w += __shfl_down_sync(0xffffffff, acc.w, step);
    }
    if (lane < 4)
      ((float4 *)y)[4 * e + part] = acc;
  }
}
extern "C" cudaError_t att_launch(cudaStream_t s, int n, int edges, int h,
                                  bool bw, const float *q, const float *k,
                                  const float *x, const int *src,
                                  const int *dst, float *y) {
#define ATTN(H, B)                                                             \
  attention<H, B><<<(edges + 3) / 4, 128, 0, s>>>(                             \
      n, edges, (const float4 *)q, (const float4 *)k, x, src, dst, y)
#define HEAD(H)                                                                \
  case H:                                                                      \
    if (bw) {                                                                  \
      ATTN(H, true);                                                           \
    } else {                                                                   \
      ATTN(H, false);                                                          \
    }                                                                          \
    break
  switch (h) {
    HEAD(16);
    HEAD(24);
    HEAD(32);
    HEAD(48);
  default:
    return cudaErrorInvalidValue;
  }
  return cudaPeekAtLastError();
}
extern "C" cudaError_t film_bias_launch(cudaStream_t s, int n, int h, bool bw,
                                        const float *a, const float *v,
                                        const float *f, const float *b,
                                        const int *dst, const int *ptr,
                                        const int *ids, float *out) {
  if (bw && h == 8)
    aggregate<8, true, true><<<n, 128, 0, s>>>(a, v, f, dst, ptr, ids, out, b);
  else if (bw && h == 16)
    aggregate<16, true, true>
        <<<n * 2, 128, 0, s>>>(a, v, f, dst, ptr, ids, out, b);
  else if (h == 8)
    aggregate<8, true><<<n, 128, 0, s>>>(a, v, f, dst, ptr, ids, out, b);
  else if (h == 16)
    aggregate<16, true><<<n * 2, 128, 0, s>>>(a, v, f, dst, ptr, ids, out, b);
  else
    return cudaErrorInvalidValue;
  return cudaPeekAtLastError();
}

// Real SO(3) basis through l=3, same recurrence as
// generate_spherical_harmonics. Keep all coefficients local to an edge,
// including the reverse pass.
template <bool BW>
__global__ void spherical(int m, const float *vec, const float *grad,
                          float *out) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= m)
    return;
  const float u[] = {vec[3 * e], vec[3 * e + 1], vec[3 * e + 2]};
  alignas(16) float v[16] = {1.f}, g[16], du[3] = {};
  struct Term {
    int o, q, d;
    float c;
  };
  constexpr Term terms[] = {
      {1, 0, 0, 1.73205080756888f},    {2, 0, 1, 1.73205080756888f},
      {3, 0, 2, 1.73205080756888f},    {4, 1, 2, 1.11803398874989f},
      {4, 3, 0, +1.11803398874989f},   {5, 1, 1, 1.11803398874989f},
      {5, 2, 0, +1.11803398874989f},   {6, 1, 0, -0.645497224367903f},
      {6, 2, 1, +1.29099444873581f},   {6, 3, 2, -0.645497224367903f},
      {7, 2, 2, 1.11803398874989f},    {7, 3, 1, +1.11803398874989f},
      {8, 1, 0, -1.11803398874989f},   {8, 3, 2, +1.11803398874989f},
      {9, 4, 2, 1.08012344973464f},    {9, 8, 0, +1.08012344973464f},
      {10, 4, 1, 0.881917103688197f},  {10, 5, 2, +0.881917103688197f},
      {10, 7, 0, +0.881917103688197f}, {11, 4, 2, -0.278886675511359f},
      {11, 5, 1, +1.11554670204543f},  {11, 6, 0, +0.966091783079296f},
      {11, 8, 0, +0.278886675511359f}, {12, 5, 0, -0.683130051063973f},
      {12, 6, 1, +1.18321595661992f},  {12, 7, 2, -0.683130051063973f},
      {13, 4, 0, -0.278886675511359f}, {13, 6, 2, +0.966091783079296f},
      {13, 7, 1, +1.11554670204543f},  {13, 8, 2, -0.278886675511359f},
      {14, 5, 0, -0.881917103688197f}, {14, 7, 2, +0.881917103688197f},
      {14, 8, 1, +0.881917103688197f}, {15, 4, 0, -1.08012344973464f},
      {15, 8, 2, +1.08012344973464f},
  };
  constexpr int size = sizeof(terms) / sizeof(Term);
#pragma unroll
  for (int i = 0; i < size; i++) {
    auto t = terms[i];
    if (!BW || t.o < 9)
      v[t.o] += (t.c * v[t.q]) * u[t.d];
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    if constexpr (BW)
      ((float4 *)g)[i] = ((const float4 *)grad)[e * 4 + i];
    else
      ((float4 *)out)[e * 4 + i] = ((float4 *)v)[i];
  }
  if constexpr (BW) {
#pragma unroll
    for (int i = size - 1; i >= 0; i--) {
      auto t = terms[i];
      du[t.d] += g[t.o] * (t.c * v[t.q]);
      g[t.q] += t.c * (g[t.o] * u[t.d]);
    }
#pragma unroll
    for (int i = 0; i < 3; i++)
      out[e * 3 + i] = du[i];
  }
}
extern "C" cudaError_t sh_launch(cudaStream_t s, int m, const float *v,
                                 const float *g, float *out) {
  if (g)
    spherical<true><<<(m + 127) / 128, 128, 0, s>>>(m, v, g, out);
  else
    spherical<false><<<(m + 127) / 128, 128, 0, s>>>(m, v, g, out);
  return cudaPeekAtLastError();
}
