// STQ-Trellis PAIR1 (basalt .basalt packs) on the GPU: the 128-wide rotation (H_128), the PAIR1 decode-and-dot GEMV, the
// clamped SwiGLU and the routed experts' weighted sum.  The format and the reference are src/stq_pair.h; the weight
// layout is basalt's STQ PAIR1 v8 (pair-major [OT/2][IT][2][n] u16 tiles, one codeword -> two fp16 weights, scale 4096).
//
// stq_pair_gemv: one work-group of 32 work-items per pair of 16-output tiles (32 output rows, band = r / 32).  Work-item
// tid = 16 * (tile parity) + o computes output row 16 * nt + o over the whole K range; each of its 8 codewords decodes
// two weights (inputs in, in + 1 for that output), read from the tile pair staged in local memory (n uint32 words, at
// most 256 B).  No 65536-entry table: the decode is the mult / mask / rotate / fp16 arithmetic of the codebook.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define STQ_HAD 128

inline half stq_half_sum_scaled(uint h) {
  const half lo = as_half((ushort)(h & 0xffffu));
  const half hi = as_half((ushort)(h >> 16));
  const half s = lo + hi;
  return s * as_half((ushort)0x6c00u);  // * 4096.0h, one fp16 rounding
}

// mode 0: out = H_128(scale_bits * in)  (activation prep for a matrix; scale = suh)
// mode 1: out = scale_bits * H_128(in)  (output finish; scale = svh)
// One work-group of 128 work-items per 128-value block, in place in a 512-byte local array.
__kernel void stq_rot128(__global const float* in, __global const uint* scale_bits, int x_off, int scale_off, int n,
                         int mode, __global float* out) {
  __local float buf[STQ_HAD];
  const int base = (int)get_group_id(0) * STQ_HAD;  // (the grid is n / 128 groups of 128 work-items; n % 128 == 0)
  const int t = (int)get_local_id(0);
  __global const half* sc = (__global const half*)scale_bits;
  const float s = (float)sc[scale_off + base + t];
  float v = mode == 0 ? in[x_off + base + t] * s : in[x_off + base + t];
  for (int d = 64; d >= 1; d >>= 1) {
    buf[t] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float p = buf[t ^ d];
    barrier(CLK_LOCAL_MEM_FENCE);
    v = (t & d) ? (p - v) : (v + p);
  }
  v *= 0.08838834764831845f;  // 1 / sqrt(128)
  out[base + t] = mode == 0 ? v : v * s;
}

// Batched form of the rotation for prompt tokens: row r (0..count-1) reads (gather: jobs[base + r]'s token row,
// else contiguous row r) of `in` with in_stride floats and writes row r of `out` with out_stride floats.
// Grid (n, count), local (128, 1).  Same arithmetic as stq_rot128.
__kernel void stq_rot128_rows(__global const float* in, __global const uint* scale_bits, int scale_off, int n,
                              int mode, __global float* out, int in_stride, int out_stride, int gather,
                              __global const uint* jobs, int job_base, int count) {
  const int r = (int)get_group_id(1);
  if (r >= count) return;
  __local float buf[STQ_HAD];
  const int base = (int)get_group_id(0) * STQ_HAD;
  const int t = (int)get_local_id(0);
  __global const half* sc = (__global const half*)scale_bits;
  const float s = (float)sc[scale_off + base + t];
  const int row = gather ? (int)jobs[(job_base + r) * 4] : r;
  const int off = row * in_stride + base + t;
  float v = mode == 0 ? in[off] * s : in[off];
  for (int d = 64; d >= 1; d >>= 1) {
    buf[t] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float p = buf[t ^ d];
    barrier(CLK_LOCAL_MEM_FENCE);
    v = (t & d) ? (p - v) : (v + p);
  }
  v *= 0.08838834764831845f;
  out[r * out_stride + base + t] = mode == 0 ? v : v * s;
}

// z[o] = sum_k inner[o][k] * xr[k] for a matrix whose trellis is `w` (pair-major tiles of rate n halfwords, W16),
// n_in inputs, n_out outputs (both multiples of 16; n_out a multiple of 32 for the band pairs).
// `xr` is the pre-rotated activation (H_128(suh * x)).  STQ_BANDS band pairs share one work-group (local size
// 32 * STQ_BANDS; global size 32 * ceil((n_out / 32) / STQ_BANDS)); STQ_BANDS=1 is the original 32-work-item form.
// Each band keeps its own tw tile and the same per-output arithmetic order, so every result is bit for bit the same.
#ifndef STQ_BANDS
#define STQ_BANDS 1
#endif
#ifndef STQ_DB
#define STQ_DB 0
#endif
__kernel void stq_pair_gemv(__global const uint* w, int w_off, int n, int n_in, int n_out, uint mult, uint rot,
                            uint mask0, uint mask1, uint cw_mask, __global const float* xr, __global float* z) {
  __local uint tw[STQ_BANDS * 64 * (STQ_DB ? 2 : 1)];  // each band's tiles for one kt (two when double buffered)
  w += w_off;                       // the matrix's start inside the expert blob (uint32 words)
  const int tid = (int)get_local_id(0);
  const int sub = tid >> 5;  // which band pair in this work-group
  const int lane = tid & 31;
  const int band = (int)get_group_id(0) * STQ_BANDS + sub;
  const bool active = band < (n_out >> 5);
  const int ot = lane >> 4;  // which tile of the pair (output rows 16 * (2*band + ot) + o)
  const int o = lane & 15;
  const int nw = n >> 1;  // uint32 words in one tile
  const int it = n_in >> 4;
  __local uint* mytw = tw + sub * 64 * (STQ_DB ? 2 : 1);
  float acc = 0.0f;
#if STQ_DB
  if (active) {
    const __global uint* base = w + ((size_t)band * (size_t)it) * (size_t)n;
    for (int i = lane; i < n; i += 32) mytw[i] = base[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int kt = 0; kt < it; ++kt) {
    __local uint* cur = mytw + (kt & 1) * 64;
    if (kt + 1 < it && active) {
      const __global uint* base = w + ((size_t)band * (size_t)it + (size_t)(kt + 1)) * (size_t)n;
      __local uint* nxt = mytw + ((kt + 1) & 1) * 64;
      for (int i = lane; i < n; i += 32) nxt[i] = base[i];
    }
    if (active) {
      const int tbase = ot * nw;
      const int xbase = kt << 4;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int j = ((o & 7) << 4) | ((o >> 3) << 1) | (p & 1) | ((p & 6) << 1);
        const int e = ((2 * j + 2) * n) >> 4;
        const int hi = (e - 1) >> 5;
        const int lo = (hi == 0) ? (nw - 1) : (hi - 1);
        const uint a = cur[tbase + lo], b = cur[tbase + hi];
        const ulong v = ((ulong)a << 32) | (ulong)b;
        const uint cw = (uint)(v >> ((hi + 1) * 32 - e)) & cw_mask;
        const uint prod = cw * mult;
        const uint pr = (prod << rot) | (prod >> (32 - rot));
        const float w0 = (float)stq_half_sum_scaled(prod & mask0);
        const float w1 = (float)stq_half_sum_scaled(pr & mask1);
        const int in = (((j >> 2) & 3) << 1) + ((j & 1) << 3);
        acc += w0 * xr[xbase + in] + w1 * xr[xbase + in + 1];
      }
    }
    if (kt + 1 < it) barrier(CLK_LOCAL_MEM_FENCE);
  }
#else
  for (int kt = 0; kt < it; ++kt) {
    if (active) {
      const __global uint* base = w + ((size_t)band * (size_t)it + (size_t)kt) * (size_t)n;
      for (int i = lane; i < n; i += 32) mytw[i] = base[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active) {
      const int tbase = ot * nw;
      const int xbase = kt << 4;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        // The 8 codewords j whose odd weight lands on output o: bits 4-6 = o & 7, bit 1 = o >> 3, bits 0, 2, 3 free.
        const int j = ((o & 7) << 4) | ((o >> 3) << 1) | (p & 1) | ((p & 6) << 1);
        const int e = ((2 * j + 2) * n) >> 4;  // the bit just past the window (tail-biting within n/2 words)
        const int hi = (e - 1) >> 5;
        const int lo = (hi == 0) ? (nw - 1) : (hi - 1);
        const uint a = mytw[tbase + lo], b = mytw[tbase + hi];
        const ulong v = ((ulong)a << 32) | (ulong)b;
        const uint cw = (uint)(v >> ((hi + 1) * 32 - e)) & cw_mask;
        const uint prod = cw * mult;
        const uint pr = (prod << rot) | (prod >> (32 - rot));
        const float w0 = (float)stq_half_sum_scaled(prod & mask0);
        const float w1 = (float)stq_half_sum_scaled(pr & mask1);
        const int in = (((j >> 2) & 3) << 1) + ((j & 1) << 3);
        acc += w0 * xr[xbase + in] + w1 * xr[xbase + in + 1];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#endif
  if (active) z[band * 32 + lane] = acc;
}

// Batched GEMV for prompt tiles: the same matrix and decode as stq_pair_gemv, but each work-group decodes the
// trellis once per kt and applies the decoded weights to `count` token rows of xr (row stride n_in), writing z
// (row stride n_out).  count <= STQ_TB (a multiple of 4).  The x tile is staged transposed in local memory
// ([input][token]) once per kt, so the four tokens of each float4 are contiguous and the accumulator update is a
// float4 expression.  STQ_BANDS band pairs share one work-group and the staged x tile (local size
// 32 * STQ_BANDS; global size 32 * ceil((n_out / 32) / STQ_BANDS)); STQ_BANDS=1 is the original form.  Same
// arithmetic order per token as stq_pair_gemv, so every result is bit for bit the same.
#ifndef STQ_TB
#define STQ_TB 16
#endif
__kernel void stq_pair_gemm(__global const uint* w, int w_off, int n, int n_in, int n_out, uint mult, uint rot,
                            uint mask0, uint mask1, uint cw_mask, __global const float* xr, __global float* z,
                             int count) {
  __local uint tw[STQ_BANDS * 64 * (STQ_DB ? 2 : 1)];
  __local float xs[16 * STQ_TB * (STQ_DB ? 2 : 1)];
  w += w_off;
  const int wid = (int)get_local_id(0);
  const int sub = wid >> 5;
  const int tid = wid & 31;
  const int band = (int)get_group_id(0) * STQ_BANDS + sub;
  const bool active = band < (n_out >> 5);
  const int ot = tid >> 4;
  const int o = tid & 15;
  const int nw = n >> 1;
  const int it = n_in >> 4;
  __local uint* mytw = tw + sub * 64 * (STQ_DB ? 2 : 1);
  float4 acc[STQ_TB / 4];
#pragma unroll
  for (int q = 0; q < STQ_TB / 4; ++q) acc[q] = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
#if STQ_DB
  if (active) {
    const __global uint* base = w + ((size_t)band * (size_t)it) * (size_t)n;
    for (int i = tid; i < n; i += 32) mytw[i] = base[i];
  }
  for (int idx = wid; idx < 16 * STQ_TB; idx += 32 * STQ_BANDS) {
    const int t = idx % STQ_TB;
    const int in = idx / STQ_TB;
    xs[idx] = t < count ? xr[t * n_in + in] : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int kt = 0; kt < it; ++kt) {
    __local uint* cur = mytw + (kt & 1) * 64;
    __local float* xcur = xs + (kt & 1) * (16 * STQ_TB);
    if (kt + 1 < it) {
      if (active) {
        const __global uint* base = w + ((size_t)band * (size_t)it + (size_t)(kt + 1)) * (size_t)n;
        __local uint* nxt = mytw + ((kt + 1) & 1) * 64;
        for (int i = tid; i < n; i += 32) nxt[i] = base[i];
      }
      const int xbase = (kt + 1) << 4;
      __local float* xnext = xs + ((kt + 1) & 1) * (16 * STQ_TB);
      for (int idx = wid; idx < 16 * STQ_TB; idx += 32 * STQ_BANDS) {
        const int t = idx % STQ_TB;
        const int in = idx / STQ_TB;
        xnext[idx] = t < count ? xr[t * n_in + xbase + in] : 0.0f;
      }
    }
    if (active) {
      const int tbase = ot * nw;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int j = ((o & 7) << 4) | ((o >> 3) << 1) | (p & 1) | ((p & 6) << 1);
        const int e = ((2 * j + 2) * n) >> 4;
        const int hi = (e - 1) >> 5;
        const int lo = (hi == 0) ? (nw - 1) : (hi - 1);
        const uint a = cur[tbase + lo], b = cur[tbase + hi];
        const ulong v = ((ulong)a << 32) | (ulong)b;
        const uint cw = (uint)(v >> ((hi + 1) * 32 - e)) & cw_mask;
        const uint prod = cw * mult;
        const uint pr = (prod << rot) | (prod >> (32 - rot));
        const float w0 = (float)stq_half_sum_scaled(prod & mask0);
        const float w1 = (float)stq_half_sum_scaled(pr & mask1);
        const int in = (((j >> 2) & 3) << 1) + ((j & 1) << 3);
#pragma unroll
        for (int q = 0; q < STQ_TB / 4; ++q) {
          const float4 xv = vload4(0, &xcur[in * STQ_TB + 4 * q]);
          const float4 yv = vload4(0, &xcur[(in + 1) * STQ_TB + 4 * q]);
          acc[q] += w0 * xv + w1 * yv;
        }
      }
    }
    if (kt + 1 < it) barrier(CLK_LOCAL_MEM_FENCE);
  }
#else
  for (int kt = 0; kt < it; ++kt) {
    if (active) {
      const __global uint* base = w + ((size_t)band * (size_t)it + (size_t)kt) * (size_t)n;
      for (int i = tid; i < n; i += 32) mytw[i] = base[i];
    }
    const int xbase = kt << 4;
    for (int idx = wid; idx < 16 * STQ_TB; idx += 32 * STQ_BANDS) {
      const int t = idx % STQ_TB;
      const int in = idx / STQ_TB;
      xs[idx] = t < count ? xr[t * n_in + xbase + in] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active) {
      const int tbase = ot * nw;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int j = ((o & 7) << 4) | ((o >> 3) << 1) | (p & 1) | ((p & 6) << 1);
        const int e = ((2 * j + 2) * n) >> 4;
        const int hi = (e - 1) >> 5;
        const int lo = (hi == 0) ? (nw - 1) : (hi - 1);
        const uint a = mytw[tbase + lo], b = mytw[tbase + hi];
        const ulong v = ((ulong)a << 32) | (ulong)b;
        const uint cw = (uint)(v >> ((hi + 1) * 32 - e)) & cw_mask;
        const uint prod = cw * mult;
        const uint pr = (prod << rot) | (prod >> (32 - rot));
        const float w0 = (float)stq_half_sum_scaled(prod & mask0);
        const float w1 = (float)stq_half_sum_scaled(pr & mask1);
        const int in = (((j >> 2) & 3) << 1) + ((j & 1) << 3);
#pragma unroll
        for (int q = 0; q < STQ_TB / 4; ++q) {
          const float4 xv = vload4(0, &xs[in * STQ_TB + 4 * q]);
          const float4 yv = vload4(0, &xs[(in + 1) * STQ_TB + 4 * q]);
          acc[q] += w0 * xv + w1 * yv;
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#endif
  if (!active) return;
#pragma unroll
  for (int q = 0; q < STQ_TB / 4; ++q) {
    const float4 a = acc[q];
    const int t0 = 4 * q;
    if (t0 + 0 < count) z[(t0 + 0) * n_out + band * 32 + tid] = a.x;
    if (t0 + 1 < count) z[(t0 + 1) * n_out + band * 32 + tid] = a.y;
    if (t0 + 2 < count) z[(t0 + 2) * n_out + band * 32 + tid] = a.z;
    if (t0 + 3 < count) z[(t0 + 3) * n_out + band * 32 + tid] = a.w;
  }
}

// Clamped SwiGLU (DeepSeek-V4.1: gate capped above at limit, up clamped to [-limit, limit]) before silu(gate) * up.
__kernel void stq_swiglu(__global const float* g, __global const float* u, int n, float limit, __global float* out) {
  const int i = (int)get_global_id(0);
  if (i >= n) return;
  float gg = g[i], uu = u[i];
  if (limit > 0.0f) {
    gg = fmin(gg, limit);
    uu = fmax(fmin(uu, limit), -limit);
  }
  out[i] = (gg / (1.0f + exp(-gg))) * uu;
}

// out = add ? out + w * x : w * x  (the routed experts' weighted sum into the FFN output).
__kernel void stq_axpy(__global float* out, __global const float* x, int out_off, int n, float w, int add) {
  const int i = (int)get_global_id(0);
  if (i >= n) return;
  const float v = w * x[i];
  out[out_off + i] = add ? out[out_off + i] + v : v;
}

// Batched form of stq_axpy for prompt tiles: descriptor word 1 of jobs[job_base + t] is the output slot in `out`
// (my_), word 2 its routing weight (float bits); x holds count rows of n floats.  Grid (n, count), local (256, 1).
__kernel void stq_axpy_jobs(__global float* out, __global const float* x, __global const uint* jobs, int job_base,
                            int n) {
  const int j = (int)get_global_id(0);
  const int t = (int)get_global_id(1);
  if (j >= n) return;
  const int slot = (int)jobs[(job_base + t) * 4 + 1];
  const float w = as_float(jobs[(job_base + t) * 4 + 2]);
  out[slot * n + j] = w * x[t * n + j];
}
