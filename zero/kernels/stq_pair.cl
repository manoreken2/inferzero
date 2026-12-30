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

// z[o] = sum_k inner[o][k] * xr[k] for a matrix whose trellis is `w` (pair-major tiles of rate n halfwords, W16),
// n_in inputs, n_out outputs (both multiples of 16; n_out a multiple of 32 for the band pairs).
// `xr` is the pre-rotated activation (H_128(suh * x)).  Launch with local size 32, global size 32 * (n_out / 32).
__kernel void stq_pair_gemv(__global const uint* w, int w_off, int n, int n_in, int n_out, uint mult, uint rot,
                            uint mask0, uint mask1, uint cw_mask, __global const float* xr, __global float* z) {
  __local uint tw[64];  // the pair's two tiles for one kt: n uint32 words (n <= 64)
  w += w_off;           // the matrix's start inside the expert blob (uint32 words)
  const int band = (int)get_group_id(0);
  const int tid = (int)get_local_id(0);
  const int ot = tid >> 4;  // which tile of the pair (output rows 16 * (2*band + ot) + o)
  const int o = tid & 15;
  const int nw = n >> 1;  // uint32 words in one tile
  const int it = n_in >> 4;
  float acc = 0.0f;
  for (int kt = 0; kt < it; ++kt) {
    const __global uint* base = w + ((size_t)band * (size_t)it + (size_t)kt) * (size_t)n;
    for (int i = tid; i < n; i += 32) tw[i] = base[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    const int tbase = ot * nw;
    const int xbase = kt << 4;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      // The 8 codewords j whose odd weight lands on output o: bits 4-6 = o & 7, bit 1 = o >> 3, bits 0, 2, 3 free.
      const int j = ((o & 7) << 4) | ((o >> 3) << 1) | (p & 1) | ((p & 6) << 1);
      const int e = ((2 * j + 2) * n) >> 4;  // the bit just past the window (tail-biting within n/2 words)
      const int hi = (e - 1) >> 5;
      const int lo = (hi == 0) ? (nw - 1) : (hi - 1);
      const uint a = tw[tbase + lo], b = tw[tbase + hi];
      const ulong v = ((ulong)a << 32) | (ulong)b;
      const uint cw = (uint)(v >> ((hi + 1) * 32 - e)) & cw_mask;
      const uint prod = cw * mult;
      const uint pr = (prod << rot) | (prod >> (32 - rot));
      const float w0 = (float)stq_half_sum_scaled(prod & mask0);
      const float w1 = (float)stq_half_sum_scaled(pr & mask1);
      const int in = (((j >> 2) & 3) << 1) + ((j & 1) << 3);
      acc += w0 * xr[xbase + in] + w1 * xr[xbase + in + 1];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  z[band * 32 + tid] = acc;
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
