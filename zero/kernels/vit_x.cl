// The vision / audio encoders' f16 product on XMX (zero/gemm/strategies/f16.h, ARC_VIT_XMX): ops_vit.cl's vit_gemm_f16
// with its products as f16 DPAS, whose sums stay in f32 over the whole row. The weights are the file's f16 values as
// they are; the f32 input rows are rounded to f16 here, each row times a power of two that puts its largest value in
// [512, 1024): nothing overflows, and values down to 1 / 8,000,000 of it keep f16's 11 bits. Not bit-identical to
// vit_gemm_f16 (f32 inputs, one fma after another): KL-checked.
// -DVX_LANES=16 (the B-series, Xe2 / Xe3 iGPUs, the Max) or 8 (Alchemist, the 140T): the sub-group its DPAS takes.
// -DTILE_EMU: the DPAS emulated with shuffles (gemm/tile.h.cl, put in front), for tests on GPUs without XMX.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifndef VX_LANES
#define VX_LANES 16
#endif
#ifndef VX_TM
#define VX_TM 32  // rows a sub-group: VX_TM / 8 accumulators
#endif
#define VX_NA (VX_TM / 8)

// 8 rows x 16 values (a) times the lanes' columns (b: 8 pairs of values) added to acc (gemm/tile.h.cl): lane l of a
// holds value l of each row (16 lanes), or values 2l and 2l + 1 (8 lanes)
#if VX_LANES == 16
typedef short8 vx_a;
#define vx_mad tile_f16_r8
#else
typedef int8 vx_a;
#define vx_mad tile_f16_sg8
#endif

// Rows r0 .. of A [][lda] (K values each) as f16 into P, in blocks of 8 rows x 16 values (a DPAS operand is one block
// read), and each row's scale back to its size into rs. Rows from M_valid on are zeros. A sub-group a row.
// grid (16 x 8, rows / 8), local (16 x 8, 1): rows a multiple of 8
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void vit_pack_x(__global const float* A, int lda, int K, int M_valid, __global half* P, __global float* rs) {
  const int r = get_sub_group_id(), m = get_group_id(1) * 8 + r, lane = get_sub_group_local_id();
  __global const float* a = A + (size_t)m * lda;
  __global half* p = P + (size_t)get_group_id(1) * 8 * K + r * 16;
  const bool valid = m < M_valid;
  float mx = 0.0f;
  if (valid)
    for (int k = 0; k < K; k += 16)
      mx = fmax(mx, fabs(as_float(intel_sub_group_block_read((__global const uint*)(a + k)))));
  mx = sub_group_reduce_max(mx);
  // (a row of zeros, or one with an infinity or NaN: as it is)
  const int e = mx > 0.0f && isfinite(mx) ? 9 - ilogb(mx) : 0;
  const float up = ldexp(1.0f, clamp(e, -126, 126));
  if (lane == 0) rs[m] = 1.0f / up;
  for (int k = 0; k < K; k += 16) {
    const float v = valid ? as_float(intel_sub_group_block_read((__global const uint*)(a + k))) * up : 0.0f;
    intel_sub_group_block_write_us((__global ushort*)(p + (size_t)k * 8), as_ushort(convert_half_rte(v)));
  }
}

// C[m][c_off + n] (+)= sum_k A[m][k] * W[n][k] for rows m < M_valid, from vit_pack_x's P and rs. Lane = column; VX_TM
// rows a sub-group, the sub-groups of a work-group share the weight columns through L1. K a multiple of 16.
// grid (N, rows / VX_TM), local (a multiple of VX_LANES, WGY)
__attribute__((intel_reqd_sub_group_size(VX_LANES)))
__kernel void vit_gemm_x(__global const half* P, __global const float* rs, __global const half* W, int K,
                         __global float* C, int ldc, int c_off, int acc, int M_valid) {
  const int n = get_global_id(0), n0 = n - (int)get_sub_group_local_id(), t = get_global_id(1), m0 = t * VX_TM;
  float8 s[VX_NA];
#pragma unroll
  for (int i = 0; i < VX_NA; ++i) s[i] = (float8)(0.0f);
  __global const int* w = (__global const int*)(W + (size_t)n * K);
  __global const half* p = P + (size_t)m0 * K;
  for (int k = 0; k < K; k += 16) {
    const int8 b = vload8(0, w + k / 2);
#pragma unroll
    for (int i = 0; i < VX_NA; ++i) {
      __global const half* pi = p + (size_t)i * 8 * K + k * 8;
#if VX_LANES == 16
      const vx_a a = as_short8(intel_sub_group_block_read_us8((__global const ushort*)pi));
#else
      // (8 lanes: a row of 16 halves is 8 uints, lane l values 2l, 2l + 1)
      const vx_a a = as_int8(intel_sub_group_block_read8((__global const uint*)pi));
#endif
      s[i] = vx_mad(a, b, s[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < VX_NA; ++i) {
    const float v[8] = {s[i].s0, s[i].s1, s[i].s2, s[i].s3, s[i].s4, s[i].s5, s[i].s6, s[i].s7};
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int m = m0 + 8 * i + r;
      if (m >= M_valid) break;
      __global uint* c = (__global uint*)(C + (size_t)m * ldc + c_off + n0);
      const float x = v[r] * rs[m];
      intel_sub_group_block_write(c, as_uint(acc ? as_float(intel_sub_group_block_read(c)) + x : x));
    }
  }
}
