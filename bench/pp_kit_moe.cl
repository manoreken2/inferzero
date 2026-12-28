// The expert GEMM's gate pass on XMX in tiles of TM = 16 / 32 / 64 slots (bench/pp_kit.cpp; not used by the engine yet;
// put behind gemm/tile.h.cl). gemm.cl's -DMOE_TILES tile at layout 101 (int8 weights, per-32 scales) with its sums in
// the same order, so the results are the same bit for bit; a tile's weight chunk is read once for TM slots instead of
// once per 16. -DTILE_EMU: DPAS emulated.
#define SG 16
#define TMV (TM / 16)
#define RD8U(p) intel_sub_group_block_read8(p)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gate(__global const uint* restrict wq, __global const uint* restrict wh,
                       __global const char* restrict aq, __global const float* restrict asc,
                       __global float* restrict C, int M, int N, int K, __global const int* restrict tiles,
                       int nt, __global const int* restrict rowmap) {
  const int nsb = K / 256, gc = get_global_id(0) / SG, lane = get_sub_group_local_id();
  for (int t = get_global_id(1); t < nt; t += get_global_size(1)) {
    const int e = tiles[3 * t], r0 = tiles[3 * t + 1], nr = tiles[3 * t + 2], g = e * (N / SG) + gc;
    __global const uint* wqp = wq + (size_t)g * nsb * (64 * SG);
    __global const uint* whp = wh + (size_t)g * nsb * (10 * SG);
    int tok[TMV];  // (this lane's slots' activation rows; past the tile's end its last slot's)
#pragma unroll
    for (int v = 0; v < TMV; ++v) tok[v] = rowmap[r0 + min(16 * v + lane, nr - 1)];
    float res[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) res[m] = 0.0f;
    for (int s = 0; s < nsb; ++s) {
      __global const uint* hp = whp + s * 10 * SG;
      const float d = as_float(intel_sub_group_block_read(hp));
      const uint4 hs = intel_sub_group_block_read4(hp + 2 * SG);
      const uint hsc[4] = {hs.s0, hs.s1, hs.s2, hs.s3};
      float tq[TM];
#pragma unroll
      for (int m = 0; m < TM; ++m) tq[m] = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __global const uint* dp = wqp + (s * 4 + j) * 16 * SG;
        const int8 wl = as_int8(RD8U(dp)), wu = as_int8(RD8U(dp + 8 * SG));
        const short sc0 = (short)(char)(hsc[j] & 0xFF), sc2 = (short)(char)((hsc[j] >> 16) & 0xFF);
#pragma unroll
        for (int v = 0; v < TMV; ++v) {
          const float al = asc[((size_t)s * 8 + 2 * j) * M + tok[v]];
          const float ah = asc[((size_t)s * 8 + 2 * j + 1) * M + tok[v]];
#pragma unroll
          for (int mg = 0; mg < 16; mg += 8) {
            short a[8], b[8];
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              __global const char* rp = aq + (size_t)intel_sub_group_shuffle(tok[v], mg + p) * K + s * 256 + j * 64;
              a[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)rp));
              b[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)(rp + 32)));
            }
            const int8 x = tile_i8_r8(vload8(0, a), wl, (int8)(0)), y = tile_i8_r8(vload8(0, b), wu, (int8)(0));
            const int c0[8] = {x.s0, x.s1, x.s2, x.s3, x.s4, x.s5, x.s6, x.s7};
            const int c1[8] = {y.s0, y.s1, y.s2, y.s3, y.s4, y.s5, y.s6, y.s7};
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              const int m = 16 * v + mg + p;
              tq[m] = fma(intel_sub_group_shuffle(al, mg + p), (float)(c0[p] * sc0),
                          fma(intel_sub_group_shuffle(ah, mg + p), (float)(c1[p] * sc2), tq[m]));
            }
          }
        }
      }
#pragma unroll
      for (int m = 0; m < TM; ++m) res[m] = fma(d, tq[m], res[m]);
    }
#pragma unroll
    for (int m = 0; m < TM; ++m)
      if (m < nr) intel_sub_group_block_write((__global uint*)(C + (size_t)(r0 + m) * N + gc * SG), as_uint(res[m]));
  }
}
