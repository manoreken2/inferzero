// The mixture-of-experts prompt GEMM over slot tiles on 8-lane XMX with a wider tile (Alchemist, the Arc 140T;
// zero/gemm/strategies/expert.h moe_gemm, ARC_MOE_XW8=1, 2026-12-08): gemm.cl's -DMOE_TILES (decode_w8's experts
// stacked, moe_scan's 16-slot tiles, the same arguments) with gemm_xw8.cl's loads.
// gemm_x8.cl -DMOE_TILES (ARC_MOE_X8) gives a sub-group one 16-slot tile and one half of a 16-column group (8 columns):
// each token row is read once per 8 columns, and a column's 64 values of a chunk in 16 reads of one word. Here a
// sub-group takes the tile and XW_NC whole 16-column groups (16 * XW_NC columns, 2 * XW_NC DPAS column blocks of 8):
//   - a column group's 64 values of a chunk in 4 block reads of 8 words (gemm_xw8's: lane l gets word w of column l in
//     component 2k and of column 8 + l in 2k + 1, as gemm.cl's layout interleaves them every 16 words);
//   - each token row's word, read once, serves 16 * XW_NC columns.
// The arithmetic is gemm_x8's MOE_TILES in the same order (each 32-block's DPAS sum times its int scale, the per-32
// activation scales' fma into tq over a superblock's 8 blocks, then res = fma(d, tq, res)): bit for bit gemm.cl's DP4a
// tile kernel, checked at start (engine_setup.h xmx_check). Two floats live per (slot, column), so 16 slots x 32
// columns (XW_NC 2) is the widest that fits 256 registers (32 x 32, gemm_xw8's H8R tile, would hold 256 for them alone),
// and only for per-32 scales: layout 100 takes 16 x 16.
// W8 layouts without mins (100, 101), -DACT32, a tile of 16 slots: lane l holds slots l and l + 8 (rows past the tile
// repeat its last slot, as gemm.cl's lanes do).
// -DXW_WGX=2 / 4: that many column sub-groups side by side in a work-group (the host keeps N / (16 * XW_NC) a multiple),
// reading the same tile's rows while they are in L1; each computes what it did alone.
// -DXW_PF=1: the next chunk's weights prefetched (prefetch(), no value read into the sums).
// -DXW_EMU (ARC_XMX_TRY=2): the DPAS as the DP4a dot products the extension's text gives; with -DDBG_NOBCAST
// (ARC_XMX_TRY=3) a wrong one, which the check must refuse.
// Grid: (8 * N / (16 * XW_NC), tile groups), local (8 * XW_WGX, WY).
#define SG 8
#define LS 16  // lanes of the weight layout (gemm.cl's)
#define TM 16
#ifndef XW_NC
#define XW_NC 2
#endif
// (ocloc 26.40 at 256 registers, arl-h and dg2-g10, 2026-12-08: layout 101 (per-32 scales) XW_NC 1 and 2 no spill,
//  4 spills 653; layout 100 (per-16 scales, four DPAS a chunk) 1 no spill, 2 spills 210. The spilling forms are refused.
//  Registers in use (distinct GRFs in the disassembly): 101 NC 2 241, 101 NC 1 228, 100 NC 1 230 of 256. The DPAS
//  emulation (XW_EMU, ARC_XMX_TRY=2, a test on GPUs without XMX) at NC 2: no spill with ocloc 26.40 on mtl-h, 160 bytes
//  with the laptop's own driver: the test's speed only)
#if XW_NC != 1 && XW_NC != 2
#error "XW_NC must be 1 or 2"
#endif
#if XW_NC == 2 && QTYPE == 100
#error "moe_xw8: layout 100 (per-16 scales) at XW_NC 1 only (2 spills)"
#endif
#ifndef XW_WGX
#define XW_WGX 1
#endif
#if XW_WGX != 1 && XW_WGX != 2 && XW_WGX != 4
#error "XW_WGX must be 1, 2 or 4"
#endif
#ifndef XW_PF
#define XW_PF 0
#endif
#define NH (2 * XW_NC)  // DPAS column blocks of 8
#define TMV (TM / SG)
#if QTYPE == 100 || QTYPE == 101
#define SC32 (QTYPE & 1)
#define HDR 10
#else
#error "moe_xw8: W8 layouts 100 / 101 only"
#endif
#ifndef ACT32
#error "moe_xw8: per-32 activation scales (-DACT32)"
#endif
#ifdef MOE_SITU
#error "moe_xw8: no situ form (Inkling 2's up pass stays on gemm_x8 / DP4a)"
#endif
#define BCAST(x, i) intel_sub_group_shuffle((x), (i))
#define MULS(x, sc) ((x) * (short)(sc))
#define SBYTE(u, k) ((int)(char)(((u) >> (8 * (k))) & 0xFF))

#ifdef XW_EMU
#ifdef DBG_NOBCAST
#define XA(x, w) (x)
#else
#define XA(x, w) BCAST(x, w)
#endif
inline int xm_row(uint a, int8 b, int acc) {
  acc += dot_4x8packed_ss_int(XA(a, 0), (uint)b.s0);
  acc += dot_4x8packed_ss_int(XA(a, 1), (uint)b.s1);
  acc += dot_4x8packed_ss_int(XA(a, 2), (uint)b.s2);
  acc += dot_4x8packed_ss_int(XA(a, 3), (uint)b.s3);
  acc += dot_4x8packed_ss_int(XA(a, 4), (uint)b.s4);
  acc += dot_4x8packed_ss_int(XA(a, 5), (uint)b.s5);
  acc += dot_4x8packed_ss_int(XA(a, 6), (uint)b.s6);
  acc += dot_4x8packed_ss_int(XA(a, 7), (uint)b.s7);
  return acc;
}
inline int8 xm_mad(int8 a, int8 b, int8 c) {
  return (int8)(xm_row((uint)a.s0, b, c.s0), xm_row((uint)a.s1, b, c.s1), xm_row((uint)a.s2, b, c.s2),
                xm_row((uint)a.s3, b, c.s3), xm_row((uint)a.s4, b, c.s4), xm_row((uint)a.s5, b, c.s5),
                xm_row((uint)a.s6, b, c.s6), xm_row((uint)a.s7, b, c.s7));
}
#else
#define xm_mad(a, b, c) intel_sub_group_i8_i8_matrix_mad_k32((a), (b), (c))
#endif

__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_xw8(__global const uint* restrict wq, __global const uint* restrict wh,
                      __global const char* restrict aq, __global const float* restrict asc,
                      __global const ushort* restrict absum, __global float* restrict C,
                      int M, int N, int K, int ldc, int accumulate, __global const int* restrict tiles,
                      __global const int* restrict tstart, int e0, int e1, __global const int* restrict rowmap,
                      int use_map, __global const float* restrict rowscale, int use_scale) {
  const int nsb = K / 256, lane = get_sub_group_local_id();
  // (this sub-group's first 16-column group: XW_NC of them side by side)
  const int gx = (int)get_global_id(0) / SG, gc0 = gx * XW_NC, t_end = tstart[e1];
  for (int t = tstart[e0] + get_global_id(1); t < t_end; t += get_global_size(1)) {
    const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
    int rl[TMV], tokl[TMV];  // (slots lane and lane + 8)
#pragma unroll
    for (int v = 0; v < TMV; ++v) {
      rl[v] = r0 + min(lane + SG * v, nr - 1);
      tokl[v] = use_map ? rowmap[rl[v]] : rl[v];
    }
    // column group c of this sub-group in the stacked decoded experts
    const size_t g0 = (size_t)(e - e0) * (N / LS) + gc0;
    __global const uint* wqp = wq + g0 * nsb * (4 * 16 * LS);
    __global const uint* whp = wh + g0 * nsb * (HDR * LS);

    float res[NH][TM];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
      for (int m = 0; m < TM; ++m) res[h][m] = 0.0f;

    for (int s = 0; s < nsb; ++s) {
      // the superblock's scale of each column block (half h & 1 of column group h / 2)
      float d[NH];
#pragma unroll
      for (int h = 0; h < NH; ++h)
        d[h] = as_float(intel_sub_group_block_read(whp + ((size_t)(h / 2) * nsb + s) * HDR * LS + (h & 1) * SG));
      float tq[NH][TM];
#pragma unroll
      for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int m = 0; m < TM; ++m) tq[h][m] = 0.0f;

      // (the chunks not unrolled: one chunk's operands live at a time; XW_NC 2 spilled with them unrolled)
#pragma unroll 1
      for (int j = 0; j < 4; ++j) {
        float avl[TMV], avh[TMV];
#pragma unroll
        for (int v = 0; v < TMV; ++v) {
          avl[v] = asc[((size_t)s * 8 + 2 * j) * M + tokl[v]];
          avh[v] = asc[((size_t)s * 8 + 2 * j + 1) * M + tokl[v]];
        }
        // this chunk's values 0..31 and 32..63 of the tile's 16 slot rows: a lane's word is 4 values of a row, read once
        // for every column of the sub-group
        int8 al[TMV], ah[TMV];
#pragma unroll
        for (int v = 0; v < TMV; ++v) {
#define XROW(p, o) intel_sub_group_block_read((__global const uint*)(aq + (size_t)BCAST(tokl[v], (p)) * K + s * 256 + j * 64 + (o)))
          al[v] = as_int8((uint8)(XROW(0, 0), XROW(1, 0), XROW(2, 0), XROW(3, 0), XROW(4, 0), XROW(5, 0), XROW(6, 0), XROW(7, 0)));
          ah[v] = as_int8((uint8)(XROW(0, 32), XROW(1, 32), XROW(2, 32), XROW(3, 32), XROW(4, 32), XROW(5, 32), XROW(6, 32), XROW(7, 32)));
#undef XROW
        }
        // one column group at a time: its chunk of weights (values 0..31 lo, 32..63 hi of its two column blocks)
#pragma unroll
        for (int c = 0; c < XW_NC; ++c) {
          __global const uint* dp = wqp + ((size_t)c * nsb * 4 + s * 4 + j) * (16 * LS);
          const uint8 q0 = intel_sub_group_block_read8(dp), q1 = intel_sub_group_block_read8(dp + 64),
                      q2 = intel_sub_group_block_read8(dp + 128), q3 = intel_sub_group_block_read8(dp + 192);
          int8 lo[2], hi[2];
          lo[0] = as_int8((uint8)(q0.s0, q0.s2, q0.s4, q0.s6, q1.s0, q1.s2, q1.s4, q1.s6));
          lo[1] = as_int8((uint8)(q0.s1, q0.s3, q0.s5, q0.s7, q1.s1, q1.s3, q1.s5, q1.s7));
          hi[0] = as_int8((uint8)(q2.s0, q2.s2, q2.s4, q2.s6, q3.s0, q3.s2, q3.s4, q3.s6));
          hi[1] = as_int8((uint8)(q2.s1, q2.s3, q2.s5, q2.s7, q3.s1, q3.s3, q3.s5, q3.s7));
#if XW_PF & 1
          {  // (the next chunk's 1 KB of this column group, 128 bytes a lane)
            const int nx = s * 4 + j + 1;
            if (nx < nsb * 4) prefetch(wqp + ((size_t)c * nsb * 4 + nx) * (16 * LS) + lane * 32, 32);
          }
#endif
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int h = 2 * c + hh;
          // (this chunk's word of int scales: per 16, bytes 0..3; per 32, bytes 0 and 2)
          const uint hsc = intel_sub_group_block_read(whp + ((size_t)c * nsb + s) * HDR * LS + (2 + j) * LS + hh * SG);
          const int sc0 = SBYTE(hsc, 0), sc1 = SBYTE(hsc, 1), sc2 = SBYTE(hsc, 2), sc3 = SBYTE(hsc, 3);
#pragma unroll
        for (int mg = 0; mg < TM; mg += 8) {
          {
            const int8 A0 = al[mg / SG], A1 = ah[mg / SG], L = lo[hh], H = hi[hh];
            int c0[8], c1[8];
#if SC32
            {
              const int8 r0 = xm_mad(A0, L, (int8)(0)), r1 = xm_mad(A1, H, (int8)(0));
              vstore8(r0, 0, c0);
              vstore8(r1, 0, c1);
            }
#else
            int c2[8], c3[8];
            {
              // (per-16 scales: each half of a 32-block alone, the other half's weights zero)
              const int8 r0 = xm_mad(A0, (int8)(L.s0, L.s1, L.s2, L.s3, 0, 0, 0, 0), (int8)(0));
              const int8 r1 = xm_mad(A0, (int8)(0, 0, 0, 0, L.s4, L.s5, L.s6, L.s7), (int8)(0));
              const int8 r2 = xm_mad(A1, (int8)(H.s0, H.s1, H.s2, H.s3, 0, 0, 0, 0), (int8)(0));
              const int8 r3 = xm_mad(A1, (int8)(0, 0, 0, 0, H.s4, H.s5, H.s6, H.s7), (int8)(0));
              vstore8(r0, 0, c0);
              vstore8(r1, 0, c1);
              vstore8(r2, 0, c2);
              vstore8(r3, 0, c3);
            }
#endif
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              const int m = mg + p;
#if SC32
              const int plo = MULS(c0[p], sc0), phi = MULS(c1[p], sc2);
#else
              const int plo = MULS(c0[p], sc0) + MULS(c1[p], sc1), phi = MULS(c2[p], sc2) + MULS(c3[p], sc3);
#endif
              tq[h][m] = fma(BCAST(avl[m / SG], m % SG), (float)plo, fma(BCAST(avh[m / SG], m % SG), (float)phi, tq[h][m]));
            }
          }
        }  // (token groups)
        }  // (column blocks)
        }  // (column groups)
      }  // (chunks)
#pragma unroll
      for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int m = 0; m < TM; ++m) res[h][m] = fma(d[h], tq[h][m], res[h][m]);
    }

    float rsc[TMV];
#pragma unroll
    for (int v = 0; v < TMV; ++v) rsc[v] = use_scale ? rowscale[rl[v]] : 1.0f;
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m >= nr) break;
        __global uint* cp = (__global uint*)(C + (size_t)(r0 + m) * ldc + (size_t)(gc0 + h / 2) * LS + (h & 1) * SG);
        float v = res[h][m] * BCAST(rsc[m / SG], m % SG);
        if (accumulate == 1) {
          v += as_float(intel_sub_group_block_read(cp));
        } else if (accumulate == 2) {  // fused SwiGLU: C holds the gate projection, v the up projection
          const float gt = as_float(intel_sub_group_block_read(cp));
          v *= gt / (1.0f + exp(-gt));
        }
        intel_sub_group_block_write(cp, as_uint(v));
      }
  }  // (the tiles)
}
