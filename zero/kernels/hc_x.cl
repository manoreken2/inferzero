// The hyper-connection mixers of a prompt chunk (Qwen4 only: Flash Next's low rank pads to two superblocks), the up
// projection and the gated mean in one launch (zero/gemm/strategies/mixer.h, ARC_HC_UPMIX): a file of its own, so the
// ops parts' caches stay.
//
// Before: the up GEMM wrote the gates ([M][HC * E] floats, 32 KB a token with Qwen4), its second pass read and wrote
// them again, and hc_gate_mean_quant (ops_flashnext.cl) read them.
// Here a sub-group computes the gates of its 16 values of all HC streams in registers and adds each stream to the mean
// at once, so the gates never go to memory.
//
// Bit for bit the separate launches' (gemm.cl QTYPE 8 or hc_gemm_q8s, then hc_gate_mean_quant): the integer sums are
// exact, and the scales are applied with the same expressions in the same order. The mean's int8 rows are
// left to hc_gate_mean_quant -DHC_MEAN.
//
// Options: -DHX_TM=8 / 16 / 32 tokens a sub-group; -DHX_XMX: the int8 products on 16-lane DPAS (with -DTILE_EMU
// emulated, test_hc's check), else DP4a;
// -DHX_Q8S: the rows engine_load.h hc_q8s_rows writes (an f32 scale per 16 values, 320 bytes), else the W8 form of
// Q8_0 (gemm.cl QTYPE 8: 16 columns interleaved, a scale per 32 values); -DHX_CHAIN: the second pass's products
// added to the first pass's sum one by one (hc_gemm_q8s on a two-pass model), else summed alone and then added.
// K, the up projection's inputs, is one superblock (256).
#define SG 16
#ifndef HX_TM
#define HX_TM 32
#endif
#define HX_T8 (HX_TM / 8)  // 8-row tiles
#ifndef HX_JLOOP
#define HX_JLOOP __attribute__((opencl_unroll_hint(1)))
#endif
#define HX_BCAST(x, i) intel_sub_group_shuffle((x), (i))

// the int8 sums of 8 rows (component r = row r) x 16 columns (lanes) over one 64-value chunk. lo / hi: the columns'
// values 0..31 and 32..63. Per 32 values: c[0], c[1]; with HX_Q8S per 16: c[0..3]. The rows are kept as 8-wide vectors,
// not arrays of rows: the compiler left the loops over those rolled and put them in private memory
#ifdef HX_Q8S
#define HX_NC 4
#else
#define HX_NC 2
#endif
#ifdef HX_XMX
#define HX_ROW(p, o) \
  as_short(intel_sub_group_block_read_us((__global const ushort*)(a + (size_t)(m0 + (p)) * 256 + (o))))
#define HX_ROWS(o) (short8)(HX_ROW(0, o), HX_ROW(1, o), HX_ROW(2, o), HX_ROW(3, o), \
                            HX_ROW(4, o), HX_ROW(5, o), HX_ROW(6, o), HX_ROW(7, o))
inline void hx_sums(__global const char* a, int m0, const uint8 lo, const uint8 hi, float8* c) {
  const short8 al = HX_ROWS(0), ah = HX_ROWS(32);
#ifdef HX_Q8S  // (each half of a 32-value block alone, the other half's weights zero)
  const uint4 z = (uint4)(0u);
  c[0] = convert_float8(tile_i8_r8(al, as_int8((uint8)(lo.lo, z)), (int8)(0)));
  c[1] = convert_float8(tile_i8_r8(al, as_int8((uint8)(z, lo.hi)), (int8)(0)));
  c[2] = convert_float8(tile_i8_r8(ah, as_int8((uint8)(hi.lo, z)), (int8)(0)));
  c[3] = convert_float8(tile_i8_r8(ah, as_int8((uint8)(z, hi.hi)), (int8)(0)));
#else
  c[0] = convert_float8(tile_i8_r8(al, as_int8(lo), (int8)(0)));
  c[1] = convert_float8(tile_i8_r8(ah, as_int8(hi), (int8)(0)));
#endif
}
#else
// (one row's 64 values: 16 words, lane w = word w)
#define HX_D(b, w, acc) dot_acc_sat_4x8packed_ss_int(HX_BCAST(aw, (w)), (b), (acc))
#define HX_D4(b, w) HX_D(b.s3, (w) + 3, HX_D(b.s2, (w) + 2, HX_D(b.s1, (w) + 1, HX_D(b.s0, (w), 0))))
inline float4 hx_row(__global const char* a, int m, const uint8 lo, const uint8 hi) {
  const uint aw = intel_sub_group_block_read((__global const uint*)(a + (size_t)m * 256));
  const uint4 b0 = lo.lo, b1 = lo.hi, b2 = hi.lo, b3 = hi.hi;
  const int4 s = (int4)(HX_D4(b0, 0), HX_D4(b1, 4), HX_D4(b2, 8), HX_D4(b3, 12));
#ifdef HX_Q8S
  return convert_float4(s);
#else
  return (float4)((float)(s.x + s.y), (float)(s.z + s.w), 0.0f, 0.0f);
#endif
}
inline void hx_sums(__global const char* a, int m0, const uint8 lo, const uint8 hi, float8* c) {
  const float4 r0 = hx_row(a, m0, lo, hi), r1 = hx_row(a, m0 + 1, lo, hi), r2 = hx_row(a, m0 + 2, lo, hi),
               r3 = hx_row(a, m0 + 3, lo, hi), r4 = hx_row(a, m0 + 4, lo, hi), r5 = hx_row(a, m0 + 5, lo, hi),
               r6 = hx_row(a, m0 + 6, lo, hi), r7 = hx_row(a, m0 + 7, lo, hi);
  c[0] = (float8)(r0.x, r1.x, r2.x, r3.x, r4.x, r5.x, r6.x, r7.x);
  c[1] = (float8)(r0.y, r1.y, r2.y, r3.y, r4.y, r5.y, r6.y, r7.y);
#ifdef HX_Q8S
  c[2] = (float8)(r0.z, r1.z, r2.z, r3.z, r4.z, r5.z, r6.z, r7.z);
  c[3] = (float8)(r0.w, r1.w, r2.w, r3.w, r4.w, r5.w, r6.w, r7.w);
#endif
}
#endif

#ifdef HX_Q8S
// (hc_gemm_q8s: each 16-value sum times its scale, then the row's scale, added in K order)
inline float8 hx_add(float8 r, const float8* s, const float4 d, const float8 a) {
  r = fma(d.x * s[0], a, r);
  r = fma(d.y * s[1], a, r);
  r = fma(d.z * s[2], a, r);
  return fma(d.w * s[3], a, r);
}
#endif

// 8 rows' scales, the same in every lane
inline float8 hx_scales(__global const float* a) {
  const float v = as_float(intel_sub_group_block_read((__global const uint*)a));
  return (float8)(HX_BCAST(v, 0), HX_BCAST(v, 1), HX_BCAST(v, 2), HX_BCAST(v, 3), HX_BCAST(v, 4), HX_BCAST(v, 5),
                  HX_BCAST(v, 6), HX_BCAST(v, 7));
}
#define HX_XN(p) as_float(intel_sub_group_block_read((__global const uint*)(x + (size_t)(p) * HCE)))
#define HX_OUT(p, v) intel_sub_group_block_write((__global uint*)(o + (size_t)(p) * E), as_uint(v))

// mixed [M][E] = mean over the streams c of xn[m][c][i] * sigmoid(gate[m][c][i]), gate = W x a, in two int8 passes:
// aq0 / asc0 the rows' values [M][256] and scales [M], aq1 / asc1 their rounding residual's. xn's rows past the chunk's
// tokens are zeros (hc_norm_quant), so the mean's are too.
// -DHX_RES (ARC_HC_CNORM): xn not stored: xn is the streams themselves (r0 = 0), times rinv [HC][M] and nw [HC][E],
// which hc_norm_quant -DHN_RINV computed and read.
// grid (E, M / HX_TM), local (16, n): the sub-groups along y share their columns' weights in L1.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_upmix(__global const uint* restrict wq, __global const uint* restrict wh,
                       __global const char* restrict aq0, __global const float* restrict asc0,
                       __global const char* restrict aq1, __global const float* restrict asc1,
                       __global const float* restrict xn, int E, int HC, __global float* restrict mixed
#ifdef HX_RES
                       , __global const float* restrict nw, __global const float* restrict rinv
#endif
                       ) {
  const int gc = get_group_id(0), m0 = get_global_id(1) * HX_TM, lane = get_sub_group_local_id(), HCE = HC * E;
  const float inv_hc = 1.0f / (float)HC;
  float8 acc[HX_T8];
#pragma unroll
  for (int t = 0; t < HX_T8; ++t) acc[t] = (float8)(0.0f);
  for (int c = 0; c < HC; ++c) {
#ifdef HX_Q8S
    const int n = c * E + gc * SG + lane;
    __global const uchar* wp = (__global const uchar*)wq + (size_t)n * 320;
    __global const float* wd = (__global const float*)wp;
    __global const uint* wv = (__global const uint*)(wp + 64);
#else
    const int g = (c * E) / SG + gc;
    __global const uint* wd = wh + (size_t)g * 8 * SG;
    __global const uint* wv = wq + (size_t)g * (64 * SG);
#endif
#ifdef HX_RES
    const float nwv = as_float(intel_sub_group_block_read((__global const uint*)(nw + c * E + gc * SG)));
#endif
    float8 s0[HX_T8], s1[HX_T8];
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) s0[t] = s1[t] = (float8)(0.0f);
#ifdef HX_CHAIN  // (the whole first pass, then the second onto it)
#pragma unroll
    for (int ps = 0; ps < 2; ++ps)
#endif
    HX_JLOOP
    for (int j = 0; j < 4; ++j) {
#ifdef HX_Q8S
      const uint8 lo = vload8(2 * j, wv), hi = vload8(2 * j + 1, wv);
      const float4 d = vload4(j, wd);
#else
      const uint8 lo = intel_sub_group_block_read8(wv + 16 * j * SG),
                  hi = intel_sub_group_block_read8(wv + (16 * j + 8) * SG);
      const float2 d = as_float2(intel_sub_group_block_read2(wd + 2 * j * SG));
#endif
#pragma unroll
      for (int t = 0; t < HX_T8; ++t) {
        const int mt = m0 + 8 * t;
        float8 s[HX_NC];
#ifdef HX_CHAIN
        hx_sums((ps ? aq1 : aq0) + 64 * j, mt, lo, hi, s);
        s0[t] = hx_add(s0[t], s, d, hx_scales((ps ? asc1 : asc0) + mt));
#elif defined(HX_Q8S)
        hx_sums(aq0 + 64 * j, mt, lo, hi, s);
        s0[t] = hx_add(s0[t], s, d, hx_scales(asc0 + mt));
        hx_sums(aq1 + 64 * j, mt, lo, hi, s);
        s1[t] = hx_add(s1[t], s, d, hx_scales(asc1 + mt));
#else
        hx_sums(aq0 + 64 * j, mt, lo, hi, s);
        s0[t] = fma((float8)(d.x), s[0], fma((float8)(d.y), s[1], s0[t]));
        hx_sums(aq1 + 64 * j, mt, lo, hi, s);
        s1[t] = fma((float8)(d.x), s[0], fma((float8)(d.y), s[1], s1[t]));
#endif
      }
    }
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) {
      const int mt = m0 + 8 * t;
#if defined(HX_CHAIN)
      const float8 gate = s0[t];
#elif defined(HX_Q8S)
      const float8 gate = s0[t] + s1[t];
#else  // (gemm.cl: the row's scale after the superblock's sum)
      const float8 gate = fma(hx_scales(asc0 + mt), s0[t], (float8)(0.0f)) +
                          fma(hx_scales(asc1 + mt), s1[t], (float8)(0.0f));
#endif
      __global const float* x = xn + (size_t)mt * HCE + c * E + gc * SG;
      const float8 xv = (float8)(HX_XN(0), HX_XN(1), HX_XN(2), HX_XN(3), HX_XN(4), HX_XN(5), HX_XN(6), HX_XN(7));
#ifdef HX_RES  // (hc_norm_quant's xn: the stream x 1 / rms x w; rows past the tokens, 1 / rms 0, are zeros)
      const float8 r = hx_scales(rinv + (size_t)c * get_global_size(1) * HX_TM + mt);
      const float8 xs = select(xv * r * nwv, (float8)(0.0f), isequal(r, (float8)(0.0f)));
#else
      const float8 xs = xv;
#endif
      acc[t] += xs / (1.0f + exp(-gate));
    }
  }
#pragma unroll
  for (int t = 0; t < HX_T8; ++t) {
    __global float* o = mixed + (size_t)(m0 + 8 * t) * E + gc * SG;
    const float8 v = acc[t] * inv_hc;
    HX_OUT(0, v.s0); HX_OUT(1, v.s1); HX_OUT(2, v.s2); HX_OUT(3, v.s3);
    HX_OUT(4, v.s4); HX_OUT(5, v.s5); HX_OUT(6, v.s6); HX_OUT(7, v.s7);
  }
}
