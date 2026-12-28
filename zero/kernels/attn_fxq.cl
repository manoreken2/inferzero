// attn_fx (attn_fx.cl) with a sparse mask: 8 query tokens of one q head a sub-group, int8 DPAS, for a prompt chunk of
// the fast mode's sparse attention (QSA), in place of attn_q8 -DQSA: ARC_ATTN_PLAN=qfx=1 / 0 (2026-12-16;
// zero/xe2/engine_xe2.h attnfxq_kernel). Not bit-identical to attn_q8: KL in docs/before-after.md. Timed alone by
// bench/pp_kit attn. A file of its own: its loop over the spans is another one than attn_fx's (below), and attn_fx's
// program stays as it is.
// A query sees the keys of its selected blocks (QR keys a block, qmask: bit b of word b / 32) and those of its last,
// incomplete block, up to itself: attn_q8's QSA_KEEP. A span of 32 keys that none of the 8 rows sees is not loaded.
// The rest is attn_fx's: the online softmax a span, P quantized to 8 bits against one bound a row and span. Here the
// bound takes the V scales of the keys that some row sees only.
// -D: HD, HPG, NT (token groups of 8 a work-group), NH (q heads a work-group), QR (2, 4 or 8), FX_PF (the prefetch),
// V4R (ARC_KV_V4R: V's 4-bit blocks, as attn_fx reads them).
// grid (ceil(M / (8 NT)) * 16 NT NH, nkv * HPG / NH), local (16 NT NH, 1). Behind kernels/gemm/tile.h.cl.
#define FX_KB (HD / 32)
#define FX_DG (HD / 16)
#define FX_BU (4 * HD)
#define FX_NSG (NT * NH)
#define SPB (32 / QR)               // blocks in a span of 32 keys; a mask word holds QR spans
#define SPM ((1u << SPB) - 1u)
#if HD % 32 || HD > 256 || HPG % NH || (QR != 2 && QR != 4 && QR != 8)
#error "attn_fxq: HD a multiple of 32 up to 256, NH dividing HPG, QR 2, 4 or 8"
#endif
#ifdef V4R
#define FXQ_VU (FX_BU / 2)  // uints in one 16-key block of V
#define FXQ_V(o) V4R_UNPACK(((__global const uint2*)vq)[o * HD + 16 * i + lane])
#else
#define FXQ_VU FX_BU
#define FXQ_V(o) vq[o * HD + 16 * i + lane]  // (grouped so: with 16 * i + lane added first it spilled 2.7 KB)
#endif
#ifdef TILE_EMU  // (tile.h.cl has no emulated 8-row u8 product: two halves, as its tile_i8_r8)
inline int8 tile_u8_r8(ushort8 a, int8 b, int8 acc) {
  return (int8)(tile_u8_r4(a.lo, b, acc.lo), tile_u8_r4(a.hi, b, acc.hi));
}
#endif

// the blocks of word wd that the 8 rows see, in every lane: the mask's, and from the first incomplete block to the
// row's own
inline uint8 fxq_word(__global const uint* qmask, int qmw, int m0, int nrow, int pfirst, int wd, int nw) {
  const int r = get_sub_group_local_id() & 7, p = pfirst + r, lo = (p + 1) / QR - 32 * wd, hi = p / QR - 32 * wd;
  uint v = 0;
  if (r < nrow && wd < nw && hi >= 0) {
    v = qmask[(size_t)(m0 + r) * qmw + wd];
    if (lo <= 0) v = ~0u;
    else if (lo < 32) v = (v & ((1u << lo) - 1u)) | (~0u << lo);
    if (hi < 31) v &= (2u << hi) - 1u;
  }
  return (uint8)(intel_sub_group_shuffle(v, 0), intel_sub_group_shuffle(v, 1), intel_sub_group_shuffle(v, 2),
                 intel_sub_group_shuffle(v, 3), intel_sub_group_shuffle(v, 4), intel_sub_group_shuffle(v, 5),
                 intel_sub_group_shuffle(v, 6), intel_sub_group_shuffle(v, 7));
}
inline uint fxq_any(uint8 w) {
  const uint4 a = w.lo | w.hi;
  const uint2 b = a.lo | a.hi;
  return b.x | b.y;
}

// the rows that see this lane's key, bit r = row r: its block's bit in the 8 rows' words, and the causal rule (rows
// from key - pfirst on). One word a lane: as 8 compared rows the two keys took 32 registers beside the scores
inline int fxq_rows(uint8 w, int bit, int key, int pfirst, int nrow) {
  const uint8 b = (w >> (uint8)(bit)) & (uint8)1u;
  const int m = (int)(b.s0 | (b.s1 << 1) | (b.s2 << 2) | (b.s3 << 3) | (b.s4 << 4) | (b.s5 << 5) | (b.s6 << 6) |
                      (b.s7 << 7));
  return m & (0xFF << clamp(key - pfirst, 0, 8)) & ((1 << nrow) - 1);
}
#define FXQ_BITS (int8)(1, 2, 4, 8, 16, 32, 64, 128)

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_fxq(__global const char* qi, __global const float* qsc, __global const uint* kq,
                       __global const float* ksc, __global const uint4* vq, __global const float* vsc, int cap,
                       int nh, int pos0, int M_valid, __global float* out, __global const uint* qmask, int qmw) {
  // (sg through a shuffle from lane 0: one value a sub-group to the compiler, and all that follows from it; as lid / 16
  //  the positions and the prefetch's addresses took a register or more a value and 1.2 KB spilled)
  const int lid = get_local_id(0), sg = intel_sub_group_shuffle(lid / 16, 0), lane = get_sub_group_local_id();
  const int tg = sg % NT, hh = sg / NT;
  const int wt = (int)get_num_groups(0) - 1 - (int)get_group_id(0);
  const int g = (int)get_group_id(1) / (HPG / NH), h = g * HPG + ((int)get_group_id(1) % (HPG / NH)) * NH + hh;
  const int m0 = (wt * NT + tg) * 8;
  if (m0 >= M_valid) return;
  const int nrow = min(8, M_valid - m0), pfirst = pos0 + m0, plast = pfirst + nrow - 1, nbc = cap / 16;
  const size_t blk0 = (size_t)g * nbc;

  short8 qa[FX_KB];
  {
    __global const ushort* qrow[8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
      qrow[r] = (__global const ushort*)(qi + ((size_t)(m0 + (r < nrow ? r : 0)) * nh + h) * HD) + lane;
#define QV(r) ((r) < nrow ? qrow[r][kb * 16] : (ushort)0)
#pragma unroll
    for (int kb = 0; kb < FX_KB; ++kb)
      qa[kb] = as_short8((ushort8)(QV(0), QV(1), QV(2), QV(3), QV(4), QV(5), QV(6), QV(7)));
#undef QV
  }
#define QS(r) ((r) < nrow ? qsc[(size_t)(m0 + (r)) * nh + h] * M_LOG2E_F : 0.0f)
  const float8 qsv = (float8)(QS(0), QS(1), QS(2), QS(3), QS(4), QS(5), QS(6), QS(7));
#undef QS

  float8 o[FX_DG];
#pragma unroll
  for (int i = 0; i < FX_DG; ++i) o[i] = (float8)0.0f;
  float8 mx = (float8)(-INFINITY), lp = (float8)0.0f;
  const int bl = plast / 16, nw = plast / (32 * QR) + 1;
  const int bit0 = lane / QR, bit1 = (16 + lane) / QR;  // (this lane's key of a span's two tiles: its block's bit)
  uint8 w = (uint8)0;
  uint left = 0;  // (the word's blocks that a row sees, of the spans still to do)
  int wd = -1;
#ifdef FX_PF
  int pf = 0;  // (the last span whose pieces this sub-group fetched ahead)
#endif

  // (one loop over the spans to do, the words without any passed in a loop that does not touch o: with a skip inside
  //  the span loop the compiler kept o, 128 registers, twice and spilled 19.8 KB a thread; ocloc 26.40, bmg-g21)
  for (;;) {
    while (!left && ++wd < nw) {
      w = fxq_word(qmask, qmw, m0, nrow, pfirst, wd, nw);
      left = fxq_any(w);
    }
    if (wd >= nw) break;
    {
      const int j = (int)ctz(left) / SPB;
      left &= ~(SPM << (j * SPB));
      const int s = wd * QR + j, k0 = 32 * s;
      const size_t o0 = blk0 + (size_t)((2 * s) % nbc), o1 = blk0 + (size_t)(min(2 * s + 1, bl) % nbc);
#if defined(FX_PF) && defined(cl_intel_subgroup_buffer_prefetch)
      // the spans up to this sub-group's next one (or the next word's first) into L1, 32 pieces of 512 B a span shared
      // by the work-group's sub-groups as attn_fx shares them: the spans skipped here are other sub-groups' spans
      {
        const int nxt = min(left ? wd * QR + (int)ctz(left) / SPB : (wd + 1) * QR, plast / 32);
        for (pf = max(pf, s); pf < nxt;) {
          ++pf;
          __attribute__((opencl_unroll_hint(1)))
          for (int p = sg; p < 32; p += FX_NSG) {
            const size_t ob = blk0 + (size_t)(min(2 * pf + ((p >> 3) & 1), bl) % nbc);
            if ((p & 16) && (p & 7) * 128 >= FXQ_VU) continue;  // (V4R: a block of V is 4 pieces, not 8)
            __global const uint* base = (p & 16) ? (__global const uint*)vq + ob * FXQ_VU : kq + ob * FX_BU;
            intel_sub_group_block_prefetch_ui8(base + (p & 7) * 128);
          }
        }
      }
#endif
      const int see0 = fxq_rows(w, j * SPB + bit0, k0 + lane, pfirst, nrow);
      const int see1 = fxq_rows(w, j * SPB + bit1, k0 + 16 + lane, pfirst, nrow);
      // (one block's scores after the other's: the first's sums are done with before the second's are made)
      int8 a0 = (int8)0;
#pragma unroll
      for (int kb = 0; kb < FX_KB; ++kb)
        a0 = tile_i8_r8(qa[kb], as_int8(intel_sub_group_block_read8(kq + o0 * FX_BU + kb * 128)), a0);
      const float8 s0 = select((float8)(-INFINITY), convert_float8(a0) * qsv * ksc[o0 * 16 + lane],
                               ((int8)(see0) & FXQ_BITS) != (int8)0);
      int8 a1 = (int8)0;
#pragma unroll
      for (int kb = 0; kb < FX_KB; ++kb)
        a1 = tile_i8_r8(qa[kb], as_int8(intel_sub_group_block_read8(kq + o1 * FX_BU + kb * 128)), a1);
      const float8 s1 = select((float8)(-INFINITY), convert_float8(a1) * qsv * ksc[o1 * 16 + lane],
                               ((int8)(see1) & FXQ_BITS) != (int8)0);
      // (attn_fx's step: a row that sees no key of the span keeps its max, its weights are 0)
      const float8 tm = tile_rmax8(fmax(s0, s1));
      const int8 grew = isgreater(tm, mx);
      const float8 mn = fmax(mx, tm);
      const float8 corr = select((float8)1.0f, native_exp2(mx - mn), grew);
      lp *= corr;
      mx = mn;
      const float8 ms = select(mx, (float8)0.0f, isinf(mx));
      const float8 p0 = native_exp2(s0 - ms), p1 = native_exp2(s1 - ms);
      lp += p0 + p1;
      const float8 pb = native_exp2(tm - ms);
      const float v0_ = vsc[o0 * 16 + lane], v1_ = vsc[o1 * 16 + lane];
      const float vs0 = see0 ? v0_ : 0.0f, vs1 = see1 ? v1_ : 0.0f;
      const float8 pmv = pb * sub_group_reduce_max(fmax(vs0, vs1));
      const float8 inv = select((float8)0.0f, 255.0f * native_recip(pmv), isgreater(pmv, (float8)0.0f));
      const int8 q0 = min(convert_int8_rte(p0 * vs0 * inv), (int8)255);
      const int8 q1 = min(convert_int8_rte(p1 * vs1 * inv), (int8)255);
      const float8 ps = pmv * (1.0f / 255.0f);
      const uint4 pr = (uint4)(tile_p_pair(q0.s0, q0.s1, q1.s0, q1.s1, lane),
                               tile_p_pair(q0.s2, q0.s3, q1.s2, q1.s3, lane),
                               tile_p_pair(q0.s4, q0.s5, q1.s4, q1.s5, lane),
                               tile_p_pair(q0.s6, q0.s7, q1.s6, q1.s7, lane));
      const ushort8 pa = as_ushort8(pr);  // (each pair: row r in its low half, r + 1 in its high)
#pragma unroll
      for (int i = 0; i < FX_DG; ++i) {
        const uint4 v0 = FXQ_V(o0), v1 = FXQ_V(o1);
        o[i] = fma(o[i], corr, convert_float8(tile_u8_r8(pa, as_int8((uint8)(v0, v1)), (int8)0)) * ps);
      }
    }
  }

  const float8 sum = tile_rsum8(lp);
  const float8 inv = select((float8)0.0f, (float8)1.0f / sum, isgreater(sum, (float8)0.0f));  // (no key: 0, as attn_q8)
#define FXQ_WR(r, c)                                                                    \
  if (r < nrow) {                                                                       \
    __global float* dst = out + ((size_t)(m0 + r) * nh + h) * HD + lane;                \
    _Pragma("unroll") for (int i = 0; i < FX_DG; ++i) dst[16 * i] = o[i].c * inv.c;     \
  }
  FXQ_WR(0, s0) FXQ_WR(1, s1) FXQ_WR(2, s2) FXQ_WR(3, s3) FXQ_WR(4, s4) FXQ_WR(5, s5) FXQ_WR(6, s6) FXQ_WR(7, s7)
#undef FXQ_WR
}
