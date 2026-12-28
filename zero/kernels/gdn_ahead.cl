// The DeltaNet of a prompt chunk with its small products made ahead (ARC_GDN_AHEAD, zero/xe2/engine_xe2.h gdna_run;
// timed without a model by bench/pp_kit.cpp). gdn_chunk_x's rule and symbols (gdn_x.cl), in three launches; behind
// gemm/tile.h.cl as that file is. There, each block of 32 tokens waits while one sub-group solves T = (I + A)^-1
// through ~1,000 local-memory reads that depend on each other; the state needs the blocks in order, A, P and T don't:
//   gdn_kq     a k-head and block a work-group: its k and q rows as DPAS operands (f16 hi / lo), k's transposed too
//   gdn_abt    a v-head and block a work-group: the gates, A = K K^T, P = Q K^T, T
//   gdn_state  a v-head a work-group of 16 sub-groups, 8 state rows each: the blocks in order, no barrier
// 16 lanes; -DGDN_XMX_EMU: DPAS emulated. Not bit for bit gdn_recur's: the sums in another order, f16 pairs (~22 bits).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define GCH 32
#define GX_MAD3(acc, ah, al, bh, bl) TILE_MAD3(tile_f16_r8, acc, ah, al, bh, bl)
#define GX_KS 16.0f
#define GX_QS 1024.0f
#define GX_PS 64.0f
#define GX_ES 16.0f
// Records, in uints (a block read of 8 at 16 lanes: 128).
// kq [k-head][block]: [kb][ib] K hi, K lo, Q hi, Q lo (lane = token), then [kb][lb] K^T hi, lo (lane = key dim)
#define KQ_REC 12288
#define KQ_KT 8192
// abt [v-head][block]: [ib][lb] T hi, lo, then P hi, lo (lane = row); then rows of 16 floats: G, beta, the state's
// weight of each delta (two rows each), G_n
#define AB_REC 2176
#define AB_P 1024
#define AB_G 2048
#define RD8(p) as_int8(intel_sub_group_block_read8(p))
#define WR8(p, v) intel_sub_group_block_write8((p), as_uint8(v))
#define RDF(p) as_float(intel_sub_group_block_read((__global const uint*)(p)))
// (a row of local memory, one address for the sub-group: cl_intel_subgroup_local_block_io)
#define LRD(p) as_float(intel_sub_group_block_read((__local const uint*)(p)))
#define LWR(p, v) intel_sub_group_block_write((__local uint*)(p), as_uint(v))

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void gdn_kq(__global const float* x, int C, int nk, int c00, int T, int nb, __global uint* kq) {
  const int w = get_group_id(0), kh = w % nk, b = w / nk, ln = get_sub_group_local_id(), c0 = c00 + b * GCH;
  const int n = min(GCH, c00 + T - c0), qo = kh * 128, ko = nk * 128 + kh * 128;
  __global uint* r = kq + (size_t)(kh * nb + b) * KQ_REC;
#pragma unroll 1
  for (int ib = 0; ib < 2; ++ib) {
    const int i = 16 * ib + ln;
    const float on = i < n ? 1.0f : 0.0f;
    __global const float* row = x + (size_t)(c0 + min(i, n - 1)) * C;
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      const float16 k = vload16(kb, row + ko) * (on * GX_KS), q = vload16(kb, row + qo) * (on * GX_QS);
      __global uint* d = r + (kb * 2 + ib) * 512;
      WR8(d, tile_hi16(k));
      WR8(d + 128, tile_lo16(k));
      WR8(d + 256, tile_hi16(q));
      WR8(d + 384, tile_lo16(q));
    }
  }
#pragma unroll 1
  for (int lb = 0; lb < 2; ++lb)
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      float v[16];
#pragma unroll
      for (int l = 0; l < 16; ++l) {
        const int i = 16 * lb + l;
        v[l] = RDF(x + (size_t)(c0 + min(i, n - 1)) * C + ko + 16 * kb) * (i < n ? GX_KS : 0.0f);
      }
      const float16 k = vload16(0, v);
      __global uint* d = r + KQ_KT + (kb * 2 + lb) * 256;
      WR8(d, tile_hi16(k));
      WR8(d + 128, tile_lo16(k));
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void gdn_abt(__global const float* x, int C, int nk, int nv, int c00, int T, int nb, __global const uint* kq,
                      __global const float* ab, __global const float* dt_bias, __global const float* ssm_a,
                      __global uint* abt) {
  // (T and P, to turn them: written a row a sub-group, read a row a lane; A, out of the registers T needs)
  __local float Ls[3][GCH][GCH];
  const int w = get_group_id(0), h = w % nv, b = w / nv, kh = h % nk, ln = get_sub_group_local_id();
  const int c0 = c00 + b * GCH, n = min(GCH, c00 + T - c0), qo = kh * 128, ko = nk * 128 + kh * 128;
  __global const uint* kr = kq + (size_t)(kh * nb + b) * KQ_REC;
  __global uint* out = abt + (size_t)(h * nb + b) * AB_REC;
  const float dtb = dt_bias[h], ssa = ssm_a[h];
  float lg[2], bt[2];  // (lane = token)
#pragma unroll
  for (int ib = 0; ib < 2; ++ib) {
    const int i = 16 * ib + ln;
    __global const float* g = ab + (size_t)(c0 + min(i, n - 1)) * 2 * nv;
    const float a = g[h] + dtb;
    lg[ib] = i < n ? (a > 20.0f ? a : log(1.0f + exp(a))) * ssa : 0.0f;
    bt[ib] = i < n ? 1.0f / (1.0f + exp(-g[nv + h])) : 0.0f;
  }
  lg[0] = sub_group_scan_inclusive_add(lg[0]);
  lg[1] = sub_group_scan_inclusive_add(lg[1]) + intel_sub_group_shuffle(lg[0], 15);
#pragma unroll 1
  for (int rb = 0; rb < 4; ++rb) {
    float8 ak[2] = {(float8)0.0f, (float8)0.0f}, aq[2] = {(float8)0.0f, (float8)0.0f};
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      float k[8], q[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = 8 * rb + r;
        const float on = i < n ? 1.0f : 0.0f;
        __global const float* row = x + (size_t)(c0 + min(i, n - 1)) * C + 16 * kb;
        k[r] = RDF(row + ko) * (on * GX_KS);
        q[r] = RDF(row + qo) * (on * GX_QS);
      }
      const float8 k8 = vload8(0, k), q8 = vload8(0, q);
      const short8 kh_ = tile_hi8(k8), kl_ = tile_lo8(k8), qh_ = tile_hi8(q8), ql_ = tile_lo8(q8);
#pragma unroll
      for (int cb = 0; cb < 2; ++cb) {
        const int8 bh = RD8(kr + (kb * 2 + cb) * 512), bl = RD8(kr + (kb * 2 + cb) * 512 + 128);
        GX_MAD3(ak[cb], kh_, kl_, bh, bl);
        GX_MAD3(aq[cb], qh_, ql_, bh, bl);
      }
    }
#pragma unroll
    for (int cb = 0; cb < 2; ++cb) {
      float k[8], q[8];
      vstore8(ak[cb] * (1.0f / (GX_KS * GX_KS)), 0, k);
      vstore8(aq[cb] * (1.0f / (GX_QS * GX_KS)), 0, q);
      const int m = 16 * cb + ln;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int l = 8 * rb + r;
        // (the other lanes' values first, outside the conditions: a lane that skips one gives nothing there)
        const float lgl = intel_sub_group_shuffle(lg[l / 16], l % 16);
        const float btl = intel_sub_group_shuffle(bt[l / 16], l % 16);
        const float rr = m <= l && l < n ? exp(lgl - lg[cb]) : 0.0f;
        LWR(&Ls[2][l][16 * cb], m < l ? btl * rr * k[r] : 0.0f);
        LWR(&Ls[1][l][16 * cb], rr * q[r] * GX_PS);
      }
    }
  }
  // T = (I + A)^-1, unit lower triangular, row by row in registers
  barrier(CLK_LOCAL_MEM_FENCE);
  float tr[GCH][2];  // (lane = column)
#pragma unroll
  for (int i = 0; i < GCH; ++i) {
    float t0 = ln == i ? 1.0f : 0.0f, t1 = ln + 16 == i ? 1.0f : 0.0f;
    const float a_[2] = {LRD(&Ls[2][i][0]), LRD(&Ls[2][i][16])};
#pragma unroll
    for (int p = 0; p < i; ++p) {
      const float a = -intel_sub_group_shuffle(a_[p / 16], p % 16);
      t0 = fma(a, tr[p][0], t0);
      if (p >= 16) t1 = fma(a, tr[p][1], t1);
    }
    tr[i][0] = t0;
    tr[i][1] = t1;
    LWR(&Ls[0][i][0], t0);
    LWR(&Ls[0][i][16], t1);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int tp = 0; tp < 2; ++tp)
#pragma unroll
    for (int ib = 0; ib < 2; ++ib)
#pragma unroll
      for (int lb = 0; lb < 2; ++lb) {
        const float16 v = vload16(lb, &Ls[tp][16 * ib + ln][0]);
        __global uint* d = out + tp * AB_P + (ib * 2 + lb) * 256;
        WR8(d, tile_hi16(v));
        WR8(d + 128, tile_lo16(v));
      }
  const float lgn = n > 16 ? intel_sub_group_shuffle(lg[1], n - 17) : intel_sub_group_shuffle(lg[0], n - 1);
  __global uint* g = out + AB_G;
#pragma unroll
  for (int ib = 0; ib < 2; ++ib) {
    intel_sub_group_block_write(g + 16 * ib, as_uint(exp(lg[ib])));
    intel_sub_group_block_write(g + 32 + 16 * ib, as_uint(bt[ib]));
    intel_sub_group_block_write(g + 64 + 16 * ib, as_uint(16 * ib + ln < n ? exp(lgn - lg[ib]) : 0.0f));
  }
  intel_sub_group_block_write(g + 96, as_uint(exp(lgn)));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gdn_state(__global const float* x, int C, int nk, int nv, int c00, int T, int nb,
                        __global const uint* kq, __global const uint* abt, __global float* S, __global float* o) {
  const int h = get_group_id(0), sg = get_local_id(0) / 16, ln = get_sub_group_local_id(), j0 = sg * 8, kh = h % nk;
  const int vo = 2 * nk * 128 + h * 128 + j0;
  float8 st[8];  // (component r = row j0 + r, lane = key dim 16 kb + lane)
  __global float* sp = S + ((size_t)h * 128 + j0) * 128;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    float v[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) v[r] = RDF(sp + r * 128 + kb * 16);
    st[kb] = vload8(0, v);
  }
  for (int b = 0; b < nb; ++b) {
    const int c0 = c00 + b * GCH, n = min(GCH, c00 + T - c0);
    __global const uint* kr = kq + (size_t)(kh * nb + b) * KQ_REC;
    __global const uint* tr = abt + (size_t)(h * nb + b) * AB_REC;
    __global const uint* gr = tr + AB_G;
    float8 pk[2] = {(float8)0.0f, (float8)0.0f}, pq[2] = {(float8)0.0f, (float8)0.0f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {  // S K^T, S Q^T
      const short8 sh = tile_hi8(st[kb]), sl = tile_lo8(st[kb]);
#pragma unroll
      for (int ib = 0; ib < 2; ++ib) {
        __global const uint* d = kr + (kb * 2 + ib) * 512;
        const int8 kh_ = RD8(d), kl_ = RD8(d + 128), qh_ = RD8(d + 256), ql_ = RD8(d + 384);
        GX_MAD3(pk[ib], sh, sl, kh_, kl_);
        GX_MAD3(pq[ib], sh, sl, qh_, ql_);
      }
    }
    float G[2];
    float8 et[2], dt[2] = {(float8)0.0f, (float8)0.0f}, o2[2] = {(float8)0.0f, (float8)0.0f};
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {  // E^T = beta (v - G S K^T)
      const int i = 16 * ib + ln;
      G[ib] = RDF(gr + 16 * ib);
      const float8 v = i < n ? vload8(0, x + (size_t)(c0 + i) * C + vo) : (float8)0.0f;
      et[ib] = RDF(gr + 32 + 16 * ib) * (v - G[ib] * (1.0f / GX_KS) * pk[ib]) * GX_ES;
    }
#pragma unroll
    for (int lb = 0; lb < 2; ++lb) {  // D^T = E^T T^T (scaled by GX_ES)
      const short8 eh = tile_hi8(et[lb]), el = tile_lo8(et[lb]);
#pragma unroll
      for (int ib = lb; ib < 2; ++ib) {  // (T and P are lower triangular: block (0, 1) is zero)
        const int8 th = RD8(tr + (ib * 2 + lb) * 256), tl = RD8(tr + (ib * 2 + lb) * 256 + 128);
        GX_MAD3(dt[ib], eh, el, th, tl);
      }
    }
#pragma unroll
    for (int lb = 0; lb < 2; ++lb) {  // D^T P^T
      const short8 dh = tile_hi8(dt[lb]), dl = tile_lo8(dt[lb]);
#pragma unroll
      for (int ib = lb; ib < 2; ++ib) {
        const int8 ph = RD8(tr + AB_P + (ib * 2 + lb) * 256), pl = RD8(tr + AB_P + (ib * 2 + lb) * 256 + 128);
        GX_MAD3(o2[ib], dh, dl, ph, pl);
      }
    }
    short8 wh[2], wl[2];
#pragma unroll
    for (int ib = 0; ib < 2; ++ib) {  // O^T = G S Q^T + D^T P^T; the deltas weighted for the state
      const int i = 16 * ib + ln;
      const float8 y = G[ib] * (1.0f / GX_QS) * pq[ib] + o2[ib] * (1.0f / (GX_ES * GX_PS));
      if (i < n) vstore8(y, 0, o + (size_t)(c0 + i) * nv * 128 + h * 128 + j0);
      const float8 d = dt[ib] * RDF(gr + 64 + 16 * ib);
      wh[ib] = tile_hi8(d);
      wl[ib] = tile_lo8(d);
    }
    const float gn = RDF(gr + 96);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {  // S = G_n S + D_w^T K
      float8 up = (float8)0.0f;
#pragma unroll
      for (int lb = 0; lb < 2; ++lb) {
        __global const uint* d = kr + KQ_KT + (kb * 2 + lb) * 256;
        const int8 bh = RD8(d), bl = RD8(d + 128);
        GX_MAD3(up, wh[lb], wl[lb], bh, bl);
      }
      st[kb] = gn * st[kb] + up * (1.0f / (GX_ES * GX_KS));
    }
  }
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    float v[8];
    vstore8(st[kb], 0, v);
#pragma unroll
    for (int r = 0; r < 8; ++r) intel_sub_group_block_write((__global uint*)(sp + r * 128 + kb * 16), as_uint(v[r]));
  }
}
