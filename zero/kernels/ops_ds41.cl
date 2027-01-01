// DeepSeek-V4.1-Flash (deepseek41): the kernels of zero/engine_ds41.h (docs/deepseek41-spec.md section 3).
// A part of the ops program (zero/clrt.h KernelParts): it builds after ops.cl .. ops_gdn.cl and uses their helpers
// (quant_store16). First versions: plain f32 arithmetic, written to be checked against tools/ref_forward, not fast.
//
// The residual is DS_HC (4) streams of E floats per token, stream-major (x[t][s][E]). A site's mixes are 24 floats
// per token: pre [4], post [4], comb [4][4] after Sinkhorn (comb[j][k]: from stream j to stream k).

#ifndef DS_HC
#define DS_HC 4
#endif
// The key caches (the window ring and the chunk's keys, the compressed rows, the index keys): f16 with -DDS_KVH (the
// default, engine_ds41.h ds_kv_defs), else f32
#ifdef DS_KVH
#define DSKV_T half
#define DSKV_LD(p, i) vload_half((i), (p))
#define DSKV_ST(v, p, i) vstore_half((v), (i), (p))
#define DSKV_LD16(p, i) vload_half16((i), (p))
#define DSKV_LD4(p, i) vload_half4((i), (p))
#else
#define DSKV_T float
#define DSKV_LD(p, i) ((p)[i])
#define DSKV_ST(v, p, i) ((p)[i] = (v))
#define DSKV_LD16(p, i) vload16((i), (p))
#define DSKV_LD4(p, i) vload4((i), (p))
#endif
// ds_norm_rope's destination: a cache (-DDS_DST_KV) or f32 rows
#ifdef DS_DST_KV
#define DSDST_T DSKV_T
#define DSDST_ST(v, p, i) DSKV_ST(v, p, i)
#else
#define DSDST_T float
#define DSDST_ST(v, p, i) ((p)[i] = (v))
#endif
#define DS_MIX ((2 + DS_HC) * DS_HC)

// The mixes of one site for each token: m = fn . x (24 rows of HC*E) * rsqrt(mean(x^2) + eps), then
// pre = sigmoid(m * s0 + b) + 1e-6, post = 2 sigmoid(m * s1 + b), comb = Sinkhorn(m * s2 + b) (row softmax + eps,
// a column step, then iters - 1 row / column steps). grid (256, T), local (256, 1).
__kernel void ds_mix(__global const float* x, int HCD, __global const float* fn, __global const float* base,
                     __global const float* scale, float eps, float hc_eps, int iters, __global float* mix) {
  const int t = get_group_id(1), l = get_local_id(0);
  __global const float* xr = x + (size_t)t * HCD;
  float acc[DS_MIX];
#pragma unroll
  for (int j = 0; j < DS_MIX; ++j) acc[j] = 0.0f;
  float ss = 0.0f;
  for (int i = l; i < HCD; i += 256) {
    const float v = xr[i];
    ss += v * v;
#pragma unroll
    for (int j = 0; j < DS_MIX; ++j) acc[j] += fn[(size_t)j * HCD + i] * v;
  }
  __local float red[DS_MIX + 1];
  ss = work_group_reduce_add(ss);
#pragma unroll
  for (int j = 0; j < DS_MIX; ++j) {
    const float s = work_group_reduce_add(acc[j]);
    if (l == 0) red[j] = s;
  }
  if (l != 0) return;
  const float rs = rsqrt(ss / HCD + eps);
  __global float* o = mix + (size_t)t * DS_MIX;
  for (int j = 0; j < DS_HC; ++j) {
    o[j] = 1.0f / (1.0f + exp(-(red[j] * rs * scale[0] + base[j]))) + 1e-6f;
    o[DS_HC + j] = 2.0f / (1.0f + exp(-(red[DS_HC + j] * rs * scale[1] + base[DS_HC + j])));
  }
  float c[DS_HC * DS_HC];
  for (int j = 0; j < DS_HC; ++j) {
    float mx = -INFINITY;
    for (int k = 0; k < DS_HC; ++k) {
      const int q = 2 * DS_HC + j * DS_HC + k;
      c[j * DS_HC + k] = red[q] * rs * scale[2] + base[q];
      mx = fmax(mx, c[j * DS_HC + k]);
    }
    float z = 0.0f;
    for (int k = 0; k < DS_HC; ++k) z += c[j * DS_HC + k] = exp(c[j * DS_HC + k] - mx);
    for (int k = 0; k < DS_HC; ++k) c[j * DS_HC + k] = c[j * DS_HC + k] / z + hc_eps;
  }
  for (int it = 0; it < iters; ++it) {
    if (it > 0)
      for (int j = 0; j < DS_HC; ++j) {
        float s = 0.0f;
        for (int k = 0; k < DS_HC; ++k) s += c[j * DS_HC + k];
        for (int k = 0; k < DS_HC; ++k) c[j * DS_HC + k] /= s + hc_eps;
      }
    for (int k = 0; k < DS_HC; ++k) {
      float s = 0.0f;
      for (int j = 0; j < DS_HC; ++j) s += c[j * DS_HC + k];
      for (int j = 0; j < DS_HC; ++j) c[j * DS_HC + k] /= s + hc_eps;
    }
  }
  for (int i = 0; i < DS_HC * DS_HC; ++i) o[2 * DS_HC + i] = c[i];
}

// ds_mix in two steps, so that a single token keeps the whole GPU busy (one work-group read the 2 MB of a site's
// weights alone: 0.78 ms a site, ~2.5 GB/s): ds_mix_part, DS_MIXS work-groups per token, each the 24 sums and the sum of
// squares over its slice of the HC * E inputs (strided by work-item, then a work-group sum), into part[t][s][25];
// ds_mix_fin, one work-item per token: the slices' sums in order, then the same pre / post / Sinkhorn as ds_mix.
// grid (256 * DS_MIXS, T), local (256, 1); grid (T).
#define DS_MIXS 16
__kernel void ds_mix_part(__global const float* x, int HCD, __global const float* fn, __global float* part) {
  const int t = get_group_id(1), sl = get_group_id(0), l = get_local_id(0), per = HCD / DS_MIXS;
  __global const float* xr = x + (size_t)t * HCD + (size_t)sl * per;
  __global const float* fr = fn + (size_t)sl * per;
  float acc[DS_MIX];
#pragma unroll
  for (int j = 0; j < DS_MIX; ++j) acc[j] = 0.0f;
  float ss = 0.0f;
  for (int i = l; i < per; i += 256) {
    const float v = xr[i];
    ss += v * v;
#pragma unroll
    for (int j = 0; j < DS_MIX; ++j) acc[j] += fr[(size_t)j * HCD + i] * v;
  }
  __global float* o = part + ((size_t)t * DS_MIXS + sl) * (DS_MIX + 1);
  ss = work_group_reduce_add(ss);
#pragma unroll
  for (int j = 0; j < DS_MIX; ++j) {
    const float s = work_group_reduce_add(acc[j]);
    if (l == 0) o[j] = s;
  }
  if (l == 0) o[DS_MIX] = ss;
}
__kernel void ds_mix_fin(__global const float* part, int HCD, int T, __global const float* base,
                         __global const float* scale, float eps, float hc_eps, int iters, __global float* mix) {
  const int t = get_global_id(0);
  if (t >= T) return;
  float red[DS_MIX], ss = 0.0f;
#pragma unroll
  for (int j = 0; j < DS_MIX; ++j) red[j] = 0.0f;
  for (int sl = 0; sl < DS_MIXS; ++sl) {
    __global const float* p = part + ((size_t)t * DS_MIXS + sl) * (DS_MIX + 1);
#pragma unroll
    for (int j = 0; j < DS_MIX; ++j) red[j] += p[j];
    ss += p[DS_MIX];
  }
  const float rs = rsqrt(ss / HCD + eps);
  __global float* o = mix + (size_t)t * DS_MIX;
  for (int j = 0; j < DS_HC; ++j) {
    o[j] = 1.0f / (1.0f + exp(-(red[j] * rs * scale[0] + base[j]))) + 1e-6f;
    o[DS_HC + j] = 2.0f / (1.0f + exp(-(red[DS_HC + j] * rs * scale[1] + base[DS_HC + j])));
  }
  float c[DS_HC * DS_HC];
  for (int j = 0; j < DS_HC; ++j) {
    float mx = -INFINITY;
    for (int k = 0; k < DS_HC; ++k) {
      const int q = 2 * DS_HC + j * DS_HC + k;
      c[j * DS_HC + k] = red[q] * rs * scale[2] + base[q];
      mx = fmax(mx, c[j * DS_HC + k]);
    }
    float z = 0.0f;
    for (int k = 0; k < DS_HC; ++k) z += c[j * DS_HC + k] = exp(c[j * DS_HC + k] - mx);
    for (int k = 0; k < DS_HC; ++k) c[j * DS_HC + k] = c[j * DS_HC + k] / z + hc_eps;
  }
  for (int it = 0; it < iters; ++it) {
    if (it > 0)
      for (int j = 0; j < DS_HC; ++j) {
        float s = 0.0f;
        for (int k = 0; k < DS_HC; ++k) s += c[j * DS_HC + k];
        for (int k = 0; k < DS_HC; ++k) c[j * DS_HC + k] /= s + hc_eps;
      }
    for (int k = 0; k < DS_HC; ++k) {
      float s = 0.0f;
      for (int j = 0; j < DS_HC; ++j) s += c[j * DS_HC + k];
      for (int j = 0; j < DS_HC; ++j) c[j * DS_HC + k] /= s + hc_eps;
    }
  }
  for (int i = 0; i < DS_HC * DS_HC; ++i) o[2 * DS_HC + i] = c[i];
}

// A site's input: y = rmsnorm(sum_j pre[j] x[j]) * w for rows row_off + m (pre from mix row m, offset 0; first = 1:
// stream 0 alone, layer 0's attention), as f32 into h[m] and quantized for the next GEMM (rmsnorm_quant's layout).
// grid (256, M), local (256, 1); rows m >= M_valid as zeros.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ds_collapse(__global const float* x, int row_off, __global const float* mix, int first, int E,
                          __global const float* w, float eps, int M, int M_valid, __global char* aq,
                          __global float* asc, __global ushort* absum, __global float* h, int act32) {
  const int m = get_group_id(1);
  const bool valid = m < M_valid;
  __global const float* xr = x + (size_t)(m + row_off) * DS_HC * E;
  __global float* hr = h + (size_t)m * E;
  float pw[DS_HC];
#pragma unroll
  for (int j = 0; j < DS_HC; ++j) pw[j] = first ? (j == 0 ? 1.0f : 0.0f) : valid ? mix[(size_t)(m + row_off) * DS_MIX + j] : 0.0f;
  float ss = 0.0f;
  if (valid)
    for (int i = get_local_id(0); i < E; i += get_local_size(0)) {
      float y = 0.0f;
#pragma unroll
      for (int j = 0; j < DS_HC; ++j) y += pw[j] * xr[(size_t)j * E + i];
      hr[i] = y;
      ss += y * y;
    }
  ss = work_group_reduce_add(ss);
  barrier(CLK_GLOBAL_MEM_FENCE);
  const float r = rsqrt(ss / E + eps);
  const int lane = get_sub_group_local_id();
  for (int s = get_sub_group_id(); s < E / 256; s += get_num_sub_groups()) {
    const int b = s * 256 + 16 * lane;
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = valid ? hr[b + i] * r * w[b + i] : 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) hr[b + i] = v[i];
    quant_store16(v, s, m, M, E, aq, asc, absum, act32);
  }
}

// x[t][k] = post[k] f[t] + sum_j comb[j][k] x[t][j] (in place: one work-item owns element i of every stream).
// grid (E, T).
__kernel void ds_expand(__global float* x, __global const float* f, __global const float* mix, int E) {
  const int i = get_global_id(0), t = get_global_id(1);
  __global float* xr = x + (size_t)t * DS_HC * E + i;
  __global const float* mx = mix + (size_t)t * DS_MIX;
  float xs[DS_HC];
#pragma unroll
  for (int j = 0; j < DS_HC; ++j) xs[j] = xr[(size_t)j * E];
  const float fv = f[(size_t)t * E + i];
#pragma unroll
  for (int k = 0; k < DS_HC; ++k) {
    float a = mx[DS_HC + k] * fv;
#pragma unroll
    for (int j = 0; j < DS_HC; ++j) a += mx[2 * DS_HC + j * DS_HC + k] * xs[j];
    xr[(size_t)k * E] = a;
  }
}

// Rows of K values (src row r at src + r * K, dst likewise): optionally rmsnorm with w, then the last R values rotated
// as adjacent pairs at the row's position (table rows of (cos, sin) for R/2 frequencies; row r's table row is
// (r / rpp) * pmul + poff), sign -1: the inverse rotation. One sub-group per row: lane l holds values l*K/16 ...
// grid (16, nrows), local (16, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ds_norm_rope(__global const float* src, __global DSDST_T* dst, int drow0, int K, __global const float* w,
                           int use_norm, float eps, __global const float2* tab, int R, int rpp, int pmul, int poff,
                           float sign) {
  const int r = get_group_id(1), l = get_sub_group_local_id(), per = K / 16;
  // (use_norm 2: in place without a norm (the queries): a lane whose values are all below the rotated ones has nothing
  //  to do; no sub-group operation follows in that mode)
  if (use_norm == 2 && (l + 1) * per <= K - R) return;
  __global const float* s = src + (size_t)r * K + l * per;
  __global DSDST_T* d = dst + (size_t)(r + drow0) * K + l * per;  // (drow0: the first destination row)
  float v[32];
  float ss = 0.0f;
  for (int i = 0; i < per; ++i) {
    v[i] = s[i];
    ss += v[i] * v[i];
  }
  if (use_norm == 1) {
    ss = sub_group_reduce_add(ss);
    const float rs = rsqrt(ss / K + eps);
    for (int i = 0; i < per; ++i) v[i] = v[i] * rs * w[l * per + i];
  }
  const int r0 = K - R, prow = (r / rpp) * pmul + poff;
  for (int i = 0; i < per; i += 2) {
    const int e = l * per + i;
    if (e >= r0) {
      const float2 cs = tab[(size_t)prow * (R / 2) + (e - r0) / 2];
      const float sn = sign * cs.y, a = v[i], b = v[i + 1];
      v[i] = a * cs.x - b * sn;
      v[i + 1] = a * sn + b * cs.x;
    }
  }
  for (int i = 0; i < per; ++i) DSDST_ST(v[i], d, i);
}

// The compressor: compressed row q (absolute row n0 + q) from the tokens j*rt .. j*rt + rt - 1 (j = n0 + q), each the
// chunk's row p - pos or, before the chunk, a pending row (pend [rt-1][2][D]: values, scores of tokens n0*rt ..):
// latent = sum_u softmax_u(score) * value per channel (rt = 1: the value). grid (D, nnew).
__kernel void ds_compress(__global const float* cv, __global const float* cg, __global const float* pend, int D, int rt,
                          int pos, int n0, __global float* lat) {
  const int d = get_global_id(0), q = get_global_id(1), j = n0 + q;
  float sc[8], vv[8], mx = -INFINITY;
  for (int u = 0; u < rt; ++u) {
    const int p = j * rt + u;
    if (p >= pos) {
      vv[u] = cv[(size_t)(p - pos) * D + d];
      sc[u] = rt > 1 ? cg[(size_t)(p - pos) * D + d] : 0.0f;
    } else {
      const int k = p - n0 * rt;
      vv[u] = pend[(size_t)(2 * k) * D + d];
      sc[u] = pend[(size_t)(2 * k + 1) * D + d];
    }
    mx = fmax(mx, sc[u]);
  }
  if (rt == 1) {
    lat[(size_t)q * D + d] = vv[0];
    return;
  }
  float z = 0.0f, a = 0.0f;
  for (int u = 0; u < rt; ++u) {
    const float e = exp(sc[u] - mx);
    z += e;
    a += e * vv[u];
  }
  lat[(size_t)q * D + d] = a / z;
}

// The chunk's tokens n1*rt .. pos+T-1 (the group not complete yet) into the pending rows. grid (D, npend).
__kernel void ds_pend_store(__global const float* cv, __global const float* cg, __global float* pend, int D, int rt,
                            int pos, int n1) {
  const int d = get_global_id(0), k = get_global_id(1), p = n1 * rt + k;
  pend[(size_t)(2 * k) * D + d] = cv[(size_t)(p - pos) * D + d];
  pend[(size_t)(2 * k + 1) * D + d] = rt > 1 ? cg[(size_t)(p - pos) * D + d] : 0.0f;
}

// Indexer scores of queries tq0 .. tq0 + Tq - 1 (chunk rows) against the compressed rows' index keys:
// score[t][j] = sum_h w[t][h] / sqrt(ID * IH) * relu(iq[t][h] . ik[j]) for the rows the query sees
// (j < (pos + t + 1) / rt), else -inf; with a candidate map (cand [Tq][nbmax] bytes): rows outside its kept blocks
// -inf too. grid (rows padded to 64, Tq), local (64, 1).
__kernel void ds_ix_scores(__global const float* iq, __global const float* iw, __global const DSKV_T* ik, int IH, int ID,
                           int nrows, int pos, int rt, int tq0, __global float* sc, int ld, __global const uchar* cand,
                           int use_cand, int nbmax, int bs) {
  const int j = get_global_id(0), tl = get_global_id(1), t = tq0 + tl;
  if (j >= nrows) return;
  const int nv = (pos + t + 1) / rt;
  float s = -INFINITY;
  if (j < nv && (!use_cand || cand[(size_t)t * nbmax + j / bs])) {
    s = 0.0f;
    const float wsc = rsqrt((float)(ID * IH));
    __global const DSKV_T* kr = ik + (size_t)j * ID;
    for (int h = 0; h < IH; ++h) {
      __global const float* qr = iq + ((size_t)t * IH + h) * ID;
      float d = 0.0f;
      for (int i = 0; i < ID; ++i) d += qr[i] * DSKV_LD(kr, i);
      s += iw[(size_t)t * IH + h] * wsc * fmax(d, 0.0f);
    }
  }
  sc[(size_t)tl * ld + j] = s;
}

// ds_ix_scores with a lane per row (16 rows a sub-group, one query): each row's index key read once, 16 values at a
// time, for all IH heads; each head's query from a block read, broadcast. Per score the same operations in the same
// order as ds_ix_scores (d over the ID dims in order, then the heads in order). IH <= 32, ID % 16 == 0.
// grid (rows padded to 64, Tq), local (64, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ds_ix_scores16(__global const float* iq, __global const float* iw, __global const DSKV_T* ik, int IH,
                             int ID, int nrows, int pos, int rt, int tq0, __global float* sc, int ld,
                             __global const uchar* cand, int use_cand, int nbmax, int bs) {
  const int j = get_global_id(0), tl = get_global_id(1), t = tq0 + tl;
  const int nv = (pos + t + 1) / rt;
  const bool live = j < nrows && j < nv && (!use_cand || cand[(size_t)t * nbmax + j / bs]);
  __global const DSKV_T* kr = ik + (size_t)(live ? j : 0) * ID;
  __global const float* qb = iq + (size_t)t * IH * ID;
  float d[32];
  for (int h = 0; h < 32; ++h) d[h] = 0.0f;
  for (int c = 0; c < ID / 16; ++c) {
    const float16 kv = live ? DSKV_LD16(kr, c) : (float16)0.0f;
    const float kk[16] = {kv.s0, kv.s1, kv.s2, kv.s3, kv.s4, kv.s5, kv.s6, kv.s7, kv.s8, kv.s9, kv.sa, kv.sb, kv.sc, kv.sd, kv.se, kv.sf};
#ifdef DS_IH  // (the head count at build time: the loop unrolled, d[] in registers)
#pragma unroll
    for (int h = 0; h < DS_IH; ++h) {
#else
    for (int h = 0; h < IH; ++h) {
#endif
      const float qc = as_float(intel_sub_group_block_read((__global const uint*)(qb + (size_t)h * ID + 16 * c)));
#pragma unroll
      for (int i = 0; i < 16; ++i) d[h] += BC16(qc, i) * kk[i];
    }
  }
  if (j >= nrows) return;
  float s = -INFINITY;
  if (live) {
    s = 0.0f;
    const float wsc = rsqrt((float)(ID * IH));
    for (int h = 0; h < IH; ++h) s += iw[(size_t)t * IH + h] * wsc * fmax(d[h], 0.0f);
  }
  sc[(size_t)tl * ld + j] = s;
}

// Block maxima of the scores (blocks of bs rows), the block of the query's newest visible row +inf.
// grid (nbmax, Tq).
__kernel void ds_block_max(__global const float* sc, int ld, int pos, int rt, int tq0, int bs, __global float* bsc, int ldb) {
  const int b = get_global_id(0), tl = get_global_id(1);
  const int nv = (pos + tq0 + tl + 1) / rt, nb = (nv + bs - 1) / bs;
  float m = -INFINITY;
  if (b < nb) {
    if (b == nb - 1) {
      m = INFINITY;
    } else {
      for (int j = b * bs; j < b * bs + bs && j < nv; ++j) m = fmax(m, sc[(size_t)tl * ld + j]);
    }
  }
  bsc[(size_t)tl * ldb + b] = m;
}

inline uint ds_key(float f) {  // (float order as unsigned order; -inf lowest of the finite ones' side)
  const uint u = as_uint(f);
  return (u & 0x80000000u) ? ~u : u | 0x80000000u;
}

#define DS_TK_MAX 2048
// Per query: the k largest of n scores (-inf never), as indices in increasing order into sel[t][0..k) and the count
// into nsel[t]; equal scores: the lower index first. A radix select over the order-preserving keys, then an ordered
// gather. grid (256, Tq), local (256, 1); k <= DS_TK_MAX.
__kernel void ds_topk(__global const float* sc, int ld, int n, int k, int pos, int rt, int tq0, int per_query_n,
                      int bs_div, __global int* sel, __global int* nsel, int ldsel) {
  const int tl = get_group_id(1), l = get_local_id(0);
  // (per_query_n: n = the query's visible rows, or, with bs_div, its blocks)
  int nn = n;
  if (per_query_n) {
    const int nv = (pos + tq0 + tl + 1) / rt;
    nn = bs_div ? (nv + bs_div - 1) / bs_div : nv;
  }
  __global const float* s = sc + (size_t)tl * ld;
  __local int hist[256];
  __local uint pre_s, need_s;
  __local int cnt_s;
  const uint ninf = ds_key(-INFINITY);
  // valid count
  int c = 0;
  for (int j = l; j < nn; j += 256) c += ds_key(s[j]) > ninf;
  c = work_group_reduce_add(c);
  const int kk = min(k, c);
  __global int* out = sel + (size_t)(tq0 + tl) * ldsel;
  if (kk == 0) {
    if (l == 0) nsel[tq0 + tl] = 0;
    return;
  }
  // the kk-th largest key, 8 bits at a time from the top
  uint prefix = 0, mask = 0;
  int need = kk;  // (how many of the keys with this prefix are still to take)
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = l; i < 256; i += 256) hist[i] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = l; j < nn; j += 256) {
      const uint key = ds_key(s[j]);
      if (key > ninf && (key & mask) == prefix) atomic_inc(&hist[(key >> shift) & 255]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0) {
      int acc = 0, b = 255;
      for (; b > 0; --b) {
        if (acc + hist[b] >= need) break;
        acc += hist[b];
      }
      pre_s = prefix | ((uint)b << shift);
      need_s = (uint)(need - acc);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    prefix = pre_s;
    need = (int)need_s;
    mask |= 255u << shift;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  // prefix: the threshold key; take every key above it and the first `need` equal to it (lowest indices)
  __local int idx[DS_TK_MAX];
  if (l == 0) cnt_s = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int j = l; j < nn; j += 256) {
    const uint key = ds_key(s[j]);
    if (key > prefix) idx[atomic_inc(&cnt_s)] = j;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int base = cnt_s;  // (= kk - need)
  int taken = 0;
  for (int j0 = 0; j0 < nn && taken < need; j0 += 256) {  // (taken, need: the same in every work-item)
    const int j = j0 + l;
    const int eq = j < nn && ds_key(s[j]) == prefix ? 1 : 0;
    const int o = work_group_scan_exclusive_add(eq);
    if (eq && taken + o < need) idx[base + taken + o] = j;
    taken += work_group_reduce_add(eq);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // sort the kk indices (bitonic, padded to a power of two)
  int P = 1;
  while (P < kk) P <<= 1;
  for (int i = kk + l; i < P; i += 256) idx[i] = 0x7FFFFFFF;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int size = 2; size <= P; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = l; i < P; i += 256) {
        const int pa = i ^ stride;
        if (pa > i) {
          const int a = idx[i], b = idx[pa];
          const bool up = (i & size) == 0;
          if ((a > b) == up) {
            idx[i] = b;
            idx[pa] = a;
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  for (int i = l; i < kk; i += 256) out[i] = idx[i];
  if (l == 0) nsel[tq0 + tl] = kk;
}

// The candidate map of queries tq0.. (zeroed before): the kept blocks (rows of block indices) set. grid (k, Tq).
__kernel void ds_cand_map(__global const int* bsel, __global const int* nbsel, int ldsel, int tq0, __global uchar* cand,
                          int nbmax) {
  const int i = get_global_id(0), tl = get_global_id(1);
  if (i < nbsel[tq0 + tl]) cand[(size_t)(tq0 + tl) * nbmax + bsel[(size_t)(tq0 + tl) * ldsel + i]] = 1;
}

// Attention of query row t (absolute position pos + t), head h: keys = the window positions max(0, p - W + 1) .. p
// (the chunk's kv rows from pos on, the ring before it: slot s % W), then the selected compressed rows; V = K; the
// sink adds exp(sink_h - m) to the denominator; scale 1/sqrt(D). The output's last R values rotated back (inverse
// RoPE at p) and stored group-major: att[g][t][(h % hpg) * D + i], g = h / hpg. One sub-group per (t, h): lane l holds
// values l*32 .. l*32 + 31 (D = 512). grid (16 * H, T), local (16, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ds_attn(__global const float* q, __global const DSKV_T* kv, __global const DSKV_T* ring, int W,
                      __global const DSKV_T* cc, __global const int* sel, __global const int* nsel, int use_sel, int ldsel,
                      __global const float* sinks, __global const float2* tab, int R, int poff, int pos, int H, int hpg,
                      int Mp, __global float* att) {
  const int h = get_global_id(0) / 16, t = get_group_id(1), l = get_sub_group_local_id();  // (16 lanes a head: any heads per work-group)
  const int D = 512, p = pos + t;
  float qv[32], o[32];
  __global const float* qr = q + ((size_t)t * H + h) * D + l * 32;
  for (int i = 0; i < 32; ++i) {
    qv[i] = qr[i];
    o[i] = 0.0f;
  }
  const float scale = rsqrt((float)D);
  float m = sinks[h], z = 1.0f;
  const int s0 = max(0, p - W + 1);
  const int nc = use_sel ? nsel[t] : 0;
  for (int kk = s0; kk <= p + nc; ++kk) {
    __global const DSKV_T* kr;
    if (kk <= p) kr = kk >= pos ? kv + (size_t)(kk - pos) * D : ring + (size_t)(kk % W) * D;
    else kr = cc + (size_t)sel[(size_t)t * ldsel + (kk - p - 1)] * D;
    kr += l * 32;
    float kv32[32], d = 0.0f;
    {  // (two 16-value loads: the same values as 32 single ones)
      const float16 ka = DSKV_LD16(kr, 0), kb = DSKV_LD16(kr, 1);
      vstore16(ka, 0, kv32);
      vstore16(kb, 1, kv32);
    }
    for (int i = 0; i < 32; ++i) d += qv[i] * kv32[i];
    d = sub_group_reduce_add(d) * scale;
    const float mn = fmax(m, d), cr = exp(m - mn), pe = exp(d - mn);
    z = z * cr + pe;
    for (int i = 0; i < 32; ++i) o[i] = o[i] * cr + pe * kv32[i];
    m = mn;
  }
  const float iz = 1.0f / z;
  for (int i = 0; i < 32; ++i) o[i] *= iz;
  const int r0 = D - R;
  for (int i = 0; i < 32; i += 2) {
    const int e = l * 32 + i;
    if (e >= r0) {
      const float2 cs = tab[(size_t)(t + poff) * (R / 2) + (e - r0) / 2];
      const float a = o[i], b = o[i + 1];
      o[i] = a * cs.x + b * cs.y;
      o[i + 1] = -a * cs.y + b * cs.x;
    }
  }
  const int g = h / hpg;
  __global float* out = att + ((size_t)g * Mp + t) * (hpg * D) + (h % hpg) * D + l * 32;
  for (int i = 0; i < 32; ++i) out[i] = o[i];
}

// ds_attn for passes of 1-8 rows, the keys of a (row, head) split over S sub-groups (flash-decoding: a single token
// otherwise ran 64 sub-groups in all): split s takes keys [s * per, (s + 1) * per) of the row's list (window first,
// then the selected rows), the sink in split 0 only; its unnormalized output, max and sum into part[t][h][s][D + 2].
// ds_attn_comb: the splits in order, out = sum o_s e^(m_s - M) / sum z_s e^(m_s - M), then ds_attn's inverse RoPE and
// group-major store. grid (16 * H, T, S), local (16, 1, 1); grid (16 * H, T), local (16, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ds_attn_split(__global const float* q, __global const DSKV_T* kv, __global const DSKV_T* ring, int W,
                            __global const DSKV_T* cc, __global const int* sel, __global const int* nsel, int use_sel,
                            int ldsel, __global const float* sinks, int pos, int H, int S, __global float* part) {
  const int h = get_global_id(0) / 16, t = get_group_id(1), s = get_group_id(2), l = get_sub_group_local_id();
  const int D = 512, p = pos + t;
  float qv[32], o[32];
  __global const float* qr = q + ((size_t)t * H + h) * D + l * 32;
  for (int i = 0; i < 32; ++i) {
    qv[i] = qr[i];
    o[i] = 0.0f;
  }
  const float scale = rsqrt((float)D);
  float m = s == 0 ? sinks[h] : -INFINITY, z = s == 0 ? 1.0f : 0.0f;
  const int s0 = max(0, p - W + 1), nw = p - s0 + 1;
  const int nc = use_sel ? nsel[t] : 0, n = nw + nc, per = (n + S - 1) / S;
  for (int i0 = s * per; i0 < min(n, (s + 1) * per); ++i0) {
    const int kk = i0 < nw ? s0 + i0 : p + 1 + (i0 - nw);
    __global const DSKV_T* kr;
    if (kk <= p) kr = kk >= pos ? kv + (size_t)(kk - pos) * D : ring + (size_t)(kk % W) * D;
    else kr = cc + (size_t)sel[(size_t)t * ldsel + (kk - p - 1)] * D;
    kr += l * 32;
    float kv32[32], d = 0.0f;
    {  // (two 16-value loads: the same values as 32 single ones)
      const float16 ka = DSKV_LD16(kr, 0), kb = DSKV_LD16(kr, 1);
      vstore16(ka, 0, kv32);
      vstore16(kb, 1, kv32);
    }
    for (int i = 0; i < 32; ++i) d += qv[i] * kv32[i];
    d = sub_group_reduce_add(d) * scale;
    const float mn = fmax(m, d), cr = exp(m - mn), pe = exp(d - mn);
    z = z * cr + pe;
    for (int i = 0; i < 32; ++i) o[i] = o[i] * cr + pe * kv32[i];
    m = mn;
  }
  __global float* pp = part + (((size_t)t * H + h) * S + s) * (D + 2);
  for (int i = 0; i < 32; ++i) pp[l * 32 + i] = o[i];
  if (l == 0) {
    pp[D] = m;
    pp[D + 1] = z;
  }
}
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ds_attn_comb(__global const float* part, int S, __global const float2* tab, int R, int poff, int H,
                           int hpg, int Mp, __global float* att) {
  const int h = get_global_id(0) / 16, t = get_group_id(1), l = get_sub_group_local_id();  // (16 lanes a head: any heads per work-group)
  const int D = 512;
  __global const float* pb = part + ((size_t)t * H + h) * S * (D + 2);
  float M = -INFINITY;
  for (int s = 0; s < S; ++s) M = fmax(M, pb[(size_t)s * (D + 2) + D]);
  float o[32], Z = 0.0f;
  for (int i = 0; i < 32; ++i) o[i] = 0.0f;
  for (int s = 0; s < S; ++s) {
    __global const float* pp = pb + (size_t)s * (D + 2);
    const float w = exp(pp[D] - M);
    Z += pp[D + 1] * w;
    for (int i = 0; i < 32; ++i) o[i] += pp[l * 32 + i] * w;
  }
  const float iz = 1.0f / Z;
  for (int i = 0; i < 32; ++i) o[i] *= iz;
  const int r0 = D - R;
  for (int i = 0; i < 32; i += 2) {
    const int e = l * 32 + i;
    if (e >= r0) {
      const float2 cs = tab[(size_t)(t + poff) * (R / 2) + (e - r0) / 2];
      const float a = o[i], b = o[i + 1];
      o[i] = a * cs.x + b * cs.y;
      o[i + 1] = -a * cs.y + b * cs.x;
    }
  }
  const int g = h / hpg;
  __global float* out = att + ((size_t)g * Mp + t) * (hpg * D) + (h % hpg) * D + l * 32;
  for (int i = 0; i < 32; ++i) out[i] = o[i];
}

// Prompt chunks: ds_attn's arithmetic arranged as Gemma's attn_fa_gh (ops_attn_g.cl), for 16 heads at once: a
// work-group = one row x 16 heads, GH_FS sub-groups. Per step each sub-group takes a block of 16 keys of the row's
// list (window then selected rows, ds_attn's order), lane = key: its score for the 16 heads (each head's query
// broadcast from a block read), into local memory; then every sub-group runs the blocks' softmax updates in order for
// the 16 heads and P.V (V = K) for its 512 / GH_FS dims. The sink starts each head's running max and lane 0's sum.
// One sub-group per (row, head) re-read the keys for each head and paid a 16-lane reduction and an exp per key and
// head (ds_attn: 0.23 TFLOPS at the real widths on the laptop). grid (16 * GH_FS, H / 16, T), local (16 * GH_FS, 1, 1).
#define GH_FS 8
#define GH_GD (512 / GH_FS / 16)  // output dims per lane and head (4)
inline __global const DSKV_T* ds_keyrow(int i, int nw, int s0, int p, int pos, int W, __global const DSKV_T* kv,
                                     __global const DSKV_T* ring, __global const DSKV_T* cc, __global const int* selr) {
  const int D = 512;
  if (i < nw) {
    const int kk = s0 + i;
    return kk >= pos ? kv + (size_t)(kk - pos) * D : ring + (size_t)(kk % W) * D;
  }
  return cc + (size_t)selr[i - nw] * D;
}
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ds_attn_gh(__global const float* q, __global const DSKV_T* kv, __global const DSKV_T* ring, int W,
                         __global const DSKV_T* cc, __global const int* sel, __global const int* nsel, int use_sel,
                         int ldsel, __global const float* sinks, __global const float2* tab, int R, int poff, int pos,
                         int H, int hpg, int Mp, __global float* att) {
  __local float sc[GH_FS][16][16];  // [block of the step][head][key]
  const int lane = get_sub_group_local_id(), sgi = get_sub_group_id(), hg = get_group_id(1), t = get_group_id(2);
  const int D = 512, p = pos + t, s0 = max(0, p - W + 1), nw = p - s0 + 1;
  const int n = nw + (use_sel ? nsel[t] : 0), nb = (n + 15) / 16;
  __global const int* selr = sel + (size_t)t * ldsel;
  __global const float* qb = q + ((size_t)t * H + hg * 16) * D;
  const float scale = rsqrt((float)D);
  float mx[16], lp[16];
  float4 o[16];
#pragma unroll
  for (int h = 0; h < 16; ++h) {
    mx[h] = sinks[hg * 16 + h];
    lp[h] = lane == 0 ? 1.0f : 0.0f;  // (the sink's exp(sink - mx) = 1, scaled with the rest from here on)
    o[h] = 0.0f;
  }
  for (int bs = 0; bs < nb; bs += GH_FS) {
    {  // scores of block bs + sgi, lane = key
      const int b = bs + sgi, i = b * 16 + lane;
      const bool valid = b < nb && i < n;
      __global const DSKV_T* kr = valid ? ds_keyrow(i, nw, s0, p, pos, W, kv, ring, cc, selr) : kv;
      float s[16];
#pragma unroll
      for (int h = 0; h < 16; ++h) s[h] = 0.0f;
      if (b < nb)
        for (int c = 0; c < D / 16; ++c) {
          const float16 kk = valid ? DSKV_LD16(kr, c) : (float16)0.0f;
#pragma unroll
          for (int h = 0; h < 16; ++h) {
            const float qc = as_float(intel_sub_group_block_read((__global const uint*)(qb + (size_t)h * D + 16 * c)));
            float a = s[h];
            a = fma(BC16(qc, 0), kk.s0, a);  a = fma(BC16(qc, 1), kk.s1, a);
            a = fma(BC16(qc, 2), kk.s2, a);  a = fma(BC16(qc, 3), kk.s3, a);
            a = fma(BC16(qc, 4), kk.s4, a);  a = fma(BC16(qc, 5), kk.s5, a);
            a = fma(BC16(qc, 6), kk.s6, a);  a = fma(BC16(qc, 7), kk.s7, a);
            a = fma(BC16(qc, 8), kk.s8, a);  a = fma(BC16(qc, 9), kk.s9, a);
            a = fma(BC16(qc, 10), kk.sa, a); a = fma(BC16(qc, 11), kk.sb, a);
            a = fma(BC16(qc, 12), kk.sc, a); a = fma(BC16(qc, 13), kk.sd, a);
            a = fma(BC16(qc, 14), kk.se, a); a = fma(BC16(qc, 15), kk.sf, a);
            s[h] = a;
          }
        }
#pragma unroll
      for (int h = 0; h < 16; ++h) sc[sgi][h][lane] = valid ? s[h] * scale : -INFINITY;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int ib = 0; ib < GH_FS && bs + ib < nb; ++ib) {
      const int b = bs + ib;
      const bool valid = b * 16 + lane < n;
      float pr[16];
#pragma unroll
      for (int h = 0; h < 16; ++h) {
        const float sv = sc[ib][h][lane];
        const float mn = fmax(mx[h], sub_group_reduce_max(sv));  // (mx starts at the sink: always finite)
        const float corr = exp(mx[h] - mn);
        pr[h] = valid ? exp(sv - mn) : 0.0f;
        lp[h] = lp[h] * corr + pr[h];
        o[h] *= corr;
        mx[h] = mn;
      }
      for (int j = 0; j < 16; ++j) {
        const int i = b * 16 + j;
        if (i >= n) break;  // (the same for every lane)
        const float4 vv = DSKV_LD4(ds_keyrow(i, nw, s0, p, pos, W, kv, ring, cc, selr) + sgi * (D / GH_FS), lane);
#pragma unroll
        for (int h = 0; h < 16; ++h) o[h] = fma((float4)sub_group_broadcast(pr[h], j), vv, o[h]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const int r0 = D - R, e0 = sgi * (D / GH_FS) + GH_GD * lane;  // (this lane's 4 dims)
#pragma unroll
  for (int h = 0; h < 16; ++h) {
    const float L = sub_group_reduce_add(lp[h]);
    float4 v = o[h] / L;
    if (e0 >= r0) {  // (the inverse RoPE of the rotated dims: pairs (e0, e0+1), (e0+2, e0+3))
      const float2 c0 = tab[(size_t)(t + poff) * (R / 2) + (e0 - r0) / 2], c1 = tab[(size_t)(t + poff) * (R / 2) + (e0 - r0) / 2 + 1];
      const float a0 = v.s0, b0 = v.s1, a1 = v.s2, b1 = v.s3;
      v.s0 = a0 * c0.x + b0 * c0.y;
      v.s1 = -a0 * c0.y + b0 * c0.x;
      v.s2 = a1 * c1.x + b1 * c1.y;
      v.s3 = -a1 * c1.y + b1 * c1.x;
    }
    const int hh = hg * 16 + h, g = hh / hpg;
    vstore4(v, 0, att + ((size_t)g * Mp + t) * (hpg * D) + (hh % hpg) * D + e0);
  }
}

// The window ring after a chunk: positions max(pos, pos + T - W) .. pos + T - 1 into slots p % W. grid (D, n).
__kernel void ds_ring_store(__global const DSKV_T* kv, __global DSKV_T* ring, int W, int D, int pos, int T) {
  const int d = get_global_id(0), q = get_global_id(1);
  const int p = max(pos, pos + T - W) + q;
  ring[(size_t)(p % W) * D + d] = kv[(size_t)(p - pos) * D + d];
}

// Engram on the streams of row t: per stream s, g = sigmoid(signed sqrt(sum_d x[s][d] k[s][d] gate[s][d] *
// rsqrt(mean x^2 + eps) * rsqrt(mean k^2 + eps) / sqrt(E))), x[s] += g * value (kv[t] = [k0 .. k3 | value]).
// grid (256, T * HC), local (256, 1).
__kernel void ds_engram(__global float* x, __global const float* kv, __global const float* gate, int E, float eps) {
  const int ts = get_group_id(1), t = ts / DS_HC, s = ts % DS_HC, l = get_local_id(0);
  __global float* xr = x + ((size_t)t * DS_HC + s) * E;
  __global const float* kr = kv + ((size_t)t * (DS_HC + 1) + s) * E;
  __global const float* vr = kv + ((size_t)t * (DS_HC + 1) + DS_HC) * E;
  float xx = 0.0f, kk = 0.0f, dt = 0.0f;
  for (int i = l; i < E; i += 256) {
    const float a = xr[i], b = kr[i];
    xx += a * a;
    kk += b * b;
    dt += a * b * gate[(size_t)s * E + i];
  }
  xx = work_group_reduce_add(xx);
  kk = work_group_reduce_add(kk);
  dt = work_group_reduce_add(dt);
  const float dot = dt * rsqrt(xx / E + eps) * rsqrt(kk / E + eps) * rsqrt((float)E);
  const float g = 1.0f / (1.0f + exp(-(dot >= 0.0f ? 1.0f : -1.0f) * sqrt(fmax(fabs(dot), 1e-6f))));
  for (int i = l; i < E; i += 256) xr[i] += g * vr[i];
}

// ---- DeepSeek-V4.1 DSpark drafter (zero/engine_dspark_ds41.h)
// Mean over the HC residual streams of rows row_off .., each row written to dst[r][E]. grid (E, rows), local (256, 1).
__kernel void dsd_tap_mean(__global const float* x, int row_off, int E, __global float* dst) {
  const int i = get_global_id(0), r = get_group_id(1);
  if (i >= E) return;
  __global const float* xr = x + (size_t)(row_off + r) * DS_HC * E + i;
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < DS_HC; ++j) s += xr[(size_t)j * E];
  dst[(size_t)r * E + i] = s * (1.0f / (float)DS_HC);
}
// Concatenates the target taps (nt <= 4) of rows row_off .. into out[r][nt * E]. grid (256, rows), local (256, 1).
__kernel void dsd_concat_taps(__global const float* t0, __global const float* t1, __global const float* t2,
                              __global const float* t3, int nt, int E, int row_off, __global float* out) {
  const int r = get_group_id(1), l = get_local_id(0), K = nt * E, sr = row_off + r;
  __global float* o = out + (size_t)r * K;
  for (int k = l; k < K; k += get_local_size(0)) {
    const int j = k / E, i = k - j * E;
    const size_t off = (size_t)sr * E + i;
    float v = 0.0f;
    if (j == 0) v = t0[off];
    else if (j == 1) v = t1[off];
    else if (j == 2) v = t2[off];
    else if (j == 3) v = t3[off];
    o[k] = v;
  }
}
// Copies committed kv rows kvh[r] at positions p0 + r into ring slots p % W. grid (D, n).
__kernel void dsd_ring_scatter(__global const float* kvh, __global float* ring, int W, int D, int p0, int n) {
  const int d = get_global_id(0), r = get_global_id(1);
  if (r >= n || d >= D) return;
  const int p = p0 + r;
  ring[(size_t)(p % W) * D + d] = kvh[(size_t)r * D + d];
}
// Non-causal block attention (draft block rows 0 .. B - 1 at positions pos .. pos + B - 1): keys = the ring's last
// W committed positions max(0, pos - W) .. pos - 1 (the whole block shares the sliding window of its first query,
// the anchor at pos; llama.cpp's DSpark loader adds 1 to n_swa so the anchor's mask row reaches W positions before
// it), every block row (positions pos .. pos + B - 1), and the sink.
// V = K, scale 1/sqrt(512), inverse plain RoPE (R = 64) of the output at the query position (tab: cos/sin of the
// block's positions pos .. pos + B - 1, R/2 float2 a row), group-major store.
// One sub-group per (row, head): lane l holds dims l*32 .. l*32 + 31. grid (16 * H, B), local (16, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void dsd_attn(__global const float* q, __global const float* kb, __global const float* ring,
                       __global const float* sinks, __global const float2* tab, int W, int pos, int B, int H,
                       int hpg, int Mp, __global float* att) {
  const int h = get_global_id(0) / 16, t = get_group_id(1), l = get_sub_group_local_id();
  const int D = 512;
  float qv[32], o[32];
  __global const float* qr = q + ((size_t)t * H + h) * D + l * 32;
  for (int i = 0; i < 32; ++i) {
    qv[i] = qr[i];
    o[i] = 0.0f;
  }
  const float scale = rsqrt((float)D);
  float m = sinks[h], z = 1.0f;
  const int cnt = min(pos, W), k0 = pos - cnt;
  for (int kk = k0; kk < pos + B; ++kk) {
    __global const float* kr = kk < pos ? ring + (size_t)(kk % W) * D + l * 32
                                        : kb + (size_t)(kk - pos) * D + l * 32;
    float kv32[32], d = 0.0f;
    for (int i = 0; i < 32; ++i) {
      kv32[i] = kr[i];
      d += qv[i] * kv32[i];
    }
    d = sub_group_reduce_add(d) * scale;
    const float mn = fmax(m, d), cr = exp(m - mn), pe = exp(d - mn);
    z = z * cr + pe;
    for (int i = 0; i < 32; ++i) o[i] = o[i] * cr + pe * kv32[i];
    m = mn;
  }
  const float iz = 1.0f / z;
  for (int i = 0; i < 32; ++i) o[i] *= iz;
  const int r0 = D - 64;
  for (int i = 0; i < 32; i += 2) {
    const int e = l * 32 + i;
    if (e >= r0) {
      const int j = (e - r0) / 2;
      const float2 cs = tab[(size_t)t * 32 + j];
      const float a = o[i], b = o[i + 1];
      o[i] = a * cs.x + b * cs.y;
      o[i + 1] = -a * cs.y + b * cs.x;
    }
  }
  const int g = h / hpg;
  __global float* out = att + ((size_t)g * Mp + t) * (hpg * D) + (h % hpg) * D + l * 32;
  for (int i = 0; i < 32; ++i) out[i] = o[i];
}
// DeepSeek-V4.1 DSpark GPU head: one draft's Markov row from the BF16 table and the confidence from hidden | markov.
// markov_w1 is [vocab][R] bf16, conf is [E | R] f32. grid (256), local (256, 1): one float a thread at R = 256.
__kernel void dsd_markov_gather(__global const ushort* w1, __global const int* tokp, int R, int E,
                                __global const float* conf, __global const float* hidden, int row,
                                __global float* markov, __global float* conf_out, int conf_row) {
  const int l = get_local_id(0), n = get_local_size(0);
  const int tok = tokp[0];
  float dot = 0.0f;
  for (int r = l; r < R; r += n) {
    const float v = as_float((uint)w1[(size_t)tok * R + r] << 16);
    markov[r] = v;
    dot += conf[E + r] * v;
  }
  __global const float* h = hidden + (size_t)row * E;
  for (int j = l; j < E; j += n) dot += conf[j] * h[j];
  dot = work_group_reduce_add(dot);
  if (l == 0) conf_out[conf_row] = 1.0f / (1.0f + exp(-dot));
}
// Argmax of base_logits[row] + markov bias, ties to the lower id. One work-group of 256. Writes into the draft row's
// slot and updates tokp for the next Markov step, so the whole chain runs on the GPU with no host read per draft.
__kernel void dsd_argmax_bias(__global const float* base, int row, int nloc, __global const float* bias,
                              __global int* out_id, int out_row, __global int* tokp, __global float* out_val,
                              int val_row) {
  __local float sv[256];
  __local int si[256];
  const int l = get_local_id(0), n = get_local_size(0);
  float bv = -INFINITY;
  int bi = nloc;
  __global const float* br = base + (size_t)row * nloc;
  for (int j = l; j < nloc; j += n) {
    const float v = br[j] + bias[j];
    if (v > bv || (v == bv && j < bi)) {
      bv = v;
      bi = j;
    }
  }
  sv[l] = bv;
  si[l] = bi;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = n / 2; s > 0; s >>= 1) {
    if (l < s) {
      const float ov = sv[l + s];
      const int oi = si[l + s];
      if (ov > sv[l] || (ov == sv[l] && oi < si[l])) {
        sv[l] = ov;
        si[l] = oi;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l == 0) {
    const int pick = si[0] < nloc ? si[0] : 0;
    out_id[out_row] = pick;
    out_val[val_row] = sv[0];
    tokp[0] = pick;
  }
}

// Replicate one anchor embedding row into the hyper-connection streams of block row 0: x[c][E] = row[E].
// grid (ceil(E/256)*256, DS_HC), local (256, 1)
__kernel void dsd_fill_anchor(__global float* x, __global const float* row, int E) {
  const int i = get_global_id(0), c = get_group_id(1);
  if (i < E) x[(size_t)c * E + i] = row[i];
}

// Restores the mask rows of the drafter block's input (rows HC .. B*HC-1 of x, flattening [row][HC][E]) from the
// immutable mask copy kept on the GPU (WP6: the mask token embedding is uploaded once; the block's ds_expand
// overwrites x in place, so the rows are copied back before each draft). grid (E, (B-1)*HC), local (256, 1).
__kernel void dsd_fill_mask(__global float* x, __global const float* mask, int E, int row0) {
  const int i = get_global_id(0), r = get_group_id(1);
  if (i < E) x[(size_t)(row0 + r) * E + i] = mask[(size_t)r * E + i];
}

// Phase 6: stochastic DSpark draft sampling on the owner GPU. A draft row's logits (base[row] + Markov bias) choose
// the top kq <= DSD_QMAX candidates in exact (logit descending, id ascending) order: dsd_sample_part takes each
// vocabulary block's top kq, dsd_sample_merge joins the block lists, applies the sampler's top-k -> min_p / top_p ->
// temperature chain (tools/sampler.h draw), writes the normalized proposal (q_ids/q_p, padded -1/0) and draws the
// draft token from it. The draw uniform is a splitmix64 hash of (seed, pos, step + 1).
#define DSD_QMAX 64
#define DSD_SNBLK 32
static inline ulong dsd_hash64(ulong x) {
  x += 0x9E3779B97F4A7C15UL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
  return x ^ (x >> 31);
}
// grid (DSD_SNBLK), local (256, 1): cv/ci hold nblk * kq candidates (logit, id), -INF / nloc when padded.
__kernel void dsd_sample_part(__global const float* base, __global const float* bias, int row, int nloc, int nblk,
                              int kq, __global float* cv, __global int* ci) {
  __local float sv[256];
  __local int si[256];
  __local float pv;
  __local int pi;
  const int l = get_local_id(0), n = get_local_size(0), blk = get_group_id(0);
  const int chunk = (nloc + nblk - 1) / nblk;
  const int lo = blk * chunk, hi = min(nloc, lo + chunk);
  __global const float* br = base + (size_t)row * nloc;
  float prev_v = INFINITY;
  int prev_i = -1;
  for (int r = 0; r < kq; ++r) {
    float bv = -INFINITY;
    int bi = nloc;
    for (int j = lo + l; j < hi; j += n) {
      const float v = br[j] + bias[j];
      if ((v < prev_v || (v == prev_v && j > prev_i)) && (v > bv || (v == bv && j < bi))) { bv = v; bi = j; }
    }
    sv[l] = bv;
    si[l] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = n / 2; s > 0; s >>= 1) {
      if (l < s) {
        const float ov = sv[l + s];
        const int oi = si[l + s];
        if (ov > sv[l] || (ov == sv[l] && oi < si[l])) { sv[l] = ov; si[l] = oi; }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0) {
      const int id = si[0] < nloc ? si[0] : nloc;
      ci[(size_t)blk * kq + r] = id;
      cv[(size_t)blk * kq + r] = id < nloc ? sv[0] : -INFINITY;
      pv = id < nloc ? sv[0] : -INFINITY;
      pi = id < nloc ? id : nloc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    prev_v = pv;
    prev_i = pi;
  }
}
// One work-group of 256: merge the block lists into the top kq, build q and draw the token (tokp[0]).
__kernel void dsd_sample_merge(__global const float* cv, __global const int* ci, int nblk, int nloc, int kq,
                               float temp, float top_p, float min_p, ulong seed, int pos, int step, int qrow,
                               __global int* q_ids_out, __global float* q_p_out, __global int* out_id, int out_row,
                               __global int* tokp) {
  __local float sv[256];
  __local int si[256];
  __local float sel_v[DSD_QMAX];
  __local int sel_i[DSD_QMAX];
  __local float pv;
  __local int pi;
  const int l = get_local_id(0), n = get_local_size(0);
  const int total = nblk * kq;
  float prev_v = INFINITY;
  int prev_i = -1;
  for (int r = 0; r < kq; ++r) {
    float bv = -INFINITY;
    int bi = nloc;
    for (int e = l; e < total; e += n) {
      const int id = ci[e];
      const float v = cv[e];
      if (id < nloc && (v < prev_v || (v == prev_v && id > prev_i)) && (v > bv || (v == bv && id < bi))) {
        bv = v;
        bi = id;
      }
    }
    sv[l] = bv;
    si[l] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = n / 2; s > 0; s >>= 1) {
      if (l < s) {
        const float ov = sv[l + s];
        const int oi = si[l + s];
        if (ov > sv[l] || (ov == sv[l] && oi < si[l])) { sv[l] = ov; si[l] = oi; }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0) {
      sel_v[r] = sv[0];
      sel_i[r] = si[0] < nloc ? si[0] : nloc;
      pv = si[0] < nloc ? sv[0] : -INFINITY;
      pi = si[0] < nloc ? si[0] : nloc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    prev_v = pv;
    prev_i = pi;
  }
  if (l == 0) {
    __global int* qid = q_ids_out + (size_t)qrow * DSD_QMAX;
    __global float* qp = q_p_out + (size_t)qrow * DSD_QMAX;
    int nv = 0;
    while (nv < kq && sel_i[nv] < nloc) ++nv;
    if (nv == 0) {
      sel_i[0] = 0;
      sel_v[0] = 0.0f;
      nv = 1;
    }
    if (!(temp > 0.0f)) {  // greedy proposal: the top candidate as a point mass
      for (int i = 0; i < DSD_QMAX; ++i) {
        qid[i] = i == 0 ? sel_i[0] : -1;
        qp[i] = i == 0 ? 1.0f : 0.0f;
      }
      out_id[out_row] = sel_i[0];
      tokp[0] = sel_i[0];
      return;
    }
    float pr[DSD_QMAX];
    const float mx = sel_v[0];
    float z = 0.0f;
    for (int i = 0; i < nv; ++i) {
      pr[i] = exp((sel_v[i] - mx) / temp);
      z += pr[i];
    }
    int nk = nv;
    float cum = 0.0f;
    for (int i = 0; i < nv; ++i) {
      pr[i] /= z;
      if (min_p > 0.0f && pr[i] < min_p * pr[0]) {
        nk = max(1, i);
        break;
      }
      cum += pr[i];
      if (cum >= top_p) {
        nk = i + 1;
        break;
      }
    }
    float tot = 0.0f;
    for (int i = 0; i < nk; ++i) tot += pr[i];
    const ulong h = dsd_hash64(seed ^ ((ulong)(uint)pos * 0x9E3779B97F4A7C15UL) ^
                               ((ulong)(uint)(step + 1) * 0xC2B2AE3D27D4EB4FUL));
    const float u = (float)(h >> 40) * (1.0f / 16777216.0f);
    float cumq = 0.0f;
    int pick = nk - 1;
    bool chosen = false;
    for (int i = 0; i < nk && i < DSD_QMAX; ++i) {
      const float q = tot > 0.0f ? pr[i] / tot : (i == 0 ? 1.0f : 0.0f);
      qid[i] = sel_i[i];
      qp[i] = q;
      cumq += q;
      if (!chosen && u < cumq) {
        pick = i;
        chosen = true;
      }
    }
    for (int i = nk; i < DSD_QMAX; ++i) {
      qid[i] = -1;
      qp[i] = 0.0f;
    }
    out_id[out_row] = sel_i[pick];
    tokp[0] = sel_i[pick];
  }
}

// Un-normed collapse of the streams with the mix's pre weights (first HC entries): out[t][E]. grid (256, T), local (256, 1).
__kernel void dsd_collapse_raw(__global const float* x, __global const float* mix, int E, __global float* out) {
  const int t = get_group_id(1), l = get_local_id(0);
  __global const float* xr = x + (size_t)t * DS_HC * E;
  __global const float* mx = mix + (size_t)t * DS_MIX;
  __global float* o = out + (size_t)t * E;
  float pw[DS_HC];
#pragma unroll
  for (int j = 0; j < DS_HC; ++j) pw[j] = mx[j];
  for (int i = l; i < E; i += get_local_size(0)) {
    float y = 0.0f;
#pragma unroll
    for (int j = 0; j < DS_HC; ++j) y += pw[j] * xr[(size_t)j * E + i];
    o[i] = y;
  }
}
