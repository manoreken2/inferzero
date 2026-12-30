// STQ-Trellis PAIR1 (basalt .basalt packs, W16/W18): the PAIR1 codebook, the tail-biting tile codewords, a CPU
// reference decode/gemv and the expert forward used to check the OpenCL kernel (zero/kernels/stq_pair.cl).
//
// W = diag(suh) H_128 inner H_128 diag(svh), so y = svh * H_128 (inner^T (H_128 (suh * x))).  A PAIR1 tile is 2 n bytes
// of 256 steps of n / 16 bits (n even, 16..64); one codeword (the odd weight's 16-bit window, tail-biting) decodes to two
// fp16 weights: product = cw * mult (uint32 wrap), w0 = halfSumScaled(product & mask0), w1 = halfSumScaled(rotl(product,
// rot) & mask1), halfSumScaled(h) = f16(f16(h lo) + f16(h hi)) * 4096 (one fp16 rounding each).  Tiles are pair-major
// [OT/2][IT][2][n] u16: tile (kt, nt) is at ((nt / 2) * IT + kt) * 4 n + (nt % 2) * 2 n bytes.
// PAIR1_ROWS is Sushi's table (src/exl3/codebook_tables.zig, MIT) as basalt carries it; pair1-w16-v1 digest c089b4eb.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace stq {

constexpr int kHad = 128;
constexpr int kWindow = 16;
constexpr int kTypeBase = 192;      // W16: 192..212 -> n = 24..64; 213..216 -> n = 16..22
constexpr int kTypeExtBase = 213;
constexpr int kTypeExtCount = 4;
constexpr int kTypeW18Base = 217;   // W18: 217..227 -> n = 44..64
constexpr int kMinN = 16;
constexpr int kMaxN = 64;
constexpr float kInvSqrtHad = 0.08838834764831845f;  // 1 / sqrt(128)

struct PairRow {
  uint32_t mult, rot, mask0, mask1;
};

// One row per even n = 16..64 (n = 16..22 reuse the n24/n26 row, as basalt does).
inline const PairRow& pair_row(int n) {
  static const PairRow kRows[25] = {
      {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n16
      {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n18
      {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n20
      {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n22
      {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n24
      {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},   // n26
      {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n28
      {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n30
      {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},   // n32
      {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},  // n34
      {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},  // n36
      {0x46C63E17u, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n38
      {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},  // n40
      {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n42
      {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n44
      {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n46
      {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n48
      {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n50
      {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n52
      {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},  // n54
      {0x82439F67u, 19, 0x8E6E8F9Au, 0x8E258FAEu},  // n56
      {0xE2C7FC0Du, 19, 0x8F408FB0u, 0x8F918F89u},  // n58
      {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},  // n60
      {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},  // n62
      {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},  // n64
  };
  if (n < kMinN || n > kMaxN || (n & 1)) throw std::runtime_error("stq: PAIR1 rate n=" + std::to_string(n));
  return kRows[(n - kMinN) / 2];
}

// The halfword count n of a PAIR1 type id; 0 for another type.
inline int pair_n(int type) {
  if (type >= kTypeBase && type <= kTypeBase + (kMaxN - 24) / 2) return 24 + 2 * (type - kTypeBase);
  if (type >= kTypeExtBase && type < kTypeExtBase + kTypeExtCount) return kMinN + 2 * (type - kTypeExtBase);
  if (type >= kTypeW18Base && type <= kTypeW18Base + (kMaxN - 44) / 2) return 44 + 2 * (type - kTypeW18Base);
  return 0;
}

// The codeword window width (16 or 18) of a PAIR1 type; 0 for another type.
inline int pair_window(int type) {
  if (type >= kTypeBase && type <= kTypeBase + (kMaxN - 24) / 2) return 16;
  if (type >= kTypeExtBase && type < kTypeExtBase + kTypeExtCount) return 16;
  if (type >= kTypeW18Base && type <= kTypeW18Base + (kMaxN - 44) / 2) return 18;
  return 0;
}

inline bool pair_supported(int type) { return pair_n(type) > 0; }

// Bytes of a matrix's pair-major trellis: n_in * n_out * n / 128.
inline size_t matrix_bytes(int type, int64_t n_in, int64_t n_out) {
  return (size_t)(n_in * n_out * pair_n(type) / 128);
}

// ---- fp16 conversions (round to nearest even, subnormals and overflow as IEEE) ----
inline float f16_to_f32(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while (!(m & 0x400u)) { m <<= 1; --e; }
      bits = sign | (uint32_t)((e + 127) << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline uint16_t f32_to_f16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = x & 0x80000000u;
  const uint32_t abs = x & 0x7fffffffu;
  if (abs >= 0x47800000u) {  // overflow, inf, NaN
    if (abs > 0x7f800000u) return (uint16_t)((sign >> 16) | 0x7e00u | ((abs & 0x7fffffu) >> 13));
    return (uint16_t)((sign >> 16) | 0x7c00u);
  }
  if (abs < 0x38800000u) {  // zero or subnormal
    const uint32_t exp = abs >> 23;
    if (exp == 0) return (uint16_t)(sign >> 16);
    uint32_t mant = (abs & 0x7fffffu) | 0x800000u;
    const int shift = 126 - (int)exp;
    uint32_t m = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (m & 1u))) ++m;
    return (uint16_t)((sign >> 16) | m);  // m == 0x400 becomes the smallest normal (0x0400)
  }
  uint32_t exp = (abs >> 23) - 112;
  uint32_t mant = abs & 0x7fffffu;
  const uint32_t rem = mant & 0x1fffu;
  uint32_t m = mant >> 13;
  if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
    ++m;
    if (m == 0x400u) {
      m = 0;
      ++exp;
      if (exp >= 31) return (uint16_t)((sign >> 16) | 0x7c00u);
    }
  }
  return (uint16_t)((sign >> 16) | (exp << 10) | m);
}

inline uint32_t rotl32(uint32_t v, uint32_t r) { return (v << r) | (v >> (32 - r)); }

// halfSumScaled of a uint32 word, as fp16 bits: f16(f16(lo) + f16(hi)) then * 4096, one rounding each.
inline uint16_t half_sum_scaled(uint32_t h) {
  const float lo = f16_to_f32((uint16_t)(h & 0xffffu));
  const float hi = f16_to_f32((uint16_t)(h >> 16));
  const uint16_t sum = f32_to_f16(lo + hi);
  return f32_to_f16(f16_to_f32(sum) * 4096.0f);
}

inline void decode_pair(uint32_t cw, const PairRow& p, uint16_t& w0, uint16_t& w1) {
  const uint32_t product = cw * p.mult;
  w0 = half_sum_scaled(product & p.mask0);
  w1 = half_sum_scaled(rotl32(product, p.rot) & p.mask1);
}

// The window-bit window ending at bit e of a tail-biting tile of n/2 uint32 words (little-endian).
inline uint32_t window_bits(const uint8_t* tile, int n, int window, int e) {
  const int nw = n / 2;
  const int hi = (e - 1) / 32;
  const int lo = (hi + nw - 1) % nw;
  uint32_t a, b;
  std::memcpy(&a, tile + 4 * lo, 4);
  std::memcpy(&b, tile + 4 * hi, 4);
  const uint64_t v = ((uint64_t)a << 32) | b;
  return (uint32_t)(v >> ((hi + 1) * 32 - e)) & ((1u << window) - 1u);
}

// Pair j's window ends at bit ((2j + 2) n) >> 4.
inline void tile_codewords(const uint8_t* tile, int n, int window, uint32_t cw[128]) {
  for (int j = 0; j < 128; ++j) cw[j] = window_bits(tile, n, window, ((2 * j + 2) * n) >> 4);
}

// One tile's 256 fp16 weights, w[input * 16 + output] = row * 16 + column; the odd weight's window is the codeword.
inline void decode_tile(const uint8_t* tile, int n, int window, const PairRow& p, float w[256]) {
  uint32_t cw[128];
  tile_codewords(tile, n, window, cw);
  for (int j = 0; j < 128; ++j) {
    uint16_t w0, w1;
    decode_pair(cw[j], p, w0, w1);
    const int in = 2 * ((j / 4) % 4) + 8 * (j % 2);
    const int out = j / 16 + 8 * ((j % 4) / 2);
    w[16 * in + out] = f16_to_f32(w0);
    w[16 * (in + 1) + out] = f16_to_f32(w1);
  }
}

// A pair-major tile (kt, nt) of a matrix: [OT/2][IT][2][n] u16.
inline const uint8_t* tile_at(const uint8_t* w, int n, int n_in, int kt, int nt) {
  const int it = n_in / 16;
  return w + (size_t)((nt / 2) * it + kt) * 4 * n + (size_t)(nt % 2) * 2 * n;
}

// The reference: a pair-major trellis decoded to its inner matrix, out[r * n_in + k] (row r = output).
inline void decode_inner(int type, const uint8_t* w, int n_in, int n_out, float* out) {
  const int n = pair_n(type), window = pair_window(type);
  const PairRow& p = pair_row(n);
  const int it = n_in / 16, ot = n_out / 16;
  float wv[256];
  for (int nt = 0; nt < ot; ++nt)
    for (int kt = 0; kt < it; ++kt) {
      decode_tile(tile_at(w, n, n_in, kt, nt), n, window, p, wv);
      for (int i = 0; i < 16; ++i)
        for (int o = 0; o < 16; ++o) out[(size_t)(16 * nt + o) * n_in + 16 * kt + i] = wv[16 * i + o];
    }
}

// ---- double-precision dense reference (the formulas of basalt's stq_dense_ref_f64) ----
// out = H_128(scale * x) per 128-block (scale_first) or scale * H_128(x) (output finish); scale is fp16 bits.
inline void rot128_f64(const double* in, const uint16_t* scale, int n, double* out, bool scale_first) {
  if (n % kHad) throw std::runtime_error("stq: rotation length not a multiple of 128");
  for (int base = 0; base < n; base += kHad) {
    double v[kHad];
    for (int i = 0; i < kHad; ++i) {
      const double s = f16_to_f32(scale[base + i]);
      v[i] = scale_first ? in[base + i] * s : in[base + i];
    }
    for (int d = 1; d < kHad; d <<= 1)
      for (int i = 0; i < kHad; i += 2 * d)
        for (int j = 0; j < d; ++j) {
          const double a = v[i + j], b = v[i + j + d];
          v[i + j] = a + b;
          v[i + j + d] = a - b;
        }
    for (int i = 0; i < kHad; ++i) {
      const double s = f16_to_f32(scale[base + i]);
      const double h = v[i] * std::sqrt(1.0 / (double)kHad);
      out[base + i] = scale_first ? h : h * s;
    }
  }
}

inline void rot_scale_f64(const float* x, const uint16_t* suh, int n, double* out) {
  std::vector<double> xd((size_t)n);
  for (int i = 0; i < n; ++i) xd[(size_t)i] = (double)x[i];
  rot128_f64(xd.data(), suh, n, out, true);
}

inline void rot_out_f64(const double* z, const uint16_t* svh, int n, double* out) {
  rot128_f64(z, svh, n, out, false);
}

// z[o] = sum_k inner[o][k] * xr[k] (output-major inner), double accumulation.
inline void gemv_inner_f64(int type, const uint8_t* w, int n_in, int n_out, const double* xr, double* z) {
  const int n = pair_n(type), window = pair_window(type);
  const PairRow& p = pair_row(n);
  const int it = n_in / 16, ot = n_out / 16;
  float wv[256];
  for (int o = 0; o < n_out; ++o) z[o] = 0.0;
  for (int nt = 0; nt < ot; ++nt) {
    double acc[16] = {};
    for (int kt = 0; kt < it; ++kt) {
      decode_tile(tile_at(w, n, n_in, kt, nt), n, window, p, wv);
      const double* xk = xr + 16 * kt;
      for (int i = 0; i < 16; ++i) {
        const double xi = xk[i];
        for (int o = 0; o < 16; ++o) acc[o] += (double)wv[16 * i + o] * xi;
      }
    }
    for (int o = 0; o < 16; ++o) z[16 * nt + o] = acc[o];
  }
}

inline void read_f16_vec(const uint8_t* p, int n, std::vector<uint16_t>& out) {
  out.resize((size_t)n);
  std::memcpy(out.data(), p, (size_t)n * 2);
}

struct ExpertRef {
  int ne = 0, nf = 0;
  int gu_type = 0, up_type = 0, d_type = 0;
  size_t gate_off = 0, up_off = 0, down_off = 0, vec_off = 0, total = 0;
  // The blob tail is suh_g[ne] svh_g[nf] suh_u[ne] svh_u[nf] suh_d[nf] svh_d[ne] fp16.
  int suh_g = 0, svh_g = 0, suh_u = 0, svh_u = 0, suh_d = 0, svh_d = 0;
};

inline ExpertRef expert_ref_layout(int ne, int nf, int gu_type, int up_type, int d_type) {
  if (!pair_supported(gu_type) || !pair_supported(up_type) || !pair_supported(d_type))
    throw std::runtime_error("stq: not a PAIR1 expert type");
  if (ne % 128 || nf % 128) throw std::runtime_error("stq: expert widths must be multiples of 128");
  ExpertRef f;
  f.ne = ne, f.nf = nf;
  f.gu_type = gu_type, f.up_type = up_type, f.d_type = d_type;
  f.gate_off = 0;
  f.up_off = matrix_bytes(gu_type, ne, nf);
  f.down_off = f.up_off + matrix_bytes(up_type, ne, nf);
  f.vec_off = f.down_off + matrix_bytes(d_type, nf, ne);
  f.total = f.vec_off + 6 * (size_t)(ne + nf);
  f.suh_g = 0;
  f.svh_g = ne;
  f.suh_u = ne + nf;
  f.svh_u = 2 * ne + nf;
  f.suh_d = 2 * (ne + nf);
  f.svh_d = 2 * (ne + nf) + nf;
  return f;
}

// One expert's forward in double: y[ne] = down(swiglu(gate(x), up(x))).  swiglu_limit 10 as DeepSeek-V4.1 (gate capped
// above at the limit, up clamped to [-limit, limit] before silu(gate) * up).
inline void expert_forward_f64(const ExpertRef& f, const uint8_t* blob, const float* x, double* y,
                               float swiglu_limit = 10.0f) {
  const uint8_t* vec = blob + f.vec_off;
  std::vector<uint16_t> v((size_t)3 * (f.ne + f.nf));  // six fp16 vectors = 3 * (ne + nf) halfwords
  std::memcpy(v.data(), vec, v.size() * 2);
  const uint16_t* suh_g = v.data() + f.suh_g;
  const uint16_t* svh_g = v.data() + f.svh_g;
  const uint16_t* suh_u = v.data() + f.suh_u;
  const uint16_t* svh_u = v.data() + f.svh_u;
  const uint16_t* suh_d = v.data() + f.suh_d;
  const uint16_t* svh_d = v.data() + f.svh_d;
  std::vector<double> xg((size_t)f.ne), xu((size_t)f.ne), zg((size_t)f.nf), zu((size_t)f.nf);
  std::vector<double> g((size_t)f.nf), u((size_t)f.nf), h((size_t)f.nf), xd((size_t)f.nf), zd((size_t)f.ne);
  rot_scale_f64(x, suh_g, f.ne, xg.data());
  gemv_inner_f64(f.gu_type, blob + f.gate_off, f.ne, f.nf, xg.data(), zg.data());
  rot_out_f64(zg.data(), svh_g, f.nf, g.data());
  rot_scale_f64(x, suh_u, f.ne, xu.data());
  gemv_inner_f64(f.up_type, blob + f.up_off, f.ne, f.nf, xu.data(), zu.data());
  rot_out_f64(zu.data(), svh_u, f.nf, u.data());
  const double lim = swiglu_limit;
  for (int r = 0; r < f.nf; ++r) {
    double gg = g[(size_t)r], uu = u[(size_t)r];
    if (lim > 0) {
      if (gg > lim) gg = lim;
      if (uu > lim) uu = lim;
      if (uu < -lim) uu = -lim;
    }
    h[(size_t)r] = (gg / (1.0 + std::exp(-gg))) * uu;
  }
  std::vector<float> hf((size_t)f.nf);
  for (int r = 0; r < f.nf; ++r) hf[(size_t)r] = (float)h[(size_t)r];
  rot_scale_f64(hf.data(), suh_d, f.nf, xd.data());
  gemv_inner_f64(f.d_type, blob + f.down_off, f.nf, f.ne, xd.data(), zd.data());
  rot_out_f64(zd.data(), svh_d, f.ne, y);
}

}  // namespace stq
