// CPU check that requant_rows_q8_0's fused decode-and-quantize path is byte-for-byte the old
// dequant_row + quantize_rows_q8_0 path for the float types used at model load.
#include "../src/quants.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

static std::vector<uint8_t> ref_requant(uint32_t type, const uint8_t* data, size_t row_bytes, int N, int K) {
  const int R = 1024;
  std::vector<uint8_t> out;
  out.reserve((size_t)N * (K / 32) * 34);
  std::vector<float> f((size_t)std::min(N, R) * K);
  for (int n0 = 0; n0 < N; n0 += R) {
    const int n = std::min(R, N - n0);
    for (int r = 0; r < n; ++r) dequant_row(type, data + (size_t)(n0 + r) * row_bytes, K, f.data() + (size_t)r * K);
    const std::vector<uint8_t> q = quantize_rows_q8_0(f.data(), n, K);
    out.insert(out.end(), q.begin(), q.end());
  }
  return out;
}

int main() {
  std::mt19937 rng(12345);
  const int N = 7, K = 256;
  int bad = 0, cases = 0;
  auto check = [&](uint32_t type, const std::vector<uint8_t>& src, size_t row_bytes) {
    const auto got = requant_rows_q8_0(type, src.data(), row_bytes, N, K);
    const auto ref = ref_requant(type, src.data(), row_bytes, N, K);
    ++cases;
    const bool same = got.size() == ref.size() && std::memcmp(got.data(), ref.data(), got.size()) == 0;
    printf("type %u: %s (%zu bytes)\n", type, same ? "equal" : "DIFFER", got.size());
    if (!same) ++bad;
  };
  // F32, F16 and BF16: random finite values
  {
    std::vector<float> v((size_t)N * K);
    for (float& x : v) x = std::uniform_real_distribution<float>(-8.0f, 8.0f)(rng);
    std::vector<uint8_t> f32((size_t)v.size() * 4);
    std::memcpy(f32.data(), v.data(), f32.size());
    check(GGML_F32, f32, (size_t)K * 4);
    std::vector<uint8_t> f16((size_t)v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
      const uint16_t h = f32_to_fp16(v[i]);
      std::memcpy(f16.data() + i * 2, &h, 2);
    }
    check(GGML_F16, f16, (size_t)K * 2);
    std::vector<uint8_t> bf16((size_t)v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
      uint32_t u;
      std::memcpy(&u, &v[i], 4);
      const uint16_t h = (uint16_t)(u >> 16);
      std::memcpy(bf16.data() + i * 2, &h, 2);
    }
    check(GGML_BF16, bf16, (size_t)K * 2);
  }
  // MXFP8: 33 bytes per 32 values, scale then 32 E4M3 codes
  {
    std::vector<uint8_t> src((size_t)N * (K / 32) * 33);
    for (size_t i = 0; i < src.size(); i += 33) {
      src[i] = (uint8_t)(120 + rng() % 20);  // a few exponents; never 0xFF (NaN)
      for (int j = 1; j < 33; ++j) src[i + j] = (uint8_t)(rng() & 0xFF);
    }
    check(GGML_MXFP8, src, (size_t)(K / 32) * 33);
  }
  // MXFP8_BASALT: 132 bytes per 128 values, 4 scales then 4 x 32 E4M3 codes
  {
    std::vector<uint8_t> src((size_t)N * (K / 128) * 132);
    for (size_t i = 0; i < src.size(); i += 132) {
      for (int s = 0; s < 4; ++s) src[i + s] = (uint8_t)(120 + rng() % 20);
      for (int j = 4; j < 132; ++j) src[i + j] = (uint8_t)(rng() & 0xFF);
    }
    check(GGML_MXFP8_BASALT, src, (size_t)(K / 128) * 132);
  }
  printf("%d cases, %d differ\n", cases, bad);
  return bad ? 1 : 0;
}
