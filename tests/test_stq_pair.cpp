// STQ-Trellis PAIR1 reference checks (no GPU, no model): the codebook's fp16 pair values against the converter's
// reference (tools/convert/stq.py, pair1-w16-v1 digest c089b4eb), tail-biting tile windows, the pair-major tile
// weights, the v8 blob layout and the 128-wide rotation (H_128).
#include "../src/stq_pair.h"
#include <algorithm>
#include <cstdio>
#include <vector>

static int failures = 0;
static void check(bool ok, const char* what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", what);
  }
}

static void test_pair_values() {
  struct Case {
    int n;
    uint16_t w0[8], w1[8];
  };
  // cw = {0, 1, 2, 0x1234, 0x5555, 0x8000, 0xABCD, 0xFFFF}; values printed by stq.pair_decode(n)
  static const Case cases[] = {
      {30, {0x0000, 0xB440, 0x38E2, 0x3C91, 0x2A98, 0x3E00, 0xBF34, 0x3192},
       {0x0000, 0xB806, 0xB016, 0x37FC, 0x3962, 0x3845, 0x2ECC, 0x3D92}},
      {32, {0x0000, 0xB440, 0x3D93, 0x3822, 0x3C47, 0x3E02, 0xB962, 0xB19E},
       {0x0000, 0xB804, 0xB01A, 0xB086, 0x9400, 0xB843, 0x3880, 0x3DA0}},
      {34, {0x0000, 0x3FA6, 0xB568, 0x3A6D, 0x3064, 0x3F0A, 0x3A4D, 0xB778},
       {0x0000, 0x3610, 0x3C59, 0xB898, 0x27E0, 0xB85C, 0xBAE4, 0x3984}},
      {36, {0x0000, 0x3FA6, 0xB568, 0x3A6D, 0x3064, 0x3F0A, 0x3A4D, 0xB778},
       {0x0000, 0x3610, 0x3C59, 0xB898, 0x27E0, 0xB85C, 0xBAE4, 0x3984}},
      {38, {0x0000, 0x3FA4, 0x9800, 0x3A99, 0x31C4, 0x3E0A, 0x3AAD, 0xB7C8},
       {0x0000, 0x3610, 0x3C59, 0xB898, 0x27E0, 0xB85C, 0xBAE4, 0x3984}},
      {40, {0x0000, 0x3FA6, 0xB568, 0x3A6D, 0x3064, 0x3F0A, 0x3A4D, 0xB778},
       {0x0000, 0x3610, 0x3C59, 0xB898, 0x27E0, 0xB85C, 0xBAE4, 0x3984}},
      {42, {0x0000, 0xB5B2, 0xBE90, 0xBEAA, 0xBF01, 0xA6E0, 0x3512, 0xBCF0},
       {0x0000, 0xB7AF, 0x3F9A, 0x4238, 0xB4A8, 0xB3EE, 0xB90F, 0x3A17}},
  };
  static const uint32_t cw[8] = {0, 1, 2, 0x1234, 0x5555, 0x8000, 0xABCD, 0xFFFF};
  for (const Case& c : cases) {
    const stq::PairRow& row = stq::pair_row(c.n);
    for (int i = 0; i < 8; ++i) {
      uint16_t a = 0, b = 0;
      stq::decode_pair(cw[i], row, a, b);
      if (a != c.w0[i] || b != c.w1[i]) {
        std::printf("FAIL: n=%d cw=0x%04X got %04X %04X expected %04X %04X\n", c.n, cw[i], a, b, c.w0[i], c.w1[i]);
        ++failures;
      }
    }
  }
}

static void test_tile() {
  // a synthetic rate-38 tile: bytes (i * 37 + 11) & 0xff; expected first 8 codewords and the tile weights' fp16 bits
  uint8_t tile[2 * 38];
  for (int i = 0; i < (int)sizeof(tile); ++i) tile[i] = (uint8_t)((i * 37 + 11) & 0xff);
  uint32_t cw[128];
  stq::tile_codewords(tile, 38, 16, cw);
  static const uint16_t want_cw[8] = {0x8737, 0xE6F4, 0xDE95, 0xD2A9, 0x2A98, 0x5300, 0x6016, 0x02C3};
  for (int i = 0; i < 8; ++i) {
    if ((uint16_t)cw[i] != want_cw[i]) {
      std::printf("FAIL: tile cw[%d] = %04X expected %04X\n", i, (unsigned)cw[i] & 0xFFFF, want_cw[i]);
      ++failures;
    }
  }
  float w[256];
  stq::decode_tile(tile, 38, 16, stq::pair_row(38), w);
  static const uint16_t want_w[8] = {0xBC60, 0xBE98, 0x3C88, 0x3D4C, 0x3950, 0xBF8A, 0xB394, 0xB9D2};
  for (int i = 0; i < 8; ++i) {
    const uint16_t got = stq::f32_to_f16(w[16 * (i / 16) + (i % 16)]);
    if (got != want_w[i]) {
      std::printf("FAIL: tile weight[%d] bits %04X expected %04X\n", i, got, want_w[i]);
      ++failures;
    }
  }
}

static void test_layout() {
  // layer 0 expert 0 of DeepSeek-V4.1-Flash-1214-STQ-2.250bpw: gu 199 (n38) x2, down 200 (n40), 5120 x 2304
  const stq::ExpertRef f = stq::expert_ref_layout(5120, 2304, 199, 199, 200);
  check(f.gate_off == 0, "gate offset");
  check(f.up_off == 3502080, "up offset");
  check(f.down_off == 7004160, "down offset");
  check(f.vec_off == 10690560, "vector offset");
  check(f.total == 10735104, "blob bytes");
  check(stq::pair_n(195) == 30 && stq::pair_n(200) == 40 && stq::pair_n(201) == 42 && stq::pair_n(192) == 24 &&
            stq::pair_n(212) == 64 && stq::pair_n(213) == 16 && stq::pair_n(216) == 22 && stq::pair_n(217) == 44 &&
            stq::pair_n(227) == 64 && stq::pair_n(191) == 0 && stq::pair_n(228) == 0,
        "type ids -> rates");
  check(stq::pair_window(200) == 16 && stq::pair_window(220) == 18, "window widths");
}

static void test_rotation() {
  const int n = 128 * 3;
  std::vector<uint16_t> one((size_t)n, 0x3C00);  // fp16 1.0
  std::vector<float> x((size_t)n);
  for (int i = 0; i < n; ++i) x[(size_t)i] = (float)((i * 17) % 23 - 11) * 0.25f;
  std::vector<double> h1((size_t)n);
  stq::rot_scale_f64(x.data(), one.data(), n, h1.data());
  std::vector<float> hf((size_t)n);
  for (int i = 0; i < n; ++i) hf[(size_t)i] = (float)h1[(size_t)i];
  std::vector<double> back((size_t)n);
  stq::rot_scale_f64(hf.data(), one.data(), n, back.data());
  double maxd = 0;
  for (int i = 0; i < n; ++i) maxd = std::max(maxd, std::fabs(back[(size_t)i] - (double)x[(size_t)i]));
  check(maxd < 1e-5, "H_128 squared is the identity");
  // energy preserved per block
  double e0 = 0, e1 = 0;
  for (int i = 0; i < 128; ++i) { e0 += (double)x[(size_t)i] * x[(size_t)i]; e1 += h1[(size_t)i] * h1[(size_t)i]; }
  check(std::fabs(e0 - e1) < 1e-9, "H_128 preserves the block's energy");
}

int main() {
  test_pair_values();
  test_tile();
  test_layout();
  test_rotation();
  if (failures) {
    std::printf("test_stq_pair: %d FAILURES\n", failures);
    return 1;
  }
  std::printf("test_stq_pair: all passed (PAIR1 pair values, tile windows/weights, blob layout, H_128 rotation)\n");
  return 0;
}
