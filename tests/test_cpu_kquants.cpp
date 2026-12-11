// The CPU experts' K-quant dot products (zero/cpu/cpu_experts.h dot_kq, ARC_XCPU, #146) against src/quants.h's
// dequant_row in double: Q2_K / Q3_K / Q4_K / Q5_K / Q6_K rows of random superblocks, random int8 activations with a
// scale per 32, in the GGUF layout and the GPU raw form (gpu_raw_sb: the same results, bit for bit). Model-free.
// usage: test_cpu_kquants   (prints "test_cpu_kquants: all passed")
#include "../zero/cpu/cpu_experts.h"
#include <cstdio>
#include <random>
#include <vector>

int main() {
  std::mt19937 rng(12345);
  std::uniform_int_distribution<int> byte(0, 255), act(-127, 127);
  std::uniform_real_distribution<float> scale(0.001f, 0.05f);
  const uint32_t types[] = {GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K};
  int fails = 0, checked = 0;
  for (uint32_t t : types) {
    const size_t bb = gguf_sb_bytes(t), bp = raw_padded_sb_bytes(t);
    const cpux::Kern kg = cpux::kern(t, false), kr = cpux::kern(t, true);
    if (!kg.dot || !kr.dot || kg.sb != bb || kr.sb != bp || kg.blk != 256) {
      printf("%s: kernel missing or wrong sizes (sb %zu / %zu, want %zu / %zu)\n", ggml_type_name(t), kg.sb, kr.sb, bb, bp);
      ++fails;
      continue;
    }
    for (int K : {256, 512, 2048}) {
      for (int rep = 0; rep < 50; ++rep) {
        const int ns = K / 256;
        std::vector<uint8_t> row(ns * bb), raw(ns * bp);
        for (auto& b : row) b = (uint8_t)byte(rng);
        for (int s = 0; s < ns; ++s) {  // (the f16 d / dmin fields: finite values)
          uint8_t* x = row.data() + s * bb;
          const uint16_t d = f32_to_fp16(scale(rng)), m = f32_to_fp16(scale(rng));
          switch (t) {
            case GGML_Q2_K: memcpy(x + 80, &d, 2); memcpy(x + 82, &m, 2); break;
            case GGML_Q3_K: memcpy(x + 108, &d, 2); break;
            case GGML_Q4_K: case GGML_Q5_K: memcpy(x, &d, 2); memcpy(x + 2, &m, 2); break;
            case GGML_Q6_K: memcpy(x + 208, &d, 2); break;
          }
          gpu_raw_sb(t, x, raw.data() + s * bp);
        }
        std::vector<int8_t> aq(K);
        std::vector<float> as(K / 32), w(K);
        for (auto& a : aq) a = (int8_t)act(rng);
        for (auto& s : as) s = scale(rng);
        dequant_row(t, row.data(), K, w.data());
        double ref = 0, mag = 0;
        for (int i = 0; i < K; ++i) {
          const double term = (double)w[i] * aq[i] * as[i / 32];
          ref += term;
          mag += std::fabs(term);
        }
        const float got = kg.dot(K, row.data(), aq.data(), as.data());
        const float gotr = kr.dot(K, raw.data(), aq.data(), as.data());
        const double err = std::fabs(got - ref);
        ++checked;
        if (!(err <= 1e-5 * mag + 1e-6) || got != gotr) {
          if (fails < 10)
            printf("%s K %d: got %.7g (raw form %.7g), reference %.7g, error %.3g of %.3g\n", ggml_type_name(t), K, got,
                   gotr, ref, err, mag);
          ++fails;
        }
      }
    }
  }
  if (fails) {
    printf("test_cpu_kquants: %d of %d FAILED\n", fails, checked);
    return 1;
  }
  printf("test_cpu_kquants: all passed (%d rows)\n", checked);
  return 0;
}
