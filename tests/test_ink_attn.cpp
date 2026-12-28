// Checks Inkling 2's prompt attention kernels (zero/kernels/ops_inkling.cl) against a CPU computation in double on
// random data: ink_attn_pp at 1 and 3 q heads a sub-group (byte for byte the same) and ink_attn_pt, 16 keys a tile,
// without and with its V prefetch (byte for byte the same). The cases are the tile's edges: rows with fewer keys than a
// tile, a last tile past the row's own position, a sliding window whose first key lies inside a ring cache's tile and
// wraps in it, keys past the distance bias's reach, a tile whose scores are all below the zero sink logit, and scores
// that grow fast (a correction in most tiles). usage: test_ink_attn (from the repository's folder)
#include "../src/clrt.h"
#include "../src/quants.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

int main() {
  std::string src;
  for (const char* f : {"ops.cl", "gemm/tile.h.cl", "ink_conv.h.cl", "ops_inkling.cl"})
    src += read_file(std::string("zero/kernels/") + f);
  ClRt cl;
  if (!cl.init()) return 1;
  struct Case {
    const char* what;
    int pos0, T, window, cap, ext;
    float qscale, sink;  // (the scores' size; the sink every row and head subtracts)
  };
  const Case cases[] = {
      {"fewer keys than a tile", 0, 21, 0, 64, 64, 1.0f, 0.0f},
      {"global, keys past ext", 290, 18, 0, 320, 64, 1.0f, 0.0f},
      {"a window, the ring wraps", 290, 18, 100, 128, 64, 1.0f, 0.0f},
      {"a window, an odd ring", 301, 37, 100, 139, 1024, 1.0f, 0.5f},
      {"all below the sink", 70, 12, 0, 96, 32, 1.0f, 40.0f},
      {"large scores", 200, 20, 0, 224, 64, 30.0f, -5.0f},
  };
  const int D = 128, H = 6, HKV = 2, G = H / HKV, RW = 4;
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  int fails = 0;
  for (int NREL : {16, 24}) {
    for (const Case& c : cases) {
      const int P = c.pos0 + c.T;
      std::vector<float> q((size_t)c.T * H * D), r((size_t)c.T * H * NREL), sink((size_t)c.T * H), gate(q.size()),
          bias((size_t)c.ext * NREL), kf((size_t)P * HKV * D), vf(kf.size());
      for (float& x : q) x = nd(rng) * c.qscale;
      for (float& x : r) x = nd(rng) * 0.3f;
      for (float& x : sink) x = c.sink + nd(rng) * 0.2f;
      for (float& x : gate) x = nd(rng);
      for (float& x : bias) x = nd(rng);
      // (the caches: position p at slot p % cap; a slot no key was written to holds NaN, so a wrong read shows)
      std::vector<uint16_t> kc((size_t)HKV * c.cap * D, 0x7E00), vc(kc.size(), 0x7E00);
      for (int p = 0; p < P; ++p)
        for (int g = 0; g < HKV; ++g)
          for (int d = 0; d < D; ++d) {
            const size_t at = ((size_t)g * c.cap + p % c.cap) * D + d, i = ((size_t)p * HKV + g) * D + d;
            kc[at] = f32_to_fp16(nd(rng)), vc[at] = f32_to_fp16(nd(rng));
            kf[i] = fp16_to_f32(kc[at]), vf[i] = fp16_to_f32(vc[at]);
          }
      std::vector<double> ref(q.size(), 0.0);
      for (int t = 0; t < c.T; ++t)
        for (int h = 0; h < H; ++h) {
          const int pos = c.pos0 + t, lo = c.window > 0 ? std::max(0, pos - c.window + 1) : 0;
          const size_t th = (size_t)t * H + h;
          std::vector<double> s;
          double mx = 0.0, z = 0.0;  // (the zero sink logit)
          for (int p = lo; p <= pos; ++p) {
            double a = 0.0, b = 0.0;
            for (int d = 0; d < D; ++d) a += (double)q[th * D + d] * kf[((size_t)p * HKV + h / G) * D + d];
            if (pos - p < c.ext)
              for (int j = 0; j < NREL; ++j) b += (double)bias[(size_t)(pos - p) * NREL + j] * r[th * NREL + j];
            s.push_back(a / std::sqrt((double)D) + b - sink[th]);
            mx = std::max(mx, s.back());
          }
          z = std::exp(-mx);
          for (double& x : s) z += x = std::exp(x - mx);
          for (int d = 0; d < D; ++d) {
            double o = 0.0;
            for (int p = lo; p <= pos; ++p) o += s[p - lo] * vf[((size_t)p * HKV + h / G) * D + d];
            ref[th * D + d] = o / z / (1.0 + std::exp(-(double)gate[th * D + d]));
          }
        }
      auto in = [&](auto& v) { return cl.buffer(CL_MEM_READ_ONLY, v.size() * sizeof(v[0]), v.data()); };
      cl_mem bq = in(q), br = in(r), bs = in(sink), bg = in(gate), bk = in(kc), bv = in(vc), bb = in(bias);
      cl_mem bo = cl.buffer(CL_MEM_READ_WRITE, q.size() * 4);
      std::vector<float> pp, pt;
      auto form = [&](const char* name, int nh, const char* more, double limit, std::vector<float>& same) {
        const std::string o = "-cl-std=CL3.0 -cl-mad-enable -DINK_LS=256 -DINK_D=128 -DINK_EXT=1024 -DIAP_NH=" +
                              std::to_string(nh) + more;
        cl_kernel k = cl.kernel(cl.build(src, o), name);
        std::vector<float> got(q.size(), NAN);
        CL_CHECK(clEnqueueWriteBuffer(cl.queue, bo, CL_TRUE, 0, got.size() * 4, got.data(), 0, nullptr, nullptr));
        int ext = c.ext, nrel = NREL, hh = H, hk = HKV, p0 = c.pos0, win = c.window, cap = c.cap, TN = c.T, rw = RW;
        set_args(k, 0, bq, br, bs, bg, bk, bv, bb, ext, nrel, bo, hh, hk, p0, win, cap, TN, rw);
        const size_t ls = (size_t)16 * (G / nh) * RW, gs = ls * HKV * ((c.T + RW - 1) / RW);
        CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 1, nullptr, &gs, &ls, 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl.queue, bo, CL_TRUE, 0, got.size() * 4, got.data(), 0, nullptr, nullptr));
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < got.size(); ++i) num += (got[i] - ref[i]) * (got[i] - ref[i]), den += ref[i] * ref[i];
        const double er = std::sqrt(num / std::max(den, 1e-300));
        const bool bit = same.empty() || !memcmp(same.data(), got.data(), got.size() * 4);
        const bool ok = er < limit && bit;  // (a NaN fails)
        printf("NREL %2d %-26s %s %d%-11s rel err %.2e%s %s\n", NREL, c.what, name, nh, more, er,
               same.empty() ? "" : bit ? ", bit-identical" : ", NOT bit-identical", ok ? "OK" : "FAIL");
        fails += !ok;
        if (same.empty()) same = got;
      };
      form("ink_attn_pp", 1, "", 5e-6, pp);
      form("ink_attn_pp", 3, "", 5e-6, pp);
      form("ink_attn_pt", 1, "", 1e-5, pt);
      form("ink_attn_pt", 3, "", 1e-5, pt);
      form("ink_attn_pt", 3, " -DIAT_PF", 1e-5, pt);
      for (cl_mem b : {bq, br, bs, bg, bk, bv, bb, bo}) clReleaseMemObject(b);
    }
  }
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails ? 1 : 0;
}
