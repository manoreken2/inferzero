// The one-token HC mixers' micro-benchmark (Qwen4 / Flash Next): hc_down1 then hc_up1 (as a generation step
// runs them) over HC_LAYERS distinct weight copies back to back, so each mixer's weights stream from memory as in a
// token. Reports each kernel's time a call and the weights' GB/s. A second ops_flashnext.cl (HC_FILE) is checked bit
// for bit against the default (rinv, lo and mixed) and timed the same way.
// usage: hc_bench [extra build options...]   (from the repository's root: it reads zero/kernels/)
// env: HC_E (2048), HC_N (streams, 4), HC_LR (low rank, 256), HC_NI (inject rows, 4), HC_W (0 Q8_0, 1 BF16 (default),
//      2 F32), HC_LAYERS (80: two mixers a layer of Qwen4's 40), HC_ITERS (20), HC_KS (K slices of hc_down1, 8),
//      HC_FILE (another ops_flashnext.cl), HC_FILE_KS (its K slices, HC_KS)
#include "../src/clrt.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

static int env(const char* k, int def) { return getenv(k) ? atoi(getenv(k)) : def; }

static std::string ops_src(const char* flashnext) {
  std::string s;
  for (const char* p : {"ops.cl", "gemm/tile.h.cl", "ops_attn.cl", "ops_attn_g.cl", "ops_vit.cl"})
    s += read_file(std::string("zero/kernels/") + p) + "\n";
  return s + read_file(flashnext ? flashnext : "zero/kernels/ops_flashnext.cl") + "\n";
}

int main(int argc, char** argv) {
  std::string extra;
  for (int i = 1; i < argc; ++i) extra += std::string(" ") + argv[i];
  const int E = env("HC_E", 2048), HC = env("HC_N", 4), LR = env("HC_LR", 256), NI = env("HC_NI", 4);
  const int WF = env("HC_W", 1), NL = env("HC_LAYERS", 80), iters = env("HC_ITERS", 20);
  const int N = LR + NI, KP = (LR + 255) / 256 * 256, W = HC * E;
  ClRt cl;
  if (!cl.init()) return 1;
  const char* wdef[3] = {"", " -DHC_BF16", " -DHC_F32"};
  const char* wname[3] = {"Q8_0", "BF16", "F32"};
  auto opts = [&](int ks) {
    return std::string("-cl-std=CL3.0 -cl-mad-enable") + wdef[WF] + " -DHC_KS=" + std::to_string(ks) + extra;
  };
  struct Ks { cl_kernel down, up; int ks; };
  auto make = [&](const char* file, int ks) {
    cl_program p = cl.build(ops_src(file), opts(ks));
    return Ks{cl.kernel(p, "hc_down1"), cl.kernel(p, "hc_up1"), ks};
  };
  const Ks k0 = make(nullptr, env("HC_KS", 8));
  const bool alt = getenv("HC_FILE") != nullptr;
  const Ks k1 = alt ? make(getenv("HC_FILE"), env("HC_FILE_KS", k0.ks)) : k0;
  printf("E %d HC %d LR %d NI %d: N %d KP %d | %s | %d mixers | spill down %zu up %zu%s\n", E, HC, LR, NI, N, KP,
         wname[WF], NL, cl.spill_bytes(k0.down), cl.spill_bytes(k0.up),
         alt ? (" | HC_FILE spill down " + std::to_string(cl.spill_bytes(k1.down)) + " up " +
                std::to_string(cl.spill_bytes(k1.up))).c_str() : "");

  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> res(W), nw(W);
  for (auto& v : res) v = nd(rng);
  for (auto& v : nw) v = 1.0f + 0.1f * nd(rng);
  // the weights: down [N][W], up [W][KP] (zeros past LR), in the engine's raw forms
  auto weights = [&](int rows, int K, int kv) {
    const size_t nsb = (size_t)rows * K / 256;
    std::vector<uint8_t> b(WF == 0 ? nsb * 272 : nsb * 256 * (WF == 1 ? 2 : 4));
    for (int r = 0; r < rows; ++r)
      for (int sb = 0; sb < K / 256; ++sb) {
        const size_t s = (size_t)r * (K / 256) + sb;
        for (int j = 0; j < 256; ++j) {
          const float f = sb * 256 + j < kv ? 0.03f * nd(rng) : 0.0f;
          if (WF == 0) {
            if (j < 8) {
              const uint16_t h = 0x1C00;  // (half 0.00391)
              memcpy(&b[s * 272 + 2 * j], &h, 2);
            }
            b[s * 272 + 16 + j] = (uint8_t)(int8_t)(sb * 256 + j < kv ? (int)(f * 1000) % 127 : 0);
          } else if (WF == 1) {
            uint32_t u;
            memcpy(&u, &f, 4);
            const uint16_t h = (uint16_t)(u >> 16);
            memcpy(&b[(s * 256 + j) * 2], &h, 2);
          } else {
            memcpy(&b[(s * 256 + j) * 4], &f, 4);
          }
        }
      }
    return b;
  };
  const std::vector<uint8_t> wd = weights(N, W, W), wu = weights(W, KP, LR);
  std::vector<cl_mem> dW, uW;
  for (int l = 0; l < NL; ++l) {
    dW.push_back(cl.buffer(CL_MEM_READ_ONLY, wd.size() + 4096, nullptr));
    uW.push_back(cl.buffer(CL_MEM_READ_ONLY, wu.size() + 4096, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, dW[l], CL_TRUE, 0, wd.size(), wd.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl.queue, uW[l], CL_TRUE, 0, wu.size(), wu.data(), 0, nullptr, nullptr));
  }
  cl_mem dres = cl.buffer(CL_MEM_READ_ONLY, (size_t)W * 4, res.data());
  cl_mem dnw = cl.buffer(CL_MEM_READ_ONLY, (size_t)W * 4, nw.data());
  cl_mem part = cl.buffer(CL_MEM_READ_WRITE, (size_t)32 * N * 4), rinv = cl.buffer(CL_MEM_READ_WRITE, 64 * 4);
  cl_mem lo = cl.buffer(CL_MEM_READ_WRITE, (size_t)N * 4), mixed = cl.buffer(CL_MEM_READ_WRITE, (size_t)E * 4);

  auto run = [&](const Ks& k, int l, cl_event* e1, cl_event* e2) {
    int r0 = 0, e = E, hc = HC, n = N, lr = LR, kp = KP;
    float eps = 1e-6f;
    set_args(k.down, 0, dres, r0, dnw, e, hc, eps, dW[l], n, part, rinv);
    size_t g1[2] = {(size_t)256 * ((N + 15) / 16), (size_t)k.ks}, l1[2] = {256, 1};
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k.down, 2, nullptr, g1, l1, 0, nullptr, e1));
    set_args(k.up, 0, dres, r0, dnw, rinv, part, n, lo, lr, kp, e, hc, uW[l], mixed);
    size_t g2 = (size_t)256 * ((E + 15) / 16), l2 = 256;
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k.up, 1, nullptr, &g2, &l2, 0, nullptr, e2));
  };
  auto grab = [&](cl_mem b, size_t n) {
    std::vector<uint8_t> v(n);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, b, CL_TRUE, 0, n, v.data(), 0, nullptr, nullptr));
    return v;
  };
  if (alt) {  // bit for bit: the outputs of one mixer from each source
    std::vector<std::vector<uint8_t>> o[2];
    for (int s = 0; s < 2; ++s) {
      run(s ? k1 : k0, 0, nullptr, nullptr);
      CL_CHECK(clFinish(cl.queue));
      o[s] = {grab(rinv, (size_t)HC * 4), grab(lo, (size_t)N * 4), grab(mixed, (size_t)E * 4)};
    }
    const char* nm[3] = {"rinv", "lo", "mixed"};
    std::string diff;
    for (int j = 0; j < 3; ++j)
      if (o[0][j] != o[1][j]) diff += std::string(" ") + nm[j];
    float md = 0;  // (the largest difference in the mixed row, relative to its largest value)
    float mx = 0;
    for (int i = 0; i < E; ++i) {
      float a, b;
      memcpy(&a, &o[0][2][i * 4], 4);
      memcpy(&b, &o[1][2][i * 4], 4);
      md = std::max(md, std::fabs(a - b));
      mx = std::max(mx, std::fabs(a));
    }
    printf("HC_FILE against the default: %s (mixed: max difference %.3g of %.3g)\n",
           diff.empty() ? "bit for bit" : ("DIFFERENT:" + diff).c_str(), md, mx);
  }
  // HC_CMP=1: the same values as Q8_0 rows and as their exact f32 (the engine's two forms of a Q8_0 file's mixers),
  // each run once, lo and mixed against a double-precision sum on the CPU
  if (env("HC_CMP", 0)) {
    std::vector<float> wdf((size_t)N * W), wuf((size_t)W * KP);  // (the Q8_0 rows' values: d x q)
    std::vector<uint8_t> qd((size_t)N * W / 256 * 272), qu((size_t)W * KP / 256 * 272);
    auto q8rows = [&](std::vector<float>& f, std::vector<uint8_t>& q, int rows, int K, int kv) {
      for (int r = 0; r < rows; ++r)
        for (int sb = 0; sb < K / 256; ++sb) {
          uint8_t* p = &q[((size_t)r * (K / 256) + sb) * 272];
          for (int b = 0; b < 8; ++b) {
            const uint16_t h = (uint16_t)(0x1800 + (rng() % 0x0400));  // (half 0.00195 .. 0.0039)
            memcpy(p + 2 * b, &h, 2);
            const int e = (h >> 10) & 31, m = h & 1023;
            const float d = std::ldexp(1.0f + m / 1024.0f, e - 15);
            for (int j = 0; j < 32; ++j) {
              const int k = sb * 256 + b * 32 + j;
              const int8_t v = k < kv ? (int8_t)((int)(rng() % 255) - 127) : 0;
              p[16 + b * 32 + j] = (uint8_t)v;
              f[(size_t)r * K + k] = d * (float)v;
            }
          }
        }
    };
    q8rows(wdf, qd, N, W, W);
    q8rows(wuf, qu, W, KP, LR);
    // CPU, double: the stream norms, lo, then mixed
    std::vector<double> rr(HC), xn(W), lod(N), s(KP, 0.0), mixd(E, 0.0);
    for (int c = 0; c < HC; ++c) {
      double ss = 0;
      for (int i = 0; i < E; ++i) ss += (double)res[c * E + i] * res[c * E + i];
      rr[c] = 1.0 / std::sqrt(ss / E + 1e-6);
    }
    for (int k = 0; k < W; ++k) xn[k] = res[k] * rr[k / E] * nw[k];
    for (int n = 0; n < N; ++n) {
      double a = 0;
      for (int k = 0; k < W; ++k) a += (double)wdf[(size_t)n * W + k] * xn[k];
      lod[n] = a;
    }
    for (int k = 0; k < LR; ++k) {
      const double v = lod[k] / HC;
      s[k] = v / (1.0 + std::exp(-v));
    }
    for (int i = 0; i < E; ++i) {
      double m = 0;
      for (int c = 0; c < HC; ++c) {
        const int n = c * E + i;
        double g = 0;
        for (int k = 0; k < KP; ++k) g += (double)wuf[(size_t)n * KP + k] * s[k];
        m += xn[n] / (1.0 + std::exp(-g));
      }
      mixd[i] = m / HC;
    }
    for (int form : {0, 2}) {
      const std::string o = std::string("-cl-std=CL3.0 -cl-mad-enable") + (form == 2 ? " -DHC_F32" : "") +
                            " -DHC_KS=" + std::to_string(k0.ks) + extra;
      cl_program p = cl.build(ops_src(nullptr), o);
      const Ks kk{cl.kernel(p, "hc_down1"), cl.kernel(p, "hc_up1"), k0.ks};
      const size_t bdn = form ? wdf.size() * 4 : qd.size(), bup = form ? wuf.size() * 4 : qu.size();
      CL_CHECK(clEnqueueWriteBuffer(cl.queue, dW[0], CL_TRUE, 0, std::min(bdn, wd.size()), form ? (void*)wdf.data() : (void*)qd.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueWriteBuffer(cl.queue, uW[0], CL_TRUE, 0, std::min(bup, wu.size()), form ? (void*)wuf.data() : (void*)qu.data(), 0, nullptr, nullptr));
      if (bdn > wd.size() || bup > wu.size()) { printf("HC_CMP needs HC_W=2 (the buffers sized for f32)\n"); return 1; }
      run(kk, 0, nullptr, nullptr);
      CL_CHECK(clFinish(cl.queue));
      std::vector<float> gl(N), gm(E);
      CL_CHECK(clEnqueueReadBuffer(cl.queue, lo, CL_TRUE, 0, (size_t)N * 4, gl.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl.queue, mixed, CL_TRUE, 0, (size_t)E * 4, gm.data(), 0, nullptr, nullptr));
      double el = 0, ml = 0, em = 0, mm = 0;
      for (int n = 0; n < N; ++n) el = std::max(el, std::fabs(gl[n] - lod[n])), ml = std::max(ml, std::fabs(lod[n]));
      for (int i = 0; i < E; ++i) em = std::max(em, std::fabs(gm[i] - mixd[i])), mm = std::max(mm, std::fabs(mixd[i]));
      printf("%s rows: lo max error %.3g of %.3g (%.2g), mixed max error %.3g of %.3g (%.2g)\n", form ? "F32 " : "Q8_0",
             el, ml, el / ml, em, mm, em / mm);
    }
    return 0;
  }
  const double bd = (double)wd.size(), bu = (double)wu.size();
  auto timeit = [&](const char* name, const Ks& k) {
    std::vector<double> td, tu;
    for (int it = 0; it < iters + 1; ++it) {
      std::vector<cl_event> e1(NL), e2(NL);
      for (int l = 0; l < NL; ++l) run(k, l, &e1[l], &e2[l]);
      CL_CHECK(clFinish(cl.queue));
      double a = 0, b = 0;
      for (int l = 0; l < NL; ++l) {
        a += ClRt::event_ms(e1[l]), b += ClRt::event_ms(e2[l]);
        clReleaseEvent(e1[l]), clReleaseEvent(e2[l]);
      }
      if (it) td.push_back(a / NL), tu.push_back(b / NL);
    }
    std::sort(td.begin(), td.end());
    std::sort(tu.begin(), tu.end());
    const double d = td[td.size() / 2], u = tu[tu.size() / 2];
    printf("%-18s hc_down1 %6.1f us (%5.1f GB/s)  hc_up1 %6.1f us (%5.1f GB/s)  both %6.1f us\n", name, d * 1e3,
           bd / d / 1e6, u * 1e3, bu / u / 1e6, (d + u) * 1e3);
  };
  timeit("default", k0);
  if (alt) {
    timeit("HC_FILE", k1);
    timeit("default", k0);
  }
  return 0;
}
