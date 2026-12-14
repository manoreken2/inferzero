// hc_up1 before and after a source change, bit for bit, on random inputs (2026-12-04, Qwen4 step 0: the loop that
// writes the inject logits past the padded low rank). Builds hc_up1 from two kernel sources (each the ops parts up to
// ops_flashnext.cl, joined) with the engine's options, runs both on the same inputs and compares every output byte:
// lo and mixed. For every weight form (Q8_0 rows, -DHC_BF16, -DHC_F32), one row and eight (-DHC_RT=8).
// Also, with the new source alone at a second shape: lo against the CPU's sum of the same partial sums, in the
// kernel's order (all N values, the ones past KP included).
//   hc_up1_check OLD.cl NEW.cl [E HC LR NI] [E2 HC2 LR2 NI2]
//   default: Flash Next (2560 4 320 4) for old vs new, Qwen4 (2048 4 256 4) for the lo check
#include "../zero/clrt.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct Shape { int E, HC, LR, NI; };
static int N_of(const Shape& s) { return (s.LR + s.NI + 15) / 16 * 16; }
static int KP_of(const Shape& s) { return (s.LR + 255) / 256 * 256; }

static uint16_t half_bits(float f) {  // (small positive normals only: the scales)
  uint32_t u;
  memcpy(&u, &f, 4);
  const int e = (int)((u >> 23) & 0xFF) - 127 + 15;
  return (uint16_t)((e << 10) | ((u >> 13) & 0x3FF));
}

struct Inputs {
  std::vector<float> res, w, rinv, part;
  std::vector<uint8_t> wu;
};

static Inputs make_inputs(const Shape& s, int RT, int wform, uint32_t seed) {
  const int N = N_of(s), KP = KP_of(s), nsb = KP / 256, W = s.HC * s.E;
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  Inputs in;
  in.res.resize((size_t)RT * W);
  in.w.resize(W);
  in.rinv.resize((size_t)RT * s.HC);
  in.part.resize((size_t)RT * 8 * N);
  for (auto& v : in.res) v = nd(rng);
  for (auto& v : in.w) v = 1.0f + 0.1f * nd(rng);
  for (auto& v : in.rinv) v = 0.5f + 0.1f * std::fabs(nd(rng));
  for (auto& v : in.part) v = 0.8f * nd(rng);
  const size_t rows = (size_t)W * nsb;  // (superblocks)
  if (wform == 0) {  // Q8_0 superblocks: 8 half scales, then 256 int8
    in.wu.resize(rows * 272);
    for (size_t b = 0; b < rows; ++b) {
      uint8_t* p = in.wu.data() + b * 272;
      for (int j = 0; j < 8; ++j) {
        const uint16_t h = half_bits(0.002f + 0.004f * (float)(rng() % 1000) / 1000.0f);
        memcpy(p + 2 * j, &h, 2);
      }
      for (int j = 0; j < 256; ++j) p[16 + j] = (uint8_t)(int8_t)((int)(rng() % 255) - 127);
    }
  } else if (wform == 1) {  // BF16
    in.wu.resize(rows * 256 * 2);
    for (size_t i = 0; i < rows * 256; ++i) {
      const float f = 0.05f * nd(rng);
      uint32_t u;
      memcpy(&u, &f, 4);
      const uint16_t b = (uint16_t)(u >> 16);
      memcpy(in.wu.data() + 2 * i, &b, 2);
    }
  } else {  // F32
    in.wu.resize(rows * 256 * 4);
    for (size_t i = 0; i < rows * 256; ++i) {
      const float f = 0.05f * nd(rng);
      memcpy(in.wu.data() + 4 * i, &f, 4);
    }
  }
  return in;
}

static cl_mem dev(size_t n, const void* host = nullptr) {
  cl_int err = 0;
  std::vector<uint8_t> z;
  if (!host) {
    z.assign(n, 0);
    host = z.data();
  }
  return clCreateBuffer(nullptr, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, n, (void*)host, &err);
}
static std::vector<uint8_t> get(cl_mem b, size_t n) {
  std::vector<uint8_t> v(n);
  CL_CHECK(clEnqueueReadBuffer(nullptr, b, CL_TRUE, 0, n, v.data(), 0, nullptr, nullptr));
  return v;
}

struct Outputs { std::vector<uint8_t> lo, mixed; };

// one run of hc_up1 from program p on the inputs
static Outputs run(ClRt& cl, cl_program p, const Shape& s, int RT, const Inputs& in) {
  const int N = N_of(s), KP = KP_of(s), E = s.E;
  cl_kernel k = cl.kernel(p, "hc_up1");
  cl_mem res = dev(in.res.size() * 4, in.res.data()), w = dev(in.w.size() * 4, in.w.data()),
         rinv = dev(in.rinv.size() * 4, in.rinv.data()), part = dev(in.part.size() * 4, in.part.data()),
         wu = dev(in.wu.size(), in.wu.data());
  const size_t nlo = (size_t)RT * N * 4, nmix = (size_t)RT * E * 4;
  cl_mem lo = dev(nlo), mixed = dev(nmix);
  int r0 = 0, n = N, lr = s.LR, kp = KP, e = E, hc = s.HC;
  set_args(k, 0, res, r0, w, rinv, part, n, lo, lr, kp, e, hc, wu, mixed);
  size_t g = (size_t)256 * ((E + 15) / 16), l = 256;
  CL_CHECK(clEnqueueNDRangeKernel(nullptr, k, 1, nullptr, &g, &l, 0, nullptr, nullptr));
  clFinish(nullptr);
  Outputs o;
  o.lo = get(lo, nlo);
  o.mixed = get(mixed, nmix);
  for (cl_mem b : {res, w, rinv, part, wu, lo, mixed}) clReleaseMemObject(b);
  return o;
}

static size_t diff_at(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  if (a.size() != b.size()) return 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] != b[i]) return i;
  return SIZE_MAX;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    printf("usage: hc_up1_check OLD.cl NEW.cl [E HC LR NI] [E2 HC2 LR2 NI2]\n");
    return 2;
  }
  setvbuf(stdout, nullptr, _IONBF, 0);  // (each line as it comes: 14 builds of the ops parts take minutes)
  Shape a{2560, 4, 320, 4}, b{2048, 4, 256, 4};
  if (argc >= 7) a = {atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6])};
  if (argc >= 11) b = {atoi(argv[7]), atoi(argv[8]), atoi(argv[9]), atoi(argv[10])};
  const std::string src_old = read_file(argv[1]), src_new = read_file(argv[2]);
  if (src_old.empty() || src_new.empty()) {
    printf("cannot read the sources\n");
    return 2;
  }
  ClRt cl;
  if (!cl.init()) return 1;
  const char* wname[3] = {"Q8_0", "BF16", "F32"};
  const char* wdef[3] = {"", " -DHC_BF16", " -DHC_F32"};
  int runs = 0, bad = 0;
  printf("old vs new at E %d HC %d LR %d NI %d: N %d KP %d\n", a.E, a.HC, a.LR, a.NI, N_of(a), KP_of(a));
  for (int wf = 0; wf < 3; ++wf)
    for (int RT : {1, 8}) {
      std::string opts = std::string("-cl-std=CL3.0 -cl-mad-enable ") + (RT > 1 ? "-DHC_RT=" + std::to_string(RT) : std::string()) +
                         wdef[wf];
      if (!cl.sg8) opts += " -DNO_SG8";
      const Inputs in = make_inputs(a, RT, wf, 1234u + 17u * wf + 5u * RT);
      const Outputs o0 = run(cl, cl.build(src_old, opts), a, RT, in);
      const Outputs o1 = run(cl, cl.build(src_new, opts), a, RT, in);
      const std::vector<uint8_t>* x0[2] = {&o0.lo, &o0.mixed};
      const std::vector<uint8_t>* x1[2] = {&o1.lo, &o1.mixed};
      const char* nm[2] = {"lo", "mixed"};
      bool same = true;
      size_t bytes = 0;
      std::string why;
      for (int j = 0; j < 2; ++j) {
        bytes += x0[j]->size();
        const size_t d = diff_at(*x0[j], *x1[j]);
        if (d != SIZE_MAX) {
          same = false;
          why += std::string(" ") + nm[j] + " at byte " + std::to_string(d);
        }
      }
      // (a run that wrote nothing would compare equal: the outputs must not be all zero)
      bool any = false;
      for (uint8_t c : o1.mixed) any = any || c;
      for (uint8_t c : o1.lo) any = any || c;
      if (!any) same = false, why += " (no output written)";
      ++runs;
      bad += !same;
      printf("%-4s RT %d: %s (%zu bytes compared)%s\n", wname[wf], RT,
             same ? "IDENTICAL" : "DIFFERENT", bytes, why.c_str());
    }
  // the new source at the second shape: every lo value (N of them, past KP included) = the CPU's sum of the partials
  printf("new at E %d HC %d LR %d NI %d: N %d KP %d, lo against the CPU's sum\n", b.E, b.HC, b.LR, b.NI, N_of(b), KP_of(b));
  for (int RT : {1, 8}) {
    std::string opts = std::string("-cl-std=CL3.0 -cl-mad-enable ") + (RT > 1 ? "-DHC_RT=" + std::to_string(RT) : std::string());
    if (!cl.sg8) opts += " -DNO_SG8";
    const Inputs in = make_inputs(b, RT, 0, 99u + RT);
    const Outputs o = run(cl, cl.build(src_new, opts), b, RT, in);
    const int N = N_of(b);
    int wrong = 0, first = -1;
    for (int r = 0; r < RT; ++r)
      for (int k = 0; k < N; ++k) {
        float v = 0.0f;
        for (int q = 0; q < 8; ++q) v += in.part[((size_t)r * 8 + q) * N + k];
        float got;
        memcpy(&got, o.lo.data() + ((size_t)r * N + k) * 4, 4);
        if (memcmp(&got, &v, 4) != 0) {
          if (first < 0) first = r * N + k;
          ++wrong;
        }
      }
    ++runs;
    bad += wrong != 0;
    printf("Q8_0 RT %d: lo %s (%d values, %d past KP a row)%s\n", RT, wrong ? "DIFFERENT" : "EXACT", RT * N, N - KP_of(b),
           wrong ? (" first at " + std::to_string(first) + ", " + std::to_string(wrong) + " wrong").c_str() : "");
  }
  printf("%s: %d runs, %d different\n", bad ? "FAILED" : "ALL IDENTICAL", runs, bad);
  return bad ? 1 : 0;
}
