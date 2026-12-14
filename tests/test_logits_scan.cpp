// CPU-only tests of src/logits_scan.h: first_max gives std::max_element's index (equal values, -0 and +0, infinities,
// NaNs anywhere, every length around its block sizes), top_k the places the drafters' loop before it gave, and exp_sum
// the sum of exponentials within 2e-6 of the double one. Then the time a row of 248,320 logits takes, old and new.
// Build: .\build.ps1 tests\test_logits_scan.cpp, run: .\bin\test_logits_scan.exe
#include "../src/logits_scan.h"
#include <chrono>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

static int fails = 0;
static void expect(bool ok, const char* what, long n) {
  printf("%s %s (%ld cases)\n", ok && n > 0 ? "ok  " : "FAIL", what, n);
  if (!ok || n <= 0) ++fails;
}

// std::max_element as the standard defines it, one value after the other (MSVC's own is vectorized)
static size_t old_max(const float* l, size_t n) {
  size_t at = 0;
  for (size_t i = 1; i < n; ++i)
    if (l[at] < l[i]) at = i;
  return at;
}
// the k largest as dflash_draft and the DSpark drafter found them before (their loop, verbatim but its names)
static int old_top_k(const float* l, int n, int K, int* idx) {
  int m = 0;
  for (int i = 0; i < n; ++i) {
    const float v = l[i];
    if (m == K && v <= l[idx[K - 1]]) continue;
    int j = m < K ? m++ : K - 1;
    while (j > 0 && l[idx[j - 1]] < v) { idx[j] = idx[j - 1]; --j; }
    idx[j] = i;
  }
  return m;
}

int main() {
  std::mt19937 rng(7);
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<int> sizes = {1,    2,    7,    8,    9,    31,   32,   33,    100,
                                  4095, 4096, 4097, 4104, 8191, 8192, 8200, 12288, 20001};
  long n_max = 0, n_top = 0, n_exp = 0;
  bool ok_max = true, ok_top = true, ok_exp = true;
  double worst = 0;
  long lib[9] = {};  // (where this compiler's std::max_element differs from the plain loop, by kind)
  for (int rep = 0; rep < 40; ++rep)
    for (int n : sizes)
      for (int kind = 0; kind < 9; ++kind) {
        std::vector<float> l(n);
        std::normal_distribution<float> g(0.0f, 4.0f);
        for (float& v : l) v = g(rng);
        const auto at = [&] { return (size_t)(rng() % (unsigned)n); };
        if (kind == 1) for (float& v : l) v = (float)(int)(v / 3.0f);  // (many equal values)
        if (kind == 2) for (float& v : l) v = rng() & 1 ? 0.0f : -0.0f;
        if (kind == 3) for (float& v : l) v = -inf;
        if (kind == 4) for (float& v : l) v = -std::fabs(v), l[at()] = 0.0f, l[at()] = -0.0f;
        if (kind == 5) l[at()] = inf, l[at()] = inf, l[at()] = -inf;
        if (kind == 6) for (int i = 0; i < 5; ++i) l[at()] = nan;
        if (kind == 7) l[0] = nan;
        if (kind == 8) for (float& v : l) v = nan;
        const size_t want = old_max(l.data(), l.size());
        if (want != (size_t)(std::max_element(l.begin(), l.end()) - l.begin())) ++lib[kind];
        ok_max = ok_max && logit_scan::first_max(l.data(), l.size()) == want, ++n_max;
        for (int k : {1, 4, 16}) {
          if (k > n) continue;
          std::vector<int> a(k, -1), b(k, -1);
          const int na = old_top_k(l.data(), n, k, a.data()), nb = logit_scan::top_k(l.data(), n, k, b.data());
          ok_top = ok_top && na == nb && a == b, ++n_top;
        }
        if (kind == 0 || kind == 1) {
          const float mx = l[want];
          double z = 0;
          for (float v : l) z += std::exp((double)v - mx);
          const double e = std::fabs(logit_scan::exp_sum(l.data(), l.size(), mx) / z - 1.0);
          worst = std::max(worst, e), ok_exp = ok_exp && e < 2e-6, ++n_exp;
        }
      }
  {  // (the maximum at every place of a row with a part block at its end, and beside an equal one later)
    std::vector<float> l(4096 * 2 + 37, -1.0f);
    for (size_t i = 0; i < l.size(); ++i) {
      l[i] = 2.0f;
      const size_t j = i + 1 + rng() % 5000;
      if (j < l.size()) l[j] = 2.0f;
      ok_max = ok_max && logit_scan::first_max(l.data(), l.size()) == i, ++n_max;
      l[i] = -1.0f;
      if (j < l.size()) l[j] = -1.0f;
    }
    ok_max = ok_max && logit_scan::first_max(l.data(), 0) == 0;
  }
  expect(ok_max, "first_max: std::max_element's index", n_max);
  expect(ok_top, "top_k: the drafters' former loop", n_top);
  expect(ok_exp, "exp_sum: the double sum within 2e-6", n_exp);
  for (int k = 0; k < 9; ++k)
    if (lib[k])
      printf("     this library's std::max_element differs from the plain loop in %ld cases of kind %d\n", lib[k], k);
  printf("     exp_sum's largest relative error: %.2e\n", worst);
#ifdef __AVX2__
  {  // (each value of exp8 against the double exp, -87 to 0; below that, 0)
    double w = 0;
    long c = 0;
    for (float x = -86.99f; x <= 0.0f; x += 0.00037f, ++c) {
      alignas(32) float v[8];
      _mm256_store_ps(v, logit_scan::exp8(_mm256_set1_ps(x)));
      w = std::max(w, std::fabs(v[3] / std::exp((double)x) - 1.0));
    }
    alignas(32) float v[8];
    const __m256 ends = _mm256_setr_ps(-88.0f, -200.0f, -inf, -1e30f, 0.0f, -0.0f, -87.0f, -1.0f);
    _mm256_store_ps(v, logit_scan::exp8(ends));
    expect(w < 2.5e-7 && v[0] == 0 && v[1] == 0 && v[2] == 0 && v[3] == 0 && v[4] == 1 && v[5] == 1, "exp8 alone", c);
    printf("     exp8's largest relative error: %.2e\n", w);
  }
#endif
  std::vector<std::vector<float>> rows(16, std::vector<float>(248320));
  std::normal_distribution<float> g(0.0f, 4.0f);
  for (auto& r : rows)
    for (float& v : r) v = g(rng);
  const auto time = [&](const char* what, auto&& fn) {
    double best = 1e9, sum = 0;
    for (int rep = 0; rep < 5; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      for (const auto& r : rows) sum += (double)fn(r);
      const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - t0;
      best = std::min(best, ms.count() / 16);
    }
    printf("     %-28s %.3f ms a row (%.6g)\n", what, best, sum);
  };
  using Row = std::vector<float>;
  time("std::max_element", [](const Row& r) { return std::max_element(r.begin(), r.end()) - r.begin(); });
  time("first_max", [](const Row& r) { return logit_scan::first_max(r.data(), r.size()); });
  time("std::exp, floats", [](const Row& r) {
    float z = 0;
    for (float v : r) z += std::exp(v - 20.0f);
    return z;
  });
  time("exp_sum", [](const Row& r) { return logit_scan::exp_sum(r.data(), r.size(), 20.0f); });
  std::vector<int> idx(16);
  time("the former top-16 loop", [&](const Row& r) { return old_top_k(r.data(), (int)r.size(), 16, idx.data()); });
  time("top_k, 16", [&](const Row& r) { return logit_scan::top_k(r.data(), (int)r.size(), 16, idx.data()); });
  printf("%s\n", fails ? "FAILED" : "ALL OK");
  return fails ? 1 : 0;
}
