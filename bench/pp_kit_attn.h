// bench/pp_kit.cpp's third part: the fast mode's sparse prompt attention (QSA) of Qwen4 35B-A3B. attn_q8 -DQSA as the
// engine runs it, the same with its integer sums on XMX (attn_x.cl, bit for bit), attn_fx with the mask
// (zero/kernels/attn_fxq.cl) and, for scale, attn_fx over every key, as the engine has it and with its sub-group number
// the same in every lane by construction (fx_uniform); and the block scores at 8 / 16 rows a work-group
// (ARC_QSA_RT). A part of that file.
#pragma once

struct Qsa {  // one layer's inputs: M rows at positions p0 .., nkv KV heads of hpg q heads, 256 dims, blocks of 4 keys
  static constexpr int hd = 256, hpg = 8, qr = 4, top = 512;
  int nkv, M, p0, cap, qmw;
  std::vector<int8_t> q, k, v;  // (q [M][nh][hd]; k [nkv][cap][hd], v the same, by key: packed below)
  std::vector<float> qsc, ksc, vsc;
  std::vector<uint32_t> mask;
  Qsa(int nkv_, int M_, int p0_, int cap_)
      : nkv(nkv_), M(M_), p0(p0_), cap(cap_), qmw(cap_ / (32 * qr) + 1), mask((size_t)M_ * (cap_ / (32 * qr) + 1), 0) {
    std::mt19937 rng(5);
    auto fill = [&](std::vector<int8_t>& a, size_t n) {
      a.resize(n);
      for (size_t i = 0; i < n; i += 4) {
        const uint32_t r = rng();
        for (size_t j = i; j < std::min(n, i + 4); ++j)
          a[j] = (int8_t)std::max(-127, (int)(int8_t)(r >> (8 * (j - i))));
      }
    };
    fill(q, (size_t)M * nkv * hpg * hd);
    fill(k, (size_t)nkv * cap * hd);
    fill(v, (size_t)nkv * cap * hd);
    std::uniform_real_distribution<float> ud(0.5f, 1.5f);
    for (size_t i = 0; i < (size_t)M * nkv * hpg; ++i) qsc.push_back(3e-3f * ud(rng));
    for (size_t i = 0; i < (size_t)nkv * cap; ++i) ksc.push_back(1e-2f * ud(rng)), vsc.push_back(ud(rng) / 127.0f);
  }
  bool sees(int row, int key) const {  // (attn_q8's QSA_KEEP and the causal rule)
    const int pos = p0 + row, b = key / qr;
    return key <= pos && (key >= (pos + 1) / qr * qr || ((mask[(size_t)row * qmw + b / 32] >> (b % 32)) & 1));
  }
  void set(int row, int b) { mask[(size_t)row * qmw + b / 32] |= 1u << (b % 32); }
  // each row's 512 best blocks of random scores: a part a 16-key tile keeps for all rows, one a row has for a tile, one
  // of a block's own. The parts' sizes fitted to what Qwen4's real masks read on two long texts (tiles that hold a
  // selected key, of those in reach, at 5K / 9K / 15K: one row 211 of 320 / 251 of 576 / 282 of 960; 8 rows 281 / 419 /
  // 573; their spans of 32 keys 152 / 242 / 355)
  void like_the_model() {
    std::vector<float> tile(cap / 16);
    std::mt19937 r0(21);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& x : tile) x = 1.1f * nd(r0);
#pragma omp parallel for
    for (int m = 0; m < M; ++m) {
      const int nv = (p0 + m + 1) / qr;
      if (nv <= top) {
        for (int b = 0; b < nv; ++b) set(m, b);
        continue;
      }
      std::minstd_rand r(1000 + m);
      std::normal_distribution<float> g(0.0f, 1.0f);
      std::vector<std::pair<float, int>> s(nv);
      float t = 0;
      for (int b = 0; b < nv; ++b) {
        if (b % (16 / qr) == 0) t = tile[b / (16 / qr)] + 0.3f * g(r);
        s[b] = {t + 0.8f * g(r), b};
      }
      std::nth_element(s.begin(), s.begin() + top, s.end(), [](auto& a, auto& b) { return a.first > b.first; });
      for (int i = 0; i < top; ++i) set(m, s[i].second);
    }
  }
  // the mask's hard cases: one block at a span's left or right edge, at a tile's edge inside it, none, or a random
  // half. And words past the row's last whole block filled, as an earlier chunk may leave them: nothing may read them
  // as keys
  void edges() {
    std::mt19937 r(77);
    for (int m = 0; m < M; ++m) {
      const int nv = (p0 + m + 1) / qr, spb = 32 / qr;
      for (int s = 0; s * spb < nv; ++s)
        for (int b = s * spb; b < std::min(nv, (s + 1) * spb); ++b) {
          const int at = b - s * spb;
          const bool on = m % 5 == 0 ? at == 0 && r() % 3 == 0 : m % 5 == 1 ? at == spb - 1 && r() % 3 == 0
                          : m % 5 == 2 ? (at == spb / 2 - 1 || at == spb / 2) && s % 4 == 1 : m % 5 == 3 ? b == 0
                          : (r() & 1) != 0;
          if (on) set(m, b);
        }
      for (int w = (nv + 31) / 32; w < qmw; ++w) mask[(size_t)m * qmw + w] = 0xFFFFFFFFu;
    }
  }
  // K as [block][dim / 4][16 keys][4 bytes], V as [block][dim][16 keys] (attn_prep's layouts)
  std::vector<int8_t> packed(const std::vector<int8_t>& a, bool is_k) const {
    std::vector<int8_t> p(a.size());
#pragma omp parallel for
    for (int g = 0; g < nkv; ++g)
      for (int key = 0; key < cap; ++key) {
        const int8_t* s = &a[((size_t)g * cap + key) * hd];
        int8_t* d = &p[(size_t)g * cap * hd + (size_t)(key / 16) * 16 * hd];
        for (int i = 0; i < hd; ++i) d[is_k ? ((i / 4) * 16 + key % 16) * 4 + i % 4 : i * 16 + key % 16] = s[i];
      }
    return p;
  }
  // the rule in double
  std::vector<double> rule(bool every_key) const {
    const int nh = nkv * hpg;
    std::vector<double> o((size_t)M * nh * hd, 0.0);
#pragma omp parallel for
    for (int m = 0; m < M; ++m)
      for (int h = 0; h < nh; ++h) {
        const int g = h / hpg;
        const int8_t* qr_ = &q[((size_t)m * nh + h) * hd];
        std::vector<std::pair<double, int>> s;
        double mx = -INFINITY, sum = 0;
        for (int key = 0; key <= p0 + m; ++key) {
          if (!every_key && !sees(m, key)) continue;
          const int8_t* kr = &k[((size_t)g * cap + key) * hd];
          int a = 0;
          for (int i = 0; i < hd; ++i) a += (int)qr_[i] * kr[i];
          s.push_back({(double)a * qsc[(size_t)m * nh + h] * ksc[(size_t)g * cap + key], key});
          mx = std::max(mx, s.back().first);
        }
        double* d = &o[((size_t)m * nh + h) * hd];
        for (auto& x : s) {
          const double w = std::exp(x.first - mx);
          const int8_t* vr = &v[((size_t)g * cap + x.second) * hd];
          sum += w;
          for (int i = 0; i < hd; ++i) d[i] += w * vr[i] * vsc[(size_t)g * cap + x.second];
        }
        for (int i = 0; i < hd && sum > 0; ++i) d[i] /= sum;
      }
    return o;
  }
};

// attn_fx with its sub-group number read through a shuffle from lane 0, as attn_fxq does: the compiler then knows that
// it is one value for the 16 lanes. That took attn_fxq's last spilled bytes away (ocloc 26.40); whether it takes the
// 2.1-2.5 KB that attn_fx spills with the Windows drivers (#117), and whether that is any faster, a card has to say
static std::string fx_uniform(std::string s) {
  const std::string was = "sg = lid / 16, lane = lid % 16;",
                    now = "sg = intel_sub_group_shuffle(lid / 16, 0), lane = get_sub_group_local_id();";
  const size_t at = s.find(was);
  if (at == std::string::npos || s.find(was, at + 1) != std::string::npos)
    throw std::runtime_error("pp_kit: attn_fx.cl's sub-group number is not where this tool looks for it");
  return s.replace(at, was.size(), now);
}

static bool attn_part(ClRt& cl, bool emu) {
  // (the ops parts in the engine's order, zero/clrt.h KernelParts::kOps, up to the kernel's own)
  auto part = [](const char* f) { return read_file(std::string("zero/kernels/") + f) + "\n"; };
  const std::string tile = part("gemm/tile.h.cl"), q8 = part("ops.cl") + tile + part("ops_attn.cl"),
                    score = q8 + part("ops_attn_g.cl") + part("ops_vit.cl") + part("ops_flashnext.cl");
  const std::string e = emu ? " -DATTN_XMX_EMU" : "";
  // (attn_q8 as Engine::qsa_attention builds it: 8 q heads a KV head, 4 a sub-group, 16 tokens a work-group)
  const std::string sg = sg_defs(cl), dq = std::string(kBase) + sg + " -DHPG=8 -DHS=4 -DTPW=16 -DSB=1 -DQSA -DQR=4";
  const std::string dx = std::string(kBase) + " -DHD=256 -DHPG=8 -DQR=4" + e;
  enum { Q8, FXQ, FX };
  // (twin: the form whose output this one must give bit for bit, by its place in the list; -1 none)
  struct Form { const char* name; int kind; bool pf; int nt, nh; cl_kernel k; int twin = -1; };
  const std::string fxs = tile + part("attn_fxq.cl"), fxa = fxs + part("attn_fx.cl"),
                    fxu = fxs + fx_uniform(part("attn_fx.cl"));
  auto fx = [&](int nt, int nh, bool pf, bool masked, bool uniform = false) {
    const std::string d = dx + " -DNT=" + std::to_string(nt) + " -DNH=" + std::to_string(nh) + (pf ? " -DFX_PF" : "");
    return cl.kernel(cl.build(masked ? fxs : uniform ? fxu : fxa, d), masked ? "attn_fxq" : "attn_fx");
  };
  std::vector<Form> forms = {
      {"attn_q8 (the engine)", Q8, false, 16, 2, cl.kernel(cl.build(q8, dq), "attn_q8")},
      {"attn_q8, XMX sums", Q8, false, 16, 2,
       cl.kernel(cl.build(tile + part("attn_x.cl") + q8, dq + " -DATTN_XMX" + e), "attn_q8"), 0},
      {"attn_fx, mask, 16 x 2", FXQ, true, 16, 2, fx(16, 2, true, true)},
      {"attn_fx, mask, 32 x 1", FXQ, true, 32, 1, fx(32, 1, true, true)},
      {"  16 x 2, no prefetch", FXQ, false, 16, 2, fx(16, 2, false, true)},
      {"attn_fx, all keys, 16 x 2", FX, true, 16, 2, fx(16, 2, true, false)},
      {"  16 x 2, uniform number", FX, true, 16, 2, fx(16, 2, true, false, true), 5},
      {"attn_fx, all keys, 32 x 1", FX, true, 32, 1, fx(32, 1, true, false)},
      {"  32 x 1, uniform number", FX, true, 32, 1, fx(32, 1, true, false, true), 7}};
  printf("\n== sparse attention of a prompt chunk (Qwen4 35B-A3B, fast mode): spill bytes:");
  for (const Form& f : forms) printf(" %zu", cl.spill_bytes(f.k));
  printf(" (the forms in the order below)\n");

  struct Bufs { cl_mem q, qs, k, ks, v, vs, o, m; };
  auto make = [&](const Qsa& d) {
    const std::vector<int8_t> k = d.packed(d.k, true), v = d.packed(d.v, false);
    auto in = [&](const void* p, size_t n) { return cl.buffer(CL_MEM_READ_ONLY, n, p); };
    return Bufs{in(d.q.data(), d.q.size()), in(d.qsc.data(), d.qsc.size() * 4), in(k.data(), k.size()),
                in(d.ksc.data(), d.ksc.size() * 4), in(v.data(), v.size()), in(d.vsc.data(), d.vsc.size() * 4),
                cl.buffer(CL_MEM_READ_WRITE, d.q.size() * 4), in(d.mask.data(), d.mask.size() * 4)};
  };
  auto drop = [](Bufs& b) { for (cl_mem m : {b.q, b.qs, b.k, b.ks, b.v, b.vs, b.o, b.m}) clReleaseMemObject(m); };
  auto run = [&](const Form& f, const Qsa& d, const Bufs& b) {
    const int nh = d.nkv * Qsa::hpg;
    int zero = 0, none = -1;
    if (f.kind == FXQ) set_args(f.k, 0, b.q, b.qs, b.k, b.ks, b.v, b.vs, d.cap, nh, d.p0, d.M, b.o, b.m, d.qmw);
    else set_args(f.k, 0, b.q, b.qs, b.k, b.ks, b.v, b.vs, d.cap, nh, d.p0, d.M, b.o, zero, none, none);
    if (f.kind == Q8) set_args(f.k, 14, b.m, d.qmw);
    const int rows = f.kind == Q8 ? 16 : 8 * f.nt;
    const size_t heads = (size_t)d.nkv * (f.kind == Q8 ? 1 : Qsa::hpg / f.nh);
    Launch x{f.name, f.k, 2, {(size_t)(d.M + rows - 1) / rows * 512, heads}, {512, 1}};
    cl_event ev = enqueue(cl, x);
    CL_CHECK(clFinish(cl.queue));
    const double ms = ClRt::event_ms(ev);
    clReleaseEvent(ev);
    return ms;
  };
  auto read = [&](const Qsa& d, const Bufs& b) {
    std::vector<float> o(d.q.size());
    CL_CHECK(clEnqueueReadBuffer(cl.queue, b.o, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr));
    return o;
  };

  // the checks: which keys each form takes, exactly, then its outputs against the rule
  bool ok = true;
  Qsa d(2, 45, 537, 640);
  d.edges();
  std::vector<int> bad(forms.size(), 0);
  size_t pairs = 0, seen = 0;
  for (int w0 = 0; w0 < d.p0 + d.M; w0 += 256) {
    // (K zero: every key a row takes weighs the same. V a 1 in dim key - w0: output dim i is key w0 + i's weight)
    Qsa t = d;
    std::fill(t.k.begin(), t.k.end(), (int8_t)0);
    std::fill(t.v.begin(), t.v.end(), (int8_t)0);
    std::fill(t.vsc.begin(), t.vsc.end(), 1.0f / 127.0f);
    for (int g = 0; g < t.nkv; ++g)
      for (int i = 0; i < 256 && w0 + i < t.cap; ++i) t.v[((size_t)g * t.cap + w0 + i) * 256 + i] = 127;
    Bufs b = make(t);
    for (size_t fi = 0; fi < forms.size(); ++fi) {
      run(forms[fi], t, b);
      const std::vector<float> o = read(t, b);
      for (int m = 0; m < t.M; ++m) {
        int n = 0;
        for (int key = 0; key <= t.p0 + m; ++key) n += forms[fi].kind == FX || t.sees(m, key);
        for (int h = 0; h < 16; ++h)
          for (int i = 0; i < 256; ++i) {
            const int key = w0 + i;
            const bool want = key <= t.p0 + m && (forms[fi].kind == FX || t.sees(m, key));
            const float x = o[((size_t)m * 16 + h) * 256 + i] * (float)n;
            bad[fi] += want ? !(std::fabs(x - 1.0f) < 1e-3f) : n && x != 0.0f;
            if (!fi) ++pairs, seen += want;
          }
      }
    }
    drop(b);
  }
  const std::vector<double> rule = d.rule(false), every = d.rule(true);
  Bufs b = make(d);
  std::vector<std::vector<float>> outs;
  printf("check: %zu (row, key) pairs, %zu of them to be seen; then the outputs against the exact rule\n", pairs, seen);
  for (size_t fi = 0; fi < forms.size(); ++fi) {
    run(forms[fi], d, b);
    const std::vector<float> o = read(d, b);
    const std::vector<double>& r = forms[fi].kind == FX ? every : rule;
    double worst = 0, big = 0;
    for (size_t i = 0; i < o.size(); ++i) {
      worst = std::isfinite(o[i]) ? std::max(worst, std::fabs(o[i] - r[i])) : INFINITY;
      big = std::max(big, std::fabs(r[i]));
    }
    const int twin = forms[fi].twin;
    const bool same = twin < 0 || memcmp(outs[twin].data(), o.data(), o.size() * 4) == 0;
    outs.push_back(o);
    const bool fine = bad[fi] == 0 && worst / big < 2e-2 && same;
    ok = ok && fine;
    printf("  %-26s %d keys wrong, outputs within %.1e of the largest%s  %s\n", forms[fi].name, bad[fi], worst / big,
           twin < 0 ? "" : same ? ", bit for bit the engine's form" : ", NOT the engine's bits", fine ? "ok" : "WRONG");
  }
  drop(b);
  if (!ok) {
    printf("a form's results are wrong here: not timed. Please report this\n");
    return false;
  }

  // the times: a 4K prompt's chunk, then a 16K prompt's two
  const int iters = env("PK_ITERS", 12);
  const int sizes[3][2] = {{0, 4096}, {0, 8192}, {8192, 8192}};
  for (auto& c : sizes) {
    const int M = emu ? 128 : c[1], p0 = emu ? c[0] + c[1] - 128 : c[0];
    Qsa t(2, M, p0, c[0] + c[1]);
    t.like_the_model();
    double reach = 0, rows8 = 0;  // (spans of 32 keys in reach of 8 rows, and those that hold a key one of them sees)
    for (int m0 = 0; m0 + 8 <= M; m0 += 8)
      for (int s = 0; s * 32 <= p0 + m0 + 7; ++s) {
        bool any = false;
        for (int m = m0; m < m0 + 8 && !any; ++m)
          for (int key = 32 * s; key < 32 * s + 32 && !any; key += Qsa::qr) any = t.sees(m, key);
        reach += 1, rows8 += any;
      }
    printf("\none layer, tokens %d to %d%s: 8 rows see %.0f %% of the spans in reach. GPU time, median of %d:\n", p0,
           p0 + M, emu ? " only (emulated)" : "", 100 * rows8 / reach, iters);
    Bufs tb = make(t);
    for (size_t i = 0; i <= forms.size(); ++i) {  // (the engine's again at the end: the card's drift)
      const Form& f = forms[i % forms.size()];
      std::vector<double> ms;
      for (int it = 0; it <= iters; ++it) {
        const double x = run(f, t, tb);
        if (it) ms.push_back(x);
      }
      printf("  %-26s %8.2f ms  (best %.2f)\n", f.name, median(ms), *std::min_element(ms.begin(), ms.end()));
    }
    drop(tb);

    // the block scores that make the mask, 256 rows a launch
    const int lds = (p0 + M) / Qsa::qr, R = std::min(256, M);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> qx((size_t)R * 512), pk((size_t)lds * 128), sc[2];
    for (auto& x : qx) x = nd(rng);
    for (auto& x : pk) x = nd(rng);
    cl_mem bq = cl.buffer(CL_MEM_READ_ONLY, qx.size() * 4, qx.data());
    cl_mem bp = cl.buffer(CL_MEM_READ_ONLY, pk.size() * 4, pk.data());
    cl_mem bs = cl.buffer(CL_MEM_READ_WRITE, (size_t)R * lds * 4);
    const int rts[4] = {8, 16, 16, 8};
    for (int j = 0; j < 4; ++j) {
      const std::string ds = "-cl-std=CL3.0 -cl-mad-enable" + sg + " -DQR=4 -DQH=4 -DQRT=" + std::to_string(rts[j]);
      cl_kernel k = cl.kernel(cl.build(score, ds), "qsa_score_rt");
      const int r0 = 0, pp = p0 + M - R;
      set_args(k, 0, bq, bp, r0, pp, R, bs, lds);
      std::vector<double> ms;
      for (int it = 0; it <= iters; ++it) {
        const size_t groups = (size_t)(R + rts[j] - 1) / rts[j];
        cl_event ev = enqueue(cl, {"qsa_score_rt", k, 2, {(size_t)(lds + 63) / 64 * 64, groups}, {64, 1}});
        CL_CHECK(clFinish(cl.queue));
        if (it) ms.push_back(ClRt::event_ms(ev));
        clReleaseEvent(ev);
      }
      printf("  block scores, %2d rows      %8.2f ms  for %d rows (spill %zu)\n", rts[j], median(ms), R,
             cl.spill_bytes(k));
      if (j < 2) {
        sc[j].resize((size_t)R * lds);
        CL_CHECK(clEnqueueReadBuffer(cl.queue, bs, CL_TRUE, 0, sc[j].size() * 4, sc[j].data(), 0, nullptr, nullptr));
      }
    }
    if (memcmp(sc[0].data(), sc[1].data(), sc[0].size() * 4) != 0) {
      printf("  the scores of 8 and 16 rows differ: please report this\n");
      ok = false;
    }
    for (cl_mem m : {bq, bp, bs}) clReleaseMemObject(m);
  }
  return ok;
}
