// bench/pp_kit.cpp's fourth part: one launch of Inkling 2's experts (gemm.cl -DMOE_TILES) in every weight form they
// take, with 128 and 256 registers, and what the up pass's activation costs. A part of that file.
#pragma once

static bool ink_part(ClRt& cl, bool emu) {
  // one of the engine's two groups of 64 experts over a 4,096-token chunk: 8 of 128 experts a token, so 16,384 slots;
  // the counts as uneven as Qwen4's above (their sum is about the same)
  const int G = 64, T = 4096, F = 1152, E = 2304, Fp = 1280;
  std::mt19937 rng(13);
  std::vector<int> cnt(G, 0), off(G + 1, 0), tiles, tstart(G + 1, 0);
  for (size_t i = 0; i < sizeof(kSlots) / sizeof(int); i += 4) cnt[i / 4] = kSlots[i];
  std::shuffle(cnt.begin(), cnt.end(), rng);
  size_t padded = 0;
  for (int e = 0; e < G; ++e) {
    off[e + 1] = off[e] + cnt[e];
    tstart[e] = (int)(tiles.size() / 3);
    for (int i = 0; i < cnt[e]; i += 16) tiles.insert(tiles.end(), {e, off[e] + i, std::min(16, cnt[e] - i)});
    padded += (size_t)(cnt[e] + 15) / 16 * 16;
  }
  const int slots = off[G], nt = (int)(tiles.size() / 3);
  tstart[G] = nt;
  tiles.insert(tiles.begin(), nt);  // (moe_scan's list: the count, then the tiles)
  std::vector<int> rowmap(slots);
  for (int e = 0; e < G; ++e) {  // (an expert's tokens in order, spread over the chunk)
    std::vector<int> t(T);
    for (int i = 0; i < T; ++i) t[i] = i;
    std::shuffle(t.begin(), t.end(), rng);
    std::sort(t.begin(), t.begin() + cnt[e]);
    std::copy(t.begin(), t.begin() + cnt[e], rowmap.begin() + off[e]);
  }
  // (one set of weights for both shapes: F x E values of the gate / up hold the down's E x Fp, rounded up)
  const size_t nw = (size_t)G * std::max((size_t)F * E, (size_t)E * Fp), na = (size_t)std::max(T * E, slots * Fp);
  std::vector<uint32_t> wq(nw / 4);
  for (auto& v : wq) v = rng();
  std::vector<int8_t> aq(na);
  for (auto& v : aq) v = (int8_t)((int)(rng() % 255) - 127);
  std::vector<float> asc(na / 32), rs(slots), esc(G);
  for (auto& v : asc) v = 0.01f + (float)(rng() % 1000) * 4e-5f;
  for (auto& v : rs) v = 0.01f + (float)(rng() % 1000) * 4e-4f;
  for (auto& v : esc) v = 0.005f + (float)(rng() % 1000) * 2e-5f;
  cl_mem bwq = cl.buffer(CL_MEM_READ_ONLY, wq.size() * 4, wq.data());
  cl_mem baq = cl.buffer(CL_MEM_READ_ONLY, aq.size(), aq.data());
  cl_mem basc = cl.buffer(CL_MEM_READ_ONLY, asc.size() * 4, asc.data());
  cl_mem brow = cl.buffer(CL_MEM_READ_ONLY, rowmap.size() * 4, rowmap.data());
  cl_mem brs = cl.buffer(CL_MEM_READ_ONLY, rs.size() * 4, rs.data());
  cl_mem besc = cl.buffer(CL_MEM_READ_ONLY, esc.size() * 4, esc.data());
  cl_mem bt = cl.buffer(CL_MEM_READ_ONLY, tiles.size() * 4, tiles.data());
  cl_mem bts = cl.buffer(CL_MEM_READ_ONLY, tstart.size() * 4, tstart.data());
  cl_mem bnone = cl.buffer(CL_MEM_READ_WRITE, 64);
  cl_mem bc = cl.buffer(CL_MEM_READ_WRITE, (size_t)slots * E * 4);
  // the weights' headers: a layout's int8 scales and its superblock scale, or a float scale per 32 / 16 values
  auto header = [&](int qt) {
    const int hdr = qt >= 100 ? 10 : qt == 8 ? 8 : 16;
    std::vector<uint32_t> wh(nw / 256 * hdr, 0);
    std::uniform_real_distribution<float> ud(0.0005f, 0.002f);
    for (size_t b = 0; b + 16 <= wh.size(); b += 16) {
      const size_t f = b / 16 % hdr;
      for (int l = 0; l < 16; ++l) {
        const float d = ud(rng) * (qt >= 100 ? 1.0f : 30.0f);
        if (qt < 100 || f == 0) memcpy(&wh[b + l], &d, 4);
        else if (f >= 2 && f < 6) wh[b + l] = rng() & 0x3F3F3F3Fu;
      }
    }
    return cl.buffer(CL_MEM_READ_ONLY, wh.size() * 4, wh.data());
  };

  struct Type { int qt; const char* name; };
  const Type types[] = {{101, "int8, a scale per 32 (IQ3_S, IQ4_XS)"}, {100, "int8, a scale per 16 (IQ4_S)"},
                        {8, "Q8_0 (IQ4_NL, Q5_0)"}, {9, "Q8_16 (NVFP4)"}};
  enum Pass { Gate, UpSwiglu, UpSitu, UpSituNative, Down };
  const char* pass_name[] = {"gate", "up, SwiGLU", "up, situ (Inkling)", "up, situ with native_exp", "down"};
  auto build = [&](int qt, Pass p, bool xmx, bool grf256) {
    const std::string situ = p == UpSitu || p == UpSituNative ? " -DMOE_SITU -DSITU_B=4.0f -DSITU_LB=25.0f" : "";
    const std::string o = std::string(grf256 ? kBase : "-cl-std=CL3.0 -cl-mad-enable") + " -DACT32 -DMOE_TILES" +
                          " -DQTYPE=" + std::to_string(qt) + (xmx ? " -DXMX -DTP=8 -DNO_SG8" : "") + situ +
                          (p == UpSituNative ? " -DSITU_NATIVE" : "");
    return cl.kernel(cl.build(read_file("zero/kernels/gemm.cl"), o), "gemm");
  };
  auto launch = [&](cl_kernel k, Pass p, cl_mem bwh) {
    const bool dn = p == Down;
    const int N = dn ? E : F, K = dn ? Fp : E, acc = p == Gate || dn ? 0 : 2;
    set_args(k, 0, bwq, bwh, baq, basc, bnone, bc, dn ? slots : T, N, K, dn ? E : Fp, acc, bt, bts, 0, G, brow,
             dn ? 0 : 1, brs, dn ? 1 : 0);
    if (p == UpSitu || p == UpSituNative) set_args(k, 19, besc);
    const size_t ny = std::max<size_t>(64, (size_t)T * 8 / 16 / 2 + G);
    return Launch{"ink", k, 2, {(size_t)N, ny}, {16, 1}};
  };
  // (a pass's output: the gate alone, the up pass over a fresh gate, the down alone; the padding of a row as 0)
  auto output = [&](cl_kernel gate, cl_kernel k, Pass p, cl_mem bwh) {
    const float zero = 0.0f;
    const size_t cb = (size_t)slots * (p == Down ? E : Fp) * 4;
    CL_CHECK(clEnqueueFillBuffer(cl.queue, bc, &zero, 4, 0, cb, 0, nullptr, nullptr));
    if (p != Gate && p != Down) clReleaseEvent(enqueue(cl, launch(gate, Gate, bwh)));
    clReleaseEvent(enqueue(cl, launch(k, p, bwh)));
    std::vector<float> out(cb / 4);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bc, CL_TRUE, 0, cb, out.data(), 0, nullptr, nullptr));
    return out;
  };
  printf("\n== Inkling 2's experts: 64 of a layer's 128, %d slots of a 4,096-token chunk; each form against DP4a at "
         "256 registers\n", slots);
  bool ok = true;
  const int iters = emu ? 1 : env("PK_ITERS", 12), reps = emu ? 1 : 8;
  auto form = [&](const Type& t, Pass p, bool xmx, bool grf256, cl_mem bwh, cl_kernel gate,
                  const std::vector<float>& ref) {
    cl_kernel k = build(t.qt, p, xmx && !emu, grf256);
    const std::vector<float> out = output(gate, k, p, bwh);
    std::string verdict;
    if (p == UpSituNative) {  // (other arithmetic: close, not equal)
      const std::vector<double> r(ref.begin(), ref.end());
      const double e = rel_err(out, r);
      char s[64];
      snprintf(s, sizeof s, "%.1e of their size off%s", e, e < 1e-4 ? "" : "  WRONG");
      verdict = s;
      ok = ok && e < 1e-4;
    } else {
      const bool same = memcmp(out.data(), ref.data(), out.size() * 4) == 0;
      verdict = same ? "same bits" : "DIFFERENT";
      ok = ok && same;
    }
    std::vector<double> ms;
    for (int it = 0; it < iters; ++it) {
      std::vector<cl_event> ev;
      const Launch x = launch(k, p, bwh);
      for (int r = 0; r < reps; ++r) ev.push_back(enqueue(cl, x));  // (in a row, as a prompt keeps the GPU busy)
      CL_CHECK(clFinish(cl.queue));
      double s = 0;
      for (cl_event e : ev) {
        s += ClRt::event_ms(e);
        clReleaseEvent(e);
      }
      ms.push_back(s / (double)ev.size());
    }
    const double md = median(ms), nk = p == Down ? (double)E * Fp : (double)F * E;
    printf("  %-25s %-4s %3d registers %8.3f ms  (best %.3f)  %5.1f TOPS  spill %zu B  %s\n", pass_name[p],
           xmx ? "XMX" : "DP4a", grf256 ? 256 : 128, md, *std::min_element(ms.begin(), ms.end()),
           2.0 * (double)padded * nk / md / 1e9, cl.spill_bytes(k), verdict.c_str());
  };
  for (const Type& t : types) {
    printf("%s:\n", t.name);
    cl_mem bwh = header(t.qt);
    cl_kernel gate = build(t.qt, Gate, false, true);
    for (Pass p : {Gate, UpSwiglu, UpSitu, UpSituNative, Down}) {
      // (the reference: DP4a; the native activation is held against the exact one)
      cl_kernel r = p == Gate ? gate : build(t.qt, p == UpSituNative ? UpSitu : p, false, true);
      const std::vector<float> ref = output(gate, r, p, bwh);
      for (bool g256 : {false, true, false}) form(t, p, true, g256, bwh, gate, ref);  // (128 again: the card's drift)
      if (p == Gate || p == UpSitu) form(t, p, false, true, bwh, gate, ref);
    }
    clReleaseMemObject(bwh);
  }
  if (!ok) printf("a form's results differ from DP4a's: please report this\n");
  for (cl_mem m : {bwq, baq, basc, brow, brs, besc, bt, bts, bnone, bc}) clReleaseMemObject(m);
  return ok;
}
