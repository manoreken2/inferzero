// bench/pp_kit.cpp's second part: a layer's gate experts in tiles of 16 / 32 / 64 slots. A part of that file.
#pragma once

// the slots of each expert in one layer of an 8,192-token chunk of Qwen4 35B-A3B (layer 25, the middle one of its 40 by
// its largest expert; 248 of 256 experts chosen), largest first
static const int kSlots[] = {
    2998, 2471, 2051, 1952, 1753, 1681, 1642, 1629, 1351, 1070, 1043, 990, 977, 907, 874, 849, 844, 838, 802, 799,
    795, 765, 758, 756, 734, 719, 675, 658, 650, 604, 593, 590, 576, 558, 547, 520, 517, 498, 493, 490, 483, 462,
    449, 433, 426, 412, 411, 411, 405, 392, 390, 378, 378, 376, 372, 343, 338, 332, 327, 313, 312, 311, 311, 309,
    307, 300, 299, 296, 287, 284, 279, 273, 262, 258, 256, 243, 240, 236, 234, 230, 230, 228, 222, 218, 214, 212,
    210, 210, 201, 200, 197, 196, 188, 187, 183, 174, 170, 169, 169, 161, 160, 158, 157, 153, 151, 151, 150, 149,
    146, 144, 140, 140, 140, 137, 136, 135, 133, 131, 131, 129, 119, 118, 115, 114, 113, 110, 110, 109, 107, 106,
    104, 103, 100, 99, 97, 95, 95, 95, 90, 89, 89, 86, 83, 82, 79, 78, 78, 77, 77, 76, 71, 70, 68, 66, 61, 61, 60,
    59, 56, 55, 53, 51, 49, 49, 48, 46, 45, 45, 45, 45, 45, 43, 41, 40, 40, 40, 40, 39, 37, 36, 36, 36, 35, 34, 34,
    34, 33, 32, 30, 29, 28, 26, 26, 25, 24, 24, 24, 23, 21, 21, 21, 19, 18, 18, 18, 17, 16, 16, 16, 14, 13, 12, 12,
    12, 12, 11, 8, 8, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1
};

static bool moe_part(ClRt& cl, bool emu) {
  // one of the engine's groups of 64 experts: every 4th of the list, in a mixed order
  const int G = 64, N = 512, K = 2048, M = 8192, nsb = K / 256;  // (the experts' gate: 2,048 -> 512)
  std::mt19937 rng(11);
  std::vector<int> cnt(G, 0);
  for (size_t i = 0; i < sizeof(kSlots) / sizeof(int); i += 4) cnt[i / 4] = kSlots[i];
  std::shuffle(cnt.begin(), cnt.end(), rng);
  std::vector<int> off(G + 1, 0);
  for (int e = 0; e < G; ++e) off[e + 1] = off[e] + cnt[e];
  const int slots = off[G];
  std::vector<int> rowmap(slots);
  for (int e = 0; e < G; ++e) {  // (an expert's tokens in order, spread over the chunk)
    std::vector<int> t(M);
    for (int i = 0; i < M; ++i) t[i] = i;
    std::shuffle(t.begin(), t.end(), rng);
    std::sort(t.begin(), t.begin() + cnt[e]);
    std::copy(t.begin(), t.begin() + cnt[e], rowmap.begin() + off[e]);
  }
  std::vector<uint32_t> wq((size_t)G * N * K / 4), wh((size_t)G * N * nsb * 10, 0);
  for (auto& v : wq) v = rng();
  std::uniform_real_distribution<float> ud(0.0005f, 0.002f);
  for (size_t b = 0; b < wh.size(); b += 160)
    for (int l = 0; l < 16; ++l) {
      const float d = ud(rng);
      memcpy(&wh[b + l], &d, 4);
      for (int f = 2; f < 6; ++f) wh[b + f * 16 + l] = rng() & 0x3F3F3F3Fu;
    }
  std::vector<int8_t> aq((size_t)M * K);
  for (auto& v : aq) v = (int8_t)((int)(rng() % 255) - 127);
  std::vector<float> asc((size_t)K / 32 * M);
  for (auto& v : asc) v = 0.01f + (float)(rng() % 1000) * 4e-5f;
  cl_mem bwq = cl.buffer(CL_MEM_READ_ONLY, wq.size() * 4, wq.data());
  cl_mem bwh = cl.buffer(CL_MEM_READ_ONLY, wh.size() * 4, wh.data());
  cl_mem baq = cl.buffer(CL_MEM_READ_ONLY, aq.size(), aq.data());
  cl_mem basc = cl.buffer(CL_MEM_READ_ONLY, asc.size() * 4, asc.data());
  cl_mem brow = cl.buffer(CL_MEM_READ_ONLY, rowmap.size() * 4, rowmap.data());
  const size_t cb = (size_t)slots * N * 4;
  cl_mem bc = cl.buffer(CL_MEM_READ_WRITE, cb), bnone = cl.buffer(CL_MEM_READ_WRITE, 64);

  struct Form { std::string name; int tm, cg; bool engine, grf256; };
  std::vector<Form> forms = {{"gemm.cl, 16 slots (the engine)", 16, 1, true, false}};
  for (int tm : {16, 32, 64}) forms.push_back({std::to_string(tm) + " slots", tm, 1, false, true});
  forms.push_back({"32 slots, 4 column groups", 32, 4, false, true});
  forms.push_back({"64 slots, 4 column groups", 64, 4, false, true});
  forms.push_back(forms[0]);  // (again at the end: the card's drift)
  printf("\n== expert tiles: 64 experts' gate, %d slots of an 8,192-token chunk, weights as int8 (layout 101)\n",
         slots);
  std::vector<float> first;
  bool ok = true;
  for (const Form& f : forms) {
    std::vector<int> tiles, tstart(G + 1, 0);
    for (int e = 0; e < G; ++e) {
      tstart[e] = (int)(tiles.size() / 3);
      for (int i = 0; i < cnt[e]; i += f.tm) tiles.insert(tiles.end(), {e, off[e] + i, std::min(f.tm, cnt[e] - i)});
    }
    const int nt = (int)(tiles.size() / 3);
    tstart[G] = nt;
    std::vector<int> listed(1, nt);  // (moe_scan's list: the count, then the tiles)
    listed.insert(listed.end(), tiles.begin(), tiles.end());
    cl_mem bt = cl.buffer(CL_MEM_READ_ONLY, (f.engine ? listed : tiles).size() * 4, (f.engine ? listed : tiles).data());
    cl_mem bts = cl.buffer(CL_MEM_READ_ONLY, tstart.size() * 4, tstart.data());
    cl_kernel k;
    size_t ny = (size_t)nt;
    if (f.engine) {  // (the engine's options on the B-series, its launch: expert.h moe_gemm)
      const std::string o = std::string(emu ? kBase : "-cl-std=CL3.0 -cl-mad-enable") + " -DACT32 -DMOE_TILES" +
                            " -DQTYPE=101" + (emu ? "" : " -DXMX -DTP=8 -DNO_SG8");
      k = cl.kernel(cl.build(read_file("zero/kernels/gemm.cl"), o), "gemm");
      set_args(k, 0, bwq, bwh, baq, basc, bnone, bc, M, N, K, N, 0, bt, bts, 0, G, brow, 1, bnone, 0);
      ny = std::max<size_t>(64, (size_t)M * 8 / 16 / 4 + G);
    } else {
      const std::string o = std::string(kBase) + " -DTM=" + std::to_string(f.tm) + (emu ? " -DTILE_EMU" : "");
      const std::string src = read_file("zero/kernels/gemm/tile.h.cl") + read_file("bench/pp_kit_moe.cl");
      k = cl.kernel(cl.build(src, o), "moe_gate");
      set_args(k, 0, bwq, bwh, baq, basc, bc, M, N, K, bt, nt, brow);
    }
    const Launch x{"moe", k, 2, {(size_t)N, ny}, {(size_t)16 * f.cg, 1}};
    const uint32_t nan = 0x7FC00000u;
    CL_CHECK(clEnqueueFillBuffer(cl.queue, bc, &nan, 4, 0, cb, 0, nullptr, nullptr));
    clReleaseEvent(enqueue(cl, x));
    std::vector<float> out(cb / 4);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, bc, CL_TRUE, 0, cb, out.data(), 0, nullptr, nullptr));
    if (first.empty()) first = out;
    const bool same = memcmp(first.data(), out.data(), cb) == 0;
    ok = ok && same;
    std::vector<double> ms;
    for (int it = 0; it < (emu ? 1 : env("PK_ITERS", 12)); ++it) {
      std::vector<cl_event> ev;
      // (8 in a row, as a prompt keeps the GPU busy)
      for (int r = 0; r < (emu ? 1 : 8); ++r) ev.push_back(enqueue(cl, x));
      CL_CHECK(clFinish(cl.queue));
      double t = 0;
      for (cl_event e : ev) {
        t += ClRt::event_ms(e);
        clReleaseEvent(e);
      }
      ms.push_back(t / (double)ev.size());
    }
    const double md = median(ms), gb = (double)nt * N * (K + nsb * 40.0) / 1e9;
    printf("%-31s %7.3f ms  (best %.3f)  %5.1f TOPS  %5d tiles, %5.2f GB of weights read, spill %zu B  "
           "%s\n", f.name.c_str(), md, *std::min_element(ms.begin(), ms.end()),
           2.0 * slots * N * K / md / 1e9, nt, gb, cl.spill_bytes(k),
           same ? "same bits" : "DIFFERENT");
    clReleaseMemObject(bt);
    clReleaseMemObject(bts);
  }
  if (!ok) printf("a form's results differ from the engine's: please report this\n");
  for (cl_mem m : {bwq, bwh, baq, basc, brow, bc, bnone}) clReleaseMemObject(m);
  return ok;
}
