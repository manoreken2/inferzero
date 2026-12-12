// What does a work-group with nothing to do cost? A verification pass's expert launches start one row of work-groups
// per tile there could be; how many tiles there are is known on the GPU only, and the others return at once (#122,
// 2026-12-12; docs/plan-b60-generation.md, "A drafted step"). No model needed: random weights of Qwen4 35B's shape
// (256 experts of 512 x 2,048), the engine's own kernels (decode_moe.cl moe_gateup_q / moe_down_q).
//   bin\tile_probe.exe [--rows 4] [--launches 200] [--gu-type 23] [--down-type 12]
// --rows 2 / 4 rows of 8 experts each: 16 / 32 slots. For every count of real tiles, the same tiles launched for:
//   fixed N     N rows of work-groups, the count known to the CPU (N = the real tiles: the best there can be)
//   + count     the same with a small kernel in front that writes the count (what moe_scan does in the engine)
//   indirect    that kernel, a barrier, and the launch taking its size from the count it wrote
// Every launch takes other experts; many launches back to back and one wait at the end, the best of 2, so a launch's
// time holds its share of the launch overhead. The outputs are compared with the fixed launch's.
// Reading: "fixed 32" close to "fixed <real>": empty work-groups are cheap, leave it. Far apart: compare "indirect"
// with "+ count" at 32, which is what the engine would gain.
#include "../zero/clrt.h"
#include "../src/quants.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;
typedef ze_result_t (*IndirectFn)(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t*,
                                  ze_event_handle_t, uint32_t, ze_event_handle_t*);

static const char* kCount = R"CLC(
__kernel void put_count(__global const int* tiles, uint gx, __global uint* args) {
  args[0] = gx, args[1] = (uint)tiles[0], args[2] = 1;
}
)CLC";

int main(int argc, char** argv) {
  int rows = 4, launches = 200, tgu = 23, tdn = 12;
  for (int i = 1; i < argc; ++i)
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      printf("usage: tile_probe [--rows 4] [--launches 200] [--gu-type 23] [--down-type 12]\n"
             "What an expert launch's work-groups without a tile cost (no model needed; under a minute).\n"
             "  --rows 2 / 4    the rows of a verification pass: 16 / 32 expert slots\n"
             "  --launches N    launches a test, back to back (default 200)\n"
             "  --gu-type T, --down-type T   the weights' ggml types (default 23, IQ4_XS, and 12, Q4_K)\n");
      return 0;
    }
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    const int v = atoi(argv[i + 1]);
    if (a == "--rows") rows = v <= 2 ? 2 : 4;
    else if (a == "--launches") launches = std::max(10, v);
    else if (a == "--gu-type") tgu = v;
    else if (a == "--down-type") tdn = v;
  }
  const int NE = 256, NU = 8, E = 2048, F = 512, n = rows * NU, M = 16, kLists = 64;
  ClRt cl;
  if (!cl.init()) return 1;
  void* lib = plat::dl_open("ze_loader.dll", "libze_loader.so.1");
  const IndirectFn indirect = lib ? (IndirectFn)plat::dl_sym(lib, "zeCommandListAppendLaunchKernelIndirect") : nullptr;
  std::mt19937 rng(7);
  auto random_buf = [&](size_t bytes) {  // (random bytes: the B-series compress a buffer of one value)
    std::vector<uint32_t> h((bytes + 3) / 4);
    for (auto& w : h) w = rng();
    return cl.buffer(CL_MEM_READ_ONLY, h.size() * 4, h.data());
  };
  const size_t gu_bytes = (size_t)NE * F * (E / 256) * raw_padded_sb_bytes((uint32_t)tgu),
               dn_bytes = (size_t)NE * E * (F / 256) * raw_padded_sb_bytes((uint32_t)tdn);
  cl_mem d_g = random_buf(gu_bytes + 65536), d_u = random_buf(gu_bytes + 65536), d_d = random_buf(dn_bytes + 65536);
  cl_mem d_aq = random_buf((size_t)M * E), d_hq = random_buf((size_t)n * F);
  const std::vector<float> sc((size_t)(E / 32) * std::max(M, n), 0.01f), wt(n, 0.1f);
  cl_mem d_asc = cl.buffer(CL_MEM_READ_ONLY, sc.size() * 4, sc.data());
  cl_mem d_swt = cl.buffer(CL_MEM_READ_ONLY, wt.size() * 4, wt.data());
  const auto tabs = build_iq_tables();
  cl_mem d_tabs = cl.buffer(CL_MEM_READ_ONLY, tabs.size() * 4, tabs.data());
  std::vector<int> stok(n);
  for (int i = 0; i < n; ++i) stok[i] = i % rows;
  cl_mem d_stok = cl.buffer(CL_MEM_READ_ONLY, stok.size() * 4, stok.data());
  const size_t nh = (size_t)n * F, ny = (size_t)n * E;
  cl_mem d_h = cl.buffer(CL_MEM_READ_WRITE, nh * 4), d_y = cl.buffer(CL_MEM_READ_WRITE, ny * 4);
  cl_mem d_args = cl.buffer(CL_MEM_READ_WRITE, 64);

  const std::string src = read_file("zero/kernels/decode.cl") + read_file("zero/kernels/decode_moe.cl");
  const std::string base = "-cl-std=CL3.0 -cl-mad-enable -DMOE_Q -DGU_TWO -DTM=" + std::to_string(rows);
  cl_kernel kg = cl.kernel(cl.build(src, base + " -DGROWS=1 -DQT=" + std::to_string(tgu)), "moe_gateup_q");
  cl_kernel kd = cl.kernel(cl.build(src, base + " -DGROWS=4 -DQT=" + std::to_string(tdn)), "moe_down_q");
  cl_kernel kc = cl.kernel(cl.build(kCount, "-cl-std=CL3.0"), "put_count");
  const uint32_t hwt = zrt::hw_threads();
  printf("tile_probe: %d rows, %d slots; gate / up %s, down %s; 512 sub-groups a tile, GPU threads %u; %d launches a "
         "test\n", rows, n, ggml_type_name((uint32_t)tgu), ggml_type_name((uint32_t)tdn), hwt, launches);
  if (!indirect) printf("(this driver has no indirect launch: those rows are left out)\n");
  printf("%-8s %5s %-12s %7s %10s %s\n", "kernel", "tiles", "launch", "waves", "us/launch", "output");

  enum Mode { kFixed, kWithCount, kIndirect };
  bool all_same = true;
  for (const bool gate : {true, false}) {
    cl_kernel k = gate ? kg : kd;
    cl_mem out = gate ? d_h : d_y;
    const size_t nout = gate ? nh : ny;
    for (int real : {0, n / 4, n / 2, 3 * n / 4, n}) {
      // the tile lists: the slots dealt over `real` experts, a tile each (n / 4 tiles: every row chose the same 8);
      // 0 tiles: empty work-groups alone, what they cost when no real work hides them
      std::vector<cl_mem> lists;
      for (int s = 0; s < kLists; ++s) {
        std::vector<int> ids(NE), t(1 + 3 * n, 0);
        for (int i = 0; i < NE; ++i) ids[i] = i;
        std::shuffle(ids.begin(), ids.end(), rng);
        t[0] = real;
        for (int i = 0, at = 0; i < real; ++i) {
          const int c = n / real + (i < n % real);
          t[1 + 3 * i] = ids[i], t[2 + 3 * i] = at, t[3 + 3 * i] = c, at += c;
        }
        lists.push_back(cl.buffer(CL_MEM_READ_ONLY, t.size() * 4, t.data()));
      }
      auto append = [&](int l, uint32_t ny_groups, Mode m) {
        cl_mem tiles = lists[(size_t)l % lists.size()];
        if (m != kFixed) {
          set_args(kc, 0, tiles, (cl_uint)32, d_args);
          ZE_CHECK(zeKernelSetGroupSize(kc->k, 1, 1, 1));
          const ze_group_count_t one{1, 1, 1};
          ZE_CHECK(zeCommandListAppendLaunchKernel(zrt::D().cl, kc->k, &one, nullptr, 0, nullptr));
        }
        if (gate) set_args(k, 0, d_g, d_u, F, E, d_tabs, d_aq, d_asc, M, tiles, d_stok, d_h);
        else set_args(k, 0, d_d, E, F, d_tabs, d_hq, d_asc, n, tiles, d_swt, d_y);
        ZE_CHECK(zeKernelSetGroupSize(k->k, 256, 1, 1));
        if (m == kIndirect) {
          ZE_CHECK(zeCommandListAppendBarrier(zrt::D().cl, nullptr, 0, nullptr));
          ZE_CHECK(indirect(zrt::D().cl, k->k, (const ze_group_count_t*)d_args->ptr, nullptr, 0, nullptr));
        } else {
          const ze_group_count_t gc{32, ny_groups, 1};
          ZE_CHECK(zeCommandListAppendLaunchKernel(zrt::D().cl, k->k, &gc, nullptr, 0, nullptr));
        }
      };
      auto output = [&](uint32_t ny_groups, Mode m) {  // (the first list alone, from a zeroed buffer)
        std::vector<float> v(nout, 0.0f);
        CL_CHECK(clEnqueueWriteBuffer(cl.queue, out, CL_TRUE, 0, nout * 4, v.data(), 0, nullptr, nullptr));
        append(0, ny_groups, m);
        CL_CHECK(clEnqueueReadBuffer(cl.queue, out, CL_TRUE, 0, nout * 4, v.data(), 0, nullptr, nullptr));
        return v;
      };
      const std::vector<float> want = output((uint32_t)std::max(real, 1), kFixed);
      auto test = [&](const std::string& name, uint32_t ny_groups, Mode m) {
        const std::vector<float> got = output(ny_groups, m);
        const bool same = !memcmp(got.data(), want.data(), nout * 4);
        all_same = all_same && same;
        double best = 1e30;
        for (int pass = 0; pass < 3; ++pass) {  // (the first not timed)
          const auto t0 = clk::now();
          for (int l = 0; l < launches; ++l) append(l, ny_groups, m);
          zrt::sync();
          const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / launches;
          if (pass > 0) best = std::min(best, us);
        }
        printf("%-8s %5d %-12s %7.2f %10.2f %s\n", gate ? "gate/up" : "down", real, name.c_str(),
               hwt ? 512.0 * ny_groups / hwt : 0.0, best, same ? "same" : "DIFFERENT");
        fflush(stdout);
      };
      const int old = n + NU;  // (what the engine launched before 2026-12-12)
      if (real < n) test("fixed " + std::to_string(std::max(real, 1)), (uint32_t)std::max(real, 1), kFixed);
      for (int ny_groups : {n, old}) test("fixed " + std::to_string(ny_groups), (uint32_t)ny_groups, kFixed);
      test("+ count", (uint32_t)n, kWithCount);
      if (indirect && real) test("indirect", (uint32_t)real, kIndirect);
      for (cl_mem b : lists) clReleaseMemObject(b);
    }
  }
  printf("outputs: %s\n", all_same ? "all the same" : "DIFFERENT");
  return all_same ? 0 : 1;
}
