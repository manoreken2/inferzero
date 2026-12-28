// Do independent small launches overlap? (2026-12-14, skipzx-lab) N launches of a one-work-group norm-like kernel,
// each on a row of its own, nothing shared, appended to the in-order immediate list (as the engine does), to a list
// without the in-order flag, each launch waiting on the previous one's event (both lists), to that list with a
// barrier every 1, 2, 3 or 8 launches, and as one launch of N
// work-groups (the ceiling). The same work each way; the best of 5.
//   bin/order_probe [N=2000] [work-groups a launch=1]    (ZE_AFFINITY_MASK picks the GPU)
#include "../src/clrt.h"
#include "../zero/ze_min.h"
#include <chrono>
#include <vector>

static const char* kSrc = R"CLC(
__kernel void normk(__global const float* x, __global float* out, int E) {
  __local float red[256];
  const int t = get_group_id(0), l = get_local_id(0);
  __global const float* a = x + (size_t)t * E;
  float ss = 0.0f;
  for (int i = l; i < E; i += 256) ss += a[i] * a[i];
  red[l] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1) { if (l < s) red[l] += red[l + s]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = rsqrt(red[0] / E + 1e-6f);
  for (int i = l; i < E; i += 256) out[(size_t)t * E + i] = a[i] * r;
  barrier(CLK_GLOBAL_MEM_FENCE);
  float q = 0.0f;
  for (int i = l; i < E; i += 256) q += fabs(out[(size_t)t * E + i]);
  red[l] = q;
}
)CLC";

int main(int argc, char** argv) {
  const int N = argc > 1 ? atoi(argv[1]) : 2000, W = argc > 2 ? atoi(argv[2]) : 1, E = 2304;
  ClRt cl;
  if (!cl.init(false)) return 1;
  cl_program prog = cl.build(kSrc, "-cl-std=CL3.0");
  size_t bn = 0;
  clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof(bn), &bn, nullptr);
  std::vector<uint8_t> bin(bn);
  uint8_t* bp = bin.data();
  clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof(bp), &bp, nullptr);
  if (!ze_load()) return 1;
  ZE_CHECK(zeInit(1));
  uint32_t nd = 1;
  ze_driver_handle_t drv;
  ZE_CHECK(zeDriverGet(&nd, &drv));
  uint32_t ndev = 8;
  ze_device_handle_t devs[8];
  ZE_CHECK(zeDeviceGet(drv, &ndev, devs));
  ze_device_handle_t dev = devs[0];
  ze_device_properties_t dp{};
  dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
  ZE_CHECK(zeDeviceGetProperties(dev, &dp));
  printf("%s, N %d launches of %d work-group(s), E %d\n", dp.name, N, W, E);
  ze_context_handle_t ctx;
  ze_context_desc_t cd{ZE_STYPE_CONTEXT_DESC, nullptr, 0};
  ZE_CHECK(zeContextCreate(drv, &cd, &ctx));
  ze_module_desc_t md{ZE_STYPE_MODULE_DESC, nullptr, 1, bn, bin.data(), "", nullptr};
  ze_module_handle_t mod;
  ZE_CHECK(zeModuleCreate(ctx, dev, &md, &mod, nullptr));
  ze_kernel_desc_t kd{ZE_STYPE_KERNEL_DESC, nullptr, 0, "normk"};
  ze_kernel_handle_t k;
  ZE_CHECK(zeKernelCreate(mod, &kd, &k));
  ZE_CHECK(zeKernelSetGroupSize(k, 256, 1, 1));
  ze_device_mem_alloc_desc_t dd{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, nullptr, 0, 0};
  const size_t rows = (size_t)N * W, bytes = rows * E * 4;
  void *x = nullptr, *o = nullptr;
  ZE_CHECK(zeMemAllocDevice(ctx, &dd, bytes, 4096, dev, &x));
  ZE_CHECK(zeMemAllocDevice(ctx, &dd, bytes, 4096, dev, &o));
  auto run = [&](uint32_t flags, bool one, int bar = 0) {
    ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0, flags, 2, 0};
    ze_command_list_handle_t l;
    ZE_CHECK(zeCommandListCreateImmediate(ctx, dev, &qd, &l));
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
      auto t0 = std::chrono::steady_clock::now();
      if (one) {
        ZE_CHECK(zeKernelSetArgumentValue(k, 0, sizeof(void*), &x));
        ZE_CHECK(zeKernelSetArgumentValue(k, 1, sizeof(void*), &o));
        ZE_CHECK(zeKernelSetArgumentValue(k, 2, sizeof(int), &E));
        ze_group_count_t gc{(uint32_t)rows, 1, 1};
        ZE_CHECK(zeCommandListAppendLaunchKernel(l, k, &gc, nullptr, 0, nullptr));
      } else {
        for (int i = 0; i < N; ++i) {
          void* xi = (char*)x + (size_t)i * W * E * 4;
          void* oi = (char*)o + (size_t)i * W * E * 4;
          ZE_CHECK(zeKernelSetArgumentValue(k, 0, sizeof(void*), &xi));
          ZE_CHECK(zeKernelSetArgumentValue(k, 1, sizeof(void*), &oi));
          ZE_CHECK(zeKernelSetArgumentValue(k, 2, sizeof(int), &E));
          ze_group_count_t gc{(uint32_t)W, 1, 1};
          ZE_CHECK(zeCommandListAppendLaunchKernel(l, k, &gc, nullptr, 0, nullptr));
          if (bar && (i + 1) % bar == 0) ZE_CHECK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr));
        }
      }
      ZE_CHECK(zeCommandListHostSynchronize(l, UINT64_MAX));
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    zeCommandListDestroy(l);
    return best * 1e6;
  };
  const double a = run(2, false), b = run(0, false), c = run(2, true);
  printf("in-order list:       %9.0f us  %6.2f us a launch\n", a, a / N);
  printf("no in-order flag:    %9.0f us  %6.2f us a launch\n", b, b / N);
  printf("one launch (ceiling): %8.0f us\n", c);
  {  // each launch waits on the previous launch's event only (a dependency without a barrier), in both kinds of list
    ze_event_pool_desc_t pd{ZE_STYPE_EVENT_POOL_DESC, nullptr, 0, (uint32_t)N};
    ze_event_pool_handle_t pool;
    ZE_CHECK(zeEventPoolCreate(ctx, &pd, 1, &dev, &pool));
    std::vector<ze_event_handle_t> ev(N);
    for (int i = 0; i < N; ++i) {
      ze_event_desc_t ed{ZE_STYPE_EVENT_DESC, nullptr, (uint32_t)i, 0, 0};
      ZE_CHECK(zeEventCreate(pool, &ed, &ev[i]));
    }
    for (uint32_t flags : {0u, 2u}) {
      ze_command_queue_desc_t qd{ZE_STYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0, flags, 2, 0};
      ze_command_list_handle_t l;
      ZE_CHECK(zeCommandListCreateImmediate(ctx, dev, &qd, &l));
      double best = 1e30;
      for (int rep = 0; rep < 5; ++rep) {
        for (int i = 0; i < N; ++i) ZE_CHECK(zeEventHostReset(ev[i]));
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) {
          void* xi = (char*)x + (size_t)i * W * E * 4;
          void* oi = (char*)o + (size_t)i * W * E * 4;
          ZE_CHECK(zeKernelSetArgumentValue(k, 0, sizeof(void*), &xi));
          ZE_CHECK(zeKernelSetArgumentValue(k, 1, sizeof(void*), &oi));
          ZE_CHECK(zeKernelSetArgumentValue(k, 2, sizeof(int), &E));
          ze_group_count_t gc{(uint32_t)W, 1, 1};
          ze_event_handle_t w = i ? ev[i - 1] : nullptr;
          ZE_CHECK(zeCommandListAppendLaunchKernel(l, k, &gc, ev[i], i ? 1 : 0, i ? &w : nullptr));
        }
        ZE_CHECK(zeCommandListHostSynchronize(l, UINT64_MAX));
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
      zeCommandListDestroy(l);
      printf("%s, each waits on the last one's event: %9.0f us  %6.2f us a launch\n",
             flags ? "in-order list" : "no in-order flag", best * 1e6, best * 1e6 / N);
    }
  }
  for (int bar : {1, 2, 3, 8}) {
    const double d = run(0, false, bar);
    printf("no in-order flag, a barrier every %d: %9.0f us  %6.2f us a launch\n", bar, d, d / N);
  }
  return 0;
}
