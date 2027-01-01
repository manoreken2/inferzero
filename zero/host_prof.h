// ARC_HOST_PROF=1: host-side time outside the kernels, summed over one MoE pass (a prompt chunk or a generation
// step).  ARC_BASALT_PROF=1 keeps its older basalt-prof line for .basalt packs, but uses the same counters.
//
// route_ms: waits for the routing ids (the GPU finishes before the host knows the experts)
// ensure_ms: XCache::ensure(), the expert reads and copies while the GPU waits (streamed MoE)
// preload_ms / upload_ms / experts / bytes / basalt_layer_ms: .basalt packs' pinned host staging, upload wait and
//   the MoE block after its router / shared gate-up (the old basalt-prof fields)
// layer_ms / moe_layers: the whole layer_moe call, from its router through the combine
// xread_ms / xwait_ms / ssd_bytes: XCache's SSD reads, its prefetch joins and the bytes read in this pass
// tp_wait_ms / tp_reduces: this shard's TpComm::wait_ms / reduces added during the pass (host sums)
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdlib>

struct HostProf {
  bool host = false;    // ARC_HOST_PROF=1: the common host-prof line for every MoE model
  bool basalt = false;  // ARC_BASALT_PROF=1: the .basalt legacy line (or the common line on another model)
  bool active = false;  // between the first layer's reset and the last layer's print
  double route_ms = 0, ensure_ms = 0, preload_ms = 0, upload_ms = 0, layer_ms = 0, basalt_layer_ms = 0;
  double xread_ms = 0, xwait_ms = 0, tp_wait_ms = 0;
  double xread0 = 0, xwait0 = 0, tp_wait0 = 0;
  uint64_t experts = 0, bytes = 0, moe_layers = 0, ssd_bytes = 0, bytes0 = 0, tp_reduces = 0, tp_reduces0 = 0;

  HostProf() {
    const char* h = std::getenv("ARC_HOST_PROF");
    const char* b = std::getenv("ARC_BASALT_PROF");
    host = h && std::atoi(h) != 0;
    basalt = b && std::atoi(b) != 0;
  }
  bool on() const { return host || basalt; }
  static double ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }
};
