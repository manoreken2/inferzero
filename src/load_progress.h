// Loading progress for whoever starts the server and waits for it (scripts/zero-server.ps1, the launcher): lines
//   progress: P % <what>        (P 0-100; -1: a step without a measure, shown as busy)
// on stderr (the server's log) without the log's prefix (zlog::raw), each step's first and last line and between
// them one per 5 points or 2 s. The engine
// counts the weight bytes it uploads (begin / add), the expert file and the expert cache count their layers / bytes
// (step), the speech models their layers, the warm-up the kernels it compiles (KernelPhase, kernel_compiled).
// now(): the same step for another thread (the server's /health while a model loads); the state under one lock.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>

namespace loadp {

struct State {
  std::mutex mu;
  std::string what;  // (the step now)
  double done = 0, total = 0;
  int last_pct = -2;
  std::chrono::steady_clock::time_point last{};
  std::string label = "model";  // (what the engine's next load is: "model", "Qwen3-ASR", ...)
  bool on = false;              // (the server turns it on; the command-line tools print their own)
  int kernels = -1;             // (a KernelPhase is on: the kernels compiled in it so far; -1: none is)
};
inline State& st() {
  static State s;
  return s;
}
inline int percent(const State& s) { return s.total > 0 ? (int)(100.0 * std::min(s.done, s.total) / s.total) : -1; }
// (the functions ending in _l: st().mu held)
inline void print_l(bool force) {
  State& s = st();
  if (!s.on) return;
  const auto now = std::chrono::steady_clock::now();
  const int pct = percent(s);
  // (the same percentage of the same step: never twice; a step's first and last line: always; between them a line
  //  when it moved 5 points or 2 s went by: ~20 lines a load where there were ~100 (the log's readers, 2026-11-12))
  if (pct == s.last_pct) return;
  if (!force && pct - s.last_pct < 5 && now - s.last < std::chrono::seconds(2)) return;
  s.last_pct = pct;
  s.last = now;
  zlog::raw("progress: %d %% %s\n", pct, s.what.c_str());  // (no prefix: zero-server.ps1 and the launcher read it)
}
inline void step_l(const std::string& what, double done, double total) {
  State& s = st();
  const bool first = s.what != what;
  if (first) s.last_pct = -2;
  s.what = what;
  s.done = done;
  s.total = total;
  print_l(first || done >= total);
}
// a step measured in units of `total` (bytes: shown in GB); done reported as it grows
inline void step(const std::string& what, double done, double total) {
  std::lock_guard<std::mutex> lk(st().mu);
  step_l(what, done, total);
}
// a step without a measure (an encoder loaded)
inline void busy(const std::string& what) { step(what, 0, 0); }
// the engine's weights: total bytes, then add() per upload
// (the label is used once: an engine that throws while loading leaves "model" for the next one)
inline void begin(double total_bytes) {
  std::lock_guard<std::mutex> lk(st().mu);
  const std::string l = st().label;
  st().label = "model";
  step_l("loading the " + l + " weights", 0, total_bytes);
}
inline void add(double bytes) {
  std::lock_guard<std::mutex> lk(st().mu);
  State& s = st();
  if (s.total <= 0) return;
  s.done += bytes;
  print_l(s.done >= s.total);
}
// the next engine load's name ("Qwen3-ASR"); back to "model" after it
inline void label(const std::string& l) {
  std::lock_guard<std::mutex> lk(st().mu);
  st().label = l;
}
// The warm-up: from here to the object's end every kernel really compiled (not read from the cache: ClRt::build,
// zero/clrt.h) is counted, and the step is then a phase of its own, "compiling kernels: N so far", a line per 2 s;
// with everything cached it never shows. How many there will be is not known beforehand: the
// warm-up's passes ask for them one by one.
struct KernelPhase {
  KernelPhase() {
    std::lock_guard<std::mutex> lk(st().mu);
    st().kernels = 0;
    step_l("warming up the kernels", 0, 0);
  }
  ~KernelPhase() {
    std::lock_guard<std::mutex> lk(st().mu);
    st().kernels = -1;
  }
  KernelPhase(const KernelPhase&) = delete;
  KernelPhase& operator=(const KernelPhase&) = delete;
};
inline void kernel_compiled() {
  std::lock_guard<std::mutex> lk(st().mu);
  State& s = st();
  if (s.kernels < 0) return;
  ++s.kernels;
  s.what = "compiling kernels: " + std::to_string(s.kernels) + " so far";
  s.done = s.total = 0;
  const auto now = std::chrono::steady_clock::now();
  if (s.kernels > 1 && now - s.last < std::chrono::seconds(2)) return;
  s.last_pct = -2;  // (the percentage stays -1: printed for its new text)
  print_l(true);
}
// the step now, for another thread
struct Now {
  std::string what;
  int pct = -1;
  int kernels = 0;  // (> 0: kernels are being compiled, this many so far)
};
inline Now now() {
  std::lock_guard<std::mutex> lk(st().mu);
  return {st().what, percent(st()), std::max(st().kernels, 0)};
}

}  // namespace loadp
