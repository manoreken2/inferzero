// The one-token MoE layer's plan keys (docs/plan-b60-generation.md, step 2, 2026-12-11): what a token's MoE layer folds
// into its expert kernels, from the GPU kind's entry (zero/gemm/kind_defaults.h KindMoe) and the switches. The expert
// strategy (zero/gemm/strategies/expert.h plan_experts) reads it and applies each key where the layer's form allows,
// saying once when a key asked for is not applied on a form. A plain header without the runtime, so
// tests/test_moe_plan.cpp checks it on any PC.
//
// ARC_MOE_PLAN="key=value,...": the keys by hand, for sweeps (bench/gpu_sweep -MoeDec) and owners' tests; a key set
// here wins over the older switch below. Keys:
//   qin  (0 / 1, step 2a) one token's down kernel (decode_moe.cl moe_down_q -DDN_QIN) quantizes the slots' f32 h
//        itself, both passes in precise mode, so the moe_quant launch goes; bit for bit. Only on moe_down_q's one-token
//        vector path: the down types with a vector decoder, unpadded expert rows, not the prompt's two-pass GEMM with mins
// A value the plan cannot take is left out with a note. The older switch is its alias and keeps working:
// ARC_MOE_DN_QIN=0 / 1 (qin).
#pragma once
#include "kind_defaults.h"
#include <cstdlib>
#include <string>

namespace gemm {

struct MoeEnv {
  std::string plan;  // ARC_MOE_PLAN
  int dn_qin = -1;   // ARC_MOE_DN_QIN (-1 unset)
};

inline MoeEnv moe_env_read() {
  MoeEnv e;
  if (const char* v = getenv("ARC_MOE_PLAN")) e.plan = v;
  if (const char* v = getenv("ARC_MOE_DN_QIN")) e.dn_qin = atoi(v) != 0 ? 1 : 0;
  return e;
}

struct MoePlan {
  bool qin = false;  // step 2a, above
};

// The plan for one process (it depends on the GPU kind and the switches only). notes: what was set by hand and what
// was left out (said once by the engine)
inline MoePlan plan_moe(Kind kind, const MoeEnv& env, std::string* notes = nullptr) {
  const KindMoe& k = kind_entry(kind).moe;
  MoePlan p;
  auto note = [&](const std::string& s) {
    if (notes) *notes += (notes->empty() ? "" : "; ") + s;
  };
  p.qin = k.qin;
  if (env.dn_qin >= 0) p.qin = env.dn_qin != 0;
  size_t i = 0;
  const std::string& s = env.plan;
  while (i <= s.size() && !s.empty()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    std::string t = s.substr(i, j - i);
    while (!t.empty() && t.front() == ' ') t.erase(t.begin());
    while (!t.empty() && t.back() == ' ') t.pop_back();
    i = j + 1;
    if (t.empty()) continue;
    const size_t eq = t.find('=');
    const std::string key = t.substr(0, eq), val = eq == std::string::npos ? "" : t.substr(eq + 1);
    if (key != "qin") {
      note("key '" + key + "' not known (qin)");
      continue;
    }
    char* end = nullptr;
    const long v = strtol(val.c_str(), &end, 10);
    if (val.empty() || !end || *end || (v != 0 && v != 1)) note(key + "=" + val + " left out: 0 or 1");
    else p.qin = v != 0;
  }
  return p;
}

// The plan's line (ARC_GEMM_PLAN=1)
inline std::string moe_plan_text(const MoePlan& p) { return std::string("qin ") + (p.qin ? "1" : "0"); }

}  // namespace gemm
