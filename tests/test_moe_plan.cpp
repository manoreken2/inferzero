// The one-token MoE layer's plan keys (zero/gemm/moe_plan.h, plan-b60-generation step 2): every GPU kind's default
// (off everywhere until a kind's sweep measures a key faster), ARC_MOE_PLAN's keys and their values, the older switch
// it aliases (ARC_MOE_DN_QIN) and which of the two wins, and the values the plan cannot take (left out with a note).
// No GPU needed.
//   .\build.ps1 tests\test_moe_plan.cpp; .\bin\test_moe_plan.exe   (ALL OK)
#include "../zero/gemm/moe_plan.h"
#include <cstdio>
#include <string>

static int fails = 0, cases = 0;

static void check(bool ok, const std::string& what) {
  ++cases;
  if (!ok) {
    ++fails;
    printf("FAIL %s\n", what.c_str());
  }
}

static gemm::MoeEnv env_of(const char* plan, int dn_qin = -1) {
  gemm::MoeEnv e;
  if (plan) e.plan = plan;
  e.dn_qin = dn_qin;
  return e;
}

int main() {
  for (int ki = 0; ki < (int)gemm::Kind::Count; ++ki) {
    const gemm::Kind kind = (gemm::Kind)ki;
    const std::string kn = "kind " + std::to_string(ki);
    std::string notes;
    // (the defaults: the kind's entry; qin on Xe-LPG only since 2026-12-11, off on every other kind)
    const gemm::MoePlan d = gemm::plan_moe(kind, env_of(nullptr), &notes);
    const bool q0 = kind == gemm::Kind::XeLPG;
    check(d.qin == gemm::kind_entry(kind).moe.qin && d.qin == q0 && notes.empty(), kn + ": qin's default");
    check(gemm::moe_plan_text(d) == (q0 ? "qin 1" : "qin 0"), kn + ": the plan's line");
    // (the key by hand, both values)
    for (int v : {0, 1}) {
      notes.clear();
      const std::string pl = "qin=" + std::to_string(v);
      const gemm::MoePlan p = gemm::plan_moe(kind, env_of(pl.c_str()), &notes);
      check(p.qin == (v == 1) && notes.empty(), kn + ": " + pl);
    }
    // (the alias alone, and the key winning over it in both directions)
    for (int a : {0, 1}) {
      notes.clear();
      check(gemm::plan_moe(kind, env_of(nullptr, a), &notes).qin == (a == 1) && notes.empty(),
            kn + ": ARC_MOE_DN_QIN=" + std::to_string(a));
      const std::string pl = "qin=" + std::to_string(1 - a);
      check(gemm::plan_moe(kind, env_of(pl.c_str(), a), &notes).qin == (a == 0), kn + ": " + pl + " over the alias");
    }
    // (values and keys left out, each with its note; the rest of the string still read)
    for (const char* bad : {"qin=2", "qin=", "qin", "qin=x"}) {
      notes.clear();
      const gemm::MoePlan p = gemm::plan_moe(kind, env_of(bad), &notes);
      check(p.qin == d.qin && notes.find("left out") != std::string::npos, kn + ": " + bad + " left out");
    }
    notes.clear();
    const gemm::MoePlan u = gemm::plan_moe(kind, env_of(" comb=1 , qin=1 "), &notes);
    check(u.qin && notes.find("key 'comb' not known") != std::string::npos, kn + ": an unknown key, the next one read");
  }
  printf("%d cases, %d failed\n", cases, fails);
  if (fails == 0) printf("ALL OK\n");
  return fails ? 1 : 0;
}
