// Greedy acceptance shared by runz's one-GPU and tensor-split MTP paths.
#pragma once
#include "../src/logits_scan.h"
#include <chrono>
#include <cstdio>
#include <vector>

struct MtpPass {
  std::vector<int> drafts;
  const std::vector<float>* logits = nullptr;
  bool copied = false;
  double draft_ms = 0, verify_ms = 0;
};
struct MtpRunStats {
  int steps = 0, accepted = 0, drafted = 0, copy_steps = 0, copy_drafted = 0, copy_accepted = 0;
  double draft_ms = 0, verify_ms = 0, done_ms = 0;
};

// The paths supply their own draft/verify and rollback calls; token acceptance, generation limits, logits dumps and
// counters stay shared so both paths retain the same greedy behavior.
template <typename DraftVerify, typename VerifyDone>
MtpRunStats run_mtp_generation(std::vector<int>& gen, int& tok, int n_gen, int eos, size_t vocab, FILE* dl,
                               DraftVerify&& draft_verify, VerifyDone&& verify_done) {
  MtpRunStats stats;
  auto argmax_row = [&](const std::vector<float>& logits, int row) {
    return (int)logit_scan::first_max(logits.data() + row * vocab, vocab);
  };
  while ((int)gen.size() < n_gen) {
    gen.push_back(tok);
    if (tok == eos || (int)gen.size() >= n_gen) break;
    MtpPass pass = draft_verify(tok, gen);
    const std::vector<float>& logits = *pass.logits;
    stats.draft_ms += pass.draft_ms;
    stats.verify_ms += pass.verify_ms;
    int accepted = 0, next = argmax_row(logits, 0);
    if (dl) fwrite(logits.data(), sizeof(float), vocab, dl);
    bool stop = false;
    while (accepted < (int)pass.drafts.size() && next == pass.drafts[accepted]) {
      gen.push_back(next);
      ++accepted;
      if (next == eos || (int)gen.size() >= n_gen) { stop = true; break; }
      next = argmax_row(logits, accepted);
      if (dl) fwrite(logits.data() + accepted * vocab, sizeof(float), vocab, dl);
    }
    const auto done_start = std::chrono::steady_clock::now();
    verify_done(accepted);
    stats.done_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - done_start).count();
    ++stats.steps;
    stats.drafted += (int)pass.drafts.size();
    stats.accepted += accepted;
    if (pass.copied) ++stats.copy_steps, stats.copy_drafted += (int)pass.drafts.size(), stats.copy_accepted += accepted;
    if (stop) break;
    tok = next;
  }
  return stats;
}
