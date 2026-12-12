// Drafting turned off for a slot while it loses, host only (tools/server_chat.h; tests/test_draft_guard.cpp).
// (2026-12-10; a 140T on #127: Flash Next --fast with --mtp 15.2-16.8 tok/s against 17.3-17.7 plain at ~49 % accepted)
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>

// The last steps of one kind, drafted or plain: each one's ms and committed tokens, and their ms a token. That is the
// steps' ms over their tokens, not the average of each step's ms per token: a drafted step whose drafts are all refused
// commits one token, so those steps weighed as much as the ones that commit four, and the 35B-A3B on the laptop, 23-30
// tok/s drafting against 20.5 plain, measured drafting as slower.
// The slowest steps are left out when they took over twice the median: one of up to 23 steps, two of 24. (A kernel
// built or loaded by a step: a Pro B70's first drafted step took 11.5 s and, in a moving average, still made drafting
// look 30 times slower than plain 24 steps later; #122, 2026-12-12. Slow steps that keep coming count.)
class StepTimes {
 public:
  static constexpr int kKept = 24;
  void clear() { n_ = at_ = 0; }
  void add(double ms, size_t ntok) {
    ms_[at_] = ms;
    tok_[at_] = (double)ntok;
    at_ = (at_ + 1) % kKept;
    n_ = std::min(n_ + 1, kKept);
  }
  int count() const { return n_; }
  double per_token() const {  // (ms; 0 without a step)
    if (n_ == 0) return 0;
    int by[kKept];
    for (int i = 0; i < n_; ++i) by[i] = i;
    std::sort(by, by + n_, [&](int a, int b) { return ms_[a] < ms_[b]; });
    const double limit = 2 * ms_[by[(n_ - 1) / 2]];
    int keep = n_;
    for (int out = std::max(1, n_ / 12); out > 0 && keep > 1 && ms_[by[keep - 1]] > limit; --out) --keep;
    double ms = 0, tok = 0;
    for (int i = 0; i < keep; ++i) ms += ms_[by[i]], tok += tok_[by[i]];
    return ms / tok;
  }

 private:
  double ms_[kKept] = {}, tok_[kKept] = {};
  int n_ = 0, at_ = 0;
};

// Each generation step is timed to the next one, with the tokens it committed: drafted steps and plain ones apart.
// - The first kCold drafted steps after a load are not counted: they load or build the drafter's kernels.
// - Plain decoding is measured by probes: kProbe plain steps after the first kMinDrafted drafted steps, then 2 every
//   kProbeEvery drafted steps, or 1 every kProbeFar while drafting is well ahead (under 0.8 of plain's time). (A
//   probe costs what drafting would have won: on the 27B, 77 ms a token drafted against 210 plain, probes of 3 steps
//   every 32 cost 3-5 % of the speed.)
// - Drafting that costs more than plain's (1 + kMargin), over at least kMinDrafted steps, goes off for a number of
//   plain steps, then is tried again: kRetryNear after a loss of up to kFar, kRetry after a larger one. Each try that
//   loses again doubles it (up to kRetryMax); a try that wins sets it back. (A short stretch of refused drafts loses a
//   little: Inkling 2 on an A770, 44.2-45.8 ms a token against 41.9-42.6, went off four times for 256 steps in answers
//   that drafted at 22-25 ms as a whole; #125, 2026-12-12.) (On the laptop's 35B-A3B, sampled at temperature 1.3:
//   10-11.6 tok/s drafting at every step against 14.4-14.8 plain; with a fixed 256 the tries cost 4-8 %.) A wrong "off"
//   costs far more than a late one: after 12 drafted steps at a 3 % margin, a greedy answer that drafts at 25.8 tok/s
//   against 21 plain went off (21.0-21.4).
// - A new conversation in the slot drafts again (claim_slot, new_conversation). Steps batched with other slots, or run
//   while other requests generate, are not measured (their time is shared).
// Only which steps draft changes: a step's drafts are verified as before, so greedy answers stay the same, and sampled
// ones with a seed. ARC_MTP_AUTO=0: drafting at every step, as before
struct DraftGuard {
  static constexpr int kProbeEvery = 32, kProbeFar = 256, kProbe = 3, kMinDrafted = 24, kCold = 8;
  static constexpr int kRetryNear = 32, kRetry = 256, kRetryMax = 4096;
  static constexpr double kMargin = 0.05, kFar = 0.15;
  StepTimes drafted, plain;
  int cold = kCold;     // drafted steps still not counted
  int plain_left = 0;   // plain steps still to run (a probe, or drafting off)
  int since_probe = 0;  // drafted steps since the last probe
  int retry = kRetryNear;  // the next off period's plain steps, at least
  bool off = false;     // in an off period (plain_left counts it down)
  static bool enabled() {
    static const bool on = !getenv("ARC_MTP_AUTO") || atoi(getenv("ARC_MTP_AUTO")) != 0;
    return on;
  }
  double d_per() const { return drafted.per_token(); }  // ms a token, drafting
  double p_per() const { return plain.per_token(); }    // ms a token, plain
  bool draft_now() const { return !enabled() || plain_left <= 0; }
  // another conversation: drafting measured afresh and on (its text drafts as well or as badly as it does); plain
  // decoding's measure and `retry` kept (the GPU's, not the text's)
  void new_conversation() {
    drafted.clear();
    plain_left = 0;
    since_probe = 0;
    off = false;
  }
  // a step's time to the next step and the tokens it committed; returns 1 when drafting just went off, 2 back on
  int add(bool was_drafted, double ms, size_t ntok) {
    if (!enabled() || ntok == 0) return 0;
    if (!was_drafted) {
      plain.add(ms, ntok);
      if (plain_left > 0 && --plain_left == 0 && off) {
        off = false;
        drafted.clear();  // (drafting measured afresh)
        since_probe = 0;
        return 2;
      }
      return 0;
    }
    if (cold > 0) {
      --cold;
      return 0;
    }
    drafted.add(ms, ntok);
    const bool known = plain.count() >= kProbe && drafted.count() >= kMinDrafted;
    if (known && d_per() > p_per() * (1.0 + kMargin)) {
      off = true;
      plain_left = d_per() > p_per() * (1.0 + kFar) ? std::max(retry, kRetry) : retry;
      retry = std::min(plain_left * 2, kRetryMax);
      return 1;
    }
    if (known) retry = kRetryNear;  // (this try wins)
    const bool ahead = known && d_per() < p_per() * 0.8;
    if (++since_probe >= (plain.count() < kProbe ? kMinDrafted : ahead ? kProbeFar : kProbeEvery)) {
      since_probe = 0;
      plain_left = plain.count() < kProbe ? kProbe - plain.count() : ahead ? 1 : 2;
    }
    return 0;
  }
};
