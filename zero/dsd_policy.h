// Adaptive speculative-window policy for the DeepSeek-V4.1 DSpark drafter.
//
// Ported from Basalt's include/basalt/spec/draft_policy.hpp and src/spec/draft_policy.cpp. The window, chance-bin,
// round-cost and no-draft logic follows Basalt's DraftPolicy; lookup/suffix choosing is omitted because this engine has
// no suffix drafter on this path.
//
// MIT License
//
// Copyright (c) 2026 Jesus Gulfo
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
// permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of
// the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
// WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS
// OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#pragma once

#include <algorithm>
#include <array>

class DsdDraftPolicy {
 public:
  static constexpr int kMaxT = 32;
  static constexpr int kBuckets = 4;
  static constexpr int kChanceBins = 9;

  explicit DsdDraftPolicy(int max_t = 6, double margin = 0.05, bool timed = true, double off_card_share = 1.0,
                          bool stabilize_width = true)
      : max_t_(std::clamp(max_t, 1, kMaxT)),
        margin_(margin),
        timed_(timed),
        stabilize_width_(timed && stabilize_width) {
    const double w = std::clamp(off_card_share * 2.5, 0.0, 1.0);
    shape_[0] = 0.0;
    shape_[1] = 1.0;
    for (int t = 2; t <= kMaxT; ++t) {
      const double res = 1.0 + kResidentRow * (double)(t - 1);
      shape_[t] = (1.0 - w) * res + w * kShape[t];
    }
  }

  double chance_rate(float chance) const {
    const int b = chance_bin(chance);
    const double c = std::clamp((double)chance, 0.0, 1.0);
    return (c_ok_[b] + kChancePriorN * c) / (c_n_[b] + kChancePriorN);
  }
  double cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    return (scale_ > 0 ? scale_ : 1.0) * base(t);
  }
  int max_t() const { return max_t_; }
  double drafting_rate() const { return d_ms_ > 0 ? d_tok_ / d_ms_ : 0.0; }
  double plain_rate() const { return p_ms_ > 0 ? 1.0 / p_ms_ : 0.0; }
  bool timed() const { return timed_; }

  // The window (1 + up to `n` drafts) with the most expected committed tokens per measured ms.
  int window(const float* chance, int n, bool causal = false) const {
    const int most = std::clamp(n + 1, 1, max_t_);
    double e = 1.0, all = 1.0, best = neural_rate(1, 1.0);
    int best_t = 1;
    if (causal) {
      for (int t = 2; t <= most; ++t) {
        all *= chance_rate(chance[t - 2]);
        e += all;
        const double r = neural_rate(t, e);
        if (r > best) {
          best = r;
          best_t = t;
        } else {
          if (unmeasured(t) && all >= kProbeChance) best_t = t;
          break;
        }
      }
      return best_t;
    }
    for (int t = 2; t <= most; ++t) {
      all *= chance_rate(chance[t - 2]);
      e += all;
      const double r = neural_rate(t, e);
      if (r > best) {
        best = r;
        best_t = t;
      }
    }
    if (best_t < most && unmeasured(best_t + 1)) {
      double joint = 1.0;
      for (int i = 0; i < best_t; ++i) joint *= chance_rate(chance[i]);
      if (joint >= kProbeChance) ++best_t;
    }
    return best_t;
  }

  void observe_window(const float* chance, int t, int accepted, double round_ms) {
    observe_chances(chance, t, accepted);
    observe_cost(t, round_ms);
    if (t > 1) {
      const double got = accepted + 1.0;
      held_ = accepted == t - 1;
      mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
      mtp_n_[t] += 1.0;
    }
  }

  void observe_chances(const float* chance, int t, int accepted) {
    const int tested = std::min(t - 1, accepted + 1);
    for (int i = 0; i < tested; ++i) {
      const int b = chance_bin(chance[i]);
      c_ok_[b] = kChanceDecay * c_ok_[b] + (i < accepted ? 1.0 : 0.0);
      c_n_[b] = kChanceDecay * c_n_[b] + 1.0;
    }
  }

  void observe_cost(int t, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    ++round_;
    if (!timed_) round_ms = shape_[t];
    if (round_ms > 0) {
      if (scale_ <= 0) scale_ = round_ms / shape_[t];
      if (!recent(t)) {
        base_[t] = base(t);
        base_n_[t] = kBasePrior;
      }
      scale_ += kScaleAlpha * (round_ms / base_[t] - scale_);
      const double w = std::max(kCostAlpha, 1.0 / (base_n_[t] + 1.0));
      base_[t] = (1.0 - w) * base_[t] + w * round_ms / scale_;
      base_n_[t] += 1.0;
      seen_[t] = round_;
    }
  }

  // Whether the drafter runs after this window. Timed policies probe drafting/plain phases; untimed always drafts.
  bool draft_next() {
    if (!timed_) return true;
    ++regime_round_;
    if (left_ > 0) {
      --left_;
      return drafting_;
    }
    const bool d_known = d_n_ >= kProbeRounds / 2, p_known = p_n_ >= kProbeRounds / 2;
    const double d = drafting_rate(), pl = plain_rate();
    if (!drafting_ && !probing_plain_) {
      drafting_ = true;
      d_n_ = 0;
      left_ = kProbeRounds;
    } else if (!d_known) {
      drafting_ = true;
      left_ = kProbeRounds;
    } else if (!p_known || (regime_round_ - p_at_ > kPlainStale && d < kPlainSure * pl)) {
      drafting_ = false;
      probing_plain_ = true;
      p_n_ = 0;
      left_ = kProbeRounds;
    } else if (d >= pl) {
      drafting_ = true;
      probing_plain_ = false;
      pause_ = 0;
      left_ = kDraftStretch;
    } else {
      drafting_ = false;
      probing_plain_ = false;
      pause_ = pause_ == 0 ? kPauseFirst : std::min(2 * pause_, kPauseMost);
      left_ = pause_;
    }
    if (left_ > 0) --left_;
    return drafting_;
  }

  // After a round: whether its window verified the drafter's drafts and whether the drafter ran after it.
  void observe_round(bool verified, bool drafted, int t, int tokens, double round_ms) {
    if (!timed_ || round_ms <= 0.0) return;
    const auto ema = [](double& v, int n, double x) { v = n == 0 ? x : v + kRoundAlpha * (x - v); };
    if (verified && drafted) {
      ema(d_tok_, d_n_, (double)tokens);
      ema(d_ms_, d_n_, round_ms);
      ++d_n_;
    } else if (!verified && !drafted && t == 1) {
      ema(p_ms_, p_n_, round_ms);
      ++p_n_;
      p_at_ = regime_round_;
    }
  }

 private:
  static constexpr double kResidentRow = 0.14;
  static constexpr double kShape[] = {0.0,  1.0,  1.35, 1.7,  2.05, 2.45, 2.85, 3.25, 3.6,  3.95, 4.3,
                                      4.65, 5.0,  5.35, 5.7,  6.05, 6.4,  6.75, 7.1,  7.45, 7.8,  8.15,
                                      8.5,  8.85, 9.2,  9.55, 9.9,  10.25, 10.6, 10.95, 11.3, 11.65, 12.0};
  static constexpr double kScaleAlpha = 0.2;
  static constexpr double kCostAlpha = 0.1;
  static constexpr double kBasePrior = 3.0;
  static constexpr long kStale = 64;
  static constexpr double kTokAlpha = 0.05;
  static constexpr double kChanceDecay = 0.98;
  static constexpr double kChancePriorN = 10.0;
  static constexpr double kProbeChance = 0.85;
  static constexpr double kRoundAlpha = 0.2;
  static constexpr int kProbeRounds = 8;
  static constexpr int kDraftStretch = 64;
  static constexpr int kPauseFirst = 16, kPauseMost = 256;
  static constexpr long kPlainStale = 512;
  static constexpr double kPlainSure = 1.5;
  static constexpr float kChanceEdge[] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};

  static int chance_bin(float chance) {
    int b = 0;
    while (b < kChanceBins - 1 && chance >= kChanceEdge[b]) ++b;
    return b;
  }
  double best_rate() const {
    double hi = 0.0;
    for (int b = 0; b < kChanceBins; ++b) {
      const double top = b < kChanceBins - 1 ? (double)kChanceEdge[b] : 1.0;
      hi = std::max(hi, (c_ok_[b] + kChancePriorN * top) / (c_n_[b] + kChancePriorN));
    }
    return hi;
  }
  bool recent(int t) const { return base_n_[t] > 0 && round_ - seen_[t] <= kStale; }
  bool unmeasured(int t) const { return base_n_[t] < kBasePrior + 3.0 || !recent(t); }
  double base(int t) const {
    if (recent(t)) return base_[t];
    for (const bool lately : {true, false}) {
      const double b = base_from(t, lately);
      if (b > 0) return b;
    }
    return shape_[t];
  }
  double base_from(int t, bool lately) const {
    int lo = 0, hi = 0, below = 0;
    for (int u = 1; u <= kMaxT; ++u) {
      if (u == t || base_n_[u] <= 0 || (lately && !recent(u))) continue;
      if (u < t) {
        below = lo;
        lo = u;
      } else {
        hi = u;
        break;
      }
    }
    if (lo > 0 && hi > 0) return base_[lo] + (base_[hi] - base_[lo]) * (double)(t - lo) / (double)(hi - lo);
    if (lo > 0 && below > 0)
      return base_[lo] + std::max(0.0, (base_[lo] - base_[below]) / (double)(lo - below)) * (double)(t - lo);
    if (lo > 0) return base_[lo] * shape_[t] / shape_[lo];
    if (hi > 0) return base_[hi] * shape_[t] / shape_[hi];
    return -1.0;
  }
  double neural_rate(int t, double expected) const {
    const double rate = expected / cost_ms(t);
    return stabilize_width_ && t <= 4 && round_ >= 8 && seen_[t] == round_ ? rate * 1.015 : rate;
  }

  int max_t_;
  double margin_;
  bool timed_;
  bool stabilize_width_;
  std::array<double, kMaxT + 1> shape_{};
  double scale_ = 0.0;
  std::array<double, kMaxT + 1> base_{}, base_n_{};
  std::array<long, kMaxT + 1> seen_{};
  long round_ = 0;
  std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};
  bool held_ = false;
  std::array<double, kChanceBins> c_ok_{}, c_n_{};
  double d_tok_ = 0.0, d_ms_ = 0.0, p_ms_ = 0.0;
  int d_n_ = 0, p_n_ = 0;
  long p_at_ = -1;
  long regime_round_ = 0;
  bool drafting_ = true, probing_plain_ = false;
  int left_ = 0;
  int pause_ = 0;
};
