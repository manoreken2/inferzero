// The server's drafting guard (src/draft_guard.h), host only: the numbers of the Pro B70 whose first answers lost it.
// Build: .\build.ps1 tests\test_draft_guard.cpp   Run: .\bin\test_draft_guard.exe   (prints ALL OK)
#include "../src/draft_guard.h"
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

struct Run {
  int drafted = 0, plain = 0, went_off = 0;
};
// n tokens: a drafted step takes d_ms and commits toks's counts in turn, a plain one takes p_ms and commits 1
static Run answer(DraftGuard& g, int n, double d_ms, double p_ms, const int (&toks)[4]) {
  Run r;
  for (int done = 0, k = 0; done < n;) {
    const bool d = g.draft_now();
    const int t = d ? toks[k++ % 4] : 1;
    r.went_off += g.add(d, d ? d_ms : p_ms, (size_t)t) == 1;
    ++(d ? r.drafted : r.plain);
    done += t;
  }
  return r;
}

int main() {
  const int code[4] = {4, 4, 3, 4}, story[4] = {1, 1, 2, 1};
  // #122, the B70, fast mode: a hello whose first drafted step took 11.5 s, then code, 22 ms a pass against 10.4 plain
  {
    DraftGuard g;
    g.add(true, 11400, 2);
    g.add(true, 24, 4);
    g.add(true, 22, 3);
    g.new_conversation();
    const Run r = answer(g, 768, 22, 10.4, code);
    printf("a cold first step, then code: %d drafted, %d plain steps, off %d times\n", r.drafted, r.plain, r.went_off);
    CHECK(r.went_off == 0);
    CHECK(r.plain <= 4);  // (the probes)
  }
  // the same slow step later, where it counts: one, or two, of 24 cannot decide
  for (int slow = 1; slow <= 2; ++slow) {
    DraftGuard g;
    answer(g, 400, 22, 10.4, code);
    for (int i = 0; i < slow; ++i) CHECK(g.add(true, 11400, 4) == 0);
    const Run r = answer(g, 400, 22, 10.4, code);
    CHECK(r.went_off == 0);
    CHECK(g.d_per() < 10.4);
  }
  // a slow plain probe does not make plain look slow: text that drafts badly still goes off
  {
    DraftGuard g;
    int off_at = 0;
    for (int i = 1, p = 0; i <= 200 && !off_at; ++i) {
      const bool d = g.draft_now();
      if (g.add(d, d ? 18 : p++ == 0 ? 900 : 10.2, d ? story[i % 4] : 1) == 1) off_at = i;
    }
    printf("a story with a slow first plain step: off after %d steps\n", off_at);
    CHECK(off_at > 0 && off_at <= DraftGuard::kCold + DraftGuard::kMinDrafted + DraftGuard::kProbe + 1);
  }
  // slow steps that keep coming count (every third one, e.g. experts read from the SSD for the drafts)
  {
    DraftGuard g;
    int off = 0;
    for (int i = 0; i < 400 && !off; ++i) {
      const bool d = g.draft_now();
      off = g.add(d, d ? (i % 3 ? 22 : 120) : 10.4, d ? 3 : 1) == 1;
    }
    CHECK(off);
  }
  // every second step slow, 15 % more than plain in all: the two left out do not hide it
  {
    DraftGuard g;
    int off_at = 0;
    for (int i = 1, k = 0; i <= 100 && !off_at; ++i) {
      const bool d = g.draft_now();
      if (g.add(d, d ? (k++ % 2 ? 50 : 22) : 10.4, d ? 3 : 1) == 1) off_at = i;
    }
    printf("every second step slow: off after %d steps\n", off_at);
    CHECK(off_at > 0 && off_at <= DraftGuard::kCold + DraftGuard::kMinDrafted + DraftGuard::kProbe + 1);
  }
  // the B70's story (#122), 13.8 ms a token drafted against 10.2 plain: off as soon as before (kMinDrafted drafted
  // steps, the probe and one step), after a load kCold steps later; with plain measured, after kMinDrafted
  {
    DraftGuard g;
    auto off_after = [&] {
      for (int i = 1, k = 0; i <= 200; ++i) {
        const bool d = g.draft_now();
        if (g.add(d, d ? 17.25 : 10.2, d ? story[k++ % 4] : 1) == 1) return i;
      }
      return 999;
    };
    const int first = off_after();
    g.new_conversation();
    const int next = off_after();
    printf("the B70 story: off after %d steps, in the next conversation after %d\n", first, next);
    CHECK(first == DraftGuard::kCold + DraftGuard::kMinDrafted + DraftGuard::kProbe + 1);
    CHECK(next == DraftGuard::kMinDrafted);
  }
  // a text that drafts badly: off, tried again, off for twice as long; the next conversation drafts at once, and a try
  // that wins sets the wait back
  {
    DraftGuard g;
    const Run r = answer(g, 700, 18, 10.2, story);
    printf("a story: %d drafted, %d plain steps, off %d times\n", r.drafted, r.plain, r.went_off);
    CHECK(r.went_off == 2 && g.off);
    CHECK(g.retry == 4 * DraftGuard::kRetry);
    g.new_conversation();
    CHECK(g.draft_now() && !g.off);
    const Run c = answer(g, 768, 22, 10.4, code);
    CHECK(c.went_off == 0 && c.plain <= 4);
    CHECK(g.retry == DraftGuard::kRetryNear);
  }
  // #125, an A770 with Inkling 2: a stretch of drafts mostly refused, 5-8 % slower than plain, in an answer that drafts
  // at about half of plain's time: tried again soon, not after 256 steps at plain's speed
  for (const double loss : {1.055, 1.08}) {
    DraftGuard g;
    answer(g, 400, 88, 42.5, code);
    Run r;
    for (int i = 0; i < DraftGuard::kMinDrafted && !g.off; ++i) r.went_off += g.add(true, 42.5 * loss, 1) == 1;
    const Run c = answer(g, 1000, 88, 42.5, code);
    const int off = r.went_off + c.went_off;
    printf("24 steps at +%.1f %%, then code: off %d times, %d plain steps of %d\n", 100 * (loss - 1), off, c.plain,
           c.plain + c.drafted);
    CHECK(off == 1);
    CHECK(c.plain <= DraftGuard::kRetryNear + 6);
  }
  // a text that keeps losing a little: the off periods still double, so the tries cost little
  {
    DraftGuard g;
    const int one[4] = {1, 1, 1, 1};
    const Run r = answer(g, 4000, 46, 42.5, one);
    printf("a loss of 8 %% that stays: %d drafted of %d steps, off %d times\n", r.drafted, r.drafted + r.plain,
           r.went_off);
    CHECK(r.went_off >= 5 && r.drafted < 4000 / 16);
  }
  // a step without a token (a stop inside it) changes nothing
  {
    DraftGuard g;
    CHECK(g.add(true, 22, 0) == 0);
    CHECK(g.cold == DraftGuard::kCold && g.drafted.count() == 0);
  }
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails != 0;
}
