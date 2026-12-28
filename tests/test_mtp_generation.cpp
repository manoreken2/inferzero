// The shared greedy acceptance loop used by runz's one-GPU and tensor-split MTP paths.
#include "../zero/mtp_generation.h"
#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
  // Accept one draft, reject the next, then emit the verifier's replacement token.
  {
    const std::vector<float> logits{0, 9, 0, 0, 0, 0, 9, 0, 0, 0, 9, 0};
    const std::vector<int> drafts{1, 3};
    std::vector<int> gen;
    int tok = 0, settled = -1, calls = 0;
    const MtpRunStats stats = run_mtp_generation(
        gen, tok, 3, 99, 4, nullptr,
        [&](int token, const std::vector<int>& generated) {
          CHECK(token == 0 && generated == std::vector<int>{0});
          ++calls;
          MtpPass pass;
          pass.drafts = drafts;
          pass.logits = &logits;
          pass.copied = true;
          return pass;
        },
        [&](int accepted) { settled = accepted; });
    CHECK(gen == std::vector<int>({0, 1, 2}));
    CHECK(tok == 2 && calls == 1 && settled == 1);
    CHECK(stats.steps == 1 && stats.drafted == 2 && stats.accepted == 1);
    CHECK(stats.copy_steps == 1 && stats.copy_drafted == 2 && stats.copy_accepted == 1);
  }
  // An accepted EOS draft ends generation without requesting another draft step.
  {
    const std::vector<float> logits{0, 9, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0};
    std::vector<int> gen;
    int tok = 4, calls = 0, settled = -1;
    const MtpRunStats stats = run_mtp_generation(
        gen, tok, 8, 3, 4, nullptr,
        [&](int, const std::vector<int>&) {
          ++calls;
          MtpPass pass;
          pass.drafts = {1, 3};
          pass.logits = &logits;
          return pass;
        },
        [&](int accepted) { settled = accepted; });
    CHECK(gen == std::vector<int>({4, 1, 3}));
    CHECK(calls == 1 && settled == 2 && tok == 4);
    CHECK(stats.steps == 1 && stats.accepted == 2);
  }
  // Preserve the initial EOS and generation-limit short circuits; neither settles a verification pass.
  for (const auto [initial, limit] : {std::pair{3, 8}, std::pair{1, 1}}) {
    std::vector<int> gen;
    int tok = initial, calls = 0, settled = 0;
    const MtpRunStats stats = run_mtp_generation(
        gen, tok, limit, 3, 4, nullptr,
        [&](int, const std::vector<int>&) { ++calls; return MtpPass{}; },
        [&](int) { ++settled; });
    CHECK(calls == 0 && settled == 0 && stats.steps == 0);
    CHECK(gen.size() == 1 && gen[0] == initial);
  }
  printf("test_mtp_generation: %s\n", fails ? "FAIL" : "all passed");
  return fails ? 1 : 0;
}
