// Expert-file v1 has four non-field bytes after type[]. They must not decide whether a package matches.
#include "../zero/expert_store.h"
#include <cstddef>
#include <cstdio>

int main() {
  using L = ExpertStore::LayerInfo;
  static_assert(sizeof(L) == 56 && offsetof(L, part) == 16, "expert-file v1 layout changed");
  L a{}, b{};
  for (int i = 0; i < 3; ++i) { a.type[i] = b.type[i] = 10 + i; a.part[i] = b.part[i] = 4096 * (i + 1); }
  a.rec = b.rec = 24576;
  a.off = b.off = 4096;
  for (size_t i = 12; i < offsetof(L, part); ++i) {
    reinterpret_cast<unsigned char*>(&a)[i] = 0x35;
    reinterpret_cast<unsigned char*>(&b)[i] = 0xac;
  }
  if (!(a == b)) return 1;
  for (int i = 0; i < 3; ++i) {
    ++b.type[i]; if (a == b) return 2; --b.type[i];
    ++b.part[i]; if (a == b) return 3; --b.part[i];
  }
  ++b.rec; if (a == b) return 4; --b.rec;
  ++b.off; if (a == b) return 5;
  // a file with one layer more than the run reads (the MTP layer, last), and the files that must still be refused
  const uint64_t rec = a.rec, n_exp = 4;
  L l0{}, l1 = a, l2 = a, mtp = a;  // (layer 0 is not a MoE layer)
  l2.off = l1.off + rec * n_exp;
  mtp.off = l2.off + rec * n_exp;
  const uint64_t end = mtp.off;  // (where the run without the MTP layer ends)
  using V = std::vector<L>;
  const V full{l0, l1, l2, mtp}, narrow{l0, l1, l2, L{}};
  const auto fit = [](const V& want, uint64_t bytes, const V& have) {
    return ExpertStore::layers_fit(want, bytes, have);
  };
  if (!fit(full, end + rec * n_exp, full) || !fit(narrow, end, narrow)) return 6;
  if (!fit(narrow, end, full)) return 7;                  // (the extra layer: taken)
  if (fit(full, end + rec * n_exp, narrow)) return 8;     // (a layer the run reads is missing: written again)
  V x = full; ++x[1].part[2]; if (fit(narrow, end, x)) return 9;       // (an older layout)
  x = full; x[2].type[0] += 1; if (fit(narrow, end, x)) return 10;     // (other types)
  x = full; x[2].off += 4096; if (fit(narrow, end, x)) return 11;      // (another place)
  x = full; x[3].off = l1.off; if (fit(narrow, end, x)) return 12;     // (an extra layer on top of one that is read)
  x = full; x[0] = a; if (fit(narrow, end, x)) return 13;              // (an extra layer in front)
  x = full; x.pop_back(); if (fit(narrow, end, x)) return 14;          // (another number of layers)
  std::puts("expert-file fields checked; padding ignored; v1 layout unchanged");
}
