// Makes the level 1 tasks of docs/design-task-tests.md: small C++ projects in which a call goes through 3 to 6 files,
// each with a change that touches several of them, the right solution and a hidden test. The same seed always gives the
// same task. Also puts a model's answer into a fresh copy of its task (--apply).
//   task_gen --out DIR [--seeds 1-20] [--chain 4] [--family param|const|table]
//   task_gen --apply ANSWER.json TASK_DIR OUT_DIR
//     prints the verdict on the edits: ok, or edit / loop / limit / early / table and why
// A task's folder: task.json (the prompt and what the scoring needs), start/, solution/, hidden/test_main.cpp.
// bench/task_run.cpp asks the tasks, bench/task_score.sh builds and tests the answers in a closed box.
#include "../src/json.h"
#include "../src/log.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>

namespace fs = std::filesystem;
using std::string;
using i64 = int64_t;

// splitmix64: the same numbers on every compiler (the standard distributions differ)
struct Rng {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  i64 in(i64 lo, i64 hi) { return lo + (i64)(next() % (uint64_t)(hi - lo + 1)); }
  template <class T>
  void shuffle(std::vector<T>& v) {
    for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[next() % i]);
  }
};

// A value for a template's blank: text or a number
struct Val {
  string s;
  Val(string v) : s(std::move(v)) {}
  Val(const char* v) : s(v) {}
  Val(i64 v) : s(std::to_string(v)) {}
  Val(int v) : s(std::to_string(v)) {}
};
using Blanks = std::vector<std::pair<string, Val>>;

// A template with its blanks filled: $(name) -> the value
static string fill(string t, const Blanks& b) {
  for (const auto& [k, v] : b) {
    const string key = "$(" + k + ")";
    for (size_t at = 0; (at = t.find(key, at)) != string::npos; at += v.s.size()) t.replace(at, key.size(), v.s);
  }
  if (t.find("$(") != string::npos) throw std::logic_error("a blank not filled: " + t.substr(t.find("$("), 40));
  return t;
}

using Files = std::vector<std::pair<string, string>>;  // path, text

struct Check {
  string call;
  i64 want;
  bool number = false;  // a value the model had to work out
};

struct Task {
  string id, family, words, table;  // (table: an array whose values must be written as plain numbers)
  uint64_t seed = 0;
  int chain = 0;
  Files start, solution;
  std::vector<Check> checks;
};

struct Module {
  string noun, Noun, fn;  // (fn: the module's link of the chain, e.g. grade_parcel)
};

static string capital(string s) {
  s[0] = (char)(s[0] - 'a' + 'A');
  return s;
}

static string join(const std::vector<string>& v, const string& sep) {
  string s;
  for (size_t i = 0; i < v.size(); ++i) s += (i ? sep : "") + v[i];
  return s;
}

static std::vector<Module> pick_modules(Rng& r, int n) {
  std::vector<string> nouns = {"intake", "parcel", "ledger", "dock",  "quota", "freight",  "meter",   "tariff",
                               "relay",  "bundle", "sorter", "depot", "gauge", "manifest", "courier", "pallet"};
  std::vector<string> verbs = {"settle", "grade", "weigh", "book", "price", "route", "stage", "count", "clear", "rate"};
  r.shuffle(nouns);
  r.shuffle(verbs);
  std::vector<Module> m;
  for (int i = 0; i < n; ++i) m.push_back({nouns[i], capital(nouns[i]), verbs[i] + "_" + nouns[i]});
  return m;
}

// What else a file holds: ordinary helpers, so that the lines to change are not the only ones
struct Helper {
  string text;
  Check check;  // (the change leaves it as it is: damage done in passing shows in the hidden test)
};

static std::vector<Helper> helpers(Rng r, const Module& m) {
  const string &n = m.noun, &N = m.Noun;
  const i64 a = r.in(1, 9), b = r.in(11, 97), c = r.in(31, 61), d = r.in(9001, 99991), e = r.in(300, 480),
            f = r.in(800, 1000);
  std::vector<Helper> t = {
      {R"(struct $(N)Entry {
  int64_t id = 0;
  int64_t units = $(a);
  int64_t shelf = $(b);
  bool sealed = false;
};

// The units of all entries on one shelf.
inline int64_t $(n)_units_on(const std::vector<$(N)Entry>& entries, int64_t shelf) {
  int64_t sum = 0;
  for (const $(N)Entry& e : entries)
    if (e.shelf == shelf) sum += e.units;
  return sum;
}
)",
       {N + "Entry{}.units * 100 + " + n + "_units_on({{1, 2, 3, false}, {2, 5, 3, true}, {3, 9, 4, false}}, 3)",
        a * 100 + 7}},
      {R"(// A check number over the values, to spot a list that was changed.
inline int64_t $(n)_check(const std::vector<int64_t>& values) {
  int64_t h = $(b);
  for (int64_t v : values) h = (h * $(c) + v) % $(d);
  return h;
}
)",
       {n + "_check({1, 2})", ((b * c + 1) % d * c + 2) % d}},
      {R"(// The mean of the values, rounded down; 0 for an empty list.
inline int64_t $(n)_mean(const std::vector<int64_t>& values) {
  if (values.empty()) return 0;
  int64_t sum = 0;
  for (int64_t v : values) sum += v;
  return sum / (int64_t)values.size();
}
)",
       {n + "_mean({4, 8, 11}) * 10 + " + n + "_mean({})", 70}},
      {R"(// The place of the largest value, the first one when several are equal; -1 for an empty list.
inline int64_t $(n)_peak(const std::vector<int64_t>& values) {
  int64_t best = -1;
  for (size_t i = 0; i < values.size(); ++i)
    if (best < 0 || values[i] > values[(size_t)best]) best = (int64_t)i;
  return best;
}
)",
       {n + "_peak({3, 9, 9}) * 10 + " + n + "_peak({})", 9}},
      {R"(// The label printed on the sheet, such as "$(n)-0042".
inline std::string $(n)_label(int64_t id) {
  std::string s = std::to_string(id);
  while (s.size() < 4) s = "0" + s;
  return "$(n)-" + s;
}
)",
       {"(int64_t)" + n + "_label(42).size() * 1000 + (int64_t)" + n + "_label(12345).size() * 10 + (" + n +
            "_label(42).back() - '0')",
        ((i64)n.size() + 5) * 1000 + ((i64)n.size() + 6) * 10 + 2}},
      {R"(// The shift a minute of the day belongs to: 0, 1 or 2.
inline int64_t $(n)_shift(int64_t minute) {
  const int64_t m = minute % 1440;
  return m < $(e) ? 0 : m < $(f) ? 1 : 2;
}
)",
       {n + "_shift(" + std::to_string(e) + ") * 100 + " + n + "_shift(" + std::to_string(f) + ") * 10 + " + n +
            "_shift(1440)",
        120}},
      {R"(// Values above the bound are cut to it, negative ones become 0.
inline void $(n)_trim(std::vector<int64_t>& values, int64_t bound) {
  for (int64_t& v : values) {
    if (v < 0) v = 0;
    if (v > bound) v = bound;
  }
}
)",
       {"[] { std::vector<int64_t> v{-5, 3, 99}; " + n + "_trim(v, 10); return v[0] * 10000 + v[1] * 100 + v[2]; }()",
        310}},
      {R"(// How many whole crates the units fill.
inline int64_t $(n)_crates(int64_t units, int64_t per_crate) {
  if (per_crate <= 0 || units <= 0) return 0;
  return units / per_crate;
}
)",
       {n + "_crates(50, 8) * 100 + " + n + "_crates(50, 0) * 10 + " + n + "_crates(-50, 8)", 600}}};
  for (Helper& h : t)
    h.text = fill(h.text, {{"n", n}, {"N", N}, {"a", a}, {"b", b}, {"c", c}, {"d", d}, {"e", e}, {"f", f}});
  r.shuffle(t);
  t.resize(5);
  return t;
}

// One link of the chain as a file: helpers, its own code, more helpers. The last link has its code in a .cpp
struct Link {
  string about, next;  // (next: the noun of the module it calls, "" for the last)
  string own;          // constants and small functions, in the header in any case
  string decl, body;   // the link's functions (decl: only the last one's)
};

static void add_module(Files& f, std::vector<Check>& checks, const Module& m, Rng r, const Link& l) {
  const std::vector<Helper> help = helpers(r, m);
  for (const Helper& h : help) checks.push_back(h.check);
  string h = "// " + l.about + "\n#pragma once\n";
  if (!l.next.empty()) h += "#include \"" + l.next + ".h\"\n";
  h += "#include <cstdint>\n#include <string>\n#include <vector>\n";
  for (int i = 0; i < 3; ++i) h += "\n" + help[i].text;
  if (!l.own.empty()) h += "\n" + l.own;
  h += "\n" + (l.next.empty() ? l.decl : l.body);
  for (int i = 3; i < 5; ++i) h += "\n" + help[i].text;
  f.push_back({m.noun + ".h", h});
  if (l.next.empty()) f.push_back({m.noun + ".cpp", "// " + l.about + "\n#include \"" + m.noun + ".h\"\n\n" + l.body});
}

// Family "param": a new parameter goes down the whole chain, the last file uses it. Every link has its parameters in an
// order of its own, all of one type, so a swapped pair builds and gives a wrong result
static Task make_param(uint64_t seed, int n) {
  Rng r{seed * 1000003 + 17};
  Task t;
  const auto m = pick_modules(r, n);
  const std::vector<std::vector<string>> sets = {
      {"amount", "lane", "tier"}, {"load", "bay", "grade"}, {"volume", "zone", "rank"}};
  const std::vector<string> caps = {"ceiling", "burst_cap", "max_charge", "upper_bound"};
  const auto p = sets[(size_t)r.in(0, 2)];
  const string cap = caps[(size_t)r.in(0, 3)];
  struct Nums {
    std::vector<int> order;
    i64 a, b, c, sa, sb;
  };
  std::vector<Nums> k;
  for (int i = 0; i < n; ++i) {
    Nums x{{0, 1, 2}, r.in(2, 5), r.in(1, 9), r.in(3, 40), r.in(2, 7), r.in(1, 9)};
    r.shuffle(x.order);
    k.push_back(x);
  }
  const int twice = (int)r.in(0, n - 2), trial = (int)r.in(0, n - 2);
  // the arguments of link i in its own order; the new one directly after the set's first
  auto args = [&](int i, const std::vector<string>& v, const string& extra) {
    std::vector<string> o;
    for (int j : k[i].order) {
      o.push_back(v[j]);
      if (j == 0 && !extra.empty()) o.push_back(extra);
    }
    return join(o, ", ");
  };
  auto build = [&](bool done) {
    Files f;
    std::vector<Check> checks;
    Rng h{seed * 7919 + 5};
    const std::vector<string> typed = {"int64_t " + p[0], "int64_t " + p[1], "int64_t " + p[2]};
    for (int i = 0; i < n; ++i) {
      const bool last = i == n - 1;
      Blanks b = {{"fn", m[i].fn},
                  {"noun", m[i].noun},
                  {"sig", args(i, typed, done ? "int64_t " + cap : "")},
                  {"sib", args(i, typed, "")},
                  {"x", p[0]}, {"y", p[1]}, {"z", p[2]}, {"cap", cap},
                  {"a", k[i].a}, {"b", k[i].b}, {"c", k[i].c}, {"sa", k[i].sa}, {"sb", k[i].sb}};
      Link l;
      l.about = m[i].Noun + ": step " + std::to_string(i + 1) + " of " + std::to_string(n) + " of the charge.";
      if (last) {
        l.decl = fill("// The last step: the charge itself.\nint64_t $(fn)($(sig));\n"
                      "// The same for a closed batch.\nint64_t $(fn)s($(sib));\n", b);
        l.body = fill(string("int64_t $(fn)($(sig)) {\n  int64_t total = $(x) * $(a) + $(y) * $(b) + $(z) * $(c);\n") +
                          (done ? "  if ($(cap) > 0 && total > $(cap)) total = $(cap);\n" : "") +
                          "  return total;\n}\n\n"
                          "int64_t $(fn)s($(sib)) {\n  return $(x) * $(sa) - $(y) + $(z) * $(sb);\n}\n", b);
      } else {
        const string pass = !done ? "" : i == twice ? cap + " * 2" : cap;
        l.next = m[i + 1].noun;
        b.push_back({"callee", m[i + 1].fn});
        b.push_back({"hand", args(i + 1, {"base", p[1] + " + " + std::to_string(k[i].b), p[2]}, pass)});
        b.push_back({"usual", args(i + 1, {p[0], "1", "2"}, done ? "0" : "")});
        l.body = fill(R"(// Works out this step's part and hands the rest on.
inline int64_t $(fn)($(sig)) {
  const int64_t base = $(x) * $(a) + $(y);
  return $(callee)($(hand)) + $(c);
}

// The same for a closed batch: nothing is handed on.
inline int64_t $(fn)s($(sib)) {
  return $(x) * $(sa) - $(y) + $(z) * $(sb);
}
)", b);
        if (i == trial)
          l.body += fill("\n// A trial run with the usual settings.\ninline int64_t $(noun)_trial(int64_t $(x)) {\n"
                         "  return $(callee)($(usual));\n}\n", b);
      }
      add_module(f, checks, m[i], Rng{h.next()}, l);
    }
    if (done) t.checks = checks;
    return f;
  };
  t.start = build(false);
  t.solution = build(true);
  std::vector<string> fns;
  for (const Module& x : m) fns.push_back("`" + x.fn + "`");
  t.words = fill(R"(Add a new parameter `int64_t $(cap)` to these functions: $(fns).
- In every one of them it comes directly after `$(x)`, wherever `$(x)` stands.
- `$(leaf)` uses it: when `$(cap)` is above 0 and the total is above it, the function returns `$(cap)`
  instead. 0 means no limit.
- The others each pass it on unchanged to the next one, except `$(twice)`, which passes on twice its value.
- Any other code that calls one of these functions passes 0.
- Functions that are not in the list keep their parameters and their results.
)", {{"cap", cap}, {"fns", join(fns, ", ")}, {"x", p[0]}, {"leaf", m[n - 1].fn}, {"twice", m[twice].fn}});
  std::function<i64(int, i64, i64, i64, i64)> run = [&](int i, i64 x, i64 y, i64 z, i64 c) -> i64 {
    if (i < n - 1) return run(i + 1, x * k[i].a + y, y + k[i].b, z, i == twice ? c * 2 : c) + k[i].c;
    const i64 v = x * k[i].a + y * k[i].b + z * k[i].c;
    return c > 0 && v > c ? c : v;
  };
  for (int i = 0; i < n; ++i) {
    for (int c = 0; c < 5; ++c) {
      const i64 x = r.in(5, 90), y = r.in(1, 20), z = r.in(1, 12), full = run(i, x, y, z, 0);
      const i64 limit = c == 0 ? 0 : c == 1 ? full * 3 : r.in(3, 60);
      const std::vector<string> v = {std::to_string(x), std::to_string(y), std::to_string(z)};
      t.checks.push_back({m[i].fn + "(" + args(i, v, std::to_string(limit)) + ")", run(i, x, y, z, limit)});
      t.checks.push_back({m[i].fn + "s(" + args(i, v, "") + ")", x * k[i].sa - y + z * k[i].sb});
    }
  }
  t.checks.push_back({m[trial].noun + "_trial(37)", run(trial + 1, 37, 1, 2, 0)});
  return t;
}

// Family "const": a limit written in three files, each time in another form, beside numbers that only look like it
static Task make_const(uint64_t seed, int n) {
  Rng r{seed * 1000033 + 29};
  Task t;
  const auto m = pick_modules(r, n);
  const std::vector<string> things = {"row", "item", "slot", "label"};
  const string th = things[(size_t)r.in(0, 3)];
  const i64 old = 1024ll << r.in(0, 3), neu = old + 64 * (2 * r.in(3, 30) + 1), hot = old - 27;
  std::vector<int> place(n);
  for (int i = 0; i < n; ++i) place[i] = i;
  r.shuffle(place);  // ([0]: the limit itself, [1]: its blocks, [2]: the last valid one)
  std::vector<i64> mul, add;
  for (int i = 0; i < n; ++i) mul.push_back(r.in(2, 9)), add.push_back(r.in(1, 50));
  auto build = [&](bool done) {
    const i64 lim = done ? neu : old;
    Files f;
    std::vector<Check> checks;
    Rng h{seed * 7907 + 3};
    for (int i = 0; i < n; ++i) {
      Blanks b = {{"fn", m[i].fn}, {"noun", m[i].noun}, {"N", m[i].Noun}, {"t", th}, {"T", capital(th)}, {"lim", lim},
                  {"hot", hot}, {"blocks", lim / 64}, {"top", lim - 1}, {"page", old}, {"page1", old - 1},
                  {"mul", mul[i]}, {"add", add[i]}};
      Link l;
      string use;
      if (i == place[0]) {
        l.own = R"(// The most $(t)s one batch may hold, and the most a hot batch may hold.
constexpr int64_t kMax$(T)s = $(lim);
constexpr int64_t kMax$(T)sHot = $(hot);

inline int64_t clip_$(t)s(int64_t n) { return n > kMax$(T)s ? kMax$(T)s : n; }
inline int64_t clip_$(t)s_hot(int64_t n) { return n > kMax$(T)sHot ? kMax$(T)sHot : n; }
)";
        use = "clip_$(t)s(x)";
      } else if (i == place[1]) {
        l.own = R"(// Blocks of 64 $(t)s, enough for a full batch.
constexpr int64_t k$(N)Block = 64;
constexpr int64_t k$(N)Blocks = $(blocks);

inline int64_t $(noun)_blocks_left(int64_t used) { return k$(N)Blocks - used; }
)";
        use = "$(noun)_blocks_left(x / k$(N)Block)";
      } else if (i == place[2]) {
        l.own = R"(// Whether a batch can have this $(t), and whether a page has this byte.
inline bool $(t)_ok(int64_t $(t)) { return $(t) >= 0 && $(t) <= $(top); }
inline bool byte_ok(int64_t byte) { return byte >= 0 && byte <= $(page1); }
)";
        use = "($(t)_ok(x) ? $(mul) : 0)";
      } else {
        l.own = R"(// Bytes in one page of the sheet store.
constexpr int64_t k$(N)PageBytes = $(page);

inline int64_t $(noun)_pages(int64_t bytes) { return (bytes + k$(N)PageBytes - 1) / k$(N)PageBytes; }
)";
        use = "$(noun)_pages(x)";
      }
      l.own = fill(l.own, b);
      l.about = m[i].Noun + ": step " + std::to_string(i + 1) + " of " + std::to_string(n) + " of a batch.";
      b.push_back({"use", fill(use, b)});
      if (i == n - 1) {
        l.decl = fill("// The last step's share.\nint64_t $(fn)(int64_t x);\n", b);
        l.body = fill("int64_t $(fn)(int64_t x) {\n  return $(use) + $(add);\n}\n", b);
      } else {
        l.next = m[i + 1].noun;
        b.push_back({"callee", m[i + 1].fn});
        l.body = fill("// This step's share and the next ones'.\ninline int64_t $(fn)(int64_t x) {\n"
                      "  return $(use) + $(add) + $(callee)(x);\n}\n", b);
      }
      add_module(f, checks, m[i], Rng{h.next()}, l);
    }
    if (done) t.checks = checks;
    return f;
  };
  t.start = build(false);
  t.solution = build(true);
  t.words = fill(R"(Raise the batch limit from $(old) to $(neu) $(t)s.
- One batch may then hold up to $(neu) $(t)s. The $(t)s of a batch are counted from 0.
- There must still be exactly enough blocks for a full batch.
- The limit is written in three of these files, each time in another form. Change all three.
- Everything else keeps its value: the limit of a hot batch, the size of a block, the size of a page.
  Some of these look like the batch limit or have the same number.
- Names and parameters stay as they are.
)", {{"old", old}, {"neu", neu}, {"t", th}});
  auto run = [&](i64 x) {
    i64 s = 0;
    for (int i = 0; i < n; ++i)
      s += add[i] + (i == place[0]   ? std::min(x, neu)
                     : i == place[1] ? neu / 64 - x / 64
                     : i == place[2] ? (x <= neu - 1 ? mul[i] : 0)
                                     : (x + old - 1) / old);
    return s;
  };
  for (i64 x : {(i64)1, old - 1, old, old + 1, neu - 1, neu, neu + 1, neu * 2}) {
    const string v = "(" + std::to_string(x) + ")";
    t.checks.push_back({"clip_" + th + "s" + v, std::min(x, neu)});
    t.checks.push_back({"clip_" + th + "s_hot" + v, std::min(x, hot)});
    t.checks.push_back({th + "_ok" + v, x <= neu - 1});
    t.checks.push_back({"byte_ok" + v, x <= old - 1});
    t.checks.push_back({m[place[1]].noun + "_blocks_left(3)", neu / 64 - 3});
    t.checks.push_back({m[0].fn + v, run(x)});
  }
  return t;
}

// Family "table": ten values to work out and write down, read through a new function in every file
static Task make_table(uint64_t seed, int n) {
  Rng r{seed * 1000037 + 41};
  Task t;
  const auto m = pick_modules(r, n);
  constexpr int N = 10;
  const i64 a = r.in(2, 9), b = r.in(3, 40), c = r.in(1, 60), mod = r.in(97, 251), per = r.in(3, 19);
  std::vector<i64> v, base, bases;
  std::vector<string> text;
  for (i64 i = 0; i < N; ++i) {
    v.push_back((a * i * i + b * i + c) % mod);
    text.push_back(std::to_string(v.back()));
  }
  for (int i = 0; i < n; ++i) base.push_back(r.in(10, 99)), bases.push_back(r.in(100, 400));
  const Module &leaf = m[n - 1], &above = m[n - 2];
  t.table = "k" + leaf.Noun + "Steps";
  auto build = [&](bool done) {
    Files f;
    std::vector<Check> checks;
    Rng h{seed * 7901 + 7};
    for (int i = 0; i < n; ++i) {
      Blanks w = {{"fn", m[i].fn}, {"N", m[i].Noun}, {"table", t.table}, {"count", N}, {"values", join(text, ", ")},
                  {"per", per}, {"base", base[i]}, {"bases", bases[i]}};
      Link l;
      l.about = m[i].Noun + ": step " + std::to_string(i + 1) + " of " + std::to_string(n) + " of the cost sheet.";
      if (i == n - 1) {
        if (done) l.own = fill("constexpr int64_t $(table)[$(count)] = {$(values)};\n", w);
        l.decl = fill("// The cost of one step.\nint64_t $(fn)(int64_t step);\n", w);
        l.body = fill(done ? "int64_t $(fn)(int64_t step) {\n  if (step < 0 || step >= $(count)) return -1;\n"
                             "  return $(table)[step];\n}\n"
                           : "int64_t $(fn)(int64_t step) {\n  return step * $(per);\n}\n", w);
      } else {
        l.next = m[i + 1].noun;
        w.push_back({"callee", m[i + 1].fn});
        l.own = fill("// What this step adds to a single cost and to a whole sheet.\n"
                     "constexpr int64_t k$(N)Base = $(base);\n"
                     "constexpr int64_t k$(N)Bases = $(bases);\n", w);
        l.body = fill("// The cost of one step with everything below it.\n"
                      "inline int64_t $(fn)(int64_t step) { return $(callee)(step) + k$(N)Base; }\n", w);
        if (done)
          l.body += fill(i == n - 2 ? R"(
inline int64_t $(fn)_span(int64_t first, int64_t last) {
  int64_t sum = k$(N)Bases;
  for (int64_t s = first; s <= last; ++s) sum += $(callee)(s);
  return sum;
}
)" : R"(
inline int64_t $(fn)_span(int64_t first, int64_t last) {
  return $(callee)_span(first, last) + k$(N)Bases;
}
)", w);
      }
      add_module(f, checks, m[i], Rng{h.next()}, l);
    }
    if (done) t.checks = checks;
    return f;
  };
  t.start = build(false);
  t.solution = build(true);
  t.words = fill(R"(The cost of a step comes from a table from now on.
- In `$(noun).h` add `constexpr int64_t $(table)[$(count)]`. The value at place i, for i from 0 to $(top), is
  ($(a) * i * i + $(b) * i + $(c)) modulo $(mod). Work the values out and write them as plain numbers; the code must
  not compute them.
- `$(leaf)(step)` returns the table's value, and -1 for a step outside the table.
- In `$(above).h` add `int64_t $(fn)_span(int64_t first, int64_t last)`: the sum of `$(leaf)(step)` for every
  step from `first` to `last`, both included, plus `k$(N)Bases`.
)", {{"noun", leaf.noun}, {"table", t.table}, {"count", N}, {"top", N - 1}, {"a", a}, {"b", b}, {"c", c}, {"mod", mod},
     {"leaf", leaf.fn}, {"above", above.noun}, {"fn", above.fn}, {"N", above.Noun}});
  for (int i = n - 3; i >= 0; --i)
    t.words += fill("- In `$(noun).h` add `int64_t $(fn)_span(int64_t first, int64_t last)`: `$(callee)_span` with "
                    "the same arguments, plus `k$(N)Bases`.\n",
                    {{"noun", m[i].noun}, {"fn", m[i].fn}, {"callee", m[i + 1].fn}, {"N", m[i].Noun}});
  t.words += "- The other functions keep their names and parameters.\n";
  for (int i = 0; i < N; ++i) t.checks.push_back({t.table + "[" + std::to_string(i) + "]", v[i], true});
  auto one = [&](i64 s) { return s < 0 || s >= N ? (i64)-1 : v[(size_t)s]; };
  for (i64 s : {(i64)-1, (i64)0, (i64)4, (i64)9, (i64)10}) {
    i64 sum = one(s);
    t.checks.push_back({leaf.fn + "(" + std::to_string(s) + ")", sum});
    for (int i = 0; i < n - 1; ++i) sum += base[i];
    t.checks.push_back({m[0].fn + "(" + std::to_string(s) + ")", sum});
  }
  for (const auto& [x, y] : std::vector<std::pair<i64, i64>>{{0, 9}, {3, 3}, {2, 7}, {5, 4}}) {
    i64 sum = 0;
    for (i64 s = x; s <= y; ++s) sum += one(s);
    for (int i = n - 2; i >= 0; --i) {
      sum += bases[i];
      t.checks.push_back({m[i].fn + "_span(" + std::to_string(x) + ", " + std::to_string(y) + ")", sum});
    }
  }
  return t;
}

// The hidden test: the first wrong result is printed; the word given on the command line only after the last check
static string test_source(const Task& t) {
  string s = "// The hidden test of " + t.id + "\n#include <cstdint>\n#include <cstdio>\n";
  for (const auto& [p, text] : t.start)
    if (fs::path(p).extension() == ".h") s += "#include \"" + p + "\"\n";
  s += R"(
static int bad = 0;
static void check(const char* kind, const char* what, int64_t got, int64_t want) {
  if (got != want && !bad++) printf("%s: %s gives %lld, expected %lld\n", kind, what, (long long)got, (long long)want);
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
)";
  for (const Check& c : t.checks)
    s += fill("  check(\"$(kind)\", \"$(call)\", $(call), $(want));\n",
              {{"kind", c.number ? "number" : "wrong"}, {"call", c.call}, {"want", c.want}});
  return s + "  if (!bad) printf(\"%s\\n\", argv[1]);\n  return bad ? 1 : 0;\n}\n";
}

static string slurp(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p.string());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static void write_file(const fs::path& p, const string& s) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary);
  f.write(s.data(), (std::streamsize)s.size());
  if (!f) throw std::runtime_error("cannot write " + p.string());
}

static string prompt_of(const Task& t) {
  string s = "Here is a small C++20 project. Make the change described below.\n\n# The files\n";
  Files f = t.start;
  Rng r{t.seed * 31 + 7};
  r.shuffle(f);  // (the files' order does not give the chain's away)
  for (const auto& [p, text] : f) s += "\n`" + p + "`:\n```cpp\n" + text + "```\n";
  return s + "\n# The change\n\n" + t.words + R"(
# How to answer

Make every edit with the tools, all of them in this one reply: you get no second turn, and nothing is built or tested
for you. `old_text` must be in the file exactly once, character by character. Edits are applied in the order you give
them.
)";
}

static void write_task(const fs::path& out, const Task& t) {
  const fs::path d = out / t.id;
  for (const auto& [p, s] : t.start) write_file(d / "start" / p, s);
  for (const auto& [p, s] : t.solution) write_file(d / "solution" / p, s);
  write_file(d / "hidden" / "test_main.cpp", test_source(t));
  Json j = Json::object(), touched = Json::array();
  for (size_t i = 0; i < t.start.size(); ++i)
    if (t.start[i].second != t.solution[i].second) touched.push(t.start[i].first);
  j.set("id", t.id);
  j.set("family", t.family);
  j.set("seed", (i64)t.seed);
  j.set("chain", t.chain);
  j.set("touched", touched);
  j.set("table", t.table);
  j.set("prompt", prompt_of(t));
  write_file(d / "task.json", j.dump(true) + "\n");
}

// A path the model gave: a plain relative one inside the task's folder, no drive, no ".."
static bool inside(const string& p) {
  if (p.empty() || p.size() > 200 || p[0] == '/' || p.find_first_of("\\:") != string::npos) return false;
  for (unsigned char c : p)
    if (c < 32) return false;
  std::stringstream ss(p);
  string part;
  while (std::getline(ss, part, '/'))
    if (part.empty() || part == "." || part == "..") return false;
  return true;
}

// The same piece of 100 or more characters five times in a row
static bool repeats(const string& s) {
  for (size_t len = 100; len * 5 <= s.size(); ++len) {
    size_t run = 0;
    for (size_t i = len; i < s.size(); ++i) {
      run = s[i] == s[i - len] ? run + 1 : 0;
      if (run >= len * 4) return true;
    }
  }
  return false;
}

// The code without its comments
static string no_comments(const string& s) {
  string out;
  for (size_t i = 0; i < s.size();) {
    if (s.compare(i, 2, "//") == 0) {
      i = std::min(s.find('\n', i), s.size());
    } else if (s.compare(i, 2, "/*") == 0) {
      const size_t end = s.find("*/", i + 2);
      i = end == string::npos ? s.size() : end + 2;
      out += ' ';
    } else {
      out += s[i++];
    }
  }
  return out;
}

// Whether the table's values are written as plain numbers (a comment that names the table is not its definition)
static bool plain_table(const std::map<string, string>& files, const string& name) {
  for (const auto& [p, whole] : files) {
    const string text = no_comments(whole);
    for (size_t at = text.find(name); at != string::npos; at = text.find(name, at + 1)) {
      const size_t open = text.find_first_of("{;", at), close = text.find('}', at);
      if (open == string::npos || text[open] != '{' || close == string::npos) continue;
      const string values = text.substr(open + 1, close - open - 1);
      return values.find_first_not_of("0123456789, \t\r\n") == string::npos &&
             values.find_first_of("0123456789") != string::npos;
    }
  }
  return false;
}

// One edit on the files: "" when it was done, else why not
static string edit(std::map<string, string>& files, const string& tool, const string& raw) {
  Json g;
  if (!Json::try_parse(raw, g)) return "arguments that are no JSON";
  const string path = g["path"].str();
  if (!inside(path)) return "not a path of the project: " + path.substr(0, 80);
  const auto f = files.find(path);
  if (tool == "new_file") {
    if (f != files.end()) return "new_file on a file that exists: " + path;
    files[path] = g["text"].str();
    return "";
  }
  if (tool != "replace_text") return "no such tool: " + tool.substr(0, 80);
  if (f == files.end()) return "no such file: " + path;
  const string from = g["old_text"].str();
  const size_t at = from.empty() ? string::npos : f->second.find(from);
  if (at == string::npos) return "old_text not found in " + path;
  if (f->second.find(from, at + 1) != string::npos) return "old_text found twice in " + path;
  f->second.replace(at, from.size(), g["new_text"].str());
  return "";
}

// Puts an answer's edits into a fresh copy of the task and prints the first thing wrong with them, or "ok"
static int apply(const fs::path& answer, const fs::path& task, const fs::path& out) {
  const Json a = Json::parse(slurp(answer)), t = Json::parse(slurp(task / "task.json"));
  std::map<string, string> files;
  for (const auto& e : fs::recursive_directory_iterator(task / "start"))
    if (e.is_regular_file()) files[fs::relative(e.path(), task / "start").generic_string()] = slurp(e.path());
  const std::map<string, string> start = files;
  string verdict, last_call;
  int same = 0, edits = 0;
  auto first = [&](const string& v) {
    if (verdict.empty()) verdict = v;
  };
  if (a["turns"].size() == 0) throw std::runtime_error("no answer in " + answer.string());
  for (const Json& turn : a["turns"].items()) {
    const Json& choice = turn["choices"][0];
    if (repeats(choice["message"]["content"].str())) first("loop: the same text five times in a row");
    for (const Json& call : choice["message"]["tool_calls"].items()) {
      const string name = call["function"]["name"].str(), raw = call["function"]["arguments"].str();
      same = name + raw == last_call ? same + 1 : 1;
      last_call = name + raw;
      if (repeats(raw)) first("loop: the same text five times in a row");
      const string why = edit(files, name, raw);
      if (same == 3) first("loop: the same call three times in a row");
      if (why.empty()) ++edits;
      else first("edit: " + why);
    }
    if (choice["finish_reason"].str() == "length") first("limit: the token limit");
  }
  string left;
  for (const Json& p : t["touched"].items())
    if (files.at(p.str()) == start.at(p.str())) left += " " + p.str();
  if (!left.empty()) first("early: " + std::to_string(edits) + " edits, untouched:" + left);
  const string table = t["table"].str();
  if (!table.empty() && left.empty() && !plain_table(files, table)) first("table: " + table + " is not plain numbers");
  if (fs::exists(out)) throw std::runtime_error(out.string() + " exists already");  // (nothing is deleted here)
  for (const auto& [p, s] : files) write_file(out / p, s);
  printf("%s\n", verdict.empty() ? "ok" : verdict.c_str());
  return 0;
}

static int usage() {
  zlog::eprintf("usage: task_gen --out DIR [--seeds 1-20] [--chain 4] [--family param|const|table]\n"
                "       task_gen --apply ANSWER.json TASK_DIR OUT_DIR\n");
  return 1;
}

int main(int argc, char** argv) {
  try {
    if (argc == 5 && string(argv[1]) == "--apply") return apply(argv[2], argv[3], argv[4]);
    string out, family;
    i64 lo = 1, hi = 20;
    int chain = 4;
    for (int i = 1; i < argc; i += 2) {
      if (i + 1 >= argc) return usage();
      const string a = argv[i], v = argv[i + 1];
      if (a == "--out") out = v;
      else if (a == "--family") family = v;
      else if (a == "--chain") chain = std::stoi(v);
      else if (a == "--seeds") {
        const size_t d = v.find('-');
        lo = std::stoll(v.substr(0, d));
        hi = d == string::npos ? lo : std::stoll(v.substr(d + 1));
      } else return usage();
    }
    const std::vector<std::pair<string, Task (*)(uint64_t, int)>> all = {
        {"param", make_param}, {"const", make_const}, {"table", make_table}};
    if (out.empty() || chain < 3 || chain > 6 || lo < 1 || hi < lo || hi - lo > 9999) return usage();
    int n = 0;
    for (const auto& [name, make] : all) {
      if (!family.empty() && family != name) continue;
      for (i64 s = lo; s <= hi; ++s, ++n) {
        Task t = make((uint64_t)s, chain);
        char id[64];
        snprintf(id, sizeof id, "%s-c%d-%04lld", name.c_str(), chain, (long long)s);
        t.id = id, t.family = name, t.seed = (uint64_t)s, t.chain = chain;
        write_task(out, t);
      }
    }
    if (!n) return usage();
    printf("%d tasks in %s\n", n, out.c_str());
    return 0;
  } catch (const std::exception& e) {
    zlog::eprintf("task_gen: %s\n", e.what());
    return 1;
  }
}
