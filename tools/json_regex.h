// JSON Schema "pattern" for the constrained output (tools/json_constraint.h, #144): the regex compiled once into an
// NFA over code points, then run as a string is written, so the sampler can tell whether the text so far can still
// match and whether the string may end here. No backtracking: a set of states moves one code point at a time.
//
// The subset (as llama.cpp's json-schema-to-grammar's): literals and escapes, ., character classes and ranges
// (negated too), \d \w \s and their capitals, groups (capturing, (?:...) and (?<name>...)), |, ?, *, +, {m}, {m,n},
// {m,}, lazy quantifiers (the same strings), ^ and $ at a top-level branch's start and end (^a|b$: starts with a, or
// ends with b). JSON Schema's meaning: a branch without ^ may start anywhere, without $ it may end anywhere (llama.cpp
// needs both anchors and accepts any string without them). Lookarounds, backreferences, \b / \B, \p{...}, ^ / $
// elsewhere, a quantifier on a quantifier, groups nested more than 64 deep and patterns over 4,096 bytes cannot be
// enforced this way: compile refuses them with a message.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace jre {

struct Range {
  uint32_t lo, hi;
};
using Ranges = std::vector<Range>;
constexpr uint32_t kMaxCp = 0x10FFFF;

inline Ranges normalize(Ranges r) {
  std::sort(r.begin(), r.end(), [](const Range& a, const Range& b) { return a.lo < b.lo; });
  Ranges o;
  for (const Range& x : r) {
    if (x.lo > x.hi) continue;
    if (!o.empty() && x.lo <= o.back().hi + 1) o.back().hi = std::max(o.back().hi, x.hi);
    else o.push_back(x);
  }
  return o;
}
inline Ranges complement(const Ranges& r0) {
  const Ranges r = normalize(r0);
  Ranges o;
  uint32_t next = 0;
  for (const Range& x : r) {
    if (x.lo > next) o.push_back({next, x.lo - 1});
    next = x.hi + 1;
  }
  if (next <= kMaxCp) o.push_back({next, kMaxCp});
  return o;
}
inline bool intersects(const Ranges& r, uint32_t lo, uint32_t hi) {
  for (const Range& x : r)
    if (x.lo <= hi && lo <= x.hi) return true;
  return false;
}
inline bool contains(const Ranges& r, uint32_t c) { return intersects(r, c, c); }

// An NFA: each state has epsilon edges and at most one edge on a set of code points
struct Nfa {
  struct State {
    std::vector<int> eps;
    Ranges cls;
    int to = -1;
  };
  std::vector<State> st;
  int start = 0, accept = 0;
  std::vector<int> dist;  // code points from each state to the accept state at the fewest (kInf: none)
  static constexpr int kInf = 1 << 29;

  // the epsilon closure of `set` (sorted, unique); states that cannot reach the accept state are left out
  void close(std::vector<int>& set) const {
    std::vector<char> in(st.size(), 0);
    std::vector<int> stack(set), seen(set), out;
    for (int s : set) in[s] = 1;
    while (!stack.empty()) {
      const int s = stack.back();
      stack.pop_back();
      for (int t : st[s].eps)
        if (!in[t]) { in[t] = 1; stack.push_back(t); seen.push_back(t); }
    }
    for (int s : seen)
      if (dist[s] < kInf) out.push_back(s);
    std::sort(out.begin(), out.end());
    set.swap(out);
  }
  std::vector<int> begin() const {
    std::vector<int> s{start};
    close(s);
    return s;
  }
  // the states after code point c
  std::vector<int> step(const std::vector<int>& set, uint32_t c) const {
    std::vector<int> o;
    for (int s : set)
      if (st[s].to >= 0 && contains(st[s].cls, c)) o.push_back(st[s].to);
    std::sort(o.begin(), o.end());
    o.erase(std::unique(o.begin(), o.end()), o.end());
    close(o);
    return o;
  }
  bool accepts(const std::vector<int>& set) const { return std::binary_search(set.begin(), set.end(), accept); }
  // code points still needed at the fewest to match (kInf: none can)
  int need(const std::vector<int>& set) const {
    int m = kInf;
    for (int s : set) m = std::min(m, dist[s]);
    return m;
  }
  // whether a code point in one of `cps` can come next and leave a match within `budget` more code points after it
  bool can_take(const std::vector<int>& set, const Ranges& cps, int64_t budget) const {
    for (int s : set) {
      if (st[s].to < 0 || dist[st[s].to] > budget) continue;
      for (const Range& r : cps)
        if (intersects(st[s].cls, r.lo, r.hi)) return true;
    }
    return false;
  }
};

class Compiler {
 public:
  // pattern (UTF-8) -> nfa; the error, or "" when it compiled
  static std::string compile(const std::string& pattern, Nfa& nfa) {
    // (a client's pattern, compiled on the request thread: its length and group depth are capped, so neither the
    //  parser's recursion nor the tree's destruction can run out of stack; 2,000 nested groups did, review of #144)
    if (pattern.size() > kMaxBytes) return "the pattern is longer than 4,096 bytes";
    Compiler c;
    if (!c.decode(pattern)) return "the pattern is not valid UTF-8";
    try {
      c.end_ = c.p_.size();
      c.i_ = 0;
      std::unique_ptr<Node> body = c.alt();
      if (c.i_ != c.end_) c.fail(c.p_[c.i_] == ')' ? "unbalanced )" : "unexpected character");
      // ^ and $ anchor the top-level branch they open or close: ^a|b$ is "starts with a" or "ends with b". A branch
      // without one may match anywhere (JSON Schema's meaning): .* is put on that side
      std::vector<std::unique_ptr<Node>> branches;
      if (body->kind == Node::Alt) branches = std::move(body->kids);
      else branches.push_back(std::move(body));
      auto top = std::make_unique<Node>();
      top->kind = Node::Alt;
      for (std::unique_ptr<Node>& br : branches) {
        // (alt() makes every branch a Cat)
        bool a0 = false, a1 = false;
        if (!br->kids.empty() && br->kids.front()->kind == Node::Bol) { a0 = true; br->kids.erase(br->kids.begin()); }
        if (!br->kids.empty() && br->kids.back()->kind == Node::Eol) { a1 = true; br->kids.pop_back(); }
        if (has_anchor(*br)) c.fail("^ or $ inside the pattern cannot be enforced (only at the start or end of a top-level branch)");
        std::unique_ptr<Node> b = Node::cat();
        if (!a0) b->kids.push_back(Node::rep(Node::lit(Ranges{{0, kMaxCp}}), 0, -1));
        b->kids.push_back(std::move(br));
        if (!a1) b->kids.push_back(Node::rep(Node::lit(Ranges{{0, kMaxCp}}), 0, -1));
        top->kids.push_back(std::move(b));
      }
      nfa = Nfa();
      const auto f = c.build(*top, nfa);
      nfa.start = f.first;
      nfa.accept = f.second;
      if (nfa.st.size() > kMaxStates) c.fail("too large (more than 20,000 states)");
      distances(nfa);
      if (nfa.dist[nfa.start] >= Nfa::kInf) c.fail("it can match no string");
    } catch (const Err& x) {
      return x.msg;
    }
    return std::string();
  }

 private:
  static constexpr size_t kMaxStates = 20000, kMaxBytes = 4096;
  static constexpr int kMaxDepth = 64;  // (nested groups)
  struct Err {
    std::string msg;
  };
  struct Node {
    enum Kind { Lit, Cat, Alt, Rep, Bol, Eol } kind;  // (Bol / Eol: ^ / $, taken off a top-level branch's ends)
    Ranges cls;
    std::vector<std::unique_ptr<Node>> kids;
    int mn = 0, mx = 0;  // (Rep; mx -1: no limit)
    static std::unique_ptr<Node> lit(Ranges r) {
      auto n = std::make_unique<Node>();
      n->kind = Lit;
      n->cls = normalize(std::move(r));
      return n;
    }
    static std::unique_ptr<Node> cat() {
      auto n = std::make_unique<Node>();
      n->kind = Cat;
      return n;
    }
    static std::unique_ptr<Node> rep(std::unique_ptr<Node> k, int mn, int mx) {
      auto n = std::make_unique<Node>();
      n->kind = Rep;
      n->mn = mn;
      n->mx = mx;
      n->kids.push_back(std::move(k));
      return n;
    }
  };
  std::vector<uint32_t> p_;
  size_t i_ = 0, end_ = 0;
  int depth_ = 0;  // (groups open)
  // an anchor left in a branch after its ends were taken (the tree is at most kMaxDepth groups deep)
  static bool has_anchor(const Node& x) {
    if (x.kind == Node::Bol || x.kind == Node::Eol) return true;
    for (const auto& k : x.kids)
      if (has_anchor(*k)) return true;
    return false;
  }

  [[noreturn]] void fail(const std::string& m) const { throw Err{m + " at position " + std::to_string(i_)}; }
  bool decode(const std::string& s) {
    for (size_t k = 0; k < s.size();) {
      const unsigned char c = (unsigned char)s[k];
      const int n = c < 0x80 ? 0 : c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : -1;
      if (n < 0) return false;
      uint32_t cp = n == 0 ? c : c & (0x3F >> n);
      for (int j = 1; j <= n; ++j) {
        if (k + j >= s.size() || ((unsigned char)s[k + j] & 0xC0) != 0x80) return false;
        cp = (cp << 6) | ((unsigned char)s[k + j] & 0x3F);
      }
      p_.push_back(cp);
      k += n + 1;
    }
    return true;
  }
  bool more() const { return i_ < end_; }
  uint32_t peek() const { return p_[i_]; }

  std::unique_ptr<Node> alt() {
    std::unique_ptr<Node> first = cat();
    if (!more() || peek() != '|') return first;
    auto n = std::make_unique<Node>();
    n->kind = Node::Alt;
    n->kids.push_back(std::move(first));
    while (more() && peek() == '|') {
      ++i_;
      n->kids.push_back(cat());
    }
    return n;
  }
  std::unique_ptr<Node> cat() {
    std::unique_ptr<Node> n = Node::cat();
    while (more() && peek() != '|' && peek() != ')') n->kids.push_back(repeat());
    return n;
  }
  // a count in {m,n}: digits from i_ (-1 when none)
  long number() {
    long v = -1;
    while (more() && peek() >= '0' && peek() <= '9') {
      v = (v < 0 ? 0 : v) * 10 + (peek() - '0');
      if (v > 100000) fail("a repeat count too large");
      ++i_;
    }
    return v;
  }
  std::unique_ptr<Node> repeat() {
    std::unique_ptr<Node> a = atom();
    while (more()) {
      const uint32_t c = peek();
      int mn, mx;
      if (c == '*') { mn = 0; mx = -1; ++i_; }
      else if (c == '+') { mn = 1; mx = -1; ++i_; }
      else if (c == '?') { mn = 0; mx = 1; ++i_; }
      else if (c == '{') {
        const size_t at = i_;
        ++i_;
        const long m = number();
        long n = m;
        bool ok = m >= 0;
        if (ok && more() && peek() == ',') {
          ++i_;
          n = number();  // (-1: no limit)
        }
        ok = ok && more() && peek() == '}';
        if (!ok) { i_ = at; break; }  // (not a quantifier: '{' is a literal, as ECMAScript reads it)
        ++i_;
        if (n >= 0 && n < m) fail("a repeat {m,n} with n < m");
        if (m > 1000 || n > 1000) fail("a repeat count above 1000");
        mn = (int)m;
        mx = (int)n;
      } else {
        break;
      }
      if (more() && peek() == '?') ++i_;  // (lazy: the same strings)
      if ((a->kind == Node::Lit && a->cls.empty()) || a->kind == Node::Bol || a->kind == Node::Eol)
        fail("a quantifier with nothing to repeat");
      a = Node::rep(std::move(a), mn, mx);
      // (one quantifier an atom, as ECMAScript: a** is an error there, and each one stacked was a level of the tree)
      if (more() && (peek() == '*' || peek() == '+' || peek() == '?')) fail("a quantifier after a quantifier");
      break;
    }
    return a;
  }
  // \d \w \s and their complements
  static Ranges digit() { return {{'0', '9'}}; }
  static Ranges word() { return {{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}}; }
  static Ranges space() {
    return {{'\t', '\r'}, {' ', ' '}, {0xA0, 0xA0}, {0x1680, 0x1680}, {0x2000, 0x200A}, {0x2028, 0x2029},
            {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000}, {0xFEFF, 0xFEFF}};
  }
  uint32_t hex(int n) {
    uint32_t v = 0;
    for (int k = 0; k < n; ++k) {
      if (!more()) fail("a short hex escape");
      const uint32_t c = peek();
      int d = c >= '0' && c <= '9' ? (int)(c - '0') : c >= 'a' && c <= 'f' ? (int)(c - 'a' + 10)
            : c >= 'A' && c <= 'F' ? (int)(c - 'A' + 10) : -1;
      if (d < 0) fail("a bad hex escape");
      v = v * 16 + d;
      ++i_;
    }
    return v;
  }
  // an escape after its backslash: its code points (in_class: \b is a backspace there)
  Ranges escape(bool in_class) {
    if (!more()) fail("a backslash at the end");
    const uint32_t c = peek();
    ++i_;
    switch (c) {
      case 'd': return digit();
      case 'D': return complement(digit());
      case 'w': return word();
      case 'W': return complement(word());
      case 's': return space();
      case 'S': return complement(space());
      case 't': return {{'\t', '\t'}};
      case 'n': return {{'\n', '\n'}};
      case 'r': return {{'\r', '\r'}};
      case 'v': return {{'\v', '\v'}};
      case 'f': return {{'\f', '\f'}};
      case '0':
        if (more() && peek() >= '0' && peek() <= '9') fail("a backreference or octal escape cannot be enforced");
        return {{0, 0}};
      case 'x': { const uint32_t v = hex(2); return {{v, v}}; }
      case 'u': {
        uint32_t v = hex(4);
        if (v >= 0xD800 && v <= 0xDBFF && i_ + 1 < end_ && p_[i_] == '\\' && p_[i_ + 1] == 'u') {
          const size_t at = i_;
          i_ += 2;
          const uint32_t lo = hex(4);
          if (lo >= 0xDC00 && lo <= 0xDFFF) v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
          else i_ = at;
        }
        return {{v, v}};
      }
      case 'b':
        if (in_class) return {{'\b', '\b'}};
        fail("a word boundary (\\b) cannot be enforced");
      case 'B': fail("a word boundary (\\B) cannot be enforced");
      case 'p': case 'P': fail("Unicode property escapes (\\p) are not supported");
      case 'k': fail("a named backreference cannot be enforced");
      case 'c': fail("control escapes (\\c) are not supported");
      default:
        if (c >= '1' && c <= '9') fail("a backreference cannot be enforced");
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) fail(std::string("an unknown escape \\") + (char)c);
        return {{c, c}};  // (\. \\ \/ \- \[ and the like: the character itself)
    }
  }
  Ranges cls() {  // after '['
    bool neg = false;
    if (more() && peek() == '^') { neg = true; ++i_; }
    Ranges r;
    bool first = true;
    while (true) {
      if (!more()) fail("an unclosed [");
      uint32_t c = peek();
      if (c == ']' && !first) { ++i_; break; }
      first = false;
      ++i_;
      Ranges a;
      if (c == '\\') a = escape(true);
      else a = {{c, c}};
      // a range a-b (only between single characters; "-" at either end is a literal)
      if (a.size() == 1 && a[0].lo == a[0].hi && i_ + 1 < end_ && peek() == '-' && p_[i_ + 1] != ']') {
        ++i_;
        uint32_t d = peek();
        ++i_;
        Ranges b;
        if (d == '\\') b = escape(true);
        else b = {{d, d}};
        if (b.size() != 1 || b[0].lo != b[0].hi) fail("a range to a class escape");
        if (b[0].lo < a[0].lo) fail("a range out of order");
        r.push_back({a[0].lo, b[0].lo});
        continue;
      }
      r.insert(r.end(), a.begin(), a.end());
    }
    r = normalize(r);
    return neg ? complement(r) : r;
  }
  std::unique_ptr<Node> atom() {
    const uint32_t c = peek();
    ++i_;
    if (c == '(') {
      if (more() && peek() == '?') {
        ++i_;
        if (more() && peek() == ':') {
          ++i_;
        } else if (more() && peek() == '<' && i_ + 1 < end_ && p_[i_ + 1] != '=' && p_[i_ + 1] != '!') {
          while (more() && peek() != '>') ++i_;  // (a named group: its name skipped)
          if (!more()) fail("an unclosed group name");
          ++i_;
        } else {
          fail("lookarounds and other (? groups cannot be enforced");
        }
      }
      if (++depth_ > kMaxDepth) fail("groups nested more than 64 deep");
      std::unique_ptr<Node> n = alt();
      if (!more() || peek() != ')') fail("an unclosed (");
      ++i_;
      --depth_;
      return n;
    }
    if (c == '[') return Node::lit(cls());
    if (c == '.') return Node::lit(complement(Ranges{{'\n', '\n'}, {'\r', '\r'}, {0x2028, 0x2029}}));
    if (c == '\\') return Node::lit(escape(false));
    if (c == '^' || c == '$') {  // (kept where they are: compile() takes them at a top-level branch's ends only)
      auto n = std::make_unique<Node>();
      n->kind = c == '^' ? Node::Bol : Node::Eol;
      return n;
    }
    if (c == '*' || c == '+' || c == '?') { --i_; fail("a quantifier with nothing to repeat"); }
    if (c == ')') { --i_; fail("unbalanced )"); }
    return Node::lit({{c, c}});
  }

  int add(Nfa& n) {
    n.st.emplace_back();
    if (n.st.size() > kMaxStates) fail("too large (more than 20,000 states)");
    return (int)n.st.size() - 1;
  }
  std::pair<int, int> build(const Node& x, Nfa& n) {
    switch (x.kind) {
      case Node::Lit: {
        const int s = add(n), e = add(n);
        n.st[s].cls = x.cls;
        n.st[s].to = e;
        return {s, e};
      }
      case Node::Cat: {
        const int s = add(n);
        int cur = s;
        for (const auto& k : x.kids) {
          const auto f = build(*k, n);
          n.st[cur].eps.push_back(f.first);
          cur = f.second;
        }
        return {s, cur};
      }
      case Node::Alt: {
        const int s = add(n), e = add(n);
        for (const auto& k : x.kids) {
          const auto f = build(*k, n);
          n.st[s].eps.push_back(f.first);
          n.st[f.second].eps.push_back(e);
        }
        return {s, e};
      }
      case Node::Rep: {
        const int s = add(n);
        int cur = s;
        for (int k = 0; k < x.mn; ++k) {
          const auto f = build(*x.kids[0], n);
          n.st[cur].eps.push_back(f.first);
          cur = f.second;
        }
        const int e = add(n);
        if (x.mx < 0) {
          const auto f = build(*x.kids[0], n);
          n.st[cur].eps.push_back(f.first);
          n.st[cur].eps.push_back(e);
          n.st[f.second].eps.push_back(f.first);
          n.st[f.second].eps.push_back(e);
        } else {
          for (int k = x.mn; k < x.mx; ++k) {
            const auto f = build(*x.kids[0], n);
            n.st[cur].eps.push_back(f.first);
            n.st[cur].eps.push_back(e);
            cur = f.second;
          }
          n.st[cur].eps.push_back(e);
        }
        return {s, e};
      }
      case Node::Bol:
      case Node::Eol:
        fail("^ or $ inside the pattern cannot be enforced");  // (compile() takes or refuses them first)
    }
    return {0, 0};
  }
  // dist: the fewest code points from each state to the accept state (0-1 BFS on the reversed edges)
  static void distances(Nfa& n) {
    const size_t N = n.st.size();
    std::vector<std::vector<std::pair<int, int>>> rev(N);  // (from, cost)
    for (size_t s = 0; s < N; ++s) {
      for (int t : n.st[s].eps) rev[t].push_back({(int)s, 0});
      if (n.st[s].to >= 0 && !n.st[s].cls.empty()) rev[n.st[s].to].push_back({(int)s, 1});
    }
    n.dist.assign(N, Nfa::kInf);
    std::deque<int> dq;
    n.dist[n.accept] = 0;
    dq.push_back(n.accept);
    while (!dq.empty()) {
      const int u = dq.front();
      dq.pop_front();
      for (const auto& [v, c] : rev[u]) {
        if (n.dist[u] + c < n.dist[v]) {
          n.dist[v] = n.dist[u] + c;
          if (c == 0) dq.push_front(v);
          else dq.push_back(v);
        }
      }
    }
  }
};

}  // namespace jre
