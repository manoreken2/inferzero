// Constrained tool calls: while the model writes a tool call, only tokens that keep the call well formed and fitting
// the tool's parameter schema are drawn. A long call can no longer lose a required argument (Pi's edit without its
// path), nest an argument in the wrong place, write code as a key, or end before its arguments are closed. What the
// arguments say is still the model's choice: only the tokens that would break the call's form are left out, so a call
// that was already well formed is sampled exactly as without the constraint.
//
// Gemma 4: after <|tool_call>: call:NAME{key:value,...}<tool_call|>; keys are bare words, strings are delimited by
// <|"|>, other values are numbers, true / false / null, [...] and {...}. Schema subset as jcon (type, properties,
// required, additionalProperties, items, minItems / maxItems, enum, const, anyOf / oneOf, $ref, {} = any value).
// Qwen 3.x: after <tool_call>: <function=NAME> then <parameter=KEY> VALUE </parameter> blocks, </function>
// </tool_call>; a string value is the raw text, other types are JSON (checked with jcon against the schema).
#pragma once
#include "../src/json.h"
#include "json_constraint.h"
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace tcon {

using jcon::Res;
using jcon::FAIL;
using jcon::PARTIAL;
using jcon::DONE;
using jcon::has_type;
using jcon::integer_only;
using jcon::literal;

// A tool-call format: its open / close markers and the check of a call's text (the text after the open marker).
class ToolCon {
 public:
  virtual ~ToolCon() = default;
  virtual const char* open() const = 0;
  virtual const char* close() const = 0;
  // a control token's text allowed inside a call (the call syntax uses some, e.g. Gemma's <|"|>)
  virtual bool special_ok(const std::string& piece) const { return piece == close(); }
  // FAIL, PARTIAL (it can still become a valid call) or DONE (the call is complete, the close marker included)
  virtual Res check(const std::string& s) const = 0;
  // The call so far: until the next set_prefix every check is of a text that starts with it (one sampling step's
  // candidates are the call plus one token each). A format that can resume keeps what it parsed of the call, so
  // that a check costs the part being written and not the whole call; no verdict changes.
  virtual void set_prefix(const std::string& /*call*/) {}
  bool empty() const { return tools_.empty(); }

  // The text after the last open marker when that call is still open, else npos.
  size_t open_call(const std::string& text) const {
    const size_t o = text.rfind(open());
    if (o == std::string::npos || text.find(close(), o) != std::string::npos) return std::string::npos;
    return o + strlen(open());
  }

 protected:
  // tools: the request's "tools" (OpenAI form: [{type: function, function: {name, parameters}}])
  explicit ToolCon(const Json& tools) {
    for (const Json& t : tools.items()) {
      const Json& f = t.has("function") ? t["function"] : t;
      if (!f["name"].str().empty()) tools_.push_back({f["name"].str(), f["parameters"].is_object() ? f["parameters"] : Json::object()});
    }
  }
  // the parameters of tool `name` (nullptr if none); *prefix: some tool's name starts with `name`
  const Json* find(const std::string& name, bool* prefix) const {
    const Json* params = nullptr;
    *prefix = false;
    for (const auto& [n, p] : tools_) {
      if (n == name) params = &p;
      if (n.compare(0, name.size(), name) == 0) *prefix = true;
    }
    return params;
  }
  std::vector<std::pair<std::string, Json>> tools_;
};

class GemmaCall : public ToolCon {
 public:
  static constexpr const char* kOpen = "<|tool_call>";
  static constexpr const char* kClose = "<tool_call|>";
  static constexpr const char* kQ = "<|\"|>";

  explicit GemmaCall(const Json& tools) : ToolCon(tools) {}
  const char* open() const override { return kOpen; }
  const char* close() const override { return kClose; }
  bool special_ok(const std::string& piece) const override { return piece == kQ || piece == kClose; }

  // How `s` (the text after <|tool_call>) relates to a valid call: FAIL, PARTIAL (it can still become one) or
  // DONE (the call is complete, <tool_call|> included).
  Res check(const std::string& s) const override {
    size_t i = 0;
    Res r = literal(s, i, "call:");
    if (r != DONE) return r;
    const size_t n0 = i;
    while (i < s.size() && s[i] != '{') ++i;
    const std::string name = s.substr(n0, i - n0);
    bool prefix = false;
    const Json* params = find(name, &prefix);
    if (i >= s.size()) return prefix ? PARTIAL : FAIL;
    if (!params) return FAIL;
    root_ = params;
    r = value(*params, s, i, 0, true);
    if (r != DONE) return r;
    r = literal(s, i, kClose);  // then the call ends
    return r == DONE && i != s.size() ? FAIL : r;
  }

 private:
  mutable const Json* root_ = nullptr;

  const Json& resolve(const Json& sc) const {
    const std::string ref = sc["$ref"].str();
    if (ref.empty() || !root_) return sc;
    for (const char* pre : {"#/$defs/", "#/definitions/"}) {
      const std::string p = pre;
      if (ref.compare(0, p.size(), p) == 0) return (*root_)[p.substr(2, p.size() - 3)][ref.substr(p.size())];
    }
    return *root_;
  }

  Res value(const Json& sc0, const std::string& s, size_t& i, int depth, bool top = false) const {
    if (depth > 32) return FAIL;
    const Json& sc = resolve(sc0);
    for (const char* k : {"anyOf", "oneOf"}) {
      if (!sc[k].is_array()) continue;
      Res best = FAIL;
      size_t bi = i;
      for (const Json& br : sc[k].items()) {
        size_t j = i;
        const Res r = value(br, s, j, depth + 1);
        if (r == DONE) { i = j; return DONE; }
        if (r == PARTIAL && best == FAIL) { best = PARTIAL; bi = j; }
      }
      i = bi;
      return best;
    }
    if (i >= s.size()) return PARTIAL;
    if (top) return s[i] == '{' ? object(sc, s, i, depth) : FAIL;  // (the arguments: always an object)
    // enum / const: one of the allowed values, written as the call syntax writes it
    if (sc["enum"].is_array() || sc.has("const")) {
      std::vector<std::string> opts;
      if (sc.has("const")) opts.push_back(text_of(sc["const"]));
      for (const Json& e : sc["enum"].items()) opts.push_back(text_of(e));
      const std::string rest = s.substr(i);
      bool partial = false;
      for (const std::string& o : opts) {
        if (rest.compare(0, o.size(), o) == 0) { i += o.size(); return DONE; }
        if (o.compare(0, rest.size(), rest) == 0) partial = true;
      }
      if (partial) { i = s.size(); return PARTIAL; }
      return FAIL;
    }
    const char c = s[i];
    if (c == '<') return has_type(sc, "string") ? string(s, i) : FAIL;
    if (c == '{') return has_type(sc, "object") ? object(sc, s, i, depth) : FAIL;
    if (c == '[') return has_type(sc, "array") ? array(sc, s, i, depth) : FAIL;
    if (c == '-' || (c >= '0' && c <= '9')) return has_type(sc, "number") ? number(s, i, integer_only(sc)) : FAIL;
    if (c == 't') return has_type(sc, "boolean") ? literal(s, i, "true") : FAIL;
    if (c == 'f') return has_type(sc, "boolean") ? literal(s, i, "false") : FAIL;
    if (c == 'n') return has_type(sc, "null") ? literal(s, i, "null") : FAIL;
    return FAIL;
  }
  static std::string text_of(const Json& v) {
    if (v.is_string()) return std::string(kQ) + v.str() + kQ;
    return v.dump();
  }
  // <|"|>text<|"|>: any text up to the closing delimiter
  Res string(const std::string& s, size_t& i) const {
    const Res r = literal(s, i, kQ);
    if (r != DONE) return r;
    const size_t e = s.find(kQ, i);
    if (e == std::string::npos) { i = s.size(); return PARTIAL; }
    i = e + strlen(kQ);
    return DONE;
  }
  static Res number(const std::string& s, size_t& i, bool integer) {
    if (s[i] == '-') ++i;
    if (i >= s.size()) return PARTIAL;
    if (s[i] == '0') ++i;
    else if (s[i] >= '1' && s[i] <= '9') { while (i < s.size() && isdigit((unsigned char)s[i])) ++i; }
    else return FAIL;
    if (i >= s.size()) return PARTIAL;
    if (s[i] == '.') {
      if (integer) return FAIL;
      ++i;
      if (i >= s.size()) return PARTIAL;
      if (!isdigit((unsigned char)s[i])) return FAIL;
      while (i < s.size() && isdigit((unsigned char)s[i])) ++i;
      if (i >= s.size()) return PARTIAL;
    }
    return DONE;  // (a number ends where ',', '}' or ']' follows: checked by the container)
  }
  Res object(const Json& sc, const std::string& s, size_t& i, int depth) const {
    ++i;  // '{'
    const Json& props = sc["properties"];
    const Json& addl = sc["additionalProperties"];
    const bool any_key = addl.is_object() || addl.as_bool(false) || (!props.is_object() && !addl.is_bool());
    std::vector<std::string> seen;
    auto required_seen = [&]() {
      for (const Json& r : sc["required"].items())
        if (std::find(seen.begin(), seen.end(), r.str()) == seen.end()) return false;
      return true;
    };
    for (bool first = true;; first = false) {
      if (i >= s.size()) return PARTIAL;
      if (s[i] == '}') {
        if (!required_seen()) return FAIL;
        ++i;
        return DONE;
      }
      if (!first) {
        if (s[i] != ',') return FAIL;
        if (!jcon::more_keys(props, any_key, seen)) return FAIL;  // (a comma only where another key can follow)
        if (++i >= s.size()) return PARTIAL;
      }
      // the key: a bare word, one of the listed properties not used yet (a prefix of one while being written)
      const size_t k0 = i;
      while (i < s.size() && (isalnum((unsigned char)s[i]) || s[i] == '_' || s[i] == '-' || s[i] == '.' || s[i] == '$')) ++i;
      const std::string key = s.substr(k0, i - k0);
      auto allowed = [&](bool prefix) {
        if (key.empty()) return prefix;
        if (std::find(seen.begin(), seen.end(), key) != seen.end() && !prefix) return false;
        if (any_key) return true;
        for (const auto& [name, v] : props.entries()) {
          (void)v;
          if (std::find(seen.begin(), seen.end(), name) != seen.end()) continue;
          if (prefix ? name.compare(0, key.size(), key) == 0 : name == key) return true;
        }
        return false;
      };
      if (i >= s.size()) return allowed(true) ? PARTIAL : FAIL;
      if (s[i] != ':' || !allowed(false)) return FAIL;
      seen.push_back(key);
      if (++i >= s.size()) return PARTIAL;
      static const Json any = Json::object();
      const Json& vs = props[key].is_null() ? (addl.is_object() ? addl : any) : props[key];
      const Res vr = value(vs, s, i, depth + 1);
      if (vr != DONE) return vr;
    }
  }
  Res array(const Json& sc, const std::string& s, size_t& i, int depth) const {
    ++i;  // '['
    static const Json any = Json::object();
    const Json& items = sc["items"].is_object() ? sc["items"] : any;
    const int64_t mn = sc["minItems"].as_int(0), mx = sc["maxItems"].as_int(1 << 30);
    for (int64_t n = 0;; ++n) {
      if (i >= s.size()) return PARTIAL;
      if (s[i] == ']') {
        if (n < mn) return FAIL;
        ++i;
        return DONE;
      }
      if (n > 0) {
        if (s[i] != ',') return FAIL;
        if (++i >= s.size()) return PARTIAL;
      }
      if (n >= mx) return FAIL;
      const Res r = value(items, s, i, depth + 1);
      if (r != DONE) return r;
    }
  }
};

// Qwen 3.x (chat.h render / parse_tool_calls): <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n
// ... </function>\n</tool_call>. Between the parts up to two whitespace characters; a string value is any text without
// "</parameter>" or "<parameter=" (the parser would end it there); other types are JSON values of their schema.
class QwenCall : public ToolCon {
 public:
  explicit QwenCall(const Json& tools) : ToolCon(tools) {}
  const char* open() const override { return "<tool_call>"; }
  const char* close() const override { return "</tool_call>"; }

  // The call so far (ToolCon::set_prefix). A parameter block that is closed inside it (its </parameter> read) is
  // parsed the same in every text that starts with it: where it ends and which keys were seen by then are kept (at_),
  // and a check of such a text starts there. The value being written, when it is JSON, keeps its completed members
  // in its checker's own memo (jcon set_prefix), on all of it but the last characters, which may yet be the start
  // of "\n</parameter>" and are cut off in turn below. Without this every candidate token was the whole call parsed
  // again, each closed JSON argument and each cut of the open one with a checker (and a copy of the schema) of its
  // own: a call with an array of objects ran at 22.8 tok/s where a call with a text argument ran at 56.1 (35B-A3B)
  void set_prefix(const std::string& p) override {
    if (p.size() < prefix_.size() || p.compare(0, prefix_.size(), prefix_) != 0) at_ = At();
    prefix_ = p;
    base_ = p.size();
    priming_ = true;
    (void)check(p);
    priming_ = false;
  }

  Res check(const std::string& s) const override {
    // (only for a text that starts with the prefix; any other is parsed from its start, as without a prefix)
    const bool live = base_ > 0 && s.size() >= base_ && s.compare(0, base_, prefix_) == 0;
    size_t i = 0;
    Res r;
    const Json* params = nullptr;
    std::vector<std::string> seen;
    if (live && at_.params) {
      i = at_.i;
      params = at_.params;
      seen = at_.seen;
    } else {
      if ((r = ws_lit(s, i, "<function=")) != DONE) return r;
      const size_t n0 = i;
      while (i < s.size() && s[i] != '>' && s[i] != '\n') ++i;
      const std::string name = s.substr(n0, i - n0);
      bool prefix = false;
      params = find(name, &prefix);
      if (i >= s.size()) return prefix ? PARTIAL : FAIL;
      if (s[i] != '>' || !params) return FAIL;
      ++i;
      if (live && i <= base_) at_ = At{i, params, {}};
    }
    const Json& props = (*params)["properties"];
    const Json& addl = (*params)["additionalProperties"];
    const bool any_key = addl.is_object() || addl.as_bool(false) || (!props.is_object() && !addl.is_bool());
    for (;;) {
      // the next part: a parameter, or the end of the function (only once every required parameter is there)
      size_t j = i;
      skip_ws(s, j);
      if (j >= s.size()) return PARTIAL;
      static const std::string kp = "<parameter=", kf = "</function>";
      const std::string rest = s.substr(j);
      auto starts = [](const std::string& a, const std::string& b) { return a.compare(0, b.size(), b) == 0; };
      const bool full_p = starts(rest, kp), pre_p = rest.size() < kp.size() && starts(kp, rest);
      const bool full_f = starts(rest, kf), pre_f = rest.size() < kf.size() && starts(kf, rest);
      if (!full_p && pre_p) return PARTIAL;  // ("<": a parameter or the end, "<p...": a parameter)
      if (!full_p && !full_f && !pre_f) return FAIL;
      if (!full_p) {  // the end of the function: only with every required parameter
        for (const Json& q : (*params)["required"].items())
          if (std::find(seen.begin(), seen.end(), q.str()) == seen.end()) return FAIL;
        i = j;
        if ((r = literal(s, i, "</function>")) != DONE) return r;
        if ((r = ws_lit(s, i, "</tool_call>")) != DONE) return r;
        return i == s.size() ? DONE : FAIL;
      }
      i = j;
      if ((r = literal(s, i, "<parameter=")) != DONE) return r;
      const size_t k0 = i;
      while (i < s.size() && s[i] != '>' && s[i] != '\n') ++i;
      const std::string key = s.substr(k0, i - k0);
      auto key_ok = [&](bool pre) {
        if (std::find(seen.begin(), seen.end(), key) != seen.end() && !pre) return false;
        if (any_key) return !key.empty() || pre;
        for (const auto& [name2, v] : props.entries()) {
          (void)v;
          if (std::find(seen.begin(), seen.end(), name2) != seen.end()) continue;
          if (pre ? name2.compare(0, key.size(), key) == 0 : name2 == key) return true;
        }
        return false;
      };
      if (i >= s.size()) return key_ok(true) ? PARTIAL : FAIL;
      if (s[i] != '>' || !key_ok(false)) return FAIL;
      seen.push_back(key);
      ++i;
      if (i < s.size() && s[i] == '\n') ++i;
      // the value, up to </parameter>
      static const std::string kend = "</parameter>";
      const size_t e = s.find(kend, i);
      const size_t bad = s.find("<parameter=", i);
      if (bad != std::string::npos && (e == std::string::npos || bad < e)) return FAIL;
      static const Json any = Json::object();
      const Json& vs = props[key].is_null() ? (addl.is_object() ? addl : any) : props[key];
      const bool is_str = vs["type"].is_string() && vs["type"].str() == "string";
      // a string with an enum: one of its values, raw text as any string here (it was any text: list_files'
      // scope "this chat" passed, and the server took it as "all")
      std::vector<std::string> opts;
      if (is_str)
        for (const Json& o : vs["enum"].items())
          if (o.is_string()) opts.push_back(o.str());
      if (e == std::string::npos) {
        if (!opts.empty()) {
          const std::string sofar = s.substr(i);
          static const std::string closing = "\n" + kend;
          for (const std::string& o : opts) {
            if (o.compare(0, sofar.size(), sofar) == 0) return PARTIAL;  // (the value being written)
            if (sofar.compare(0, o.size(), o) == 0) {  // (written, its </parameter> coming)
              const std::string tail = sofar.substr(o.size());
              if (closing.compare(0, tail.size(), tail) == 0 || kend.compare(0, tail.size(), tail) == 0) return PARTIAL;
            }
          }
          return FAIL;
        }
        if (is_str || !vs.has("type")) return PARTIAL;
        // a JSON value so far, possibly followed by the start of "\n</parameter>"
        std::string v = s.substr(i);
        const size_t n = v.size(), tail_max = kend.size() + 1;
        static const std::string closing = "\n" + kend;
        jcon::Checker& ck = checker(vs);
        // (the call so far: the value's text without the characters a cut below may take off is in every text
        //  checked until the next step)
        if (priming_) ck.set_prefix(n > tail_max ? v.substr(0, n - tail_max) : std::string());
        for (size_t cut = n + 1; cut-- > 0 && n - cut <= tail_max;) {
          const size_t tl = n - cut;  // (the tail: the text from cut)
          const bool tail_ok = closing.compare(0, tl, s, i + cut, tl) == 0 || kend.compare(0, tl, s, i + cut, tl) == 0;
          if (!tail_ok) continue;
          v.resize(cut);  // (the cuts only shorten it)
          if (ck.check(v) != FAIL) return PARTIAL;
        }
        return FAIL;
      }
      std::string v = s.substr(i, e - i);
      if (!v.empty() && v.back() == '\n') v.pop_back();
      if (!opts.empty() && std::find(opts.begin(), opts.end(), v) == opts.end()) return FAIL;
      // (checked as a value that has ended: a number at the text's end is PARTIAL to jcon, "12" may become "123", which
      //  refused every token after an integer's </parameter> to the call's end, each draw a scan of the whole
      //  vocabulary: 7 tokens of every read_file with a section, Qwen 3.5 4B's tool calls at ~14 tok/s instead of ~18)
      if (!is_str && vs.has("type") && checker(vs).check(v + "\n") != DONE) return FAIL;
      i = e + kend.size();
      if (live && i <= base_) {
        at_.i = i;
        at_.params = params;
        at_.seen = seen;
      }
    }
  }

 private:
  struct At {  // the end of the last parameter block closed inside the prefix (or of <function=NAME>)
    size_t i = 0;
    const Json* params = nullptr;
    std::vector<std::string> seen;
  };
  std::string prefix_;
  size_t base_ = 0;
  bool priming_ = false;
  mutable At at_;
  // a parameter's checker, made once (it was made, schema copied, for every check)
  mutable std::unordered_map<const Json*, std::unique_ptr<jcon::Checker>> checkers_;
  jcon::Checker& checker(const Json& vs) const {
    auto it = checkers_.find(&vs);
    if (it == checkers_.end()) it = checkers_.emplace(&vs, std::make_unique<jcon::Checker>(vs, false)).first;
    return *it->second;
  }
  static void skip_ws(const std::string& s, size_t& i) {
    for (int n = 0; n < 2 && i < s.size() && (s[i] == '\n' || s[i] == ' '); ++n) ++i;
  }
  static Res ws_lit(const std::string& s, size_t& i, const char* t) {
    skip_ws(s, i);
    if (i >= s.size()) return PARTIAL;
    return literal(s, i, t);
  }
};

// DeepSeek-V4.1 (src/chat_deepseek.h render / parse_tool_calls): one block per turn,
//   <｜DSML｜ calls>\n  <｜DSML｜ invoke name="NAME">\n  <｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter>\n ...  </｜DSML｜ invoke>\n [more invokes] </｜DSML｜ calls>
// A string= parameter's value is any text (string="true") or a JSON value of its schema (string="false"). The
// template tells the model string="true" for string parameters and string="false" for every other type, so a known
// parameter type fixes that flag: the constraint requires it, which is what keeps a boolean or integer from arriving
// as a raw string (the wrong-type calls seen on ds41) and keeps an unfinished call from ending at the end-of-sentence
// token (the truncated calls). A value the model wrote well forms is sampled exactly as without the constraint.
class DsmlCall : public ToolCon {
 public:
  explicit DsmlCall(const Json& tools) : ToolCon(tools) {}
  // the markers, byte for byte as chat_deepseek.h writes them (the sources are UTF-8, /utf-8 keeps the literals)
  const char* open() const override { return kOpen; }
  const char* close() const override { return kCallsClose; }

  static constexpr const char* kOpen = "<｜DSML｜ calls>";
  static constexpr const char* kCallsClose = "</｜DSML｜ calls>";
  static constexpr const char* kInvokeOpen = "<｜DSML｜ invoke name=\"";
  static constexpr const char* kInvokeClose = "</｜DSML｜ invoke>";
  static constexpr const char* kParamOpen = "<｜DSML｜ parameter name=\"";
  static constexpr const char* kParamMid = "\" string=\"";
  static constexpr const char* kParamGT = "\">";
  static constexpr const char* kParamClose = "</｜DSML｜ parameter>";
  // the markers' first characters: a close always starts `</｜DSML｜`, an open `<｜DSML｜ ` (the space then says
  // which marker follows); a value must not hold one of these that does not grow into a whole marker
  static constexpr const char* kCloseHead = "</｜DSML｜";
  static constexpr const char* kOpenHead = "<｜DSML｜ ";

  // s: the text after <｜DSML｜ calls>. FAIL / PARTIAL / DONE (the whole block, its </｜DSML｜ calls> included).
  Res check(const std::string& s) const override {
    size_t i = 0;
    for (;;) {
      skip_ws(s, i);
      if (i >= s.size()) return PARTIAL;
      // the block ends once every invoke is written; only the calls close is allowed once no invoke follows
      if (starts(s, i, kCallsClose)) {
        const Res r = literal(s, i, kCallsClose);
        return r == DONE && i == s.size() ? DONE : r == PARTIAL ? PARTIAL : FAIL;
      }
      if (!starts(s, i, kInvokeOpen)) {  // could still be growing into an invoke or the close
        if (is_prefix_of(s, i, kInvokeOpen) || is_prefix_of(s, i, kCallsClose)) return PARTIAL;
        return FAIL;
      }
      const Res r = check_invoke(s, i);
      if (r != DONE) return r;
    }
  }

 private:
  // one invoke block after <｜DSML｜ calls>, from i at its <｜DSML｜ invoke name="; advances past its </｜DSML｜ invoke>
  Res check_invoke(const std::string& s, size_t& i) const {
    Res r = literal(s, i, kInvokeOpen);
    if (r != DONE) return r;
    const size_t n0 = i;
    while (i < s.size() && s[i] != '"') ++i;
    std::string name = s.substr(n0, i - n0);
    if (i >= s.size()) return name_prefix(name) ? PARTIAL : FAIL;  // (the name still being written)
    if (s[i] != '"') return FAIL;
    // the tool: strip a "ns::" the template may have prefixed, then look the parameters up
    const size_t sep = name.rfind("::");
    const std::string bare = sep == std::string::npos ? name : name.substr(sep + 2);
    bool prefix = false;
    const Json* params = find(bare, &prefix);
    if (!params) params = find(name, &prefix);
    if (!params) return prefix ? PARTIAL : FAIL;
    ++i;  // the closing quote of the name
    if ((r = literal(s, i, ">")) != DONE) return r;  // name="X" is followed by ">"
    std::vector<std::string> seen;
    const Json& props = (*params)["properties"];
    const Json& addl = (*params)["additionalProperties"];
    const bool any_key = addl.is_object() || addl.as_bool(false) || (!props.is_object() && !addl.is_bool());
    for (;;) {
      skip_ws(s, i);
      if (i >= s.size()) return PARTIAL;
      // A close, or even its first characters, is allowed only with every required parameter written: refusing just
      // the finished tag is not enough, the model can only complete a started one and every other token is refused
      // then, so the no-allowed-token fallback would write the refused close unconstrained (measured 2026-12-13:
      // empty invokes on a cornered model). The same holds for a parameter's open where no key can be added.
      const bool closing = starts(s, i, kInvokeClose);
      // a bare `<` is still ambiguous (a parameter may follow and write the missing keys): the close starts at `</`
      const bool close_part = !closing && is_prefix_of(s, i, kInvokeClose) && !is_prefix_of(s, i, kParamOpen);
      if (closing || close_part) {
        if (!required_ok(*params, seen)) return FAIL;
        return closing ? literal(s, i, kInvokeClose) : PARTIAL;
      }
      if (!starts(s, i, kParamOpen)) {
        // an ambiguous `<`: allowed if either way can still end well: a parameter can be added, or the invoke may
        // close (every required key written). The started-close trap lives in the unambiguous branch above.
        const bool ico = is_prefix_of(s, i, kInvokeClose);
        const bool po = is_prefix_of(s, i, kParamOpen);
        if ((po && jcon::more_keys(props, any_key, seen)) || (ico && required_ok(*params, seen))) return PARTIAL;
        return FAIL;
      }
      if (!jcon::more_keys(props, any_key, seen)) return FAIL;  // (a parameter can no longer be added: props used up)
      if ((r = literal(s, i, kParamOpen)) != DONE) return r;
      const size_t k0 = i;
      while (i < s.size() && s[i] != '"') ++i;
      const std::string key = s.substr(k0, i - k0);
      auto key_ok = [&](bool pre) {
        if (std::find(seen.begin(), seen.end(), key) != seen.end() && !pre) return false;
        if (any_key) return !key.empty() || pre;
        for (const auto& [name2, v] : props.entries()) {
          (void)v;
          if (std::find(seen.begin(), seen.end(), name2) != seen.end()) continue;
          if (pre ? name2.compare(0, key.size(), key) == 0 : name2 == key) return true;
        }
        return false;
      };
      if (i >= s.size()) return key_ok(true) ? PARTIAL : FAIL;
      if (s[i] != '"' || !key_ok(false)) return FAIL;
      seen.push_back(key);
      if ((r = literal(s, i, kParamMid)) != DONE) return r;  // the key's quote then: `" string="`
      if (i >= s.size()) return PARTIAL;  // (the true|false flag is the next thing the model writes)
      static const Json any = Json::object();
      const Json& vs = props[key].is_null() ? (addl.is_object() ? addl : any) : props[key];
      const bool str_type = vs["type"].is_string() && vs["type"].str() == "string";
      const bool known = vs["type"].is_string();
      // string="  ->  "true" for a string parameter, "false" for every other known type (the template's rule); an
      // unknown type allows either. The flag decides how the value is read: raw text vs JSON of the schema.
      const bool w_true = starts(s, i, "true"), w_false = starts(s, i, "false");
      if (!w_true && !w_false) {
        if (is_prefix_of(s, i, "true") || is_prefix_of(s, i, "false")) return PARTIAL;
        return FAIL;
      }
      bool is_str;
      if (w_true) { if (known && !str_type) return FAIL; is_str = true; i += 4; }
      else { if (known && str_type) return FAIL; is_str = false; i += 5; }
      if ((r = literal(s, i, kParamGT)) != DONE) return r;  // ">"
      // The value. A raw text value is any bytes but the start of a DSML marker: a marker head inside it must grow
      // into the whole parameter close (the value's end) or into a new parameter's open (which cuts the value, no
      // call), else it is a marker the model wrote wrong, refused here. Swallowing a broken close instead left the
      // value holding the text of the following parameters (measured 2026-12-13: "Tokyo</｜DSML｜>...celsius" as city).
      if (is_str) {
        size_t e = std::string::npos, h = std::string::npos;
        for (const char* head : {kCloseHead, kOpenHead}) {
          const size_t p = s.find(head, i);
          if (p != std::string::npos && (h == std::string::npos || p < h)) h = p;
        }
        if (h == std::string::npos) {
          // the text may end inside a marker that is still growing (its bytes arrive split over tokens): that tail
          // is the marker's start, not the value's end (measured 2026-12-13: without this a listed string could
          // never start closing, every first byte of the close broke it and no token was left allowed)
          for (const char* head : {kCloseHead, kOpenHead}) {
            const std::string hd(head);
            for (size_t k = std::min(s.size() - i, hd.size() - 1); k > 0; --k)
              if (hd.compare(0, k, s, s.size() - k, k) == 0) { h = s.size() - k; break; }
            if (h != std::string::npos) break;
          }
        }
        // a string from a list (enum): the raw value must stay inside one of the listed values and match one when
        // it closes, which is what keeps a stray quote from joining a listed word (measured: units "celsius">celsius")
        const Json& en = vs["enum"];
        if (en.is_array()) {
          const std::string v = s.substr(i, h == std::string::npos ? std::string::npos : h - i);
          bool exact = false, grows = false;
          for (const Json& o : en.items()) {
            const std::string opt = o.is_string() ? o.str() : std::string();
            if (!opt.empty() && opt.size() >= v.size() && opt.compare(0, v.size(), v) == 0) {
              if (opt.size() == v.size()) exact = true;
              else grows = true;
            }
          }
          if (h == std::string::npos ? !(exact || grows) : !exact) return FAIL;
        }
        if (h != std::string::npos) {
          if (starts(s, h, kParamClose)) e = h;
          else if (starts(s, h, kParamOpen)) return FAIL;  // (a new parameter cuts the value)
          else if (is_prefix_of(s, h, kParamClose) || is_prefix_of(s, h, kParamOpen)) return PARTIAL;
          else return FAIL;  // (the head grew into neither marker: a broken one)
        }
        if (e == std::string::npos) return PARTIAL;  // (the value grows freely until a marker)
        i = e + std::string(kParamClose).size();
        continue;
      }
      // a JSON value: it ends at the parameter's close and must fit the schema
      const size_t e = s.find(kParamClose, i);
      const size_t bad = s.find(kParamOpen, i);
      if (bad != std::string::npos && (e == std::string::npos || bad < e)) return FAIL;  // (a new parameter cuts this one)
      if (e == std::string::npos) {  // the value still being written
        // the end of the text may already be the start of </｜DSML｜ parameter>: those bytes are cut before the
        // JSON check, they are the tag's first characters, not the value's last ones
        std::string v = s.substr(i);
        const std::string pc(kParamClose);
        for (size_t k = std::min(v.size(), pc.size() - 1); k > 0; --k)
          if (pc.compare(0, k, v, v.size() - k, k) == 0) { v.resize(v.size() - k); break; }
        if (!v.empty() && checker(vs).check(v) == FAIL) return FAIL;
        i = s.size();
        return PARTIAL;
      }
      std::string v = s.substr(i, e - i);
      // a JSON value: it must fit the schema; the "\n" settles a scalar: a bare number / true / null is only PARTIAL
      // on its own (it could still grow), complete once the parameter's close ended it
      if (known && checker(vs).check(v + "\n") != DONE) return FAIL;
      i = e + std::string(kParamClose).size();
    }
  }

  // every parameter the schema requires among the keys written so far
  static bool required_ok(const Json& params, const std::vector<std::string>& seen) {
    for (const Json& q : params["required"].items())
      if (std::find(seen.begin(), seen.end(), q.str()) == seen.end()) return false;
    return true;
  }
  bool name_prefix(const std::string& part) const {
    for (const auto& [n, p] : tools_) { (void)p; if (n.compare(0, part.size(), part) == 0) return true; }
    return false;
  }
  static bool starts(const std::string& s, size_t i, const char* t) {
    return s.compare(i, std::string(t).size(), t) == 0;
  }
  // s, from i, is a non-empty proper prefix of t (the marker still being written)
  static bool is_prefix_of(const std::string& s, size_t i, const char* t) {
    const std::string tt(t);
    const size_t n = s.size() - i;
    if (n == 0 || n >= tt.size()) return false;
    return tt.compare(0, n, s, i, n) == 0;
  }
  static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == '\n' || s[i] == ' ')) ++i;  // (the template's example indents the invoke lines)
  }
  mutable std::unordered_map<const Json*, std::unique_ptr<jcon::Checker>> checkers_;
  jcon::Checker& checker(const Json& vs) const {
    auto it = checkers_.find(&vs);
    if (it == checkers_.end()) it = checkers_.emplace(&vs, std::make_unique<jcon::Checker>(vs, false)).first;
    return *it->second;
  }
};

// One sampling step inside an open call: whether a token's text keeps the call valid (the predicate of
// Sampler::sample_allowed). Where few tokens fit (a parameter's name, an enum value, a closing tag) the sampler goes
// far down the vocabulary, up to all of it, and each candidate was the call copied and parsed. The checks are
// prefix-closed (a text that cannot become a call has no continuation that can), so after the first few candidates
// the verdict on a candidate's first byte and on its first two bytes is kept for the step, and a token whose prefix
// failed is refused without a parse (as json answers since #80). The same verdicts, so the same tokens.
class Step {
 public:
  // call: the open call's text so far; memo: false = every candidate parsed from the call's start, as before
  Step(ToolCon& tc, const std::string& call, bool memo) : tc_(tc), buf_(call), base_(call.size()), memo_(memo) {
    if (memo_) {
      tc_.set_prefix(call);
      std::memset(pre1_, -1, sizeof pre1_);
    }
  }
  // piece: a token's text (not empty)
  bool ok(const std::string& piece) {
    if (memo_ && ++tried_ > 8) {
      const uint8_t b0 = (uint8_t)piece[0];
      if (pre1_[b0] < 0) pre1_[b0] = fits(piece.data(), 1) ? 1 : 0;
      if (pre1_[b0] == 0) return false;
      if (piece.size() == 1) return true;
      const uint16_t k2 = (uint16_t)(b0 << 8 | (uint8_t)piece[1]);
      auto it = pre2_.find(k2);
      if (it == pre2_.end()) it = pre2_.emplace(k2, fits(piece.data(), 2)).first;
      if (!it->second) return false;
      if (piece.size() == 2) return true;
    }
    return fits(piece.data(), piece.size());
  }

 private:
  bool fits(const char* p, size_t n) {
    buf_.resize(base_);
    buf_.append(p, n);
    return tc_.check(buf_) != FAIL;
  }
  ToolCon& tc_;
  std::string buf_;
  size_t base_;
  bool memo_;
  int tried_ = 0;
  int8_t pre1_[256];
  std::unordered_map<uint16_t, bool> pre2_;
};

}  // namespace tcon
