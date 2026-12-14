// DeepSeek-V4.1's chat format, written out line by line from the template in its GGUF
// (tokenizer.chat_template of unsloth/DeepSeek-V4.1-Flash-1017-GGUF, the Unsloth template adapted from DeepSeek's
// reference encoder), native like chat.h / chat_inkling.h since the template uses what minja lacks (macros,
// namespace:, dict(), sort(attribute=...)). The tokens are written with \u escapes (U+FF5C fullwidth bar, U+2581
// low line) so this file stays ASCII. Model output is parsed back into OpenAI-style reasoning / content / tool
// calls (the calls as <｜DSML｜ calls> blocks).
//
// The format: one message per role token (<｜System｜>, <｜User｜>, <｜Assistant｜>) with no closing token except the
// assistant's end-of-sentence; tool results and consecutive user turns merge into one user message of content
// blocks; tool calls are DSML invoke blocks; thinking mode opens the answer with <think> and states a reasoning
// budget, and drop_thinking (on by default) keeps the reasoning of the last user turn only. ChatOptions:
// enable_thinking maps to the template's thinking_mode (default thinking); kw carries the rest of the
// chat_template_kwargs (thinking_mode, drop_thinking, reasoning_effort, response_format, add_generation_prompt).
#pragma once
#include "chat.h"
#include "json.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dschat {

// the template's tokens (all single tokens of the model's vocabulary except the DSML ones)
inline const std::string kImg = "<\uFF5Cdeepseek_image\uFF5C>";
inline const std::string kBos = "<\uFF5Cbegin\u2581of\u2581sentence\uFF5C>";
inline const std::string kEos = "<\uFF5Cend\u2581of\u2581sentence\uFF5C>";
inline const std::string kSys = "<\uFF5CSystem\uFF5C>";
inline const std::string kUser = "<\uFF5CUser\uFF5C>";
inline const std::string kAsst = "<\uFF5CASsistant\uFF5C>";
inline const std::string kReminder = "<\uFF5Clatest_reminder\uFF5C>";
inline const std::string kDsml = "<\uFF5CDSML\uFF5C";              // + " calls>", " invoke name=\"..\">", ...
inline const std::string kDsmlBar = "\uFF5CDSML\uFF5C";            // (the closing tags are "</" + this + " calls>" ...)
inline const std::string kCallsOpen = kDsml + " calls>";
inline const std::string kInvokeOpen = kDsml + " invoke name=\"";
inline const std::string kParamOpen = kDsml + " parameter name=\"";

// Jinja truthiness: null, false, 0, "" and empty array / object are false
inline bool truthy(const Json& v) {
  if (v.is_null()) return false;
  if (v.is_bool()) return v.as_bool();
  if (v.is_number()) return v.as_number() != 0;
  if (v.is_string()) return !v.as_string().empty();
  return v.size() > 0;  // (arrays, objects: their length)
}

inline std::string tojson(const Json& v) { return v.dump(true); }  // (Jinja's tojson: json.dumps separators, HF style)

inline std::string join(const std::vector<std::string>& v, const std::string& sep) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) s += sep;
    s += v[i];
  }
  return s;
}

// qualified_name(name, ns) of the template: an explicit "ns::name" must agree with a tool namespace
inline std::string qualified_name(const std::string& name, const Json& nsj) {
  bool has_ns = false;
  std::string ns;
  if (nsj.is_object()) {
    if (nsj["name"].is_string()) { has_ns = true; ns = nsj["name"].as_string(); }
  } else if (nsj.is_string()) { has_ns = true; ns = nsj.as_string(); }
  std::string n = name;
  const size_t sep = n.find("::");
  if (sep != std::string::npos) {  // (split("::", 1): the first one splits)
    const std::string head = n.substr(0, sep), tail = n.substr(sep + 2);
    if (has_ns && ns != head) throw std::runtime_error("Conflicting tool namespaces: " + ns + " != " + head);
    has_ns = true; ns = head; n = tail;
  }
  if (n.find("::") != std::string::npos) throw std::runtime_error("Tool name must not contain '::': " + n);
  if (has_ns && ns.find("::") != std::string::npos) throw std::runtime_error("Tool namespace must not contain '::': " + ns);
  return has_ns ? ns + "::" + n : n;
}

// the system message's "## Tools" section: one JSON schema per tool, keys in their file order, the name replaced by
// the qualified one (the template assembles the JSON by hand: key order kept, name/description replaced in place)
inline std::string render_tools(const Json& tool_list) {
  std::vector<std::string> schemas;
  for (const Json& tool : tool_list.items()) {
    const Json& fn = tool.has("function") && tool["function"].is_object() ? tool["function"] : tool;
    Json nsj;  // (none unless a namespace is set on the tool or its function)
    if (tool.has("namespace") && !tool["namespace"].is_null()) nsj = tool["namespace"];
    else if (fn.has("namespace") && !fn["namespace"].is_null()) nsj = fn["namespace"];
    const std::string qname = qualified_name(fn["name"].str(), nsj);
    std::vector<std::string> parts;
    for (const auto& [k, v] : fn.entries()) {
      if (k == "namespace") continue;
      Json val = v;
      if (k == "name") val = Json(qname);
      else if (k == "description" && nsj.is_object() && truthy(nsj["description"]))
        val = Json(nsj["description"].str() + "\n" + fn["description"].str());  // (fn.description or "")
      parts.push_back(tojson(Json(k)) + ": " + tojson(val));
    }
    if (!fn.has("description") && nsj.is_object() && truthy(nsj["description"]))
      parts.push_back("\"description\": " + tojson(Json(nsj["description"].str() + "\n")));
    schemas.push_back("{" + join(parts, ", ") + "}");
  }
  return std::string("## Tools\n\nYou have access to a set of tools to help answer the user's question. "
                     "You can invoke tools by writing a \"") + kCallsOpen + "\" block like the following:\n\n" +
         kCallsOpen + "\n" + kDsml + " invoke name=\"$TOOL_NAME\">\n" + kDsml + " parameter name=\"$PARAMETER_NAME\" "
         "string=\"true|false\">$PARAMETER_VALUE</" + kDsmlBar + " parameter>\n...\n</" + kDsmlBar + " invoke>\n" +
         kDsml + " invoke name=\"$TOOL_NAME2\">\n...\n</" + kDsmlBar + " invoke>\n</" + kDsmlBar +
         " calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types "
         "(numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
         "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside "
         "<think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> "
         "with tool calls or final response.\n\n### Available Tool Schemas\n\n" +
         join(schemas, "\n") +
         "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
}

// the reasoning budget: the effort_map words, an integer in [1,100], or its exact numeric string
inline int budget_of(const Json& effort) {
  if (effort.is_null()) return 75;  // (the template's default: "high")
  if (effort.is_string()) {
    const std::string& s = effort.as_string();
    if (s == "low") return 50;
    if (s == "high") return 75;
    if (s == "max") return 100;
    bool digits = !s.empty();
    long v = 0;
    for (char c : s) {
      if (c < '0' || c > '9') { digits = false; break; }
      v = v * 10 + (c - '0');
    }
    if (digits && v >= 1 && v <= 100) return (int)v;  // (075 reads as 75 but does not equal "75" a second time)
  } else if (effort.is_number()) {
    const double d = effort.as_number();
    if (d == std::floor(d) && d >= 1 && d <= 100) return (int)d;
  }
  throw std::runtime_error("Invalid reasoning effort: " + (effort.is_string() ? effort.as_string() : tojson(effort)) +
                           ", should be int within [1,100] or one of \"low\", \"high\", \"max\"");
}

// a content list as text (the template's first pass, for any non-user message whose content is a list): text parts
// as they are, image parts as the image token, the parts joined by a blank line
inline std::string blocks_text(const Json& content) {
  std::vector<std::string> parts;
  for (const Json& b : content.items()) {
    const std::string ty = b["type"].str();
    if (ty == "text") parts.push_back(b["text"].str());
    else if (ty == "image" || ty == "image_url") parts.push_back(kImg);
  }
  return join(parts, "\n\n");
}

// The prompt for messages / tools in OpenAI form. kw: the request's chat_template_kwargs (thinking_mode,
// thinking, drop_thinking, reasoning_effort, response_format, add_generation_prompt); co.enable_thinking is the
// request's enable_thinking (the template's next choice after thinking_mode). Throws what the template raises.
inline std::string render(const Json& messages, const Json& tools, const Json& kw, const ChatOptions& co) {
  if (!messages.is_array() || messages.size() == 0) throw std::runtime_error("No messages provided.");

  // thinking_mode: the kwarg, else enable_thinking, else the template's default "thinking"
  std::string mode = "thinking";
  if (kw["thinking_mode"].is_string()) mode = kw["thinking_mode"].as_string();
  else mode = co.enable_thinking ? "thinking" : "chat";
  if (mode != "chat" && mode != "thinking")
    throw std::runtime_error("Invalid thinking_mode \"" + mode + "\", should be \"chat\" or \"thinking\"");
  const bool is_thinking = mode == "thinking";
  const bool drop_thinking = kw["drop_thinking"].is_null() ? true : kw["drop_thinking"].as_bool();
  const bool add_generation_prompt = kw["add_generation_prompt"].is_null() ? true : kw["add_generation_prompt"].as_bool();
  Json eff = kw["reasoning_effort"];
  if (eff.is_null() && !co.reasoning_effort.empty()) eff = Json(co.reasoning_effort);
  const int budget = budget_of(eff);  // (default: the template's "high")
  const Json& rf = kw["response_format"];

  // 1. merge tool results (and consecutive user turns) into user messages made of content blocks
  std::vector<Json> mns;
  for (const Json& msg : messages.items()) {
    const std::string role = msg["role"].str();
    Json content = msg["content"];
    if (role == "tool" && !msg["content_blocks"].is_null() && !content.is_string()) content = msg["content_blocks"];
    if (content.is_string() && content.as_string().find(kImg) != std::string::npos)
      throw std::runtime_error("Message content contains image special token " + kImg +
                               ". Images should be provided as image content blocks.");
    const Json rc = msg.has("reasoning_content") && !msg["reasoning_content"].is_null() ? msg["reasoning_content"]
                                                                                        : msg["thinking"];
    if (rc.is_string() && rc.as_string().find(kImg) != std::string::npos)
      throw std::runtime_error("reasoning_content contains image special token " + kImg);
    const bool merged_user = !mns.empty() && mns.back()["role"].str() == "user" && mns.back().has("content_blocks");
    if (role == "tool") {
      Json tb = Json::object();
      tb.set("type", Json("tool_result"));
      tb.set("tool_use_id", msg["tool_call_id"].is_string() ? msg["tool_call_id"] : Json(""));
      tb.set("content", content.is_null() ? Json("") : content);
      if (merged_user) {
        Json blocks = mns.back()["content_blocks"];
        blocks.push(tb);
        mns.back().set("content_blocks", blocks);
      } else {
        Json um = Json::object();
        um.set("role", Json("user"));
        Json blocks = Json::array();
        blocks.push(tb);
        um.set("content_blocks", blocks);
        mns.push_back(um);
      }
    } else if (role == "user") {
      Json blocks;
      if (msg.has("content_blocks") && !msg["content_blocks"].is_null()) blocks = msg["content_blocks"];
      else if (content.is_array()) blocks = content;
      else {
        blocks = Json::array();
        Json b = Json::object();
        b.set("type", Json("text"));
        b.set("text", content.is_string() ? content : Json(""));
        blocks.push(b);
      }
      if (merged_user && (!mns.back().has("task") || mns.back()["task"].is_null())) {
        Json nb = mns.back()["content_blocks"];  // (prev.content_blocks + blocks, on a copy)
        for (const Json& b : blocks.items()) nb.push(b);
        mns.back().set("content_blocks", nb);
      } else {
        Json um = msg;  // (dict(msg, content_blocks=blocks): the message's own keys, task included)
        um.set("role", Json("user"));
        um.set("content_blocks", blocks);
        mns.push_back(um);
      }
    } else {
      mns.push_back(msg);
    }
  }

  // 2. top-level tools / response_format attach to a leading system message, or to a new empty one
  const bool has_tools = truthy(tools), has_rf = truthy(rf);
  if (has_tools || has_rf) {
    if (mns.empty() || mns[0]["role"].str() != "system") {
      Json sm = Json::object();
      sm.set("role", Json("system"));
      sm.set("content", Json(""));
      mns.insert(mns.begin(), sm);
    }
    if (has_tools && !truthy(mns[0]["tools"])) mns[0].set("tools", tools);
    if (has_rf && !truthy(mns[0]["response_format"])) mns[0].set("response_format", rf);
  }

  // 3. reorder tool results to match the tool_calls order of the preceding assistant message
  std::vector<Json> msgs;
  std::vector<std::string> ids;
  for (const Json& m : mns) {
    if (m["role"].str() == "assistant" && truthy(m["tool_calls"])) {
      ids.clear();
      for (const Json& tc : m["tool_calls"].items()) {
        std::string id = tc["id"].is_string() ? tc["id"].as_string() : "";
        if (id.empty() && tc["function"].is_object() && tc["function"]["id"].is_string()) id = tc["function"]["id"].as_string();
        ids.push_back(id);
      }
      msgs.push_back(m);
    } else if (m["role"].str() == "user" && truthy(m["content_blocks"])) {
      struct Ord { Json b; int ord; };
      std::vector<Ord> tbs;
      for (const Json& b : m["content_blocks"].items()) {
        if (b["type"].str() != "tool_result") continue;
        int ord = 0;
        const std::string uid = b["tool_use_id"].str();
        for (size_t i = 0; i < ids.size(); ++i)
          if (!ids[i].empty() && ids[i] == uid) ord = (int)i;  // (the last match, as the template's loop)
        tbs.push_back({b, ord});
      }
      if (tbs.size() > 1 && !ids.empty()) {
        std::stable_sort(tbs.begin(), tbs.end(), [](const Ord& a, const Ord& b) { return a.ord < b.ord; });  // (sort(attribute="_order"))
        Json nb = Json::array();
        size_t si = 0;
        for (const Json& b : m["content_blocks"].items()) {
          if (b["type"].str() == "tool_result") nb.push(tbs[si++].b);
          else nb.push(b);
        }
        Json mm = m;
        mm.set("content_blocks", nb);
        msgs.push_back(mm);
      } else {
        msgs.push_back(m);
      }
    } else {
      msgs.push_back(m);
    }
  }

  // the last real user turn (tool-result-only turns do not count) and whether any message brings tools
  auto last_user_of = [](const std::vector<Json>& ms) {
    int last = -1;
    for (size_t i = 0; i < ms.size(); ++i) {
      const std::string r = ms[i]["role"].str();
      if (r != "user" && !(r == "system" && i > 0)) continue;
      bool real = true;
      if (truthy(ms[i]["content_blocks"])) {
        real = false;
        for (const Json& b : ms[i]["content_blocks"].items()) {
          const std::string ty = b["type"].str();
          if (ty == "text" || ty == "image" || ty == "image_url") { real = true; break; }
        }
      }
      if (real) last = (int)i;
    }
    return last;
  };
  bool has_tools_msg = false;
  for (const Json& m : msgs)
    if (truthy(m["tools"])) has_tools_msg = true;
  const bool effective_drop = drop_thinking && !has_tools_msg;

  // thinking mode with drop_thinking silently drops messages of other roles before the last user turn
  int last_user = last_user_of(msgs);
  if (is_thinking && effective_drop) {
    static const std::vector<std::string> keep_roles = {"user", "system", "tool", "latest_reminder",
                                                        "direct_search_results", "assistant"};
    std::vector<Json> kept;
    for (size_t i = 0; i < msgs.size(); ++i) {
      const std::string r = msgs[i]["role"].str();
      bool keep = (int)i >= last_user;
      for (const std::string& kr : keep_roles)
        if (r == kr) keep = true;
      if (keep) kept.push_back(msgs[i]);
    }
    if (kept.size() != msgs.size()) {
      msgs = kept;
      last_user = last_user_of(msgs);
    }
  }

  // render
  std::string out = kBos;
  for (size_t idx = 0; idx < msgs.size(); ++idx) {
    const Json& m = msgs[idx];
    const std::string role = m["role"].str();
    const bool last = idx + 1 == msgs.size();
    Json content = m["content"];
    if (content.is_array()) content = Json(blocks_text(content));

    if (idx == 0) {
      if (is_thinking || role == "system") out += kSys;
      if (is_thinking)
        out += "Reasoning Effort: " + std::to_string(budget) + " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    }

    if (role == "system") {
      if (idx > 0) out += kSys;
      out += content.str();
      if (truthy(m["tools"])) out += "\n\n" + render_tools(m["tools"]);
      if (truthy(m["response_format"]))
        out += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" + tojson(m["response_format"]);
    } else if (role == "user") {
      out += kUser;
      std::vector<std::string> parts;
      for (const Json& b : m["content_blocks"].items()) {
        const std::string ty = b["type"].str();
        if (ty == "text") {
          if (b["text"].str().find(kImg) != std::string::npos)
            throw std::runtime_error("Text block contains image placeholder " + kImg + ". Images should be separate content blocks.");
          parts.push_back(b["text"].str());
        } else if (ty == "image" || ty == "image_url") {
          parts.push_back(kImg);
        } else if (ty == "tool_result") {
          Json tc = b.has("content") && !b["content"].is_null() ? b["content"] : Json("");
          if (tc.is_array()) {
            std::vector<std::string> sub;
            for (const Json& s : tc.items()) {
              const std::string sty = s["type"].str();
              if (sty == "text") {
                if (s["text"].str().find(kImg) != std::string::npos)
                  throw std::runtime_error("Text block contains image placeholder " + kImg + ". Images should be separate content blocks.");
                sub.push_back(s["text"].str());
              } else if (sty == "image" || sty == "image_url") sub.push_back(kImg);
              else sub.push_back("[Unsupported " + sty + "]");
            }
            tc = Json(join(sub, "\n\n"));
          }
          parts.push_back("<tool_result>" + tc.str() + "</tool_result>");
        } else {
          parts.push_back("[Unsupported " + ty + "]");
        }
      }
      out += join(parts, "\n\n");
    } else if (role == "latest_reminder") {
      out += kReminder + content.str();
    } else if (role == "assistant") {
      const bool prev_has_task = idx > 0 && msgs[idx - 1].has("task") && !msgs[idx - 1]["task"].is_null();
      if (is_thinking && !prev_has_task && (!effective_drop || (int)idx > last_user)) {
        const Json rc = m.has("reasoning_content") && !m["reasoning_content"].is_null() ? m["reasoning_content"] : m["thinking"];
        out += rc.str();
        out += "</think>";
      }
      out += content.str();
      if (truthy(m["tool_calls"])) {
        std::vector<std::string> lines;
        for (const Json& tc : m["tool_calls"].items()) {
          const Json& fn = tc["function"].is_object() ? tc["function"] : tc;
          const Json args = fn["arguments"].is_object() ? fn["arguments"] : chat::arguments_object(tc);
          std::vector<std::string> params;
          for (const auto& [k, v] : args.entries()) {
            params.push_back(kParamOpen + k + "\" string=\"" + (v.is_string() ? "true" : "false") + "\">" +
                             (v.is_string() ? v.as_string() : tojson(v)) + "</" + kDsmlBar + " parameter>");
          }
          Json nsj;
          if (tc.has("namespace") && truthy(tc["namespace"])) nsj = tc["namespace"];
          else if (fn.has("namespace") && truthy(fn["namespace"])) nsj = fn["namespace"];
          lines.push_back(kDsml + " invoke name=\"" + qualified_name(fn["name"].str(), nsj) + "\">\n" +
                          join(params, "\n") + "\n</" + kDsmlBar + " invoke>");
        }
        out += "\n\n" + kCallsOpen + "\n" + join(lines, "\n") + "\n</" + kDsmlBar + " calls>";
      }
      if (!(m.has("wo_eos") && truthy(m["wo_eos"]))) out += kEos;
    } else {
      throw std::runtime_error("Unknown role: " + role);
    }

    // transition tokens, only when the next message is an assistant / latest_reminder turn or this is the last one
    const bool next_asst = !last && (msgs[idx + 1]["role"].str() == "assistant" || msgs[idx + 1]["role"].str() == "latest_reminder");
    if (last || next_asst) {
      const bool has_task = m.has("task") && !m["task"].is_null();
      if (has_task) {
        static const std::pair<const char*, const char*> task_tokens[] = {
            {"action", "<\uFF5Caction\uFF5C>"}, {"query", "<\uFF5Cquery\uFF5C>"}, {"authority", "<\uFF5Cauthority\uFF5C>"},
            {"domain", "<\uFF5Cdomain\uFF5C>"}, {"title", "<\uFF5Ctitle\uFF5C>"}, {"read_url", "<\uFF5Cread_url\uFF5C>"}};
        const std::string task = m["task"].str();
        const char* tok = nullptr;
        for (const auto& [k, t] : task_tokens)
          if (task == k) tok = t;
        if (!tok) throw std::runtime_error("Invalid task: '" + task + "'");
        if (task == "action") out += kAsst + (is_thinking ? "<think>" : "</think>");
        out += tok;
      } else if ((role == "user" || (role == "system" && idx > 0)) && (add_generation_prompt || !last)) {
        out += kAsst;
        out += is_thinking && (!effective_drop || (int)idx >= last_user) ? "<think>" : "</think>";
      }
    }
  }
  return out;
}

// "<｜DSML｜ calls>" blocks -> OpenAI tool calls: invoke name + parameters (string="true" values as text, the rest
// read as JSON, kept as text when they do not parse). rescue_cut: for the final answer, an invoke the model left
// unclosed (the generation stopped or ran out of tokens mid-call) is kept with the parameters it had written, and a
// malformed one is skipped instead of dropping every call after it. Without it (streaming) a call appears whole, only
// at its closing invoke tag, so a partial one never reaches the client as a call.
inline std::vector<chat::ToolCall> parse_tool_calls(const std::string& text, bool rescue_cut = false) {
  std::vector<chat::ToolCall> calls;
  const std::string invoke_close = "</" + kDsmlBar + " invoke>";
  const std::string param_close = "</" + kDsmlBar + " parameter>";
  size_t pos = 0;
  while ((pos = text.find(kInvokeOpen, pos)) != std::string::npos) {
    const size_t ns = pos + kInvokeOpen.size();
    const size_t ne = text.find("\">", ns);
    const size_t ie = text.find(invoke_close, ns);
    // the parameters of this invoke live up to its close; with no close (rescue) they end at the next invoke or the
    // text's end, so a call cut before its </｜DSML｜ invoke> keeps what it wrote
    const size_t next_open = text.find(kInvokeOpen, ns);
    size_t end;
    if (ie != std::string::npos) end = ie;
    else if (rescue_cut && next_open != std::string::npos) end = next_open;
    else if (rescue_cut) end = text.size();
    else break;
    if (ne == std::string::npos || ne > end) {  // the name never closed: no call to be had here
      if (!rescue_cut) break;
      pos = ns;
      continue;
    }
    chat::ToolCall tc;
    tc.name = text.substr(ns, ne - ns);
    size_t p = ne + 2;
    while (p < end) {
      const size_t ps = text.find(kParamOpen, p);
      if (ps == std::string::npos || ps >= end) break;
      const size_t ks = ps + kParamOpen.size();
      const size_t ke = text.find("\" string=\"", ks);
      const size_t ps2 = text.find("\">", ke == std::string::npos ? ke : ke + 10);
      const size_t pe = text.find(param_close, ps);
      if (ke == std::string::npos || ps2 == std::string::npos || pe == std::string::npos || pe > end) break;
      const std::string key = text.substr(ks, ke - ks);
      const bool is_str = text.compare(ke + 10, 4, "true") == 0;
      const std::string val = text.substr(ps2 + 2, pe - ps2 - 2);
      if (is_str) tc.arguments.set(key, Json(val));
      else {
        Json parsed;
        tc.arguments.set(key, Json::try_parse(val, parsed) ? parsed : Json(val));
      }
      p = pe + param_close.size();
    }
    if (!tc.name.empty() || tc.arguments.size()) calls.push_back(std::move(tc));
    pos = ie != std::string::npos ? ie + invoke_close.size() : end;
    if (ie == std::string::npos && end == text.size()) break;  // (the cut call ran to the end, nothing after it)
  }
  return calls;
}

// The server's parser (chat::OutputParserBase): the answer after the prompt's closing think tag, its tool calls as
// DSML blocks. Thinking mode: everything until </think> is the reasoning. Content ends at a calls block (or the
// end-of-sentence token, which the engine stops on); text that could still grow into one of those markers is
// held back until it is known.
class OutputParser : public chat::OutputParserBase {
 public:
  explicit OutputParser(bool thinking) : in_reasoning_(thinking), in_reasoning_start_(thinking) {}

  void update(const std::string& text, bool final, std::string& d_reason, std::string& d_content) override {
    d_reason.clear();
    d_content.clear();
    if (in_reasoning_) {
      const size_t e = text.find("</think>");
      if (e == std::string::npos) {
        const size_t safe = final ? text.size() : hold_back(text, text.size(), "</think>");
        emit(text, reason_end_, std::max(reason_end_, safe), d_reason);
        return;
      }
      emit(text, reason_end_, e, d_reason);
      in_reasoning_ = false;
      content_start_ = e + 8;
      while (content_start_ < text.size() && text[content_start_] == '\n') ++content_start_;
      content_end_ = content_start_;
      if (content_start_ >= text.size() && !final) return;
    }
    if (content_start_ == std::string::npos) content_start_ = content_end_ = 0;
    if (tool_started_) return;
    if (content_end_ == content_start_)
      while (content_end_ < text.size() && (text[content_end_] == '\n' || text[content_end_] == ' ' || text[content_end_] == '\r'))
        ++content_end_;  // (leading whitespace, which may arrive after "</think>" in later tokens)
    content_start_ = content_end_ = std::max(content_start_, content_end_);
    if (content_end_ >= text.size() && !final) return;
    size_t limit = text.size();
    size_t cut = text.find(kCallsOpen, content_start_);
    const size_t eos = text.find(kEos, content_start_);
    if (eos != std::string::npos && (cut == std::string::npos || eos < cut)) cut = eos;
    if (cut != std::string::npos) {
      if (cut == text.find(kCallsOpen, content_start_)) tool_started_ = true;
      limit = cut;
      while (limit > content_end_ && (text[limit - 1] == '\n' || text[limit - 1] == ' ')) --limit;
    } else if (!final) {
      limit = std::min(hold_back(text, text.size(), kCallsOpen), hold_back(text, text.size(), kEos));
    }
    if (limit > content_end_) emit(text, content_end_, limit, d_content);
  }

  std::string reasoning_text(const std::string& text) const override {
    if (!in_reasoning_start_) return "";
    const size_t e = text.find("</think>");
    return chat::trim(text.substr(0, e));
  }
  std::string content_text(const std::string& text) const override {
    size_t s = 0;
    if (in_reasoning_start_) {
      const size_t e = text.find("</think>");
      if (e == std::string::npos) return "";
      s = e + 8;
    }
    std::string c = text.substr(s);
    const size_t cut = std::min(c.find(kCallsOpen), c.find(kEos));
    if (cut != std::string::npos) c = c.substr(0, cut);
    return chat::trim(c);
  }
  std::vector<chat::ToolCall> tool_calls(const std::string& text) const override {
    return parse_tool_calls(after_think(text), true);  // (rescue: a call cut before its close keeps its parameters)
  }
  std::vector<chat::PartialToolCall> partial_tool_calls(const std::string& text, bool) const override {
    std::vector<chat::PartialToolCall> v;
    for (const auto& tc : parse_tool_calls(after_think(text))) {  // (a call appears whole, at its closing invoke tag)
      chat::PartialToolCall c;
      c.name = tc.name;
      c.args = tc.arguments.dump();
      c.done = true;
      v.push_back(std::move(c));
    }
    return v;
  }

 private:
  std::string after_think(const std::string& text) const {
    if (!in_reasoning_start_) return text;
    const size_t e = text.find("</think>");
    return e == std::string::npos ? std::string() : text.substr(e);
  }
  static size_t hold_back(const std::string& text, size_t end, const std::string& tag) {
    for (size_t k = std::min(tag.size() - 1, end); k > 0; --k)
      if (text.compare(end - k, k, tag, 0, k) == 0) return end - k;
    return end;
  }
  static void emit(const std::string& text, size_t& from, size_t to, std::string& out) {
    if (to <= from) return;
    // do not split a UTF-8 sequence, also not one whose last bytes are still to come (a character split over tokens)
    const size_t t = chat::utf8_end(text, from, to);
    if (t <= from) return;  // (the slice holds only the start of a character: it waits for the token that closes it)
    out += text.substr(from, t - from);
    from = t;
  }
  bool in_reasoning_, in_reasoning_start_;
  size_t reason_end_ = 0, content_start_ = std::string::npos, content_end_ = 0;
  bool tool_started_ = false;
};

}  // namespace dschat
