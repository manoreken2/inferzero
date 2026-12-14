// Asks a running server the tasks of bench/task_gen.cpp over the normal API and writes one answer file a task
// (docs/design-task-tests.md). It only writes text: nothing the model wrote is built or run here; that is
// bench/task_score.sh's work, in a closed box.
//   task_run TASKS_DIR ANSWERS_DIR [--host 127.0.0.1] [--port 8080] [--turns 1] [--max-tokens 4096] [--model NAME]
// A task whose answer file is there already is skipped, so a run that was stopped goes on where it ended. An answer
// file holds the server's replies as they came ("turns"). With --turns above 1 every tool call gets a neutral
// "received", never whether the edit applied, until a reply has no call or the turns are used up.
#include "../src/platform_net.h"
#include "../src/json.h"
#include "../src/log.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;
using std::string;

static string slurp(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p.string());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// One POST with a JSON body; the reply's body. Throws on a broken connection or a status other than 200
static string post(const string& host, int port, const string& path, const string& body) {
  addrinfo hints{}, *list = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &list) != 0)
    throw std::runtime_error("no such host: " + host);
  plat::socket_t s = plat::kNoSocket;
  for (const addrinfo* a = list; a && s == plat::kNoSocket; a = a->ai_next) {
    s = plat::sock_open(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (s != plat::kNoSocket && !plat::sock_connect(s, a->ai_addr, (size_t)a->ai_addrlen)) {
      plat::sock_close(s);
      s = plat::kNoSocket;
    }
  }
  freeaddrinfo(list);
  if (s == plat::kNoSocket) throw std::runtime_error("no server at " + host + ":" + std::to_string(port));
  string req = "POST " + path + " HTTP/1.1\r\nHost: " + host + "\r\nContent-Type: application/json\r\n"
               "Connection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  string in;
  bool sent = true;
  for (size_t at = 0; at < req.size() && sent;) {
    const int n = plat::sock_send(s, req.data() + at, (int)std::min<size_t>(req.size() - at, 1 << 20));
    sent = n > 0;
    at += sent ? (size_t)n : 0;
  }
  std::vector<char> buf(1 << 16);
  size_t head = string::npos, want = string::npos;
  while (sent) {
    const int n = plat::sock_recv(s, buf.data(), (int)buf.size());
    if (n <= 0) break;
    in.append(buf.data(), (size_t)n);
    if (head == string::npos && (head = in.find("\r\n\r\n")) != string::npos) {
      string h = in.substr(0, head);
      std::transform(h.begin(), h.end(), h.begin(), [](unsigned char c) { return (char)tolower(c); });
      const size_t cl = h.find("content-length:");
      if (cl != string::npos) want = head + 4 + (size_t)std::stoull(h.substr(cl + 15));
    }
    if (want != string::npos && in.size() >= want) break;
  }
  plat::sock_close(s);
  if (head == string::npos || (want != string::npos && in.size() < want))
    throw std::runtime_error("the connection broke");
  const string reply = in.substr(head + 4);
  if (in.compare(0, 5, "HTTP/") != 0 || in.substr(in.find(' ') + 1, 3) != "200")
    throw std::runtime_error("the server answered " + in.substr(0, in.find('\r')) + " " + reply.substr(0, 400));
  return reply;
}

static Json text_field(const char* about) {
  Json j = Json::object();
  j.set("type", "string");
  j.set("description", about);
  return j;
}

static Json tool(const char* name, const char* about, const std::vector<std::pair<string, const char*>>& fields) {
  Json props = Json::object(), required = Json::array(), params = Json::object();
  Json f = Json::object(), t = Json::object();
  for (const auto& [k, d] : fields) props.set(k, text_field(d)), required.push(k);
  params.set("type", "object");
  params.set("properties", props);
  params.set("required", required);
  params.set("additionalProperties", false);
  f.set("name", name);
  f.set("description", about);
  f.set("parameters", params);
  t.set("type", "function");
  t.set("function", f);
  return t;
}

static int usage() {
  zlog::eprintf("usage: task_run TASKS_DIR ANSWERS_DIR [--host 127.0.0.1] [--port 8080] [--turns 1]\n"
                "                [--max-tokens 4096] [--model NAME]\n");
  return 1;
}

int main(int argc, char** argv) {
  try {
    if (argc < 3 || argv[1][0] == '-') return usage();
    const fs::path tasks = argv[1], answers = argv[2];
    string host = "127.0.0.1", model;
    int port = 8080, turns = 1, max_tokens = 4096;
    for (int i = 3; i < argc; i += 2) {
      if (i + 1 >= argc) return usage();
      const string a = argv[i], v = argv[i + 1];
      if (a == "--host") host = v;
      else if (a == "--port") port = std::stoi(v);
      else if (a == "--turns") turns = std::clamp(std::stoi(v), 1, 8);
      else if (a == "--max-tokens") max_tokens = std::max(1, std::stoi(v));
      else if (a == "--model") model = v;
      else return usage();
    }
    if (!plat::net_init()) throw std::runtime_error("the network library does not start");
    std::vector<fs::path> list;
    for (const auto& e : fs::directory_iterator(tasks))
      if (fs::exists(e.path() / "task.json")) list.push_back(e.path());
    std::sort(list.begin(), list.end());
    if (list.empty()) throw std::runtime_error("no tasks in " + tasks.string());
    fs::create_directories(answers);
    Json tools = Json::array();
    tools.push(tool("replace_text", "Replaces one piece of text in a file. old_text must be in the file exactly once.",
                    {{"path", "the file"}, {"old_text", "the text to replace, exactly as it is in the file"},
                     {"new_text", "the text that takes its place"}}));
    tools.push(tool("new_file", "Writes a file that does not exist yet.",
                    {{"path", "the file"}, {"text", "its content"}}));
    size_t open = 0;
    for (const fs::path& t : list) open += !fs::exists(answers / (t.filename().string() + ".json"));
    printf("%zu tasks, %zu to do\n", list.size(), open);
    size_t done = 0;
    double total_s = 0;
    for (const fs::path& t : list) {
      const string id = t.filename().string();
      const fs::path out = answers / (id + ".json");
      if (fs::exists(out)) continue;
      const Json task = Json::parse(slurp(t / "task.json"));
      Json msgs = Json::array(), user = Json::object(), replies = Json::array();
      user.set("role", "user");
      user.set("content", task["prompt"]);
      msgs.push(user);
      const auto t0 = std::chrono::steady_clock::now();
      int64_t prompt_n = 0, gen_n = 0;
      double prompt_ms = 0, gen_ms = 0;
      size_t calls = 0;
      for (int k = 0; k < turns; ++k) {
        Json q = Json::object(), think = Json::object();
        think.set("enable_thinking", false);
        if (!model.empty()) q.set("model", model);
        q.set("messages", msgs);
        q.set("tools", tools);
        q.set("temperature", 0);
        q.set("max_tokens", max_tokens);
        q.set("stream", false);
        q.set("cache_prompt", false);  // (every prompt computed in full: nothing of the last task's is reused)
        q.set("chat_template_kwargs", think);
        const Json r = Json::parse(post(host, port, "/v1/chat/completions", q.dump()));
        const Json& m = r["choices"][0]["message"];
        if (!m.is_object()) throw std::runtime_error(id + ": a reply without a message");
        if (r["timings"]["cache_n"].as_int(-1) != 0)
          throw std::runtime_error(id + ": the server reused a part of an earlier prompt (timings.cache_n is not 0)");
        prompt_n += r["timings"]["prompt_n"].as_int(), gen_n += r["timings"]["predicted_n"].as_int();
        prompt_ms += r["timings"]["prompt_ms"].as_number(), gen_ms += r["timings"]["predicted_ms"].as_number();
        replies.push(r);
        const size_t n = m["tool_calls"].size();
        calls += n;
        if (!n) break;
        msgs.push(m);
        for (const Json& c : m["tool_calls"].items()) {
          Json got = Json::object();
          got.set("role", "tool");
          got.set("tool_call_id", c["id"]);
          got.set("content", "received");
          msgs.push(got);
        }
      }
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      Json a = Json::object();
      a.set("id", id);
      a.set("max_turns", turns);
      a.set("seconds", s);
      a.set("turns", replies);
      // (written beside it and renamed: a run stopped here leaves no half file that looks like an answer)
      const fs::path part = answers / (id + ".part");
      {
        std::ofstream f(part, std::ios::binary);
        f << a.dump() << "\n";
        if (!f) throw std::runtime_error("cannot write " + part.string());
      }
      fs::rename(part, out);
      ++done;
      total_s += s;
      printf("%zu/%zu %s: prompt %lld tokens in %.1f s, answer %lld in %.1f s, %zu calls, %zu turns\n", done, open,
             id.c_str(), (long long)prompt_n, prompt_ms / 1000, (long long)gen_n, gen_ms / 1000, calls, replies.size());
      if (done == 5 && open > 5)
        printf("about %.0f minutes for the other %zu\n", total_s / 5 * (double)(open - 5) / 60, open - 5);
      fflush(stdout);
    }
    printf("done: %zu tasks in %.1f minutes\n", done, total_s / 60);
    return 0;
  } catch (const std::exception& e) {
    zlog::eprintf("task_run: %s\n", e.what());
    return 1;
  }
}
