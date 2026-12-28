// POST /v1/tools/web_download: a file of any type from a public URL, saved as it is into the chat's folder, or into
// the project's folder when the chat is in one. The web UI's model calls it; the user allows each download first.
//   {"url", "chat_id", "project_id"}                 asks only: reads the headers, saves nothing; the reply:
//                                                    {"filename", "bytes" (-1: not said), "type", "url", ...}
//   {..., "save": true, "filename", "bytes"}         saves what was asked about: newline-delimited JSON,
//                                                    {"got": n, "bytes": N} about once a second, then
//                                                    {"done": {...}} or {"error": "..."}
// The bytes go to a temporary file as they arrive (never the whole file in RAM), moved into place when whole; for a
// chat it is in the data folder, as a chat's own folder is renamed when the chat gets its title. Limits: 4 GB a file,
// 5 GB left free on that disk, 2 at once, 2 hours, 30 s without a byte. Nothing is opened or run; on Windows the file
// is marked as coming from the internet, so Windows warns before running it.
// Addresses as web_fetch's: public hosts and web ports only, on every redirect (tools/web_tools.h).
#pragma once
#include "../src/http.h"
#include "server_files.h"
#include "server_projects.h"
#include "web_tools.h"
#include <atomic>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>

namespace dl {
namespace fs = std::filesystem;
inline constexpr uint64_t kMax = 4ull << 30;       // (the largest file)
inline constexpr uint64_t kKeepFree = 5ull << 30;  // (left free on the disk)
inline constexpr int kTotalMs = 2 * 3600 * 1000, kStallMs = 30000;
inline const char* const kTmp = ".iz-download-";

inline std::string size_text(uint64_t b) {
  char t[32];
  if (b >= 1ull << 30) snprintf(t, sizeof t, "%.1f GB", b / 1073741824.0);
  else snprintf(t, sizeof t, "%.1f MB", b / 1048576.0);
  return t;
}
// the name it is saved under: the server's or the URL's, made safe, with an extension from its type when it has none
inline std::string file_name(const std::string& raw, const std::string& kind, bool project) {
  std::string n = files::safe_name(raw.empty() ? "download" : raw);
  if (files::ext_of(n).empty() && !kind.empty()) n += "." + (kind == "text" ? std::string("txt") : kind);
  // (a project's AGENTS.md / CLAUDE.md are its instructions to the model: a downloaded one is never taken for them)
  if (const std::string l = files::lower(n); project && (l == "agents.md" || l == "claude.md")) n = "downloaded " + n;
  return n;
}
// files Explorer acts on when it only shows their folder (a link's icon fetched from another computer): not saved
inline bool refused_name(const std::string& name) {
  static const std::set<std::string> ext = {"lnk", "url", "scf", "library-ms", "searchconnector-ms"};
  return ext.count(files::ext_of(name)) > 0 || files::lower(name) == "desktop.ini";
}
inline bool program(const std::string& name) {
  static const std::set<std::string> ext = {
      "exe", "msi", "msix", "appx", "com", "scr", "pif", "cpl", "dll", "sys", "bat", "cmd", "ps1", "psm1", "vbs",
      "vbe", "js", "jse", "wsf", "wsh", "hta", "reg", "jar", "apk", "sh", "run", "deb", "rpm", "appimage"};
  return ext.count(files::ext_of(name)) > 0;
}
// why a file of n bytes (-1: not said) may not be saved in dir; "" when it may
inline std::string no_room(const fs::path& dir, int64_t n) {
  if (n > (int64_t)kMax) return "the file is " + size_text((uint64_t)n) + ": at most " + size_text(kMax);
  std::error_code ec;
  const auto disk = fs::space(dir, ec);
  if (ec) return "the free disk space of " + dir.string() + " cannot be read: " + ec.message();
  const uint64_t avail = (uint64_t)disk.available, need = n > 0 ? (uint64_t)n : 0;
  if (avail < kKeepFree + need)
    return "not enough disk space: " + size_text(avail) + " free, and " + size_text(kKeepFree) + " must stay free" +
           (n > 0 ? " after the file's " + size_text(need) : std::string());
  return "";
}
// temporary files a crash or a power cut left behind (nothing written for an hour)
inline void sweep(const fs::path& dir) {
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    std::error_code e2;
    if (e.path().filename().string().rfind(kTmp, 0) != 0 || !e.is_regular_file(e2)) continue;
    const auto t = e.last_write_time(e2);
    if (!e2 && fs::file_time_type::clock::now() - t > std::chrono::hours(1)) fs::remove(e.path(), e2);
  }
}
inline std::atomic<int>& running() {
  static std::atomic<int> n{0};
  return n;
}

// on: the web tools' switch (--no-web-tools); kind_of(content type, name): server.cpp's web_kind; name_of(page): its
// web_file_name
template <class KindFn, class NameFn>
void web_download(const HttpRequest& rq, HttpResponse& rs, bool on, KindFn&& kind_of, NameFn&& name_of) {
  auto fail = [&](int st, const std::string& m) {
    Json er = Json::object(), r = Json::object();
    er.set("message", m);
    r.set("error", er);
    rs.send(st, "application/json", r.dump());
  };
  if (!on) return fail(404, "web tools are off (--no-web-tools)");
  Json in;
  if (!Json::try_parse(rq.body, in) || !in.is_object()) return fail(400, "invalid JSON body");
  const std::string url = in["url"].str(), chat = in["chat_id"].str(), pid = in["project_id"].str();
  if (url.empty()) return fail(400, "url required");
  proj::Project project;
  const bool in_project = !pid.empty();
  if (in_project) {
    if (!rq.local_peer) return fail(403, "a project's files are only for this computer");
    if (!memo::valid_project(pid) || !proj::find(pid, project)) return fail(404, "no project " + pid);
  } else if (!files::valid_id(chat)) return fail(400, "chat_id (or project_id) required: the file is saved there");
  const bool save = in["save"].is_bool() && in["save"].as_bool();
  const std::string want = in["filename"].str();
  const int64_t want_bytes = in["bytes"].as_int(-1);
  if (save && want.empty()) return fail(400, "filename required: the name the first call answered");

  struct Slot {
    bool in = false;
    ~Slot() { if (in) --running(); }
  } slot;
  if (save) {
    if (++running() > 2) {
      --running();
      return fail(429, "two downloads are running already; try again when one ends");
    }
    slot.in = true;
  }
  const fs::path dir = in_project ? fs::path(project.folder) : fs::path(app_dir());  // (the temporary file's)
  if (std::string why = no_room(dir, -1); !why.empty()) return fail(507, why);

  static std::atomic<uint64_t> seq{0};
  fs::path tmp;
  std::ofstream out;
  struct Cleanup {  // (stopped, failed or thrown: no part of a file stays)
    fs::path& tmp;
    std::ofstream& out;
    ~Cleanup() {
      std::error_code ec;
      if (out.is_open()) out.close();
      if (!tmp.empty()) fs::remove(tmp, ec);
    }
  } cleanup{tmp, out};
  files::Fnv hash;
  uint64_t got = 0, checked = 0;
  std::string name, why;  // (why: refused or stopped by us)
  int why_status = 502;
  auto refuse = [&](int st, const std::string& m) {
    why_status = st, why = m;
    return (size_t)0;
  };
  auto last = std::chrono::steady_clock::now();
  int64_t length = -1;
  auto progress = [&] {
    Json p = Json::object();
    p.set("got", (double)got);
    p.set("bytes", (double)length);
    return rs.write(p.dump() + "\n");
  };
  webt::Stream stream;
  stream.stall_ms = kStallMs;
  stream.write = [&](const char* d, size_t n) {
    out.write(d, (std::streamsize)n);
    if (!out) return refuse(507, "the file could not be written (the disk is full, or it was refused)"), false;
    hash.add(d, n);
    got += n;
    if (got - checked >= 64u << 20) {
      checked = got;
      if (const std::string w = no_room(dir, -1); !w.empty()) return refuse(507, "stopped: " + w), false;
    }
    if (const auto now = std::chrono::steady_clock::now(); now - last > std::chrono::milliseconds(700)) {
      last = now;
      if (!progress() || rs.client_gone()) return refuse(499, "stopped"), false;
    }
    return true;
  };
  // (decided from the headers, before any of the body is read)
  auto decide = [&](const webt::Page& h, bool& whole) -> size_t {
    if (h.status != 200) return 0;
    whole = true;
    length = h.length;
    name = file_name(name_of(h), kind_of(h.content_type, name_of(h)), in_project);
    if (refused_name(name)) return refuse(415, name + ": shortcut files are not downloaded");
    if (std::string w = no_room(dir, length); !w.empty()) return refuse(length > (int64_t)kMax ? 413 : 507, w);
    if (!save) return 0;
    if (name != want || (want_bytes >= 0 && length >= 0 && length != want_bytes))
      return refuse(409, "the link now gives another file (" + name +
                             (length >= 0 ? ", " + size_text((uint64_t)length) : "") +
                             ") than the one allowed: not downloaded");
    sweep(dir);
    tmp = dir / (kTmp + std::to_string(plat::process_id()) + "-" + std::to_string(++seq) + ".tmp");
    out.open(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return refuse(500, "cannot write into " + dir.string());
    rs.begin_stream("application/x-ndjson");
    progress();
    return (size_t)kMax;
  };
  const webt::Page pg =
      webt::get(url, (size_t)kMax, save ? kTotalMs : kStallMs, "en-US,en;q=0.9", "*/*", decide, &stream);
  // (an error after the stream began goes into it; before, an ordinary error reply)
  auto stop = [&](int st, const std::string& m) {
    if (!rs.streaming()) return fail(st, m);
    Json e = Json::object();
    e.set("error", m);
    rs.write(e.dump() + "\n");
    rs.sse_end();
  };
  if (!why.empty()) return stop(why_status, why);
  if (!pg.error.empty()) return stop(502, pg.error);
  if (pg.status != 200) return stop(502, "HTTP " + std::to_string(pg.status) + " from " + pg.url);
  if (!save) {
    Json r = Json::object();
    r.set("filename", name);
    r.set("bytes", (double)length);
    r.set("type", pg.content_type.substr(0, pg.content_type.find(';')));
    r.set("url", pg.url);
    r.set("program", program(name));
    r.set("folder", in_project ? project.folder : std::string());
    return rs.send(200, "application/json", r.dump());
  }
  if (pg.cut || pg.too_big) return stop(413, "the file is larger than " + size_text(kMax) + ": not saved");
  if (pg.timed_out || (length >= 0 && got != (uint64_t)length))
    return stop(504, "the file did not arrive whole (" + size_text(got) +
                         (length >= 0 ? " of " + size_text((uint64_t)length) : "") +
                         "; the connection stopped): not saved");
  out.close();
  if (!out) return stop(507, "the file could not be written (the disk is full, or it was refused)");
#ifdef _WIN32
  {  // (the mark a browser puts on a download: Windows asks before it runs one, Office opens it read-only. A disk
     //  without such marks, FAT or a cloud drive, saves the file all the same)
    std::ofstream mark(fs::path(tmp.wstring() + L":Zone.Identifier"), std::ios::binary);
    mark << "[ZoneTransfer]\r\nZoneId=3\r\n";
  }
#endif
  Json f = Json::object();
  try {
    if (in_project) {
      const std::string fn = files::Store::free_name(dir, name);
      std::error_code ec;
      fs::rename(tmp, dir / fn, ec);
      if (ec) throw std::runtime_error("cannot save " + fn + ": " + ec.message());
      f.set("object", "project_file");
      f.set("file_id", "project:" + project.id + "/" + fn);
      f.set("filename", fn);
      f.set("bytes", (double)got);
      f.set("kind", files::kind_of(fn));
      f.set("folder", project.folder);
    } else {
      const files::Info i = files::store().take(tmp, name, hash.id(), got, chat);
      f = files::info_json(i);
      f.set("file_id", i.id);
    }
  } catch (const std::exception& e) {
    return stop(500, e.what());
  }
  tmp.clear();
  f.set("source", pg.url);
  Json d = Json::object();
  d.set("done", f);
  rs.write(d.dump() + "\n");
  rs.sse_end();
}
}  // namespace dl
