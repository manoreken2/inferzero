// CPU-only, offline checks of tools/server_download.h and what it added to the file store: the names a download may
// get, the size limits, the id of bytes that arrive in parts, and a finished file moved into its chat's folder. The
// data folder is one in the temp folder, removed at the end. With --online URL it also asks for a file's headers.
#include "../tools/server_download.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

static int fails = 0;
static void check(const char* name, bool ok, const std::string& got = "") {
  printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name, ok || got.empty() ? "" : "  got: ", ok ? "" : got.c_str());
  fails += !ok;
}
namespace fs = std::filesystem;
static void write(const fs::path& p, const std::string& s) { std::ofstream(p, std::ios::binary) << s; }

int main(int argc, char** argv) {
  const fs::path data = fs::temp_directory_path() / ("iz-test-download-" + std::to_string(plat::process_id()));
  fs::create_directories(data);
#ifdef _WIN32
  _wputenv_s(L"ARC_DATA_DIR", data.c_str());
#else
  setenv("ARC_DATA_DIR", data.c_str(), 1);
#endif
  {
    check("a path in the name stays out", dl::file_name("../../x/evil.zip", "", false).find_first_of("/\\") ==
                                              std::string::npos, dl::file_name("../../x/evil.zip", "", false));
    check("no name", dl::file_name("", "pdf", false) == "download.pdf", dl::file_name("", "pdf", false));
    check("a project's instructions are not replaced", dl::file_name("Agents.md", "", true) == "downloaded Agents.md");
    check("a chat's AGENTS.md keeps its name", dl::file_name("AGENTS.md", "", false) == "AGENTS.md");
    check("shortcuts refused",
          dl::refused_name("a.LNK") && dl::refused_name("Desktop.ini") && dl::refused_name("x.url"));
    // (a dot or a space at the end: Windows drops them when it saves the file)
    for (const char* n : {"evil.lnk.", "evil.url ", "evil.lnk. .", "desktop.ini.", "Desktop.ini .."})
      check((std::string("refused: \"") + n + "\"").c_str(), dl::refused_name(dl::file_name(n, "", false)));
    for (const char* n : {"AGENTS.md.", "claude.md ", "AGENTS.md. ."})
      check((std::string("instructions not replaced: \"") + n + "\"").c_str(),
            dl::file_name(n, "", true).rfind("downloaded ", 0) == 0, dl::file_name(n, "", true));
    check("a program all the same", dl::program(dl::file_name("setup.exe.", "", false)));
    const std::string cut = files::safe_name(std::string(79, 'a') + ".. and more of a long name");
    check("no dot at the end after the cut", cut == std::string(79, 'a'), cut);
    check("others not", !dl::refused_name("a.zip") && !dl::refused_name("setup.exe"));
    check("programs marked", dl::program("Setup.EXE") && dl::program("a.ps1") && !dl::program("a.zip"));
    check("over 4 GB refused", dl::no_room(data, (int64_t)dl::kMax + 1).find("at most 4.0 GB") != std::string::npos);
    const std::string gone = dl::no_room(data / "gone", 1);
    check("an unreadable disk is not called full", gone.find("cannot be read") != std::string::npos, gone);
  }
  {
    files::Fnv a, b;
    a.add("hello world", 11);
    b.add("hello", 5);
    b.add(" world", 6);
    check("an id in parts", a.id() == b.id() && a.id() == "e1d7a701437f78f9", a.id() + " / " + b.id());
  }
  const std::string chat = "c1234567890ab";
  files::Store& st = files::store();
  const fs::path dir = app_dir();
  auto take = [&](const std::string& bytes, const std::string& name) {
    const fs::path tmp = dir / (std::string(dl::kTmp) + "t.tmp");
    write(tmp, bytes);
    files::Fnv h;
    h.add(bytes.data(), bytes.size());
    const files::Info i = st.take(tmp, name, h.id(), bytes.size(), chat);
    check("no temporary file left", !fs::exists(tmp));
    return i;
  };
  {
    const files::Info a = take("one", "a.bin"), again = take("one", "other.bin"), b = take("two", "a.bin");
    check("saved", fs::file_size(fs::path(a.path)) == 3 && a.name == "a.bin", a.path);
    check("the same bytes: the same file", again.path == a.path, again.path);
    check("another file of that name", b.name == "a (2).bin", b.name);
    files::Info g;
    check("found by its id", st.get(b.id, g) && g.path == b.path);
  }
  {
    const fs::path stale = dir / (std::string(dl::kTmp) + "1-1.tmp"), fresh = dir / (std::string(dl::kTmp) + "1-2.tmp");
    write(stale, "x");
    write(fresh, "x");
    fs::last_write_time(stale, fs::file_time_type::clock::now() - std::chrono::hours(2));
    dl::sweep(dir);
    check("a crash's part of a file removed", !fs::exists(stale));
    check("a running download's kept", fs::exists(fresh));
  }
  {  // (the address checks are get()'s own, with a stream too)
    webt::Stream s;
    bool wrote = false;
    s.write = [&](const char*, size_t) { return wrote = true; };
    const webt::Page p = webt::get("http://127.0.0.1:9/x", 1 << 20, 2000, "en", "*/*", {}, &s);
    check("this computer refused", !p.error.empty() && !wrote, p.error);
  }
  if (argc > 2 && std::string(argv[1]) == "--online") {
    webt::Stream s;
    size_t n = 0;
    s.write = [&](const char*, size_t k) { n += k; return true; };
    const webt::Page p = webt::get(argv[2], 1 << 20, 30000, "en", "*/*", {}, &s);
    printf("online: HTTP %d, %zu bytes, Content-Length %lld %s\n", p.status, n, (long long)p.length, p.error.c_str());
    check("its length is what arrived", p.status == 200 && p.body.empty() && p.length == (int64_t)n);
  }
  std::error_code ec;
  fs::remove_all(data, ec);
  printf(fails ? "test_web_download: %d FAILED\n" : "test_web_download: all passed\n", fails);
  return fails ? 1 : 0;
}
