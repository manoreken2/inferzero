// app_dir and its kernel cache, log and GPU-hang marker paths keep a UTF-8 directory intact.
// This is a CPU-only test; it does not initialize a GPU runtime.
#include "../src/log.h"
#include "../src/server_log.h"
#include "../src/kcache.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

int main() {
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path root = fs::temp_directory_path() / ("inferzero-test-app-dir-" + std::to_string(stamp));
  const fs::path data = root / u8"данные-猫";
#ifdef _WIN32
  _wputenv_s(L"ARC_DATA_DIR", data.c_str());
#else
  setenv("ARC_DATA_DIR", data.c_str(), 1);
#endif
  const fs::path actual = app_dir();
  if (actual != fs::absolute(data)) return 1;

  const fs::path cache = kcache_dir(actual / "kernels", "test-driver");
  fs::create_directories(cache);
  const fs::path cache_file = cache / "0123456789abcdef.bin";
  std::ofstream(cache_file, std::ios::binary) << "cache";
  if (!fs::is_regular_file(cache_file)) return 2;

  const fs::path log = slog::default_dir() / "server.log";
  fs::create_directories(log.parent_path());
  FILE* log_file = plat::fopen_path(log, "wb");
  if (!log_file) return 3;
  fclose(log_file);
  if (!fs::is_regular_file(log)) return 4;

  if (!gpufail::write_marker(gpufail::Hang, "cpu-test")) return 5;
  const fs::path marker = actual / "gpu_hang.txt";
  if (!fs::is_regular_file(marker)) return 6;

  const fs::path ascii("inferzero-test-plain");
  const fs::path ascii_sessions(ascii.string() + "/zero/sessions");
  const fs::path ascii_prefix(ascii.string() + "/zero/prefix");
  const fs::path ascii_context(ascii.string() + "/zero/ctx-auto.txt");
  if (ascii_sessions != ascii / "zero" / "sessions") return 7;
  if (ascii_prefix != ascii / "zero" / "prefix") return 8;
  if (ascii_context != ascii / "zero" / "ctx-auto.txt") return 9;

  const std::string expected = "server.log";
  const std::string got = log.filename().string();
  if (got != expected) return 10;
  std::error_code ec;
  fs::remove_all(root, ec);
  puts("test_app_dir: all passed");
  return 0;
}
