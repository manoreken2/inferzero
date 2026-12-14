// Where serverz looks for zero/kernels and webui (src/find_dir.h): the program's own folder before the current one, an
// explicit --kernels left as given. Builds a temp tree with a zero/kernels next to a fake bin/ and another in a fake
// current folder. No GPU needed.
//   .\build.ps1 tests\test_find_dir.cpp; .\bin\test_find_dir.exe   (ALL OK)
#include "../src/find_dir.h"
#include <chrono>
#include <cstdio>
#include <fstream>

namespace fs = std::filesystem;

static int fails = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++fails;
    printf("FAIL %s\n", what.c_str());
  }
}
static void same(const std::string& got, const fs::path& want, const std::string& what) {
  check(fs::path(got) == want, what + " (got " + got + ", want " + want.string() + ")");
}

int main() {
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path root = fs::temp_directory_path() / ("inferzero-test-find-dir-" + std::to_string(stamp));
  const fs::path pkg = root / "pkg", bin = pkg / "bin", cwd = root / "elsewhere", flat = root / "flat";
  fs::create_directories(bin);
  fs::create_directories(pkg / "zero" / "kernels");
  fs::create_directories(cwd / "zero" / "kernels");
  fs::create_directories(cwd / "webui");
  fs::create_directories(flat / "zero" / "kernels");

  // the program's own (bin/../zero/kernels) wins over the current folder's, which the old order took first
  same(finddir::kernel_dir("zero/kernels", bin, cwd), pkg / "zero" / "kernels", "own folder before the current one");
  same(finddir::find_dir(bin, cwd, "zero/kernels"), pkg / "zero" / "kernels", "find_dir: the same");

  // a layout with the kernels beside the program (flat/zero/kernels, program in flat/): still before the current folder
  same(finddir::kernel_dir("zero/kernels", flat, cwd), flat / "zero" / "kernels", "beside the program before cwd");

  // both of the program's: its parent's first
  fs::create_directories(bin / "zero" / "kernels");
  same(finddir::kernel_dir("zero/kernels", bin, cwd), pkg / "zero" / "kernels", "bin/.. before bin/");
  fs::remove_all(bin / "zero");

  // a dev build run from the checkout root: nothing next to the program, the current folder's is used
  const fs::path lone = root / "lone" / "bin";
  fs::create_directories(lone);
  same(finddir::kernel_dir("zero/kernels", lone, cwd), cwd / "zero" / "kernels", "current folder last");
  same(finddir::kernel_dir("zero/kernels", fs::path(), cwd), cwd / "zero" / "kernels", "program's place unknown: cwd");

  // the program's has no webui: the current folder's
  same(finddir::find_dir(bin, cwd, "webui"), cwd / "webui", "webui from the current folder");

  // a file with the name is not a folder
  { std::ofstream(lone.parent_path() / "webui") << "x"; }
  same(finddir::find_dir(lone, cwd, "webui"), cwd / "webui", "a file named webui is skipped");

  // nowhere: the name as given
  check(finddir::find_dir(lone, root / "empty", "zero/kernels") == "zero/kernels", "not found: the name as given");

  // the other default name
  fs::create_directories(pkg / "kernels");
  same(finddir::kernel_dir("kernels", bin, cwd), pkg / "kernels", "default name 'kernels'");

  // an explicit --kernels is untouched, whatever else exists
  const std::string explicit_dir = (cwd / "zero" / "kernels").string();
  check(finddir::kernel_dir(explicit_dir, bin, cwd) == explicit_dir, "explicit absolute path");
  check(finddir::kernel_dir("my-kernels", bin, cwd) == "my-kernels", "explicit relative path");
  check(finddir::kernel_dir("zero/kernels/", bin, cwd) == "zero/kernels/", "explicit path with a trailing slash");

  std::error_code ec;
  fs::remove_all(root, ec);
  if (fails) {
    printf("%d failed\n", fails);
    return 1;
  }
  printf("ALL OK\n");
  return 0;
}
