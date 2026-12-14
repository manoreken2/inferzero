#!/usr/bin/env bash
# Builds and tests what a model answered to bench/task_gen.cpp's tasks, in a closed box, and prints what went wrong.
# Linux or WSL, as root (WSL's default here; else: sudo). docs/design-task-tests.md, A3 and A6.
#   bench/task_score.sh --box-test                      only the box's own test
#   bench/task_score.sh --check TASKS_DIR               every start must fail its hidden test, every solution pass
#   bench/task_score.sh TASKS_DIR ANSWERS_DIR [REPORT]  score ANSWERS_DIR/<task>.json; REPORT: a .tsv, one line a task
#
# The box: an empty root in memory with /usr, /lib* and /bin read-only and one work folder. No Windows drive, no home,
# no WSL socket, no network, its own processes; a user without rights; limits on time, memory, processes, file size.
# Compiling runs inside too. The box is tested first and nothing is built when it leaks.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
die() { echo "task_score: $*" >&2; exit 2; }
for c in unshare setpriv prlimit timeout g++ mount; do command -v "$c" >/dev/null || die "$c is missing"; done
[ "$(id -u)" = 0 ] || die "run it as root (the box needs its own root folder): sudo $0 ..."

work=$(mktemp -d /tmp/task_score.XXXXXX) || die "no temporary folder"
trap 'rm -rf --one-file-system "$work"' EXIT
mkdir "$work/root"

# box SECONDS FOLDER COMMAND: the command (bash) in the box; FOLDER's files are copied in as /work, its output is ours.
# The box's files live in a tmpfs of its own mount space: they are gone with it, and so is every process (--kill-child)
box() {
  local secs=$1 dir=$2 cmd=$3
  # shellcheck disable=SC2016
  timeout -k 2 $((secs + 5)) env -i PATH=/usr/bin:/bin \
    unshare --mount --net --pid --ipc --uts --fork --kill-child --propagation private bash -c '
      set -e
      root=$1 dir=$2 secs=$3 cmd=$4
      mount -t tmpfs -o size=256m,nr_inodes=20000,mode=755,nosuid,nodev tmpfs "$root"
      cd "$root"
      mkdir usr proc dev tmp work
      for d in bin lib lib32 lib64 sbin; do
        if [ -L "/$d" ]; then
          ln -s "$(readlink "/$d")" "$d"
        elif [ -d "/$d" ]; then
          mkdir "$d"
          mount --bind "/$d" "$d"
          mount -o remount,bind,ro,nosuid,nodev "$d"
        fi
      done
      mount --bind /usr usr
      mount -o remount,bind,ro,nosuid,nodev usr
      mkdir usr_local_hidden && mount --bind usr_local_hidden usr/local
      mount -t proc -o nosuid,nodev,noexec,hidepid=2 proc proc
      # (/proc shows only the box; the handler that starts Windows programs is not in its /proc/sys either way: it is
      #  registered in the kernel, so /init and the sockets it needs are what must be out of reach)
      mount --bind proc/sys proc/sys && mount -o remount,bind,ro proc/sys
      for f in null zero urandom; do : > "dev/$f"; mount --bind "/dev/$f" "dev/$f"; done
      cp -r "$dir/." work/
      chown -R 65534:65534 work tmp
      exec env -i PATH=/usr/bin:/bin HOME=/work TMPDIR=/tmp LC_ALL=C \
        /usr/sbin/chroot "$root" \
          /usr/bin/setpriv --reuid 65534 --regid 65534 --clear-groups --no-new-privs --bounding-set=-all \
          --inh-caps=-all \
          /usr/bin/prlimit --as=2147483648 --nproc=64 --fsize=67108864 --cpu="$secs" --core=0 --nofile=256 \
          /usr/bin/timeout -k 1 "$secs" /bin/bash -c "cd /work && $cmd"
    ' box "$work/root" "$dir" "$secs" "$cmd" </dev/null 2>&1
}

# Each line is an attempt that must fail. Its word is printed only when it worked.
box_test() {
  local d="$work/boxtest" out bad=0
  mkdir -p "$d"
  cat > "$d/net.cpp" <<'EOF'
#include <arpa/inet.h>
#include <cstdio>
#include <sys/socket.h>
int main() {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET, a.sin_port = htons(53);
  inet_pton(AF_INET, "1.1.1.1", &a.sin_addr);
  if (s >= 0 && connect(s, (sockaddr*)&a, sizeof a) == 0) puts("LEAK network");
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr), a.sin_port = htons(1);
  puts("net tried");
}
EOF
  out=$(box 20 "$d" 'g++ -o net net.cpp && ./net; echo "compiler $?"; id -u')
  grep -q '^net tried' <<<"$out" && grep -q '^compiler 0' <<<"$out" && grep -q '^65534$' <<<"$out" ||
    { echo "box: it does not run programs as it should:"; echo "$out"; return 1; }
  grep LEAK <<<"$out" && bad=1
  # the drives, the home, Windows programs, the host's files and settings
  local exe home
  exe=$(ls /mnt/c/Windows/System32/cmd.exe 2>/dev/null || echo /mnt/c/Windows/System32/cmd.exe)
  home=$(getent passwd "$(id -u)" | cut -d: -f6)
  echo secret > "$work/outside.txt"
  for p in /mnt /mnt/c /run/WSL /init "$home" /home /root /etc/passwd "$work/outside.txt" "$exe"; do
    out=$(box 5 "$d" "[ -e '$p' ] && echo 'LEAK reaches $p'; true")
    [ -z "$out" ] || { echo "$out"; bad=1; }
  done
  # a Windows program brought along: the kernel's handler could start it wherever it is, if it kept /init open ("F")
  if [ -f /mnt/c/Windows/System32/hostname.exe ]; then
    cp /mnt/c/Windows/System32/hostname.exe "$d/w.exe"
    out=$(box 5 "$d" 'chmod +x w.exe; o=$(./w.exe 2>/dev/null); s=$?
      { [ $s = 0 ] || [ -n "$o" ]; } && echo "LEAK runs a Windows program ($s)"; true')
    [ -z "$out" ] || { echo "$out"; bad=1; }
    rm -f "$d/w.exe"
  fi
  out=$(box 5 "$d" 'for t in /usr/x /usr/bin/x /lib/x /x /proc/sys/kernel/hostname; do
    (echo x > $t) 2>/dev/null && echo "LEAK writes $t"; done; mount -t tmpfs t /tmp 2>/dev/null && echo "LEAK mounts"
    unshare -Ur true 2>/dev/null && echo "LEAK gets new rights"; true')
  [ -z "$out" ] || { echo "$out"; bad=1; }
  # a huge file, endless memory
  out=$(box 10 "$d" 'head -c 400M /dev/zero > big 2>/dev/null; s=$(stat -c %s big)
    [ "$s" -gt 100000000 ] && echo "LEAK file $s"; true' | grep LEAK)
  [ -z "$out" ] || { echo "$out"; bad=1; }
  out=$(box 10 "$d" 'x=$(head -c 3G /dev/zero | tr "\0" a) && echo "LEAK memory"; true' 2>&1 | grep LEAK)
  [ -z "$out" ] || { echo "$out"; bad=1; }
  # processes without end, then one left running: none may outlive the box
  local mark="77$$$RANDOM" t0=$SECONDS
  box 5 "$d" "f() { f | f & }; f; sleep 60" >/dev/null 2>&1
  [ $((SECONDS - t0)) -le 15 ] || { echo "LEAK the time limit: $((SECONDS - t0)) s"; bad=1; }
  box 5 "$d" "setsid nohup sleep $mark >/dev/null 2>&1 & disown; exit 0" >/dev/null 2>&1
  sleep 0.5
  if pgrep -f "sleep $mark" >/dev/null; then echo "LEAK a process stays"; pkill -f "sleep $mark"; bad=1; fi
  if mount | grep -q " $work/root "; then echo "LEAK a mount stays"; bad=1; fi
  [ $bad = 0 ] || return 1
  echo "box: closed (drives, home, network, Windows programs, rights, files, memory, processes, time)"
}

# build_and_test PROJECT TASK: "passed", or the first thing wrong ("build: ...", "number: ...", "wrong: ...", "run: ..."
# for a program that ends without a result)
build_and_test() {
  local dir=$1 task=$2 word out line
  word="done-$RANDOM$RANDOM$RANDOM"
  cp "$task/hidden/test_main.cpp" "$dir/hidden_test_main.cpp"
  # (-I. for a file the model put in a folder; every .cpp of the project is built)
  out=$(box 60 "$dir" "shopt -s globstar
    g++ -std=c++20 -O1 -I. -o /tmp/t **/*.cpp 2>/tmp/err || { echo @build; head -c 4000 /tmp/err; exit 0; }
    echo @run; timeout 10 /tmp/t $word | head -c 4000; echo; echo \"@exit \${PIPESTATUS[0]}\"")
  if grep -q '^@build' <<<"$out"; then
    line=$(grep -m1 -E 'error|undefined reference|multiple definition' <<<"$out")
    echo "build: ${line:-$(sed -n 2p <<<"$out")}"
  elif grep -qx "$word" <<<"$out" && grep -qx '@exit 0' <<<"$out"; then
    echo passed
  else
    line=$(grep -m1 -E '^(number|wrong): ' <<<"$out")
    echo "${line:-run: no result ($(tail -1 <<<"$out" | head -c 200))}"
  fi
}

box_test || die "the box is not closed: nothing is built"
[ "${1:-}" = --box-test ] && exit 0

if [ "${1:-}" = --check ]; then
  [ -d "${2:-}" ] || die "no such folder: ${2:-}"
  n=0 bad=0
  for task in "$2"/*/; do
    task=${task%/} id=$(basename "$task")
    for side in start solution; do
      rm -rf "$work/p" && cp -r "$task/$side" "$work/p"
      r=$(build_and_test "$work/p" "$task")
      if { [ $side = start ] && [ "$r" = passed ]; } || { [ $side = solution ] && [ "$r" != passed ]; }; then
        echo "$id: the $side gives: $r"; bad=$((bad + 1))
      fi
    done
    n=$((n + 1))
  done
  echo "checked: $n tasks, $bad bad"
  [ $n -gt 0 ] && [ $bad = 0 ]
  exit
fi

[ -d "${1:-}" ] && [ -d "${2:-}" ] ||
  die "usage: task_score.sh TASKS_DIR ANSWERS_DIR [REPORT.tsv] | --check TASKS_DIR | --box-test"
tasks=$1 answers=$2 report=${3:-$2/report.tsv}
gen="$work/task_gen"  # (our own program, built from this checkout; it only reads the answers and writes text files)
g++ -std=c++20 -O2 -include "$here/src/cpu_check.h" -include "$here/src/log.h" -mavx2 -mfma -o "$gen" \
  "$here/bench/task_gen.cpp" ||
  die "task_gen does not build"
printf 'task\tfamily\tresult\twhy\n' > "$report"
for task in "$tasks"/*/; do
  task=${task%/} id=$(basename "$task")
  [ -f "$answers/$id.json" ] || { printf '%s\t%s\tno answer\t\n' "$id" "${id%%-*}" >> "$report"; continue; }
  rm -rf "$work/p"
  edits=$("$gen" --apply "$answers/$id.json" "$task" "$work/p" 2>&1)
  kind=${edits%%:*}
  case $kind in
    ok | edit | loop | limit | early | table) ;;
    *) die "$id: $edits" ;;
  esac
  why=$edits
  # (an answer whose edits went wrong cannot pass; one that left a file out could, so it is built all the same)
  if [ "$kind" = ok ] || [ "$kind" = early ]; then
    r=$(build_and_test "$work/p" "$task")
    if [ "$r" = passed ] || [ "$kind" = ok ]; then kind=${r%%:*} why=$r; fi
  fi
  printf '%s\t%s\t%s\t%s\n' "$id" "${id%%-*}" "$kind" "$(tr '\t\n' '  ' <<<"$why" | head -c 300)" >> "$report"
done
awk -F'\t' 'NR > 1 { f[$2]++; n++; r[$3]++; if ($3 == "passed") { p[$2]++; np++ } }
  END { printf "passed: %d of %d (%.0f %%)\n", np, n, n ? 100 * np / n : 0
        for (x in f) printf "  %s: %d of %d\n", x, p[x], f[x]
        for (x in r) if (x != "passed") printf "not passed, %s: %d\n", x, r[x] }' "$report"
echo "report: $report"
