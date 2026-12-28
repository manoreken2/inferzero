#!/usr/bin/env bash
# Argument and log behavior of the Linux launcher. No GPU, network or systemd.
#   bash tests/test_launcher_args.sh
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
export ARC_DATA_DIR="$T/data"
mkdir -p "$ARC_DATA_DIR"
L="$ROOT/zero-launcher.sh"
pass=0
fail=0
check() {
  if [ "$1" -eq 0 ]; then pass=$((pass + 1)); else fail=$((fail + 1)); printf 'FAIL: %s\n' "$2"; fi
}
run() { local label=$1; shift; "$@"; check $? "$label"; }
refused() {
  local expected=$1; shift
  local out rc
  set +e
  out=$("$L" "$@" 2>&1); rc=$?
  [ "$rc" -eq 2 ] && [[ "$out" == *"$expected"* ]]
}

# Usage prints the whole launcher header through its closing line.
"$L" --help > "$T/help"
run 'help includes closing header line' grep -q "the server's options\." "$T/help"

refused 'unknown option --bogus' --bogus; check $? 'unknown option refusal'
refused '--port: 1..65535' --port 0; check $? 'port zero refused'
refused '--port: 1..65535' --port 65536; check $? 'port above range refused'
refused '--port: 1..65535' --port abc; check $? 'non-numeric port refused'
refused '--port after --' -- --port 8080; check $? 'port after separator refused'
refused '--host after --' -- --host 0.0.0.0; check $? 'host after separator refused'
refused '--think-budget: a number of tokens' --think-budget abc; check $? 'invalid think budget refused'
refused '--chunk: a number of tokens' --chunk abc; check $? 'invalid chunk refused'
refused '--budget: auto, off or a number of GiB' --budget abc; check $? 'invalid budget refused'
refused '--gpu-order: the cards by number' --gpu-order 0,x; check $? 'invalid GPU order refused'
refused '--replace-service needs --install-service' --replace-service; check $? 'replace without install refused'
refused '--download: no model "not-a-model"' --download not-a-model; check $? 'unknown download key refused'

# Logs: empty state, then exactly the last 40 lines and the selected path.
set +e
out=$("$L" --log-dir "$T/empty-logs" --logs 2>&1); rc=$?
[ "$rc" -eq 0 ] && [[ "$out" == *'no log yet ('* ]] && [[ "$out" == *'the server has not been started'* ]]
check $? 'no log reported successfully'
mkdir -p "$T/logs"
seq 1 45 > "$T/logs/server.log"
"$L" --log-dir "$T/logs" --logs > "$T/log-output"
run 'absolute log path printed' grep -q "($T/logs/server.log; earlier runs' next to it)" "$T/log-output"
run '40 log lines plus path printed' test "$(wc -l < "$T/log-output")" -eq 41
run 'oldest of last 40 lines printed' grep -qx 6 "$T/log-output"
run 'newest log line printed' grep -qx 45 "$T/log-output"
"$L" --log-dir relative --logs > "$T/relative-output"
run 'relative log directory resolved from package directory' grep -Fq "$ROOT/relative/server.log" "$T/relative-output"

# Model directories: a missing folder refuses, adding twice is reported, removal and listing work.
set +e
out=$("$L" --add-model-dir "$T/missing" 2>&1); rc=$?
[ "$rc" -eq 2 ] && [[ "$out" == *'not a folder:'* ]]
check $? 'missing model directory refused'
mkdir -p "$T/models"
"$L" --add-model-dir "$T/models" > "$T/add1"
"$L" --add-model-dir "$T/models" > "$T/add2"
run 'duplicate model directory reported' grep -qi 'already listed' "$T/add2"
"$L" --model-dirs > "$T/dirs"
run 'model directory listed' grep -Fq "$T/models" "$T/dirs"
"$L" --remove-model-dir "$T/models" > "$T/remove"
"$L" --model-dirs > "$T/dirs-after"
if grep -Fq "$T/models" "$T/dirs-after"; then rc=1; else rc=0; fi
check $rc 'removed model directory absent'

# A minimal package copy supplies serverz so service argument checks reach the intended paths.
mkdir -p "$T/package/bin"
cp "$L" "$T/package/zero-launcher.sh"
printf '#!/usr/bin/env bash\nexit 0\n' > "$T/package/bin/serverz"
chmod +x "$T/package/bin/serverz"
export XDG_CONFIG_HOME="$T/config"
set +e
out=$(ARC_DATA_DIR="$T/service-data" "$T/package/zero-launcher.sh" --install-service 2>&1); rc=$?
[ "$rc" -eq 2 ] && [[ "$out" == *'--install-service needs --model'* ]]
check $? 'install service without model refused'
set +e
out=$(ARC_DATA_DIR="$T/service-data" "$T/package/zero-launcher.sh" --install-service \
  --model "$T/no-model.gguf" 2>&1); rc=$?
[ "$rc" -eq 2 ] && [[ "$out" == *'--model: no catalog model or file'* ]]
check $? 'install service with missing model refused'

echo "test_launcher_args: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
