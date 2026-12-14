#!/usr/bin/env bash
# The Linux launcher's --main-gpu N and --gpus a,b,c (#131 item 3): the cards chosen by hand become serverz's --gpus
# count and ARC_GPU_ORDER (the main card first), refused when wrong, and every older form unchanged. A stand-in lspci
# lists the cards; in a temporary folder, no GPU is opened, no network. Run by CI.
#   bash tests/test_launcher_gpus.sh
set -u
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=../zero-launcher.sh
source "$root/zero-launcher.sh"
pass=0 fail=0
ok() { if [ "$1" -eq 0 ]; then pass=$((pass + 1)); else fail=$((fail + 1)); echo "FAIL: $2"; fi; }
T=$(mktemp -d); export ARC_DATA_DIR="$T"; unset ZE_AFFINITY_MASK

mkdir "$T/bin"  # (the launcher run as a program finds this lspci first: an iGPU and three Arc Pro B50 cards)
{
  echo '#!/bin/sh'
  echo 'echo "00:02.0 VGA compatible controller: Intel Corporation Arrow Lake [8086:7d51]"'
  for b in 03 04 05; do
    echo "echo \"$b:00.0 VGA compatible controller: Intel Corporation Battlemage G21 [Arc Pro B50] [8086:e212]\""
  done
} > "$T/bin/lspci"
chmod +x "$T/bin/lspci"
lspci() { "$T/bin/lspci"; }  # (the same, for the functions sourced above)
run() { MAIN_GPU="" GPU_LIST="" GPUS=0 GPU_ORDER=""; "$@"; }  # (the variables main() sets, before the pick)

# 1. gpu_total counts the Intel GPUs lspci shows; a mask makes it unknown (0: nothing checked)
[ "$(gpu_total)" = 4 ]; ok $? "four Intel GPUs counted"
[ "$(ZE_AFFINITY_MASK=0,1 gpu_total)" = 0 ]; ok $? "ZE_AFFINITY_MASK: not checked"

# 2. nothing given: nothing changes
run gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 0 ] && [ -z "$GPU_ORDER" ]; ok $? "no choice: untouched"
# 3. a list, any order: the count and the order as given
MAIN_GPU="" GPU_LIST=2,0,1 GPUS=0 GPU_ORDER=""; gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 3 ] && [ "$GPU_ORDER" = 2,0,1 ]; ok $? "--gpus 2,0,1: order $GPU_ORDER, count $GPUS"
# 4. --main-gpu goes first and leaves the list; not in the list: added first
MAIN_GPU=1 GPU_LIST=0,1,2 GPUS=0 GPU_ORDER=""; gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 3 ] && [ "$GPU_ORDER" = 1,0,2 ]; ok $? "--main-gpu 1 --gpus 0,1,2: order $GPU_ORDER"
MAIN_GPU=3 GPU_LIST=0,1 GPUS=0 GPU_ORDER=""; gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 3 ] && [ "$GPU_ORDER" = 3,0,1 ]; ok $? "--main-gpu 3 --gpus 0,1: main first"
# 5. --main-gpu alone: the card first, the count as before (0: one GPU); with a count: the rest in the driver's order
MAIN_GPU=2 GPU_LIST="" GPUS=0 GPU_ORDER=""; gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 0 ] && [ "$GPU_ORDER" = 2 ]; ok $? "--main-gpu 2: one GPU, card 2"
MAIN_GPU=2 GPU_LIST="" GPUS=3 GPU_ORDER=""; gpu_pick; rc=$?
[ $rc -eq 0 ] && [ "$GPUS" = 3 ] && [ "$GPU_ORDER" = 2 ]; ok $? "--main-gpu 2 --gpus 3: count kept, main first"
# 6. refusals, each with its message and code 2
for case in "x||" "|0,0|" "9||" "|1,7|" "1|0,1,0|"; do
  IFS='|' read -r m l _ <<< "$case"
  MAIN_GPU=$m GPU_LIST=$l GPUS=0 GPU_ORDER=""; OUT=$(gpu_pick 2>&1); rc=$?
  [ $rc -eq 2 ] && [[ "$OUT" == zero-launcher:* ]]; ok $? "refused ($case): $OUT"
done
MAIN_GPU=1 GPU_LIST="" GPUS=0 GPU_ORDER=1,0; OUT=$(gpu_pick 2>&1); rc=$?
[ $rc -eq 2 ] && [[ "$OUT" == *"--gpu-order"* ]]; ok $? "with --gpu-order: refused ($OUT)"

# 7. the server's command: --gpus and ARC_GPU_ORDER
OPTC=(); SW_PC=""; PORT=8090; HOST=""; EXTRA=(); SEL_DRAFT=off; SERVERZ=/bin/serverz
GPUS=3 GPU_ORDER=2,0,1; server_cmd /m.gguf 0; c=" ${CMD[*]} "; e=" ${OPT_ENV[*]} "
[[ "$c" == *" --gpus 3 "* ]] && [[ "$e" == *" ARC_GPU_ORDER=2,0,1 "* ]]; ok $? "the command: --gpus 3, order 2,0,1"
GPUS=3 GPU_ORDER=""; server_cmd /m.gguf 0; c=" ${CMD[*]} "; e=" ${OPT_ENV[*]} "
[[ "$c" == *" --gpus 3 "* ]] && [[ "$e" != *ARC_GPU_ORDER* ]]; ok $? "--gpus 3 alone: as before, no ARC_GPU_ORDER"
GPUS=0 GPU_ORDER=1; server_cmd /m.gguf 0; c=" ${CMD[*]} "; e=" ${OPT_ENV[*]} "
[[ "$c" != *--gpus* ]] && [[ "$e" == *" ARC_GPU_ORDER=1 "* ]]; ok $? "--main-gpu 1 alone: one GPU, card 1"

# 8. the launcher as a program, with the stand-in lspci first on PATH: the forms, the exit codes and the messages
L="$root/zero-launcher.sh"; P="$T/bin:$PATH"
PATH=$P bash "$L" --main-gpu 1 --gpus 0,2 --options > /dev/null 2>&1; ok $? "--main-gpu 1 --gpus 0,2 accepted"
PATH=$P bash "$L" --gpus 3 --options > /dev/null 2>&1; ok $? "--gpus 3 accepted as before"
PATH=$P bash "$L" --gpus 0,0 --options > /dev/null 2>&1; [ $? -eq 2 ]; ok $? "--gpus 0,0 refused (code 2)"
OUT=$(PATH=$P bash "$L" --gpus 0,7 --options 2>&1); rc=$?
[ $rc -eq 2 ] && [[ "$OUT" == *"card 7 is not there"* ]] && [[ "$OUT" == *"number 4"* ]]
ok $? "card out of range: $OUT"
OUT=$(PATH=$P bash "$L" --gpus 1 --options 2>&1); [ $? -eq 0 ]; ok $? "--gpus 1 is still the count"
OUT=$(PATH=$P bash "$L" --gpus 1,x --options 2>&1); rc=$?
[ $rc -eq 2 ] && [[ "$OUT" == *"--gpus: a number, or two cards"* ]]; ok $? "--gpus 1,x refused: $OUT"
OUT=$(PATH=$P bash "$L" --main-gpu --options 2>&1); rc=$?
[ $rc -eq 2 ] && [[ "$OUT" == *"--main-gpu: a card's number"* ]]; ok $? "--main-gpu without a number refused: $OUT"
H=$(bash "$L" --help 2>&1)
[[ "$H" == *"--main-gpu N"* ]] && [[ "$H" == *"--gpus a,b,c"* ]]; ok $? "--help says both"

rm -rf "$T"
echo "test_launcher_gpus: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
