#!/usr/bin/env bash
# The contributor kit: measures your card and writes one file to post (CONTRIBUTING.md section 1).
# Close the server and anything else using the GPU, then from the release folder in a terminal:
#   bash bench/contrib_kit.sh --model ~/models/your-model.gguf
# (Windows: powershell -ExecutionPolicy Bypass -File bench\contrib_kit.ps1 -Model C:\models\your-model.gguf)
# It writes inferzero-kit-<date>.txt in the folder you run it from, with user and computer names and paths taken out,
# and at the end names the card thread to post it in (#121-#131). With more than one card: --device 0, --device 1 and
# so on, one run per card. Split models (one model over several cards) are not run by the kit: see #131, step 2 (the
# runz --gpus N runs).
# Options:
#   --model a.gguf[,b.gguf]  the models to measure (one after another)
#   --device N               which card (ZE_AFFINITY_MASK); one run per card
#   --out FILE               the file to write (default inferzero-kit-<date>.txt)
#   --quick                  one speed run each instead of two
#   --depth                  also the speed after long prompts (~10-30 more minutes a model)
#   --full                   the spill scan over the tuner's forms too (an hour or more a model)
#   --shared                 every run with ARC_GEMM_SHARED=1: only when a test ask says so
#   --only A,P,S,E,G,F,D     those steps only (A or F runs too when a step needs its lines)
#   --no-resume              a new file, even when an unfinished one is there
#   --step-limit S           a run still going after S seconds is stopped as a hang (default 600)
#   --self-test              checks the name hiding on sample lines, no GPU run
#
# What the steps are (for maintainers; docs/gemm-inventory.md table J; the user, 2026-11-27):
#   A  which kernel and options each matrix product takes (ARC_GEMM_PLAN=1), and the start-up lines (XMX, H8, spills);
#   P  the proof: the hashes of the golden prompts' logits (tests/gemm_golden.ps1's base and short) and gemm_check
#      --quick (the matrix products against a CPU reference on this card);
#   S  the spill scan: every kernel form the model takes on this GPU with the driver's spill bytes (runz --spill-scan),
#      one run a switch set: the defaults, the launcher's options for this PC's kind, best-setups' rows for it;
#   E  the speed: prompt 512 and 4,096 tokens, generation 128 tokens, two runs each;
#   G  the launches a generated token (ARC_LAUNCH_STATS=1) and the kernels' launch counts (--prof / --prof-gen);
#   F  what --ctx auto picks and the GPU memory the server reports for it;
#   D  (--depth) generation after long prompts, the prompt's speed at their length.
# Measured on a Core Ultra 5 125H (Windows): the 4B with --quick 282 s in all, step S about 1.5 minutes of it (18
# sets); more for larger models (one load a set).
# Step S runs the defaults' scan in full (its passes run, the depth pass too) and every other set with --spill-dry: the
# passes' kernels are made, which records each form and its spill bytes, but not run (the same forms, measured against
# the full scan on a 125H: docs/spills.md), so a set costs a load, not a minute of passes on a big model.
# MoE models run their passes: the host reads their routing (runz says so). On a big one every set takes the full pass
# time, a minute or more each: not a hang (said on the console).
# A line a step on the console: where the kit is, the time so far and an estimate of what is left (from the model's
# size at the start, then from step A's run: a run's time on this card). The file is written as the kit goes.
# Resume: a kit run that did not finish (stopped, an error, the PC off) is taken up by the next one on the same release
# and commit: the newest unfinished inferzero-kit-*.txt in this folder (or --out's file) keeps its finished steps, and
# only the others run, below them. A step that failed (an exit code, a scan that failed, a server that never listened)
# runs again.
# --only: S needs step A's lines and D needs F's context: when no earlier run of this file has them, A or F runs too
# (said). D is the depth runs, as --depth.
# --full: bench/gpu_sweep.sh's lists, one value a run: for fitting kernels, not a merge gate.
# --depth: after F, a prompt of 4,096, 32,768 and 131,072 tokens and the model's limit (the context --ctx auto chose in
# F, less the 128 generated and 16), each up to the limit, then 128 generated tokens, once each (one prompt pass: the
# per-step times show the slope over depth). Off with --quick.
# --step-limit: stopped by gpu_guard (it was 1,800 s, and one hung set of an Iris Xe's spill scan waited it out twice,
# #130). The depth runs keep their own limits (by length), the memory step's server its 900 s.
# --shared: ARC_GEMM_SHARED=1, docs/plan-2026-11-30.md item 4; the file's name says "shared". Its hashes and speed are
# to equal a run without it. Step A then also keeps the layer's record of the kernel forms each route built on this GPU
# kind with the driver's spill bytes ("gemm-layer: form"), and counts them.
# bench/contrib_kit.ps1 is the same for Windows; the two must stay the same (change both together). Every GPU run goes
# through bench/gpu_guard.sh. It starts only when no other GPU job runs (a server of yours included: close it first),
# and stops only the server it started. The runs use the defaults: the shell's ARC_* / INFERZERO_* switches are cleared
# for them (but ARC_DATA_DIR), their names in the file.
# Nothing personal is written (the file is posted publicly): the models' folders become <model dir>, this folder
# <inferzero>, the temporary folder <temp> and the home folder ~ (in any casing), the user and host names <user> /
# <host> wherever they stand as a word (a name with letters outside ASCII also as a console may mangle it), any other
# absolute path <path>/<model file> for a given model's file or <file>, and gpu_guard's own lines are left out.
# Needs GNU sed (its I flag), as every Linux the engine runs on has.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNZ="$ROOT/bin/runz" SERVERZ="$ROOT/bin/serverz" GUARD="$ROOT/bench/gpu_guard.sh"
MODELS="" DEVICE="" OUT="" QUICK=0 DEPTH=0 FULL=0 SHARED=0 SELFTEST=0 STEP_LIMIT=600 ONLY="" NO_RESUME=0 KIT_THREAD=""
# the usage, from this file's head comment (its lines up to the options' end)
usage() { awk 'NR == 1 { next } !/^#/ || /^#$/ { exit } { sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODELS="${MODELS:+$MODELS,}$2"; shift 2;;
    --device) DEVICE=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --quick) QUICK=1; shift;;
    --depth) DEPTH=1; shift;;
    --full) FULL=1; shift;;
    --shared) SHARED=1; shift;;
    --step-limit) STEP_LIMIT=$2; shift 2;;
    --only) ONLY="$ONLY $(printf '%s' "$2" | tr 'a-z,' 'A-Z ')"; shift 2;;
    --no-resume) NO_RESUME=1; shift;;
    --self-test) SELFTEST=1; shift;;
    -h|--help) usage; exit 0;;
    *) usage >&2; echo "" >&2; echo "unknown option: $1" >&2; exit 1;;
  esac
done
for x in $ONLY; do case "$x" in A|P|S|E|G|F|D) ;; *) echo "--only takes the steps A, P, S, E, G, F and D (not $x)" >&2; exit 1;; esac; done
ONLY=$(printf '%s' "$ONLY" | xargs)
[ -n "$ONLY" ] && ONLY=" $ONLY "
case "$ONLY" in *" D "*) DEPTH=1; QUICK=0;; esac
OUT_GIVEN=$OUT
TMP=$(mktemp -d)
GPID="" DONE=0 STOPPED_BY=""
# (on any exit: the server this kit started, if it still runs, and the temporary folder; a file the kit began but did
#  not finish gets a last line saying so, written to the file alone (over SSH a hang-up leaves no console), so a file
#  cut short is told from a finished one. #117: an Inkling file ended at "## F." and nothing said why)
cleanup() {
  local rc=$?
  [ -n "$GPID" ] && stop_server "$GPID"
  rm -rf "$TMP"
  if [ "$DONE" = 0 ] && [ -n "$OUT" ] && [ -s "$OUT" ]; then
    printf '\n# the kit ended here, not finished (%s)\n' "${STOPPED_BY:-exit code $rc}" >> "$OUT"
  fi
}
trap cleanup EXIT
trap 'STOPPED_BY="stopped: SIGINT, Ctrl+C"; exit 130' INT
trap 'STOPPED_BY="stopped: SIGTERM"; exit 143' TERM
trap 'STOPPED_BY="stopped: SIGHUP, the terminal or SSH session closed"; exit 129' HUP

# ---- the hiding: one sed script, built from the folders and names (byte-wise, LC_ALL=C, so a letter outside ASCII is
# matched as 1-4 bytes of anything but a separator: a narrow-string program's "é" may come out as "?" or U+FFFD)
sed_esc() { printf '%s' "$1" | LC_ALL=C sed 's/[][\/.^$*+?(){}|#]/\\&/g'; }
name_pat() {  # TEXT: a regex for it, ASCII escaped, each byte outside ASCII one run of 1-4 non-separator bytes
  local s="$1" out="" c i
  local LC_ALL=C
  for ((i = 0; i < ${#s}; i++)); do
    c="${s:i:1}"
    if [ "$(printf '%d' "'$c")" -ge 128 ] 2>/dev/null || [ "$(printf '%d' "'$c")" -lt 0 ] 2>/dev/null; then
      case "$out" in *'[^/[:space:]]{1,4}') ;; *) out="$out"'[^/[:space:]]{1,4}';; esac  # (one run per letter's bytes)
    else
      out="$out$(sed_esc "$c")"
    fi
  done
  printf '%s' "$out"
}
PATH_START='(^|[[:space:]"'"'"'(=:])'  # (a folder only where a path starts: /root must not match inside /data/root/x)
build_hide() {  # SED_FILE MODEL_DIRS(;) ROOT TEMPS(;) HOME USER HOSTS(;) MODEL_FILES(;)
  local f="$1" mdirs="$2" root="$3" temps="$4" home="$5" user="$6" hosts="$7" mfiles="$8" d n r
  local IFS=';'  # (the lists' separator, this function's own: the caller's "$*" and word splitting stay as they were)
  : > "$f"
  # (the folders, the longest first, so one inside another (the temporary folder inside home) wins)
  { for d in $mdirs; do [ -n "$d" ] && printf '%s\t<model dir>\n' "$d"; done
    [ -n "$root" ] && printf '%s\t<inferzero>\n' "$root"
    for d in $temps; do [ -n "$d" ] && printf '%s\t<temp>\n' "${d%/}"; done
    [ -n "$home" ] && printf '%s\t~\n' "${home%/}"; } |
    awk -F'\t' '{ print length($1) "\t" $0 }' | sort -rn | cut -f2- |
    while IFS=$'\t' read -r d r; do
      printf 's#%s%s#\\1%s#gI\n' "$PATH_START" "$(name_pat "$d")" "$r" >> "$f"
    done
  # (then any absolute path left. Its end cannot be found once folder names may hold spaces ("My Models"), so from its
  #  start to the end of the line, or to a <...> the folder pass wrote, it becomes <path>, its spaces before such a
  #  <...> kept; a given model's file name in that span gives <path>/<model file> and keeps what follows it (the
  #  Researcher's review, 2026-11-28). Before the names: a name inside such a path would otherwise split it)
  #  A path starts with a name's character after its "/": " / " between words (the memory line's "encoders / speech")
  #  is not one.
  local P0='/[A-Za-z0-9._~$-]'
  for n in $mfiles; do [ -n "$n" ] &&
      printf 's#%s%s[^<]*/(%s)([^A-Za-z0-9_.-]|$)#\\1<path>/\\2\\3#gI\n' "$PATH_START" "$P0" "$(sed_esc "$n")" >> "$f"; done
  printf 's#%s%s[^<]*[^<[:space:]]([[:space:]]+)<#\\1<path>\\2<#g\n' "$PATH_START" "$P0" >> "$f"
  printf 's#%s%s[^<]*#\\1<path>#g\n' "$PATH_START" "$P0" >> "$f"
  # (the user and host names as words, the longest first; under 3 characters left; twice, since a match takes the
  #  character before the next one, as in "name.name")
  { printf '%s\t<user>\n' "$user"; for n in $hosts; do printf '%s\t<host>\n' "$n"; done; } |
    awk -F'\t' 'length($1) >= 3 && !seen[tolower($1)]++ { print length($1) "\t" $0 }' | sort -rn | cut -f2- |
    while IFS=$'\t' read -r n r; do
      printf 's#(^|[^A-Za-z0-9])%s([^A-Za-z0-9]|$)#\\1%s\\2#gI\n' "$(name_pat "$n")" "$r" >> "$f"
      printf 's#(^|[^A-Za-z0-9])%s([^A-Za-z0-9]|$)#\\1%s\\2#gI\n' "$(name_pat "$n")" "$r" >> "$f"
    done
}
hide() { LC_ALL=C sed -E -f "$HIDE_SED"; }
# (gpu_guard's own lines: its command line holds the full paths; anywhere in a line, since its copies can glue a
#  fragment of output in front of one)
dropped() { case "$1" in *"gpu_guard: "*) return 0;; esac; return 1; }
# The last N lines of stdin, from a GPU hang record's time= line when the record starts before them and is near the
# end (#130: a 12-line tail kept the record's end and dropped its time= / program= / kernel= lines). As the .ps1's
# Select-LastLines.
tail_rec() {
  awk -v n="$1" '{ l[NR] = $0 } /(^|[[:space:]])time=[0-9][0-9][0-9][0-9]-/ { r = NR }
    END { s = NR - n + 1; if (s < 1) s = 1; if (r && r < s && NR - r < 40) s = r; for (i = s; i <= NR; ++i) print l[i] }'
}

# Resume (as the .ps1's Read-KitFile): an earlier kit file of the same release that did not finish. Writes DIR/kept.txt
# (its header and, per model, the steps that finished, as written), DIR/done.tsv (model file, title, the section's file
# DIR/s<N>.txt) and prints "ok", or why not ("another release", "finished"). A step is not kept when it failed (a run's
# "(exit code N)" line, the proof's "not made (exit code N)", gemm_check's, a set whose scan and its retry failed, the
# memory step's server) or may have been the one running when the kit stopped (the last before "the kit ended here",
# and the file's last step: this script writes as it goes, so a kill -9 leaves that step cut short and unsaid)
read_kit() {  # FILE RELEASE_LINE DIR
  mkdir -p "$3"
  LC_ALL=C awk -v rel="$2" -v dir="$3" '
    { L[NR] = $0; sub(/\r$/, "", L[NR]) }
    L[NR] == rel { okrel = 1 }
    L[NR] ~ /^# end: the kit finished/ { fin = 1 }
    function trim(s) { sub(/\n+$/, "", s); return s }
    END {
      if (!okrel) { print "another release"; exit }
      if (fin) { print "finished"; exit }
      mf = ""; ns = 0; cur = 0; head = ""
      for (i = 1; i <= NR; i++) {
        l = L[i]
        if (l ~ /^# model: .* \([0-9.]+ GB\)/) { mf = l; sub(/^# model: /, "", mf); sub(/ \([0-9.]+ GB\).*$/, "", mf); ml = l; cur = 0; continue }
        if (l ~ /^# the kit ended here/) { if (cur) cut[cur] = 1; cur = 0; continue }
        if (l ~ /^# resumed /) continue
        if (l ~ /^## / && mf != "") { cur = ++ns; smf[cur] = mf; sml[cur] = ml; st[cur] = substr(l, 4); body[cur] = l; bad[cur] = 0; continue }
        if (cur) {
          body[cur] = body[cur] "\n" l
          if (l ~ /^\(exit code [0-9]+\)$/ || l ~ /not made \(exit code [0-9]+\)/ || l ~ /\(gemm_check exit code/ ||
              l ~ /^set .* : the scan failed \(exit code [0-9]+\)$/ || l ~ /\(the server ended before listening/ || l ~ /\(no "listening on"/) bad[cur] = 1
        } else if (mf == "") head = head l "\n"
      }
      if (ns) cut[ns] = 1  # (the file'\''s last step runs again in any case: a kill -9 leaves it cut short, unsaid)
      kept = dir "/kept.txt"; idx = dir "/done.tsv"
      printf "%s\n", trim(head) > kept
      printf "" > idx
      last = ""
      for (k = 1; k <= ns; k++) {
        if (cut[k] || bad[k]) continue
        if (sml[k] != last) { printf "\n%s\n", sml[k] > kept; last = sml[k] }
        b = trim(body[k])
        printf "\n%s\n", b > kept
        f = dir "/s" k ".txt"
        printf "%s\n", b > f
        close(f)
        printf "%s\t%s\t%s\n", smf[k], st[k], f > idx
      }
      print "ok"
    }' "$1"
}
kit_done() {  # DIR MODEL_FILE KEY: the kept section's file of that model whose title starts with KEY ("": none)
  [ -f "$1/done.tsv" ] || return 0
  awk -F'\t' -v mf="$2" -v k="$3" '$1 == mf && index($2, k) == 1 { print $3; exit }' "$1/done.tsv"
}
# the card's thread to post the file in (CONTRIBUTING.md section 1), from the line runz printed in step A: the card's
# name for the B-series (one thread a card), the PCI id for the rest; "" when neither is known
kit_thread() {  # STEP_A_TEXT
  local n h v=0
  n=$(printf '%s\n' "$1" | sed -n 's/.*platform "[^"]*" (\([^,]*\), driver.*/\1/p' | head -1)
  h=$(printf '%s\n' "$1" | grep -oE 'PCI id 0x[0-9a-fA-F]{4}' | head -1 | sed 's/PCI id 0x//')
  [ -n "$h" ] && v=$((16#$h))
  if [[ "$n" =~ (^|[^A-Za-z0-9])B70([^A-Za-z0-9]|$) ]]; then echo "#122 (Pro B70)"
  elif [[ "$n" =~ (^|[^A-Za-z0-9])B60([^A-Za-z0-9]|$) ]]; then echo "#121 (Pro B60)"
  elif [[ "$n" =~ (^|[^A-Za-z0-9])B5[78]0([^A-Za-z0-9]|$) ]]; then echo "#123 (B580 / B570)"
  elif [[ "$n" =~ (^|[^A-Za-z0-9])B50([^A-Za-z0-9]|$) ]]; then echo "#124 (Pro B50)"
  elif { [ $v -ge $((0xB080)) ] && [ $v -le $((0xB0BF)) ]; } || [[ "$n" =~ (^|[^A-Za-z0-9])B3[79]0([^A-Za-z0-9]|$) ]]; then echo "#126 (B390 / Panther Lake)"
  elif [ $v -ge $((0x5690)) ] && [ $v -le $((0x56FF)) ]; then echo "#125 (Alchemist)"
  elif [ $v -eq $((0x7D51)) ] || [ $v -eq $((0x7DD1)) ]; then echo "#127 (140T / Arrow Lake-H)"
  elif [ $v -ge $((0x6400)) ] && [ $v -le $((0x64FF)) ]; then echo "#128 (140V / Lunar Lake)"
  elif [ $v -ge $((0x7D00)) ] && [ $v -le $((0x7DFF)) ]; then echo "#129 (Meteor Lake and other Xe-LPG iGPUs)"
  elif [[ "$1" == *'platform "Intel(R) OpenCL Graphics (integrated)"'* ]] && ! { [ $v -ge $((0xE200)) ] && [ $v -le $((0xE2FF)) ]; }; then echo "#130 (Iris Xe / UHD)"
  fi
}

if [ $SELFTEST = 1 ]; then
  HIDE_SED="$TMP/self.sed"
  E=$'\xc3\xa9' EU=$'\xc3\x89'  # (é, É)
  build_hide "$HIDE_SED" "/data/llm/qwen" "/home/jos$E/Work - Contoso/inferzero" "/home/jos$E/.cache/tmp" "/home/jos$E" \
             "jos$E" "DESKTOP-AB1;desktop-ab1.corp.example" "Qwen3.5-4B-UD-Q4_K_XL.gguf"
  bad=0
  check() {  # IN EXPECTED
    local o; o=$(printf '%s\n' "$1" | hide)
    if [ "$o" = "$2" ]; then echo "ok    in:  $1"; echo "      out: $o"; else bad=$((bad + 1)); echo "WRONG in:  $1"; echo "      out: $o   (expected: $2)"; fi
  }
  check "cache at /home/jos$E/.inferzero/kernels" "cache at ~/.inferzero/kernels"
  check "cache at /HOME/JOS$EU/.inferzero/kernels" "cache at ~/.inferzero/kernels"
  check "cache at /home/jos?/.inferzero/kernels" "cache at ~/.inferzero/kernels"
  check "built in /home/jos$E/.cache/tmp/b1.tmp" "built in <temp>/b1.tmp"
  check "runz at /home/jos$E/Work - Contoso/inferzero/bin/runz" "runz at <inferzero>/bin/runz"
  check "expert file /data/other/Flash-Next-IQ3_S.gguf.experts, model /data/llm/qwen/Qwen3.5-4B-UD-Q4_K_XL.gguf" \
        "expert file <path> <model dir>/Qwen3.5-4B-UD-Q4_K_XL.gguf"
  check "a copy /mnt/backup/Qwen3.5-4B-UD-Q4_K_XL.gguf" "a copy <path>/Qwen3.5-4B-UD-Q4_K_XL.gguf"
  check "jos$E on desktop-ab1 (desktop-ab1.corp.example)" "<user> on <host> (<host>)"
  check "Driver D on DESKTOP-AB1" "Driver D on <host>"
  check "also /data/jos$E/x and /mnt/DESKTOP-AB1/y" "also <path>"
  check "removed /srv/x/My Models/private run.gguf.tmp (3.1 GB)" "removed <path>"
  M="memory (--ctx auto): device 20.42 GiB = kept free 0.50 + encoders / speech 1.05 + weights 6.61, 16.5 MiB per 1K tokens"
  check "$M" "$M"
  check "pp512: 1024.0 tokens/s, 2 / 3 runs, MTP / drafter 0.00" "pp512: 1024.0 tokens/s, 2 / 3 runs, MTP / drafter 0.00"
  check "a copy /mnt/back up/Qwen3.5-4B-UD-Q4_K_XL.gguf, done" "a copy <path>/Qwen3.5-4B-UD-Q4_K_XL.gguf, done"
  # (the caller's word splitting is untouched by the hiding's lists)
  w="a b"; set -- $w; if [ $# = 2 ]; then echo "ok    IFS kept"; else bad=$((bad + 1)); echo "WRONG IFS changed"; fi
  if dropped "tg128: 5 msgpu_guard: /x/runz ... (timeout 1800 s, log /tmp/g.log)"; then echo "ok    a gpu_guard line, glued to output, is left out"
  else bad=$((bad + 1)); echo "WRONG a gpu_guard line is kept"; fi
  # (a user name under 3 characters is left, and only it: the host is still hidden, no letter replaced)
  build_hide "$HIDE_SED" "" "" "" "" "jo" "DESKTOP-AB1" ""
  check "Driver D jo on DESKTOP-AB1" "Driver D jo on <host>"
  # (step S's sets by the launcher's rules, as the .ps1's self-test: the function is further down, read from this file)
  eval "$(sed -n '/^spill_sets() {/,/^}/p' "$0")"
  for case in "igpu-xe-lpg|dense mtp h8|a 125H's 4B|9|13" "b-series|moe moe_std|a B60's 35B|9|15"; do
    IFS='|' read -r cp cw cn cs ck <<< "$case"
    all=$(FULL=0 spill_sets "$cp" "$cw")
    ns=$(printf '%s\n' "$all" | grep -v '^#skip' | awk -F'\t' '!seen[$1]++' | grep -c .)
    nk=$(printf '%s\n' "$all" | grep '^#skip' | awk -F'\t' '!seen[$2]++' | grep -c .)
    if [ "$ns" = "$cs" ] && [ "$nk" = "$ck" ]; then echo "ok    step S's sets, $cn ($cw): $ns sets, $nk skipped"
    else bad=$((bad + 1)); echo "WRONG step S's sets, $cn ($cw): $ns sets, $nk skipped (expected $cs, $ck)"; fi
  done
  # (resume, as the .ps1's case: a file stopped in its second model's step E keeps A and S of the first model, A and
  #  the recovered S of the second; not P (exit code), not the E it stopped in; another release or a finished file not)
  kf="$TMP/kit-sample.txt"
  printf '%s\n' "# inferzero contributor kit, 2026-12-03 08:00" "release: 2026.12.03.01, commit abc1234" "step limit: 600 s" "" \
    "# model: a.gguf (2.5 GB)" "" "## A. kernels (ARC_GEMM_PLAN=1)" "model words: dense h8" "" "## P. proof: the golden" \
    "logits base: not made (exit code 1)" "(exit code 1)" "" "## S. spill scan (runz; 8 sets)" "set defaults : 61 kernel forms" \
    "" "# model: b.gguf (15.1 GB)" "" "## A. kernels (ARC_GEMM_PLAN=1)" "loaded: 64 layers" "" \
    "## S. spill scan (runz; 3 sets)" "set ARC_H8=0 : the scan failed (exit code 1); again without the depth pass" "set ARC_H8=0 : 48 kernel forms" "" \
    "## E. speed, prompt 512 + generation 128 (run 1)" "pp512 run 0" "" "# the kit ended here, not finished (stopped or an error)" > "$kf"
  st=$(read_kit "$kf" "release: 2026.12.03.01, commit abc1234" "$TMP/rk")
  got=$(cut -f1,2 "$TMP/rk/done.tsv" | tr '\t\n' '|~')
  want="a.gguf|A. kernels (ARC_GEMM_PLAN=1)~a.gguf|S. spill scan (runz; 8 sets)~b.gguf|A. kernels (ARC_GEMM_PLAN=1)~b.gguf|S. spill scan (runz; 3 sets)~"
  okr=0
  if [ "$st" = ok ] && [ "$got" = "$want" ] && [ -n "$(kit_done "$TMP/rk" a.gguf "S. spill scan")" ] && [ -z "$(kit_done "$TMP/rk" a.gguf "P. proof")" ] &&
     grep -q '^# model: b\.gguf' "$TMP/rk/kept.txt" && ! grep -q 'not made\|pp512\|ended here' "$TMP/rk/kept.txt" &&
     grep -q '^model words: dense h8$' "$(kit_done "$TMP/rk" a.gguf "A. kernels")" &&
     [ "$(read_kit "$kf" "release: 2026.12.04.01" "$TMP/rk2")" = "another release" ] &&
     { cat "$kf"; echo "# end: the kit finished, x"; } > "$kf.2" && [ "$(read_kit "$kf.2" "release: 2026.12.03.01, commit abc1234" "$TMP/rk3")" = finished ]; then okr=1; fi
  if [ $okr = 1 ]; then echo "ok    resume: kept $(printf '%s' "${got%\~}" | sed 's/~/, /g')"; else bad=$((bad + 1)); echo "WRONG resume: $st, kept $got"; fi
  # (the card's thread at the end: by the name for the B-series, by the PCI id for the rest)
  while IFS='|' read -r ig nm id want; do
    th=$(kit_thread "inferzero: kernels compiled by OpenCL platform \"Intel(R) OpenCL Graphics$ig\" ($nm, driver 1, PCI id 0x$id); platforms: x")
    if { [ -n "$want" ] && [[ "$th" == "$want "* ]]; } || { [ -z "$want" ] && [ -z "$th" ]; }; then echo "ok    thread for $nm: ${th:-(none: the list)}"
    else bad=$((bad + 1)); echo "WRONG thread for $nm: ${th:-(none)} (expected ${want:-none})"; fi
  done < <(printf '%s\n' ' (integrated)|Intel(R) Arc(TM) Graphics|7d55|#129' '|Intel(R) Arc(TM) Pro B60 Graphics|e211|#121' \
             '|Intel(R) Arc(TM) Pro B70 Graphics|e223|#122' '|Intel(R) Arc(TM) B580 Graphics|e20b|#123' \
             '|Intel(R) Arc(TM) Pro B50 Graphics|e212|#124' '|Intel(R) Arc(TM) A770 Graphics|56a0|#125' \
             ' (integrated)|Intel(R) Arc(TM) B390 GPU|b080|#126' ' (integrated)|Intel(R) Arc(TM) 140T GPU|7d51|#127' \
             ' (integrated)|Intel(R) Arc(TM) 140V GPU|64a0|#128' ' (integrated)|Intel(R) Iris(R) Xe Graphics|9a49|#130' \
             '|Intel(R) Graphics [0xe2ff]|e2ff|')
  if [ $bad = 0 ]; then echo "self-test: all ok"; else echo "self-test: $bad WRONG"; exit 1; fi
  exit 0
fi

[ -n "$MODELS" ] || { usage >&2; echo "" >&2; echo "Give --model with your model's path." >&2; exit 1; }
IFS=',' read -r -a MODEL_LIST <<< "$MODELS"
for m in "${MODEL_LIST[@]}"; do [ -f "$m" ] || { echo "model not found: $m" >&2; exit 1; }; done
# (each model's path made absolute: the runs start in the package folder, below)
for i in "${!MODEL_LIST[@]}"; do m="${MODEL_LIST[$i]}"; MODEL_LIST[$i]="$(cd "$(dirname "$m")" && pwd)/$(basename "$m")"; done
[ -x "$RUNZ" ] || { echo "bin/runz not found: build it (./build.sh runz serverz)" >&2; exit 1; }
# (no other GPU job, a server of the user's included: gpu_guard would refuse every step, and the memory step must not
#  stop anything it did not start)
BUSY=$(pgrep -l -x 'runz|serverz|attn_bench|xw_peak|gpu_bench|ref_forward|gemm_check' 2>/dev/null | tr '\n' ' ')
if [ -n "$BUSY" ]; then echo "Another GPU job runs: $BUSY. Close it (a server of yours too) and start the kit again." >&2; exit 2; fi
[ -n "$OUT" ] || OUT="$PWD/inferzero-kit-$([ "$SHARED" = 1 ] && printf 'shared-')$(date '+%Y%m%d-%H%M').txt"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT";; esac  # (where it was started, before the cd below)
HIDE_SED="$TMP/hide.sed"
MDIRS="" MFILES=""
for m in "${MODEL_LIST[@]}"; do MDIRS="$MDIRS;$(cd "$(dirname "$m")" && pwd)"; MFILES="$MFILES;$(basename "$m")"; done
TEMPS="${TMPDIR:-}"; [ -d /tmp ] && TEMPS="$TEMPS;/tmp"; [ -d /var/tmp ] && TEMPS="$TEMPS;/var/tmp"
HOSTS="$(hostname 2>/dev/null || uname -n);$(hostname -f 2>/dev/null)"
build_hide "$HIDE_SED" "$MDIRS" "$ROOT" "$TEMPS" "${HOME:-}" "${USER:-$(id -un 2>/dev/null)}" "$HOSTS" "$MFILES"
REL="(not a package)"
[ -f "$ROOT/bin/PREBUILT.txt" ] && REL=$(head -1 "$ROOT/bin/PREBUILT.txt")
COMMIT=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || true)
REL_LINE=$(printf '%s\n' "release: $REL${COMMIT:+, commit $COMMIT}" | hide)
# resume: --out's file, or the newest kit file in this folder, when it is this release's and did not finish
RK="$TMP/resume" RESUME=0
if [ $NO_RESUME = 0 ]; then
  if [ -n "$OUT_GIVEN" ]; then cand=""; [ -f "$OUT" ] && cand="$OUT"
  else cand=$(ls -t "$PWD"/inferzero-kit-*.txt 2>/dev/null | head -1); fi
  if [ -n "$cand" ]; then
    st=$(read_kit "$cand" "$REL_LINE" "$RK")
    # (and the same card and layer: a --device 1 or --shared run's file is not this run's)
    DEV_LINE="device: $([ -n "$DEVICE" ] && echo "ZE_AFFINITY_MASK=$DEVICE" || echo "the default")"
    SH_LINE="shared GEMM layer: $([ "$SHARED" = 1 ] && echo on || echo off)"
    if [ "$st" = ok ] && ! grep -qxF "$DEV_LINE" "$cand"; then st="another card's run (its device line is not '$DEV_LINE')"; fi
    if [ "$st" = ok ] && ! grep -q "^$SH_LINE" "$cand"; then st="$([ "$SHARED" = 1 ] && echo "not ")a --shared run"; fi
    if [ "$st" = ok ]; then RESUME=1; OUT="$cand"
    elif [ -n "$OUT_GIVEN" ]; then echo "Not resumed from $(basename "$cand"): $st; a new file."; fi
  fi
fi
if [ $RESUME = 1 ]; then
  cp "$RK/kept.txt" "$OUT.tmp" && mv "$OUT.tmp" "$OUT"
  echo "Resumed: $OUT keeps $(grep -c . "$RK/done.tsv") finished step(s) of an earlier run of this release; the others run now (--no-resume: a new file)."
else
  : > "$OUT"
fi
# (runz, serverz and gemm_check read their kernels from zero/kernels under the folder they start in: started from
#  elsewhere, every run failed with "cannot open zero/kernels/gemm.cl")
cd "$ROOT" || { echo "cannot enter $ROOT" >&2; exit 1; }
add() {  # LINE: into the file and to the console, the names hidden; gpu_guard's lines left out
  dropped "$1" && return 0
  printf '%s\n' "$1" | hide | tee -a "$OUT"
}

# the defaults: the shell's switches cleared for the runs (this script's own environment only)
CLEARED=""
for v in $(env | sed -n 's/^\(ARC_[A-Za-z0-9_]*\|INFERZERO_[A-Za-z0-9_]*\)=.*/\1/p'); do
  [ "$v" = ARC_DATA_DIR ] && continue
  CLEARED="${CLEARED:+$CLEARED }$v"
  unset "$v"
done
# (driver and runtime switches stay as the user set them: their names, not values, go into the file as a warning)
RTVARS=$(env | sed -n 's/^\(ZE_[A-Za-z0-9_]*\|IGC_[A-Za-z0-9_]*\|NEO[A-Za-z0-9_]*\)=.*/\1/p' | grep -v '^ZE_AFFINITY_MASK$' | sort | tr '\n' ' ')
[ -n "$DEVICE" ] && export ZE_AFFINITY_MASK="$DEVICE"
[ "$SHARED" = 1 ] && export ARC_GEMM_SHARED=1  # (--shared: every run on the shared layer)

# the processes started by one process, its children's children too
descendants() {
  local c
  for c in $(ps -o pid= --ppid "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done
}
stop_server() {  # GPID: only the serverz this kit's gpu_guard started (by process, not by name), then the guard
  local p
  for p in "$1" $(descendants "$1"); do [ "$(ps -o comm= -p "$p" 2>/dev/null)" = serverz ] && kill "$p" 2>/dev/null; done
  wait "$1" 2>/dev/null
}

step() {  # TITLE KEEP_REGEX ENV(k=v, or -) ARGS...: one runz run through gpu_guard, its lines matching KEEP
  # (STEP_TIMEOUT: the run's time limit in seconds, default --step-limit (600); the depth runs set it by their length)
  local title="$1" keep="$2" envs="$3"; shift 3
  local m="$1"; shift
  local t="${STEP_TIMEOUT:-$STEP_LIMIT}"
  add ""
  add "## $title"
  local o code
  if [ "$envs" = - ]; then
    o=$(bash "$GUARD" --timeout "$t" -- "$RUNZ" "$m" "$@" 2>&1); code=$?
    add "runz <model> $*"
  else
    o=$(env "$envs" bash "$GUARD" --timeout "$t" -- "$RUNZ" "$m" "$@" 2>&1); code=$?
    add "runz <model> $*  ($envs)"
  fi
  while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -E "$keep")
  if [ $code -ne 0 ]; then
    add "(exit code $code)"
    while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -v 'gpu_guard: ' | tail_rec 12)
  fi
  STEP_OUT="$o"  # (the run's whole output: step S reads the GPU's PCI id from step A's)
}

# P: the proof that this card computes what the engine should. The logits of tests/gemm_golden.ps1's base and short
# prompts, hashed as it hashes them (SHA-256, the first 16 hex digits of the --dump-logits file): equal hashes across a
# change, or across owners of the same card and driver, show the same numbers. Then gemm_check --quick: the matrix
# products against a CPU reference on this card, its summary and every case not ok.
proof() {  # MODEL
  local m="$1" id o code gen dump tsv gc="$ROOT/bin/gemm_check"
  add ""
  add "## P. proof: the golden prompts' logits (tests/gemm_golden.ps1's base and short) and gemm_check --quick"
  # (the ARC_* / INFERZERO_* switches are cleared for every run, as golden clears them; the driver's own variables
  #  stay as set, so their names head the proof: a hash unlike the reference may come from one of them)
  [ -n "$RTVARS" ] && add "(driver variables set, not cleared: ${RTVARS% }; a hash unlike golden's may come from them)"
  for id in base short; do
    dump="$TMP/logits-$id.bin"
    rm -f "$dump"
    if [ $id = base ]; then
      o=$(bash "$GUARD" --timeout "$STEP_LIMIT" -- "$RUNZ" "$m" --text-file "$ROOT/tests/gemm_golden_prompt.txt" --chunk 512 --n 16 --dump-logits "$dump" 2>&1); code=$?
    else
      o=$(bash "$GUARD" --timeout "$STEP_LIMIT" -- "$RUNZ" "$m" --tokens 1,2,3,4 --n 16 --dump-logits "$dump" 2>&1); code=$?
    fi
    gen=$(printf '%s\n' "$o" | sed -n -E 's/.*generation: ([0-9]+) tokens.*/\1/p' | head -1)
    if [ $code -eq 0 ] && [ -f "$dump" ]; then
      add "logits $id: $(sha256sum "$dump" | cut -c1-16 | tr 'a-f' 'A-F'), ${gen:-?} tokens generated"
    else
      add "logits $id: not made (exit code $code)"
      while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -v 'gpu_guard: ' | tail_rec 8)
    fi
  done
  if [ ! -x "$gc" ]; then add "gemm_check: not in bin/ (a package before 2026-12-01: build it, ./build.sh gemm_check)"; return 0; fi
  tsv="$TMP/gemm_check.tsv"
  o=$(bash "$GUARD" --timeout "$STEP_LIMIT" -- "$gc" --model "$m" --quick --out "$tsv" 2>&1); code=$?
  while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -E '^(gemm_check:|error:)')
  if [ -f "$tsv" ]; then
    # (the cases FAIL or ERROR, and a pair of forms that "differs" (recorded, not failed), with the header that names
    #  their columns; at most 40. "ran", "not taken" and "skipped" are notes, not faults)
    local bad; bad=$(grep -v '^#' "$tsv" | awk -F'\t' 'NR > 1 && $8 ~ /^(FAIL|ERROR|differs)$/' | head -40)
    if [ -n "$bad" ]; then
      add "$(grep -v '^#' "$tsv" | head -1)"
      while IFS= read -r l; do add "$l"; done <<< "$bad"
    fi
    # (why cases were skipped, counted by reason, a case's own MiB as N: #117's discrete cards skipped 936 of 1,006 and
    #  the file could not say why)
    while IFS= read -r l; do add "$l"; done < <(grep -v '^#' "$tsv" | awk -F'\t' '
      NR > 1 && $8 == "skipped" { r = $20; gsub(/[0-9]+ MiB/, "N MiB", r); n[r]++ }
      END { for (r in n) printf "%d\t%s\n", n[r], r }' | LC_ALL=C sort -t "$(printf '\t')" -k1,1nr -k2,2 | head -8 |
      awk -F'\t' '{ print "skipped " $1 ": " $2 }')
  fi
  if [ $code -ne 0 ]; then
    add "(gemm_check exit code $code)"
    while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -v 'gpu_guard: ' | tail_rec 8)
  fi
}

# S: the spill scan (docs/spills.md: the gate is each family's driver count). runz --spill-scan builds every kernel
# form the model takes on this GPU and prints each with the driver's spill bytes; the switches read once a process are
# a run each, so one run a switch set: the defaults; each env option of scripts/options.tsv that applies to this PC's
# kind (zero-launcher.sh's sw_pc_kinds, as the launcher reads it) at its other value (both when the engine picks it);
# best-setups.tsv's rows for this PC's kind; with --full the tuner's forms too (bench/gpu_sweep.sh's lists, one value a
# run: for fitting kernels, not a merge gate). The forms that spill, merged over the sets, with the sets that made them
# Which options apply, as the launcher greys them (zero-launcher.sh's sw_reason, the .ps1 kit's Get-SwReason): the
# model's words runz printed in step A ("model words: dense h8 mtp"), this PC's kind, one GPU, an option's needs: and
# not: by the defaults (needs:mtp: a model with MTP). Without the words, the PC's kind alone as before. A set left out
# is a line "#skip<TAB>NAME<TAB>why"
spill_sets() {  # PC_WORDS MODEL_WORDS: one line a set, NAME<TAB>ENV (k=v ..., or - for the defaults)
  printf 'defaults\t-\n'
  # (a model with MTP: the defaults with --mtp too, so the drafter's own forms are scanned: the scan loads the MTP head
  #  only with --mtp, and a 140T owner's only spill warnings came from serverz --mtp; #127, #131 item 6)
  case " $2 " in *" mtp "*) printf 'defaults --mtp\t-\n' ;; esac
  awk -F'\t' -v pc=" $1 " -v mw=" $2 " '
    function or_join(arr, k,   s, i) { s = arr[1]; for (i = 2; i <= k; i++) s = s (i == k ? " or " : ", ") arr[i]; return s }
    function opt_def(d) { sub(/^ +/, "", d); if (d ~ /^off([^A-Za-z0-9_]|$)/) return "off"; if (d ~ /^on([^A-Za-z0-9_]|$)/ && d !~ /^on *:/) return "on"; return "auto" }
    BEGIN {
      MN["dense"] = "dense models"; MN["moe"] = "MoE models"; MN["moe_std"] = "standard MoE models"; MN["qsa"] = "QSA models"
      MN["flashnext"] = "Flash Next"; MN["mtp"] = "models with MTP"; MN["h8"] = "dense Qwen3.5 / 3.8 models"
      PN["b-series"] = "Arc B-series"; PN["alchemist"] = "Arc A-series"; PN["igpu-140t"] = "Arc 140T"
      PN["igpu-xe2"] = "Lunar Lake / Panther Lake"; PN["igpu-xe-lpg"] = "Meteor Lake / Arrow Lake-S"; PN["igpu-xe-lp"] = "Iris Xe / UHD"
      known = mw != "  "
    }
    FNR == 1 { pass[FILENAME]++; for (i = 1; i <= NF; i++) c[FILENAME, $i] = i; next }
    FILENAME ~ /options\.tsv$/ && pass[FILENAME] == 1 { def[$c[FILENAME, "id"]] = opt_def($c[FILENAME, "default"]); tit[$c[FILENAME, "id"]] = $c[FILENAME, "title"]; next }
    FILENAME ~ /options\.tsv$/ {
      kind = $c[FILENAME, "kind"]; name = $c[FILENAME, "name"]; on = $c[FILENAME, "on"]; off = $c[FILENAME, "off"]
      if (kind != "env" || name !~ /^ARC_/ || substr(on, 1, 1) == "<") next
      oname[$c[FILENAME, "id"]] = name; oon[$c[FILENAME, "id"]] = on
      n = split($c[FILENAME, "applies"], a, ";"); pw = 0; hit = 0; nm = 0; mhit = 0; npn = 0; multi = 0; raw = ""
      for (i = 1; i <= n; i++) {
        w = a[i]; gsub(/^ +| +$/, "", w)
        if (w in MN) { mnames[++nm] = MN[w]; if (index(mw, " " w " ")) mhit = 1 }
        if (w in PN) pnames[++npn] = PN[w]
        if (w == "multi-gpu") multi = 1
        if (w ~ /^(b-series|alchemist|igpu-140t|igpu-xe2|igpu-xe-lpg|igpu-xe-lp|multi-gpu)$/) { pw++; raw = raw (raw ? " or " : "") w; if (index(pc, " " w " ")) hit = 1 }
      }
      why = ""
      nr = split($c[FILENAME, "relates"], r, ";")
      for (i = 1; i <= nr; i++) { gsub(/^ +| +$/, "", r[i]); if (r[i] == "needs:gpus2") multi = 1 }
      if (!known) {
        if (pc != "  " && pw && !hit) why = "needs " raw
      } else if (nm && !mhit) why = "for " or_join(mnames, nm) " only"
      else if (pc != "  " && npn && !hit) why = "needs " or_join(pnames, npn)
      else if (multi) why = index(pc, " multi-gpu ") ? "choose a Multi-GPU split first" : "needs 2 or more GPUs"
      else {
        for (i = 1; i <= nr && why == ""; i++) if (r[i] ~ /^not:/) { x = substr(r[i], 5); if ((x == "mtp" ? (index(mw, " mtp ") ? "on" : "off") : def[x]) == "on") why = "not with " (x == "mtp" ? "Drafting" : tit[x]) }
        for (i = 1; i <= nr && why == ""; i++) if (r[i] ~ /^needs:/) { x = substr(r[i], 7); if (x != "gpus2" && (x == "mtp" ? (index(mw, " mtp ") ? "on" : "off") : def[x]) == "off") why = "turn " (x == "mtp" ? "Drafting" : tit[x]) " on first" }
      }
      if (why != "") { skip[name] = why; printf "#skip\t%s\t%s\n", name, why; next }
      d = $c[FILENAME, "default"]; sub(/^ +/, "", d)
      if (d ~ /^off([^A-Za-z0-9_]|$)/) v = on
      else if (d ~ /^on([^A-Za-z0-9_]|$)/ && d !~ /^on *:/) v = off
      else v = on " " off
      m = split(v, vv, " ")
      for (j = 1; j <= m; j++) if (vv[j] != "") printf "%s=%s\t%s=%s\n", name, vv[j], name, vv[j]
      next
    }
    FILENAME ~ /best-setups\.tsv$/ {
      if ($0 ~ /^#/) next
      n = split($c[FILENAME, "pc"], a, ";"); ok = 1; pl = ""
      for (i = 1; i <= n; i++) { w = a[i]; gsub(/^ +| +$/, "", w); if (w != "" && w != "-") { pl = pl (pl ? " + " : "") w; if (!index(pc, " " w " ")) ok = 0 } }
      if (!ok) { printf "#skip\tbest %s\tfor %s\n", $c[FILENAME, "id"], pl; next }
      n = split($c[FILENAME, "settings"], s, /[;, ]+/); e = ""; bwhy = ""
      for (i = 1; i <= n; i++) {
        split(s[i], kv, "=")
        if (kv[1] == "Opt" && (kv[2] in oname) && (oname[kv[2]] in skip)) bwhy = "its " oname[kv[2]] ": " skip[oname[kv[2]]]
        if (kv[1] == "Opt" && (kv[2] in oname)) e = e (e ? " " : "") oname[kv[2]] "=" oon[kv[2]]
        else if (kv[1] == "Npu" && kv[2] == "on") e = e (e ? " " : "") "ARC_NPU=1"   # (the launcher -Npu: serverz --npu on)
      }
      if (bwhy != "") printf "#skip\tbest %s\t%s\n", $c[FILENAME, "id"], bwhy
      else if (e != "") printf "best %s\t%s\n", $c[FILENAME, "id"], e
    }' "$ROOT/scripts/options.tsv" "$ROOT/scripts/options.tsv" "$ROOT/scripts/best-setups.tsv" 2>/dev/null
  if [ "$FULL" = 1 ] && [ -f "$ROOT/bench/gpu_sweep.sh" ]; then
    grep -oE '"ARC_[A-Z0-9_]+\|[0-9 ]+\|' "$ROOT/bench/gpu_sweep.sh" | tr -d '"' | while IFS='|' read -r n vals _; do
      for v in $vals; do printf '%s=%s\t%s=%s\n' "$n" "$v" "$n" "$v"; done
    done
    grep -oE '"[^"|]*\|(ARC_[A-Z0-9_]+=[^" ]+ ?)+"' "$ROOT/bench/gpu_sweep.sh" | sed -E 's/^"[^|]*\|//; s/ ?"$//' | while IFS= read -r e; do
      printf '%s\t%s\n' "$e" "$e"
    done
  fi
}
pc_kind() {  # A_OUTPUT: the kind of the GPU the runs use, then after a tab where it came from
  # (from the PCI id runz printed in step A, "PCI id 0xb080", by zero-launcher.sh's own table, so the two agree: the
  #  device the runs use, ZE_AFFINITY_MASK included; lspci's whole PC only when the id is missing. #117: a B390 that
  #  lspci named "Device [8086:b080]" was read as Xe-LP, and a B60 picked from a B60 + A770 box took both cards' words)
  local id integ=0 w fns
  fns=$(sed -n '/^sw_kind_for_id() {/,/^}/p; /^sw_pc_kinds() {/,/^}/p' "$ROOT/zero-launcher.sh")
  id=$(printf '%s\n' "$1" | sed -n -E 's/.*PCI id 0x([0-9a-fA-F]{4}).*/\1/p' | head -1)
  # (the platform runz chose, the quoted one: the line's "platforms: ..." lists every platform, an iGPU's too when the
  #  run is on a discrete card)
  printf '%s\n' "$1" | grep -q 'platform "Intel(R) OpenCL Graphics (integrated)"' && integ=1
  if [ -n "$id" ]; then
    w=$(bash -c "$fns"$'\n'"sw_kind_for_id $id $integ" 2>/dev/null || true)
    if [ -n "$w" ]; then printf '%s\tthe GPU the runs use, PCI id 0x%s' "$w" "$id"; return 0; fi
  fi
  w=$(bash -c "$fns"$'\n'"sw_pc_kinds" 2>/dev/null || true)
  printf '%s\tlspci, every Intel GPU in this PC%s' "$w" "${id:+ (PCI id 0x$id not in the table)}"
}
spill_scan() {  # MODEL
  local m="$1" pc src sets n name envs o code sa sum forms="$TMP/spill-forms.tsv"
  IFS=$'\t' read -r pc src <<< "$(pc_kind "${A_OUT:-}")"
  local mw all skips
  mw=$(printf '%s\n' "${A_OUT:-}" | sed -n 's/^model words: *//p' | head -1)
  all=$(spill_sets "$pc" "$mw")
  sets=$(printf '%s\n' "$all" | grep -v '^#skip' | awk -F'\t' '!seen[$1]++')
  skips=$(printf '%s\n' "$all" | grep '^#skip' | awk -F'\t' '!seen[$2]++')
  n=$(printf '%s\n' "$sets" | grep -c .)
  add ""
  add "## S. spill scan (runz --spill-scan once a switch set; this PC: ${pc:-kind not known} (from $src); $n sets$([ "$FULL" = 1 ] && printf ', --full'))"
  add "model words: ${mw:-not known (the sets by the GPU kind alone)}"
  while IFS=$'\t' read -r _ name why; do
    [ -n "$name" ] && add "skipped: $name ($why)"
  done <<< "$skips"
  : > "$forms"
  local si=0 sa2 moe_said=0
  while IFS=$'\t' read -r name envs; do
    [ -n "$name" ] || continue
    si=$((si + 1))
    echo "  [step S, set $si of $n: $name]"
    # (the depth pass, the forms past 16K, with the defaults only: a switch set's run is the load and the short passes.
    #  The other sets --spill-dry: their passes' kernels made, not run)
    #  The --mtp set runs its passes, without the depth pass (the defaults' run has those forms): the drafting passes
    #  read the drafts back, so they are not made dry)
    if [ "$name" = defaults ]; then sa=(--spill-scan); sa2=(--spill-scan --spill-depth 0 --spill-no-batch)
    elif [ "$name" = "defaults --mtp" ]; then sa=(--spill-scan --spill-depth 0 --mtp); sa2=(--spill-scan --spill-depth 0 --spill-no-batch --mtp)
    else sa=(--spill-scan --spill-depth 0 --spill-dry); sa2=(--spill-scan --spill-depth 0 --spill-no-batch --spill-dry); fi
    if [ "$envs" = - ]; then
      o=$(bash "$GUARD" --timeout "$STEP_LIMIT" -- "$RUNZ" "$m" "${sa[@]}" 2>&1); code=$?
    else
      # shellcheck disable=SC2086
      o=$(env $envs bash "$GUARD" --timeout "$STEP_LIMIT" -- "$RUNZ" "$m" "${sa[@]}" 2>&1); code=$?
    fi
    sum=$(printf '%s\n' "$o" | sed -n -E 's/^spill-scan: ([0-9]+ kernel forms .*)$/\1/p' | head -1)
    if [ $code -ne 0 ] || [ -z "$sum" ]; then
      # (a scan that did not finish, a load out of memory most likely: once more without the depth pass and the second
      #  slot, so the card's forms are still had; the Researcher's review)
      add "set $name : the scan failed (exit code $code); again without the depth pass and the second slot"
      while IFS= read -r l; do add "  $l"; done < <(printf '%s\n' "$o" | grep -v 'gpu_guard: ' | grep -v '^[[:space:]]*$' | tail_rec 4)
      if [ "$envs" = - ]; then
        o=$(bash "$GUARD" --timeout "$STEP_LIMIT" -- "$RUNZ" "$m" "${sa2[@]}" 2>&1); code=$?
      else
        # shellcheck disable=SC2086
        o=$(env $envs bash "$GUARD" --timeout "$STEP_LIMIT" -- "$RUNZ" "$m" "${sa2[@]}" 2>&1); code=$?
      fi
      sum=$(printf '%s\n' "$o" | sed -n -E 's/^spill-scan: ([0-9]+ kernel forms .*)$/\1/p' | head -1)
      [ $code -eq 0 ] && [ -n "$sum" ] && add "set $name : depth pass / batched slots not reached: memory (the first run failed)"
    fi
    if [ $code -ne 0 ] || [ -z "$sum" ]; then
      add "set $name : the scan failed (exit code $code)"
      while IFS= read -r l; do add "$l"; done < <(printf '%s\n' "$o" | grep -v 'gpu_guard: ' | tail_rec 6)
      continue
    fi
    add "set $name : $sum"
    # (a MoE model's sets run their passes, a minute or more each on a big one: said once, so it is not taken for a hang)
    #  (the defaults' run is not dry, so the first dry set's runz line says it)
    if [ "$moe_said" = 0 ] && printf '%s\n' "$o" | grep -q 'not with a MoE model'; then
      moe_said=1; echo "  (a MoE model: every set runs its passes, a minute or more each on a big model; not a hang)"
    fi
    while IFS= read -r l; do
      { [ "$name" = defaults ] || [[ "$l" != "not reached"* ]]; } && add "  $l"
    done < <(printf '%s\n' "$o" | sed -n -E 's/^spill-scan: ((not reached|depth pass|passes run).*)$/\1/p')
    # (a dry set's read of what no kernel wrote: its forms may not be a real run's, said under the set)
    while IFS= read -r l; do add "  $l"; done < <(printf '%s\n' "$o" | sed -n -E 's/.*inferzero: (--spill-dry: a .*)$/\1/p' | tr -d '\r')
    # (kernel, spill, private, options, set)
    printf '%s\n' "$o" | sed -n -E 's/^spill-scan: ([^ ]+) \| spill ([0-9]+) \| private ([0-9]+) \| [a-z]+ \| (.*)$/\1\t\2\t\3\t\4/p' |
      awk -F'\t' -v s="$name" '{ sub(/[ \r]+$/, "", $4); print $1 "\t" $2 "\t" $3 "\t" $4 "\t" s }' >> "$forms"
  done <<< "$sets"
  # (merged: each kernel and options once, the sets that made it; the spilling ones, worst first)
  local nf ns
  nf=$(awk -F'\t' '!seen[$1 FS $4]++' "$forms" | grep -c .)
  ns=$(awk -F'\t' '$2 > 0 && !seen[$1 FS $4]++' "$forms" | grep -c .)
  add "forms over every set: $nf, of them spilling: $ns (spill and private bytes a thread; the sets that made each)"
  while IFS= read -r l; do add "$l"; done < <(awk -F'\t' -v n="$n" '
    $2 > 0 { k = $1 FS $4; if (!(k in sp)) { sp[k] = $2; pv[k] = $3; kn[k] = $1; op[k] = $4; order[++c] = k }
             cnt[k]++; if (cnt[k] <= 4) ss[k] = ss[k] (ss[k] ? ", " : "") $5 }
    END {
      for (i = 1; i <= c; i++) { k = order[i]
        s = (cnt[k] == n) ? "every set" : (cnt[k] > 4 ? ss[k] " and " (cnt[k] - 4) " more" : ss[k])
        printf "%012d\tspill %d | private %d | %s | %s | %s\n", 999999999999 - sp[k], sp[k], pv[k], kn[k], s, op[k] }
    }' "$forms" | sort | cut -f2-)
}

echo "The kit starts a server of its own for its memory step and stops only that one."
# progress: a line a step, the time so far and an estimate of the rest (a run: from the model's size at first, a load
# at ~1 GB/s and 15 s of passes, then step A's own time)
gib() { awk -v b="$(stat -L -c %s "$1")" 'BEGIN {printf "%.2f", b / 1073741824}'; }
declare -A RUN_SEC
# (a step letter's console steps and runs, a model: A 1, P 3 runs (two and gemm_check), S about 10 sets, E 2 or 4, G 3,
#  F 2 (a server's load), D 4; only the letters that run: --only's, and A for S, F for D)
NE=$((QUICK ? 2 : 4)) ND=$((DEPTH && !QUICK ? 4 : 0))
declare -A KIT_STEPS=([A]=1 [P]=1 [S]=1 [E]=$NE [G]=3 [F]=1 [D]=$ND) KIT_RUNS=([A]=1 [P]=3 [S]=10 [E]=$NE [G]=3 [F]=2 [D]=$ND)
KIT_IN=" "
for l in A P S E G F D; do
  if [ -z "$ONLY" ] || [[ "$ONLY" == *" $l "* ]] || { [ $l = A ] && [[ "$ONLY" == *" S "* ]]; } || { [ $l = F ] && [[ "$ONLY" == *" D "* ]]; }; then KIT_IN="$KIT_IN$l "; fi
done
RUNS_LEFT=0 STEP_NO=0 STEP_ALL=0
for m in "${MODEL_LIST[@]}"; do
  RUN_SEC[$m]=$(awk -v g="$(gib "$m")" 'BEGIN {printf "%d", 15 + g}')
  for l in $KIT_IN; do STEP_ALL=$((STEP_ALL + KIT_STEPS[$l])); RUNS_LEFT=$((RUNS_LEFT + KIT_RUNS[$l])); done
done
span() { if [ "$1" -lt 90 ]; then printf '%d s' "$1"; else printf '%d min' $(($1 / 60)); fi; }
kit_step() {  # MODEL LETTER KEY [RUNS]: whether to run the step (--only, a resumed file's finished step); its line
  local m="$1" letter="$2" key="$3" runs="${4:-1}" tag
  [[ "$KIT_IN" == *" $letter "* ]] || return 1
  STEP_NO=$((STEP_NO + 1))
  RUNS_LEFT=$((RUNS_LEFT > runs ? RUNS_LEFT - runs : 0))
  tag="[kit $STEP_NO/$STEP_ALL, $(span $SECONDS)]"
  if [ -n "$ONLY" ]; then case "$ONLY" in *" $letter "*) ;; *) return 1;; esac; fi
  if [ $RESUME = 1 ] && [ -n "$(kit_done "$RK" "$(basename "$m")" "$key")" ]; then echo "$tag $key : in the file already, kept"; return 1; fi
  local rs="${RUN_SEC[$m]}"  # (read first: a path as a subscript inside $(( )) is evaluated as arithmetic)
  echo "$tag $key (about $(span $(((RUNS_LEFT + runs) * rs))) left)"
  return 0
}
if [ $RESUME = 1 ]; then
  add ""
  add "# resumed $(date '+%Y-%m-%d %H:%M'): the steps above kept (this release's run that did not finish); the others run below${ONLY:+, only steps$(printf '%s' "$ONLY" | sed 's/ *$//')}"
else
add "# inferzero contributor kit, $(date '+%Y-%m-%d %H:%M')"
add "release: $REL${COMMIT:+, commit $COMMIT}"
add "OS: $(uname -sr)"
add "CPU: $(sed -n 's/^model name[[:space:]]*: //p' /proc/cpuinfo 2>/dev/null | head -1); RAM: $(awk '/MemTotal/ {printf "%.0f", $2 / 1048576}' /proc/meminfo 2>/dev/null) GB"
while IFS= read -r g; do add "GPU: $g"; done < <(lspci -nn 2>/dev/null | grep -Ei 'vga|display|3d' | grep -i intel | sed 's/^[0-9a-f:.]* //')
# (the driver on Linux is the compute runtime: its packages' versions, whichever package manager the system has; the
#  engine's own "kernels compiled by ... driver" line is in section A too)
RT=$( { dpkg-query -W -f='${Package} ${Version}\n' intel-opencl-icd libze-intel-gpu1 intel-level-zero-gpu libze1 libigc2 libigc1 2>/dev/null \
        || rpm -q intel-opencl intel-level-zero-gpu level-zero intel-igc-core 2>/dev/null \
        || pacman -Q intel-compute-runtime level-zero-loader intel-graphics-compiler 2>/dev/null; } | grep -v "not installed\|no packages found\|was not found")
if [ -n "$RT" ]; then while IFS= read -r l; do add "runtime: $l"; done <<< "$RT"; else add "runtime: (no package versions found)"; fi
if [ -n "$DEVICE" ]; then add "device: ZE_AFFINITY_MASK=$DEVICE"; else add "device: the default"; fi
add "switches cleared for the runs: ${CLEARED:--}"
add "step limit: $STEP_LIMIT s (a run longer is taken for a hang and stopped; the depth runs have their own)"
if [ "$SHARED" = 1 ]; then add "shared GEMM layer: on (ARC_GEMM_SHARED=1, --shared)"; else add "shared GEMM layer: off (the default)"; fi
[ -n "$RTVARS" ] && add "warning: driver / runtime variables set (kept for the runs): $RTVARS"
[ -n "$ONLY" ] && add "steps: only$(printf '%s' "$ONLY" | sed 's/ *$//') (--only)"
fi
rs0="${RUN_SEC[${MODEL_LIST[0]}]}"
echo "[kit] $STEP_ALL steps; about $(span $((RUNS_LEFT * rs0))) by the model's size (refined after step A from its run)"
RUNS=2; [ $QUICK = 1 ] && RUNS=1
for m in "${MODEL_LIST[@]}"; do
  mf=$(basename "$m")
  add ""
  # (stat -L: the file a symbolic link points to; without it a linked model said "(0.00 GB)", MaineTim's B60, #117)
  cont=""; [ $RESUME = 1 ] && awk -F'\t' -v mf="$mf" '$1 == mf { f = 1 } END { exit !f }' "$RK/done.tsv" && cont=" (continued: its kept steps are above)"
  add "# model: $mf ($(gib "$m") GB)$cont"
  # A (gemm-plan anywhere in a line: a glued fragment must not hide one). Its run's time is the estimate's pace from
  # here on. S reads its lines: a kept step A's when it is not run
  A_KEY="A. kernels (ARC_GEMM_PLAN=1)"
  A_OUT=""
  kf=$([ $RESUME = 1 ] && kit_done "$RK" "$mf" "$A_KEY")
  [ -n "$kf" ] && A_OUT=$(cat "$kf")
  NEED_A=0; { [ -z "$ONLY" ] || [[ "$ONLY" == *" S "* ]]; } && [ -z "$A_OUT" ] && NEED_A=1
  if kit_step "$m" A "$A_KEY"; then RUN_A=1; else RUN_A=0; fi
  if [ $RUN_A = 1 ] || [ $NEED_A = 1 ]; then
    [ $RUN_A = 0 ] && echo "  (step A runs too: step S reads its lines)"
    ta=$SECONDS
    step "$A_KEY" '(gemm-plan|gemm-layer|^inferzero:|^loaded:|^model words:)' ARC_GEMM_PLAN=1 "$m" --bench-pp 512 --n 16
    A_OUT="${STEP_OUT:-}"
    RUN_SEC[$m]=$((SECONDS - ta > 5 ? SECONDS - ta : 5))
    # (--shared: the layer's record of step A, one line a kernel form with its route and spill bytes; counted here, the
    #  spilling ones listed again. Check-only)
    if [ "$SHARED" = 1 ]; then
      LF=$(printf '%s\n' "$A_OUT" | grep -oE 'gemm-layer: form [^ ]+ \| [^ ]+ \| [^ ]+ \| spill [0-9]+ \| private [0-9]+ \|' || true)
      NF=$(printf '%s' "$LF" | grep -c . || true)
      SP=$(printf '%s\n' "$LF" | awk -F' [|] ' '$4 ~ /^spill [1-9]/')
      NS=$(printf '%s' "$SP" | grep -c . || true)
      KINDS=$(printf '%s\n' "$LF" | awk '{print $3}' | grep . | sort -u | paste -sd, - | sed 's/,/, /g')
      add "shared layer: $NF kernel forms recorded${KINDS:+ (GPU kind $KINDS)}, $NS of them spilling"
      while IFS= read -r l; do
        [ -n "$l" ] && add "  spills: $(printf '%s' "$l" | awk -F' [|] ' '{sub(/^spill /, "", $4); print $2 " | " $3 " | " $4 " bytes"}')"
      done <<< "$SP"
    fi
  fi
  [ -z "$KIT_THREAD" ] && KIT_THREAD=$(kit_thread "$A_OUT")  # (for the last line: where to post)
  # P: the proof (the logits' hashes, gemm_check --quick)
  kit_step "$m" P "P. proof" 3 && proof "$m"
  # S: the spill scan (every kernel form on this GPU, the driver's spill count; one run a switch set)
  kit_step "$m" S "S. spill scan" 10 && spill_scan "$m"
  for i in $(seq 1 $RUNS); do
    k="E. speed, prompt 512 + generation 128 (run $i)"
    kit_step "$m" E "$k" && step "$k" '^(pp[0-9]|tg[0-9]|prompt:|generation:)' - "$m" --bench-pp 512 --n 128
    k="E. speed, prompt 4096 (run $i)"
    kit_step "$m" E "$k" && step "$k" '^(pp[0-9]|prompt:)' - "$m" --bench-pp 4096 --n 1
  done
  k="G. launches a generated token (ARC_LAUNCH_STATS=1)"
  kit_step "$m" G "$k" && step "$k" '^(launches:|tg[0-9])' ARC_LAUNCH_STATS=1 "$m" --bench-pp 512 --n 32
  # (each kernel's row: its time, launches, bytes a call, GB/s and share of the GPU's measured peak, a GEMM's TOPS; the
  #  table's first lines say the peak and the GPU time in all)
  k="G. generation profile (--prof-gen)"
  kit_step "$m" G "$k" && step "$k" '(launches\)|tg steps|GPU time by kernel|measured [0-9]+ GB/s|int8 TOPS \()' - "$m" --bench-pp 512 --n 32 --prof-gen
  k="G. prompt profile (--prof)"
  kit_step "$m" G "$k" && step "$k" '(launches\)|GPU time by kernel|measured [0-9]+ GB/s|int8 TOPS \()' - "$m" --bench-pp 512 --n 1 --prof
  # F: --ctx auto in the server: its memory line, then the server it started is stopped (by process, not by name).
  # D needs its context: F runs for it when no earlier run of this file has F
  F_KEY="F. memory (serverz --ctx auto)"
  LOG="$TMP/serverz.log"
  : > "$LOG"
  ff=$([ $RESUME = 1 ] && kit_done "$RK" "$mf" "$F_KEY")
  [ -n "$ff" ] && cp "$ff" "$LOG"  # (a kept F: its "loaded in ... | ctx N |" line for the depth runs)
  if kit_step "$m" F "$F_KEY" 2; then RUN_F=1; else RUN_F=0; fi
  NEED_F=0; [ $DEPTH = 1 ] && [ $QUICK = 0 ] && { [ -z "$ONLY" ] || [[ "$ONLY" == *" D "* ]]; } && [ -z "$ff" ] && NEED_F=1
  if [ $RUN_F = 1 ] || [ $NEED_F = 1 ]; then
  [ $RUN_F = 0 ] && echo "  (step F runs too: the depth runs take its context)"
  : > "$LOG"
  add ""
  add "## $F_KEY"
  local_t0=$SECONDS
  bash "$GUARD" --timeout 900 -- "$SERVERZ" -m "$m" --port 18999 --ctx auto > "$LOG" 2>&1 &
  GPID=$!
  FSTATE=wait
  for _ in $(seq 1 1680); do
    grep -q "listening on" "$LOG" 2>/dev/null && { FSTATE=listening; break; }
    kill -0 "$GPID" 2>/dev/null || { FSTATE=ended; break; }
    sleep 0.5
  done
  FWAIT=$((SECONDS - local_t0))
  stop_server "$GPID"; FRC=$?
  GPID=""
  while IFS= read -r l; do add "$(printf '%s' "$l" | sed -E 's/^[^ ]+ [^ ]+ [IWE] //')"; done \
    < <(grep -v 'gpu_guard: ' "$LOG" | grep -E 'memory \(--ctx auto\)|--ctx auto|loaded|context|of the weights in host memory|error|failed' |
        sed -E 's/^[^ ]+ [^ ]+ [IWE] //' | awk '!seen[$0]++')  # (each line once, as the .ps1)
  # (how the server's run ended, always a line: #117's Inkling F printed nothing, and a server that is killed (the
  #  kernel's out-of-memory killer: exit code 137) or crashes prints none of the lines above)
  case "$FSTATE" in
    listening) add "(the server was listening after $FWAIT s; the kit stopped it)";;
    ended)
      # (killed: exit code 137, or under systemd-inhibit its "terminated by signal KILL" line and exit code 1)
      FKILL=""; { [ "$FRC" = 137 ] || grep -q 'terminated by signal KILL' "$LOG"; } && FKILL=", killed (SIGKILL): on Linux often the out-of-memory killer, see dmesg"
      add "(the server ended before listening, after $FWAIT s: exit code $FRC$FKILL$([ "$FRC" = 124 ] && printf ', gpu_guard timeout'); its last lines:)"
      while IFS= read -r l; do add "  $l"; done < <(grep -v 'gpu_guard: ' "$LOG" | grep -v '^[[:space:]]*$' | tail_rec 12);;
    *)
      add "(no \"listening on\" from the server after $FWAIT s: the kit stopped it; its last lines:)"
      while IFS= read -r l; do add "  $l"; done < <(grep -v 'gpu_guard: ' "$LOG" | grep -v '^[[:space:]]*$' | tail_rec 12);;
  esac
  fi
  # E at depth: one prompt pass (ARC_BENCH_RUNS=1) of each length up to the limit F found, then 128 generated tokens
  if [ $DEPTH = 1 ] && [ $QUICK = 0 ] && { [ -z "$ONLY" ] || [[ "$ONLY" == *" D "* ]]; }; then
    # (the context the server chose: its "loaded in ... | ctx N |" line. Not "--ctx auto: N tokens", the model list's
    #  line, which a loading server does not print: the first version read that one and a mock printing it passed,
    #  2026-11-30. A mock must print the real program's lines, checked against a real log)
    AUTO=$(grep -v 'gpu_guard: ' "$LOG" | sed -n -E 's/.*loaded in [0-9.]+ s \|.*\| ctx ([0-9]+)( in each of [0-9]+ slots)? \|.*/\1/p' | head -1)
    LIM=0
    [ -n "$AUTO" ] && LIM=$((AUTO - 128 - 16))
    if [ "$LIM" -le 0 ]; then add ""; add "## E at depth: skipped (F gave no --ctx auto context)"; fi
    for L in 4096 32768 131072; do
      [ "$L" -lt "$LIM" ] || continue
      kit_step "$m" D "E at depth, prompt $L +" || continue
      STEP_TIMEOUT=$((600 + L / 20)) step "E at depth, prompt $L + generation 128" '^(pp[0-9]|tg[0-9]|tg steps)' ARC_BENCH_RUNS=1 "$m" --bench-pp "$L" --n 128
    done
    if [ "$LIM" -gt 0 ] && kit_step "$m" D "E at depth, prompt $LIM +"; then
      STEP_TIMEOUT=$((600 + LIM / 20)) step "E at depth, prompt $LIM + generation 128 (the limit)" '^(pp[0-9]|tg[0-9]|tg steps)' ARC_BENCH_RUNS=1 "$m" --bench-pp "$LIM" --n 128
    fi
  fi
done
add ""
add "# end: the kit finished, $(date '+%Y-%m-%d %H:%M')"
DONE=1
echo
if [ -n "$KIT_THREAD" ]; then where="your card's thread, https://github.com/rizagp/inferzero/issues/${KIT_THREAD#\#}"
else where="your card's thread (#121-#131, CONTRIBUTING.md section 1)"; fi
echo "Done. Attach $OUT to a comment in $where, with the card, OS, driver and release."
