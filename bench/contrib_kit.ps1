# The contributor kit: measures your card and writes one file to post (CONTRIBUTING.md section 1).
# Close the server and anything else using the GPU. Open the release folder, type powershell in File Explorer's
# address bar and press Enter, then run (with your model's path):
#   powershell -ExecutionPolicy Bypass -File bench\contrib_kit.ps1 -Model C:\models\your-model.gguf
# (Linux: bash bench/contrib_kit.sh --model ~/models/your-model.gguf)
# It writes inferzero-kit-<date>.txt in the folder you run it from, with user and computer names and paths taken out,
# and at the end names the card thread to post it in (#121-#131). With more than one card: -Device 0, -Device 1 and so
# on, one run per card. Split models (one model over several cards) are not run by the kit: see #131, step 2 (the
# runz --gpus N runs).
# Options:
#   -Model a.gguf[,b.gguf]  the models to measure (one after another)
#   -Device N               which card (ZE_AFFINITY_MASK); one run per card
#   -Out FILE               the file to write (default inferzero-kit-<date>.txt)
#   -Quick                  one speed run each instead of two
#   -Depth                  also the speed after long prompts (~10-30 more minutes a model)
#   -Full                   the spill scan over the tuner's forms too (an hour or more a model)
#   -Shared                 every run with ARC_GEMM_SHARED=1: only when a test ask says so
#   -Only A,P,S,E,G,F,D     those steps only (A or F runs too when a step needs its lines)
#   -NoResume               a new file, even when an unfinished one is there
#   -StepLimit S            a run still going after S seconds is stopped as a hang (default 600)
#   -SelfTest               checks the name hiding on sample lines, no GPU run
#
# What the steps are (for maintainers; docs/gemm-inventory.md table J; the user, 2026-11-27):
#   A  which kernel and options each matrix product takes (ARC_GEMM_PLAN=1), and the start-up lines (XMX, H8, spills);
#   P  the proof: the hashes of the golden prompts' logits (tests\gemm_golden.ps1's base and short) and gemm_check
#      --quick (the matrix products against a CPU reference on this card);
#   S  the spill scan: every kernel form the model takes on this GPU with the driver's spill bytes (runz --spill-scan),
#      one run a switch set: the defaults, the launcher's options for this PC's kind, best-setups' rows for it;
#   E  the speed: prompt 512 and 4,096 tokens, generation 128 tokens, two runs each;
#   G  the launches a generated token (ARC_LAUNCH_STATS=1) and the kernels' launch counts (--prof / --prof-gen);
#   F  what --ctx auto picks and the GPU memory the server reports for it;
#   D  (-Depth) generation after long prompts, the prompt's speed at their length.
# Measured on a Core Ultra 5 125H: the 4B with -Quick 282 s in all, step S about 1.5 minutes of it (18 sets); more for
# larger models (one load a set).
# Step S runs the defaults' scan in full (its passes run, the depth pass too) and every other set with --spill-dry: the
# passes' kernels are made, which records each form and its spill bytes, but not run (the same forms, measured against
# the full scan on a 125H: docs/spills.md), so a set costs a load, not a minute of passes on a big model.
# MoE models run their passes: the host reads their routing (runz says so). On a big one every set takes the full pass
# time, a minute or more each: not a hang (said on the console).
# A line a step on the console: where the kit is, the time so far and an estimate of what is left (from the model's
# size at the start, then from step A's run: a run's time on this card). The file is saved after every step.
# Resume: a kit run that did not finish (stopped, an error, the PC off) is taken up by the next one on the same release
# and commit: the newest unfinished inferzero-kit-*.txt in this folder (or -Out's file) keeps its finished steps, and
# only the others run, below them. A step that failed (an exit code, a scan that failed, a server that never listened)
# runs again.
# -Only: S needs step A's lines and D needs F's context: when no earlier run of this file has them, A or F runs too
# (said). D is the depth runs, as -Depth.
# -Full: bench\gpu_sweep.ps1's lists, one value a run: for fitting kernels, not a merge gate.
# -Depth: after F, a prompt of 4,096, 32,768 and 131,072 tokens and the model's limit (the context --ctx auto chose in
# F, less the 128 generated and 16), each up to the limit, then 128 generated tokens, once each (one prompt pass: the
# per-step times show the slope over depth). Off with -Quick.
# -StepLimit: stopped by gpu_guard (it was 1,800 s, and one hung set of an Iris Xe's spill scan waited it out twice,
# #130). The depth runs keep their own limits (by length), the memory step's server its 900 s.
# -Shared: ARC_GEMM_SHARED=1, docs/plan-2026-11-30.md item 4; the file's name says "shared". Its hashes and speed are
# to equal a run without it. Step A then also keeps the layer's record of the kernel forms each route built on this GPU
# kind with the driver's spill bytes ("gemm-layer: form"), and counts them.
# bench/contrib_kit.sh is the same for Linux; the two must stay the same (change both together). Every GPU run goes
# through bench\gpu_guard.ps1. It starts only when no other GPU job runs (a server of yours included: close it first),
# and stops only the server it started. The runs use the defaults: the shell's ARC_* / INFERZERO_* switches are cleared
# for them (but ARC_DATA_DIR) and put back after, their names in the file.
# Nothing personal is written (the file is posted publicly): the models' folders become <model dir>, this folder
# <inferzero>, the temporary folder <temp> and the profile ~ (each in any casing, either slash, its 8.3 short form too),
# the user and computer names <user> / <host> wherever they stand as a word (a name with letters outside ASCII also as
# the console may mangle it), any other absolute path <path>\<model file> for a given model's file or <file>, and
# gpu_guard's own lines are left out. Windows PowerShell 5.1 and 7.
param(
  [string[]]$Model = @(),
  [string]$Device = "",
  [string]$Out = "",
  [switch]$Quick,
  [switch]$Depth,
  [switch]$Full,
  [int]$StepLimit = 600,
  [string[]]$Only = @(),
  [switch]$NoResume,
  [switch]$Shared,
  [switch]$SelfTest
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$runz = Join-Path $root "bin\runz.exe"
$serverz = Join-Path $root "bin\serverz.exe"
$guard = Join-Path $root "bench\gpu_guard.ps1"
$Model = @($Model | ForEach-Object { $_ -split "," } | Where-Object { $_ })

# ---- the hiding (a list of folder -> placeholder pairs, the names, the last pass over absolute paths)
function Get-ShortPath([string]$p) {  # (the 8.3 form, as %TEMP% often has it: C:\Users\JOHNSM~1\...; "" when none)
  try { if ($p -and (Test-Path -LiteralPath $p)) { return (New-Object -ComObject Scripting.FileSystemObject).GetFolder($p).ShortPath } } catch {}
  return ""
}
# (a name or folder as a regex: ASCII escaped, a letter outside ASCII as 1-4 of anything but a separator, since a
#  narrow-string program's output decoded as UTF-8 turns "é" into "?" or U+FFFD, or into two or three characters)
#  (character by character: a separator matches either slash, so "C:\Users\x" is found as "c:/users/x" too)
function Get-NamePattern([string]$n) {
  $sb2 = New-Object System.Text.StringBuilder
  foreach ($ch in $n.ToCharArray()) {
    if ($ch -eq '\' -or $ch -eq '/') { [void]$sb2.Append('[\\/]') }
    elseif ([int]$ch -lt 128) { [void]$sb2.Append([regex]::Escape([string]$ch)) }
    else { [void]$sb2.Append('[^\\/\s]{1,4}') }
  }
  return $sb2.ToString()
}
function New-HideList([string[]]$modelDirs, [string]$rootDir, [string[]]$tempDirs, [string[]]$profileDirs) {
  $pairs = New-Object System.Collections.ArrayList
  foreach ($d in $modelDirs) { if ($d) { [void]$pairs.Add(@($d, "<model dir>")) } }
  if ($rootDir) { [void]$pairs.Add(@($rootDir, "<inferzero>")) }
  foreach ($d in $tempDirs) { if ($d) { [void]$pairs.Add(@($d.TrimEnd('\'), "<temp>")) } }
  foreach ($d in $profileDirs) { if ($d) { [void]$pairs.Add(@($d.TrimEnd('\'), "~")) } }
  # (the longest first, so a folder inside another (the temporary folder inside the profile) wins)
  $sorted = New-Object System.Collections.ArrayList
  foreach ($p in @($pairs | Sort-Object { $_[0].Length } -Descending)) { [void]$sorted.Add($p) }
  return , $sorted
}
# (built with a foreach and ArrayList.Add, not a pipeline: a pipeline that keeps one pair hands back its two strings;
#  names under 3 characters are left, or "a" would eat the file)
function Get-Names([string]$user, [string[]]$computers) {
  $l = New-Object System.Collections.ArrayList
  $seen = @{}
  foreach ($p in (@(, @($user, "<user>")) + @($computers | ForEach-Object { , @($_, "<host>") }))) {
    if ($p[0] -and $p[0].Length -ge 3 -and -not $seen.ContainsKey($p[0].ToLower())) { $seen[$p[0].ToLower()] = 1; [void]$l.Add($p) }
  }
  # (the longest first: the DNS name before the bare computer name it holds)
  $sorted = New-Object System.Collections.ArrayList
  foreach ($p in @($l | Sort-Object { $_[0].Length } -Descending)) { [void]$sorted.Add($p) }
  return , $sorted
}
# An absolute path's end cannot be found once folder names may hold spaces ("My Models", "OneDrive - Contoso"), so
# from its start (a drive letter or \\) to the end of the line, or to a <...> the folder pass wrote, becomes <path>;
# its trailing spaces before such a <...> are kept. One exception: a given model's file name in that span gives
# <path>\<model file>, and what follows it is hidden the same way (the Researcher's review, 2026-11-28).
function Hide-Paths([string]$s, [string[]]$modelFiles) {
  $m = [regex]::Match($s, '(?<![\w<~>])(?:[A-Za-z]:[\\/]|\\\\)[^\r\n<]*')
  if (-not $m.Success) { return $s }
  $span = $m.Value
  $pre = $s.Substring(0, $m.Index)
  $post = $s.Substring($m.Index + $m.Length)
  $best = $null
  foreach ($f in $modelFiles) {
    if (-not $f) { continue }
    $mm = [regex]::Match($span, '[\\/](' + [regex]::Escape($f) + ')(?![\w.-])', "IgnoreCase, RightToLeft")
    if ($mm.Success -and (-not $best -or $mm.Index -gt $best.Index)) { $best = $mm }
  }
  if ($best) {
    $g = $best.Groups[1]
    return $pre + "<path>\" + $g.Value + (Hide-Paths ($span.Substring($g.Index + $g.Length) + $post) $modelFiles)
  }
  $ws = $(if ($post) { [regex]::Match($span, '\s*$').Value } else { "" })
  return $pre + "<path>" + $ws + (Hide-Paths $post $modelFiles)
}
function Hide-Names([string]$s, $hideList, $nameList, [string[]]$modelFiles) {
  foreach ($h in $hideList) {  # (any casing and either slash: "c:\users\name", "C:/Users/Name")
    $s = [regex]::Replace($s, (Get-NamePattern $h[0]), $h[1].Replace('$', '$$'), "IgnoreCase")
  }
  # (then any absolute path left, a drive's or a share's, e.g. the expert store naming another model's files or a
  #  build's .tmp: Hide-Paths. Before the names: a name inside such a path would otherwise split it)
  $s = Hide-Paths $s $modelFiles
  foreach ($n in $nameList) {
    $s = [regex]::Replace($s, "(?<![A-Za-z0-9])" + (Get-NamePattern $n[0]) + "(?![A-Za-z0-9])", $n[1], "IgnoreCase")
  }
  return $s
}
# (gpu_guard's own lines: its command line holds the full paths; anywhere in a line, since its 500 ms copies can glue
#  a fragment of output in front of one)
function Test-Dropped([string]$l) { return $l -match 'gpu_guard: ' }
# The last N lines, from a GPU hang record's time= line when the record starts before them and is near the end (#130:
# a 12-line tail kept the record's end and dropped its time= / program= / kernel= lines). As the .sh's tail_rec.
#   ... | Select-LastLines 12
function Select-LastLines([int]$n) {
  $a = @($input); $r = -1
  for ($i = 0; $i -lt $a.Count; ++$i) { if ("$($a[$i])" -match '(^|\s)time=\d{4}-') { $r = $i } }
  if ($a.Count -eq 0) { return @() }
  $s = [Math]::Max(0, $a.Count - $n)
  if ($r -ge 0 -and $r -lt $s -and $a.Count - 1 - $r -lt 40) { $s = $r }
  return $a[$s..($a.Count - 1)]
}

# Resume: an earlier kit file of the same release that did not finish. Its header and, per model, the steps that
# finished are kept (text as it was written, already hidden); a step is not kept when it failed (an exit code, a scan
# that failed, a server that never listened) or may have been the one running when the kit stopped (the last before
# "the kit ended here", and the file's last step). Returns ok, why not, the kept text and the steps (model file|title
# -> the section's text)
function Read-KitFile([string]$text, [string]$release) {
  $r = @{ ok = $false; why = ""; kept = ""; done = [ordered]@{} }
  $lines = @($text -split "`r?`n")
  if (-not @($lines | Where-Object { $_ -ceq $release }).Count) { $r.why = "another release"; return $r }
  if (@($lines | Where-Object { $_ -like "# end: the kit finished*" }).Count) { $r.why = "finished"; return $r }
  $head = New-Object System.Collections.ArrayList
  $secs = New-Object System.Collections.ArrayList  # (@{ mf; mline; title; lines })
  $mf = ""; $mline = ""; $cur = $null
  foreach ($l in $lines) {
    if ($l -match '^# model: (.+?) \([0-9.]+ GB\)') { $mf = $Matches[1]; $mline = $l; $cur = $null; continue }
    if ($l -like "# the kit ended here*") { if ($cur) { $cur.cut = $true }; $cur = $null; continue }
    if ($l -like "# resumed *") { continue }
    if ($l -match '^## (.+)$' -and $mf) { $cur = @{ mf = $mf; mline = $mline; title = $Matches[1]; lines = New-Object System.Collections.ArrayList; cut = $false }; [void]$secs.Add($cur) }
    if ($cur) { [void]$cur.lines.Add($l) } elseif (-not $mf) { [void]$head.Add($l) }
  }
  # (the last step of an unfinished file runs again in any case: a kit stopped hard (the window closed, kill -9, the PC
  #  off) wrote no "ended here", and the .sh writes as it goes, so that step may be cut short)
  if ($secs.Count) { $secs[$secs.Count - 1].cut = $true }
  $sbk = New-Object System.Text.StringBuilder
  foreach ($l in $head) { [void]$sbk.AppendLine($l) }
  $lastM = ""
  foreach ($s in $secs) {
    $body = (($s.lines | ForEach-Object { $_ }) -join "`n").TrimEnd()
    # (failed: a run's "(exit code N)" line, the proof's "not made (exit code N)", gemm_check's, a set whose scan and its
    #  retry failed (not "failed (exit code N); again without ...", which the retry recovered), the memory step's server)
    if ($s.cut -or $body -match '(?m)^\(exit code \d+\)$|not made \(exit code \d+\)|\(gemm_check exit code|(?m)^set .* : the scan failed \(exit code \d+\)$|\(the server ended before listening|\(no "listening on"') { continue }
    if ($s.mline -ne $lastM) { [void]$sbk.AppendLine(""); [void]$sbk.AppendLine($s.mline); $lastM = $s.mline }
    [void]$sbk.AppendLine("")
    [void]$sbk.AppendLine($body)
    $r.done["$($s.mf)|$($s.title)"] = $body
  }
  $r.kept = $sbk.ToString().TrimEnd() + "`n"
  $r.ok = $true
  return $r
}
# the kept step of a model whose title starts with $key ($null: none)
function Get-KitDone($done, [string]$mf, [string]$key) {
  foreach ($k in $done.Keys) { if ($k.StartsWith("$mf|$key")) { return $done[$k] } }
  return $null
}
# the card's thread to post the file in (CONTRIBUTING.md section 1), from the line runz printed in step A: the card's
# name for the B-series (one thread a card), the PCI id for the rest; "" when neither is known
function Get-KitThread([string]$aOut) {
  $n = [regex]::Match($aOut, 'platform "[^"]*" \(([^,]+), driver').Groups[1].Value
  $v = 0
  $h = [regex]::Match($aOut, 'PCI id 0x([0-9a-fA-F]{4})').Groups[1].Value
  if ($h) { [void][int]::TryParse($h, [Globalization.NumberStyles]::HexNumber, $null, [ref]$v) }
  if ($n -match '\bB70\b') { return "#122 (Pro B70)" }
  if ($n -match '\bB60\b') { return "#121 (Pro B60)" }
  if ($n -match '\bB5[78]0\b') { return "#123 (B580 / B570)" }
  if ($n -match '\bB50\b') { return "#124 (Pro B50)" }
  if (($v -ge 0xB080 -and $v -le 0xB0BF) -or $n -match '\bB3[79]0\b') { return "#126 (B390 / Panther Lake)" }
  if ($v -ge 0x5690 -and $v -le 0x56FF) { return "#125 (Alchemist)" }
  if ($v -eq 0x7D51 -or $v -eq 0x7DD1) { return "#127 (140T / Arrow Lake-H)" }
  if ($v -ge 0x6400 -and $v -le 0x64FF) { return "#128 (140V / Lunar Lake)" }
  if ($v -ge 0x7D00 -and $v -le 0x7DFF) { return "#129 (Meteor Lake and other Xe-LPG iGPUs)" }
  if ($aOut -match 'platform "Intel\(R\) OpenCL Graphics \(integrated\)"' -and -not ($v -ge 0xE200 -and $v -le 0xE2FF)) { return "#130 (Iris Xe / UHD)" }
  return ""
}
# the usage, from this file's head comment (its lines up to the options' end)
function Get-KitUsage {
  $u = @()
  foreach ($l in @(Get-Content -Encoding UTF8 -LiteralPath $PSCommandPath | Select-Object -First 25)) {
    if ($l -notmatch '^#') { break }
    if ($l -eq '#') { break }
    $u += ($l -replace '^# ?', '')
  }
  return ($u -join "`n")
}

if ($SelfTest) {
  # fixed cases, checked against the expected text: a user name with a letter outside ASCII (also as mangled), the 8.3
  # temporary folder, this folder under "OneDrive - <company>", another model's file, a gpu_guard line, a short name
  $tp = "C:\Users\Jos" + [char]0xE9 + "\AppData\Local\Temp"
  $hl = New-HideList @("D:\llm\qwen") ("C:\Users\Jos" + [char]0xE9 + "\OneDrive - Contoso\inferzero") @($tp, "C:\Users\JOS~1\AppData\Local\Temp") @(("C:\Users\Jos" + [char]0xE9), "C:\Users\JOS~1")
  $nl = Get-Names ("Jos" + [char]0xE9) @("DESKTOP-AB1", "desktop-ab1.corp.example")
  $mf = @("Qwen3.5-4B-UD-Q4_K_XL.gguf")
  $cases = @(
    @(("cache at C:\Users\Jos" + [char]0xE9 + "\.inferzero\kernels"), "cache at ~\.inferzero\kernels"),
    @(("cache at c:/users/JOS" + [char]0xC9 + "/.inferzero/kernels"), "cache at ~/.inferzero/kernels"),
    @("cache at C:\Users\Jos?\.inferzero\kernels", "cache at ~\.inferzero\kernels"),
    @("built in C:\Users\JOS~1\AppData\Local\Temp\b1.tmp", "built in <temp>\b1.tmp"),
    @(("runz at C:\Users\Jos" + [char]0xE9 + "\OneDrive - Contoso\inferzero\bin\runz.exe"), "runz at <inferzero>\bin\runz.exe"),
    @("expert file E:\other\Flash-Next-IQ3_S.gguf.experts, model D:\llm\qwen\Qwen3.5-4B-UD-Q4_K_XL.gguf", "expert file <path> <model dir>\Qwen3.5-4B-UD-Q4_K_XL.gguf"),
    @("a copy F:\backup\Qwen3.5-4B-UD-Q4_K_XL.gguf", "a copy <path>\Qwen3.5-4B-UD-Q4_K_XL.gguf"),
    @(("Jos" + [char]0xE9 + " on DESKTOP-AB1 (desktop-ab1.corp.example), \\fileserver\share\x"), "<user> on <host> (<host>), <path>"),
    @("Driver D on desktop-ab1", "Driver D on <host>"),
    @(("also D:\data\Jos" + [char]0xE9 + "\x and E:\DESKTOP-AB1\y"), "also <path>"),
    @("removed E:\My Models\private run.gguf.tmp (3.1 GB)", "removed <path>"),
    @("memory (--ctx auto): device 20.42 GiB = encoders / speech 1.05 + MTP / drafter 0.00, 2 / 3 runs, 1024.0 tokens/s",
      "memory (--ctx auto): device 20.42 GiB = encoders / speech 1.05 + MTP / drafter 0.00, 2 / 3 runs, 1024.0 tokens/s"),
    @("a copy F:\back up\Qwen3.5-4B-UD-Q4_K_XL.gguf, done", "a copy <path>\Qwen3.5-4B-UD-Q4_K_XL.gguf, done"),
    @("from \\nas\My Share\x.gguf.experts to G:\a b\c", "from <path>"))
  $bad = 0
  foreach ($c in $cases) {
    $o2 = Hide-Names $c[0] $hl $nl $mf
    $ok = $o2 -ceq $c[1]
    if (-not $ok) { $bad++ }
    Write-Host "$(if ($ok) { 'ok   ' } else { 'WRONG' }) in:  $($c[0])"
    Write-Host "      out: $o2$(if (-not $ok) { "   (expected: $($c[1]))" })"
  }
  $g = "gpu_guard: C:\x\runz.exe ... (timeout 1800 s, log C:\Users\x\AppData\Local\Temp\g.log)"
  $okg = Test-Dropped ("tg128: 5 ms" + $g)
  if (-not $okg) { $bad++ }
  Write-Host "$(if ($okg) { 'ok   ' } else { 'WRONG' }) a gpu_guard line, glued to output, is left out"
  # (a user name under 3 characters is left, and only it: the computer name is still hidden, no letter replaced)
  $short = Get-Names "jo" @("DESKTOP-AB1")
  $o3 = Hide-Names "Driver D jo on DESKTOP-AB1" (New-HideList @() "" @() @()) $short @()
  $oks = ($short.Count -eq 1) -and ($o3 -ceq "Driver D jo on <host>")
  if (-not $oks) { $bad++ }
  Write-Host "$(if ($oks) { 'ok   ' } else { 'WRONG' }) short user name: $o3 ($($short.Count) pair)"
  # (step S's sets: only those that apply to the model's words and the PC's kind, the others said with a reason.
  #  Get-SpillSets is defined further down: taken from this file's syntax tree)
  $ast = [Management.Automation.Language.Parser]::ParseFile($PSCommandPath, [ref]$null, [ref]$null)
  $fd = $ast.Find({ param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq "Get-SpillSets" }, $true)
  . ([scriptblock]::Create($fd.Extent.Text))
  $root = Split-Path $PSScriptRoot -Parent
  foreach ($c in @(@{ what = "the 125H's 4B (dense h8 mtp)"; a = "PCI id 0x7d55`nplatform `"Intel(R) OpenCL Graphics (integrated)`"`nmodel words: dense h8 mtp"
                       in = @("defaults", "defaults --mtp", "ARC_BATCH=0"); out = @("ARC_XCPU", "ARC_FN_PRECISE", "ARC_TP_P2P", "ARC_XBUF") },
                   @{ what = "a B60's 35B (moe moe_std)"; a = "PCI id 0xe211`nmodel words: moe moe_std"
                       in = @("defaults", "ARC_XCPU=0"); out = @("ARC_H8", "ARC_GEMV_GU", "ARC_FN_PRECISE", "ARC_MTP_VOCAB") })) {
    $gs = Get-SpillSets $c.a
    $miss = @($c.in | Where-Object { -not $gs.sets.Contains($_) }) + @($c.out | Where-Object { -not $gs.skipped.Contains($_) })
    $okw = $miss.Count -eq 0
    if (-not $okw) { $bad++ }
    Write-Host "$(if ($okw) { 'ok   ' } else { 'WRONG' }) step S's sets, $($c.what): $($gs.sets.Count) sets, $($gs.skipped.Count) skipped$(if (-not $okw) { "; not as expected: $($miss -join ', ')" })"
  }
  # (resume: a file stopped in its second model's step E keeps A and S of the first model and A of the second; not P
  #  (exit code), not the E it stopped in; another release's file or a finished one is not resumed)
  $kf = @("# inferzero contributor kit, 2026-12-03 08:00", "release: 2026.12.03.01, commit abc1234", "step limit: 600 s", "",
          "# model: a.gguf (2.5 GB)", "", "## A. kernels (ARC_GEMM_PLAN=1)", "model words: dense h8", "", "## P. proof: the golden",
          "logits base: not made (exit code 1)", "(exit code 1)", "", "## S. spill scan (runz; 8 sets)", "set defaults : 61 kernel forms",
          "", "# model: b.gguf (15.1 GB)", "", "## A. kernels (ARC_GEMM_PLAN=1)", "loaded: 64 layers", "",
          "## S. spill scan (runz; 3 sets)", "set ARC_H8=0 : the scan failed (exit code 1); again without the depth pass", "set ARC_H8=0 : 48 kernel forms", "",
          "## E. speed, prompt 512 + generation 128 (run 1)", "pp512 run 0", "", "# the kit ended here, not finished (stopped or an error)") -join "`n"
  $rk = Read-KitFile $kf "release: 2026.12.03.01, commit abc1234"
  $want = @("a.gguf|A. kernels (ARC_GEMM_PLAN=1)", "a.gguf|S. spill scan (runz; 8 sets)", "b.gguf|A. kernels (ARC_GEMM_PLAN=1)", "b.gguf|S. spill scan (runz; 3 sets)")
  $okr = $rk.ok -and (@($rk.done.Keys) -join ";") -eq ($want -join ";") -and $null -ne (Get-KitDone $rk.done "a.gguf" "S. spill scan") -and
         $null -eq (Get-KitDone $rk.done "a.gguf" "P. proof") -and $rk.kept -match '(?m)^# model: b\.gguf' -and $rk.kept -notmatch 'not made|pp512|ended here'
  $okr = $okr -and -not (Read-KitFile $kf "release: 2026.12.04.01").ok -and -not (Read-KitFile ($kf + "`n# end: the kit finished, x") "release: 2026.12.03.01, commit abc1234").ok
  if (-not $okr) { $bad++ }
  Write-Host "$(if ($okr) { 'ok   ' } else { 'WRONG' }) resume: kept $(@($rk.done.Keys) -join ', ')"
  # (the card's thread at the end: by the name for the B-series, by the PCI id for the rest)
  $pf = 'inferzero: kernels compiled by OpenCL platform "Intel(R) OpenCL Graphics{0}" ({1}, driver 1, PCI id 0x{2}); platforms: x'
  foreach ($c in @(@(" (integrated)", "Intel(R) Arc(TM) Graphics", "7d55", "#129"), @("", "Intel(R) Arc(TM) Pro B60 Graphics", "e211", "#121"),
                   @("", "Intel(R) Arc(TM) Pro B70 Graphics", "e223", "#122"), @("", "Intel(R) Arc(TM) B580 Graphics", "e20b", "#123"),
                   @("", "Intel(R) Arc(TM) Pro B50 Graphics", "e212", "#124"), @("", "Intel(R) Arc(TM) A770 Graphics", "56a0", "#125"),
                   @(" (integrated)", "Intel(R) Arc(TM) B390 GPU", "b080", "#126"), @(" (integrated)", "Intel(R) Arc(TM) 140T GPU", "7d51", "#127"),
                   @(" (integrated)", "Intel(R) Arc(TM) 140V GPU", "64a0", "#128"), @(" (integrated)", "Intel(R) Iris(R) Xe Graphics", "9a49", "#130"),
                   @("", "Intel(R) Graphics [0xe2ff]", "e2ff", ""))) {
    $th = Get-KitThread ($pf -f $c[0], $c[1], $c[2])
    $okt = $(if ($c[3]) { $th.StartsWith($c[3] + " ") } else { $th -eq "" })
    if (-not $okt) { $bad++ }
    Write-Host "$(if ($okt) { 'ok   ' } else { 'WRONG' }) thread for $($c[1]): $(if ($th) { $th } else { '(none: the list)' })"
  }
  Write-Host "self-test: $(if ($bad) { "$bad WRONG" } else { 'all ok' })"
  if ($bad) { exit 1 }
  return
}

if ($Model.Count -eq 0) { Write-Host (Get-KitUsage); Write-Host ""; Write-Host "Give -Model with your model's path." -ForegroundColor Red; exit 1 }
$Only = @($Only | ForEach-Object { "$_" -split "[, ]+" } | Where-Object { $_ } | ForEach-Object { $_.ToUpper() })
foreach ($x in $Only) { if (@("A", "P", "S", "E", "G", "F", "D") -notcontains $x) { throw "-Only takes the steps A, P, S, E, G, F and D (not $x)" } }
if ($Only -contains "D") { $Depth = [switch]$true; $Quick = [switch]$false }
foreach ($m in $Model) { if (-not (Test-Path -LiteralPath $m)) { throw "model not found: $m" } }  # (-LiteralPath: [ ] in a name is no wildcard)
if (-not (Test-Path -LiteralPath $runz)) { throw "bin\runz.exe not found: run setup, or build it (.\build.ps1 zero\runz.cpp zero\serverz.cpp)" }
# (no other GPU job, a server of the user's included: gpu_guard would refuse every step, and the memory step must not
#  stop anything it did not start)
$busy = @(Get-Process runz, serverz, attn_bench, xw_peak, gpu_bench, ref_forward, gemm_check -ErrorAction SilentlyContinue)
if ($busy.Count) {
  Write-Host ("Another GPU job runs: " + (($busy | ForEach-Object { "$($_.ProcessName) ($($_.Id))" }) -join ", ") +
              ". Close it (a server of yours too) and start the kit again.") -ForegroundColor Red
  exit 2
}
$outGiven = [bool]$Out
if (-not $Out) { $Out = Join-Path (Get-Location) ("inferzero-kit-" + $(if ($Shared) { "shared-" } else { "" }) + (Get-Date -Format "yyyyMMdd-HHmm") + ".txt") }
# (the file and the models as full paths from where the kit was started: the runs start in the package folder, below,
#  and .NET's file calls do not follow PowerShell's location)
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$Model = @($Model | ForEach-Object { (Resolve-Path -LiteralPath $_).Path })
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("inferzero-kit-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force $tmp | Out-Null
$sb = New-Object System.Text.StringBuilder
$temps = @($env:TEMP, $env:TMP, [IO.Path]::GetTempPath()) | Where-Object { $_ } | ForEach-Object { $_.TrimEnd('\') } | Sort-Object -Unique
$tempAll = @($temps) + @($temps | ForEach-Object { Get-ShortPath $_ } | Where-Object { $_ })
$profAll = @($env:USERPROFILE, (Get-ShortPath $env:USERPROFILE)) | Where-Object { $_ }
$modelDirs = @($Model | ForEach-Object { Split-Path (Resolve-Path -LiteralPath $_).Path -Parent }) + @($Model | ForEach-Object { Get-ShortPath (Split-Path (Resolve-Path -LiteralPath $_).Path -Parent) } | Where-Object { $_ })
$hide = New-HideList $modelDirs $root $tempAll $profAll
$hostsAll = @($env:COMPUTERNAME)
try { $hostsAll += [System.Net.Dns]::GetHostName() } catch {}
try { $hostsAll += [System.Net.Dns]::GetHostEntry([System.Net.Dns]::GetHostName()).HostName } catch {}
$names = Get-Names $env:USERNAME $hostsAll
$modelFiles = @($Model | ForEach-Object { [IO.Path]::GetFileName($_) })
function Add-Line([string]$s) {
  if (Test-Dropped $s) { return }
  $s = Hide-Names $s $hide $names $modelFiles
  [void]$sb.AppendLine($s); Write-Host $s
}
# (the file as it stands, after every step: a kit that is stopped hard (the window closed, the PC off) leaves its
#  finished steps for the next run to resume)
function Save-Kit { try { [IO.File]::WriteAllText($Out, $sb.ToString().Replace("`r`n", "`n"), (New-Object Text.UTF8Encoding $false)) } catch {} }
$rel = "(not a package)"
$pb = Join-Path $root "bin\PREBUILT.txt"
if (Test-Path -LiteralPath $pb) { $rel = (Get-Content -Encoding UTF8 $pb | Select-Object -First 1) }
$commit = ""
try { $commit = (& git -C $root rev-parse --short HEAD 2>$null) } catch {}
$relLine = Hide-Names "release: $rel$(if ($commit) { ", commit $commit" })" $hide $names $modelFiles
# resume: -Out's file, or the newest kit file in this folder, when it is this release's and did not finish
$resume = $null
if (-not $NoResume) {
  $cands = @(if ($outGiven) { if (Test-Path -LiteralPath $Out) { Get-Item -LiteralPath $Out } }
             else { Get-ChildItem -LiteralPath (Get-Location).Path -Filter "inferzero-kit-*.txt" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1 })
  # (and the same card and layer: a -Device 1 or -Shared run's file is not this run's)
  $devLine = "device: $(if ($Device) { "ZE_AFFINITY_MASK=$Device" } else { 'the default' })"
  $shLine = "shared GEMM layer: $(if ($Shared) { 'on' } else { 'off' })"
  foreach ($c in $cands) {
    $ct = [IO.File]::ReadAllText($c.FullName)
    $rk = Read-KitFile $ct $relLine
    if ($rk.ok -and -not $ct.Replace("`r", "").Contains("`n$devLine`n")) { $rk.ok = $false; $rk.why = "another card's run (its device line is not '$devLine')" }
    if ($rk.ok -and -not $ct.Contains("`n$shLine")) { $rk.ok = $false; $rk.why = "$(if ($Shared) { 'not ' })a -Shared run" }
    if ($rk.ok) { $resume = $rk; $Out = $c.FullName }
    elseif ($outGiven) { Write-Host "Not resumed from $($c.Name): $($rk.why); a new file." }
  }
}
if ($resume) {
  [void]$sb.Append($resume.kept)
  Write-Host "Resumed: $Out keeps $($resume.done.Count) finished step(s) of an earlier run of this release; the others run now (-NoResume: a new file)."
}
# progress: a line a step, the time so far and an estimate of the rest (a run: from the model's size at first, a load
# at ~1 GB/s and 15 s of passes, then step A's own time)
$t0Kit = Get-Date
$script:kitThread = ""
$script:runSec = @{}
foreach ($m in $Model) { $script:runSec[$m] = 15 + (Get-Item -LiteralPath $m).Length / 1GB }
# (a step letter's console steps and runs, a model: A 1, P 3 runs (two and gemm_check), S about 10 sets, E 2 or 4, G 3,
#  F 2 (a server's load), D 4; only the letters that run: -Only's, and A for S, F for D)
$nE = $(if ($Quick) { 2 } else { 4 }); $nD = $(if ($Depth -and -not $Quick) { 4 } else { 0 })
$kitSteps = [ordered]@{ A = @(1, 1); P = @(1, 3); S = @(1, 10); E = @($nE, $nE); G = @(3, 3); F = @(1, 2); D = @($nD, $nD) }
$kitIn = @($kitSteps.Keys | Where-Object { -not $Only.Count -or $Only -contains $_ -or ($_ -eq "A" -and $Only -contains "S") -or ($_ -eq "F" -and $Only -contains "D") })
$script:runsLeft = 0
$script:stepAll = 0
foreach ($l in $kitIn) { $script:stepAll += $Model.Count * $kitSteps[$l][0]; $script:runsLeft += $Model.Count * $kitSteps[$l][1] }
$script:stepNo = 0
function Format-Span([double]$s) { $s = [math]::Max(0, $s); if ($s -lt 90) { "$([int]$s) s" } else { "$([int]($s / 60)) min" } }
# whether to run a step (its -Only letter, a resumed file's finished step); its console line. $runs: what it costs, in
# runs, for the estimate
function Test-KitStep([string]$m, [string]$letter, [string]$key, [int]$runs = 1) {
  if ($kitIn -notcontains $letter) { return $false }
  $script:stepNo++
  $script:runsLeft = [math]::Max(0, $script:runsLeft - $runs)
  $el = ((Get-Date) - $t0Kit).TotalSeconds
  $tag = "[kit $($script:stepNo)/$($script:stepAll), $(Format-Span $el)]"
  if ($Only.Count -and $Only -notcontains $letter) { return $false }
  if ($resume -and $null -ne (Get-KitDone $resume.done ([IO.Path]::GetFileName($m)) $key)) { Write-Host "$tag $key : in the file already, kept"; return $false }
  Write-Host "$tag $key (about $(Format-Span ($script:runsLeft * $script:runSec[$m] + $runs * $script:runSec[$m])) left)"
  return $true
}

# the defaults: the shell's switches cleared for the runs, put back at the end
$saved = @{}
foreach ($v in @(Get-ChildItem Env: | Where-Object { $_.Name -match "^(ARC_|INFERZERO_)" -and $_.Name -ne "ARC_DATA_DIR" })) {
  $saved[$v.Name] = $v.Value
  Remove-Item "Env:$($v.Name)"
}
# (driver and runtime switches stay as the user set them: their names, not values, go into the file as a warning)
$rtVars = @(Get-ChildItem Env: | Where-Object { $_.Name -match "^(ZE_|IGC_|NEO)" -and $_.Name -ne "ZE_AFFINITY_MASK" } | ForEach-Object { $_.Name } | Sort-Object)
$hadMask = Test-Path Env:ZE_AFFINITY_MASK
$oldMask = $env:ZE_AFFINITY_MASK
if ($Device) { $env:ZE_AFFINITY_MASK = $Device }
if ($Shared) { $env:ARC_GEMM_SHARED = "1" }  # (-Shared: every run on the shared layer; cleared at the end)

# P: the proof that this card computes what the engine should. The logits of tests\gemm_golden.ps1's base and short
# prompts, hashed as it hashes them (SHA-256, the first 16 hex digits of the --dump-logits file): equal hashes across a
# change, or across owners of the same card and driver, show the same numbers. Then gemm_check --quick: the matrix
# products against a CPU reference on this card, its summary and every case not ok.
function Invoke-Proof([string]$m) {
  Add-Line ""
  Add-Line "## P. proof: the golden prompts' logits (tests\gemm_golden.ps1's base and short) and gemm_check --quick"
  # (the ARC_* / INFERZERO_* switches are cleared for every run, as golden clears them; the driver's own variables
  #  stay as set, so their names head the proof: a hash unlike the reference may come from one of them)
  if ($rtVars.Count) { Add-Line "(driver variables set, not cleared: $($rtVars -join ' '); a hash unlike golden's may come from them)" }
  $prompt = Join-Path $root "tests\gemm_golden_prompt.txt"
  $eap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  foreach ($k in @(@{ id = "base"; a = @("--text-file", $prompt, "--chunk", "512", "--n", "16") },
                   @{ id = "short"; a = @("--tokens", "1,2,3,4", "--n", "16") })) {
    $dump = Join-Path $tmp "logits-$($k.id).bin"
    Remove-Item $dump -ErrorAction SilentlyContinue
    $o = & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $StepLimit -- $runz $m @($k.a) --dump-logits $dump 2>&1 | Out-String
    $code = $LASTEXITCODE
    $gen = $(if ($o -match "generation: (\d+) tokens") { $Matches[1] } else { "?" })
    if ($code -eq 0 -and (Test-Path -LiteralPath $dump)) {
      # (SHA-256 by .NET, not Get-FileHash: a Windows PowerShell started from PowerShell 7 can inherit a module path
      #  under which that cmdlet is missing, and the kit ended at step P, 2026-12-01; GitHub issue #3, hf-get.ps1)
      $sha = [Security.Cryptography.SHA256]::Create()
      $fs = [IO.File]::Open($dump, "Open", "Read", "Read")
      try { $hx = (($sha.ComputeHash($fs) | ForEach-Object { $_.ToString("X2") }) -join "") } finally { $fs.Dispose(); $sha.Dispose() }
      Add-Line ("logits $($k.id): " + $hx.Substring(0, 16) + ", $gen tokens generated")
    } else {
      Add-Line "logits $($k.id): not made (exit code $code)"
      foreach ($l in (($o -split "`r?`n") | Where-Object { -not (Test-Dropped $_) } | Select-LastLines 8)) { Add-Line $l.TrimEnd() }
    }
  }
  $gc = Join-Path $root "bin\gemm_check.exe"
  if (-not (Test-Path -LiteralPath $gc)) { Add-Line "gemm_check: not in bin\ (a package before 2026-12-01: build it, .\build.ps1 tools\gemm_check.cpp)" }
  else {
    $tsv = Join-Path $tmp "gemm_check.tsv"
    $o = & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $StepLimit -- $gc --model $m --quick --out $tsv 2>&1 | Out-String
    $code = $LASTEXITCODE
    foreach ($l in ($o -split "`r?`n")) { if ($l -match "^(gemm_check:|error:)") { Add-Line $l.TrimEnd() } }
    if (Test-Path -LiteralPath $tsv) {
      # (the cases FAIL or ERROR, and a pair of forms that "differs" (recorded, not failed), with the header that names
      #  their columns; at most 40. "ran", "not taken" and "skipped" are notes, not faults)
      $lines = @(Get-Content -Encoding UTF8 $tsv | Where-Object { $_ -notmatch '^#' })
      $bad = @($lines | Select-Object -Skip 1 | Where-Object { $c = $_ -split "`t"; $c.Count -gt 7 -and $c[7] -match '^(FAIL|ERROR|differs)$' })
      if ($bad.Count) { Add-Line $lines[0]; foreach ($l in ($bad | Select-Object -First 40)) { Add-Line $l } }
      # (why cases were skipped, counted by reason, a case's own MiB as N: #117's discrete cards skipped 936 of 1,006 and
      #  the file could not say why)
      $why = @($lines | Select-Object -Skip 1 | ForEach-Object { $c = $_ -split "`t"; if ($c.Count -gt 19 -and $c[7] -eq 'skipped') { $c[19] -replace '[0-9]+ MiB', 'N MiB' } })
      foreach ($g in ($why | Group-Object -CaseSensitive | Sort-Object @{ Expression = { $_.Count }; Descending = $true }, @{ Expression = { $_.Name }; Descending = $false } | Select-Object -First 8)) {
        Add-Line "skipped $($g.Count): $($g.Name)"
      }
    }
    if ($code -ne 0) { Add-Line "(gemm_check exit code $code)"; foreach ($l in (($o -split "`r?`n") | Where-Object { -not (Test-Dropped $_) } | Select-LastLines 8)) { Add-Line $l.TrimEnd() } }
  }
  $ErrorActionPreference = $eap
}
# S: the spill scan (docs/spills.md: the gate is each family's driver count). runz --spill-scan builds every kernel
# form the model takes on this GPU and prints each with the driver's spill bytes; the switches read once a process
# are a run each, so one run a switch set: the defaults; each env option of scripts\options.tsv that applies to this
# PC's kind (scripts\pc-kinds.ps1, as the launcher reads it) at its other value (both when the engine picks it);
# best-setups.tsv's rows for this PC's kind; with -Full the tuner's forms too (bench\gpu_sweep.ps1's lists, one value
# a run: for fitting kernels, not a merge gate). The forms that spill, merged over the sets, with the sets that made
# them; the forms in all and "not reached" once (the defaults' run)
function Get-SpillSets([string]$aOut) {
  $sets = [ordered]@{ "defaults" = @{} }
  $pc = @(); $src = ""
  # (the kind of the GPU the runs use: from the PCI id runz printed in step A, "PCI id 0xb080", by pc-kinds.ps1's own
  #  table, so the kit and the launcher agree; ZE_AFFINITY_MASK's card, not every card in the PC. The display adapters'
  #  names only when the id is missing; #117)
  try {
    . (Join-Path $root "scripts\pc-kinds.ps1")
    $id = [regex]::Match("$aOut", 'PCI id 0x([0-9a-fA-F]{4})')
    # (the platform runz chose, the quoted one: the line's "platforms: ..." lists every platform, an iGPU's too when the
    #  run is on a discrete card)
    if ($id.Success) { $pc = @(Get-KindsForId $id.Groups[1].Value ("$aOut" -match 'platform "Intel\(R\) OpenCL Graphics \(integrated\)"')) }
    if ($pc.Count) { $src = "the GPU the runs use, PCI id 0x$($id.Groups[1].Value)" }
    else { $pc = @(Get-PcKinds); $src = "the display adapters, every Intel GPU in this PC$(if ($id.Success) { " (PCI id 0x$($id.Groups[1].Value) not in the table)" })" }
  } catch {}
  $pcWords = @("b-series", "alchemist", "igpu-140t", "igpu-xe2", "igpu-xe-lpg", "igpu-xe-lp", "multi-gpu")
  $opts = @()
  $ot = Join-Path $root "scripts\options.tsv"
  if (Test-Path -LiteralPath $ot) { $opts = @(Import-Csv $ot -Delimiter "`t" -Encoding UTF8) }
  $idName = @{}
  $skipped = [ordered]@{}  # (a set left out -> why: said in the file)
  # (which options apply, as the launcher greys them (scripts\launcher-switches.ps1, Get-SwReason): the model's words
  #  that runz printed in step A ("model words: dense h8 mtp"), this PC's kind, one GPU; without the words, the PC's
  #  kind alone as before)
  $words = @()
  $mw = [regex]::Match("$aOut", '(?m)^model words: (.+?)\r?$')
  if ($mw.Success) { $words = @($mw.Groups[1].Value -split ' ' | Where-Object { $_ }) }
  # (a model with MTP: the defaults with --mtp too, so the drafter's own forms are scanned: the scan loads the MTP head
  #  only with --mtp, and a 140T owner's only spill warnings came from serverz --mtp; #127, #131 item 6)
  if ($words -contains "mtp") { $sets["defaults --mtp"] = @{} }
  $swOk = $false
  try { . (Join-Path $root "scripts\launcher-switches.ps1"); $swOk = $words.Count -gt 0 } catch {}
  $st = @{ words = $words; pc = $pc; gpus = 1; drafting = ($words -contains "mtp"); choice = @{} }
  foreach ($o in $opts) {
    if ($o.kind -ne "env" -or "$($o.on)".StartsWith("<") -or $o.name -notmatch '^ARC_') { continue }
    $idName[$o.id] = $o
    if ($swOk) {
      $why = Get-SwReason $opts $o $st
      if ($why) { $skipped[$o.name] = $why; continue }
    } else {
      $pw = @("$($o.applies)" -split ';' | ForEach-Object { $_.Trim() } | Where-Object { $pcWords -contains $_ })
      if ($pc.Count -and $pw.Count -and -not @($pw | Where-Object { $pc -contains $_ }).Count) { $skipped[$o.name] = "needs " + ($pw -join " or "); continue }
    }
    $d = "$($o.default)".Trim()
    $vals = $(if ($d -match '^off\b') { @($o.on) } elseif ($d -match '^on\b' -and $d -notmatch '^on\s*:') { @($o.off) } else { @($o.on, $o.off) })
    foreach ($v in $vals) { if ("$v" -ne "") { $sets["$($o.name)=$v"] = @{ $o.name = "$v" } } }
  }
  $bt = Join-Path $root "scripts\best-setups.tsv"
  if (Test-Path -LiteralPath $bt) {
    foreach ($b in @(Import-Csv $bt -Delimiter "`t" -Encoding UTF8)) {
      $bw = @("$($b.pc)" -split ';' | ForEach-Object { $_.Trim() } | Where-Object { $_ -and $_ -ne "-" })
      if (@($bw | Where-Object { $pc -notcontains $_ }).Count) { $skipped["best $($b.id)"] = "for " + ($bw -join " + "); continue }
      $e = @{}
      $no = ""
      foreach ($t in @("$($b.settings)" -split '[;, ]+' | Where-Object { $_ })) {
        $k, $v = $t -split '=', 2
        if ($k -eq "Opt" -and $idName.ContainsKey($v)) {
          $e[$idName[$v].name] = "$($idName[$v].on)"
          if ($skipped.Contains($idName[$v].name)) { $no = "its $($idName[$v].name): $($skipped[$idName[$v].name])" }
        }
        elseif ($k -eq "Npu" -and $v -eq "on") { $e["ARC_NPU"] = "1" }  # (the launcher's -Npu: serverz --npu on, ARC_NPU=1)
      }
      if ($no) { $skipped["best $($b.id)"] = $no; continue }
      if ($e.Count) { $sets["best $($b.id)"] = $e }
    }
  }
  if ($Full) {
    $gs = Join-Path $root "bench\gpu_sweep.ps1"
    if (Test-Path -LiteralPath $gs) {
      $txt = [IO.File]::ReadAllText($gs)
      foreach ($m in [regex]::Matches($txt, '"(ARC_[A-Z0-9_]+)\|([0-9 ]+)\|')) {
        foreach ($v in ($m.Groups[2].Value -split ' ' | Where-Object { $_ })) { $sets["$($m.Groups[1].Value)=$v"] = @{ $m.Groups[1].Value = $v } }
      }
      foreach ($m in [regex]::Matches($txt, '"[^"|]*\|((?:ARC_[A-Z0-9_]+=\S+ ?)+)"')) {
        $e = @{}
        foreach ($p in ($m.Groups[1].Value.Trim() -split ' ')) { $k, $v = $p -split '=', 2; $e[$k] = $v }
        $sets[$m.Groups[1].Value.Trim()] = $e
      }
    }
  }
  return @{ sets = $sets; pc = $pc; src = $src; skipped = $skipped; words = $words }
}
function Invoke-SpillScan([string]$m, [string]$aOut) {
  Add-Line ""
  $g = Get-SpillSets $aOut
  $sets = $g.sets
  Add-Line "## S. spill scan (runz --spill-scan once a switch set; this PC: $(if ($g.pc.Count) { $g.pc -join ' ' } else { 'kind not known' })$(if ($g.src) { " (from $($g.src))" }); $($sets.Count) sets$(if ($Full) { ', -Full' }))"
  Add-Line "model words: $(if ($g.words.Count) { $g.words -join ' ' } else { "not known (no 'model words' line from runz): the sets by the PC's kind alone" })"
  foreach ($k in $g.skipped.Keys) { Add-Line "skipped: $k ($($g.skipped[$k]))" }
  $forms = @{}  # (kernel|options -> spill, private, the sets)
  $eap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  $si = 0
  $moeSaid = $false
  foreach ($s in $sets.Keys) {
    $si++
    Write-Host "  [step S, set $si of $($sets.Count): $s]"
    $envs = $sets[$s]
    foreach ($e in $envs.Keys) { Set-Item "Env:$e" $envs[$e] }
    # (the depth pass, the forms past 16K, with the defaults only: a switch set's run is the load and the short passes,
    #  so 18 sets on a 125H stay minutes, not an hour. The other sets --spill-dry: their passes' kernels made, not run)
    # (@(...) around it: a one-element array from $(if) comes out a string, and a splatted string broke gpu_guard's
    #  arguments: the defaults' run failed, "the value of argument name is not valid", 2026-12-01)
    # (the --mtp set runs its passes, without the depth pass (the defaults' run has those forms): the drafting passes
    #  read the drafts back, so they are not made dry)
    $sa = @(if ($s -eq "defaults") { "--spill-scan" } elseif ($s -eq "defaults --mtp") { "--spill-scan", "--spill-depth", "0", "--mtp" }
            else { "--spill-scan", "--spill-depth", "0", "--spill-dry" })
    $o = & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $StepLimit -- $runz $m @sa 2>&1 | Out-String
    $code = $LASTEXITCODE
    $sum = [regex]::Match($o, '(?m)^spill-scan: (\d+ kernel forms .*?)\r?$')
    if ($code -ne 0 -or -not $sum.Success) {
      # (a scan that did not finish, a load out of memory most likely: once more without the depth pass and the second
      #  slot, so the card's forms are still had; the Researcher's review)
      Add-Line "set $s : the scan failed (exit code $code); again without the depth pass and the second slot"
      foreach ($l in (($o -split "`r?`n") | Where-Object { $_.Trim() -and -not (Test-Dropped $_) } | Select-LastLines 4)) { Add-Line "  $($l.TrimEnd())" }
      $sa2 = @("--spill-scan", "--spill-depth", "0", "--spill-no-batch") +
             @(if ($s -eq "defaults --mtp") { "--mtp" } elseif ($s -ne "defaults") { "--spill-dry" })
      $o = & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $StepLimit -- $runz $m @sa2 2>&1 | Out-String
      $code = $LASTEXITCODE
      $sum = [regex]::Match($o, '(?m)^spill-scan: (\d+ kernel forms .*?)\r?$')
      if ($code -eq 0 -and $sum.Success) { Add-Line "set $s : depth pass / batched slots not reached: memory (the first run failed)" }
    }
    foreach ($e in $envs.Keys) { Remove-Item "Env:$e" -ErrorAction SilentlyContinue }
    if ($code -ne 0 -or -not $sum.Success) {
      Add-Line "set $s : the scan failed (exit code $code)"
      foreach ($l in (($o -split "`r?`n") | Where-Object { -not (Test-Dropped $_) } | Select-LastLines 6)) { Add-Line $l.TrimEnd() }
      continue
    }
    Add-Line "set $s : $($sum.Groups[1].Value)"
    # (a MoE model's sets run their passes, a minute or more each on a big one: said once, so it is not taken for a hang)
    #  (the defaults' run is not dry, so the first dry set's runz line says it)
    if (-not $moeSaid -and $o -match 'not with a MoE model') { $moeSaid = $true; Write-Host "  (a MoE model: every set runs its passes, a minute or more each on a big model; not a hang)" }
    foreach ($x in [regex]::Matches($o, '(?m)^spill-scan: ((?:not reached|depth pass|passes run).*?)\r?$')) {
      if ($s -eq "defaults" -or $x.Groups[1].Value -notlike "not reached*") { Add-Line "  $($x.Groups[1].Value)" }
    }
    # (a dry set's read of what no kernel wrote: its forms may not be a real run's, said under the set)
    foreach ($x in [regex]::Matches($o, '(?m)inferzero: (--spill-dry: a .*?)\r?$')) { Add-Line "  $($x.Groups[1].Value)" }
    foreach ($f in [regex]::Matches($o, '(?m)^spill-scan: (\S+) \| spill (\d+) \| private (\d+) \| \w+ \| (.*?)\r?$')) {
      $key = $f.Groups[1].Value + "|" + $f.Groups[4].Value.Trim()
      if (-not $forms.ContainsKey($key)) { $forms[$key] = @{ kernel = $f.Groups[1].Value; opts = $f.Groups[4].Value.Trim(); spill = [int]$f.Groups[2].Value; priv = [int]$f.Groups[3].Value; sets = @() } }
      $forms[$key].sets += $s
    }
  }
  $ErrorActionPreference = $eap
  $sp = @($forms.Values | Where-Object { $_.spill -gt 0 } | Sort-Object { -$_.spill }, { $_.kernel })
  Add-Line "forms over every set: $($forms.Count), of them spilling: $($sp.Count) (spill and private bytes a thread; the sets that made each)"
  foreach ($f in $sp) {
    $ss = $(if ($f.sets.Count -eq $sets.Count) { "every set" } elseif ($f.sets.Count -gt 4) { "$($f.sets[0..3] -join ', ') and $($f.sets.Count - 4) more" } else { $f.sets -join ", " })
    Add-Line ("spill {0} | private {1} | {2} | {3} | {4}" -f $f.spill, $f.priv, $f.kernel, $ss, $f.opts)
  }
}
# one runz run through gpu_guard: its lines matching $keep go into the file under a heading
function Invoke-Step([string]$title, [string]$m, [string[]]$a, [hashtable]$envs, [string]$keep, [int]$t = 0) {
  if ($t -le 0) { $t = $StepLimit }  # (-StepLimit: a hung run ends after it; the depth runs pass their own)
  Add-Line ""
  Add-Line "## $title"
  foreach ($e in $envs.Keys) { Set-Item "Env:$e" $envs[$e] }
  # (Windows PowerShell 5.1 with "Stop" ends the script at a child's first stderr line: "Continue" here, so a failed
  #  run is written as its exit code and last lines. The console in UTF-8 for the run, so gpu_guard's copy of the
  #  output reaches this script as it wrote it and a name outside ASCII is matched. -ExecutionPolicy Bypass: a pwsh 7
  #  caller's 5.1 child would otherwise refuse gpu_guard.ps1)
  $eap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  $enc = [Console]::OutputEncoding
  try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding $false } catch {}
  $o = & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $t -- $runz $m @a 2>&1 | Out-String
  $code = $LASTEXITCODE
  try { [Console]::OutputEncoding = $enc } catch {}
  $ErrorActionPreference = $eap
  foreach ($e in $envs.Keys) { Remove-Item "Env:$e" -ErrorAction SilentlyContinue }
  Add-Line ("runz <model> " + ($a -join " ") + $(if ($envs.Count) { "  (" + (($envs.Keys | ForEach-Object { "$_=$($envs[$_])" }) -join " ") + ")" } else { "" }))
  foreach ($l in ($o -split "`r?`n")) { if ($l -match $keep) { Add-Line $l.TrimEnd() } }
  if ($code -ne 0) { Add-Line "(exit code $code)"; foreach ($l in (($o -split "`r?`n") | Where-Object { -not (Test-Dropped $_) } | Select-LastLines 12)) { Add-Line $l.TrimEnd() } }
  $script:StepOut = $o  # (the run's whole output: step S reads the GPU's PCI id from step A's)
}
# the processes started by one process, its children's children too
function Get-Descendants([int]$ppid) {
  $all = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
  $out = New-Object System.Collections.ArrayList
  $todo = New-Object System.Collections.Queue
  $todo.Enqueue($ppid)
  while ($todo.Count) {
    $q = $todo.Dequeue()
    foreach ($c in ($all | Where-Object { $_.ParentProcessId -eq $q })) { [void]$out.Add($c); $todo.Enqueue([int]$c.ProcessId) }
  }
  return , $out
}

Write-Host "The kit starts a server of its own for its memory step and stops only that one."
# (runz, serverz and gemm_check read their kernels from zero\kernels under the folder they start in: started from
#  elsewhere, every run failed with "cannot open zero/kernels/gemm.cl"; the caller's folder comes back at the end)
Push-Location $root
$kitDone = $false
try {
  if ($resume) {
    Add-Line ""
    Add-Line "# resumed $(Get-Date -Format 'yyyy-MM-dd HH:mm'): the steps above kept (this release's run that did not finish); the others run below$(if ($Only.Count) { ", only steps $($Only -join ' ')" })"
  } else {
  Add-Line "# inferzero contributor kit, $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
  Add-Line "release: $rel$(if ($commit) { ", commit $commit" })"
  Add-Line "OS: Windows $([Environment]::OSVersion.Version)"
  try {
    $cpu = (Get-CimInstance Win32_Processor -ErrorAction Stop | Select-Object -First 1).Name
    $ram = [math]::Round((Get-CimInstance Win32_ComputerSystem -ErrorAction Stop).TotalPhysicalMemory / 1GB)
    Add-Line "CPU: $cpu; RAM: $ram GB"
    foreach ($g in (Get-CimInstance Win32_VideoController -ErrorAction Stop)) { Add-Line "GPU: $($g.Name), driver $($g.DriverVersion), PCI $(if ("$($g.PNPDeviceID)" -match 'DEV_([0-9A-Fa-f]{4})') { $Matches[1] })" }
  } catch { Add-Line "(no system information: $($_.Exception.Message))" }
  Add-Line "device: $(if ($Device) { "ZE_AFFINITY_MASK=$Device" } else { 'the default' })"
  Add-Line "switches cleared for the runs: $(if ($saved.Count) { (@($saved.Keys | Sort-Object) -join ' ') } else { '-' })"
  Add-Line "step limit: $StepLimit s (a run longer is taken for a hang and stopped; the depth runs have their own)"
  Add-Line "shared GEMM layer: $(if ($Shared) { 'on (ARC_GEMM_SHARED=1, -Shared)' } else { 'off (the default)' })"
  if ($rtVars.Count) { Add-Line "warning: driver / runtime variables set (kept for the runs): $($rtVars -join ' ')" }
  if ($Only.Count) { Add-Line "steps: only $($Only -join ' ') (-Only)" }
  }
  Save-Kit
  Write-Host "[kit] $($script:stepAll) steps; about $(Format-Span ($script:runsLeft * $script:runSec[$Model[0]])) by the model's size (refined after step A from its run)"
  $runs = $(if ($Quick) { 1 } else { 2 })
  foreach ($m in $Model) {
    $mf = [IO.Path]::GetFileName($m)
    Add-Line ""
    Add-Line "# model: $mf ($([math]::Round((Get-Item -LiteralPath $m).Length / 1GB, 2)) GB)$(if ($resume -and @($resume.done.Keys | Where-Object { $_.StartsWith("$mf|") }).Count) { ' (continued: its kept steps are above)' })"
    # A: the plan log and the start lines (gemm-plan anywhere in a line: a glued fragment must not hide one). Its run's
    # time is the estimate's pace from here on
    $script:StepOut = ""
    $aKey = "A. kernels (ARC_GEMM_PLAN=1)"
    $aOut = Get-KitDone $(if ($resume) { $resume.done } else { @{} }) $mf $aKey
    $needA = (-not $Only.Count -or $Only -contains "S") -and $null -eq $aOut
    $runA = Test-KitStep $m "A" $aKey
    if ($runA -or $needA) {
      if (-not $runA) { Write-Host "  (step A runs too: step S reads its lines)" }
      $ta = Get-Date
      Invoke-Step $aKey $m @("--bench-pp", "512", "--n", "16") @{ ARC_GEMM_PLAN = "1" } "(gemm-plan|gemm-layer|^inferzero:|^loaded:|^model words:)"
      $aOut = $script:StepOut
      $script:runSec[$m] = [math]::Max(5, ((Get-Date) - $ta).TotalSeconds)
      # (-Shared: the layer's record of step A, one line a kernel form with its route and spill bytes; counted here, the
      #  spilling ones listed again. Check-only)
      if ($Shared) {
        $lf = @([regex]::Matches($aOut, '(?m)gemm-layer: form (\S+) \| (\S+) \| (\S+) \| spill (\d+) \| private (\d+) \|'))
        $sp = @($lf | Where-Object { [int]$_.Groups[4].Value -gt 0 })
        $kinds = @($lf | ForEach-Object { $_.Groups[1].Value } | Select-Object -Unique) -join ", "
        Add-Line "shared layer: $($lf.Count) kernel forms recorded$(if ($kinds) { " (GPU kind $kinds)" }), $($sp.Count) of them spilling"
        foreach ($f in $sp) { Add-Line ("  spills: {0} | {1} | {2} bytes" -f $f.Groups[2].Value, $f.Groups[3].Value, $f.Groups[4].Value) }
      }
      Save-Kit
    }
    if (-not $script:kitThread) { $script:kitThread = Get-KitThread "$aOut" }  # (for the last line: where to post)
    # P: the proof (the logits' hashes, gemm_check --quick)
    if (Test-KitStep $m "P" "P. proof" 3) { Invoke-Proof $m; Save-Kit }
    # S: the spill scan (every kernel form on this GPU, the driver's spill count; one run a switch set)
    if (Test-KitStep $m "S" "S. spill scan" 10) { Invoke-SpillScan $m $aOut; Save-Kit }
    # E: speed
    for ($i = 1; $i -le $runs; $i++) {
      $k1 = "E. speed, prompt 512 + generation 128 (run $i)"
      if (Test-KitStep $m "E" $k1) { Invoke-Step $k1 $m @("--bench-pp", "512", "--n", "128") @{} "^(pp\d|tg\d|prompt:|generation:)"; Save-Kit }
      $k2 = "E. speed, prompt 4096 (run $i)"
      if (Test-KitStep $m "E" $k2) { Invoke-Step $k2 $m @("--bench-pp", "4096", "--n", "1") @{} "^(pp\d|prompt:)"; Save-Kit }
    }
    # G: launches and the kernels' counts
    $k = "G. launches a generated token (ARC_LAUNCH_STATS=1)"
    if (Test-KitStep $m "G" $k) { Invoke-Step $k $m @("--bench-pp", "512", "--n", "32") @{ ARC_LAUNCH_STATS = "1" } "^(launches:|tg\d)"; Save-Kit }
    # (each kernel's row: its time, launches, bytes a call, GB/s and share of the GPU's measured peak, a GEMM's TOPS; the
    #  table's first lines say the peak and the GPU time in all)
    $k = "G. generation profile (--prof-gen)"
    if (Test-KitStep $m "G" $k) { Invoke-Step $k $m @("--bench-pp", "512", "--n", "32", "--prof-gen") @{} "(launches\)|tg steps|GPU time by kernel|measured [0-9]+ GB/s|int8 TOPS \()"; Save-Kit }
    $k = "G. prompt profile (--prof)"
    if (Test-KitStep $m "G" $k) { Invoke-Step $k $m @("--bench-pp", "512", "--n", "1", "--prof") @{} "(launches\)|GPU time by kernel|measured [0-9]+ GB/s|int8 TOPS \()"; Save-Kit }
    # F: --ctx auto in the server: its memory line, then the server it started is stopped (by process, not by name).
    # D needs its context: F runs for it when no earlier run of this file has F
    $fKey = "F. memory (serverz --ctx auto)"
    $fOld = Get-KitDone $(if ($resume) { $resume.done } else { @{} }) $mf $fKey
    $autoCtx = 0
    if ($null -ne $fOld -and $fOld -match '(?m)^loaded in [\d.]+ s \|.*\| ctx (\d+)( in each of \d+ slots)? \|') { $autoCtx = [int]$Matches[1] }
    $runF = Test-KitStep $m "F" $fKey 2
    $needF = $Depth -and -not $Quick -and (-not $Only.Count -or $Only -contains "D") -and $null -eq $fOld
    if ($runF -or $needF) {
    if (-not $runF) { Write-Host "  (step F runs too: the depth runs take its context)" }
    Add-Line ""
    Add-Line "## $fKey"
    $log = Join-Path $tmp "serverz.log"
    Remove-Item $log, "$log.out" -ErrorAction SilentlyContinue
    $p = Start-Process powershell -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $guard, "-TimeoutS", "900", "--",
                                                  $serverz, "-m", $m, "--port", "18999", "--ctx", "auto") -PassThru -WindowStyle Hidden `
                                -RedirectStandardOutput "$log.out" -RedirectStandardError $log
    $t0 = Get-Date
    $fState = "wait"
    while (((Get-Date) - $t0).TotalSeconds -lt 840) {
      Start-Sleep -Milliseconds 500
      if ((Test-Path -LiteralPath $log) -and (Select-String -Path $log, "$log.out" -Pattern "listening on" -Quiet -ErrorAction SilentlyContinue)) { $fState = "listening"; break }
      if ($p.HasExited) { $fState = "ended"; break }
    }
    $fWait = [int]((Get-Date) - $t0).TotalSeconds
    foreach ($c in (Get-Descendants $p.Id)) { if ($c.Name -eq "serverz.exe") { Stop-Process -Id $c.ProcessId -Force -ErrorAction SilentlyContinue } }
    $p.WaitForExit(30000) | Out-Null
    $fRc = $(if ($p.HasExited) { $p.ExitCode } else { "?" })
    # (each line once: gpu_guard copies the server's lines to both of its outputs)
    $seenF = New-Object 'System.Collections.Generic.HashSet[string]'
    $autoCtx = 0
    foreach ($f in @($log, "$log.out")) {
      if (Test-Path -LiteralPath $f) {
        foreach ($l in (Get-Content -Encoding UTF8 $f)) {
          # (and the server's "X GiB of the weights in host memory" line: its plan can put more of the weights on the
          #  host than runz's, the encoder reserve and the snapshots counted, and the excerpt dropped it; #123's B580)
          if ($l -notmatch "memory \(--ctx auto\)|--ctx auto|loaded|context|of the weights in host memory|error|failed") { continue }
          $l2 = ($l -replace '^\S+ \S+ [IWE] ', '').TrimEnd()
          # (the context the server chose: its "loaded in ... | ctx N |" line. Not "--ctx auto: N tokens", the model
          #  list's line, which a loading server does not print: the first version read that one and a mock printing it
          #  passed, 2026-11-30. A mock must print the real program's lines, checked against a real log)
          # (with several slots the line says "ctx N in each of K slots": N, one slot's, which one prompt can fill)
          if ($l2 -match '^loaded in [\d.]+ s \|.*\| ctx (\d+)( in each of \d+ slots)? \|' -and $autoCtx -eq 0) { $autoCtx = [int]$Matches[1] }
          if ($seenF.Add($l2)) { Add-Line $l2 }
        }
      }
    }
    # (how the server's run ended, always a line: #117's Inkling F printed nothing, and a server that is killed or
    #  crashes prints none of the lines above)
    $fLast = @(foreach ($f in @($log, "$log.out")) { if (Test-Path -LiteralPath $f) { Get-Content -Encoding UTF8 -LiteralPath $f } }) |
      Where-Object { $_.Trim() -and -not (Test-Dropped $_) } | Select-LastLines 12
    if ($fState -eq "listening") { Add-Line "(the server was listening after $fWait s; the kit stopped it)" }
    else {
      if ($fState -eq "ended") { Add-Line "(the server ended before listening, after $fWait s: exit code $fRc$(if ("$fRc" -eq '124') { ', gpu_guard timeout' }); its last lines:)" }
      else { Add-Line "(no ""listening on"" from the server after $fWait s: the kit stopped it; its last lines:)" }
      foreach ($l in $fLast) { Add-Line "  $($l.TrimEnd())" }
    }
    Save-Kit
    }
    # E at depth: one prompt pass (ARC_BENCH_RUNS=1) of each length up to the limit F found, then 128 generated tokens
    if ($Depth -and -not $Quick -and (-not $Only.Count -or $Only -contains "D")) {
      $lim = $(if ($autoCtx -gt 0) { $autoCtx - 128 - 16 } else { 0 })
      if ($lim -le 0) { Add-Line ""; Add-Line "## E at depth: skipped (F gave no --ctx auto context)" }
      $lens = @(4096, 32768, 131072 | Where-Object { $_ -lt $lim }) + $(if ($lim -gt 0) { @($lim) } else { @() })
      foreach ($L in $lens) {
        if (-not (Test-KitStep $m "D" "E at depth, prompt $L +")) { continue }
        Invoke-Step "E at depth, prompt $L + generation 128$(if ($L -eq $lim) { ' (the limit)' })" $m @("--bench-pp", "$L", "--n", "128") @{ ARC_BENCH_RUNS = "1" } "^(pp\d|tg\d|tg steps)" (600 + [int]($L / 20))
        Save-Kit
      }
    }
  }
  Add-Line ""
  Add-Line "# end: the kit finished, $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
  $kitDone = $true
} finally {
  Pop-Location  # (first: a write below that throws must not leave the caller in the package folder)
  # (a file the kit began but did not finish (Ctrl+C, an error) says so in its last line, so it is told from a finished
  #  one; #117)
  if (-not $kitDone -and $sb.Length) { Add-Line ""; Add-Line "# the kit ended here, not finished (stopped or an error)" }
  if ($Shared) { Remove-Item Env:ARC_GEMM_SHARED -ErrorAction SilentlyContinue }
  foreach ($n in $saved.Keys) { Set-Item "Env:$n" $saved[$n] }
  if ($hadMask) { $env:ZE_AFFINITY_MASK = $oldMask } elseif ($Device) { Remove-Item Env:ZE_AFFINITY_MASK -ErrorAction SilentlyContinue }
  [IO.File]::WriteAllText($Out, $sb.ToString().Replace("`r`n", "`n"), (New-Object Text.UTF8Encoding $false))
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host ""
Write-Host ("Done. Attach $Out to a comment in " + $(if ($script:kitThread) { "your card's thread, https://github.com/rizagp/inferzero/issues/$($script:kitThread.Substring(1))" }
            else { "your card's thread (#121-#131, CONTRIBUTING.md section 1)" }) + ", with the card, OS, driver and release.")
