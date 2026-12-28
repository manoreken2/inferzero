# The server's log and metrics

The server (`serverz`) writes its log to stderr and, since 2026-11-23, to a file by default on both systems:

| | Windows | Linux |
|---|---|---|
| this run | `%USERPROFILE%\.inferzero\logs\server.log` | `~/.inferzero/logs/server.log` |
| earlier runs | `server_<date>_<time>.log` / `.zip` in the same folder | the same |

- The file is written anew at each start (see [Old logs](#old-logs)).
- `--log-dir D` (serverz, `zero-launcher.sh`, `zero-server -LogDir D`) or `ARC_LOG_DIR=D` puts all of them in D.
  `ARC_DATA_DIR` moves the default folder with the rest of the data. A folder that cannot be written gives a `W`
  line and the default one; when that cannot be written either, the log stays on stderr only.
- stderr still gets every line: the terminal, `journalctl --user -u inferzero -f` for the systemd service, and
  `docker logs` show it as before.
- `zero-server logs`, `./zero-launcher.sh --logs` and the launcher's Log tab read the file.
- `--log-file F` keeps one more copy, appended. `--log-disable` turns the log and the file off.
- **Docker:** `compose.yaml` mounts `~/.inferzero`, so `~/.inferzero/logs` survives the container. An
  `ARC_LOG_DIR` must point inside a mounted folder to survive it too.

When the GPU fails, the error lines and a crash report go into the file too. The hang marker names the log of that
run (`log=`), and the next start's refusal says where it is. On Linux, after a hang or a lost GPU, the kernel's last
lines (`journalctl -k`, or `dmesg`, where readable) follow. The xe / i915 driver's "job timedout" or "GT reset" lines
there tell a timeout from a fault. To see them yourself after a GPU loss:

```bash
journalctl -k -n 50 --no-pager | grep -iE 'xe|i915|gpu|drm'
```

`GET /metrics` gives the same numbers in Prometheus' format. The code is in `src/log.h` (the log),
`src/server_log.h` (the file and its rotation), `tools/server_startup.h` (the first lines) and
`tools/server_metrics.h` (the metrics).

## A line

```
2026-11-12 14:58:09.716 I [chatcmpl-arc1] prompt 16 tok (cached 0) 0.2 s (68.6 t/s) | gen 16 tok 1.0 s (16.50 t/s) | length | first token 0.23 s | ctx 32/8192 | slot 0
```

- **Prefix:** the local date and time to the millisecond, then the level: `E` error, `W` warning, `I` info, `D` debug.
- **One write per line, under a lock:** a line printed in parts by one thread is held until its end, so another
  thread's line cannot land inside it.
- **Lines without the prefix:** `progress: P % <step>` while a model loads. `zero-server` and the launcher read these for
  their progress bars, so they stay as they were. One is written per 5 points or 2 s, plus each step's first and last
  (~20 a load, ~100 before).

## The options

| Option | What it does |
|---|---|
| `--log-verbosity N`, `-lv N` | 0 errors only, 1 + warnings, 2 + info (default), 3 + debug. Names work too: `error`, `warn`, `info`, `debug`. `ARC_LOG_LEVEL` sets the same. |
| `--log-timestamps on\|off` | the date and time in front (default on); off leaves the level letter |
| `--log-colors auto\|on\|off` | colors for W / E / D; auto: in Windows Terminal only (on Linux a terminal whose `TERM` is not `dumb`), never in a redirected log; on: always, a redirected `server.log` too |
| `--log-dir D` | the log file's folder (also `ARC_LOG_DIR`): `D/server.log` this run, the earlier runs next to it (above) |
| `--log-file F` | every line to F as well (appended), except a crash report: that goes to stderr and `server.log` only. Not rotated: it grows for as long as servers append to it, so point it at a file you clear yourself. Refused when F is the file stderr already goes to (zero-server's `server.log`) |
| `--log-disable` | no log and no log file, not even the `progress:` lines (zero-server's and the launcher's bars stay empty); a crash report is still written |

runz and the other tools print as before, byte for byte: the bench scripts parse their output.

## What the log says

**At start**, before the model:
- **Build:** `inferzero 2026.11.12.12 (built …, commit …)` from `bin\PREBUILT.txt` in a package, else "built from source".
- **System:** the Windows build (on Linux the distribution and the kernel), the CPU, logical processors, RAM (total
  and free).
- **GPU:** name, driver, EUs, clock, memory (shared with the CPU or its own), XMX, sub-group sizes.
- **Switches:** every `ARC_*` variable set (any case), with its value; your user folder in a value shows as
  `%USERPROFILE%`. A name with TOKEN, SECRET, PASS, KEY, AUTH, CRED or COOKIE shows `(set)` only.
- **Options:** the speed and accuracy options in effect, by their titles in `scripts/options.tsv`
  ([options.md](options.md)): `options: CPU experts: off; Copy drafting; Resident weights (12)`, or `none (the
  defaults)`. It names an env option whose variable is set and a flag option on the command line, however they were
  chosen (a launcher, `zero-server -Opt`, Docker's `OPTIONS`, by hand). A value the catalog doesn't name shows as
  `(NAME=value)`. Flags outside the catalog that change what a model answers are named too, such as
  `f32 attention (--attn-f32)` or `Prompt chunk (--chunk 2048)`; `--think-budget` isn't: the launchers always pass it.
- **GPU line:** after the NPU and speech to text have started (its probe would hide the NPU from them).

**At each model load:**
- **`loaded in …`:** layers, context, chunk, GPU memory, resident or just-in-time weights.
- **`model:`:** arch, layers, embedding, heads / KV heads, head size, FFN, vocab, trained context, experts, file size and type.
- **`memory (--ctx auto):`:** how the device's memory was shared out: kept free, snapshots, encoders and speech to
  text, weights, MTP / drafter, buffers, the context (and per 1K tokens), what is left. With `--ctx auto` only; with
  `--slots` or `--gpus` the numbers are one slot's on one GPU and "left" is not shown.

**Per request:**
- **The completion line** (above): prompt tokens and how many came from a cache, prompt time and speed, generated
  tokens, time and speed, the finish reason, the drafters' accepted drafts. Then the time to the first token (from the
  request's arrival), the context used / served, and the slot.
- **An access line for every request the server answers** (the handler, the remote sign-in gate, OPTIONS): `POST /v1/chat/completions 200 726 B 1874 ms 127.0.0.1`. A GET that succeeds
  (the web UI's and the launcher's polls), HEAD, OPTIONS and `/tokenize` / `/detokenize` show at debug only. A poll that
  keeps failing (e.g. `/health` while no model is loaded) is logged once per path and status, and again after it
  worked. A request refused before it is read (a malformed line, a DNS-rebinding Host, another site's Origin, a
  body too slow) is a `W HTTP 403, connection closed: ...` line. The method is one of HTTP's or "other", and control
  characters in a path show as `?`, so a request cannot write lines of its own.
- **Errors:** a 4xx reply is a `W` line with its message, a 5xx an `E` line, e.g.
  `W POST /v1/chat/completions 400 353 B 19 ms 127.0.0.1 | the request exceeds the available context size (prompt 20010 tokens, context 8192 tokens), try increasing it`.
- **At debug (`-lv 3`), llama.cpp's three lines:** `prompt eval time = … ms / N tokens (… ms per token, … tokens per second)`, `eval time`, `total time`.

**When the GPU ends the process:** an `E` line says what happened in words where the code is sure: device lost (the
GPU was reset: a driver timeout or a fault; the process must restart), out of memory, the driver not started. A
failed device allocation names its size, the GPU and what the engine had allocated, then the GPU budget and use and
the free RAM. A kernel that fails names itself, its launch size and, while it waited, the last 64 launches.

**The GPU failsafe** ([gpu-failsafe.md](gpu-failsafe.md)), `E` lines:
- `inferzero: GPU hang: GPU 0: the work it was given did not finish within 60 s (ARC_GPU_WAIT_S) (the last kernel
  launched: attn_x8, in attn_bench)`, and then `no GPU work starts again until the computer restarts (marker …)`.
  Exit code 3. The limit is on only when `ARC_GPU_WAIT_S` is set (`bench/gpu_guard.ps1` sets it for test runs).
- `inferzero: GPU lost: Level Zero error 0x70000001 (device lost: …) at …`: the driver reset the GPU. Exit code 4,
  the marker written.
- Any other Level Zero failure mid-work: the error line as before, exit code 5.
- At start, while the marker is from this start of the computer: `inferzero: a GPU hang at 03:51 UTC in attn_x8
  (attn_bench): restart the computer (Restart, not Shut down) before using the GPU again (or delete …, run runz --clear-hang, or set
  ARC_IGNORE_HANG=1)`, exit code 3. A marker from an earlier start is deleted with an `I` line; one that cannot be
  read is a `W` line and ignored.
- `ARC_WAIT_STATS=1`: `inferzero: the longest single GPU wait: … s` at the end of the run.

## Copying the log for an issue

The launcher's Log tab has **Copy for an issue**: the log since the start as a GitHub code block, the user folder as
`%USERPROFILE%` and the user name taken out of paths (`\Users\<user>`), the `progress:` lines left out, at most 2,040
lines (the first 40, which name the build, system, GPU and switches, and the last 2,000). Paste it into the issue.

## Old logs

At each start the last log moves to `server_<date>_<time>.log` in the same folder, named by its last line's local
time, for example `server_2026-11-12_14-13-48.log`. The names sort by time, and they keep `.log`, so a double-click
opens them.
- The newest 10 stay as they are (if zipping fails, the logs stay unzipped, 30 at most).
- Older ones each go into a zip of the same name (`server_2026-11-12_14-13-48.zip`), keeping their time.
  `zero-server` compresses them (about 10x smaller); serverz itself stores them uncompressed. Every Windows, and
  `unzip` on Linux, opens them.
- A zip older than 90 days, or past 200 MB together, is removed, oldest first.
- `zero-server` rotates before it starts serverz and sends serverz's stderr into `server.log`. serverz sees that and
  leaves the file alone. Started any other way (`zero-launcher.sh`, systemd, docker, by hand), serverz rotates and
  opens the file itself.
- **One server per logs folder owns `server.log`:** it holds `server.lock` there for its whole run. A second server
  in the same folder (started twice, or by hand next to `zero-server` or a service) rotates nothing. It writes
  `server_pid<N>.log` and says so in a `W` line. A `server.log` that cannot be moved (open in another program) is
  never truncated: that run writes `server_pid<N>.log` too.
- **A long run rolls over at 256 MB:** `server.log` becomes an earlier run and starts anew, so a service at `-lv 3`
  doesn't grow one file without end.
- **After a GPU hang,** while the hang marker refuses starts, nothing is rotated, so the run the marker names stays.
- `zero-server -LogDir D` is kept (in `log-dir.txt`) for later starts, `logs` and `doctor`; `-LogDir default` forgets it.
  A relative folder is made absolute.
- Before 2026-11-23 the current log was `%USERPROFILE%\.inferzero\server.log`, at the folder's top. The first start
  after the update moves it into `logs` as an earlier run.

## `GET /metrics`

Prometheus' text format. The names are vLLM's, with `inferzero:` in place of `vllm:`, so a vLLM Grafana dashboard
works with that prefix changed. Numbers only, never a prompt's text. Every series but `http_requests_total` has the label `model_name` (the served
alias); control bytes in a label show as `?`.

| Kind | Names |
|---|---|
| gauges | `num_requests_running`, `num_requests_waiting`, `kv_cache_usage_perc` (the last request's context use, 0 to 1), `context_max_tokens`, `gpu_memory_bytes`, `model_info{arch,ctx,gpus}` |
| counters | `prompt_tokens_total`, `generation_tokens_total`, `prefix_cache_queries_total`, `prefix_cache_hits_total`, `spec_decode_num_draft_tokens_total`, `spec_decode_num_accepted_tokens_total`, `request_success_total{finished_reason}`, `http_requests_total{method,handler,status}` |
| histograms (vLLM's buckets) | `time_to_first_token_seconds`, `e2e_request_latency_seconds`, `time_per_output_token_seconds`, `request_prefill_time_seconds`, `request_decode_time_seconds`, `request_prompt_tokens`, `request_generation_tokens` |

A request the client cancelled counts as `finished_reason="abort"` (its times stay out of the histograms).
`handler` is the API's path (`/v1/chat/completions`, `/api/chat`, …); any other path counts as `other`, so the series
stay few. Through remote access, `/metrics` needs the sign-in like every other page.

## For code

New messages use `LOG_ERR / LOG_WRN / LOG_INF / LOG_DBG(fmt, …)`. The old `fprintf(stderr, …)` calls became
`zlog::eprintf(…)`: info, or a level from the line itself: E for "error" / "fatal" / "crashed" at its start
(also after a tag such as `inferzero: `), "error 0x" near the start, "out of memory" or "device lost" anywhere; W for
"warning", "failed", "cannot", "could not", "not found" at its start. The Level Zero errors, a missing driver and
the GPU running out of memory are `LOG_ERR` by name. The `LOG_*` macros also hand their arguments to an `fprintf` that
never runs, so the compiler checks the format (C4477) as it did for the old calls. A line that a program reads goes
through `zlog::raw` (no prefix), and so does the server's usage text. A line a thread had not finished (printed without its `\n`) is lost if the process crashes or ends with `_Exit`; every
message ends with its `\n` today. The crash report (`src/crash_log.h`, `zrt::print_last_launch`) writes plainly, so a
crash never waits on the log's lock.
