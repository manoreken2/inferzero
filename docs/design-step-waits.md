# Design: the host waits inside a generation step, and removing them (2026-12-03)

Checked twice by the Researcher, then by an independent review whose findings are folded in below. Its place in the
work: [plan-2026-11-30.md](plan-2026-11-30.md), Inkling's speed plan, point 6.

## What the review changed

- **The B60's `routing reads 13030 ms` is almost all its 4K prompt.** 128 tokens at 35.3 tok/s take ~3.6 s. On a B60
  every Inkling expert is cached, and `ARC_XALL` (on by default on discrete cards; on every GPU since 2026-12-03) skips the routing read in
  generation, so its one-token steps likely have no routing waits at all. The `host, one-token steps:` line, printed
  only when there were such waits, will tell.
- **Replay gave nothing even where a step has no mid-token wait** (the dense 27B: 23.65 -> 23.44). On the B60 a launch
  costs ~2.5 us of host time, overlapped with the GPU ([inkling2.md](inkling2.md): fewer launches gave +0.7 % at
  most). The step's time is GPU time in slow kernels: Inkling's decode attention, `ink_mix` with one work-group a
  token, the small GEMVs. That is the Inkling speed plan's work, not this design's.
- **One segment a token can be slower:** replay appends a segment only after the host has compared all its launches,
  so one segment serializes the host's pass with the GPU's. The goal becomes **no host wait mid-token**, with
  segments appended every N launches.
- **The real mid-token waits are elsewhere:**
  - `fill()` (a `clEnqueueFillBuffer` that does a full `zrt::sync()`) in every MoE layer's combine for Flash Next,
    DeepSeek-V4.1 and Gemma 4;
  - Inkling's `ink_copy` buffer copies, which cut a segment at every block's first layer and every loop pass.

## Step 0: measure first (no change to results)

For one-token steps alone, the exit line and `ARC_LAUNCH_STATS` give:
- host waits per token, by cause (`wait_guarded` / `event_wait` counted too, which `ARC_LAUNCH_STATS` misses today);
- segments per token;
- **GPU idle per token:** the step's wall time minus the sum of its kernels' times (`--prof`).

Run every model on the laptop. Ask the B60 / B70 owners for the `host, one-token steps:` line and a `--prof`
generation run. Each step below is built only where these numbers show its cost.

**Done 2026-12-03** (before-after.md has the laptop's numbers): `ARC_LAUNCH_STATS=1 runz <model> --bench-pp 512 --n
64 --prof-gen` prints `host waits per token` with its table by cause, `segments per token` and `GPU idle per token`.
The older `host, one-token steps:` line is **not** the whole routing count: it times only `ensure()`'s path, not the
split path's routing read before the cached experts run (`engine_moe.h`, `xsplit`), which was 38-85 ms a token on the
laptop while that line said 1 ms over the run. Read the routing waits from the new table (`MoE routing read`).

## Step 1: the mid-token waits that cost a sync, bit for bit

- **`fill()` in the MoE combine** (`engine_moe.h` ~603-604: Flash Next, DeepSeek-V4.1 and Gemma 4; Inkling when
  unfused) and DeepSeek-V4.1's `fill(ds_cand_)` (`engine_ds41.h` ~749): a zero-fill kernel instead, or `moe_combine`
  writing instead of adding.
- **Inkling's `ink_copy`** (`engine_inkling.h` ~1214-1216, ~1312, ~1317-1319): a copy kernel instead of
  `clEnqueueCopyBuffer`, so no cut and no change to replay.
- **`ARC_XCPU`'s result copy into `my_`** (`cpu/engine_xcpu.h` ~236) and the expert cache's `fill()` /
  `commit_front()` barriers (`xcache.h` ~705, ~733): appended on the copy engine or as kernels, so they don't cut.
- **The split layer's expert table** (`engine_moe.h` ~545, `ARC_XSPLIT_TAB=1`, the default): the row of `xaddr` that
  the missed experts' kernels read was copied into `xt_tab_` by a blocking write, two waits a split layer (most of
  Flash Next's ~65 writes a token with misses). Now through pinned host staging with a slot per layer and an appended
  copy, as `write_lists` does: a slot is written again only at its layer's next split, after that layer's routing read
  has waited for the queue. `zrt::gpu_writes` still counted; on an error appending the copy, a sync before it goes on.
  `ARC_XLIST_SYNC=1` gives the blocking write as before.
- **Gemma 4** is out of scope: it waits for its rebuild on the shared layer.

**Done 2026-12-03:**

- The combine's `fill()` and DeepSeek-V4.1's `fill(ds_cand_)` / `fill(ds_nsel_)`: a zero-fill kernel (`zfill_w`).
- `ink_copy`: a copy kernel (`wcopy_w`).
- `ARC_XCPU`'s copy into `my_`: the copy kernel reading the CPU's rows in host USM, opt-in as `ARC_XCPU_KCOPY=1`.
  It can't run on the laptop, since an iGPU has no RAM tier, and a kernel reading a host pointer that is not
  device-readable host USM would be a device-lost. So:
  - `copy_from_host_k` checks the source with `zeMemGetAllocProperties` / `zeMemGetAddressRange`: host USM whose
    allocation covers the range. Anything else gets the appended copy and one warning. `runz --host-usm-check`
    checks it on a driver without `ARC_XCPU`: passed on the laptop (driver 32.0.101.9175), 6 of 6 cases (host USM, whole
    and in part: true; malloc, device memory, two ranges past the end: false). The owners run it first. Reading its
    result:
    - WRONG on the malloc or device-memory case: a real failure. Report it; `ARC_XCPU_KCOPY` must stay off there.
    - WRONG on only the two "past the end" cases: not a failure. A driver that reports the allocation's size rounded
      up (to a page or 64 KB) through `zeMemGetAddressRange` gives this, and the copy kernel still stays inside the real
      allocation, whose rows lie well inside it.
  - It becomes the default in a commit of its own, once a B60 / B70 owner's `--dump-logits` with
    `ARC_XCPU_KCOPY=0` and `=1` hash equal on Flash Next, with the `ARC_LAUNCH_STATS` lines.
- The split layer's expert table: as above.

**Held: the expert cache's `fill()` barrier.** `commit_front()`'s barrier (`xcache.h` ~756) costs no cut: it comes
right after `fill_commit_at`'s event wait, which follows the routing read's sync, with no kernel since. `fill()`'s
`AppendBarrier(imm, F.start)` (~712) is the only real cut: one per layer that queues a fill, after `moe_combine`.

- Why it could go: the slot a fill overwrites holds another layer's expert (`fill()` skips this layer's). Every kernel
  that read it was queued either at an earlier layer of this token or in an earlier token. Either way it was queued
  before this layer's routing read, which waited for the queue, so the kernel has finished. A later layer sees the
  slot as not cached (`where` set to -1), so it never reads the slot mid-copy.
- Why it stays: if that ordering is ever wrong (a path that skips the routing read's wait, a drafter's layer), the
  result is a silent race on expert weights: wrong logits now and then, never a crash. It can't be tested on the
  laptop, and it saves one cut per filling layer, on discrete cards only.
- Revisit only if the owners' `ARC_LAUNCH_STATS` show `expert cache: fill` cuts as a real share of a token's
  segments. Then as an opt-in, with a stress test: a cold cache and many fills, bit for bit against the barrier.

Each change is a commit of its own: `--dump-logits` bit for bit, then the waits and segments per token before and
after.

## Step 2: the step's first writes without a round trip

The blocking writes before the first kernel: the embedding row (`engine.h` ~2192), `ple_tok_` (~2195), Flash Next's
`ple_emb_` / `conv_state` and its `ple_sync()` read (`engine_flashnext.h` ~144-182), and DeepSeek-V4.1's `ds_prepare`
writes (`engine_ds41.h` ~406, ~436). Each costs ~2 syncs through the bounce buffer. The GPU is idle there anyway after
the last read, so the gain is host round trips per token, not segments.

- Copy from pinned host staging without a wait, as `write_lists` does. The staging is up to ~1 MB for Flash Next's
  `x_` (Mp x hce floats).
- Keep `zrt::gpu_writes` counted.
- Sync on the exception path, since an exception can skip the logits read that makes reusing the staging safe.
- The prompt path keeps its blocking write (the comment at `engine.h` ~2191).
- Flash Next's `ple_sync()` read: the history kept on the host as it is set, with no read back.

**Done 2026-12-03, in part:** the embedding row, `ple_tok_`, and Flash Next's `ple_emb_` / `conv_state` writes of a
one-token step go through `Engine::write_nowait`: pinned staging of each call site's own and an appended copy. The
exception path needs no sync of its own: the staging is used again only once a host sync of the GPU's list has
finished since its copy (`zrt::Dev::sync_gen`, counted in `zrt::sync()`). Until then the write is the blocking one, so
a step cut short by an exception costs one blocking write later, never a staging overwritten under a queued copy.

Left:
- DeepSeek-V4.1's `ds_prepare` writes: not on the laptop to check bit for bit.
- ~~Flash Next's `ple_sync()` read~~: done 2026-12-03. The host knows the GPU's PLE token pair after its own writes
  (a one-token step, a draft's rollback) and after a read (`ple_sync`: a session's restore, a snapshot); anything else
  that may change it (a reset, a batched pass, a cancelled block, a slot bound) marks it unknown, and the next step
  reads it back as before. `ARC_PLE_CHECK=1` reads and compares it every step (exit 9 on a difference).
- ~~Flash Next's last write per token (2 waits)~~: its hc_n-wide embedding row, done the same way (2026-12-03). Flash
  Next's token now has no write waits: 48 routing reads and 2 reads.

## Step 3: replay's segments

With steps 1-2 done, measure replay with a segment appended every N launches (N = 64, 128, 256, the whole step) against
today's cuts, on the B60 / B70. Keep the fastest form as the B-series default.

## Step 4: experts outside VRAM without a per-layer wait (models larger than the card)

This matters only where not every expert fits: Flash Next on the B60 / B70, the 35B on 12-16 GB cards. Inkling on a
24 GB card is all cached. Conditions from the review:
- **`ARC_XCPU` comes first:** it is the B-series default for RAM-tier misses and measured +17-22 %. Kernels reading
  the RAM tier over PCIe are a form to measure against it, decided per kind, not a replacement. Against `ARC_XCPU=0`
  they are bit for bit; against XCPU they are KL-checked.
- **The tier must hold VRAM's complement:** today's warm fill keeps cached experts out of the tier, and eviction makes
  victims SSD-only. That needs a background fill of the complement, and promotion that evicts only experts with a
  tier copy.
- **Tier pieces need the +64 KB padding** the VRAM pieces have: the block reads overrun the last record.
- **No GPU table kernel and no residency map in VRAM:** the host writes each layer's full `xaddr` row between tokens,
  as `all_in()` does. `shrink()` already handles a rewrite mid-token.
- **Learning what is hot:** a ring of chosen ids in host memory that the host reads between tokens, and promotion
  between tokens.

## Step 5: the token read

- **Exact for every sampler:** the GPU compacts, in index order, the candidates the host's filter would keep
  (`logit >= best - 40 * T`, `tools/sampler.h` ~55-57). The host reads only those, or the whole vocabulary past a
  cap, and runs its sampler unchanged.
- **GPU argmax** only when nothing needs the logits: no penalties, logit bias, bans, constrained output, logprobs,
  `--dump-logits` or KL. It must take the first maximum, as `std::max_element` does, NaN cases included.
- GPU sampling with identical tokens isn't realistic: the host uses `mt19937_64`, `double` and an unstable
  `partial_sort`.
- A new reduction kernel needs an explicit local size, no spills, and a gpu_guard test.

**Done (2026-12-03), with the review's changes:**
- **The 40 T window alone doesn't work.** Measured on the 4B, the 27B and Flash Next, the logits within 24 nats of the
  row's maximum (40 T at T 0.6) are a median of 202-211K of the 248K vocabulary; within 40 nats (T 1.0), all of it.
  So the cut comes from the sampler's own truncation:
  - greedy: the maximum;
  - `top_k > 0`: the k-th largest logit;
  - `top_k = 0` (256 in our sampler): the 256th largest.

  The GPU finds the cut with a histogram of quarter-nat buckets below the maximum and keeps every logit at or above
  it, in token order (`lg_max`, `lg_hist`, `lg_compact` in `zero/kernels/ops.cl`: 256-wide groups, an explicit local
  size, no private memory or spills on the laptop).
- **The host proves the draw exact or reads the whole row** (`Sampler::sample_sparse`, `tools/sampler.h`). Two
  rules:
  - **Rule A:** the 40 T window lies above the cut. The candidates are then exactly what `sample()` keeps.
  - **Rule B:** at least k candidates, and the top k+1 values all different. The top k is then unique and sorted.

  Otherwise nothing is drawn (the random generator is left untouched) and the whole row is read.
- **Penalties never force the whole row.** The tokens that a logit bias or a penalty touches are left out of the GPU's
  maximum and histogram (a bit mask). Their raw logits are gathered separately, and the host adjusts them with the
  same float operations as `adjusted()`. With a penalty (`repeat_penalty` alone included) or a draft chain, the set
  gathered is the union of every row's window: the generated tokens' last n and the drafts.
- **No stale rows.** `forward()`, `verify()` and `dsp_verify()` clear the deferred flag first, so a call that does
  not compact cannot leave the previous call's; a deferred call returns an empty row (`host_rows`), never the host
  buffer's old contents.
- **The whole row is kept:**
  - for logprobs / `n_probs` (and the web UI's alternatives);
  - for the tool and JSON constraints;
  - with more than one slot;
  - for a split model;
  - for `--dump-logits`, KL and perplexity, which don't use this path.

  Draft acceptance compares tokens only, so the `--mtp` / `--dflash` rows are compacted.
- **GPU argmax:** runz's `--bench-pp` generation loop (no sampler) reads its greedy token from the output head's own
  launch (way 7, the review's second round):
  - each sub-group `atom_max`es a 64-bit key (ordered float bits, the row inverted) into one of two slots and zeroes
    the other; the host reads 8 bytes;
  - the slot flips with each such head launch, not each token, and a read is valid only if no head has written the
    logits since (`logits_gen_`), so draft and verify heads make the host read the row;
  - replay compares and updates the slot like any argument;
  - it needs the device's 64-bit atomics (else `lg_max`) and passes a self-check at first use (the row and seven
    synthetic rows against `max_element`);
  - not with Q2F, split-K or split models.
- **Switches and checks:**
  - `ARC_LOGITS_FULL=1` reads every row whole;
  - `ARC_LAUNCH_STATS=1` prints a line per request: `logits: sparse N / full M (reasons)`;
  - `runz --sample-check` checks the GPU's compaction against a CPU copy bit for bit, and 72 sampler settings against
    the full row.

## Launch groups: where the barriers stay (2026-12-14, #125)

With `ARC_ZE_UNORDERED=1` the immediate lists have no in-order flag, so the order comes from barriers. `zrt::imm_k`
(a kernel) and `zrt::imm` (anything else) put one in front of each command; inside a `zrt::LaunchGroup` only the
group's launches after its first skip it. Every other command keeps its barrier, and a group's next launch after one
gets a barrier too:

- copies, fills, reads and writes: `clEnqueueReadBuffer` / `WriteBuffer` / `FillBuffer` / `CopyBuffer` and the maps
  (`zero/clrt.h`), and the engine's own copies on the main list (`engine_load.h`, `engine_moe.h`, `engine_stream.h`,
  `engine_prompt.h`, `cpu/engine_xcpu.h`, `xcache.h`): all through `zrt::imm`;
- barriers and events: the expert cache's waits for its copy lists (`xcache.h`, a barrier on the main list with the
  copy's event), the split model's (`mgpu/engine_tp.h`, groups off there): through `zrt::imm`, so a barrier first;
  a kernel that signals an event (`clEnqueueNDRangeKernel` with an event, or `ARC_ZE_WATCH`) signals when it ends;
- host waits: `zeCommandListHostSynchronize` waits for every command in the list, ordered or not;
- recorded lists (`ARC_BATCH`): off with the switch, since `flush()` appends them with no barrier in front;
- other lists (the expert cache's copy lists, the split's copy list) are made as before; they meet the main list
  through the events above.

Groups are explicit: a group names launches that only read inputs finished before it and write buffers of their own;
nothing works dependencies out. `ARC_ZE_GROUP_CHECK=1` tests that claim: a launch whose buffer arguments, other than
the group's declared inputs, repeat an earlier launch's in the group stops the run, and the declared inputs must
read the same at the group's end as at its start. With several GPUs every launch keeps its barrier (a shard's sum
thread appends to the lists from another thread).

## Order, checks, record

- **Order:** 0, then 1 and 2, then 3, then 4 and 5. One branch per step, one commit per wait.
- **Every commit:** bit for bit (`--dump-logits`, every model on the laptop, Flash Next with a cold small cache
  included), the switch registry test, waits / segments / GPU idle per token in the before-after, then tg A B B A on
  the owners' B60 / B70.
- **Costs:** VRAM none. Pinned host staging up to ~1 MB.
- **Done:** no host wait mid-token on any model whose experts are all in VRAM, and the measured idle per token reported.
  The Inkling speed plan's kernel work (decode attention, `ink_mix`, GEMVs) is where the B60's Inkling speed is, and
  this design does not replace it.
