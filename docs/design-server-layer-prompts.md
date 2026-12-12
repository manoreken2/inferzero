# Long prompts layer by layer in the server (design)

Status: 2026-12-12, approved, with two changes by the user: checkpoints stay as dense as before (section 5), and a
cancelled segment cannot repeat forever (section 4). Built on `feat/server-prompt-layers`. `runz` runs a long prompt of a model with streamed experts layer by layer;
`serverz` ran it chunk by chunk and re-read experts for every chunk. On two owners' B580s (#123, one card each, Qwen4
35B-A3B, a 22,777-token prompt, chunks of 2,048) that costs the server this much:

| Owner, mode | Chunk by chunk | Layer by layer | Experts taken from the RAM tier |
|---|---|---|---|
| Andr010-lang, precise | 256 / 397 tok/s | 453 / 448 | 77,083 -> 15,564 |
| Andr010-lang, fast | 463 / 464 | 540 / 536 | 72,563 -> 14,615 |
| cbetti (12 GiB of RAM, experts over NFS), precise | 43.1 / 43.1 | 83.8 / 82.9 | 35,078 -> 6,989 |
| cbetti, fast | 47.7 / 45.7 | 89.8 / 88.3 | 35,420 -> 6,940 |

## What it does

1. The server's prompt loop (`feed_tokens`, `tools/server_chat.h`) asks before every call how many tokens it may have:
   a segment where layer by layer is wanted, else one chunk. `src/prompt_plan.h` cuts the calls; it runs on the host only
   and has a test of its own (`tests/test_prompt_plan.cpp`).
2. On by itself with one conversation slot (`--slots 1`) and an expert cache with room for at most half of the model's
   experts. **Capacity decides**, not what is loaded at that moment, so a first and a second request run alike. Chosen
   once after the load and logged in one line: `long prompts: layer by layer, segments of up to 8192 tokens (the expert
   cache has room for 26 % of the experts, the limit is 50 %)`. `ARC_PROMPT_LAYERS=0/1` turns it off or on everywhere.
3. One chunk at a time as before: with several slots, above that share, on a layer split, and for Inkling 2,
   DeepSeek-V4.1 and Gemma 4. Gemma 4's sliding-window rings no longer hold the rows before a segment once it has run, so
   a cancel inside one would drop the whole conversation.
4. No extra GPU memory: the server already made the segment's buffer and never used it. Where the server stays
   chunk by chunk the buffer is no longer made, and its 0.14-0.59 GiB go to the expert cache or the context.

## 1. What each program did before

- **`Engine::forward`** goes layer by layer (`forward_layer_major`) when a call is longer than a chunk and
  `lm_prompts()` holds: just-in-time weights, streamed experts, or a dense tensor split with `ARC_TP_OVERLAP`. It cuts
  the call into segments of `lm_seg_` tokens; each layer runs all of a segment's chunks before the next layer starts.
- **`runz`** gives the whole prompt in one call, so it goes layer by layer. `--feed-step N` gives N tokens a call:
  with N = the chunk, chunk by chunk. `--feed-step 0` is the default, one call.
- **`serverz`** gives the whole piece in one call only when `w8_resident` is false. A model with streamed experts has it
  true (its other weights are on the GPU), so `feed_tokens` gives one chunk a call and the condition "longer than a
  chunk" never holds.
- **Why:** the loop's reasons are between chunks: a cancel, the progress line, another conversation's turn, a
  checkpoint. The just-in-time case got its own branch because it decoded every matrix again for each chunk. Streamed
  experts have the same problem, but the test is on `w8_resident` alone.
- So `runz`'s numbers for MoE prompts longer than a chunk (`--bench-pp 16384` and up) are layer by layer, and the
  server's are not.

## 2. When it is used

| Case | Measured | Now |
|---|---|---|
| Two B580s, 38 and 42 % of the experts in the cache | +14 to +94 % (above) | on |
| The laptop's server, Qwen4 fast, a 4 GB cache (26 %), 13,801 tokens, chunk 2,048 | 40.7 -> 35.9 s a request | on |
| The same, the automatic cache (about 90 %) | 34.5 -> 34.9 s: 1-2 % slower | off |
| The same, precise | 66.7 -> 64.2 s (one pair) | off: the limit does not look at the mode |
| `runz` on the laptop, Qwen4 fast, 88 %, 25,357 tokens, chunk 4,096 | 386 / 394 -> 388 / 383 tok/s: no difference | off |
| All experts cached, the laptop, 35B, 25,357 tokens, chunk 4,096 | 605 / 596 -> 628 / 626 tok/s: +4.4 % | off until a B60 or B70 measures it |

- **The limit is 50 %** (`kLayersShare`, `zero/engine_prompt.h`). Nothing between 42 and 87 % is measured, so it is
  next to the shares that gain. The B580s' shares are from their owners' logs of 2026-12-06 and 07, not from the runs
  with both orders. The share decides, not the kind of GPU: the laptop gains with a small cache too.
- The laptop's `runz` runs are A B B A after a warm run, with the same logits in every run (35B 00F5D9EFD357BA4B, Qwen4 fast
  9D8610F8BC269038).
- With every expert cached, no expert read is saved; what remains is that each matrix is decoded once a segment instead
  of once a chunk.
- The share is counted from the slots the cache's pools would have, before the buffer is made. On a tensor split each
  shard decides for itself, and the split goes layer by layer only when every shard can. Equal cards land on the same
  side; cards with different memory may not, and then a shard keeps a buffer it does not use.
- **Under two whole chunks a call stays one chunk.** A short second chunk reads most of the first one's experts again in
  either order, and a cancel would lose more.
- A cache that shrinks later (out of GPU memory) does not change the order: the buffer is there or it is not.

## 3. The segment and its memory

`lm_seg_`: 8,192 tokens for Qwen4 and Flash Next (4 residual streams a row), 16,384 for the 35B, never more than the
context, rounded down to whole chunks. The buffer holds one more chunk.

| Model | Chunk 4,096 | Chunk 2,048 | Holds |
|---|---|---|---|
| Qwen4 35B-A3B | 0.47 GiB | 0.39 GiB | 4 streams x 2,048 floats and the n-gram rows |
| Flash Next | 0.59 GiB | 0.49 GiB | 4 streams x 2,560 floats and the n-gram rows |
| Qwen3.6 35B-A3B | 0.16 GiB | 0.14 GiB | 2,048 floats |
| Inkling 2 Mini | none | none | never takes this path |

- Seen in a buffer dump at chunk 4,096 (`ARC_DUMP_BUFS`): Qwen4 384 + 96 MB, the 35B 160 MB. Flash Next and the
  2,048 column are computed.
- **It is in the memory plan already:** `alloc_buffers` makes it whenever experts are streamed, in the dry run that
  chooses `--ctx auto` too, and the expert cache takes what is left after it. The change allocates nothing on the GPU.
- **Wasted until now, in every release:** the server has made this buffer for models with streamed experts, and fed them
  chunk by chunk, since the first published version (2026.11.06 and the builds before it). Flash Next and the 35B since
  then, Qwen4 since it was added. Inkling 2's was found and removed on 2026-12-02. `runz` does use it.
- **Given back where it is not used:** the server tells the engine at load that its calls are never longer than a chunk,
  and `lm_stream_alloc()` then makes no buffer. That covers the switch off, several slots, a layer split, Gemma 4, and a
  cache above the limit. For the last one the buffer is made last, just before the cache: the share is worked out
  without it, then either no buffer and chunk by chunk, or the buffer, the cache from what is left, and layer by layer.
  `--ctx auto` counts the buffer either way, so the room goes to the cache.
- What it is worth: Qwen4's 0.39-0.47 GiB are 2-3 % of its 16.8 GiB of experts (UD-IQ4_XS). On a card that streams, the
  buffer is worth far more as a segment (section 2) than as cache.
- Longer segments would read even fewer experts but take room from the cache. Not part of this change.

## 4. Cancel, progress and keep-alives

- **A cancel is answered sooner than before.** Chunk by chunk, with resident weights, the client is checked between
  chunks only. Layer by layer it is checked after every layer of the segment. Worked out from the speeds above, a
  segment spread evenly over 40 layers:

  | B580 | One chunk of 2,048 | A layer of a segment of 8,192 | A whole segment |
  |---|---|---|---|
  | Andr010-lang, precise | 5-8 s | ~0.5 s | ~18 s |
  | Andr010-lang, fast | 4.4 s | ~0.4 s | ~15 s |
  | cbetti, precise | ~48 s | ~2.5 s | ~99 s |
  | cbetti, fast | 43-45 s | ~2.3 s | ~92 s |

  The first layers can take longer than the average while their experts are read, and the last layer, the MTP block and
  the head run without a check. The server logs the longest time between two checks at debug level.
- **A cancel loses the segment it stops,** where chunk by chunk loses nothing. A client that times out and retries would
  never finish if its patience were shorter than a segment (over 90 s on the slower B580). So **a prompt that lost a
  segment goes chunk by chunk until it is finished**, and every retry gets as far as it did before.
  - Until it is finished, not only past the lost segment: after that point the next segment could be lost the same way,
    one retry for each.
  - The prompt is known by its tokens up to the lost segment's end, not by its slot, so another conversation in between
    or a saved session does not forget it. The last 32 are kept, a few bytes each.
  - The test tries every patience from a tenth of a chunk to many segments: never more than one retry more.
- **Progress:** `forward_layer_major` reports after every layer, the count growing by 1/40 of the segment, and
  `report_in` limits the lines to ~7 a second. These lines also keep the connection alive: the longest silence becomes a
  layer instead of a chunk.

## 5. Prefix reuse and checkpoints

- **Where a state exists.** Inside a segment no position has the state of every layer at once. At its end all layers are
  at the same position, and everything the server keeps there today can be kept.
- **The stages do not move:** the system prompt's end, the turn starts and the prompt's end are still the ends of calls,
  so their snapshots and the saved prefixes are the same. A stage shorter than a chunk runs as today.
- **Checkpoints (#147) stay where they were, one a chunk** (2,048 or 4,096 tokens apart), so a prompt that changes in the
  middle recomputes no more than before. They are gathered from inside the segment (`CkptGather`,
  `zero/engine_prompt.h`): a layer's recurrent state after chunk c is the one chunk by chunk leaves there, so it is copied
  to host memory right then, layer by layer. Three parts are not where the layer leaves them:
  - the block attention's tails lie in another layer's record: copied when their own layer ran;
  - the last two token ids (the n-gram rows) are written for the whole segment at its start: taken from the prompt;
  - the MTP block runs after all layers: its row and its tail are read between its chunks.
- **A checkpoint counts only when every layer and the MTP row are in it.** They join the conversation's list when the
  segment is done; a cancel or an error leaves none of them.
- **The same RAM and the same choice of which to keep.** Which ones fit is worked out before the segment runs, so none is
  copied only to be dropped. The old ones that must go are dropped when the segment is done, so a cancelled one leaves
  every checkpoint there was. Until then the new ones of that segment may lie beside them, over the budget (Qwen4 at
  chunk 2,048: at most 3 of 76 MB). One layer's copies are staged in host memory as well.
- **After a cancel:** `keep_block` copies the recurrent states to RAM at the segment's start and `cancel_block` puts
  them back. The attention's cached rows past that point are written again by the next request. So a cancelled segment
  leaves the position it started at, with every segment before it kept.

## 6. Several conversations (`--slots`)

- `take_turns` runs between calls, so a running answer would stand still for a whole segment: 15-18 s on the faster
  B580, over 90 s on the slower, against 4-8 s and ~48 s today.
- **So several slots go chunk by chunk** unless `ARC_PROMPT_LAYERS=1`. A request that arrives during a segment waits for
  its end: on the laptop its first token came after 18.9 s instead of 2.6 s.
- With `ARC_PROMPT_LAYERS=1` the piece is chosen before every call: one chunk while any other slot is busy, a segment
  otherwise. Both start at chunk boundaries, so switching between them does not change the output.
- Just-in-time weights with several slots take pieces of 8,192 today whether another slot runs or not. The same function
  would serve them; their rule stays as it is.

## 7. Splits, images, MTP, the RAM tier

- **Tensor split:** works with the code there is. Each shard runs the same call, and `tp_cancelled` meets at a barrier
  after each layer. Its speed is not measured.
- **Layer split: not in this version.** The stages run one after the other inside a call, and a cancel works only
  between calls, so it would wait for a segment through every GPU. The rows handed over would also grow in RAM from a
  chunk's to a segment's (Qwen4: 64 -> 256 MB a stage at chunk 2,048).
- **Images** that run inline with the text (Qwen4 and the 35B without `--mtp`) work: the segment writes its rotary
  positions once, at most 192 KB. With `--mtp` an image goes through its own call as today, and only the text between
  images can use segments.
- **`--mtp`:** the MTP block runs over the segment's chunks after the last layer, as in `runz`. Its experts are read
  once for the segment too.
- **The RAM tier and the cache's order** need no change: since 2026-12-11 a segment's experts stay at the back of the
  cache's list until it ends (`SegmentOrder`), and the read-ahead counts the segment's tokens.
- **DeepSeek-V4.1** stays chunk by chunk: a cancel resets its whole conversation, and `ARC_DS_LM` is opt-in. **Inkling
  2** has a graph of its own that runs a chunk at a time.

## 8. Tests before it merges

1. **Bit for bit.** Chunks start at the same positions with the same sizes, so the logits must be equal, no KL needed.
   `runz` one call against `--feed-step <chunk>`: the 35B and Qwen4 in both modes, on two prompt lengths, with `--mtp`
   on both fixed prompts, accepted drafts reported. On B-series cards with `ARC_XCPU=0`.
2. **The server against itself,** the switch off and on, greedy: the same text and log-probs for a new long prompt, a
   second turn, a prompt that changes in the middle (a checkpoint restored), and an inline image.
3. **Checkpoints** made chunk by chunk and from inside a segment: equal byte for byte at every chunk's end, on Qwen4 in both
   modes and the 35B, with and without `--mtp`; equal logits when the prompt goes on from them (`runz --ckpt-check`). The
   time they cost: the same call with and without them.
4. **Cancel and retry:** a client that gives up after a fixed time shorter than a segment and retries until it has its
   answer: at most one retry more than with the switch off, and the same text.
5. **Cancel** during the first, a middle and the last segment, then the same request again: the same text as without a
   cancel. The time to the answer is logged.
6. **Two slots,** one answering while a long prompt arrives, and the other way round: both texts equal their single
   runs, and the longest pause of the answer is reported.
7. **A simulated tensor split** (`ARC_TP_SIM=1 --gpus 2`) with 1, 3 and 5. A layer split: still chunk by chunk.
8. **Memory:** the same buffer dump before and after where segments are used; without the buffer, and with the larger
   cache or context, where they are not.
9. **Owners:** the 22,777-token prompt through the server on a B580, off and on. On a B60 or B70 with every expert
   cached, `runz` in both orders, which decides the second half of section 2.

## Next: DeepSeek-V4.1 (not built)

On B60s, 4,096-token prompts with `ARC_DS_LM=4096` ran at 165 / 153 / 186 tok/s on 2 / 3 / 4 cards, against
102 / 83 / 99 chunk by chunk, with the same logits (#131, 2026-12-12). It costs 0.71 GiB a card of the expert cache.
The order of work, after this change is merged:

1. **A cancel keeps the finished chunks** (today it resets the conversation): `keep_block` saves what `ds_save` does,
   `cancel_block` restores it with `ds_load`. Where that also runs chunk by chunk, every prompt pays for the copy: its
   ms and MB at the real window size are measured first.
2. **The server's segments, and the default for B-series cards with streamed experts**, in `runz` and the server
   together.
3. **Checkpoints as dense as today.** DeepSeek has them (`snapshot_host`), but `CkptGather` returns at once for a model
   without recurrent states, so those inside a segment would be missing. Either its parts are gathered layer by layer
   (the window ring after the chunk, the pending rows, the Engram history) and compared byte for byte on the tiny model,
   or a segment ends where the next checkpoint is due. If neither is good enough, the server stays chunk by chunk.
