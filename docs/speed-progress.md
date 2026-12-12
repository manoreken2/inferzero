# inferzero speed progress

One file that tracks the speed of inferzero (named arcinferzero until 2026-11-10) over time, first on the same laptop
(Core Ultra 5 125H, Arc Xe-LPG 112 EU, no XMX, DP4a, ~75 GB/s, 32 GB LPDDR5x-6400, Windows 11), and since November
also on users' discrete Arc cards and other Intel GPUs (each number names its card). The newest measurements come first; each dated section keeps
what was measured then; where a later change overturned a statement, a **Later:** note says so. Add a new dated
section at the top when the speed changes, and update "Where it stands" in [before-after.md](before-after.md).
The story behind the numbers: [review.md](review.md); what helped and what did not: [lessons-intel-arc-igpu.md](lessons-intel-arc-igpu.md).

## Current speed

The current numbers for every model are in one place: [before-after.md](before-after.md#where-it-stands)
("Where it stands"). In short (24 Oct; 25 Oct: the 27B with `--npu on` +13-15 % on prompts of 2K-34K): 35B UD-IQ4_XS prompt 604 tok/s (32K), generation 20.6 tok/s; 27B prompt
~135 tok/s (4K), generation 4.9 tok/s; Flash Next prompt ~164 tok/s (4K), generation 6-7 tok/s; Gemma 4 26B-A4B
prompt 252 tok/s (4K), generation ~25 tok/s with its drafter; Gemma 4 E4B 724 tok/s (4K), 32 tok/s. The sections below keep what was measured on each date.
Newer laptop numbers for every model (2026-11-09, `bench/website_bench.ps1`) are in the README's "Results at a
glance"; users' cards in the README's "Discrete Arc GPUs".

The sections from 3 November on are short: each line names the date, the GPU, the model, what was measured and
whether the change is a default or opt-in. Their measurements and checks are in [before-after.md](before-after.md)
and the [CHANGELOG](../CHANGELOG.md). "tg" is generation, "pp4096" a 4,096-token prompt; tok/s throughout.

## 2026-12-07 to 12-11: Qwen4 35B-A3B on every kind of GPU

- **12-07, the laptop (125H), Qwen4 35B-A3B, tg128 after a 4K prompt:** the hyper-connection mixers' down rows kept
  as Q8_0, precise 11.8 -> 13.2-13.8, fast 12.9 -> 15.4; then their up rows as int8 with Q6_K's scales, precise
  13.3 -> 15.3, fast 15.5 -> 18.3 (the logits bit for bit). On a Pro B60 (MaineTim): tg128 44.6 -> 52.2. Default.
- **12-07, Qwen4 mixer forms (`ARC_HC_UPQSG`, `ARC_HC_UPN`, `ARC_HC_RINV`) made default:** a B390 14.7 -> 20.3 tok/s
  generation; the laptop 15.54 -> 16.25.
- **12-08, Pro B60, Qwen4 35B-A3B UD-IQ4_XS, precise pp4096:** 447 -> 1,110 (2.5x, A B B A) with `ARC_MOE_RG_KQ`,
  `ARC_MOE_RG_XMX`, `ARC_MOE_RG_FOLD` and `ARC_HC_W8` on by default on the B-series; a B390 (Xe3) 276 -> 497 with
  `ARC_MOE_RG_KQ` and `ARC_HC_W8` (one order only). Default.
- **12-08, the laptop (125H), Qwen4 precise pp4096:** `ARC_MOE_Q2_GEMM` 238 -> 279; the attention form `vb` 272 ->
  287. Default on Meteor Lake.
- **12-08, Arc 140T, Qwen4 precise pp4096:** 177.2 / 178.9 -> 196.9 / 197.7 (`ARC_HC_W8`, `ARC_MOE_Q2_GEMM`, `vb`).
  Default.
- **12-09, Arc 140T on Linux, Qwen4 35B-A3B:** kernels sent in recorded lists of 64 (`ARC_BATCH=64`), tg 14.1 ->
  21.2, a 512-token prompt +7 %; `ARC_MOE_RG_KQ`, precise pp4096 203 -> 319. Default on the 140T / 130T.
- **12-09, Lunar Lake (Arc 140V), Qwen4 35B-A3B UD-IQ4_XS, precise pp4096:** 147.0 -> 304.2 (`ARC_MOE_RG_KQ` and
  `ARC_HC_W8`). Default.
- **12-09, Pro B60 / B580, Qwen3.8 27B pp4096:** the XMX prompt GEMM forms that spilled built with 256 registers, B60
  2,015 -> 2,064, B580 1,995 -> 2,032. Default.
- **12-09, the laptop (125H), Qwen4 tg:** `ARC_HC_LFUSE`, precise 15.83 -> 16.79, fast 17.54 -> 18.63. Default.
- **12-09, the server, Qwen4 35B on the laptop:** prompt checkpoints in host RAM (`ARC_PROMPT_CKPT_GB`, default 1):
  a 10K-token system prompt and a growing user message, the sixth request answered after 9.0 s instead of 31.8 s.
  Default.
- **12-10, Arc A770, Qwen4 35B-A3B UD-IQ4_XS, precise:** pp4096 809.8 -> 959.1, tg 34.6 -> 36.7 (`ARC_HC_W8`,
  `ARC_MOE_Q2_GEMM`, `ARC_MOE_Q2F_GRF=fit`). Default on Alchemist.
- **12-10, Arc A770, streamed experts:** the split of cached and missing experts off (`ARC_XSPLIT`), Qwen4 35B
  precise (87 % cached) 24.97 -> 28.21, Tiel-Coder 35B-A3B (67 %) 17.20 -> 19.30; the copy engine for expert copies
  (`ARC_XCOPY`), Tiel-Coder 19.25 -> 21.10. Default on Alchemist / on discrete cards with a copy engine.
- **12-10, B580 / Pro B60, Qwen4 35B-A3B, tg with experts streamed from RAM:** the CPU computing the missed experts
  (`ARC_XCPU`) was slower, B580 41.3 with it against 56.9 without, a B60 with an 8 GB cache 44.45 against 54.68; now
  off by default on the B-series except for Flash Next.
- **12-10, 3 Pro B50s, MTP drafting on the tensor split (`--gpus 3 --mtp`, new):** Qwen3.8 27B IQ3_S code edit
  +43.7 %; Ornith 35B-A3B -14.5 % at 3 drafts, 82.0 -> 96.6 at `--mtp-drafts 1`. Opt-in (`--mtp`).
- **12-10, 2 A770s (one in a PCIe 3.0 x4 slot), Qwen4 by layers (`--split layer`, new for Qwen4 / Flash Next):** tg
  16.9 -> 42.0 against the tensor split.
- **12-10, the laptop, Qwen4 precise with 4 slots:** batched steps, 1.73-1.80x the total speed of one slot. Default.
- **12-11, Arc A770, Qwen4 35B-A3B precise:** the one-token attention at one sub-group a work-group (`fz=1`), tg
  37.7 -> 38.6 after 512, 35.6 -> 36.6 after 4K (bit for bit). Default on Alchemist.
- **12-11, the laptop (125H), Qwen4 35B-A3B precise:** the same `fz=1`, tg 14.94 -> 15.33 after a 32K prompt (the
  attention 28 % shorter). Default on Xe-LPG (not the 140T).

## 2026-11-27 to 12-06: Inkling 2 Mini, memory tiers, the shared GEMM layer

- **11-27, the laptop (125H), Qwen3.5 9B UD-Q4_K_XL:** Q5_K weights decoded for prompts 3.5-3.8x faster (149 ->
  39-43 ms per 4K prompt). Default.
- **11-27, 4 Pro B60s with 1 TB of RAM, DeepSeek-V4.1-Flash:** the expert file through the OS file cache
  (`ARC_XBUF=1`), 8K prompt 63-64 -> 96, generation 16.3-16.5 -> 15.8-15.9. Decided at load since 2026.11.27.02.
- **11-30, Arc 140T, Qwen3.8 27B IQ3_S:** `ARC_140T_BIG` made default, pp4096 405.0 -> 469.9, pp512 247.8 -> 268.8
  (PascalSoftwares, Windows); a 285H on Linux 329.6 -> 357.7.
- **12-01, the laptop (125H), Inkling 2 Mini UD-IQ4_XS:** `ARC_INK_DOWN_TILE` pp512 67 -> 95, pp4096 45 -> 56;
  `ARC_INK_ATTN_PP` pp512 102 -> 129, pp4096 60 -> 109; `ARC_INK_ATTN_DEC` tg after 16,384 tokens 5.2 -> 8.1. Default
  on iGPUs.
- **12-02, the laptop, Inkling 2 Mini:** 4,096-token chunks with the expert GEMM, a 4,096-token prompt 128-130 ->
  197-202, 32,768 tokens 54-64 -> 75-80. Default on iGPUs.
- **12-02, Arc A770, Inkling 2 Mini:** six switches made default, UD-IQ4_XS pp4096 252.4 -> 835.6 and tg128 10.67 ->
  18.46 (lact-lab); GSQ-RCO IQ3_S 312.9 -> 868.0 and 11.84 -> 23.62 (casteng).
- **12-02, Pro B70 on Linux, Inkling 2 Mini Q4_K:** four switches made default, pp4096 448 -> 1,062, tg128 17.3 ->
  39.4; after a 32K prompt 527 / 29.8.
- **12-02, 3 Pro B50s on Linux, Qwen3.6 35B-A3B UD-IQ4_XS:** attention by kv-head (`ARC_TP_ATT_KVSPLIT=1`), 64K
  prompt 1,657-1,665 -> 1,852, 4K prompt 2,159-2,163 -> 2,078-2,092. Opt-in (the same top token 97.8 %).
- **12-02, the server:** the tool-call constraint check 4-41x faster on the CPU (6,254 -> 153 ms in one case).
  Default.
- **12-03, the laptop, Qwen3.5 9B:** runz keeps the decoded weights resident where they fit, pp512 295 -> 495, pp4096
  unchanged. Default.
- **12-04, B580 12 GB, Qwen3.6 35B-A3B Q3_K_M:** the RAM tier holds the experts the GPU's cache does not
  (`ARC_XTIER_COMP`), the SSD read over 35 requests 815 -> 215 GB, generation median 23.5 -> 41.0 tok/s (45.0 with
  `--expert-ram-gb 7.5`); another B580 with Inkling 2 Mini Q4_K_M 6.19 -> 12.23. Default.
- **12-06, the laptop (125H), Qwen3.6 35B-A3B, 32K prompt:** the attention's `k4` form 665.1 / 662.8 -> 675.1 /
  673.9. Default on Meteor Lake.

## 2026-11-18 to 11-26: Alchemist's GEMM plan, the B60's own tile, Flash Next precise by default

- **11-18, Arc A770 on Windows, Qwen3.8 27B, tg (`--bench-pp 128 --n 64`):** kernels sent in recorded lists
  (`ARC_BATCH=64`), 12.67 -> 21.58 (hansong80) and 14.33 -> 22.66 (TheUniKian); the 35B-A3B 24.87 -> 42.00. Default on
  Alchemist.
- **11-18, Arc A770, Qwen3.5 4B pp4096:** the 140T's preset for small models, 3,600 -> 4,821. The 27B's pp4096 with
  H8 split-K 17: 1,150 -> 1,223. Default.
- **11-18, Pro B70, Qwen3.8 27B pp4096:** `ARC_H8_NORM`, 2,890 -> 2,972. Default on discrete cards.
- **11-19, Arc B580 12 GB, Qwen3.8 27B, tg:** the weights kept in RAM computed by the CPU (`ARC_HOST_CPU`), 0.49 GiB
  in RAM 7.11 -> 13.70, the default room 4.54 -> 11.88. Default on discrete cards.
- **11-19, the laptop, Flash Next:** BF16 mixer rows by default, KL on 160 code tokens 0.0153 -> 0.0046; a 2,048-token
  prompt 138 -> 116 tok/s.
- **11-20, Pro B60 on PCIe 3.0 x8, Flash Next IQ3_S, tg:** CPU experts (`ARC_XCPU`) 22.66 / 22.59 / 22.25 -> 26.33 /
  26.34 / 26.11. Default on the B-series (for Flash Next only since 12-10).
- **11-20, Pro B70, Flash Next:** 4,096-token chunks, 4K / 16K prompts 1,150 / 1,110 -> 1,257 / 1,216.
- **11-21, Pro B60 (skipzx-lab), Qwen3.8 27B:** its own 64 x 32 prompt tile, 512 / 4K / 32K 1,109.9 / 1,872.5 /
  1,619.3 -> 1,171.8 / 1,954.2 / 1,680.0. Default on the B60's die (B60 / B580 / B50).
- **11-21, Arc A770 (150 W), Qwen3.8 27B IQ3_S:** the 32 x 32 local-memory tile, 4K 1,286.0 -> 1,488.4, 16K 1,191.6
  -> 1,358.1; `ARC_GEMM_XW_PTR`, 4K 1,432 -> 1,528. Default on Alchemist.
- **11-21, Qwen3.8 27B with MTP on a real coding prompt:** an A770 22.4 -> 48.6, a B60 23.3 -> 54.3 (plain ->
  drafting).
- **11-21, Data Center GPU Max 1550 (one stack):** its own defaults, the 27B tg 27.77 -> 29.70, pp4096 2,645 -> 2,910;
  the 35B-A3B tg 81.6 -> 88.0, pp4096 4,665 -> 5,138.
- **11-22, Arc B390, Qwen3.6 35B-A3B (all experts on the GPU), 16K prompt:** 8,192-token chunks under `--ctx auto`,
  1,362-1,411 -> 1,659. Default.
- **11-22, Pro B60 on Linux with compute runtime 26.40, Qwen3.8 27B pp4096:** the lean GEMM loop
  (`ARC_GEMM_XW_PFL=1`), 1,946.3-1,949.4 -> 1,984.6-1,991.8 (skipzx-lab). Default there.
- **11-22, Flash Next, precise mode made the default:** KL on 480 markdown tokens 0.0033 (fast 0.0415); on the
  laptop a 3,584-token prompt 74.8 tok/s against the fast mode's 127.7.
- **11-23, Arc A770 on Linux, Qwen3.8 27B pp4096:** the split DPAS (`ARC_GEMM_XW_DPASW`), 1,703.7-1,715.0 -> 1,774.4 /
  1,772.1. Default on Alchemist.
- **11-23, the laptop, Qwen3.5 4B Q4_1:** Q4_1 / Q5_0 / Q8_1 read by the GPU as they are, GPU memory 7.95 -> 6.60
  GiB, tg 15.2 -> 22.2. Default.
- **11-24, Pro B60, Inkling 2 Mini UD-Q4_K_XL, tg:** NVFP4 experts read exactly per 16, 11.40 -> 20.22; then read
  into registers, 20.24 -> 21.73. Default.
- **11-26, the laptop (125H), Qwen3.5 4B / 9B:** H8 prompt GEMMs, 4B pp4096 841-867 -> 852-896, 9B 455-461 ->
  462-476 (short prompts slower), the 4B's KL 0.0122 -> 0.0017. Default on Xe-LPG.

## 2026-11-03 to 11-17: discrete cards' first defaults

- **11-03, Pro B60, Qwen3.8 27B with MTP:** 128 registers for the 2-8-token GEMV, 43.3 -> 47.1. Default on discrete
  cards.
- **11-06, Pro B60, Qwen3.8 27B prompt:** 2D block loads, 608 -> 763. Default on discrete cards.
- **11-08, Pro B60, Qwen3.8 27B:** H8 with `ARC_GEMM_CG=4`, 512 / 4K / 16K prompts 615 -> 677, 766 -> 1,024, 706 ->
  937. Default on discrete cards.
- **11-09, Pro B60, Qwen3.6 35B-A3B, tg:** `ARC_XALL`, 78.77 -> 88.05. Default on discrete cards.
- **11-10, Pro B60, 64K prompts:** the prompt attention on XMX (`ARC_ATTN_XMX`), the 35B-A3B 1,808 -> 1,993. Default
  on discrete cards.
- **11-11, Arc 140T, Qwen3.8 27B:** `gemm_xw8`, 512 / 4K / 16K prompts 147.6 / 214.1 / 205.4 -> 204.9 / 298.6 /
  283.1. Default on the 140T.
- **11-12, Pro B60s, Qwen3.8 27B pp4096 split over GPUs:** the pipelined sums (`ARC_TP_PIPE`), 2 cards 1,298.9 ->
  1,368.8, 4 cards 1,629.6 -> 1,734.0. Default. One B60, the 35B-A3B tg: `ARC_GEMV_SMALL_WG` off 55.85 -> 80.35,
  `ARC_GEMV_PF` for MoE 79.93 -> 88.91.
- **11-13, Pro B60, Qwen3.8 27B:** `ARC_GEMM_XW`, 512 / 4K / 16K prompts 691.1 / 1,066.5 / 978.9 -> 716.8 / 1,291.7 /
  1,169.5. Default on discrete cards.
- **11-14, Pro B60, Qwen3.8 27B:** the weight prefetch (`ARC_GEMM_XW_PF=1`, `PFD=1`), 4K 1,321.7 -> 1,529.0. Default
  on 16-lane XMX. Two B60s on Linux: direct GPU-to-GPU sums, 4K prompt 1,442.2 -> 1,625.2 (best runs), tg 36.07 ->
  37.82.
- **11-14, the laptop, Flash Next precise mode repaired (PR #21):** KL on 160 code tokens 0.00455 / 0.02056 ->
  0.00173 / 0.00221 (prompt / generation), precise tg 5.39 -> 6.88. Opt-in then (default since 11-22).
- **11-15, Pro B70, Qwen3.8 27B, 64K prompt:** flash attention for prompts (`attn_fx`, PR #29), 1,284 -> 1,943.
  Default on discrete 16-lane XMX.
- **11-16, Pro B70, Qwen3.8 27B pp4096:** resident decoded weights (`ARC_W8_PARTIAL_GB=auto`), 2,490 -> 2,694; GEMV
  rows from the thread count, tg 32.3 -> 35.2. Default on discrete cards.
- **11-16, Arc B390, 65K prompts:** the prompt attention on XMX, the 4B 950.1 -> 1,079.3, the 27B 205.7 -> 215.4, the
  35B 794.9 -> 903.9. Default on iGPUs with 16-lane XMX.
- **11-16, 4 Pro B60s, DeepSeek-V4.1-Flash UD-Q8_K_XL:** 32 GiB of experts per GPU kept in RAM, a 512-token prompt
  14.4 -> 23.9, tg 3.55 -> 9.25. Default.
- **11-17, Pro B70 on Linux, Qwen3.8 27B IQ3_S pp4096:** the 2D GEMM with its prefetch, 2,768.1 -> 2,896.7. Default on
  the B-series. Flash Next pp4096 with `ARC_MOE_GEMM_PAD=1`: 1,182 -> 1,414.
- **11-17, Arc B390, Qwen3.8 27B IQ3_S pp4096:** H8 on the wide-tile XMX GEMM, flash attention and 16 GB of resident
  decoded weights, 258-268 -> 583-592 (KL 0.00175). Default.

## 2026-10-25: the NPU next to the GPU for prompts (`--npu on`)

The Meteor Lake NPU computes part of each prompt chunk's matrix products while the GPU computes the rest (Level Zero
graph extension only; [npu-experiment.md](npu-experiment.md)): 1/3 of ffn_gate / ffn_up in per-row int8, 27.5 / 29 %
of ffn_down / attn_qkv in f16. Off by default, kept across model switches in the server. `--npu on` uses it where it pays off: Qwen3.8 27B
(2K prompt 133.5 -> 153.8 tok/s, 11K 132.7 -> 152.6, 34K 116.2 -> 131.3; generation unchanged) and Gemma 4 12B
(125-129 -> 135-144 tok/s); `--npu force` on every Qwen / Gemma 4 model (no gain on the 4B, E4B, 35B, Gemma 26B).
The benchmark table and every model's numbers: [npu-experiment.md](npu-experiment.md#result).

## 2026-10-22 / 24: Gemma 4 accurate by default, Flint, image encoders

- **Gemma 4 runs its accurate mode only** (since 2026-10-22, the user's KL limit of 0.015): float attention and, on
  the 26B / 12B, two int8 passes per matmul input. That first cost the 26B half its prompt speed (450 -> ~200 tok/s
  at 4K); the kernels were then rebuilt for it: fused passes in one-token GEMVs and the per-tile expert kernels,
  `attn_fa_gh` (one read of each key row for all q heads of a kv head, 2 key blocks per step in the sliding layers),
  a tiled f32 router. 26B: **252 tok/s** (4K), 210 (14K), ~25 tok/s with its drafter. 12B 137 tok/s (4K). E4B went
  back to one pass (KL 0.00088 is far under the limit) and to the int8 K / V copy for its global layers in prompts:
  724 tok/s (4K), 615 (14K).
- **Flint** (2026-10-24; Flint support was removed on 2026-10-25 (the user)): 4K prompt 240 -> 248 tok/s after reading its GPU assembly (ocloc: spills and needless
  instructions removed), generation 13-17 tok/s; its accuracy (KL 0.029 -> 0.0043) came from f32 V rows and an f32
  router, not from speed changes.
- **Flash Next**: the expert gate / up kernel reads the activation scales transposed (4K 160 -> 164 tok/s);
  `ARC_FN_PRECISE=1` (KL under 0.015 at 3.5K) runs prompts at ~87 tok/s, so it stays opt-in.
- **Image encoders**: Gemma 4 26B 12.7 -> **7.4 s** per 1,064-token image (the encoder's GEMMs on the engine's int8
  GEMM with two passes, K / V rows in one 8-wide block read, 8-key tiles for head 72); E4B 51.5 -> 3.1 s (a wrong
  head size in its attention, a bug); Qwen3.5 9B / Qwen3.8 27B attention 3-7 % faster with 8-key tiles. An int8
  vision attention was accurate enough but not faster: not taken.

## 2026-10-19 / 20: two conversations at once, Gemma 4 26B-A4B, Flash Next accuracy

Batched decoding over slots (`--slots 2`): while two requests write their answers, their next tokens and drafts run
in one engine pass, so the weights are read once for both. Tok/s of the two together, taking turns -> batched:

| Model | Prose | Code |
|---|---|---|
| Qwen3.8 27B (MTP / DFlash2) | 7.32 -> 10.48 (1.43x) | 11.63 -> 15.42 (1.33x) |
| Qwen3.6 35B-A3B (MTP / DFlash2) | 20.24 -> 24.65 (1.22x) | 28.97 -> 30.73 (1.06x) |
| Gemma 4 26B-A4B (no drafter) | 19.80 -> 26.15 (1.32x) | 19.60 -> 26.47 (1.35x) |

Engine steps without drafts (`runz --bench-batch`): 27B 2 / 3 / 4 slots 1.78 / 2.43 / 3.04x one slot's speed, 35B
1.35 / 1.67 / 1.91x, Gemma 26B 2 / 3 slots 1.30 / 1.58x. A question in one slot while another processes a 46K-token
prompt (35B) is answered after 9.6 s (49 s when the turns were every step).

Gemma 4 26B-A4B (19 Oct, experts on the SSD, expert file 13.2 GB): prompt 4K 450 tok/s, 8K 410; generation
19.6-20.6 tok/s.

Flash Next (20 Oct): the two-pass int8 input of the hyper-connection mixers' up projection is the default: prompt 4K
168.4 -> 159.8 tok/s, 9,000 tokens 148.3 -> 138.6; KL 0.0647 -> 0.0483.

The MTP block's KV rows of DFlash2 steps (20 Oct, a bug fix) left the speed unchanged: 256-token answers, best of two,
35B prose 20.56 -> 21.01 tok/s, code 37.45 -> 38.65; 27B prose 8.91 -> 8.78, code 15.76 -> 16.29.

## 2026-10-18 (later): deep prefetch, 35B chunk 8192, drafter variants

Full table with the checks: [before-after.md](before-after.md#changes-newest-first).

**Deep expert prefetch** (arcinferzero, prompts with >= 2048 tokens; `ARC_XCOPY=0` turns it off): while the GPU runs
layer L of a prompt, a thread reads every missing expert of layer L+1 from the SSD and the GPU's copy engine copies
them into their slots. Logits bit-identical (56 regression runs).

| Prompt | Before | After |
|---|---|---|
| Flash Next, 4096 tokens | 107 tok/s | 166 |
| Flash Next, 9000 tokens | 116.9 tok/s | 144.5 |
| Flash Next, 32K tokens (GPU idle on SSD reads) | 131.7 tok/s (62.4 s) | 162.6 (5.8 s) |
| 35B, 32K at ctx 131K | 488.6 tok/s | 557 |
| 35B, 41 % expert cache | 541 tok/s | 592 |

**35B prompt chunks 4096 -> 8192** (ctx 262K; Flash Next stays at 2048). Not compared bit for bit: the chunk size
groups the prompt arithmetic differently.

| Chunk | 2048 | 4096 | 8192 |
|---|---|---|---|
| Expert cache | 83 % | 81 % | 77 % |
| 32K prompt | 485 tok/s | 533 | 604 |
| 128K prompt | 284 tok/s | 306 | 324 |
| Generation at 128K depth | 13.0 tok/s | 12.8 | 12.6 |

**Drafter variants** (`<id>-nodf`: MTP block only; `<id>-df`: DFlash2 only, MTP block not loaded; `--draft
auto|mtp|dflash`). Greedy text identical in every mode.

| 35B UD-IQ4_XS | both (default) | MTP only | DFlash2 only |
|---|---|---|---|
| Python code | 45.1 tok/s | 39.1 | 49.9 |
| Indonesian prose | 21.0 tok/s | 21.9 | 16.5 |

The 27B `-df` (no MTP block) gets an automatic context of 94,208 tokens instead of 69,632.

## 2026-10-18: long contexts with the experts streamed from the SSD

`runz`, no image encoder loaded (the server also holds one: about 1 GB less expert cache). Generation: 128-token
answers right after loading (short prompt); "hit" is the expert cache hit rate during generation; the SSD column is
everything read from the expert file, mostly the cache fill at load. Long prompts: synthetic tokens
(`--bench-pp`, one run), then 64 tokens of plain decoding at that depth. Pauses between runs (the laptop throttles
when hot).

### Qwen3.6 35B-A3B UD-IQ4_XS (18.2 GB; experts 14.7 GiB in the expert file)

The file: expert `down` IQ4_XS (37 layers) / Q6_K (3), `gate` and `up` IQ3_S (39 of 40 layers), dense parts Q8_0,
output Q6_K. The expert file (15.8 GB) is written once at the first load.

| Context | Expert cache (DFlash2 + MTP) | Code, DFlash2 + MTP | Indonesian, DFlash2 + MTP | Code, MTP only | Indonesian, MTP only | Plain |
|---|---|---|---|---|---|---|
| 32,768 | 12.96 GiB (88 %) | 39.0 * | 19.6 * | – | – | – |
| 65,536 | 12.61 GiB (86 %) | 48.6 | 21.7 | – | – | – |
| 98,304 | 12.26 GiB (83 %) | 48.9 | 21.6 | – | – | – |
| 131,072 | 11.91 GiB (81 %), hit 100 % | 47.5 | 20.7 | 34.6 (cache 87 %) | 22.0 | 21.2 (90 %) |
| 262,144 | 10.48 GiB (71 %), hit 93-96 % | 36.5 | 19.2 | 36.6 (78 %) | 23.4 | 21.2 (81 %) |

\* the first run after the expert file was written and the kernels compiled.

| Context | Prompt | Generation at that depth (plain) |
|---|---|---|
| 131,072 (prompt 125,000) | 321 tok/s (6.5 min) | 13.5 tok/s (median step 72.8 ms) |
| 262,144 (prompt 250,000) | 193 tok/s (21.6 min) | 10.6 tok/s (median step 92.5 ms) |

Against the OpenCL engine with UD-Q3_K_M (section "Prompt and generation at different context lengths" below):
prompts +27 % at 131K (253.5 -> 321) and +32 % at 262K (146 -> 193); generation at depth about the same
(13.8 / 10.1 then).

- The 35B's KV cache is small (10 attention layers, 2 KV heads): from 32K to 262K the expert cache only drops from
  88 % to 71 % (81 % without drafters), so short answers stay fast up to 131K.
- At depth, generation is bound by **reading the KV cache**, not by the SSD: a step takes ~48 ms at a short context
  and 92 ms after 250K tokens; the difference matches reading ~2.6 GB of int8 K/V per token at ~60 GB/s. A 4-bit V
  (or K and V) cache would cut that directly (see the accuracy section below).
- DFlash2 at 262K: no gain for code (36.5 vs 36.6 MTP only) and a loss for Indonesian (19.2 vs 23.4): its 8-row
  verification touches more experts while the cache is smaller. At 131K it still pays for code (47.5 vs 34.6).
- **Recommended context: 131,072** (cache 81 % with DFlash2 + MTP, hit 100 % in these runs, the same speed as 64K).
  262,144 works, but DFlash2 should then be off, and long sessions run close to the 60 % cache where generation used
  to stall (server, 17 Oct).

### Qwen3.8 Flash Next IQ3_S (83.6 GB; experts 52.1 GiB, expert file rebuilt 18 Oct)

| Context | Expert cache | Hit (code / Indonesian) | Code | Indonesian |
|---|---|---|---|---|
| 32,768 | 11.55 GiB (22 %) | 77.4 / 82.8 % | 5.99 tok/s | 6.87 |
| 65,536 | 11.12 GiB (21 %) | 76.2 / 81.9 % | 5.99 | 6.66 |
| 98,304 | 10.68 GiB (20 %) | 75.0 / 80.9 % | 5.90 | 6.60 |
| 131,072 | 10.24 GiB (20 %) | 74.2 / 79.9 % | 5.85 | 6.44 |
| 262,144 | 8.44 GiB (16 %) | 70.8 / 78.0 % | 5.47 | 6.23 |

| Context | Prompt | Generation at that depth (plain) |
|---|---|---|
| 131,072 (prompt 125,000) | 78.6 tok/s (26.5 min); **123.4 (16.9 min) with qsa_score_rt** | 3.35 tok/s (median step 190 ms; the first step took 7.3 s); 5.38 (median 184 ms) |
| 262,144 (prompt 250,000) | 37.8 tok/s (110 min) | 3.97 tok/s (median step 240 ms) |

- The cache is a fifth of the experts at any context, so the context costs little: from 32K to 131K short answers
  lose 2-6 %, at 262K 9-10 %.
- Long prompts are the limit: 165 tok/s at 8K, 79 at 125K, 38 at 250K (measured before qsa_score_rt). The slowdown
  grew faster than the length: the QSA block scores read the whole pooled key array once per query row. With 8 rows
  per work-group (`qsa_score_rt`, same logits) qsa_score fell from 13.8 to 2.4 s on a 32K prompt (pp32768 131-146 ->
  153-154 tok/s) and the 125K prompt went from 78.6 to 123.4 tok/s; the 250K prompt was not measured again.
- **Recommended context: 131,072** (−2 to −6 % against 32K); 262,144 only for occasional very long documents.

Since 18 Oct the automatic context gives both MoE models 131,072 tokens (it reserves 128K of context before sizing
the expert cache; it reserved 32K before).

### 4-bit KV cache: accuracy (simulated)

`ARC_KV4` rounds K and / or V as llama.cpp's q4_0 does (blocks of 32, 16 levels) before they are stored in the int8
cache, so the attention kernels are unchanged and only the accuracy is measured (no memory or speed gain yet).
Perplexity over the second half of each chunk of a code + documentation text (zero/engine.h and two docs files),
and KL of each scored token's distribution against the int8 run (its top 64 tokens + the rest as one bucket). The
first row of each model is the cost of int8 itself: f16 K/V (`--attn-f32`) against int8.

| Model | Context | Variant | Perplexity | KL vs int8 | Same top token |
|---|---|---|---|---|---|
| 27B | 8K | f16 (vs int8) | 2.1917 (int8 2.1928) | 0.0006 | 99.2 % |
| 27B | 8K | V 4-bit | 2.1970 | 0.0027 | 98.7 % |
| 27B | 8K | K + V 4-bit | 2.1963 | 0.0064 | 97.6 % |
| 27B | 32K | V 4-bit | 1.9979 (int8 1.9954) | 0.0024 | 98.6 % |
| 27B | 32K | K + V 4-bit | 2.0013 | 0.0060 | 97.8 % |
| 35B | 8K | f16 (vs int8) | 2.6639 (int8 2.6718) | 0.0112 | 97.8 % |
| 35B | 8K | V 4-bit | 2.6838 | 0.0160 | 96.6 % |
| 35B | 8K | K + V 4-bit | 2.7001 | 0.0311 | 95.8 % |
| 35B | 32K | V 4-bit | 2.3554 (int8 2.3494) | 0.0095 | 97.2 % |
| 35B | 32K | K + V 4-bit | 2.3659 | 0.0145 | 96.5 % |
| Flash Next | 8K | V 4-bit | 2.2003 (int8 2.2036) | 0.0238 | 95.6 % |
| Flash Next | 8K | K + V 4-bit | 2.2071 | 0.0313 | 95.0 % |
| Flash Next | 32K | V 4-bit | 2.0438 (int8 2.0406) | 0.0220 | 95.9 % |
| Flash Next | 32K | K + V 4-bit | 2.0450 | 0.0291 | 95.3 % |

- The error does not grow from 8K to 32K.
- K is more sensitive than V (K + V costs 2-2.5x the KL of V alone), as expected.
- The MoE models react more to any change (a slightly different attention output can pick other experts): for the
  35B even f16 against int8 gives KL 0.011, and V 4-bit adds about as much again.
- Flash Next has no f16 baseline: `--attn-f32` had no QSA masks (perplexity 42.6); it is refused for QSA models now.
- Scale granularity of a 4-bit V at 8K (KL vs int8): 27B 0.0027 (per 32 dims) / 0.0032 (per 64) / 0.0047 (per
  256 = one scale per key, which the current P x V kernels can fold into P like the int8 scale); 35B 0.016 / 0.021 /
  0.030 (perplexity 2.6838 / 2.6690 / 2.6884, int8 2.6718).
- Candidate: a real V-only 4-bit cache for long contexts (35B at 250K: the K/V reads are ~45 ms of a 92 ms step). A
  per-key scale is the simple kernel change (nibbles, an 8 x sum(P) correction per tile) but doubles the error of
  q4_0's per-32 scales; per-64 scales need the SB > 1 path of every attention kernel.

### 4-bit V copy for generation (`--v4`, opt-in, since 18 Oct)

`--v4` keeps the int8 V that prompt chunks read and adds a 4-bit copy that generation and the verification of
drafts read (attn_decode / attn_split / attn_dsplit, up to 8 rows): prompts keep their speed, generation at depth
reads half the V bytes, and the KV cache takes ~25 % more memory. The copy: per key and 64-dim block a scale
amax / 7 and 16 levels (n - 8) (an exact zero). Grids compared first with the `ARC_KV4` simulation (35B, 8K, KL vs
int8): (n - 8) * amax / 7 per 64 dims 0.0172, / 8 0.0212, (n - 7.5) * amax / 7.5 0.0237, per key 0.0264, per 128
dims 0.0292 (q4_0 per 32: 0.016).

35B UD-IQ4_XS, ctx 131,072:

| | int8 | `--v4` |
|---|---|---|
| 125K prompt | 321 tok/s | 316 |
| Generation after it (median step) | 72.8 ms (13.5 tok/s) | 67.5 ms (14.3 tok/s) |
| 32K prompt (attention) | 540 tok/s (15.4 s) | 570 (15.7 s) |
| Expert cache | 90 % | 87 % |
| Generation-path accuracy (8K fed 8 tokens at a time): perplexity, KL vs int8 | 2.8805 | 2.8915, 0.0208 |
| Flash Next, the same | 2.3162 | 2.2877, 0.0297 |
| 35B, 32K fed 8 tokens at a time | 2.3491 | 2.3600, 0.0124 |

At ctx 262,144 (35B): the 250K prompt 193 -> 190.8 tok/s, generation after it 92.5 -> 84.9 ms per step (10.6 ->
11.5 tok/s), expert cache 81 -> 76 %: the smaller cache does not cancel the gain.

**int8 windows (since 18 Oct evening).** Generation reads the first 128 keys (sink) and each row's last 4096 keys
(recent window) from the int8 V and only the rest from the 4-bit copy (`ARC_V4_SINK`, `ARC_V4_RECENT`; runtime
only, the cache layout is the same). 35B generation path, KL vs int8:

| sink / recent | 8K | 32K |
|---|---|---|
| 0 / 0 | 0.0232 | 0.0124 |
| 128 / 1024 | 0.0188 | – |
| 128 / 2048 | 0.0119 | – |
| **128 / 4096 (default)** | **0.0080** (perplexity 2.8691, int8 2.8805) | **0.0053** (2.3516, int8 2.3491) |

At 125K the windows are 3 % of the keys; the measured step was 70.7 ms (int8 72.8, without windows 67.5), within the
run-to-run spread, not separated further (the tests were stopped: `--v4` stays an option). Per-tile scale search
(squared-error optimal, `ARC_KV4=V64O`) was worse: 0.0221 vs 0.0172 for amax / 7 (outliers matter more than the mean
error). Under `--v4` the verification rows of the dense models run one by one (each has its own recent window):
27B MTP code 15.6 -> 14.6 tok/s.

Greedy answers with MTP and DFlash2 are identical to plain decoding under `--v4`; tool calls, prefix reuse and the
session cache (saved, server restarted, loaded again: the same follow-up answer; an int8 server refuses those
files) work through the server; the default path is bit-identical to before. Not measured: Flash Next's
generation path at 32K and beyond (8K: KL 0.0297).

#### First version (17-18 Oct): one 4-bit V for prompts and generation


Per key and 64-dim block a scale amax / 7.5 and 16 levels (n - 7.5) (the scale folds into P like the int8 one;
q4_0's signed scale cannot). 35B UD-IQ4_XS, against the int8 cache:

| | int8 | `--v4` |
|---|---|---|
| 8K perplexity, KL vs int8 | 2.6718 | 2.6749, 0.0245 (27B: 2.1928 -> 2.1934, 0.0041) |
| 125K prompt | 321 tok/s | 241 |
| Generation after 125K (median step) | 72.8 ms | 66.6 (14.7 tok/s), expert cache 90 -> 92 % |
| 250K prompt | 193 tok/s | 135 |
| Generation after 250K (median step) | 92.5 ms | 86.1, expert cache 81 -> 85 % |
| 32K prompt: attention / attn_prep | 15.4 / 0.31 s | 24.9 / 0.33 s |

Generation at depth gains 7-8 % (memory-bound attention reads half the V bytes); prompts lose 25-30 % because the
prompt attention is ALU-bound and with per-64 scales P is re-quantized four times per 16-key tile instead of once
(the atomics that write the nibbles cost nothing measurable). Greedy answers with MTP and DFlash2 are identical to
plain decoding under `--v4`; the default path is bit-identical to before.

## 2026-10-17: speculative decoding, MoE prompts, Flash Next

| Change | Before | After |
|---|---|---|
| Token-outer multi-token GEMVs (verification rows) | 27B FFN, 8 rows: 23 GB/s | 39-43 GB/s |
| Default MTP drafts 27B 3 -> 7, 35B 3 -> 5 | 27B code 12.6 tok/s, 35B code 34.2 | 15.2, 37.7 |
| 2-5-token GEMVs: 4 rows per sub-group for codebook types / long rows | 27B Indonesian with MTP 6.95 tok/s | 7.2 |
| DFlash2 drafter weights Q4_0 (was Q8_0) | 27B code 16.9 tok/s | 17.2 (drafter 0.84 GiB smaller) |
| DFlash2 selector: one-pass top-16 instead of nth_element | 35B code 48.4 tok/s, 27B 16.9 | 52.7, 18.3 |
| Draft confidence with a vectorized float exp | 35B code DFlash2 49.4 tok/s, MTP 37.5 | 53.3, 39.1 |
| DFlash2 probes backed off on dense models | 27B Indonesian hybrid 6.2 tok/s | 6.5 |
| Cached experts computed while missing ones are read from the SSD | Flash Next generation 6.6 tok/s | 7.3 |
| Flash Next prompt mixer (gated mean) with vector loads | 45 ms per 2048-row chunk; pp8192 98 tok/s | 3.7 ms; 127 |
| moe_rg (MoE GEMM on raw expert rows) for Flash Next's down projection | pp8192 145 tok/s | 165 |
| moe_rg for 35B 384-1152-token chunks | 412 / 440 / 449 / 486 / 529 tok/s (384 / 512 / 768 / 1024 / 1152) | 424 / 459 / 511 / 520 / 548 |
| serverz reports 4096-token chunks for streamed MoE (was 2048) | 35B pp8192 620 tok/s | 750 |
| Automatic context: expert cache first for streamed MoE | 35B server: 253,952 tokens, 60 % cache, 10-15 tok/s | 32,768-40,960 tokens, 77 % cache, ~32 / 18 tok/s (code / Indonesian) |
| Automatic context: Flash Next | 4,096 tokens (the 60 % cache reservation did not fit) | 32,768 |

**Later:** since 18 Oct the 35B uses 8192-token prompt chunks and Flash Next 2048 (35B at ctx 262K: 32K prompt
533 -> 604 tok/s); the automatic context reserves 128K before sizing the expert cache, so both MoE models get 131,072
tokens (35B cache ~76-81 %, Flash Next ~20 %). See the 18 Oct sections above.

Details of each change: [arcinferzero-log.md](archive/arcinferzero-log.md) (16-17 October entries).

## 2026-10-16: arcinferzero (Level Zero) becomes the default engine

arcinferzero, overnight results, 15 → 16 October 2026.

Tests ran from 17:00 to 06:05. Since this morning zero is the default engine; the old OpenCL engine is still available with `--opencl`. Every number here comes from real runs on this laptop.

Hardware: Core Ultra 5 125H, Arc Xe-LPG 112 EU, no XMX (DP4a), 32 GB RAM.


### Summary

| Measurement | Result | Context |
|---|---|---|
| Qwen3.6 35B, MTP 3 drafts (code) | 31.5 tok/s | 19.9 without MTP, identical answers |
| Gemma E4B, 2K prompt | 827 tok/s | 733 the evening before (+13 %) |
| Qwen3.8 27B, MTP (code) | 9.1 tok/s | 5.1 without MTP; 5 drafts used to be 3.8 |
| Match with OpenCL | 6 / 6 models | bit-identical logits, same image and audio answers |

### Answer speed through the server

400-token answers at temperature 0 to two questions: Python code, and an explanation of TCP/UDP in Indonesian. Answers with MTP are always exactly the same as without it. Values in tok/s.

| Model | Drafts | Without MTP | MTP, code answer | MTP, Indonesian answer |
|---|---|---|---|---|
| Qwen3.5 4B | 3 drafts | 20.5 | 30.4 | 25.9 |
| Qwen3.5 9B | 2 drafts | 12.1 | 16.7 | 15.0 |
| Qwen3.8 27B | 3 drafts | 5.1 | 9.1 | 7.4 |
| Qwen3.6 35B | 3 drafts | 19.9 | 31.5 | 24.6 |
| Gemma E4B | drafter | 21.6 | 39.6 | – |
| Gemma 12B | drafter | 9.8 | 21.1 | – |

Gemma uses its assistant drafter (not MTP) and was measured with the code question only (baseline, evening of 15 Oct). The Qwen numbers come from the last runs with the final build.

### Number of MTP drafts

Mean of the code and Indonesian answers, tok/s. More drafts are not automatically faster: every draft runs the MTP block with the full output head.

| Model | 1 | 2 | 3 | 4 | 5 | 7 | Default |
|---|---|---|---|---|---|---|---|
| Qwen3.5 4B | – | 22.9 | 24.8 | 25.2 | – | – | 3 (was 2) |
| Qwen3.5 9B | – | 15.8 | 15.6 | 15.9 | – | – | 2 |
| Qwen3.8 27B | – | – | 8.3 | – | 8.2 | 8.2 | 3 |
| Qwen3.6 35B | 23.9 | – | 26.1 | – | – | – | 3 (was 1) |

**Later (17 Oct):** with the token-outer multi-token GEMVs more drafts did pay off; the defaults became 7 for the
27B and 5 for the 35B (code 12.6 -> 15.2 and 34.2 -> 37.7 tok/s), 3 for the 4B and 2 for the 9B.

### Prompt and generation at different context lengths

`runz --bench-pp`: a prompt of N tokens, then 64 generated tokens. Prompt = tok/s processing the prompt; gen = tok/s generating after it. The "later" columns are a second, later measurement: for Gemma, evening of 15 Oct → morning of 16 Oct; for the Qwen3.8 27B prompt, morning → afternoon of 16 Oct (faster prompt GEMM; generation not re-measured). "–" means not re-measured.

| Model | Context | Prompt | Gen | Prompt, later | Gen, later |
|---|---|---|---|---|---|
| Qwen3.5 4B | 2K | 862.5 | 20.2 | – | – |
| | 16K | 696.9 | 18.7 | – | – |
| | 131K | 280.5 | 9.5 | – | – |
| Qwen3.5 9B | 2K | 399.1 | 12.1 | – | – |
| | 16K | 387.9 | 11.5 | – | – |
| | 131K | 221.9 | 8.8 | – | – |
| Qwen3.8 27B | 2K | 110.2 | 5.1 | 130.1 | – |
| | 16K | 102.8 | 4.7 | 125.4 | – |
| | 64K | 79.6 | 4.0 | – | – |
| Qwen3.6 35B | 2K | 660.0 | 20.1 | – | – |
| | 16K | 678.7 | 18.8 | – | – |
| | 131K | 253.5 | 13.8 | – | – |
| | 262K | 146.1 | 10.1 | – | – |
| Gemma E4B | 2K | 733.3 | 21.0 | 827.5 | 21.5 |
| | 16K | 571.1 | 19.6 | 624.9 | 20.1 |
| | 131K | 209.4 | 9.5 | 197.2 | 9.4 |
| Gemma 12B | 2K | 270.6 | 9.5 | 289.4 | 9.6 |
| | 16K | 218.4 | 9.2 | 227.7 | 9.2 |
| | 131K | 86.1 | 7.4 | 86.5 | 7.6 |

Generation after a long prompt is sometimes very noisy (one E4B run at 32K dropped to 10.8 from 17.9 tok/s). Seven repeat runs were steady at 18.5–19.0, so the E4B drop at 131K in a single run (209 → 197) is not treated as a regression yet.

### Kernels improved

| Kernel | Before | After |
|---|---|---|
| 35B generation attention, 64K | 1.16 ms | 0.94 ms (improved) |
| GEMV for 4–7 drafts (27B, 5 drafts) | 3.8 tok/s | 9.2 tok/s (improved) |
| attn_prep_g Gemma HD512, spill | 4,608 B | 0 (improved) |
| add_norm_quant Gemma, spill | 3,712 B | 64 B (improved) |
| gdn_conv Qwen, spill | 1,024 B | 1,024 B |
| moe_gateup_q 35B, spill | 2 KB | 2 KB |

The last two spills go away with 256 registers, but that is not faster, so they stay.

### Qwen prompt attention

The last 4K chunk at 64K depth, ms per layer. The current kernel (256 registers) against the best variant that splits the head dimensions.

| Model | Heads | attn_q8 (in use) | best attn_ps |
|---|---|---|---|
| 4B / 9B | 16 q / 4 kv | 926 ms | 1,117 ms |
| 35B | 16 q / 2 kv | 923 ms | 1,138 ms |
| 27B | 24 q / 4 kv | 1,516 ms | 1,669 ms |

### Correctness

| Test | Result |
|---|---|
| Logits, zero vs OpenCL, 11K tokens (4B, 9B, 27B, E4B, 12B) | bit-identical |
| Qwen3.6 35B with the same prompt chunking | bit-identical |
| Gemma E4B / 12B after this morning's spill fixes | bit-identical |
| Images (E4B, 12B, 9B) and audio (E4B, 12B) | same answers |
| MTP with 1–7 drafts, every Qwen model | same answers |
| Gemma tool calls with the constraint (stress test) | 9/10 valid (was 2/10) |
| API formats (OpenAI, Anthropic, Ollama, Responses, JSON schema, logprobs) | all working |
| API unit tests and tool-call streaming | all passed |
| New 35B generation attention, KL vs the f32 reference | within noise (flagged for attention) |

### Notes

- Correction: during the night I first concluded that Level Zero ignores the 256-register flag. That was wrong; my own environment switch came out empty. Every number on this page was measured again with the correct build.
- A server started right after another one stops sometimes runs at half speed. `arc-server stop` now waits 5 seconds, and runz logs the time of every step so the cause can be seen if it happens again.
- Not done yet: cheaper MTP drafts (a dynamic token list or a draft tree), and the two small spills above.
  **Later:** a fixed draft vocabulary was tried on 17 Oct and dropped (Indonesian tokens lie beyond id 131,072); the
  host-side cost of drafting was cut instead (one-pass top-K, vectorized softmax: 35B code 44 -> 53 tok/s).

## 2026-10-10 to 2026-10-14: the OpenCL engine, from the first version

Performance test report for arcinferzero, 10–14 October 2026: prompt processing (prefill) and token generation for models from 4B to 35B on the Intel Arc iGPU, from the first version to the current state.

**Running a 35B model on a laptop without a discrete graphics card.** This report summarizes the performance tests of arcinferzero, an inference engine built specifically for the Intel Arc iGPU, from its first version to its current state. The tests cover prefill (prompt processing) speed and token generation speed on six models, from Qwen3.5 4B to Qwen3.6 35B-A3B.

Every measurement was taken on the same machine. Data sources: the arcinferzero CHANGELOG, QUEUE, review_notes ([archive/review_notes.md](archive/review_notes.md)) and bench/results.


### Test platform

| Item | Value |
|---|---|
| CPU | Core Ultra 5 125H |
| iGPU | Arc, 112 EU (7 Xe-cores, 2.2 GHz) |
| Matrix units | No XMX (DP4a int8 only) |
| int8 peak | 13 TOPS (DP4a, measured) |
| Memory | 32 GB LPDDR5x |
| Bandwidth | ~75 GB/s measured (102 theoretical) |
| GPU allocation | 18.3 GiB (shared with Windows) |
| API | OpenCL 3.0 (Level Zero from 16 October) |

### The main limit: memory bandwidth

During token generation the model reads all of its weights once for every generated token. With a measured memory bandwidth of about 75 GB/s, the upper bound on generation speed is simply `75 GB/s ÷ weight size`. For example, Qwen3.8 27B with about 11 GB of weights can reach only about 6.5 tokens per second in theory, however good the kernels are.

**Would the CPU read faster? (2026-11-03, `bin\membw_probe.exe`)** xenolith, a Gemma engine for Xe-LP laptops
(Raptor Lake, DDR4), decodes on the CPU because there the CPU reads RAM faster than the iGPU. On this 125H it does
not, and the two together add little. 1 GiB buffers, 3 s per test, two runs on a quiet machine (an earlier pair
with Windows Search indexing gave the CPU's 18 threads 49-71 GB/s):

| Reader | GB/s |
|---|---:|
| iGPU alone | 73.1-74.5 |
| CPU alone, 1 / 4 / 8 / 12 / 18 threads | 20 / 47 / 60-61 / 69 / 72.5 |
| iGPU + CPU 4 threads | 81.5-82.3 (iGPU 61 of it) |
| iGPU + CPU 18 threads | 83.0-84.1 (iGPU 40-43 of it) |

So decoding on the CPU would not be faster here (all 18 threads only match the iGPU, and a generation step would
have them all busy), and splitting each matrix's rows between the CPU and the iGPU could gain at most ~13 % of
bandwidth (84 against 74), before the cost of a CPU / GPU meeting point at every matrix (~900 kernels per 27B
token). Not taken. The
probe is in the package for other machines: `bin\membw_probe.exe [--threads 1,4,8,all] [--gib 1] [--seconds 3]`.

So the most useful measure for generation is not tokens per second alone but **the share of bandwidth actually used**. In the first measurement Qwen3.8 27B used only 36 % of the bandwidth. The rest was lost in three places:

- **Decoding the quantization format:** formats such as IQ3_S, IQ2_XXS and IQ4_XS need extra compute to unpack into weight values.
- **Unaligned reads:** most blocks start at addresses that are not a multiple of 4 bytes, so they cannot be read with vector instructions.
- **Kernel launch overhead:** too many small kernels, each with a fixed cost.

#### Bandwidth use during token generation (% of ~75 GB/s)

| Model | First measurement | After the GEMV optimizations |
|---|---|---|
| Qwen3.5 4B | 64 % | 79 % |
| Qwen3.5 9B | 72 % | 86 % |
| Gemma 4 E4B | 68 % | 81 % |
| Gemma 4 12B | 80 % | 82 % |
| Qwen3.8 27B | 36 % | 72 % |
| Qwen3.6 35B | – | 58 % |

First measurement: QUEUE item 2. After the optimizations: quantization blocks re-laid-out so they can be read with aligned vector loads (12–13 October). Qwen3.6 35B has only one data point because the MoE expert kernel reads small, scattered blocks.

The largest gain came from a step that looks simple: **re-laying-out the bytes**. GGUF puts the `f16` scale at the start of every block, so the quantized data after it lands on an address that is not a multiple of 4 bytes. Moving the scale to the end (IQ2/IQ3) or gathering the scales at the start of the superblock (Q8_0, Q4_0) lets every GPU lane load its block in one vector instruction. The effect on GEMV speed per quantization type:

#### GEMV speed per quantization type (GB/s)

| Type | Before | After |
|---|---|---|
| Q8_0 | 37 | 77 |
| IQ2_XXS | 27 | 60 |
| IQ3_XXS | 41 | 62 |
| IQ3_S | 61 | 66 |
| IQ4_XS (E4B q) | 44 | 67 |
| Q6_K (head) | 66 | 72 |

Source: CHANGELOG 12 October (GEMV bandwidth) and review_notes (IQ4_XS gemv_v on E4B: q matrix 44 → 67 GB/s).

### Token generation: from the first version to now

The table below compares generation speed in the first measurement with the current state. For models that have an MTP block (Qwen) or a drafter (Gemma), the result with speculative decoding is shown too: a small model guesses several tokens at once and the main model verifies them in one pass. The output stays bit-identical to plain decoding, only faster.

#### Token generation speed (tokens/s)

| Model | First measurement | Now, without MTP | Now, with MTP / drafter |
|---|---|---|---|
| Qwen3.5 4B | 17.1 | 20.4 | – |
| Qwen3.5 9B | 10.3 | 12.0 | – |
| Gemma 4 E4B | 16.9 | 21.2 | 30.7 |
| Gemma 4 12B | 7.5 | 9.1 | 18.5 |
| Qwen3.8 27B | 4.1 | 4.9 | 9.5 |
| Qwen3.6 35B | 17.5 | 19.8 | 22.3 |

Qwen3.8 27B with MTP reaches 9.5 tok/s on code (3 drafts); on general text the number is lower. Gemma 4 12B and E4B: the first measurement used a community quantization file that was later replaced by Google's official QAT file (Q4_0). Qwen3.6 35B: the first measurement used the standard Unsloth file (12 October); the earlier 2-bit GSQ version was around 15 tok/s.

### Prefill: getting the most out of int8 compute

Prefill behaves differently from generation. Thousands of tokens are processed together, so the weights are reused many times and the limit moves from memory bandwidth to compute. This iGPU has no matrix units (XMX) and relies only on the `DP4a` instruction, four int8 multiplies in one step, with a peak of about 13 TOPS. arcinferzero converts all weights to int8 (W8), quantizes the activations per 32 values, and runs them through its own DP4a GEMM kernels, which reach 6–9 TOPS.

For comparison, here are results against llama.cpp (build b11527, Vulkan and SYCL backends, flash attention on, best ubatch) with the same prompts:

| Speedup | Measurement |
|---|---|
| 6× | Qwen3.8 27B, 11,240-token prompt: 97 s, against 590 s (Vulkan) and 504 s (SYCL) |
| 7.4× | Qwen3.8 27B, 33,937-token prompt: 5.5 minutes, against 40 minutes (Vulkan) |
| 3.8× | Qwen3.5 4B pp2048: 911 tok/s, against 242 (Vulkan) and 337 (SYCL) |
| 4.9× | Gemma 4 12B, 35,957-token prompt: 240 s, against 1,165 s (Vulkan) |

#### Prefill speed pp2048 (tokens/s)

| Model | arcinferzero | llama.cpp Vulkan | llama.cpp SYCL |
|---|---|---|---|
| Qwen3.5 4B | 911 | 242 | 337 |
| Qwen3.5 9B | 402 | 151 | 189 |
| Gemma 4 12B | 240 | 96 | – |
| Qwen3.8 27B | 113 | 23 | 25 |
| Qwen3.6 35B | 642 | – | – |

Source: bench/results/results.jsonl, 10 October (first test). Gemma 4 12B used a community Q4_K_M quantization file; SYCL was not tested. Qwen3.6 35B: llama.cpp cannot load the GSQ file, so only the arcinferzero number for the Unsloth Q3_K_M file is shown (13 October).

The lead also shows in generation after a long prompt. At 34K tokens of context Qwen3.8 27B still generates 3.70 tok/s, against 2.06 tok/s for Vulkan and 1.09 tok/s for SYCL. The difference comes from int8 attention: keys and values are stored as int8 with a per-row scale, and both the `Q·K` scores and `P·V` also use DP4a.

### Qwen3.8 27B: time to first token down from 116 to 89 seconds

The 11,240-token prompt on Qwen3.8 27B has been the reference since the start of development. Each step below is one optimization that proved to work:

| Time to first token | Step |
|---|---|
| 116 s | first version with correct output |
| 112 s | int8 attention scores and tiles in local memory |
| 101 s | int8 P·V, int8 V cache, head splitting |
| 94 s | split-K and Q4_K conversion to signed int8 |
| 91 s | per-layer prefill (W8 decode only once) |
| 89 s | fused SwiGLU and vectorized convolution |

Attention alone went from **33 seconds to 5.1 seconds**. This was done in stages: int8 scores with the key tile in local memory, then int8 `P·V` (probabilities quantized to 8 bits per block, following the SageAttention approach), then splitting heads across sub-groups.

### Qwen3.6 35B-A3B: mixture of experts on an iGPU

Qwen3.6 35B has 256 experts in every layer, but only 8 are active for each token. For generation this is a big advantage, since only about 2.4 GB is read per token, so the 35B runs about 4 times faster than the 27B. For prefill it is the opposite: each expert gets only about 64 tokens per 2,048-token prompt chunk, too few for GEMM to work efficiently. The optimizations done so far:

| Optimization (Qwen3.6 35B) | Before | After |
|---|---|---|
| Q8_0 stored once and decoded per prompt chunk | context 61,440 | 208,896 (Q3_K_S) |
| Router and shared expert fused into one GEMV | 17.4–18.5 tok/s | 18.2–18.8 tok/s |
| Experts run with int8 GEMM (decode per 64 experts, then GEMM per tile) | 476 tok/s | 642 tok/s (pp2048) |
| IQ3_XXS decode through local memory (decode_w8_sl) | 1,038 ms | 518 ms per chunk |
| DeltaNet qkv and z fused into one GEMV | 19.2 tok/s | 19.8 tok/s |
| MTP block enabled (Unsloth MTP repo file, Q3_K / Q4_K on the GPU) | 19.7 tok/s | 22.3 tok/s (83 % of drafts accepted) |
| MoE buffers share memory with the attention buffers | context 86K | 102,400 |
| Prompt attention with 4 heads per sub-group (21,590 tokens) | 9.4 s | 8.4 s |

### Accuracy: speed must not cost correctness

> An optimization that changes the output, however slightly, is not accepted.

Every optimization on the decode path is checked in two ways:

- **KL divergence against an f32 reference:** the token distribution is compared with a full-precision CPU computation. Results: Qwen3.5 4B 0.0021, Qwen3.6 35B (GSQ) 0.0008, Gemma 4 12B QAT 0.021.
- **Bit identity for MTP:** output with speculative decoding must be exactly the same as plain decoding on a 2K-token prompt.

The second check caught a well-hidden bug on the 35B. Two-token verification used an attention kernel that split the keys differently from the one-token kernel. As a result the text started to diverge after about 40 tokens, and only on long prompts. After the fix, the 35B MTP output is bit-identical again.

### Long context

Automatic context uses as much of the remaining GPU memory as possible after the weights, the work buffers and about 1.2 GiB kept free for Windows (**Later:** for MoE models with streamed experts the automatic context now reserves 128K of context before sizing the expert
cache, which gives 131,072 tokens; see the 18 Oct sections). Results at the extremes:

| Model | Prompt length | Processing time | Generation afterwards |
|---|---|---|---|
| Qwen3.5 4B | 235,929 tokens | 27.3 minutes (144 tok/s) | 9.0 tok/s |
| Gemma 4 E4B | 117,965 tokens | 11.9 minutes (165 tok/s) | 11.6 tok/s |
| Qwen3.8 27B | 81,100 tokens | 16.4 minutes (82 tok/s) | 4.9 tok/s |
| Qwen3.6 35B | 21,590 tokens | 44 s (493 tok/s) | – |

When used as an agent (Pi), these numbers are rarely felt directly. The server keeps the running conversation, so each turn processes only the new tokens. The per-project system prompt is also cached on disk, so a new Qwen3.8 27B session on a project that was opened before can start in about 5 seconds, against about 40 seconds before.

### Optimizations that did not pay off

Not every idea worked. These approaches were tried and dropped, with the reason:

- **Level Zero instead of OpenCL.** The gap between kernels was only 1.6–2 %, not worth rewriting the runtime.
  **Later: overturned.** Level Zero was built anyway (arcinferzero) and became the default engine on 16 October:
  bit-identical results, MoE experts streamed from the SSD with a GPU cache (35B at long contexts, Flash Next at all),
  explicit control of memory and queues, and many kernels made faster on it since (see the 16 and 17 October
  sections). The 1.6-2 % figure measured only the launch gaps, not what the runtime made possible.
- **SIMD8 GEMM.** Reached 13.7 TOPS in a microbenchmark, but was slower in the model.
- **P·V in f16.** No speedup, and the KL got worse.
- **32-key attention tile.** 14–20 % slower because of register spills.
- **Split-K in GEMV.** 512-row matrices were 10–15 % faster, but other matrices slowed down, so no gain overall.
- **W8 with a min value.** Only 2.4 TOPS, three times slower than converting to signed int8.
- **Byte-pair LUT for IQ4_XS.** Dropped from 66 to 55 GB/s; a small table in registers is still better.
- **Fusing down and combine (35B).** 212 ms against 211 ms. Fewer kernels are not automatically faster.
- **Q8_0 through gemv_v.** Slower than GEMV with a local-memory window.
- **Per-chunk DeltaNet.** Only 4–9 % of prefill time, so the extra complexity is not worth it.
- **attn_ps for the Qwen configurations.** Only 1.0–1.6 T MAC/s, below attn_q8 at about 2.2.
- **A third MTP draft on the 4B and the MoE.** No speed gain. Defaults: 3 drafts for the 27B, 1 for the MoE, and 2 for the other models.
  **Later: overturned** by faster multi-token verification: defaults now 7 (Qwen 27B-class, and whenever DFlash2
  drafts), 5 (MoE, 35B), 3 (4B), 2 (9B and Gemma).

### Next steps

Two priorities matter most to keep long-context performance up:

- **4-bit KV cache:** halves the data read per token at deep context and doubles the maximum context, provided its accuracy passes the tests.
- **Decode the 35B experts once per layer:** today about 22 % of the 35B prefill time is spent decoding the same weights again for every prompt chunk.
  **Later:** partly addressed on 17 Oct: 4096-token chunks (decode share 29 -> 17 %), and moe_rg, which reads the raw
  expert rows without the decode pass, for 320-1279-token chunks. Decoding once per layer across chunks is still
  open (it needs per-chunk MoE buffers of ~1 GB). **Later (18 Oct):** 8192-token chunks for the 35B give most of
  that gain (32K prompt 533 -> 604 tok/s), so decoding once per layer was not built.

Methodology note: generation numbers are the best of two runs, because the first run after another process stops tends to be slower, and the iGPU lowers its clock by about 5–8 % under sustained load. During this period some models also changed files (Gemma community quantization to Google QAT; 35B GSQ to Unsloth), and the tables note where the first measurement came from a different file.
