# What limits each kernel, per GPU

This page is how we decide what a kernel needs on each GPU kind, instead of trying settings until one wins. It
started on 2026-12-08, when the 140T's MoE kernels at 256 registers measured 13-17 % slower in generation than at
128 (#127).

## Why 256 registers aren't faster by themselves

An Xe core's register file has a fixed size. At 256 registers a thread, it runs half as many threads: 4 an EU instead
of 8 on Alchemist, the 140T and Meteor Lake, and likewise on Xe2 / Xe3. Threads are how the GPU hides memory latency:
when one waits on a load, the others issue. With half of them, the kernel must hide the latency itself, by keeping
more loads in flight in each thread. A kernel built for 128 and moved to 256 doesn't spill, but it has half the
threads doing the same work, so a memory-bound kernel loses bandwidth.

The extra registers pay only when they're used for one of two things:
- **loads in flight:** reads issued several iterations ahead, into registers or SLM;
- **bigger tiles:** more tokens x columns a thread, so each loaded byte is used more times. This needs enough work to
  fill the GPU with fewer, bigger tiles.

To reach a card's bandwidth, each Xe core must keep about bandwidth x latency bytes loading at all times (Little's law).
On a 140T that is about 80 GB/s x ~0.6 us, ~50 KB across the GPU, ~6 KB a core. At 128 registers, 8 waiting threads
supply that for free; at 256, the kernel's own reads ahead must.

## The method, per kernel and GPU kind

1. **Classify from data.** From the owners' `--prof` tables (below), each kernel is tagged:
   - **B**: at 70 % of bandwidth or more: done;
   - **M**: waiting on memory: big calls, below 70 % of bandwidth: too few bytes in flight;
   - **W**: short of work: calls under 4 MB or 40 us: too few work-groups or launches too small to fill the GPU;
   - **I**: issue-bound: 60 % of the compute peak or more (DP4a or XMX): decode or arithmetic instructions per byte;
   - **?**: the log has no byte count for it yet.

   Then the compiled code of each top kernel's inner loop (loads, DPAS, ALU instructions, registers) confirms the tag,
   per kind with the owners' compiler (ocloc 26.40).
2. **M:** size the reads ahead per kind from its bandwidth and latency; the 256-register form uses its registers for
   loads in flight, not for bigger tiles.
3. **W:** make parallel work: split K, more rows a work-group, several experts or matrices a launch, fused launches.
4. **I:** fewer instructions per byte: weights repacked at load (no decode in the loop), decode once to int8 then a
   GEMM on XMX, integer sums per superblock (KL-checked), XMX where a kind has it and doesn't use it yet.
5. **Every form:** bit for bit or under the KL limit, and an A B B A against the measured 128-register form. The
   fastest wins, whether it spills or not ([spills.md](spills.md), "The rule"). Defaults are set per kind from those runs. Xe-LP has no 256-register mode: the same
   method within 128.

## What the tables show (2026-12-08)

- **Generation is near bandwidth on the B390** (79-97 % on every kernel but the HC mixers) and the B70 (81-85 %). Elsewhere the
  same kernels sit at 50-70 %: the B60 (27B FFN 64-76 %, Qwen4 `gemm_qkvz` 65 %, `lm_head` 67 %), the A770 (27B FFN
  51-60 %), the 140T (27B FFN 68-72 %) and Meteor Lake (~60 %, from logs that name no model). These are **M**: bytes in flight.
- **Qwen4's one-token HC mixers (`hc_up1`, `hc_down1`) are short of work on every discrete card**: 2.4-2.7 MB a call,
  25-55 us, 22-69 % of bandwidth, together 27 % of the B60's Qwen4 generation time and 31-32 % of the B580's and
  B70's. **W**, the largest shared lead in generation.
- **Qwen4's MoE generation kernels** (`moe_gateup`, `moe_down`) are at 26-53 % on the B60 and the A770
  (**M** / **W**), against 79-86 % on the B390.
- **Prompts on GPUs without XMX in use are issue-bound**: the 140T's prompt GEMMs run DP4a at 64-93 % of its DP4a
  peak, Meteor Lake's at 63-66 % (logs that name no model). On the 140T the fix is XMX (the 8-lane expert GEMM in progress); on Meteor Lake, fewer
  instructions per byte.
- **The biggest prompt kernels can't be classified yet:** `moe_gateup`, `moe_down`, `attention`, `hc_gemm_f32` and
  `h8_decode` print no byte or operation counts, and XMX kernels print no TOPS. Together they are 63-78 % of a Qwen4
  prompt. `--prof` prints those counts since release 2026.12.08.13; the owners' next logs fill them in.

From the compiled code (ocloc 26.40, 2026-12-08):
- **Precise mode's one-token expert tile** (`moe_gateup_q` / `moe_down_q`, TM 1) is built at 256 registers on every
  kind, but uses ~100 of them for the 35B's IQ4_XS gate / up on the 140T and Alchemist. So the 256 build halves the
  threads and spends nothing on loads in flight, which matches #127's 13-17 % slower generation at 256. Every 256 form
  tried on Meteor Lake lost to the 128 build; since 2026-12-09 that tile is built at 128 on Xe-LPG and the 140T
  (below).
- **Xe-LP (Iris Xe, `tgllp`) spills precise mode's expert tiles**, with no 256 mode to move to: TM 8 gate / up 122 and
  down 340 scratch messages, TM 1 IQ4_XS gate / up 5. The fix is a smaller prompt tile there.

### Precise mode's one-token expert tile on Meteor Lake: 128 against every 256 form (2026-12-08)

The laptop's 125H (Xe-LPG, Windows driver), Qwen4 35B-A3B UD-IQ4_XS precise mode, the golden prompt in chunks of 512
then 64 generated tokens with `--prof-gen`. Each row is `moe_gateup` (IQ4_XS gate / up, 2,560 launches) in ms, one
value per run, runs in A B B A orders. The counts are the inner loop's per K step, compiled for `mtl-h` by ocloc
26.40: instructions, sends (memory messages) and ALU instructions. Every form gave the same logits
(38C37B74F1D5CB37).

| form | what it does | gate / up ms | instr / sends / ALU |
|---|---|---|---|
| A | the 256 build (the default since 2026-12-08) | 448 / 443 | 479 / 74 / 374 |
| B | the same code at 128 registers | 407 / 406 | 487 / 74 / 372 |
| C | 256: the next K step's raw blocks of every row read before the current step is decoded | 490 | 602 / 74 / 448 |
| C2 | C, and the activations' next step too | 524 | |
| D | C with 2 rows a sub-group | 574 | |
| R | C2, IQ4_XS's codebook by sub-group shuffles instead of the local table | 1,055 | 759 / 10 / 736 |
| R2 | C2, byte-pair tables (512 entries, one lookup per packed byte) in local memory | 563 | 476 / 42 / 400 |
| PA | byte-pair tables without the reads ahead, 256 | 579 / 540 | 391 / 42 / 326 |
| PB | PA at 128 | 510 / 512 | 388 / 42 / 326 |

What this shows:
- **Fewer instructions didn't make it faster.** PA / PB issue a fifth fewer instructions than A / B, and sends fall
  from 74 to 42, yet they are 15-25 % slower. R removes almost every send and doubles the ALU work: 2.4x slower.
- **The likely limits:**
  - local-memory bank conflicts in the codebook lookups (16 lanes reading a 256- or 512-entry table at data-dependent
    addresses serialize on shared banks);
  - at 256, half the threads to hide the latency, which reads ahead in the same thread did not make up for (C, C2, D).
- **The rule:** this kernel is built at 128 on Xe-LPG. On Meteor Lake, every 256 form tried was slower than the
  128 build. The 140T (the same 32-byte registers) follows the 125H until its owner's A B B A (#127). The other kinds
  keep the 256 build, unmeasured. `ARC_MOE_Q2F_GRF=256` / `fit` force either.
- **The exception, tried and not taken: a Q4_K down at 128.** At its 4 rows a sub-group it spills at 128 (ocloc 26.40:
  23 scratch messages on mtl-h, 2 on arl-h), so it stays at 256, where it spills nothing. At 2 rows it fits 128 with
  no spills and the same sums, but the 125H measured it slower: `moe_down` 341 / 332 ms (4 rows, 256) against 382 /
  381 ms (2 rows, 128) over 64 tokens, A B B A, Qwen4 35B precise, 2026-12-09. Don't retry it on Xe-LPG.

### The 16-lane XMX prompt GEMM: which forms fit 128 (2026-12-09)

The cards with 64-byte registers (B-series, Lunar Lake, Panther Lake, the Max) build the XMX prompt GEMM (`gemm.cl
-DXMX -DTP=8`) at 128 registers by default, for more threads a core. Not every weight layout fits there. ocloc 26.40,
scratch messages at 128 (none at 256 for any form; `-DX2D` on / off):

| form | bmg-g21 / bmg-g31 / lnl-m | ptl-h | pvc |
|---|---|---|---|
| `QTYPE=102` | 83 / 107 | 0 | 96 / 146 |
| `QTYPE=102 -DACT32` | 144 / 156 | 0 | 156 / 201 |
| `QTYPE=14` (Q6_K) | 48 / 66 | 0 | 25 / 62 |
| `QTYPE=100` | 36 / 61 | 0 | 17 / 58 |
| `-DACT32 -DMOE_TILES QTYPE=14` | 61 | 54 | 101 |
| `-DACT32 -DMOE_TILES QTYPE=100` | 36 | 65 | 94 |

Fit at 128 on all five: 8, 12, 13, 101, 103, 110, 111, and with `-DACT32` 14 and 100 too; the tiles of 8 and 101. A
Pro B60's and a B580's drivers (26.40) printed the same forms spilling, 768-4,288 bytes a thread (#121, #123), and their
27B prompt went faster with the GEMMs at 256: pp4096 2,015 -> 2,064 (+2.4 %) and 1,995 -> 2,032 (+1.9 %), generation
unchanged. So these forms now build at 256 (`xmx_fits128`, `zero/gemm/layer.h`; a layout not in the table takes 256 too);
the rest keep 128. `ARC_GEMM_GRF=128` / `ARC_MOE_GRF=128`, or an `ARC_GRF` entry, still decide by hand.

A spill is not always slower. Since 2026-12-16 Inkling 2's expert tiles on the B-series take 128 where that was faster
(`gemm::moe_tiles_spill_ok`, `zero/gemm/kind_defaults.h`), and the rebuild on spill leaves them there:
- `QTYPE=8`: at 256 from 2026-12-10 to 12-16, because Windows drivers spill it 4,544 bytes a thread at 128 (ocloc 26.40
  gives 0). A B70 that spills it runs it 2.4-2.7 times as fast at 128 (#122).
- `QTYPE=100`, gate / up only: 12 % faster on a B60 with a spill of 896 / 1,152 bytes (#121).

How the tables were made: every `GPU time by kernel` table in the logs attached to issues #121-#131 (212 tables), per
card, model and phase (generation or prompt), the median over tables of each kernel's share of GPU time, % of
bandwidth, % of the compute peak (where printed), MB a call and time a launch. Logs from several releases are mixed,
so a row is a lead to check, not a measurement of today's code. Cards or models with no table here have no `--prof`
log yet: the B50, the 140V, Xe-LP and Meteor Lake's Qwen4 runs.

## The tables

#### 140T, 27B, generation (4 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `h8_decode` | 29 % | - | - | - | 1928.6 | ? |
| `gemm_down` | 12 % | 71 % | - | 40.64 | 625.2 | B |
| `gemm_up` | 11.2 % | 72 % | - | 37.73 | 578 | B |
| `gemm_gate` | 9.6 % | 68 % | - | 37.43 | 573.7 | M |
| `decode_w8` | 7.2 % | 32 % | - | 39.24 | 1671.8 | M |
| `gemm_qkv` | 4.2 % | 64 % | - | 22.07 | 346 | M |
| `h8_weights` | 4.1 % | - | - | - | 1825.2 | ? |
| `gemm_ssm_out` | 3.3 % | 64 % | - | 15.03 | 230.4 | M |

#### 140T, Qwen4 35B-A3B, prompt (4 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `moe_gateup` | 25.2 % | - | - | - | 179996.8 | ? |
| `attention` | 21.4 % | - | - | - | 552338.5 | ? |
| `moe_down` | 16.9 % | - | - | - | 117624.9 | ? |
| `hc_gemm_f32` | 10.4 % | - | - | - | 18533.3 | ? |
| `gemm_qkv` | 4.4 % | 15 % | 64 % | 230.16 | 20762.5 | I |
| `gemm_z` | 2.2 % | 16 % | 64 % | 119.8 | 10367.8 | I |
| `hc_norm` | 2.1 % | - | - | - | 7414.4 | ? |
| `gemm_ssm_out` | 1.5 % | 15 % | 93 % | 78.64 | 7170.5 | I |

#### A770, 27B, generation (5 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `h8_decode` | 26.9 % | - | - | - | 336 | ? |
| `gemm_up` | 17.9 % | 51 % | - | 38.37 | 189.7 | M |
| `gemm_gate` | 17.6 % | 51 % | - | 38.37 | 189.4 | M |
| `gemm_down` | 16.1 % | 60 % | - | 40.64 | 158.9 | M |
| `gemm_gateup` | 14.7 % | 47 % | - | 216.67 | 1146.7 | M |
| `gemm_ssm_out` | 4.7 % | 62 % | - | 15.03 | 58.5 | M |
| `gemm_qkv` | 3.9 % | 47 % | - | 76.06 | 407.3 | M |
| `rmsnorm_h8r` | 3.6 % | - | - | - | 141.2 | ? |

#### A770, Qwen4 35B-A3B, generation (3 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `hc_up1` | 14.9 % | - | - | - | 52.3 | ? |
| `gemm_qkvz` | 9.7 % | 55 % | - | 26.84 | 131.2 | M |
| `attention` | 8.5 % | 9 % | - | 4.61 | 241 | M |
| `moe_gateup` | 8.1 % | 53 % | - | 10.29 | 57.7 | M |
| `rmsnorm_quant` | 6.9 % | 0 % | - | 0.02 | 27.3 | W |
| `moe_down` | 5.7 % | 47 % | - | 6.51 | 40.6 | M |
| `hc_down1` | 5.6 % | - | - | - | 23.5 | ? |
| `gemm_ssm_out` | 4.8 % | 30 % | - | 8.94 | 79.4 | M |

#### A770, Qwen4 35B-A3B, prompt (1 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `moe_down` | 31.8 % | - | - | - | 7071 | ? |
| `moe_gateup` | 26.2 % | - | - | - | 5828 | ? |
| `hc_gemm_f32` | 13.9 % | - | - | - | 763 | ? |
| `gemm_qkv` | 3.9 % | 26 % | 58 % | 45.22 | 572.8 | M |
| `gdn_recur` | 3.3 % | 10 % | - | 29.49 | 986 | M |
| `gemm_ssm_out` | 2.2 % | 18 % | 50 % | 18.09 | 329.5 | M |
| `gemm_z` | 2.1 % | 24 % | 52 % | 23.2 | 318.3 | M |
| `decode_w8` | 1.7 % | 67 % | - | 11.93 | 58.5 | M |

#### B390, 27B, generation (8 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `gemm_down` | 21.2 % | 92 % | - | 40.64 | 559.7 | B |
| `gemm_up` | 19.8 % | 91 % | - | 37.73 | 522.6 | B |
| `gemm_gate` | 19.6 % | 91 % | - | 37.43 | 517.5 | B |
| `gemm_qkv` | 6.5 % | 89 % | - | 22.07 | 313.7 | B |
| `gemm_ssm_out` | 6.1 % | 89 % | - | 15.03 | 214.6 | B |
| `lm_head` | 5.5 % | 97 % | - | 716.16 | 9343 | B |
| `gemm_z` | 4.1 % | 88 % | - | 13.74 | 196.9 | B |
| `gemm_qkvz` | 4 % | 93 % | - | 38.44 | 525.9 | B |

#### B390, Qwen4 35B-A3B, generation (2 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `gemm_qkvz` | 14.9 % | 93 % | - | 17.4 | 233 | B |
| `lm_head` | 12 % | 94 % | - | 419.17 | 5601.2 | B |
| `moe_gateup` | 11 % | 86 % | - | 8.93 | 129.6 | B |
| `hc_up1` | 9.6 % | 55 % | - | 2.73 | 55 | W |
| `gemm_ssm_out` | 7.7 % | 92 % | - | 8.94 | 121.2 | B |
| `hc_down1` | 6.6 % | 69 % | - | 2.44 | 37.9 | W |
| `moe_down` | 6.4 % | 79 % | - | 4.79 | 75.3 | B |
| `gemm_q` | 5 % | 95 % | - | 17.9 | 236.2 | B |

#### B390, Qwen4 35B-A3B, prompt (17 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `moe_gateup` | 37.4 % | - | - | - | 160534.9 | ? |
| `moe_down` | 24.1 % | - | - | - | 101570.8 | ? |
| `hc_gemm_f32` | 8 % | - | - | - | 7932.1 | ? |
| `attention` | 6.5 % | - | - | - | 61744 | ? |
| `gemm_qkv` | 3.6 % | 31 % | - | 230.16 | 9309.2 | M |
| `hc_norm` | 2.6 % | - | - | - | 5080 | ? |
| `hc_up` | 2.2 % | - | - | - | 3885 | ? |
| `hc_combine` | 2.1 % | - | - | - | 4238.5 | ? |

#### B580, 27B, prompt (8 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `h8_decode` | 42.1 % | - | - | - | 683.6 | ? |
| `h8_weights` | 2.6 % | - | - | - | 283.5 | ? |
| `h8_act` | 2.3 % | - | - | - | 102.9 | ? |
| `rmsnorm_h8r` | 1.8 % | - | - | - | 78.7 | ? |
| `attn_prep` | 0.4 % | - | - | - | 19.7 | ? |
| `gated_norm_quant` | 0.2 % | - | - | - | 3.2 | ? |
| `gdn_conv` | 0.2 % | - | - | - | 2.6 | ? |
| `swiglu_quant` | 0.2 % | - | - | - | 4.1 | ? |

#### B580, Qwen4 35B-A3B, generation (3 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `hc_up1` | 17.5 % | 47 % | - | 8.45 | 40.1 | M |
| `hc_down1` | 14.5 % | 63 % | - | 8.93 | 31.3 | W |
| `gemm_qkvz` | 9.6 % | 70 % | - | 16.53 | 53.1 | B |
| `lm_head` | 7.6 % | 74 % | - | 419.17 | 1260.6 | B |
| `attention` | 4.6 % | - | - | - | 73.9 | ? |
| `gemm_ssm_out` | 4.4 % | 58 % | - | 6.18 | 24.2 | W |
| `gemm_router` | 2.9 % | - | - | - | 12 | ? |
| `gemm_router_sh` | 2.8 % | 59 % | - | 3.08 | 11.6 | W |

#### B580, Qwen4 35B-A3B, prompt (16 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `moe_gateup` | 31.9 % | - | - | - | 5933.9 | ? |
| `hc_gemm_f32` | 10.7 % | - | - | - | 3026.2 | ? |
| `attention` | 10.2 % | - | - | - | 25466 | ? |
| `moe_down` | 9.8 % | - | - | - | 5443.2 | ? |
| `gemm_qkv` | 5.9 % | 11 % | - | 124.78 | 2497.8 | M |
| `gemm_z` | 2.9 % | 12 % | - | 64.75 | 1207.7 | M |
| `gemm_ssm_out` | 2.8 % | 8 % | - | 44.28 | 1187.3 | M |
| `gdn_recur` | 2.6 % | 11 % | - | 105.38 | 2209.2 | M |

#### B60, 27B, generation (6 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `h8_decode` | 28.5 % | - | - | - | 519.2 | ? |
| `gemm_gate` | 21.1 % | 64 % | - | 37.43 | 131.6 | M |
| `gemm_up` | 20.6 % | 66 % | - | 37.73 | 128.4 | M |
| `gemm_down` | 19.2 % | 76 % | - | 40.64 | 120.2 | B |
| `gemm_gateup` | 16.3 % | 44 % | - | 216.67 | 1098.1 | M |
| `gemm_qkv` | 6.2 % | 70 % | - | 22.07 | 70.5 | B |
| `gemm_ssm_out` | 6 % | 67 % | - | 15.03 | 50.1 | M |
| `gemm_z` | 4.8 % | 56 % | - | 13.74 | 54.7 | M |

#### B60, 27B, prompt (2 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `h8_decode` | 29.2 % | - | - | - | 519.2 | ? |
| `gemm_gateup` | 17.9 % | 36 % | - | 216.67 | 1098.6 | M |
| `gemm_down` | 8.9 % | 55 % | - | 70.02 | 273.8 | M |
| `gdn_recur` | 8.1 % | 13 % | - | 40.04 | 692.9 | M |
| `decode_w8` | 4.6 % | 34 % | - | 34.03 | 215.1 | M |
| `gemm_qkv` | 3.9 % | 52 % | - | 76.06 | 325.6 | M |
| `h8_weights` | 3.1 % | - | - | - | 311.5 | ? |
| `rmsnorm_h8r` | 3 % | - | - | - | 91.5 | ? |

#### B60, Qwen4 35B-A3B, generation (10 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `hc_up1` | 14.4 % | 22 % | - | 2.73 | 28.1 | W |
| `hc_down1` | 12.9 % | 39 % | - | 2.44 | 32.6 | W |
| `gemm_qkvz` | 8.8 % | 65 % | - | 17.4 | 58.7 | M |
| `moe_gateup` | 8.4 % | 37 % | - | 6.71 | 40.6 | M |
| `attention` | 7.5 % | - | - | - | 150.7 | ? |
| `lm_head` | 7 % | 67 % | - | 419.17 | 1392.3 | M |
| `moe_down` | 6.4 % | 26 % | - | 3.63 | 30.8 | W |
| `gemm_ssm_out` | 4 % | 74 % | - | 8.94 | 26.8 | B |

#### B60, Qwen4 35B-A3B, prompt (4 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `moe_gateup` | 34.9 % | - | - | - | 84777.8 | ? |
| `moe_down` | 26.8 % | - | - | - | 65035.2 | ? |
| `hc_gemm_f32` | 11.2 % | - | - | - | 6698.7 | ? |
| `attention` | 5.3 % | - | - | - | 48028 | ? |
| `gemm_qkv` | 4.1 % | 8 % | - | 230.16 | 6693.7 | M |
| `gemm_z` | 2 % | 8 % | - | 119.8 | 3214.6 | M |
| `gdn_recur` | 1.7 % | 8 % | - | 206.57 | 5602.2 | M |
| `hc_norm` | 1.2 % | - | - | - | 1487.5 | ? |

#### B70, Qwen4 35B-A3B, generation (1 tables)

| Kernel | Share | Bandwidth | TOPS | MB a call | us a launch | Tag |
|---|---|---|---|---|---|---|
| `hc_up1` | 17.6 % | - | - | - | 33 | ? |
| `hc_down1` | 13.4 % | - | - | - | 25.1 | ? |
| `gemm_qkvz` | 10.5 % | 84 % | - | 26.84 | 53.3 | B |
| `attention` | 8.9 % | - | - | - | 135.9 | ? |
| `lm_head` | 5.6 % | 81 % | - | 419.17 | 855.8 | B |
| `gemm_ssm_out` | 3.4 % | 85 % | - | 8.94 | 17.4 | B |
| `gemm_router` | 3.1 % | - | - | - | 11.6 | ? |
| `qsa_select` | 2.7 % | - | - | - | 41.8 | ? |

