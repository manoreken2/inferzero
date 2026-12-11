# The B-series' Qwen4 generation toward 99 % of bandwidth (2026-12-09)

Part of QUEUE.md's 99 % row. The baseline is Andr010's B60 profile on 2026.12.09.08 (#121, `bench-prof-gen-08.txt`):
- the model: Qwen4-35B-A3B GSQ-RCO IQ3_S, precise mode;
- the run: `--bench-pp 512 --n 128 --prof-gen`, so the attention sees ~512-640 keys;
- the result: tg128 55.17 tok/s, 17.43 ms of kernels a token, 0.69 ms idle; no spills printed.

The earlier baseline (12-07, at 4K depth on .07: 47.51 tok/s, 20.52 ms of kernels) had attention at 3.77 ms a token.
A competing Level Zero engine reports ~125 tok/s plain on a B70.

## Per token

Columns:
- ms: the run's kernel time divided by 128 (the share of the B60's bandwidth in brackets, where the profile gives it);
- MB: the bytes a call times the calls a token;
- floor: the MB at 451.4 GB/s, 99 % of the B60's 456.

| block | kernels | ms | MB | floor ms | gap ms |
|---|---|---|---|---|---|
| HC mixers | hc_up1 2.82 (54 %), hc_down1 2.40 (67 %) | 5.22 | 1,411 (f32) | 3.13 | 2.1 |
| MoE | moe_gateup 1.78 (33 %), moe_down 1.22 (26 %), the f32 router 0.53, router_sh 0.47, down_sh 0.24, moe_route / moe_quant / moe_combine / swiglu_quant 0.49 | 4.73 | ~665 | 1.47 | 3.3 |
| attention, 10 layers at ~512 keys | attention 1.34 (10 launches of 133 us, 13.5 GB/s), attn_prep 0.25, qsa_ix / qsa / combine / gate 0.17 | 1.76 | < 20 | < 0.05 | 1.7 |
| dense GEMVs | gemm_qkvz 1.70 (64 %), lm_head 1.39 (67 %), ssm_out 0.80 (51 %), gemm_q 0.40, gemm_ab 0.40, gemm_o 0.26 | 4.95 | ~1,316 | 2.92 | 2.0 |
| DeltaNet and the rest | gdn_recur 0.32 (87 %), gdn_conv, gated_norm_quant, ple, lg | ~0.77 | ~130 | 0.29 | 0.5 |
| total | | 17.43 | ~3,560 | 7.9 (~127 tok/s) | 9.5 |

The f32 HC mixers are this file's single largest block of bytes: ~1.4 GB of the 3.56 GB a token, 5.2 ms (160 mixers in
f32, 2 in BF16). The engine stores a mixer in Q8 only where the file's own Q8_0 / Q6_K comes back bit for bit
(`engine_load.h` hc_mixer_weight). As Q8_0 they would be 0.37 GB, and the floor 5.6 ms (~178 tok/s): step 3b.

The attention's 1.34 ms at only ~512 keys is the occupancy problem at shallow depth too: each layer's decode attention
runs a few work-groups for 133 us, far from any byte floor. Step 1 is measured at this depth as well as at 4K and 32K.

A token takes ~1,000 launches. The small kernels between the products take 3-15 us each, ~1.7 ms a token together.

## The order (the Researcher, 2026-12-09)

1. **Attention at depth: one decode-attention launch per layer.** Each layer now runs 7 launches, each too small for
   the card. The plan:
   - after qsa_select, one launch split over the selected keys;
   - attn_prep and attn_gate_quant in its prologue and epilogue;
   - qsa_score and qsa_ix inside qsa_select;
   - QSA stays at its trained 2,048 keys.

   Measured at ~512 keys, 4K and 32K, A B B A, in both modes, on the B60, the 140T and the laptop. Expected: ~1 ms a token
   instead of 3.6 at 4K, and ~0.5 ms instead of 1.76 at ~512 keys.
2. **MoE: every expert's rows in one launch, spread by the GPU's thread count.** moe_down gets swiglu_quant in its
   prologue and moe_combine in its epilogue. Each expert's sums keep their order (bit for bit where it can). The
   router as Q8 rows only with KL checked in both modes. Expected: ~2 ms a token instead of 4.6.
3. **(b) f32 HC mixers stored as Q8_0 where they don't come back exact: measured, not taken (2026-12-11, below).**
   Fast mode already loads every mixer as Q8_0 (`engine_load.h` `load_hc_down` / `hc_mixer_weight` keep f32 / BF16
   rows only in precise mode), so only a precise-mode opt-in was left.

For each step:
- the launch budget must not go OVER;
- the before-after row gives the plan's expected ms next to the measured ms.

## Step 2's design (2026-12-11)

### What a one-token MoE layer runs today

Qwen4, one token, no expert-cache split (`zero/engine_moe.h` `layer_moe`), nine launches. Per-token times are from
Andr010's B60 (the table above, GSQ IQ3_S) and the laptop (main 0b643c9d, UD-IQ4_XS precise, `--bench-pp 512 --n 128
--prof-gen`, `ARC_XCPU=0`):

| # | launch | what it does | B60 ms | laptop ms |
|---|---|---|---|---|
| 1 | `gemm_router_sh` | the router's rows with the shared expert's gate and up, one GEMV | 0.47 | 2.23 |
| 2 | `gemm_router` | the f32 / BF16 router (HC models) | 0.53 | 1.57 |
| 3 | `moe_route` (`moe_route1`) | top-k, the weights, the tile list (NU tiles) | ┐ | 0.55 |
| 4 | `moe_gateup` (`moe_gateup_q`) | the NU experts' gate and up rows, SwiGLU into `mh_` (f32) | 1.78 | 6.40 |
| 5 | `moe_quant` | `mh_` to int8 (`mhq_` / `mhsc_`; the residual plane too in precise mode) | │ 0.49 | 0.29 |
| 6 | `swiglu_quant` | the shared expert's SwiGLU and int8 | │ | 0.44 |
| 7 | `gemm_down_sh` | the shared expert's down GEMV into `msh_` | 0.24 | 1.23 |
| 8 | `moe_down` (`moe_down_q`) | the NU experts' down rows into `my_`, one row per slot | 1.22 | 5.11 |
| 9 | `moe_combine` | the residual + the NU slots in order + `sgate` x the shared row | ┘ | 0.28 |

Facts that shape the design:
- **Gate / up and down are already one launch each over all NU experts:** the tile list is the grid's second
  dimension (`expert.h` `mm_expert_small_gu` / `_dn`). What is left is the launches around them (5, 6, 7, 9) and how
  the two big ones fill the GPU.
- **The laptop is GPU-bound** (98 % busy, ~3.5 us of host time a launch), so launches cost it little: launches 5, 6
  and 9 are ~1 ms of 58 a token. The B60's launches cost more (~2.5 us each, plus a ramp per kernel), and its five
  small MoE launches are 0.73 ms of 17.4.
- **Down cannot join gate / up in one launch** without a grid-wide wait (every slot's whole `h` comes before any down
  row). A spin wait across work-groups is not allowed here (a hung kernel froze the laptop, docs/gpu-failsafe.md), so
  the floor is two launches for the experts, with everything else folded into them.
- **`-DDN_QIN` exists** (2026-12-10, `ARC_MOE_DN_QIN=1`, opt-in): `moe_down_q` quantizes the slot's f32 `h` itself,
  which removes launch 5. It is limited to one pass (not `Q2F`, so not precise mode) and to unpadded F.

### The steps

Each is a plan key, off by default on every kind, decided per kind by the sweep (as `fz` / `fcomb` / `fgate`).

- **2a, `qin`: launch 5 into moe_down's prologue, in both modes.** Extend `DN_QIN` to `Q2F`: each work-group
  quantizes its slot's 512 values in two planes (int8, then the residual's int8 with its own scale), with the same
  per-32 arithmetic as `moe_quant`'s `-DQ2M` form (round to nearest even, the same scale expressions). The work is
  repeated by every row group of a slot, but it is F floats (512 for Qwen4), cheap next to the slot's down rows.
  Bit for bit: the same quantized bytes, checked by `--dump-logits`, and by an ISA check that both kernels compute the
  scales the same way (no contraction differences: `-cl-mad-enable` is on in both programs). One launch less a layer.
  Built (2026-12-11): also on the staged-window path (Q4_K / Q5_K / Q2_K / Q3_K, which have no vector decoder; the
  laptop's Qwen4 has Q4_K down rows), each step's block quantized once for the sub-group's rows. The laptop's Qwen4
  bit for bit in both modes at 512 / 4K. Its register file and rows from ocloc 26.40's spill scan (five devices,
  every down type): the precise mode at 256, the codebook types IQ1_S / IQ3_XXS / IQ3_S at 2 rows; the fast mode at
  the plan's own, but six types at more than 2 rows at 256 (`zero/gemm/strategies/expert.h`).
- **2b, `shd`: launches 6 and 7 as one more tile of moe_down.** The shared expert becomes tile NU: its down rows from
  `L.down_sh`, its input `swiglu(gate_sh, up_sh)` from launch 1's output, quantized in the prologue as 2a does, its
  row written to `msh_` with weight 1 (`moe_combine` keeps applying `sgate`). Only where `down_sh`'s type is one
  `moe_down_q` decodes and its row count is E. **Not bit for bit by construction:** `gemm_down_sh` is the dense GEMV
  (`linear`, its own route, rows and sum order) and `swiglu_quant` quantizes per its own form. Two ways:
  - (i) reproduce the dense GEMV's order in the extra tile (the same per-row lane split and reduction): bit for bit,
    but it ties moe_down's code to the GEMV route's form on each kind;
  - (ii) take moe_down's order and check the KL (token by token, both modes, the 0.015 limit).

  The design takes (ii) first, since it is simpler. If the KL is not at the noise floor (~1e-5), it goes to (i). Two
  launches less a layer.
- **2c, `comb`: launch 9 into moe_down's epilogue, by the last tile to finish each row group. Dropped (2026-12-11):**
  built on `feat/moe-comb`, not merged; why is in [before-after.md](before-after.md). The design was: this is `fcomb`'s
  pattern (`ops_attn.cl`), with its memory-model note. Each work-group writes its slot's rows, then a device-scope
  release fence, the sub-group barrier and one count per row group (`E / rows` counters, zeroed when made). The
  work-group that reads NU - 1 (NU with 2b) takes an acquire and computes exactly `moe_combine`'s expression for its
  rows: the NU slots through `inv` in order k = 0..NU-1, then `x0 + (v + sgate * s0)`, written the same way. It then
  sets the count back to 0. Bit for bit if the compiler forms the same operations: checked by the dumps and by
  `kernel_isa` (fma or not on `sgate * s0 + v`). If they differ, the expression is written with explicit `fma` or
  none, matching `moe_combine`'s ISA. One launch less a layer.
- **2d, the waves: rows per sub-group chosen by the GPU's thread count.** gate / up launches NU x F x 2 / `gu_rows`
  rows' worth of sub-groups (Qwen4: 8 x 512 = 4,096 row pairs); a B60 has 1,280 hardware threads (20 Xe cores x 8
  EUs x 8). A grid of 1.6 waves leaves 40 % of the second wave idle. The rule: the `gu_rows` / `gu_rl` / `dn_rows` /
  `dn_rl` form (all bit for bit with each other, `ARC_MOE_GR_*` / `ARC_MOE_RL_*`) whose sub-group count is closest
  above a whole number of waves, among the forms the kind's rows allow. The thread count comes from Level Zero
  (`numEUsPerSubslice x numSubslicesPerSlice x numSlices x numThreadsPerEU`), as the planner's input. Measured by
  the sweep against today's per-kind rows; it becomes a kind's default only where it wins.
- **2e (accuracy, separate): the router as Q8 rows**, opt-in, with the KL checked in both modes before any default.
  It is not in the launch count; it is the f32 router's bytes (0.53 ms on the B60).

After 2a and 2b, a one-token layer runs 6 launches (router_sh, router, route, gate / up, down, `moe_combine`) instead of
9: 120 fewer a Qwen4 token (820 on the laptop before 2a). The plan's ~2 ms a token on the B60 needs 2d as well: the
five small launches are 0.73 ms, and the rest is gate / up and down at 33 % / 26 % of the bandwidth.

### Where it goes

- The plan keys: `ARC_MOE_PLAN=qin=1,shd=1` parsed in `zero/gemm` like `ARC_ATTN_PLAN` (left-out values
  noted), defaults per kind in `kind_defaults.h` (a `KindMoe` part of the entry), read by `plan_experts`
  (`zero/gemm/strategies/expert.h`), printed in its `ARC_GEMM_PLAN` line. 2d's choice in the same plan, with
  `ARC_MOE_GR_*` / `ARC_MOE_RL_*` still overriding it. A new switch: `gen-switch-list` and the registry.
- The kernels: `decode_moe.cl` `moe_down_q` under `-DDN_QIN` (2a's `Q2F` form), `-DDN_SH` (2b).
  Each `#error`s on what it does not support.
- `tests/test_moe_plan.cpp`: the keys, the defaults per kind, the left-out values, 2d's choice on the B60's,
  the laptop's and an A770's thread counts.

### The sweep's part: `gpu_sweep -MoeDec` / `--moe-dec`

The same shape as `-AttnDec`:
- candidates are the forms off the kind's default: `qin`, `shd`, the two together, and 2d's form;
- each is run A B B A as tg128 after 512 and 4K prompts, with `--prof-gen`;
- the table gives tok/s, the MoE kernels' ms (gate / up, down, and the small launches it removes), the launches a
  token, and the logits at 4K: "same" for 2a / 2d, the KL for 2b;
- `-Quick` keeps 512 only.

The run sets `ARC_XCPU=0`, so the split's lists don't vary the logits (the facts below). The same owners run it with
`-AttnDec` in one command: `-Phases A -AttnDec -MoeDec`.

### Order and checks

1. 2a (bit for bit; 2c after it was built and dropped), with the laptop's dump and spill checks (mtl, bmg-g21 / -g31 with
   ocloc 26.40, dg2), a before-after row and the launch budget.
2. 2d with its test cases.
3. 2b with the KL check.
4. The sweep part with 2a, so owners can run it from the first build.

## Facts for the measurements

- **With `ARC_XCPU` on (the default on B-series cards when a MoE model streams its experts), the logits depend on the
  expert cache's state.** The CPU computes the experts the GPU's cache misses, in sums of other blocks and order than
  the GPU's: KL-checked, not bit for bit, by design (`zero/cpu/engine_xcpu.h`). Which experts miss depends on what the
  cache holds, so the same command can hash differently from run to run. catduckgnaf's Pro B50 (#124, Qwen4): of 7
  reruns of one setting, the first after other work differed; with `ARC_XCPU=0` all 7 were the same. A bit-for-bit
  check on such a model runs with `ARC_XCPU=0`; `bench/gpu_sweep` does so for its logits checks since 2026-12-10.

## Dropped or set aside

- **Step 3b, precise mode's mixers requantized to Q8_0 (`ARC_HC_Q8REQ=1`, built, not merged): parked.**
  - The setting changes nothing on the laptop's HC models: the Qwen4 35B UD-IQ4_XS mixers are already exact Q8
    (82 Q8_0, 80 Q8 with Q6_K's scales), and Flash Next's are BF16. The 160 f32 mixers are in the GSQ-RCO file.
  - So the measurement is a **proxy, not the GSQ answer**: on the UD file, the 80 Q6_K up projections requantized to
    Q8_0 per 32 (half the mixers; the down projections stayed exact), precise mode, 480 positions against the f32
    reference. KL mean (max), the same top token without near-ties:

    | Text | Prompt, as now | Prompt, requantized | Token by token, as now | Token by token, requantized |
    |---|---|---|---|---|
    | Prose | 0.00350 (0.191), 99.8 % | 0.01526 (0.492), 96.8 % | 0.00367 (0.129), 99.1 % | 0.01578 (0.540), 96.3 % |
    | USAGE.md | 0.00560 (0.130), 97.8 % | 0.01124 (0.311), 97.6 % | 0.00293 (0.091), 98.1 % | 0.01139 (0.300), 97.6 % |
    | Code | 0.00524 (0.455), 98.9 % | 0.02186 (1.251), 96.0 % | 0.00458 (0.127), 98.9 % | 0.02263 (1.298), 95.1 % |

  - Half the mixers, requantized, take precise mode from 0.003-0.006 to 0.011-0.023 and 95-97 % of the same top
    token: over 0.015 on prose and code. The residual stream goes through the mixers in every layer. The GSQ file
    would requantize all 160 of them, so expect worse, about fast mode's accuracy (0.0185 / 0.0189 on the 12-08
    sets), and fast mode already has the Q8_0 mixers and its other savings.

- **ARC_HC_UPQ=0 as the B-series default (3a): dropped.** Andr010's A B B A showed it as a wash on the wall clock:
  plain steps 18.19 / 18.31 ms fused against 18.49 / 17.92 separate.
- **The fused hc_up1 (-DHC_UPQ) at 54 % of bandwidth against the separate form's 68 %: not a gap.** The ~7.7 us a
  launch it adds are fences and barriers, not bytes (docs/lessons-intel-arc-igpu.md, Measurement). The profile
  serializes the kernels, so it shows that cost, but it hides the launch the separate form adds; plain steps show
  both.
- **An idea, not built: -DHC_UPQ_SGA.** Each sub-group would count itself in (256 a superblock) after its own release
  fence, instead of the work-group barriers. The last sub-group to arrive would quantize the superblock's rows. Bit
  for bit; it would need a B60 A B B A to show a gain.
