# DeepSeek-V4.1 DSpark 作業リストと作業ログ

- 日付: 2027-01-01
- 対象: `C:\work\inferzero-manoerken` の DeepSeek-V4.1-Flash DSpark
- 参照仕様: `C:\work\basalt\src\models\deepseek41\dspark*.{cpp,hpp,cu}`、`C:\work\mgpu-bench\inferzero-dspark-speedup-work-2026-12-31.md`
- 状態: 作業ブランチ `dsv41f_mmproj`（Phase 0〜7 の一部はコミット済み、最新コミット `985ebe26`。プッシュは指示があるまで行わない）

## 1. 目的と前提

DeepSeek-V4.1 DSpark を Basalt の DSpark と同等の処理内容・最適化に近づけ、4GPU でも正しく速く動かす。

前提・制約:

- 回答・文書は日本語。数式は LaTeX 品質。
- Basalt の既存コードは変更しない（参照・移植のみ、MIT ライセンス表記を残す）。
- 1GPU 実装を壊さず、4GPU 実行を維持する。
- 最適化は処理内容を変えずに時間を減らせるものを選び、1 つずつ計測・検証する。
- 一時ファイル・デバッグ出力をリポジトリに残さない。
- GPU テストは `bench\gpu_guard.ps1` 経由。4GPU 検証は `-TimeoutS 1800` 程度を使う。
- 既存 DSpark コミット `d5a5f960` は無関係・未変更として扱う。

## 2. 現状サマリ（Basalt との比較）

| 項目 | Basalt DSpark | 現状の inferzero 4GPU DSpark | 判定 |
|---|---|---|---|
| 5-row block | `kT=5` 固定、出力行のみ制限 | 5 行固定、`n_out` のみ制限 | 同等 |
|  kept experts | 32/128 per stage、ranking/profile、router を kept 数で実行 | 32/128 per stage、profile 対応、bias 順 fallback、router を kept 数で実行 | 概ね同等（fallback 順序に細差） |
| GPU head | fused Markov/confidence/argmax、draft IDs と confidences のみ host へ | Markov gather/conf/w2/argmax を GPU 化済み。head 出力は pinned staging へ非同期 read し draft ごとに `clFinish` 1 回（Phase 7）。4GPU では draft は owner で完結し、draft ID は verify 入力として配布（draft ごとの broadcast なし） | 部分同等 |
| DraftPolicy | window/chance/round cost/no-draft、suffix/lookup 選択あり | window/chance/round cost/no-draft を移植。suffix は該当経路なしで省略 | 概ね同等 |
| mask/anchor | mask 事前配置、device で block 入力生成 | mask は初回 upload + 毎 draft GPU 復元、anchor は GPU 複製、RoPE 周波数は static 初期化、staging 書き込みは非同期化 | 概ね同等 |
| 4GPU drafter 配置 | 単一 GPU の drafter | owner GPU 0 に単一配置し、draft は owner で完結。draft ID は verify 入力として全 shard に配布（draft ごとの broadcast/barrier なし） | 概ね同等 |
| 最終 stage live-row skip | `dlive` で head が読まない行を除外 | 最終 stage は `n_out` 行のみ FFN/MoE 実行 | 同等 |
| graph / async / batch | CUDA Graph、PDL、`draft_begin`/`draft_end`、`draft_batch` | pinned staging の非同期 read/write + `clFinish` 1 回。draft は owner 上で完結し、draft ID は verify 入力として全 shard に配布（draft ごとの broadcast/barrier なし）。`--slots > 1` は per-slot 状態分離で動作（time-sliced）。真の batched multi-slot forward/verify と command list 化は未実装 | 部分同等 |
| sampled drafting | stochastic draw + lossless verification | owner GPU の stochastic draft head（top-k ≤ 64 の `q_ids` / `q_p`、splitmix64 draw） + host `Sampler::verify_draft` の lossless rejection sampling。既定有効、`ARC_DSD_STOCHASTIC=0` で旧休止、GPU head 必須（`ARC_DSD_GPU_HEAD=0` は休止） | 概ね同等（提案分布は top-k 64、検証は host） |
| カーネル・重み形式 | MXFP4 grouped CUDA kernels | Q8_0 化した汎用 Intel/OpenCL GEMV / MoE 経路 | 実装差（ハードウェア差） |

**結論**: アルゴリズム面の主要最適化は Basalt 相当に近づき、4GPU でも 1GPU と一致する出力まで検証済み。sampled request の stochastic drafting と lossless rejection sampling も実装・検証済み（Phase 6）。Phase 7 で DS41/DSpark の per-slot 状態分離、`--slots > 1` 対応、pinned staging による非同期 head read/write（`clFinish` 1 回/draft）、および owner draft ID の verify 入力への統合（`dsd_broadcast` 廃止）を追加し、tiny の slots 検査と実モデルの回帰・長 prompt 計測でも退行は見られない。ただし真の batched multi-slot forward/verify は未対応で優先度を下げ（当面 time-sliced 維持）、TP 合算の同期削減も未対応。command list 化も未対応（上流の `ARC_BATCH`/`ARC_REPLAY` が Pro B60 で効果なし〜悪化し replay が撤回済みのため低優先度）。

## 2.5 これから行う作業（実行順チェックリスト）

- [x] Phase 0: 最新ビルドで 4GPU DSpark の基準を再取得する（runz の multi-GPU DSpark が実際に draft しているかも確認する）
- [x] Phase 1: 4GPU drafter を rank 0 の単一 owner に移し、owner に full vocabulary head を持たせ、draft IDs を 1 回 broadcast する
- [x] Phase 2: GPU Markov/confidence/argmax を融合し、draft 行ごとの host blocking read と TP barrier を除去する
- [x] Phase 3: 最終 stage の live-row skip、anchor 行の GPU 生成、RoPE/staging の非同期化、command list バッチを入れる（live-row skip、anchor GPU 生成、staging 非同期化は実装済み。command list は上流撤回経緯を踏まえ未実装・低優先度）
- [x] Phase 4: target expert cache と drafter の VRAM 会計を分離し、cache hit / tok/s を確認する
- [x] Phase 5: 同一ビルドで fixed/adaptive policy の A/B を取り、window 別統計と no-draft を確認する
- [x] Phase 6: sampled request の stochastic drafting と lossless rejection sampling を実装する（owner GPU head、proposal は top-k ≤ 64、host 検証、`ARC_DSD_STOCHASTIC=0` で旧休止）
- [ ] Phase 7: 非同期 draft、batched multi-slot draft、command list 化を検討・実装する — 一部完了（Step A の DS41/DSpark per-slot 分離と `--slots > 1` 対応、pinned staging + `clFinish` 1 回/draft の host 同期削減、draft ID broadcast 廃止と verify 入力への配布統合を実装・検証済み。**multi-slot 関連（真の batched multi-slot forward/verify、複数 session スループット計測、slots > 1 の追加最適化）は優先度を下げ、当面 time-sliced のまま維持**。command list 化も上流撤回経緯から低優先度）
- [ ] Phase 8: 1GPU/2GPU/4GPU、tiny/real、snapshot、cache、`ARC_TP_SH_SPLIT`、`ARC_DSD_GPU_HEAD=0` を最終回帰し、docs を更新する（Phase 7 変更後の tiny slots/server/snapshot、real greedy 6 ケース、real snapshot、長 prompt 計測は実施済み。multi-slot は time-sliced の現状を回帰対象とし、Phase 7 の優先残作業が完了したら最終確認する）

## 3. 完了済み作業ログ

### WP0: 計測・プロファイル

- `ARC_LOAD_PROF=1` でロード段階別（`plan/setup/weights/buffers/tail`、head、DeepSeek layers、DSpark、upload の map/transform/unmap、requant）を出力可能にした。
- real keep32 の旧実装で load 73.1 s の内訳を確認:
  - CPU requant: 7.13 GB / 43.3 s
  - upload map 3.4 s + CPU transform 1.1 s + unmap 5.2 s
  - head 3.5 s、DeepSeek layers 56.3 s、DSpark 6.7 s
- ボトルネックは CPU の float/MXFP8 → Q8_0 変換と特定した。
- `zero/host_prof.h`、`ARC_BASALT_PROF` 共通ホスト計測、`zrt::drain_all()` を追加。

### WP1: kept experts（Drafter 小型化の一部）

- 各 stage で選択 expert を昇順に kept し、router 行と bias も kept 分だけロード、router を kept 数で実行するよう変更。
- 既定 keep=32。`ARC_DSD_KEEP=N` で 1..128 に変更可能。
- ランキングは `ARC_DSD_RANKING`。未指定時は router bias 降順。Basalt expert profile のヘッダ形式を読む。
- tiny では `min(32, n_expert)` にクランプ。
- **未完了**: 4GPU で drafter を単一 GPU に置く/複製を減らす作業、VRAM 会計。
- 1GPU keep=32 計測（旧データ）:
  - GPU buffers 11.33 GiB、load 70372 ms、12 tokens 8807.5 ms = 1.36 tok/s、drafting 1046.0 ms、verify 7757.0 ms
  - keep=128 ベースライン: GPU buffers 16.38 GiB、load 83095 ms、12 tokens 15654.7 ms = 0.77 tok/s
  - greedy 出力は keep=128 と同一。

### WP2: GPU head

- 既定 GPU head。`ARC_DSD_GPU_HEAD=0` で旧 host チェーン。
- `dsd_markov_gather` / `dsd_argmax_bias` を追加し、Markov 行・confidence・argmax を GPU 側で処理。
- drafting 1046 → 864 ms、greedy 出力同一。
- **未完了**: fused Markov step、行ごとの host blocking read 除去、4GPU の draft ごとの `mtp_global_argmax` 除去。

### WP3: DraftPolicy

- Basalt の `DraftPolicy` を移植した `DsdDraftPolicy` を既定有効化。
  - `ARC_DSD_POLICY=0` で固定 5 draft
  - `ARC_DSD_POLICY_TIMED`、`ARC_DSD_POLICY_MARGIN` あり
- `observe_round` の二重計測を除去。
- `draft_next` 閾値は Basalt と同じ `d >= plain_rate`。
- window=1 で drafter を実行した round もドラフト統計へ計上。
- 計測（適応版は WP6 前、固定版は WP6 後のため厳密な同一ビルド A/B ではない）:
  - code 32 tok 固定 34717.4 ms（0.92 tok/s、17 drafts/5 accepted、26 passes）→ 適応 27080.3 ms（1.18 tok/s、1/1、30 passes）、約 22% 高速
  - structured 12 tok 固定 9601.9 ms（1.25 tok/s、3/2、9 passes）→ 適応 8818.5 ms（1.36 tok/s、1/1、10 passes）、約 8% 高速
  - prose 20 tok 固定 12819.7 ms（1.56 tok/s）→ 適応 11025.9 ms（1.81 tok/s、0 drafts）、約 14% 高速
  - greedy 出力は一致。
- **未完了**: 同一ビルドでの code/structured/chat/prose n=32 A/B 取り直し、window 別統計の記録。

### WP4: `.basalt` GPU expert cache

- `.basalt` routed expert の per-GPU LRU GPU cache を実装。
- STQ カーネルの 32-bit offset 対策として、2 GiB 未満の `cl_mem` チャンクに分割。
- 既定は opt-in（`ARC_BASALT_CACHE_GB=N` / `=auto`）。
- ヒット経路の logits 不一致を修正:
  - `DsdScope` 実行中のみ `hp.basalt=false`
  - キャッシュキー/総スロット数を `basalt_.n_expert` 基準に修正
- 1GPU prose 5-token prompt、`--n 8` で logits SHA-256 がキャッシュなしと完全一致:
  - `DBE4F75A68BED4F6AC4ECD5F1D9115FD09ADC645AAAFB303A0D735E4886FC7F4`
- greedy 出力も一致: `11111 603 671 4787 13769 46012 54994 1060`
- 計測（単回）:
  - キャッシュなし: 10358.9 ms（0.77 tok/s）
  - `=auto`: 5585.4 ms（1.43 tok/s）、10.66 GiB / 1014 slots / 60.1% hit

### WP5: sampled request の DSpark 休止

- sampled request で DeepSeek DSpark (`dsd_`) と Inkling DSpark (`dsp_`) の tap 収集・commit・draft をランタイム休止し、終了時に RAII で復元。
- `zero/engine_dspark_ds41.h` に `dsd_runtime_enabled()` / `dsd_set_runtime()`、`zero/engine_dspark.h` に `dsp_runtime_enabled()` / `dsp_set_runtime()` を追加。
- `zero/engine_ds41.h` の `ds_lm_on()` は休止中なら layer-major prompt を許可。
- `tools/server_chat.h` で sampled 判定を prompt 前に移動し、RAII `DsdOff` で休止・復元。
- `serverz` を再ビルド済み。
- **実機検証（2027-01-01、Pro B60 x4、High performance、`ARC_BASALT_CACHE_GB=auto`、`--ctx 512`）**:
  - 実 `.basalt` モデル + DSpark drafter:
    - 固定 policy (`ARC_DSD_POLICY=0`): temperature 0 → `draft_n=9 draft_n_accepted=6`（ログ `MTP 6/9 drafts accepted`）、temperature 0.7 + `top_k=1` → draft 統計なし、メッセージ（content と reasoning_content）一致で `greedy_equal=True`。temperature 0.7 + `top_k=40` → draft なし、応答 `Paris`。再度 temperature 0 → `draft_n=9 draft_n_accepted=6` が復元し同一メッセージ（RAII 復元確認）。休止ログ `DSpark drafts for greedy requests (temperature 0) only...` は 1 回だけ出力。
    - 既定 adaptive policy: temperature 0 → `draft_n=8 draft_n_accepted=5`、temperature 0.7 + `top_k=1` は draft なしでメッセージ一致、`top_k=40` は `Paris`。2 回目の temperature 0 は adaptive policy が draft を控え `draft_n=none`（メッセージは同一）。RAII 復元は固定 policy で確認済み。
    - 注: `serverz` の `-m` は拡張子 `.gguf` のみ受け付けるため、実 `.basalt` は一時 `.gguf` ハードリンク経由で起動し、テスト後に削除した。
  - tiny DSpark（GGUF、`ARC_DSD_TINY=1`、4GPU）:
    - 固定 policy: temperature 0 → `draft_n=10`、`temperature 0.7 + top_k=1` → draft なし・content 一致、`top_k=40` → draft なし、再度 temperature 0 → `draft_n=10` 復元・一致。
    - adaptive policy: temperature 0 → `draft_n=6`、sampled で draft なし・一致（2 回目の temperature 0 は adaptive が draft を控えた）。
- **未実装**: Basalt 相当の stochastic drafting / lossless rejection verification（現状は sampled で休止する方針）。

### WP6: mask/anchor 再利用

- mask-token embedding 行を初回のみアップロードし、以後は anchor 行のみ更新。
- **修正（2027-01-01）**: drafter block の `ds_expand` が `dsd_x_` の全 B=5 行を in-place で書き換えるため、1 回の draft 後に mask 行（rows 1..4）が壊れていた。mask 行を不変の GPU バッファ `dsd_x_mask_g_` に初回のみアップロードし、毎 draft に新カーネル `dsd_fill_mask` で GPU 上で復元するよう修正（ホスト upload は引き続き初回のみ、anchor は従来どおり `dsd_fill_anchor`）。詳細と計測は「2027-01-01: WP6 mask 行再利用の修正」を参照。
- RoPE 表とホスト staging vector を再利用。
- **未完了**: anchor 行の GPU 内生成、RoPE の非同期化、command list 化、別 stream オーバーラップ。

### DSpark block truncation バグ修正

- DSpark block は Basalt の `kT=5` と同様に常に full block（5 行）を実行し、出力行数だけ `n_out` で制限するよう修正。
- 旧実装の block truncation バグを修正。
- real 1GPU keep32 + cache auto + 固定 policy n=8 で greedy が既存ベースラインと一致（`dsd_blockfix_fixed.log`）。
- == 未完了 ==: 最終 stage の live-row skip は未実装（body は 5 行すべて実行）。

### DeepSeek-V4.1 tiny DSpark 検証モデル

- `tools/make_tiny_deepseek41 --dspark DRAFT.gguf` で tiny drafter を生成可能にした。
  - tiny drafter: 78 tensors / 36 keys、約 17.9 MB
  - tiny target: 約 68.9 MB
  - `--real` と `--dspark` は併用不可
  - `make_tiny_deepseek41.cpp` の変数名 `D` 衝突を修正
- `zero/engine_dspark_ds41.h` に `ARC_DSD_TINY=1` の形状検証 branch、可変 `dsd_F_`、keep clamp、DSpark scope の FFN 幅可変化を追加。実モデル既定の厳密形状チェックは維持。
- tiny 1GPU DSpark 検証成功:
  - load 約 1.1–1.3 s
  - adaptive policy + `--mtp-min-p 0` で greedy `503 253 43 71 97 510 78 202`（DSpark なし 1GPU と一致）
  - MTP 10 drafts / 0 accepted、drafting 25.7 ms
- tiny 4GPU DSpark でも同じ greedy 出力、完走（同時実行のため速度値は参考値）。
- tiny 4GPU DSpark なしでは top-10 にわずかな数値差があったが greedy は一致。非 `.basalt` の tiny DeepSeek TP 経路は概ね正常と確認。

### 起動ロード改善: requant fusion

- `src/quants.h` の `requant_rows_q8_0` を fusion 最適化。
  - `GGML_MXFP8` / `GGML_MXFP8_BASALT` / `BF16` / `F16` / `F32` を 32-value output block ごとに decode + quantize し、float intermediate を除去。
  - その他 type は旧経路維持。
- `tests/test_requant.cpp` を追加・ビルド。
  - 5 type（F32/F16/BF16/MXFP8/MXFP8_BASALT）で旧 dequant+quantize と byte-for-byte 一致（5 cases, 0 differ）。
- real 1GPU keep32 の fusion 後計測:
  - load 50.66 s（旧 73.14 s、約 30.6% 減）
  - requant 7.13 GB / 23.6 s
  - upload map 3.27 s + transform 1.07 s + unmap 5.15 s
  - head 1.42 s、DeepSeek layers 36.45 s、DSpark 6.79 s、setup 1.24 s、tail 4.62 s
  - top-10 と greedy は既存ベースライン一致
- fusion + block fix 後 real adaptive policy n=8（keep32、cache auto）:
  - load 51921 ms
  - generation 6397.5 ms（1.25 tok/s）
  - cache 69.6% hit
  - greedy `11111 603 671 4787 13769 46012 54994 1060` 一致
  - MTP 3 drafts / 0 accepted、drafting 114.9 ms、verify 6253.4 ms

### `.basalt` TP 誤出力バグの原因特定・修正

- 実モデル 4GPU で修正前は:
  - GPU buffers 10.77 GiB per GPU、load 77354 ms
  - `pp5 639.3 ms`
  - top-10 `11111(0.9988) ...`
  - greedy `11111 16 1`、テキスト破損
  - DSpark なしでも同じ誤出力 → DSpark ではなく target TP 経路が原因
- `ARC_DSD_TPDBG` の一時的な層別チェックサム比較で原因を特定:
  - T=5 layer 0 の入力 `hin=d7fa1d65bec0c7dd` と shared expert 出力 `mout=c5c6fdb7b274127c` は 1GPU と一致
  - 1GPU の `hout=643f5c2490554931` に対し 4GPU は `hout=d5351e83b288b4ab`
  - 最初の差分は `basalt_layer_moe` の routed+shared combine 出力
- 原因: `.basalt` TP の `tp_moe_combine` が rank ごとの partial sum を rank 順に加算し、1GPU の `moe_combine` の選択 expert を choice 順に加算する演算順と一致しなかった。浮動小数点加算順の差が indexer の top-k 選択や router 選択を変え、層を進むほど増幅されていた。
- 修正:
  - `zero/kernels/tp.cl` に `tp_moe_combine_exact` を追加。
  - 各 shard が担当 expert の weighted 出力行を choice index ごとに host memory へ集め、全 shard が choice 順に和を取って shared expert を加算。
  - `ARC_TP_SH_SPLIT=1` 時のみ旧 `tp_moe_combine` にフォールバック。
  - `tp_moe_combine_exact` は `c.reduces` / `c.wait_ms` を計上。
  - `inv_host` 取得、host buffer 容量に応じた token block 分割、block 前後の sync + barrier を実装。
- 検証:
  - 修正後 4GPU T=5 layer 0 で `hin=d7fa1d65bec0c7dd`、`hout=643f5c2490554931`、`mout=c5c6fdb7b274127c` が 1GPU と一致。
  - T=5 と T=1 の全 40 層で `hco_` / `msh_` の 80 ペアが 1GPU と一致（mismatches 0）。
  - 修正後実モデル 4GPU の prose 5-token prompt、`--n 8`:
    - load 41458 ms、GPU buffers 8.41 GiB per GPU、`pp5 566.7 ms (8.8 tok/s)`
    - top-10 `11111(0.7474) 29660(0.0245) 4588(0.0233) ...` が 1GPU と一致
    - greedy `11111 603 671 4787 13769 46012 54994 1060` 一致
    - 8 tokens 4092.7 ms（1.95 tok/s）、`tg8 median 479.7 ms`
  - 2GPU 修正後: load 43695 ms、8.58 GiB per GPU、`pp5 814.1 ms`、8 tokens 4347.2 ms（1.84 tok/s）、top-10/greedy 一致。
  - 最終ビルド 4GPU plain: load 41900 ms、`pp5 565.8 ms (8.8 tok/s)`、8 tokens 3658.8 ms（2.19 tok/s）、sums 40/token / 216.73 ms waiting。
  - 最終ビルド 4GPU + DSpark: load 48672 ms、GPU buffers 10.77 GiB per GPU、`pp5 564.6 ms (8.9 tok/s)`、8 tokens 3584.8 ms（2.23 tok/s）、sums 40/token / 212.32 ms waiting、top-10/greedy 一致。
  - DSpark load line: `3 layers, taps 37,38,39, 5 drafts, window 128, 32320 vocabulary rows a GPU, 32 of 128 experts a stage (bias order), 2.18 GiB weights, GPU head, adaptive policy`（4 GPU それぞれに表示）。
  - tiny generic `--real` 4GPU 回帰も確認。
- 一時デバッグ `ARC_DSD_TPDBG` / `basalt-dbg` は `zero/engine_basalt.h` から削除済み。最終ビルド後に `runz` / `serverz` 再ビルド成功。
- ドキュメント更新: `docs/before-after.md`、`CHANGELOG.md`、`docs/multi-gpu.md`。

### その他の確認

- generic tiny `--real` 検証モデル `C:\Users\a\AppData\Local\Temp\opencode\dsd_tiny_real\target_real.gguf`（NE=384/NU=6/E=5120/H=64/vocab=2048、4 layers）は 1GPU/4GPU でほぼ一致し、TP 共通機構は正常と確認。
- 実モデル 1GPU 基準（prose 5-token prompt、keep32、cache auto 等）:
  - top-10 `11111(0.7474) 29660(0.0245) 4588(0.0233) 223(0.0168) 1204(0.0154) 4228(0.0129) 455(0.0099) 21560(0.0093) 111661(0.0088) 61130(0.0085)`
  - greedy `11111 603 671 4787 13769 46012 54994 1060`
  - text ` Paris.\nThe quick brown fox jumps over the lazy dog.`
- 実モデル 4GPU 修正後（`--tokens 5,10,20,30,40 --n 1`、ベンチ込み）:
  - top-10 `19(0.1450) 20(0.0871) 11(0.0822) 21(0.0602) 5(0.0489) 30(0.0190) 33(0.0171) 13(0.0145) 5796(0.0144) 16836(0.0143)`
  - greedy `19` が 1GPU と一致。

## 4. 残作業リスト（優先順）

### Phase 0: 基準固定と詳細計測

- 実モデル 4GPU で `--dspark` あり/なし、keep=32/128、fixed/adaptive のベースラインを取得。
- tiny 4GPU DSpark も基準化。
- 以下を段階別に記録:
  - draft body（layer ごとの attention / MoE / head）
  - GPU head の host sync 回数・待ち時間
  - `mtp_global_argmax` の回数と待ち時間
  - verify の window 別時間、accepted 数
  - drafter の VRAM、target expert cache hit/miss
- WP3 の fixed/adaptive A/B と WP6 の mask/anchor 再利用の単独 A/B を同一ビルドで取り直す。
- 完了条件: 「drafter が何 GiB 複製され、1 draft あたり何回同期しているか」を数値で説明できる。

### Phase 1: 4GPU drafter を単一 GPU 所有者に移す（WP1 残・最優先）

目的: 現在は drafter が全 GPU に複製され、各 GPU が同じ 3-layer body を実行しているため、VRAM と計算量が 4 倍になっている。

作業:
1. owner rank を決める（既定 rank 0、または target expert cache 確保後の空き VRAM 最大 GPU）。`ARC_DSD_GPU_OWNER` 等で固定可能にする。
2. owner だけが drafter の重み・ring・scratch・tap・commit・draft を実行する。非 owner は drafter 重みをロードせず、tap/commit/draft body を実行しない。
3. owner に DSpark 用の full vocabulary head を持たせる。
   - full `lm_head`、full `markov_w2`、`markov_w1` を owner のみに配置。
   - draft ごとの `mtp_global_argmax` をなくし、owner GPU 内で Markov 連鎖と argmax を完結させる。
   - owner の target head slice を full head の部分ビューにできるなら重複ロードを避ける。
   - VRAM が厳しい場合の代替: owner は body のみ実行し、hidden 行を各 shard に配って split head で計算し、draft ごとに local max だけ reduce する（per-draft collective は残る）。
4. draft token IDs と confidences を owner から全 shard に 1 回だけ broadcast する。各 shard が同じ drafts で `verify()` に入ることを保証する。
5. snapshot / save_state / load_state の ring 状態を owner 所有に合わせる。非 owner の ring が空でも保存・復元が壊れないようにする。
6. VRAM 会計を更新する。
   - drafter 重み・scratch・head を owner の load line に明記。
   - non-owner の空き VRAM を target expert cache に使えるようにする。
   - `--ctx auto` / memory plan に drafter を target とは別枠で反映。

完了条件:
- drafter の重みが 4 GPU で 4 重複しなくなる（実モデルで 2.18 GiB/GPU → owner のみ）。
- 4GPU / 2GPU / 1GPU で greedy 出力が一致。
- `ARC_TP_SH_SPLIT=1`、tiny DSpark、snapshot 復元でも退行しない。
- 非 owner の free VRAM が増え、target expert cache hit rate が悪化しない。

### Phase 2: Markov / confidence / argmax の GPU 融合と host 同期除去（WP2 残）

作業:
- Basalt の fused Markov head 相当を OpenCL で実装する。
  1. `markov_w1` の該当 token 行を GPU 上で gather/stage。
  2. hidden と markov 行から confidence を GPU で計算。
  3. `markov_w2` の BF16 dot に base logits を足し、bias ベクトルを書かず直接 argmax する。
     - 同値時は小さい token id を選ぶなど、Basalt / 既存実装と同じ tie-break にする。
  4. draft 行間の Markov 連鎖を device 上の token buffer でつなぎ、行ごとの host blocking read をなくす。
     - 複数カーネルを同一 queue に連続投入し、各カーネルが device 上の前 token を読む方式でもよい。
     - 可能なら n_out 行をまとめる persistent kernel / 少カーネル構成にする。
  5. draft IDs と confidences だけを 1 回コピーする。
  6. `mtp_min_p` と policy による切り詰めは、結果コピー後に host で行うか device 側で行う。
- 既存 host チェーン（`ARC_DSD_GPU_HEAD=0`）と draft IDs / confidences を決定的テストで一致させる。
- owner full head 構成では `mtp_global_argmax` を draft ごとに呼ばない。

完了条件:
- draft block あたりの host sync が「draft 行ごと」から「結果コピー 1 回」に減る。
- full-vocabulary logits / bias の host read がない。
- 4GPU でも draft ごとの TP barrier がない。
- greedy 出力と draft IDs が既存ベースラインと一致。

### Phase 3: Draft block 本体の無駄削減（WP1 / WP6 の残り）

作業:
1. 最終 stage の live-row skip
   - Basalt の `dlive` と同様に、head が読む行数 `n_out` を最終 stage の routed expert に伝える。
   - `row >= n_out` の expert pair を grouping / gate-up / down から除外する。
2. anchor 行の GPU 内生成
   - GPU 上の token embedding から anchor 行を gather し、device カーネルで HC 4 ストリームへ複製する。
   - mask 行は既存の初回アップロードを維持。
3. RoPE 表 / staging の非同期化
   - draft ごとに CPU で RoPE 表を計算して blocking upload している部分を、GPU 計算または pinned staging の非同期転送にする。
4. 共有 expert の融合
   - drafter の shared expert gate/up が汎用経路で分離されている場合、既存の fused gate/up 経路を使えるか確認し、可能なら適用する。
5. command list バッチ
   - drafter body/head の小カーネル列を command list / `ARC_BATCH` でまとめ、起動オーバーヘッドを下げる。

完了条件:
- draft IDs は固定 policy で従来と一致。
- draft block 時間が短縮され、host sync が増えない。
- tiny / real の 1GPU・4GPU で退行なし。

### Phase 4: Target expert cache と VRAM の保護・検証（WP4）

作業:
- DSpark あり/なし、keep=32/64/96/128、owner 配置あり/なしで target expert cache の hit/miss を計測。
- `.basalt` の `ARC_BASALT_CACHE_GB=auto` 使用時に、drafter が target expert を追い出していないか確認。
- drafter、target expert cache、scratch、RAM tier を別々に load line に表示。
- owner 以外の GPU で解放された VRAM を target cache に割り当てる。
- `--ctx auto` の見積もりに drafter を target とは別枠で反映。

完了条件:
- DSpark 有効化で target cache hit rate が materially 低下しない。
- 4GPU の end-to-end tok/s が plain より改善、または少なくとも退行しない。
- VRAM レポートが実際の `GPU buffers` と一致する。

### Phase 5: Adaptive DraftPolicy の正式 A/B と調整（WP3 の残り）

作業:
- 同一ビルドで fixed 5 draft vs adaptive policy を code / structured / chat / prose、n=32 で A/B。
- window サイズ別の acceptance、round time、draft 実行回数、no-draft 回数を記録。
- 低 acceptance / random drafter で自動的に no-draft になることを確認。
- margin、timed/untimed、no-draft 閾値（Basalt 相当の約 5%）を調整。
- fused GPU head の confidence をそのまま policy に渡し、policy 用の追加 host pass をしない。

完了条件:
- code / structured で固定より改善。
- prose で materially な退行がない。
- `ARC_DSD_POLICY=0` で固定 policy に戻せる。
- 4GPU と 1GPU で同じ policy 判断になる（owner の confidences を broadcast）。

### Phase 6: Sampled request の Basalt 同等化（WP5 の残り・必要なら実施）

（2027-01-01 実装済み: 下記の「2027-01-01: Phase 6 stochastic drafting と lossless 検証」参照。）

現在は sampled request で DSpark を休止する設計で、オーバーヘッドはなくなっているが、Basalt の stochastic drafting とは処理内容が異なる。

作業:
- GPU 上で stochastic draft head を実装:
  - temperature / top-k / top-p / min-p に従う draft 分布
  - draft token と確率（`q_ids` / `q_p`）を返す
- DeepSeek-V4.1 の verify 経路に lossless rejection sampling を実装し、sampled request でも draft を使えるようにする。
- あるいは「sampled request は DSpark を使わない」方針を維持するなら、その挙動を明示的に仕様化し、Basalt との差分として残す。
- `ARC_DS_LM` の layer-major prompt 経路で DSpark の tap 収集を可能にするか、prompt と generation を分離計測する。

完了条件:
- sampled request の出力分布が plain sampling と一致（KL / 統計テスト）。
- greedy 出力は不変。
- 実装しない場合は、未対応であることを docs と load line に明記。

優先度: sampled request を速くしたい場合のみ高。greedy 中心なら後回しでよい。

### Phase 7: Basalt の実行機能（非同期・バッチ・多 slot、WP6 残）

作業:
- `draft_begin` / `draft_end` 相当の別 stream / 非同期 draft と host 処理のオーバーラップを検討。
- server の複数 session 向けに batched draft を実装:
  - session ごとの ring を独立管理
  - S slot をまとめた stage pre/post と head batch
  - 現状 `opt.slots > 1` で DeepSeek DSpark を禁止している制約を解除
- Level Zero の command list / event で CUDA Graph 相当の起動オーバーヘッド削減。
- PDL 相当の重なりは OpenCL/Level Zero で直接再現できないため、カーネル融合・command list 化で代替。

完了条件:
- 1 slot の出力は従来と bitwise 一致。
- 複数 session でスループットが向上。
- 単一リクエストで退行がない。

### Phase 8: 最終回帰・ドキュメント

作業:
- 1GPU / 2GPU / 4GPU、keep=32/64/96/128、plain / DSpark、fixed / adaptive、tiny / real、snapshot、`ARC_TP_SH_SPLIT=1`、GPU head on/off を回帰。
- `bench\gpu_guard.ps1 -TimeoutS 1800` で 4GPU を実行。
- 各段階で `docs/before-after.md`、`CHANGELOG.md`、必要なら `docs/multi-gpu.md` に計測と挙動を追記。
- コミット・プッシュは指示があるまでしない。

### クリティカルパス

```text
Phase 0: 計測基準
  ↓
Phase 1: drafter 単一 GPU owner 化 + full head + 1回 broadcast + VRAM 会計
  ↓
Phase 2: GPU Markov/confidence/argmax 融合 + host sync 除去
  ↓
Phase 3: 最終 stage live-row skip + anchor/RoPE GPU 化 + command list 化
  ↓
Phase 4: target cache / VRAM 検証
  ↓
Phase 5: 適応 policy の本番 A/B と調整
  ↓
Phase 6: sampled stochastic drafting（必要なら）
  ↓
Phase 7: 非同期・batched 多 slot 対応（server 並列が必要なら）
  ↓
Phase 8: 最終回帰・ドキュメント
```

## 4.5 追加作業ログ（2027-01-01 セッション）

### Phase 0/1: 4GPU runz の DSpark が実際に draft していなかった問題を修正

- 調査中に、4GPU `runz --dspark` では `TpEngine::comm_.mtp_on` が `mtp_placed()`（nextn block のみ）で決まり、`runz` の分岐も `eo.mtp` だけを見ていたため、DSpark drafter をロードしても speculative loop に入らないケースがあることを確認した。
- 修正:
  - `zero/mgpu/engine_tp.h`: `comm_.mtp_on = e0.mtp_placed() || e0.has_mtp`。
  - `zero/runz.cpp`: 4GPU の speculative loop 条件を `(eo.mtp || tp.shard(0).has_mtp) && tp.mtp_drafting()` に変更。
- これにより 4GPU `runz --dspark` でも実際に draft と verification が実行されるようになった。

### Phase 1: drafter を rank 0 の単一 owner に移した

- `zero/engine_dspark_ds41.h`:
  - `dsd_owner()` を追加。owner は `opt.tp_size <= 1 || opt.tp_rank == 0`。
  - 非 owner は `load_dspark_ds41` で形状検証だけ行い、drafter の重み・ring・scratch・tap バッファをロードしない。
  - `dsd_alloc` / `dsd_reset` / `dsd_snap_save` / `dsd_snap_load` / `dsd_tap_hook` / `dsd_commit_forward` / `dsd_commit_rows` / `dsd_draft_owner` は owner のみ実行。
  - owner は DSpark 用の full vocabulary head (`dsd_head_`) と full `markov_w2` を持つ。1GPU では既存の `lm_head_` を再利用する。
  - owner の draft IDs を `dsd_broadcast` で全 shard に 1 回 broadcast する。`TpComm` に `dsd_n` / `dsd_ids[16]` を追加。（Phase 7 で `dsd_broadcast` を廃止し、verify 入力へ統合した）
  - `dsd_verify_done` は全 shard で target の `ds_spec_rollback` と `pos` 更新を行い、owner だけが ring commit と policy stats を更新するよう修正。
- 確認結果:
  - tiny 4GPU DSpark: greedy `219 311 46 264 441 103 288 370`（plain 4GPU / 1GPU DSpark と一致）。
  - 実モデル 4GPU DSpark + `ARC_BASALT_CACHE_GB=auto`: top-10 / greedy `11111 603 671 4787 13769 46012 54994 1060` が 1GPU と一致。
  - 実モデル 4GPU plain + `auto`: generation 8 tokens 3187.7 ms (2.51 tok/s)、load 43488 ms。
  - 実モデル 4GPU DSpark + `auto`: generation 8 tokens 4281.1 ms (1.87 tok/s)、load 51836 ms、MTP 2 drafts / 0 accepted。
  - GPU 別 `.basalt` cache: owner GPU 0 10.85 GiB / 1032 slots、GPU 1-3 13.92 GiB / 1324 slots。drafter + full head の約 3 GiB が owner に載り、非 owner の cache が増えた。
  - `runz` の load line に GPU 別 `GPU buffers per shard` を差が出る場合だけ表示するよう追加。

### Phase 2: GPU Markov 連鎖を host sync なしで実行

- `zero/kernels/ops_ds41.cl`:
  - `dsd_markov_gather` が device 上の token (`tokp[0]`) を読み、confidence を行ごとの配列へ書くよう変更。
  - `dsd_argmax_bias` が draft 行の id/value を配列へ書き、`tokp[0]` を次行用に更新するよう変更。
- `zero/engine_dspark_ds41.h`:
  - GPU head で n_out 行の Markov 連鎖を device 上で連続実行し、行ごとの `CL_TRUE` read（confidence / id / value）を除去。
  - draft IDs と confidences はブロック終了後に 1 回ずつ read し、その後 host で `mtp_min_p` と policy を適用する。
  - owner は full vocabulary を持つため draft ごとの `mtp_global_argmax` を削除。
- tiny 4GPU / 4GPU real で greedy 出力が一致。

### Phase 3: 最終 stage live-row skip と anchor アップロード削減

- `zero/engine_dspark_ds41.h`:
  - 最終 DSpark stage の FFN/MoE を `n_out` 行だけ実行するよう変更（`live = il == last ? n_out : B`）。dead 行は head が読まないため出力に影響しない。
  - anchor embedding は E floats だけ upload し、新規カーネル `dsd_fill_anchor` が 4 HC ストリームへ複製するよう変更。
- `zero/kernels/ops_ds41.cl`: `dsd_fill_anchor` を追加。
- tiny 4GPU で greedy 出力一致。
- RoPE 表の GPU 計算・完全な非同期 staging・command list 化は未実装（残作業）。

### Phase 4/5: cache と adaptive policy の実測

- 実モデル 4GPU、`ARC_BASALT_CACHE_GB=auto`、`The capital of France is`、n=24、DSpark あり、同一ビルドでの A/B:
  - fixed policy (`ARC_DSD_POLICY=0`): MTP 9 drafts / 6 accepted (66.7%)、18 passes、generation 12619.5 ms (1.90 tok/s)
  - adaptive policy: MTP 2 drafts / 0 accepted、23 passes、generation 8323.7 ms (2.88 tok/s)
  - greedy 出力は両方一致: `11111 603 671 4787 13769 46012 54994 1060 270 41638 6397 603 671 4787 13769 46012 54994 1060 270 41638 6397 603 671 4787`
  - adaptive は fixed より約 34% 高速で、greedy 出力は plain と一致。
- 実モデル 4GPU DSpark + auto の cache は owner 10.85 GiB、非 owner 13.92 GiB で、drafter が target cache を占有するのは owner の 1 GPU のみに限定されたことを確認。

### Phase 6/7/8 の状態

- Phase 6（sampled request の stochastic drafting / lossless rejection verification）は実装済み（詳細は「2027-01-01: Phase 6 stochastic drafting と lossless 検証」）。既定で sampled request（temperature > 0）も draft し、`ARC_DSD_STOCHASTIC=0` で従来の休止方針、`ARC_DSD_GPU_HEAD=0` や非 owner では休止する。`ARC_DSP_SAMPLED=1` は従来の token-match drafting の opt-in として残る。
- Phase 7 は一部実装済み（詳細は「2027-01-01: Phase 7 Step A（DS41/DSpark の per-slot 分離）と host 同期削減」および「2027-01-01: DSpark TP draft の owner 完結と verify 入力への配布統合」）。Step A で DS41/DSpark の ring・spec shadow・host 状態・policy を slot ごとに分離し、`opt.slots > 1` の制限を解除した。slots > 1 は当面 time-sliced 動作とし、**multi-slot 関連（真の batched multi-slot forward/verify、複数 session スループット計測、slots > 1 の追加最適化）は優先度を下げた**。DSpark head 出力は pinned staging へ非同期 read し draft ごとに `clFinish` 1 回、anchor/RoPE/token write も非同期化した。`dsd_broadcast` と TpComm の draft 配布バッファ/barrier を廃止し、owner の draft を verify 入力として全 shard に渡す（serverz の mirror 経路と runz の TpEngine::draft_verify/draft_step）。command list 化は未実装：上流の `ARC_BATCH`（通常 command list）と `ARC_REPLAY`（mutable command list replay）は Pro B60 で効果なし〜悪化し、`ARC_REPLAY` は 2026-12-05 に撤回・削除済み。4GPU DSpark は TP 合算・host wait で列が切れるため、command list 化の見込みは小さい（0% 前後、場合により悪化）。
- Phase 8 は Phase 6 までで tiny 1GPU/4GPU、real 1GPU/4GPU/2GPU、plain/DSpark、fixed/adaptive、cache auto、snapshot、`ARC_TP_SH_SPLIT`、`ARC_DSD_GPU_HEAD=0` を確認済み（「2027-01-01: WP6 mask 行再利用の修正と Phase 8 追加回帰」）。Phase 7 変更後も tiny 1GPU `--slots-check`（plain / DSpark fixed / adaptive）、tiny 4GPU `serverz --slots 2`、tiny/real 4GPU `--snap-test`、tiny/real greedy 回帰 6 ケース、長 prompt 計測を再確認した。

### 2027-01-01: Phase 6 stochastic drafting と lossless 検証

- 実装:
  - `zero/kernels/ops_ds41.cl`: `dsd_sample_part`（語彙を 32 ブロックに分け、各ブロックの上位 kq ≤ 64 候補を logit 降順・id 昇順で正確に選択）、`dsd_sample_merge`（ブロック候補を統合し、`Sampler::draw` と同じ top-k → min_p → top_p → temperature の連鎖で proposal 分布 \(q\) を作り、splitmix64(seed, pos, step+1) の一様乱数で draft token を引き、`q_ids` / `q_p` と次行の `tokp[0]` を書く）。
  - `zero/engine_dspark_ds41.h`: owner GPU の head で、`temperature > 0` の `MtpDrawSpec` が渡された場合だけ `dsd_argmax_bias` を確率サンプラに置き換える。Markov 連鎖は device 上の `tokp[0]` で継続。draft ごとの proposal 行は host へ 1 回だけ読み、`dsd_last_qrow()` で返す。greedy（draw なし / temperature 0）は従来経路のまま。
  - `zero/engine.h` / `zero/engine_drafters.h`: `MtpDrawSpec` と `mtp_draft(..., const MtpDrawSpec*)` を追加（TP mirror も転送）。server は shard 0（owner）の proposal を読む。
  - `tools/sampler.h`: `candidates()` / `draw_prep()` を `sample()` と共有し、`verify_draft(raw, recent, q, draft, out)` を追加。提案 \(q\) の正規化確率と目標分布 \(p\) から、draft を確率 \(\min(1, p(x)/q(x))\) で受理し、棄却時は残余分布 \(\max(0, p-q)\) から 1 事象を引く。`p` は `sample()` と同じ logits 調整・候補・top-k/min_p/top_p/temperature 連鎖で作る。周辺分布は plain sampling と一致する。
  - `tools/server_chat.h` / `tools/server.cpp`: DeepSeek-V4.1 DSpark の sampled request を既定で stochastic drafting にし、検証行は full row（compact 無効）で `verify_draft` を使う。制約付き（tool / JSON）や強制トークンの分岐は従来どおり token 一致で受理するため lossless のまま。seed 指定時は drafter の乱数も同じ seed から決定的。`ARC_DSD_STOCHASTIC=0` で sampled request の DSpark を休止。`ARC_DSD_GPU_HEAD=0` では GPU head がないため休止。
  - `zero/runz.cpp`: `--dspark-sample-check`（1GPU tiny 等で、実モデルの提案 \(q\) と目標行 \(p\) を使い `verify_draft` の分布と受理率を検証）。
- 検証（High performance、終了後 Power saver 復元確認）:
  - CPU `tests/test_sampler.exe`: 既存テストすべて成功。追加の lossless 検証:
    - 受理率 0.4890（理論 0.4894、0.3 sd）、周辺ヒストグラム chi-square 3.9 ≤ 21.0（df 4、300000 draws）、KL ≈ \(-1.3\times 10^{-5}\)、\(q=p\) では 2000/2000 受理。
  - tiny 1GPU 実ドラフタ `--dspark-sample-check`（`ARC_DSD_TINY=1`、ids_tiny220、V=512、q row 0 は 28 トークン）: 受理率 0.0265（理論 0.0268、0.9 sd）、chi-square 31.7 ≤ 69.3（df 26）、KL ≈ \(-1.6\times 10^{-4}\)、passed。
  - tiny 4GPU `serverz --dspark`（`ARC_DSD_POLICY=0`、`ARC_MTP_AUTO=0` で強制 drafting）:
    - temperature 0: `draft_n=10`、temperature 0.7 + top_k=1: `draft_n=10` で greedy とメッセージ一致、temperature 0.8 + top_k=40 + seed=42: `draft_n=9` で再送時に完全一致、その後の temperature 0 も一致。既定 adaptive では DraftGuard が tiny の短い生成で drafting を止めるため、上記は強制 drafting 条件。
    - `ARC_DSD_STOCHASTIC=0`: sampled request は `draft_n=none`、greedy は `draft_n=10` で従来どおり。
  - 実 `.basalt` 4GPU `serverz --dspark`（一時 `.gguf` ハードリンク、cache auto）:
    - temperature 0: `MTP 7/14 drafts accepted`、temperature 0.7 + top_k=1: 同じ `7/14` で greedy 一致、temperature 0.8 + top_k=40 + seed=42: `MTP 8/13 drafts accepted`（61.5%）、同じ seed の再送で同一応答、その後の temperature 0 も `7/14` で一致。
    - 短い生成（96 tokens、prompt 40 tok、temperature 0.8、top_k 40、seed 42、`ARC_MTP_AUTO=0`）の比較: `ARC_DSD_STOCHASTIC=0`（plain sampling）15.9 s (6.04 tok/s)、固定 policy（`ARC_DSD_POLICY=0`）15.4 s (6.21 tok/s)、MTP 39/73 accepted (53.4%) で約 2.8% 高速。既定 adaptive は 7 drafts / 6 accepted の 1 回だけで後続を plain に切り替え、17.9 s (5.37 tok/s)（この短い生成では policy の probing と round コスト測定の影響）。長 prompt での sampled A/B は今後の計測余地。
  - greedy 回帰: tiny plain/DSpark 1GPU/4GPU/`ARC_DSD_GPU_HEAD=0`/fixed すべて `219 311 46 264 441 103 288 370`。real `.basalt` 4GPU plain/DSpark `--n 8` はどちらも `11111 603 671 4787 13769 46012 54994 1060`（plain 2000.5 ms 4.00 tok/s、DSpark 2185.3 ms 3.66 tok/s）。
- 仕様差・制限:
  - 提案分布は Basalt と同じく top-k ≤ 64（`dsd_sample_merge` は `q_ids` / `q_p` を 64 枠で返す）。検証（lossless rejection）は host の `Sampler::verify_draft` で行い、GPU 上で残余分布を引く Basalt の sampler kernel とは実装が異なる。
  - `ARC_DSD_GPU_HEAD=0`、または server の shard が owner でない場合は提案分布を出せないため sampled request は従来どおり休止する。
  - Phase 6 時点では `--slots > 1` で DeepSeek DSpark は無効だった。Phase 7 で per-slot 状態分離により time-sliced で動作可能になったが、真の batched multi-slot draft は未対応。
  - `ARC_DS_LM` の layer-major prompt 経路は DSpark の tap 収集を行わない（既存の `ds_lm_on()` 条件のまま。prompt と generation の分離計測も今回の変更では未実施）。

### 2027-01-01: STQ prompt tiles と TP 合算二重バッファ

- `.basalt` の prompt 処理で同じ expert blob を共有する複数トークンを 1 タイルにまとめ、trellis のデコードをトークンごとではなくタイルごとに 1 回にした。
  - 新規カーネル: `stq_rot128_rows`（トークン行の回転・gather・scatter）、`stq_pair_gemm`（x タイルを `[input][token]` に転置して local memory に置き float4 で累積）、`stq_axpy_jobs`（job 記述子による重み付き加算）。
  - 既定は `ARC_STQ_TB=16`（4 の倍数、4..32）、`ARC_STQ_BATCH=0` で旧 single-row 経路、`ARC_STQ_GRF=1` で `-cl-intel-256-GRF-per-thread`。
  - 生成トークン（group が 1 行）は従来どおり `stq_pair_gemv`。
  - 検証: 1100-token prompt + `--n 1 --dump-logits` の SHA-256 が旧ビルドと完全一致
    `5226414DBF084E0E39B97F4553595C1588F78605FA04F863CF9993B21EEC3E0C`（size 1034240）。各段階（scalar 版、float4 版、TB=16）で確認。
- TP 合算 `tp_moe_combine_exact` の小行（T ≤ 8）経路で、`TpComm::comb_host` の二重バッファを使い層ごとの末尾 `sync + barrier` を除去した。`ARC_TP_COMB_HALF=0` で旧経路。
  - 検証: 同一ビルド ABBA（長 prompt + 128 生成、plain、High performance）で A（二重バッファ）14930.4 / 14903.6 ms（8.57 / 8.59 tok/s）、B（旧）15095.8 / 15091.7 ms（8.48 / 8.48 tok/s）。約 1.2% の生成改善、logits SHA 一致。
- High performance 計測（Power saver へ復元確認済み、`ARC_BASALT_CACHE_GB=auto`、4GPU）:
  - pp1100（n=0）: 旧 single-row 55342.4 ms (19.9 tok/s) → scalar batched TB=8 47719.5 ms (23.1) → float4 TB=8 17350.4 ms (63.4) → TB=16 16105.7 ms (68.3)、最終 16087.2 ms (68.4 tok/s)。
  - TB 調整: TB=4 28209.5 ms、TB=12 17882.2 ms、TB=20 17747.2 ms、TB=24 17532.3 ms、TB=16+GRF 17068.7 ms、TB=8+GRF 18472.9 ms。既定 TB=16 が最良。
  - `qwen-prose-3584.ids.txt`（3584 トークン）plain `--n 128`: pp3584 47467.1 ms (75.5 tok/s)、generation 128 tokens 14930.4 ms (8.57 tok/s)、median step 115.8 ms。
  - 同 prompt DSpark（最終ビルド）: pp3584 47527.2 ms (75.4 tok/s)、generation 128 tokens 15558.3 ms (8.23 tok/s)、MTP 15 drafts / 7 accepted (46.7%)、1.06 tokens/pass（120 passes）、drafting+verification 15526.8 ms、verify_done 27.7 ms。top-10 と 128 greedy tokens は plain と一致。
  - 参考（Power saver 計測のため比較不可）: 旧計測 pp3584 203.7 s (17.6 tok/s)、generation 21.19 s (6.04 tok/s)。
- 試して撤回: 単一トークン `stq_pair_gemv` の入力を local memory に置く `stq_pair_gemv_x`（`ARC_STQ_GEMV_X`）。長 prompt + 128 生成 ABBA で local staging あり 16169.0 / 16161.9 ms (7.92 / 7.92 tok/s)、なし 14907.5 / 14910.3 ms (8.59 / 8.58 tok/s) と約 8% 遅く、カーネルと環境変数を削除した。
- プロファイル（plain、`--prof-gen`、High performance）: 生成時 GPU 時間の約 48% が `stq_pair_gemv`（1362 launches、267.98 ms / 8 tokens）。次点は `ds_out_a` 6.9%、`ds_q_b` 6.8%、`ds_out_b` 6.2%、`ds_attn` 6.1%、`ds_mix` 5.7%。
- 追加検証: `ARC_STQ_TB=32` の pp1100 は 16514.3 ms (66.6 tok/s) で、既定 TB=16（16087.2 ms、68.4 tok/s）より遅い。TB=16 を維持。

### 2027-01-01: `.basalt` 4GPU の動的 expert 負荷分散（opt-in）

- 参照文書の方式（expert グループのコスト \(c_g = b_g + \alpha n_g\)、\(\alpha = 2 \times 10^6\)、最小負荷 rank へ貪欲割り当て）を `engine_basalt.h` に実装した。
  - 全 shard が同じ routing からホスト上で同じ割り当てを計算し、割り当てられた choice だけ job と `inv_host` を作る。注文合算 `tp_moe_combine_exact` は変更せず、和の順序は 1GPU と同一。
  - `ARC_BASALT_DYN=1` で有効（既定 off）。`ARC_BASALT_DYN_ALPHA` で \(\alpha\) を上書き可能。`ARC_TP_SH_SPLIT=1` は静的範囲を維持（`tp_moe_combine` が `minv_` を読むため）。
  - 検証: 1100-token prompt + `--n 1 --dump-logits` の SHA-256 は動的割り当てでも一致（`5226414D...3E0C`）。`pp1100 --n 32` および `Hello, world! --n 1` の greedy 出力は static と一致。
- High performance、cache auto、4GPU の ABBA（A=dynamic、B=static）:
  - pp1100 + n=32: A pp1100 18588.5 / 18553.2 ms (59.2 / 59.3 tok/s)、tg32 5416.2 / 5390.3 ms (5.91 / 5.94 tok/s)。B pp1100 16081.1 / 16063.0 ms (68.4 / 68.5 tok/s)、tg32 3797.7 / 3801.5 ms (8.43 / 8.42 tok/s)。
  - キャッシュ有効時は dynamic が prompt 約 15% 遅、生成約 30% 遅。キャッシュ所在を考慮せず expert をキャッシュのある shard から動かすため、読み込み・upload 増加が負荷分散の利得を上回る。
  - キャッシュ無効（`Hello, world! --n 1 --ctx 128`）: A pp4 352.2 / 350.5 ms、B pp4 452.3 / 455.1 ms で prompt は 22% 改善。ただし tg1 は A 413.7 / 364.8 ms、B 328.4 / 323.8 ms で悪化。
  - 以上から既定 off の opt-in とし、既定は静的範囲を維持する。キャッシュ考慮型の割り当てを入れるなら別途設計・検証が必要。

### 2027-01-01: WP6 mask 行再利用の修正と Phase 8 追加回帰

- 原因調査: `--snap-test`（固定 policy、`ARC_DSD_POLICY=0`）で device/host snapshot および saved conversation の後に drafter drafts が一致しない現象を確認。ドラフト ID と drafter block の hidden を一時デバッグ出力すると、ring のハッシュ・pos・cn・anchor token は同一なのに hidden が毎回変化していた。WP6 で mask 行を初回のみ `dsd_x_` にアップロードしていたが、drafter block の `ds_expand` が `dsd_x_` の全 B=5 行を in-place で書き換えるため、2 回目以降の draft は壊れた mask 行を使っていた。
- 修正: mask 行は不変の GPU バッファ `dsd_x_mask_g_` に初回のみアップロードし、毎 draft に `dsd_fill_mask`（`zero/kernels/ops_ds41.cl`）で `dsd_x_` の rows 1..4 を GPU 上で復元。anchor は `dsd_fill_anchor` で従来どおり。ホストからの mask upload は初回のみのまま。
- 検証:
  - tiny 4GPU / real `.basalt` 4GPU、`ARC_DSD_POLICY=0`、220 トークン、`--snap-test`: device snapshot / host snapshot / saved conversation すべて `drafter drafts equal`、next tokens bit-identical、exit 0。
  - tiny plain/DSpark 1GPU/4GPU greedy `219 311 46 264 441 103 288 370`、real 4GPU short prompt greedy `11111 603 671 4787 13769 46012 54994 1060` は従来と一致。
  - 長 prompt（`qwen-prose-3584.ids.txt`）+ `--n 128`、DSpark、既定 adaptive、`ARC_BASALT_CACHE_GB=auto`、High performance:
    - 修正前: MTP 15 drafts / 7 accepted (46.7%)、1.06 tokens/pass（120 passes）、drafting+verification 15526.8 ms、verify_done 27.7 ms、generation 15558.3 ms (8.23 tok/s)。
    - 修正後: MTP 83 drafts / 71 accepted (85.5%)、2.25 tokens/pass（57 passes）、drafting+verification 11636.9 ms、verify_done 32.5 ms、generation 11675.7 ms (10.96 tok/s)。greedy 128 tokens は修正前 DSpark / plain と完全一致。pp3584 47439.7 ms (75.5 tok/s) は変わらず。
- Phase 8 追加回帰（High performance、`ARC_BASALT_CACHE_GB=auto`、short prompt `The capital of France is --n 8`）:
  - tiny: plain 1GPU/4GPU、DSpark 1GPU/4GPU、DSpark 4GPU `ARC_DSD_GPU_HEAD=0`、DSpark 4GPU fixed policy すべて greedy `219 311 46 264 441 103 288 370`。
  - real `.basalt`: plain 4GPU、DSpark 4GPU、DSpark 4GPU `ARC_DSD_GPU_HEAD=0`、plain 2GPU、DSpark 2GPU すべて greedy `11111 603 671 4787 13769 46012 54994 1060`。`ARC_TP_SH_SPLIT=1` は旧 combine フォールバックで完走（既知の差 `11111 16 1`、仕様どおり）。
  - real snapshot: plain 4GPU と DSpark 4GPU fixed policy の `--snap-test` がすべて成功（device/host/saved conversation、logits bit-identical、DSpark drafts equal）。

### 2027-01-01: Phase 7 Step A（DS41/DSpark の per-slot 分離）と host 同期削減

- コミット: `959d29a5`（per-slot 状態分離、`--slots > 1` 対応、非同期 draft staging、docs/CHANGELOG 更新）
- 実装:
  - `zero/engine_sessions.h`: `SlotHost` に DS41/DSpark の host 状態（`ds_hist_`、spec 履歴・トークン・位置、`DsdDraftPolicy`）を追加。
  - `zero/engine_slots.h`: DS41 の slot 別 ring / pending / spec shadow / DSpark ring を roles に追加し、全 slot の policy を初期化。`slot_bytes()` に DS41 の per-slot バッファ（DSpark 使用時は drafter ring、`hlast_` / `hpend_` / `hver_`、snapshot 領域）を追加。`park()` / `unpark()` で DS41/DSpark の host 状態を保存・復元。`batch_ok()` は `hp.ds41` と `dsd_on()` を除外し、slots > 1 は time-sliced 経路とする。
  - `zero/engine_ds41.h`: `opt.slots > 1` の制限を解除（DFlash2 / 未対応 drafter のみ拒否）。`ds_spec_bytes()` / `ds_spec_alloc()` を追加し、slots > 1・DSpark・MTP のときだけ spec 状態を割り当てる。
  - `zero/engine_dspark_ds41.h`: head 出力の pinned staging（`dsd_ids_hp_` / `dsd_conf_hp_` / `dsd_qid_hp_` / `dsd_qp_hp_`）へ非同期 read（`CL_FALSE`）し、draft ごとに `clFinish` 1 回。anchor/RoPE/token row の書き込みを `CL_FALSE` 化し、RoPE 周波数を static 初期化。
- 検証（High performance、終了後 Power saver 復元確認）:
  - tiny 1GPU `--slots-check`（`ARC_DSD_TINY=1`、`ids_tiny220.txt`）:
    - plain: slot bytes 839168 real == counted、passed。
    - DSpark fixed policy（`ARC_DSD_POLICY=0`）: 1273344 real == counted、passed。
    - DSpark adaptive: 1273344 real == counted、passed。
    - 途中で `slot_bytes()` が DSpark の `hlast_/hpend_/hver_` と snapshot 領域、および未使用時の spec バッファを計上していない不一致を検出し、実割り当てと一致するよう修正した。
  - tiny 4GPU `serverz --slots 2 --dspark`（`ARC_DSD_TINY=1`、`ARC_DSD_POLICY=0`、`ARC_MTP_AUTO=0`）：baseline、同時 2 リクエスト、その後の逐次リクエストがすべて一致（`draft_n=8`）。serverz は再ビルドが必要だった（古い serverz は DeepSeek-V4.1 slots 非対応の旧メッセージで即終了）。
  - tiny Phase 8 回帰（plain 1GPU/4GPU、DSpark 1GPU/4GPU、DSpark 4GPU host head、DSpark 4GPU fixed）：すべて greedy `219 311 46 264 441 103 288 370`。
  - tiny 4GPU `--snap-test`（DSpark fixed）：device/host snapshot、verify 後 drafter、saved conversation すべて drafts equal・logits bit-identical。
  - real `.basalt` 4GPU Phase 8 回帰（`ARC_BASALT_CACHE_GB=auto`、`The capital of France is --n 8`）：plain4、DSpark4、DSpark4 host head、plain2、DSpark2 がすべて greedy `11111 603 671 4787 13769 46012 54994 1060`。`ARC_TP_SH_SPLIT=1` は仕様どおり旧 combine の既知差 `11111 16 1`。
  - real `.basalt` 4GPU `--snap-test`（DSpark fixed、220 tokens）：device/host snapshot、verify 後 drafter、saved conversation すべて drafts equal・logits bit-identical。
  - 長 prompt `bench\prompts\qwen-prose-3584.ids.txt` + `--n 128`、DSpark、既定 adaptive、cache auto、High performance:
    - Phase 6 最終（WP6 修正後）: pp3584 47439.7 ms (75.5 tok/s)、generation 11675.7 ms (10.96 tok/s)、MTP 83/71 (85.5%)、2.25 tokens/pass (57 passes)、drafting+verification 11636.9 ms、verify_done 32.5 ms、greedy 128 tokens 一致。
    - Phase 7 変更後: pp3584 47599.6 ms (75.3 tok/s)、generation 11667.4 ms (10.97 tok/s)、MTP 83/71 (85.5%)、2.25 tokens/pass (57 passes)、drafting+verification 11632.5 ms、verify_done 28.8 ms、greedy 128 tokens は Phase 6 と完全一致。単一リクエストの退行は誤差範囲。
- 未完了・評価:
  - 真の batched multi-slot forward/verify は未実装。`ds_layer` が `batch_` 非対応（scalar `pos`、per-slot の attention / compressor / indexer / Engram / rope / spec / tap が必要）で、大規模変更になる。**ユーザー指示により multi-slot 関連の優先度を下げ、当面は time-sliced のまま運用する**。
  - Level Zero command list 化は上流の失敗事例を踏まえ低優先度。`ARC_BATCH` は Pro B60 の 27B で同等、35B MoE で大幅悪化（78.77 → 49–51 tok/s）。`ARC_REPLAY` は Pro B60 で誤差範囲、Qwen4 2GPU/Pro B50 で 0.6–5% 遅、35B 旧版で 12% 遅く、2026-12-05 に全 GPU で既定 off、その後削除。DSpark への期待値は 0% 前後〜わずかな悪化。
  - 4GPU draft ごとの broadcast は廃止済み。TP 合算の同期と、複数 session でのスループット向上は未計測・調整余地あり。

### 2027-01-01: DSpark TP draft の owner 完結と verify 入力への配布統合

- コミット: `985ebe26`（`dsd_broadcast` 廃止、owner draft 完結、`TpEngine::draft_verify` / `draft_step` の verify 入力統合、docs/CHANGELOG 更新）
- 変更:
  - `zero/engine_dspark_ds41.h`: `dsd_draft()` から `dsd_broadcast` 呼び出しを削除。owner（rank 0）だけが `dsd_draft_owner()` を実行し、非 owner は空の draft を返す。
  - `zero/engine.h` / `zero/mgpu/engine_tp.h`: `dsd_broadcast`、`TpComm::dsd_n` / `dsd_ids` / `kDsdMaxDrafts` を削除。draft ごとの 2 回の barrier と共有バッファを廃止した。
  - `TpEngine::draft_verify()`: DS41 DSpark では `run_on({0})` で owner の `mtp_draft()` だけを実行し、得られた draft ID を `run_all` で全 shard の `verify(tok, d0)` に渡す（verify 入力の配布に統合）。非 DSpark の経路は従来どおり全 shard で draft して一致を確認する。
  - `TpEngine::draft_step()`: 同じく DS41 DSpark では owner draft → 全 shard の verify/verify_done に変更。
  - serverz の served mirror（`tp.serve()`）では、shard 0 の `mtp_draft` 呼び出しが非 owner に mirror されるが、非 owner の `dsd_draft()` は空を返すだけになる。shard 0 が返した draft は続く `verify` の mirror が引数として全 shard に渡すため、配布用 barrier は不要。
- 検証（High performance、終了後 Power saver 復元確認）:
  - tiny Phase 8 回帰（plain 1GPU/4GPU、DSpark 1GPU/4GPU、host head、fixed）：すべて greedy `219 311 46 264 441 103 288 370`。
  - tiny 4GPU の既存 `serverz --slots 2` DSpark テスト、tiny 4GPU `--snap-test`、tiny Phase 6 sampled server テスト（greedy 一致、seed 再送一致）がすべて成功。
  - real `.basalt` 4GPU short prompt DSpark fixed policy：greedy `11111 603 671 4787 13769 46012 54994 1060`、MTP 2 drafts / 0 accepted。
  - real `.basalt` 4GPU `--snap-test`（DSpark fixed、220 tokens）：device/host snapshot、verify 後 drafter、saved conversation すべて drafts equal・logits bit-identical。
  - 長 prompt `bench\prompts\qwen-prose-3584.ids.txt` + `--n 128`、DSpark、既定 adaptive、cache auto、High performance:
    - Phase 7 Step A 直後: pp3584 47599.6 ms (75.3 tok/s)、generation 11667.4 ms (10.97 tok/s)、MTP 83/71 (85.5%)、2.25 tokens/pass (57 passes)、drafting+verification 11632.5 ms、verify_done 28.8 ms。
    - broadcast 廃止後: pp3584 47509.1 ms (75.4 tok/s)、generation 11654.0 ms (10.98 tok/s)、MTP 83/71 (85.5%)、2.25 tokens/pass (57 passes)、drafting+verification 11620.6 ms、verify_done 27.5 ms、greedy 128 tokens は Phase 7 と完全一致。
    - 改善は約 13 ms（0.1%）でホスト barrier 削減分は小さく、主目的は構造の簡素化（draft は owner で完結、verify 入力へ統合）であり、性能は誤差範囲で退行なし。

### 2027-01-01: plain vs DSpark 長 prompt ABBA 計測（Phase 7 ビルド）

- 条件: real `.basalt` 4GPU、`ARC_BASALT_CACHE_GB=auto`、`bench\prompts\qwen-prose-3584.ids.txt`（3584 tokens）+ `--n 128`、DSpark は既定 adaptive policy、High performance、終了後 Power saver 復元確認。
- 順序: A1 plain → B1 DSpark → B2 DSpark → A2 plain（ABBA）。
- 生成 128 tokens:
  - A1 plain: 14900.8 ms (8.59 tok/s)
  - B1 DSpark: 11798.8 ms (10.85 tok/s)、MTP 83/71 (85.5%)、2.25 tokens/pass (57 passes)、drafting+verification 11749.0 ms、verify_done 43.9 ms
  - B2 DSpark: 11626.7 ms (11.01 tok/s)、MTP 83/71 (85.5%)、2.25 tokens/pass (57 passes)、drafting+verification 11593.5 ms、verify_done 28.9 ms
  - A2 plain: 14893.1 ms (8.59 tok/s)
  - 平均: plain 14896.95 ms / 8.59 tok/s、DSpark 11712.75 ms / 10.93 tok/s
  - DSpark は生成速度 **約 1.27 倍（+27.2% tok/s、時間 -21.4%）**。
- Prompt 3584 tokens:
  - A1 47564.5 ms (75.4 tok/s)、A2 47526.8 ms (75.4 tok/s)、平均 47545.65 ms
  - B1 47536.8 ms (75.4 tok/s)、B2 47499.6 ms (75.5 tok/s)、平均 47518.2 ms
  - plain / DSpark で差は誤差範囲（約 -0.06%）。
- Greedy 128 tokens は 4 run すべて完全一致（比較文字列長 457）。

### 2027-01-02: shared expert 列分割（ARC_TP_SH_SPLIT=1）の ABBA 計測

- 目的: 4GPU の重複削減候補のうち最も実装が素直な shared expert 分割（既存の `ARC_TP_SH_SPLIT=1`、2304 列を 256 列タイル 9 個に分割）を実モデルで評価。
- 条件: real `.basalt` 4GPU、`ARC_BASALT_CACHE_GB=auto`、`bench\prompts\qwen-prose-3584.ids.txt`（3584 tokens）+ `--n 128`、DSpark は既定 adaptive policy、High performance（終了後 Power saver 復元、ロック解放確認）。順序は plain / DSpark それぞれ A1 off → B1 on → B2 on → A2 off。
- shared expert の配分ログ: GPU 0 が列 0-768、GPU 1-3 が 768-1280 / 1280-1792 / 1792-2304（3/2/2/2 タイル）。
- 結果（平均）:
  - plain prompt: off 47522.2 ms (75.4 tok/s) → on 44942.2 ms (79.7 tok/s)、時間 -5.4% / 速度 +5.7%。
  - plain generation: off 14868.6 ms (8.61 tok/s) → on 14801.2 ms (8.65 tok/s)、時間 -0.5%（誤差範囲、greedy 出力は異なる）。
  - DSpark prompt: off 47530.5 ms (75.4 tok/s) → on 45029.6 ms (79.6 tok/s)、時間 -5.3% / 速度 +5.6%。
  - DSpark generation: off 11646.6 ms (10.99 tok/s、MTP 83/71 = 85.5%、2.25 tokens/pass、57 passes) → on 12985.5 ms (9.86 tok/s、MTP 69/56 = 81.2%、1.78 tokens/pass、72 passes) と end-to-end では +11.5% 遅い。ただし pass あたりでは 204.3 → 180.4 ms（-11.7%）と計算は速くなっており、greedy 出力の変化による draft 受理率低下・pass 数増加が上回ったもの。
- cache 容量:
  - plain off: 全 GPU 13.89 GiB / 1321 slots（合計 5284 slots）→ on: GPU 0 14.85 GiB / 1413 slots、GPU 1-3 15.02 GiB / 1429 slots（合計 5700 slots、+416 slots / +7.9%、VRAM 合計 +4.35 GiB）。
  - DSpark off: owner 10.82 GiB / 1029 slots、非 owner 13.88 GiB / 1320 slots（合計 4989）→ on: owner 11.76 GiB / 1119 slots、非 owner 15.01 GiB / 1428 slots（合計 5403、+414 slots / +8.3%）。
- 出力: off 同士（plain/DSpark、A1/A2）は一致、on 同士（plain/DSpark、B1/B2）も一致。off と on は生成 11 トークン目（0 始まり index 10）から分岐し、128 トークン列が異なる（off の既知 greedy と on は不一致）。on の精度（KL 等）は未評価。
- 評価: shared expert 分割は prompt を +5.6〜5.7%、DSpark の pass 単価を約 12%、expert cache を約 8% 改善する。ただし on では既存の combine フォールバック経路になり数値順序が変わるため、greedy 出力が変わり DSpark の受理率次第で end-to-end 生成が悪化し得る。既定化には精度評価と combine 経路の整理（または出力差を許容する判断）が必要。参照: 35B / Qwen4 の Pro B50 x3 では生成 +4.7〜5.0%。

### 2027-01-02: VTune による現状ボトルネック調査（4GPU DSpark）

- 条件: build `0e9d2d23`、real `.basalt` 4GPU、`The capital of France is` + `--n 16 --ctx 512 --dspark`、固定 policy（`ARC_DSD_POLICY=0`、`ARC_MTP_AUTO=0`）、`ARC_BASALT_CACHE_GB=auto`、High performance（終了後 Power saver 復元・ロック解放確認）。VTune 2026.6 の `gpu-hotspots`（全体 + `-ring-buffer=10`）と CPU `hotspots`（全体 + `-ring-buffer=4`）。実行結果は MTP 6 drafts / 3 accepted、1.25 tokens/pass、12 passes。
- 全体 GPU 採取（ロード含む、Elapsed 92.4s）: GPU Time は経過時間の 9.9% で「host activity を調査」の推奨。GPU タスク時間（VTune 集計）は memory copy 39.4%、`stq_pair_gemv` 24.8%、`stq_pair_gemm` 13.1%、`gemv_mt` 6.9%、`gemv` 6.5%、その他。ロード時のコピーが大きく混ざる。
- 生成フェーズのみ（GPU ring-buffer 10s、Elapsed 10s、GPU Time 49.1%）:
  - XVE Array: Active 3.2〜3.6%、Stalled 13.0〜14.1%、Idle 82.3〜83.8%、Occupancy 11.5%。
  - GPU タスク内訳: `stq_pair_gemv` 36.4%（2.190s）、`stq_pair_gemm` 17.3%（1.042s）、memory copy 14.4%（0.867s）、`gemv` 10.2%、`gemv_mt` 10.1%、`gemv_bf16` 1.1%、`ds_mix_fin` 2.5%、`ds_mix_part` 1.0%、`swiglu_quant` 0.9%、`tp_moe_combine_exact` 0.8%。STQ 系（gemv/gemm/rot/swiglu/axpy）合計で約 54.5%。
  - 低 occupancy: `stq_pair_gemv` 17.0% / 7.0%、`stq_pair_gemm` 8.9%。STQ カーネルは barrier/sync 命令が多く（153.7M / 106.8M）、stall 89〜100%、メモリ読み帯域は約 8 / 5 GB/s で、占有率・命令/同期のボトルネックが目立つ。
  - dense 系 `gemv` / `gemv_mt` は合計約 20% で、L3 miss 49〜72%、読み帯域 35〜80 GB/s。
- CPU 採取:
  - 全体（ロード含む）: `NtDelayExecution` が CPU Time の 84.6%（待機/スピン）。ロード処理の `requant_rows_q8_0` 153.8s、`memcpy` 41.5s、`quantize_rows_q5_0` 35.2s、`dequant_row` 7.6s、`upload_padded` 6.5s。
  - 生成 ring-buffer 4s（Elapsed 3.77s、CPU Time 26.4s、Effective 12.6s、Spin 13.9s）: `NtDelayExecution` 41.5%、`UnmapViewOfFile` 22.2%（終了時の解放の影響と見られる）、`memcpy` 14.9%、`SwitchToThread` 6.1%、ze ドライバ関数 5.4%。`TpComm::barrier` は 0.080s。
- 所見:
  - 生成時の GPU 計算は routed expert の STQ カーネル（`stq_pair_gemv` / `stq_pair_gemm`）が最大で、占有率和（17% / 7% / 8.9%）と barrier/stall が主要因。次いで dense GEMV 群と memory copy（TP 合算・expert cache miss upload）。
  - GPU は生成時間の約 82〜84% が idle で、CPU も待機が支配的。ホスト側の TP 合算待ち・同期・起動ギャップが wall-clock を押し上げている（既存計測でも plain の 40 sums/token で 69.54 ms/115.9 ms 待ち）。
  - shared expert 分割は dense `gemv` / `gemv_mt` と重み読みを減らす方向で、今回の VTune の dense 系 20% の一部に効く。STQ カーネル本体の占有率改善が次の大きな余地。
  - 制約: runz.exe に PDB がなく CPU の runz 内関数はアドレス表示のものがある（一部は同じ obj の再リンク map で `requant_rows_q8_0`、`memcpy` 等と対応付け）。VTune の計測オーバーヘッドがあるため、速度値はネイティブ計測と比較しない。

### 2027-01-02: GPU idle 削減の実施順（手順1〜5）と結果

- 手順1（TP combine 二重バッファ拡張）: 検証パスの最大行数は `1 + kMaxDrafts = 8` で、既存の `T <= 8` 二重バッファ経路がすでに全 verify 行をカバーしていることを確認。追加で「routed expert 出力の D2H コピーを shared expert 計算と copy engine でオーバーラップ」を実装・ビット一致確認したが、長 prompt + DSpark ABBA（3584 + 128、固定 policy）では prompt 47531.7 / 47521.1 ms（off 47583.2 / 47535.4）、生成 10937.4 / 10860.2 ms（off 10887.9 / 10887.7）で、prompt -0.07%・生成 +0.10% と有意差なし。撤回済み。
- 手順2（`.basalt` expert cache miss upload のオーバーラップ）: `zero/clrt.h` に `clEnqueueWriteBufferPinnedAsyncOn` を追加し、`zero/engine_basalt.h` の cache miss 経路で victim slot が queued compute に未使用なら `zrt::copy_list()` に enqueue、`zrt::tp_event` ring（32 events）で host wait と compute list の device wait を行う。競合時は従来の `zrt::sync()` 経路へフォールバック。既定 ON、`ARC_BASALT_UPLOAD_OVERLAP=0` で旧経路。
  - ビット一致: 4GPU short prompt DSpark `--dump-logits` SHA-256 `DBE4F75A68BED4F6AC4ECD5F1D9115FD09ADC645AAAFB303A0D735E4886FC7F4` が baseline と一致。1GPU でも同 hash、greedy `11111 603 671 4787 13769 46012 54994 1060` 一致。greedy 128 tokens は ON/OFF 完全一致。
  - 長 prompt ABBA（3584 + 128、DSpark fixed policy、cache auto、High performance、Power saver 復元、97 drafts / 81 accepted、2.72 tokens/pass、47 passes）: prompt ON 42701.7 / 42644.5 ms vs OFF 47538.5 / 47550.0 ms、平均 42673.1 vs 47544.3 ms（約 -10.25%、83.9 vs 75.4 tok/s）。生成 ON 10822.9 / 10819.3 ms vs OFF 10920.5 / 10924.8 ms、平均 10821.1 vs 10922.7 ms（約 -0.93%、11.83 vs 11.72 tok/s）。
- 手順3（`ARC_TP_SH_SPLIT=1` の精度評価）: 126-token テキスト、参照は 1GPU decode log-probs。
  - 4GPU off: decode KL -0.00000、top-1 126/126。prompt KL 0.05718、top-1 114/126。
  - 4GPU on: decode KL 0.03375（最大 1.06473、top-1 114/126）。decode tail 0.01035、top-1 58/63。prompt KL 0.09385、top-1 107/126。
  - DS41 の精度要件（KL <= 0.015）を満たさないため既定化しない。opt-in のまま維持し、既知の greedy 分岐と DSpark 生成悪化も未解決。
- 手順4（drafting / verification 分離計測）: `TpEngine::draft_verify` に optional の `draft_ms` / `verify_ms` を追加し、owner draft と all-shard verify を分離計時。`runz` の TP MTP 出力を DS41 では `MTP time: drafting X ms, verification Y ms (Z ms a pass), verify_done W ms` 形式に変更（非 DS41 は従来表示）。
  - 結果（3584 + 128、DSpark fixed policy）: bands 導入前は drafting 773.8 ms（生成全体の約 7.1%）、verification 10139.9 ms（約 92.4%、215.7 ms/pass）、verify_done 31.9 ms。bands 導入後は drafting 705.2 ms、verification 9907.6 ms（210.8 ms/pass）、verify_done 27.6 ms。
  - 非 owner GPU の idle はこの drafting 区間が中心だが、draft 確定前は verify 入力が決まらず確実に先読みできる対象が限られるため、追加の先読みは実施せず計測記録のみで完了。
- 手順5（STQ カーネルの occupancy 改善、複数バンド化）: `zero/kernels/stq_pair.cl` の `stq_pair_gemv` / `stq_pair_gemm` を `STQ_BANDS` 個の band pair を 1 work-group で処理する形に変更（local size `32 * STQ_BANDS`、各 band は自前の `tw` を持ち、`stq_pair_gemm` は transposed x tile をバンド間で共有）。出力ごとの演算順序は同じで、`STQ_BANDS=1` は従来形。`ARC_STQ_BANDS` で 1〜8、既定は 4。
  - ビット一致: 4GPU short prompt DSpark `--dump-logits` SHA-256 `DBE4F75A...6FC7F4` 一致、1GPU でも同 hash・同 greedy。`test_stq_pair` 全通過。
  - ABBA（`qwen-prose-1100` + 128、DSpark fixed policy、bands 1 vs 4）: prompt 14791.2 → 12642.2 ms（74.4 → 87.0 tok/s、-14.5%）、生成 11976.1 → 10784.2 ms（10.69 → 11.86 tok/s、-10.0%）、verification 305.8 → 273.4 ms/pass、greedy 128 tokens 一致。
  - bands 4 vs 8 ABBA（同条件）: prompt 12625.8 / 12698.1 vs 12540.2 / 12639.3 ms、生成 10759.5 / 10754.1 vs 10826.8 / 10814.1 ms、verification 273.0 / 272.9 vs 274.5 / 274.4 ms/pass。8 は prompt がわずかに速いが DSpark 生成・pass 単価は 4 が安定して速いため既定 4。
  - 長 prompt 最終計測（3584 + 128、既定構成）: pp3584 35653.8 ms（100.5 tok/s）、生成 10662.5 ms（12.00 tok/s）、MTP 97 drafts / 81 accepted（83.5%）、2.72 tokens/pass（47 passes）、drafting 705.2 ms、verification 9907.6 ms（210.8 ms/pass）、verify_done 27.6 ms、greedy 128 tokens は従来と一致。bands 導入前の既定（手順2 ON、bands 1）の prompt 42673.1 ms（83.9 tok/s）/ 生成 10821.1 ms（11.83 tok/s）から、prompt -16.4%・生成 -1.5%。
- 最終回帰（すべて High performance、終了後 Power saver 復元・GPU ロック解放確認）:
  - tiny 1GPU/4GPU plain、DSpark fixed 1GPU/4GPU、DSpark host head 4GPU、DSpark adaptive 4GPU: すべて rc=0、greedy `219 311 46 264 441 103 288 370`。DSpark 4GPU fixed は MTP 5 drafts / 0 accepted、1.00 tokens/pass。
  - tiny 4GPU DSpark fixed `--snap-test`: device/host snapshot、verify 後 drafter、saved conversation すべて drafts equal・logits bit-identical。
  - tiny 1GPU `--slots-check`（ids_tiny220）: plain、DSpark fixed、DSpark adaptive すべて passed。
  - tiny 1GPU DSpark `--dspark-sample-check`（tokens 5,10,20,30,40）: V 512、1 drafts、q row 0 29 tokens、acceptance 0.0684（theory 0.0687、0.6 sd）、chi2 22.9 <= 72.9（df 28）、KL -1.14e-04、passed。
  - tiny 4GPU `serverz --slots 2 --dspark` fixed: baseline / 同時 2 リクエスト / その後逐次がすべて一致（draft_n=8）。
  - tiny 4GPU `serverz --dspark` sampled server test: temp0 と temp0.7 top_k=1 の greedy 一致、seed 固定 sampled の再実行一致、sampled 前後の greedy 一致。
  - real `.basalt` 4GPU/2GPU plain/DSpark fixed（short prompt `The capital of France is --n 8`）: すべて rc=0、greedy `11111 603 671 4787 13769 46012 54994 1060`。
  - real `.basalt` 4GPU plain/DSpark fixed `--snap-test`（ids220、220 tokens）: device/host snapshot、verify 後 drafter、saved conversation すべて drafts equal・logits bit-identical。
  - real `.basalt` 1GPU short prompt DSpark `--dump-logits`: SHA-256 `DBE4F75A68BED4F6AC4ECD5F1D9115FD09ADC645AAAFB303A0D735E4886FC7F4`、greedy 一致。

### 2027-01-02: プロファイルを受けた待ち削減の追加試行（手順1〜4の再試行）

- VTune 結果（GPU idle 約 83〜85%、STQ gemv+gemm 約 54%、CPU 待機・spin 優勢）を受けて、推奨順に追加試行した。評価はすべて 4GPU DSpark、`ARC_BASALT_CACHE_GB=auto`、固定 policy（`ARC_DSD_POLICY=0`、`ARC_MTP_AUTO=0`）、High performance（終了後 Power saver 復元・ロック解放確認）。
- プロンプト combine 二重バッファ（手順1再試行）: `.basalt` の `comb_host` を `max_chunk` 行分（2 halves）に拡張し、プロンプト combine も小 T と同じ二重バッファ経路（trailing sync/barrier なし）にした。3584 + 128 ABBA（旧→新）: prompt 35670.5→35593.1 ms（-0.22%、waiting 8198.5→8224.8 ms で改善なし）、生成 10668.2→10673.5 ms（+0.05%）。効果なしとして撤回。
- STQ bands / GRF / double buffer（手順4再試行、`qwen-prose-1100` + 128 ABBA）:
  - `ARC_STQ_BANDS=2` vs 4: prompt 13215.4 vs 12674.3 ms（+4.27%）、生成 11134.7 vs 10767.2 ms（+3.41%）、pass 282.9 vs 273.1 ms。bands=2 は悪化するため 4 を維持。
  - `ARC_STQ_GRF=1` vs 0: prompt 13148.1 vs 12614.9 ms（+4.23%）、生成 11101.4 vs 10780.7 ms（+2.97%）。悪化するため不使用。
  - tile ダブルバッファ（`ARC_STQ_DB=1` で gemv/gemm 両方）: prompt 12619.6 vs 12725.9 ms（-0.84%、waiting 1984.9 vs 2198.8 ms = -9.7%）だが生成 10962.0 vs 10744.7 ms（+2.02%）、pass 278.4 vs 272.6 ms。gemv への適用が生成悪化の原因と判断。
  - gemm 専用ダブルバッファ（`ARC_STQ_DB_GEMM=1`、gemv は OFF）: prompt 12565.9 vs 12724.6 ms（-1.25%、87.5 vs 86.5 tok/s）、waiting 1976.8 vs 2017.2 ms（-2.0%）、生成 10731.7 vs 10760.9 ms（-0.27%、誤差範囲）、pass 272.3 vs 273.0 ms。両 B run が prompt で A run より速く、採用。既定は gemm DB ON / gemv OFF（`ARC_STQ_DB_GEMM=0` で gemm 無効、`ARC_STQ_DB_GEMV=1` で gemv 有効化）。greedy 128 tokens は一致。
  - 長 prompt 最終 ABBA（3584 + 128、変更前 vs 採用版）: prompt 35664.7→35449.6 ms（-0.60%、100.45→101.1 tok/s）、waiting 8185.2→8125.8 ms（-0.73%）、生成 10686.8→10632.2 ms（-0.51%、11.98→12.04 tok/s）、verification 211.1→210.35 ms/pass、MTP 97 drafts / 81 accepted（83.5%）、2.72 tokens/pass、47 passes。greedy 128 tokens は完全一致。short prompt `--dump-logits` SHA-256 も `DBE4F75A...6FC7F4` で一致、`test_stq_pair` 全通過。
- 小 T combine のホスト集約 + H2D（手順2再試行、`ARC_TP_COMB_HOSTSUM=1`）: 各 shard が routed rows と shared expert 出力・ゲートを pinned host に D2H し、AVX2 で choice 順に加算（mul/add 分離）して最終 `hco_` のみ H2D する実装。short prompt logits はビット一致したが、1100 + 128 ABBA で生成 10776.2→10835.3 ms（+0.55%）、verification 10115.1→10178.1 ms（+0.62%）と悪化し、prompt は対象外（T>8）で変化なし（12674.5 vs 12688.0 ms）。撤回。
- combine D2H の copy_list + イベント待ち（手順3再試行、`ARC_TP_COMB_EVENT=1`）: imm list に barrier を追加して ready イベントを出し、copy_list で D2H 後に done イベントを host 待ちにする実装。1100 + 128 ABBA で prompt 12600.2→12658.2 ms（+0.46%、waiting 1969.5→2166.1 ms = +10.0%）、生成 10733.3→10769.2 ms（+0.33%）。悪化のため撤回。

## 5. 未検証・残課題・リスク

- WP5 の `serverz` 実機検証（temperature 0 と >0 の greedy 一致、sampled 時の MTP/draft 統計消失）は完了（上記 WP5 参照）。`serverz -m` は拡張子 `.gguf` のみ受け付けるため、`.basalt` を直接指定できるようにするかは別途検討。
- WP3 の同一ビルドでの code/structured/chat/prose n=32 A/B 取り直しは未完了。
- WP6 単独 A/B 速度検証は未完了。
- `ARC_TP_SH_SPLIT=1` は長 prompt ABBA で prompt +5.6〜5.7%・cache +8% を確認（上記 2027-01-02 参照）。ただし旧 `tp_moe_combine` フォールバックにより greedy 出力が 11 トークン目から分岐するため、既定化には精度（KL 等）評価と combine 経路の整理が必要。
- Phase 7 の真の batched multi-slot forward/verify は未実装。現状の `--slots > 1` は slot 状態を独立保持する time-sliced 動作で、複数 session のスループット向上は未確認。multi-slot 関連（batched multi-slot、複数 session スループット計測、slots > 1 の追加最適化）は優先度を下げ、当面 time-sliced を維持する。
- VTune の `Cannot stop collection of GPU events` は過去に発生したが、2027-01-02 の 4GPU DSpark 計測では `gpu-hotspots` / `hotspots`（ring-buffer 含む）とも rc=0 で採取できた。runz.exe に PDB がないため CPU ホットスポットの一部はアドレス表示になる。
- tiny GPU head の初回実行で 1 回だけ 120 秒タイムアウトが発生したが、以降の同一条件実行は成功しており再現せず、原因未確定。
- sampled request の stochastic drafting は Phase 6 で実装済み。ただし 4GPU 実モデルでの sampled 速度改善は短い生成（96 tokens）で約 2.8%（固定 policy）の計測のみで、長 prompt での十分な A/B と adaptive policy 調整は未実施。GPU head 無効（`ARC_DSD_GPU_HEAD=0`）では sampled request は休止のまま。
- 実モデル 4GPU の DSpark は greedy 出力一致を確認済み。Phase 7 で drafter は owner GPU 0 に単一配置済みで、draft ごとの broadcast も廃止したが、verify 内の TP 合算同期は残る。command list 化は上流の撤回経緯（`ARC_BATCH`/`ARC_REPLAY` が効果なし〜悪化）から見込みが小さく、優先度は低い。

## 6. 検証コマンドメモ

ビルド:

```powershell
.\build.ps1 zero\runz.cpp zero\serverz.cpp
```

PowerShell 7 でコンパイルエラーが出る場合:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1 zero\runz.cpp zero\serverz.cpp
```

GPU テスト（4GPU は timeout を延ばす）:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File bench\gpu_guard.ps1 -TimeoutS 1800 -Log <log> -- .\bin\runz.exe "F:\hf\DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt" "The capital of France is" --n 8 --gpus 4
```

DSpark あり:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File bench\gpu_guard.ps1 -TimeoutS 1800 -Log <log> -- .\bin\runz.exe "F:\hf\DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt" "The capital of France is" --dspark "F:\hf\dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" --n 8 --gpus 4
```

tiny DSpark 生成:

```powershell
.\bin\make_tiny_deepseek41.exe "$env:TEMP\opencode\dsd_tiny\target.gguf" --dspark "$env:TEMP\opencode\dsd_tiny\dspark.gguf" --seed 41
```

tiny 実行時は `ARC_DSD_TINY=1` を設定する。

主な環境変数:

- `ARC_DSD_KEEP=N`（既定 32、1..128）
- `ARC_DSD_RANKING=<profile>`
- `ARC_DSD_GPU_HEAD=0`（旧 host head）
- `ARC_DSD_POLICY=0`（固定 policy）
- `ARC_DSD_POLICY_TIMED` / `ARC_DSD_POLICY_MARGIN`
- `ARC_BASALT_CACHE_GB=N` / `=auto`
- `ARC_DSD_TINY=1`
- `ARC_LOAD_PROF=1`
- `ARC_TP_SH_SPLIT=1`
- `ARC_TP_COMB_HALF=0`（TP 合算二重バッファを無効化）
- `ARC_STQ_BATCH=0`（STQ prompt tile を無効化）
- `ARC_STQ_TB=N`（既定 16、4 の倍数 4..32）
- `ARC_STQ_GRF=1`（STQ カーネルに 256 GRF）
- `ARC_BASALT_DYN=1`（`.basalt` TP の動的 expert 割り当て、既定 off）
- `ARC_BASALT_DYN_ALPHA`（動的割り当ての pair コスト係数、既定 2e6）
- `ARC_DSP_SAMPLED=1`
