# Ruby environment variables

Every `G9_*` variable the engine reads (`getenv` in `src/` and `tools/`). With none set you get the shipped defaults; you never need any of these for normal use.

Status:
- **default**: changes a default that is already the measured best. Use it to tune or A/B.
- **opt-in**: off by default; useful in some situations.
- **experimental**: a path still being measured. It may change or go away.
- **debug**: diagnostics, profiling or A/B arms only. Expect it to be slower.

Values are read once per process. Boolean flags turn on when they are set to anything, even `0`, unless the entry says otherwise.

In the container, pass them through `scripts/run.sh` as `G9_ENV="-e G9_X=1 -e G9_Y=2" scripts/run.sh ...`.

## Matvec layout and kernels (decode, MTP verify)

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_LAYOUT` | unset (per type and shape table in `pick_layout`) | `v4` forces the v4 (lane = row) layout for every matrix. `row` forces the fork's ROW layout wherever it applies. | A/B a layout against the measured table. | debug |
| `G9_R4` | `1` | The lossless 4-bit R4 repack. `1`: IQ3_XXS / IQ3_S (not `ffn_down`). `2`: IQ2_XXS / IQ2_XS / IQ2_S too, on the shapes where it measured faster. `0`: off. | `2` on IQ2-heavy files (saves ~0.1 ms a token on GSQ IQ2_S); `0` to A/B. | default |
| `G9_MULTI` | `0` | `1` puts every matrix on the ROW layout when an MTP head is loaded (the fork's MTP setup). The default keeps the normal layout and runs the verify with the multi-column v4 / ROW kernels. | A/B against the old MTP layout. | debug |
| `G9_ROW_R` | unset (`pick_r`) | Rows a block for one-column ROW matvecs: 1, 2, 3, 4 or 8. | Kernel tuning. | debug |
| `G9_ROW_RNC` | unset (auto) | Rows a block for 2-4 column ROW matvecs: 2 or 4 (8: 2 columns at one chunk a thread, every type). Auto uses 4 unless that drops the kernel to 1 wave a SIMD while 2 rows keep 2+; 2 columns take 8 for the `G9_ROW_R8` types. | A/B the auto rule. | debug |
| `G9_ROW_R8` | 1 | 2-column ROW matvecs (MTP d1 verify, 2 server slots) at 8 rows a block for R4X / R4S / IQ4_XS / IQ2_XXS / Q2_K when a thread holds one chunk and N >= 4096. 0: the 2 / 4 auto rule. | A/B the 8-row default. | debug |
| `G9_ROW_RNC_LOG` | unset | Prints the auto rows choice (type, columns, K, VGPRs) the first time each kernel runs. | Check what the auto rule picked. | debug |
| `G9_ROW_PERSIST` | `0` | `>0`: ROW grid capped at 60 × n blocks. `<0`: the persistent-loop kernel with 60 × \|n\| blocks. | Launch-shape experiments. | experimental |
| `G9_FASTN_V` | `2` | Variant of the 2-4 column v4 fast kernel. `0`: per-column decode. `1`: decode-once with scalar loads. `2`: decode-once, scalar loads, scheduling barrier. `3` / `4`: vector loads (slower). | A/B kernel variants. | debug |
| `G9_FASTN_OLD` | unset | Runs 2-8 columns in the one-column 4-wave kernel instead of the 2-wave multi-column one. | A/B. | debug |
| `G9_V4_NT1` | unset | v4 matrices take one column a launch (no multi-column batching). | A/B multi-column against N single launches. | debug |
| `G9_V4_SPILL` | `256` | Types without a fast v4 kernel (Q4_K, Q5_K, Q6_K, Q3_K and others): a 2/3/4/8-column launch is used only when its kernel's scratch (register spill) is at most this many bytes over the one-column kernel's. The rest split into smaller launches (Q4_K / Q5_K: 3 columns become 2 + 1). `-1`: never split. | A/B the split rule. | debug |
| `G9_V4_SPILL_LOG` | unset | Prints each type's scratch at 1/2/3/4/8 columns and the allowed column counts. | Check the split rule. | debug |
| `G9_GENERIC` | unset | Uses the generic `k_mv_q8` kernel instead of the per-type fast kernels. | Correctness reference (g9-mvtest does this itself). | debug |
| `G9_WAVES` | `960` | Target waves per v4 matvec; sets the K-split of small matrices. | Tuning. | experimental |
| `G9_NO_GLU` | unset | Turns off the fused gate + up + SwiGLU ROW kernel (separate gate / up matvecs plus a SiLU kernel). | A/B. | debug |
| `G9_NO_FUSE` | unset | Turns off fusion: the fused GDN head (bf16 alpha / beta rows) and the other fused decode paths. | A/B, or a file whose fusion fails. | debug |
| `G9_PAIR` | 1 | `mv_q8_pair`: two one-column fast matvecs (same type and layout) in one launch. `0`: two launches. | A/B. | stable |
| `G9_IDS_S` | unset | Waves a block (1..8) of the grouped expert matvecs (MoE decode) instead of the G9_WAVES rule; changes the sums. `G9_IDS_LOG=1` prints their shapes and S. | Exploration. | debug |
| `G9_IDS_SS` / `G9_IDS_SL` | unset | Waves a block for the grouped expert matvecs with fewer than 9 / at least 9 superblocks a row (override G9_IDS_S for that group). | Exploration. | debug |
| `G9_IDS_RULE` | 1 | Grouped expert matvecs (any model) with fewer than 9 superblocks a row (in practice the GSQ IQ gate_up) use 3 waves a block when `G9_IDS_SS` is unset: GSQ decode +2 % and a different sum order (KLD 0.0056 vs 0.0048). `0`: the G9_WAVES rule. | A/B. | stable |
| `G9_NORM_BS` | `1024` | Block size of the fused add + RMS norm + q8 kernel: 256, 512 or 1024. | Tuning. | debug |
| `G9_NORM_PF` | 1 | Qwen only: the fused add + RMS norm + q8 kernel loads its strides before the sum of squares. Covers the 1024-thread launch only (the other block sizes keep the plain loop). `0`: the plain loop (same results). | A/B. | stable |
| `G9_GDN_PF` | 1 | Qwen GDN decode head kernel loads its state rows at kernel start (in flight during the gate and norm steps). `0`: loaded in the update step (same results). | A/B. | stable |

## Attention and KV cache

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_KV` | f16 | `q8_0` stores the KV cache as q8_0 (half the memory; needs head_dim 256 and GQA ≤ 8). Same as the `kv_q8` option. | Very long contexts (262K fits either way on 32 GB, but q8_0 leaves room). | opt-in |
| `G9_ATTNQ_Q8` | unset | With a q8_0 KV cache: MTP verify runs the query tokens through one multi-query attention launch instead of one launch a token. With k_attn_split2 it is slower: UD MTP 1 at 131K 28.5 -> 27.6, at 258K 21.8 -> 20.5 tok/s (same output). | Comparing the two verify paths. | debug |
| `G9_ATTN2` | 2 | Qwen attention (gqa 6): `2` k_attn_split2: V read 4 dims a lane, K . q by dot2 (f16 KV) / dot4 with int8 q (q8_0 KV); decode, MTP verify, --check-n, prefill groups and parallel slots share its per-row math (bit-identical). `0`: the old kernels. UD at 258K: f16 15.0 -> 18.8, q8_0 11.9 -> 20.6 tok/s; MTP 1 on q8_0 11.6 -> 21.8. | Comparing against the old kernels. | debug |
| `G9_ATTN_NCH` | 256 | Qwen attention: the most KV chunks one head is split into (1..1024; chunk length is a multiple of 32). UD at 258K tg64 (before the combine rework): 128 chunks 19.0 / 20.8, 256 18.9 / 20.6, 512 17.6 / 19.1, 1024 15.4 / 16.4 tok/s (f16 / q8_0 KV); other values change the summation order, so the text can differ from the default. | Tuning the split. | debug |
| `G9_ATTN_CW` | 4 | Qwen attention combine, launches of more than 48 rows (q8_0 prefill groups, MTP verify of 3+ tokens): `16` / `4` / `1` waves a 64-dim quarter block, `0` a block a row. Same output for every value. q8_0 prefill of 6288 tokens, combine kernel time: 4 waves 932 ms, a block a row 1045, 16 waves 1579. | Tuning the combine. | debug |
| `G9_ATTN_OLD` | unset | The old one-block-a-head decode attention kernel (forced automatically for other head shapes). | A/B. | debug |
| `G9_ATTN_PERTOK` | unset | MTP verify: attention one token at a time instead of the multi-query kernel. | A/B. | debug |
| `G9_ATTN_PF_OLD` | unset | Prefill: the old attention path instead of the f16 GEMM attention. | A/B. | debug |
| `G9_ATTN_PF_MB` | `512` | MiB budget for the prefill attention scores + probabilities (sets query tiles a pass). | Lower it if a long prefill runs out of memory. | opt-in |
| `G9_KV_HOST` | unset | Qwen4: `1` keeps the full K/V (and the raw indexer keys) in pinned host RAM. VRAM holds a ring of the newest rows and a cache of `G9_KV_SLOTS` selected blocks a layer; attention reads only the selected blocks. Same output as the in-VRAM path. Same as `--kv-host` / the `kv_host` option. Context up to 1,048,576 on one MI50 (24 GB host RAM at 1M). See [qwen4-long-context.md](qwen4-long-context.md). | Qwen4 contexts that do not fit in VRAM. | opt-in |
| `G9_KV_SLOTS` | `8192` | Qwen4 host KV: cached blocks a layer in VRAM (minimum 4096; one block is 4 tokens). | Tuning the host-KV cache. | debug |
| `G9_PLE_PF` | `1` | Qwen4: before each decode step, ask the kernel to read the n-gram table rows the step needs (`madvise(MADV_WILLNEED)`), so a row that has left the page cache is read in parallel. `0` skips the call. Same output. | ZFS hosts, or any host where `madvise` is slow and RAM holds the table (11.5 GB for UD-Q4_K_XL): `0` gave +2 to 5 % decode there (found by wlatic in PR 14). Keep `1` if RAM is tight: a table that has left RAM then costs up to 5 ms a token. | opt-in |
| `G9_QSA` | `1` | Qwen4: `0` turns off the QSA block selection past 2051 tokens (the old behaviour: long prompts stop with an error). | A/B. | debug |
| `G9_QSA_QG` | `64` | Qwen4 QSA prefill: query tokens scored and selected per group. | Tuning prefill memory. | debug |

## Prefill (GEMM path)

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_PCHUNK` | `1024` (halved until it fits) | Prefill chunk in tokens. Set exactly, there is no automatic shrink. `0` or ≤ 5 turns off GEMM prefill. | Memory-tight setups, or chunk-size experiments. | opt-in |
| `G9_PF_MIN` | `26` | Prompts (or prompt pieces) shorter than this many tokens prefill with forward_n chunks (~16 ms a token) instead of the GEMM path, which converts every weight to int8 first and has a ~0.42 s floor. The two cross at 24-26 tokens on UD and Q4_K_M. `0`: always GEMM. | Tune the short-prompt cutover. | default |
| `G9_GEMM_I8` | on | `0` turns off the int8 (dot4) GEMM and uses fp16 dequant + rocBLAS. | A/B, or a type the int8 path gets wrong. | debug |
| `G9_GEMM_V3` | on | Int8 GEMM groups whose types all have a per-superblock scale (the 256-weight K-quants and IQ types) keep int8 per-16 sub-scales plus one fp32 scale a superblock instead of fp32 per-16 scales (less to write while converting weights, less to read in the GEMM). `0`: the fp32 per-16 path. | A/B. | debug |
| `G9_MMQ_LD` | 1 | Int8 prefill GEMMs (k_mmq, k_mmq3): every global load of a 128-k slice (weights, activations, scales) is issued before the LDS stores; the copy loops waited on each load in turn (~9 dependent round trips a step). Qwen UD pp512 299.8 -> 316.5 tok/s alone (3 rounds). Same results. `0`: the copy loops. | A/B. | stable |
| `G9_MMQ_SWZ` | 1 | Int8 prefill GEMMs: 1-D grid with the token tiles fastest, so the resident blocks share weight rows (weights read ~once from HBM a GEMM instead of once a token tile). With `G9_MMQ_LD`: Qwen UD pp512 299.8 -> 329.6, pp8192 +9-10 % (3 / 2 rounds). Same results. `0`: row tiles fastest. | A/B. | stable |
| `G9_Q8W_STG` | 1 | Int8 GEMM weight conversion (k_q8w): a block first stages its ggml blocks (R4: superblocks) in LDS, one load a word, then decodes from LDS (each of the 8 threads of a superblock read all of it before, and v4 matrices went through a 64-bit division a word into scratch). Qwen UD pp512 dequant 205 -> 149 ms (G9_GEMM_PROF), pp512 329.5 -> 335.4 tok/s (3 rounds). Same results. `0`: per-thread reads. | A/B. | stable |
| `G9_GEMM_NOFUSE` | unset | Does not group the matrices that share an input (q/k/v, gate/up) into one GEMM call. | A/B. | debug |
| `G9_GEMM_OUT` | unset | `f32`: fp32 GEMM output (also turns off grouping). | Precision checks. | debug |
| `G9_GEMM_NT` | unset | fp16 path: weights as [N][K] (T,N GEMM) instead of [K][N]. | A/B. | debug |
| `G9_GEMM_SYNC` | unset | Turns off the dequant / GEMM two-stream pipeline (serialises them). | A/B. | debug |
| `G9_GEMM_PROF` | unset | Prints a prefill time split (dequant vs GEMM); serialises like `G9_GEMM_SYNC`. | Profiling. | debug |
| `G9_DQ_UNTILED` | unset | The untiled dequant kernel for every type (Q3_K always uses it). | A/B, correctness. | debug |
| `G9_GDN_PF_OLD` | unset | Prefill: the old GDN recurrence kernel. | A/B. | debug |

## Inkling 2 Mini

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_INK_CHECK` | unset | On the first token of a sequence, runs each selected expert alone (`mv_q8`, one launch each) next to the grouped launch (`mv_q8_ids`) and prints the max difference of the gate_up and down outputs for every layer and slot. Syncs the host. | Checking the grouped expert kernels on a new file or type. Expected 0 except where `G9_IDS_RULE` changes the wave count (GSQ IQ gate_up): there small float differences from the other sum order (`G9_IDS_RULE=0` for 0). | debug |
| `G9_INK_UB` | 1024 | The most tokens an Inkling forward takes: the prompt chunk in g9-gen and g9-server and the --prefill chunk in g9-kld. Larger chunks fill the MoE items (rows of an expert) and the attention grid; every chunk size gives the same logits (UD 4ch prefill KLD identical at 128 .. 2048). UD prefill 1.5K / 6.2K tok/s (3 rounds, before k_attn_pf): 128 424 / 440, 256 500 / 522, 512 533 / 558, 1024 565 / 577, 2048 587 / 594; g9-gen VRAM 18.3 / 18.6 / 19.2 / 20.4 / 23.0 GB (logits then a row a token). 1 = the prompt token by token through the decode path. | Prefill speed against VRAM (2048: +3-4 %, +2.6 GB); comparing prefill with decode (1: close but not identical logits, other kernels and sum orders). | tuning |
| `G9_INK_MOE_LOOP` | unset | Inkling prefill: the experts one launch each (mv_q8 multi-column) instead of the grouped item launch. | Checking mv_q8_items on a new file or type (the KLD must not change). | debug |
| `G9_GRAPH` | 1 | Decode steps as captured hipGraphs, replayed each token (src/core/dgraph.h; one graph a batch size and kernel variant; per-token values in a device step struct). All engines that use it (Inkling so far). `0`: plain launches. | A/B, debugging. See docs/dev/decode-graphs.md. | stable |
| `G9_INK_GRAPH` | 1 | Inkling only: as `G9_GRAPH` (either at 0 turns Inkling decode graphs off). `G9_INK_CHECK` turns it off. | A/B. | stable |
| `G9_INK_MVMULTI` | 1 | Inkling decode: the fp32 matvecs that share an input in one launch (k_mv_f32_multi). `0`: a launch each. | A/B. | stable |
| `G9_INK_SMALL` | 1 | Inkling decode: k_ctl_out16 (16 outputs a 64-thread block) for the loop controls. `0`: k_ctl_out (same results). | A/B. | stable |
| `G9_INK_FUSE` | 1 | Inkling decode merged launches: q + gate and k + v matvec pairs, k_kvqr, attention writing the q8_1 input of attn_output. `0`: separate launches (same results). | A/B. | stable |
| `G9_INK_CONVF` | 1 | Inkling decode: post convs computed inside the next depth-mix dot kernel. `0`: separate k_conv launches (same results). | A/B. | stable |
| `G9_INK_MOESF` | 1 | Inkling decode: the expert sum computed by the next depth-mix blocks with the post conv (no k_moe_sum launch). Needs `G9_INK_CONVF` on (off with it). `0`: k_moe_sum (same results). | A/B. | stable |
| `G9_ATT_SPLIT` | 8 | Inkling decode attention: blocks a head once the context passes `G9_ATT_SMIN` keys (default 2048; chosen on the host, a second decode graph); the last block merges. Changes the sums past the threshold (KLD at 16K 0.003335 -> 0.003428); shorter contexts run the unsplit kernel. UD decode at 12K +7 %. `1`: off. | A/B. | stable |
| `G9_ATT_SMIN` | 2048 | Inkling decode: the key count past which `G9_ATT_SPLIT` splits a head (full-attention layers; SWA layers only when the window is larger). Decode only (one token a forward). | Tuning the split threshold. | tuning |
| `G9_INK_KV` | f16 | Inkling: `q8_0` stores the KV cache as q8_0 (int8 + an f16 scale a 32 values: ~0.53x the f16 bytes). Same as `--kv q8_0` in g9-gen / g9-server. KLD UD 4ch 0.006276 (f16 0.005823), 16K 0.003967 (f16 0.003428), GSQ 16K 0.003618 (int8 q.k). UD decode 12K +3 % (69.5 vs 67.4 avg), short unchanged. | Long contexts, or more context in the same VRAM. | opt-in |
| `G9_INK_KV_DOT` | f32 | With the q8_0 Inkling KV cache: `int8` quantizes q too and sums with sdot4 (KLD 4ch 0.005826, 16K 0.004110; short decode -2 %, 12K +2 %). Default: q.k in f32 on the int8 K. | A/B. | tuning |
| `G9_INK_MMQ` | 1 | Inkling prefill: NVFP4 / Q8_0 expert matrices through the MMQ kernel (weights decoded once an item of up to `G9_MMQ_NC` rows of one expert). UD prefill +5 % (1.5K 369 -> 387, 6.2K 372 -> 391 tok/s). Changes the sums: UD 4ch prefill KLD 0.005855 / 96.37 % (0.005823 / 97.35 %), 16K 0.003388. Other expert types (GSQ IQ) keep the items kernel. `0`: the items kernel. | A/B. | stable |
| `G9_MMQ_NC` | 16 | MMQ rows (tokens) an item: 8, 16, 32 or 64. Measured UD prefill: 16 best, 8 -2 %, 32 -5 %, 64 -16 %. Same results for every value. | Tuning. | tuning |
| `G9_INK_DMMQ` | 1 | Inkling prefill: the dense Q8_0 / NVFP4 projections (attention q / gate / k / v / output, the logits) through the MMQ kernel, one matrix with items of up to `G9_MMQ_NC` token rows (the 8-column matvec read each weight 16 times a 128-token chunk). UD prefill 1.5K 387 -> 409, 6.2K 395 -> 423 tok/s (3 rounds). Changes the sums: UD 4ch prefill KLD 0.005916 / 96.18 % (0.005855 / 96.37 %). ROW (K-quant) and float projections keep their kernels. `0`: the matvec. | A/B. | stable |
| `G9_INK_PFA` | 1 | Inkling prefill attention (f16 cache, 3 q heads a kv head): k_attn_pf, a block 8 tokens of a kv head, 32-key tiles of K and V through LDS shared by its 3 q heads, q.k in f16 dot2 (attnlab: 2.3x / 3.5x the k_attn grid at 128 / 512 tokens, SWA; 2.4x / 3.9x full at 6K). UD prefill 1.5K 566 -> 656, 6.2K 578 -> 767 tok/s (chunk 1024, 3 rounds). Changes the sums (q rounded to f16): UD 4ch prefill KLD 0.005701 / 96.67 % (0.005916 / 96.18 %). q8_0 cache: k_attn. `0`: k_attn (grid H x T). | A/B. | stable |
| `G9_INK_MOE_DEV` | 1 | Inkling prefill MoE with MMQ for both expert matrices: rows and items built on the device (k_moe_group), the kernels launched for the most rows / items a chunk can have; no ids readback and stream sync a layer. Same logits (UD 4ch KLD identical); UD prefill 1.5K 422 -> 425, 6.2K 439 -> 440 tok/s (chunk 128, 3 rounds). `0`: the host build. Off with G9_INK_MMQ_CHECK. | A/B. | stable |
| `G9_INK_F32R` | 4 | Inkling prefill: rows a block of the fp32 projections (rel, sink, conv taps, router): the 8 tokens' activations read once for that many rows. Bit-identical for every value. UD prefill 1.5K 408 -> 424, 6.2K 423 -> 439 tok/s (3 rounds); 8 rows slower (391 / 405). `1`: one row a block (the old launch). | Tuning. | tuning |
| `G9_INK_F32G` | 1 | Inkling prefill: fp32 projections of 256+ rows (the relative-position r, 384) at 32+ tokens through k_gemm_f32, a 64 x 64 (tokens x rows) tile, K through LDS: each weight row read once a group of 64 tokens (k_mv_f32_blk8: of 8). Narrow ones (router 128, sink 24, conv taps) keep k_mv_f32_blk8: too few blocks (measured slower). UD prefill 1.5K 668 -> 694, 6.2K 789 -> 822 tok/s (with G9_INK_CTLG, 3 rounds). Changes the sums: KLD-gated. `0`: k_mv_f32_blk8. | A/B. | stable |
| `G9_INK_CTLG` | 1 | Inkling prefill loop control pass 1 (rank 64): k_ctl_down_g, a block a (control, 16 tokens), x / m and the 64 down rows through LDS 32 columns a step, the norms once a token (k_ctl_down4 re-read each token's x and m once a rank row and redid both norms 64 times). UD prefill 1.5K 677 -> 694, 6.2K 800 -> 822 tok/s (with G9_INK_F32G, 3 rounds). Changes the sums: KLD-gated. `0`: k_ctl_down4. | A/B. | stable |
| `G9_INK_RTBL` | 1 | Inkling prefill relative-position table: k_qr writes the clipped r, k_rtbl the table, a block a (head, 8 tokens), each bias row read once (float4) for the 8 tokens (k_qr read it once a token). Same sums: logits identical. UD prefill 1.5K 695 -> 710, 6.2K 822 -> 854 tok/s (3 rounds). `0`: k_qr's table. | A/B. | stable |
| `G9_INK_DA` | 1 | Inkling decode attention (f16 cache, 3 q heads a kv head) past `G9_INK_DA_MIN` keys: k_attn_dec, a block a (kv head, key split), each thread issuing all its K / V rows of a 64-key chunk at once (one memory round trip a chunk; k_attn waits one a 64-key step), splits 1 / 2 / 4 / 8 / 15 by key count chosen on the device (one decode graph), the last block merging them. UD tg128 (3 rounds): 786-token prompt 75.8 -> 78.9, 1.5K 74.4 -> 78.5, 6.2K 72.3 -> 76.9 tok/s, 12.4K 69.3 -> 75.3 (the build with a graph a split level). q rounded to f16 (fdot2): KLD-gated. `0`: k_attn. | A/B. | stable |
| `G9_INK_DA_MIN` | 384 | Decode steps with at most this many keys run k_attn (as fast or faster there in the engine: short prompt 84.4 vs 83.3, 319-token prompt 81.1 vs 81.0 tok/s). | Tuning. | stable |
| `G9_INK_MMQ_CHECK` | unset | Each MMQ launch again through the items kernel; prints the max difference a launch (syncs). | Checking MMQ on a new file or type (expected: rounding only, ~1e-6 relative). | debug |

## Generation tools (g9-gen, g9-server)

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_PREFILL_N` | unset | Prefill with forward_n chunks (5 tokens) instead of the GEMM path. | A/B, bit-identity checks against decode. | debug |
| `G9_PREFILL_1` | unset | g9-gen: prefill one token at a time with decode(). | Reference runs. | debug |
| `G9_MTP_PROF` | unset | g9-gen `--mtp`: GPU time a cycle by phase (draft body, draft lm_head, top-k, verify body, verify lm_head, commit + host). Syncs every phase. | Profiling MTP. | debug |
| `G9_MTP_VOCAB` | unset | g9-gen and g9-server `--mtp` (as `--draft-vocab N`): the draft head scores only token ids 0 .. N-1 (BPE merge order ≈ frequency). Rounded up to 64 on the v4 layout. A flag wins over it; it wins over a head file's `ruby.mtp.draft_vocab` ([mtp-head.md](mtp-head.md)). | Reduced-vocab draft experiments. | experimental |
| `G9_SPEC_ADAPT` | 1 on Qwen4, else 0 | g9-gen and g9-server at `--mtp 2` or more (src/core/spec_ctl.h): the speculation controller. It picks depth 1 or 2 per request from the running acceptance of the first draft (up at ≥ `G9_SPEC_UP` 0.85, down below `G9_SPEC_DOWN` 0.75) and takes prompt-lookup drafts. Output unchanged: greedy is plain decode's text, sampled keeps the distribution. `0`: fixed depth, no lookup. | Per-request speculation without picking a depth by hand. See docs/mtp-head.md. | experimental |
| `G9_NGRAM` | 3 with the controller, else 0 | The controller's prompt lookup. The tokens that followed the latest earlier occurrence of the last 4..k tokens are the drafts (up to 4). They are taken when their first token is the MTP head's draft 0 (`G9_NGRAM_AGREE=0`: always) and while the running lookup acceptance is ≥ `G9_NGRAM_GATE` (0.4; below it, one cycle in 8). Below `G9_NGRAM_FULL` (0.7), at most 2 a cycle. `0`: no lookup. | Edits, rewrites, tool calls: text the reply copies from the context. | experimental |
| `G9_SPEC_VOCAB` | 98304 with the controller | The controller's draft vocab when none is fixed (`--draft-vocab`, `G9_MTP_VOCAB`, the head file): the draft lm_head scores ids below it while under 5 % of the recent tokens are at or above it (else the full vocab: CJK text). `0`: always the full vocab. | Qwen4: +2 to +4 % on English chat / code / tools, Chinese unchanged. | experimental |
| `G9_MTP_GAP` | unset | g9-gen and g9-server `--mtp D` (as `--mtp-gap G`): adaptive depth. Draft k+1 is made only while draft k's top-1 logit leads its top-2 by ≥ the gap. A flag wins over it; it wins over a head file's `ruby.mtp.gap`. Unset with no head-file gap: 2 on Qwen3.8-27B at `--mtp 3` or more (UD-IQ3_XXS, 5 prompts: +1.0 to +4.4 % over the best fixed depth, same text), else off. | Deeper MTP without paying for unconfident drafts. | experimental |
| `G9_EDIT_CHECKPOINT` | unset | g9-server (same as `--edit-checkpoint`): a prompt's prefill also keeps a checkpoint 128 .. 255 tokens before its end, so a client that edits or replaces the last message (an agent re-sending a long system prompt and tools with a new last turn) restores everything before it instead of reading the prompt again. Off, replies are unchanged; on, Qwen4's greedy text can differ in a few tokens, because prefill is split at the checkpoint. When the replaced message is longer than about 128 tokens, nothing is reused and the prompt is read as usual. By @AIndoria (#17). | Agents that edit or replace the last message of a long prompt. | opt-in |
| `G9_SYS_CHECKPOINT` | unset | g9-server, Qwen models (same as `--sys-checkpoint`): a prompt's prefill also keeps a checkpoint where the system prompt and tools end (found by rendering the chat template again with the first other message changed; only when that part is at least 256 tokens). A new conversation with the same system prompt and tools then restores there and reads only its own messages, even when its first message is long. Off, replies are unchanged; on, Qwen4's greedy text can differ in a few tokens from an unsplit prefill, because prefill is split at that point; every request with that system prompt splits there, so a restored reply equals a cold one on the same server. Text prompts only. Works with `G9_EDIT_CHECKPOINT`. | Agents and apps that start many conversations with one long system prompt and tool list. | opt-in |
| `G9_CHAT_RESUME_MB` | 0 (off) | g9-server, Qwen models (same as `--chat-resume MB`): pinned host RAM, in MB, for conversations a slot lets go. When a request leaves a slot's conversation, the slot's checkpoints past the shared part (normally the end of that conversation's last prompt) are copied to host RAM with the KV rows they need. A later request that continues the conversation restores them on any slot instead of reading the whole conversation again. The least recently used conversation goes first when the budget is spent; pinned memory is taken in 32 MB chunks as needed and kept (at most the budget). Each kept conversation costs its KV rows plus one recurrent state a checkpoint (the server logs both sizes). For example about 1.4 GB for a 16K-token Qwen3.8-27B conversation and about 0.8 GB for a 26K-token Qwen4 one; size the budget for the number of chats you switch between, since the oldest is dropped first. Off with `--kv-host`, a layer or tensor split, or image prompts. Replies are unchanged: a resumed request reads the same tokens from the same point as it would have on its own slot. | Several chats (or agents) taking turns on fewer slots. | opt-in |
| `G9_CHAT_RESUME_MIN` | 512 | g9-server with `G9_CHAT_RESUME_MB`: keep a conversation only when its checkpoint holds at least this many tokens past what the new request shares with it (short ones are cheap to read again). | Tuning. | experimental |
| `G9_SYS_CHECKPOINT_LOG` | unset | g9-server with `G9_SYS_CHECKPOINT`: log where each prompt's system part ends and how long finding it took. | Checking the boundary. | debug |
| `G9_WARMUP` | 1 | g9-server (Qwen models): a dummy prefill at load, so the first request pays no one-time kernel loading. `0` skips it. | Faster load. | user |
| `G9_SSE_PING` | 15 | g9-server, streamed replies: seconds of silence (a long prompt being read, or waiting behind another request) before an SSE comment line is sent, so clients do not time out. `0` off. | A client that dislikes comment lines. | user |
| `G9_NO_SMTP` | unset | g9-server: no sampled MTP when temperature > 0 (plain sampling instead). | A/B. | debug |
| `G9_SRV_PROF` | unset | g9-server: each request log line adds the plain decode steps since the last one (mean width, ms a step in decode / pick / emit). Syncs after every decode step. | Profiling the slot scheduler. | debug |
| `G9_VRAM_LIMIT_GB` | unset | g9-gen / g9-server: set the rest of the card aside first, so it behaves like an N GB card (GiB, like a card's nominal size); the fit check and every allocation then see only N GB. | Testing 16 GB cards on a 32 GB one. | test |
| `G9_TOOL_GRAMMAR` | 1 | g9-server, requests with tools (`tool_choice` auto): the template's tool-call grammar on the sampler, so a call can only name one of the request's tools and is well formed. `0`: off. | A/B, or if a client relies on free-form calls. | on |
| `G9_VISION_GPU` | unset (CPU) | g9-server with `--mmproj` (Qwen4, Qwen3.8): where the image and video encoder runs. Unset or `0`: the CPU (the 2.0 default). `1`: always the GPU (needs a build with `-DGGML_HIP=ON`, as the Docker image is; 2-9x faster per image, but its replies are worded differently from the CPU encoder's and it is not yet checked numerically). `auto`: the GPU when, after the model is loaded, the free VRAM holds the projector file plus about 2 GB, else the CPU with a note in the log. See [qwen4-vision.md](qwen4-vision.md). | GPU: time to first token on an image 4 to 15 times shorter (MI50, 512² to 1080p). | default |
| `G9_VISION_FA72` | unset | With the encoder on the GPU: gfx906 Flash Attention kernel for the encoder's head size 72 on large images (4096+ patches). | A few % off image encoding. | opt-in |
| `G9_NO_TOPK` | unset | Sampler: no GPU top-k shortcut (the full vocabulary goes to the host). | Sampler correctness checks. | debug |

## Two GPUs

See [multi-gpu.md](multi-gpu.md). With Docker, pass them with `-e`.

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_SPLIT` | unset | Layer split: `far,home` or `far,home:K`. Card `far` holds layers 0 to K-1, card `home` the rest and the output head; without `K` Ruby picks it from the free memory of both cards. Replies are identical to one card. Qwen3.8 and Qwen4. | Two cards: a model or context that does not fit one, long prompts, several chats at once. Two 16 GB cards. | opt-in |
| `G9_TSPLIT` | unset | Tensor split: `a,b`, half of every layer on each card, the halves added after each layer. Qwen3.8-27B only (refused on Qwen4 in 2.0: replies under several slots differed from solo ones, and one slot was slower than one card). No separate MTP head file; at most 4 slots. Excludes `G9_SPLIT`. | Faster single-chat decode on Qwen3.8-27B with two cards. | opt-in |
| `G9_SPLIT_PIPE` | `1` | Layer split with 2 or more active requests: two groups in flight, so both cards work at once. `0`: off. | A/B only. | default |
| `G9_PIPE_STEPS` | `16` | Decode steps one pipelined call runs before it returns. | Tuning. | debug |
| `G9_MOE_DEV` | on with the layer split, off on one card | Qwen4 MoE prefill: build the expert rows on the device, no readback a layer. `0` / `1` forces it. | A/B only. | default |

## Script variables (scripts/run.sh)

| Variable | Default | What it does |
|---|---|---|
| `G9_ENV` | empty | Extra `docker run` arguments, normally `-e G9_X=...` to pass the variables above into the container. |
| `G9_IMAGE` | run.sh: `mixa3607/rocm-gfx906:7.14-complete` (the Dockerfile's base); build.sh: `ruby-dev` (the Dockerfile's dev stage: toolchain plus ccache, built on first use) | The container image. build.sh needs one with cmake and ninja. |
| `G9_BUILD_IMAGE` | unset | build.sh's image, ahead of `G9_IMAGE` (e.g. run in one image, build in ruby-dev). |
| `G9_CCACHE` | 1 | build.sh: compile through ccache when the image has it (ruby-dev does); 0: off. Objects are keyed on paths relative to `G9_MOUNT`, so worktrees and fresh checkouts share them (a warm rebuild of a fresh checkout: 14 s instead of ~14 min). Binaries differ from a no-ccache build only in embedded source-path strings (relative); the GPU code is byte-identical. |
| `G9_CCACHE_DIR` | `~/.cache/ruby-ccache` | The cache directory (`G9_CCACHE_SIZE`, default 20G, caps it). |

## Kept only for A/B tests

These select an older or alternative path that measured slower or equal. They stay so a regression can be bisected without a rebuild:
- `G9_LAYOUT`, `G9_MULTI`
- `G9_FASTN_V`, `G9_FASTN_OLD`, `G9_V4_NT1`, `G9_GENERIC`
- `G9_NO_GLU`, `G9_NO_FUSE`
- `G9_ATTN_OLD`, `G9_ATTN_PERTOK`, `G9_ATTN_PF_OLD`, `G9_GDN_PF_OLD`
- `G9_GEMM_I8=0`, `G9_GEMM_NOFUSE`, `G9_GEMM_NT`, `G9_GEMM_SYNC`, `G9_DQ_UNTILED`
- `G9_PREFILL_N`, `G9_PREFILL_1`, `G9_NO_SMTP`, `G9_NO_TOPK`
- `G9_ROW_RNC`, `G9_V4_SPILL`

Any of them may be removed once the path it guards has gone a release without a regression.
