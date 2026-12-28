# Ruby environment variables

The `G9_*` variables worth knowing. The engine reads more: the rest are internal A/B and debug switches, documented where the code
reads them (`getenv` in `src/` and `tools/`). With none set you get the shipped defaults; you never need any of these for normal use.

Status:
- **default**: already set to what measured best. Change it only to compare, or for the case in "When to use it".
- **opt-in**: off by default; useful in some situations.
- **experimental**: a path still being measured. It may change or go away.
- **debug**: diagnostics, profiling or A/B arms only. Expect it to be slower.

Values are read once per process. Boolean flags turn on when they are set to anything, even `0`, unless the entry says otherwise.

In the container, pass them through `scripts/run.sh` as `G9_ENV="-e G9_X=1 -e G9_Y=2" scripts/run.sh ...`.

## Matvec layout and kernels (decode, MTP verify)

**Comparing Qwen tune tables.** Leaving `G9_TUNE` unset lets `g9-gen` look for `<model-stem>.tune` in `../tune/` and then `../../tune/` relative to the executable. Both runs can pick up the same table. Set `G9_TUNE=` (empty) for the built-in choices and `G9_TUNE=/path/to/model.tune` for the tuned run. Check the startup log for the table path and entry count. An empty setting skips the lookup silently. Thanks to [glock2how](https://github.com/G0ldd1/ruby-gfx906/discussions/2#discussioncomment-20602957) for flagging this.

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
| `G9_MV_NC6` | `1` | 5 and 6 columns of a Q8_0 matrix or a Q6_K lm head in one launch (Qwen4: MTP depth 4, two slots with two drafts each, 5 or 6 slots). `0`: split into 4 + 1 and 4 + 2, and `--mtp auto` keeps the head file's depth 3. Same output. | A/B. | debug |
| `G9_FASTN_OLD` | unset | Runs 2-8 columns in the one-column 4-wave kernel instead of the 2-wave multi-column one. | A/B. | debug |
| `G9_V4_NT1` | unset | v4 matrices take one column a launch (no multi-column batching). | A/B multi-column against N single launches. | debug |
| `G9_V4_SPILL` | `256` | Types without a fast v4 kernel (Q4_K, Q5_K, Q6_K, Q3_K and others): a 2/3/4/8-column launch is used only when its kernel's scratch (register spill) is at most this many bytes over the one-column kernel's. The rest split into smaller launches (Q4_K / Q5_K: 3 columns become 2 + 1). `-1`: never split. | A/B the split rule. | debug |
| `G9_V4_SPILL_LOG` | unset | Prints each type's scratch at 1/2/3/4/8 columns and the allowed column counts. | Check the split rule. | debug |
| `G9_GENERIC` | unset | Uses the generic `k_mv_q8` kernel instead of the per-type fast kernels. | Correctness reference (g9-mvtest does this itself). | debug |
| `G9_WAVES` | `960` | Target waves per v4 matvec; sets the K-split of small matrices. | Tuning. | experimental |
| `G9_NO_GLU` | unset | Turns off the fused gate + up + SwiGLU ROW kernel (separate gate / up matvecs plus a SiLU kernel). | A/B. | debug |
| `G9_NO_FUSE` | unset | Turns off fusion: the fused GDN head (bf16 alpha / beta rows) and the other fused decode paths. | A/B, or a file whose fusion fails. | debug |
| `G9_PAIR` | 1 | `mv_q8_pair`: two one-column fast matvecs (same type and layout) in one launch. `0`: two launches. | A/B. | default |
| `G9_IDS_S` | unset | Waves a block (1..8) of the grouped expert matvecs (MoE decode) instead of the G9_WAVES rule; changes the sums. `G9_IDS_LOG=1` prints their shapes and S. | Exploration. | debug |
| `G9_IDS_SS` / `G9_IDS_SL` | unset | Waves a block for the grouped expert matvecs with fewer than 9 / at least 9 superblocks a row (override G9_IDS_S for that group). | Exploration. | debug |
| `G9_IDS_RULE` | 1 | Grouped expert matvecs (any model) with fewer than 9 superblocks a row (in practice the GSQ IQ gate_up) use 3 waves a block when `G9_IDS_SS` is unset: GSQ decode +2 % and a different sum order (KLD 0.0056 vs 0.0048). `0`: the G9_WAVES rule. | A/B. | default |
| `G9_NORM_BS` | `1024` | Block size of the fused add + RMS norm + q8 kernel: 256, 512 or 1024. | Tuning. | debug |
| `G9_NORM_PF` | 1 | Qwen only: the fused add + RMS norm + q8 kernel loads its strides before the sum of squares. Covers the 1024-thread launch only (the other block sizes keep the plain loop). `0`: the plain loop (same results). | A/B. | default |
| `G9_WAIT_LIMIT` | `30` | Qwen4: seconds a GPU block may wait for other blocks of its launch. After that the server prints which kernel was stuck and stops. `0`: no limit. | Finding a hang. | default |
| `G9_HEALTH_STALL` | `300` | Seconds a running request may go without a new token or prompt chunk before `/health` answers 503 (`stuck`). `0`: off. | A server that hangs unnoticed | default |
| `G9_QUEUE_MAX` | `256` | Chat requests that may wait for a slot. One more is refused at once with `Retry-After` (429; 529 on the Anthropic route, 503 on Ollama's). `0`: no limit. | Clients that pile up | default |
| `G9_STOP_WAIT` | `8` | Seconds running requests get to finish after `docker stop` or Ctrl-C. The rest then end with an error. Give Docker more time too: `docker stop -t 60`. | Long replies cut by a restart | default |
| `G9_GDN_PF` | 1 | Qwen GDN decode head kernel loads its state rows at kernel start (in flight during the gate and norm steps). `0`: loaded in the update step (same results). | A/B. | default |

<a id="optional-qwen4-kernels"></a>

## Faster Qwen4 kernels

`G9_FAST` is on by default since 2.2.2. It turns on a set of faster decode kernels for seven Qwen4-35B-A3B files: UD-Q4_K_XL and UD-Q5_K_XL, and since 2.2.3 UD-Q4_K_M, UD-IQ4_XS, UD-Q3_K_XL, UD-IQ3_XXS and UD-IQ2_M. Ruby recognises them by their metadata and tensors, not by name.

| `G9_FAST` | What happens |
|---|---|
| Unset or `1` | On when the file and the setup below match |
| `0` or anything else | Off: the kernels 2.2.1 uses by default |

It stays off:

- on a row split and with `--cards`. On a layer split most of the set is on (`G9_FAST_SPLIT`)
- with `--dflash`, `G9_TUNE=FILE`, `G9_PLE`, `G9_MOE_LOOP`, `G9_MOE_FUSE` or `G9_MOE_MMQ`
- with a separate MTP head other than [the 1207 Q8_0 file](mtp-head.md), which Ruby checks by its SHA-256 at load
- when too little VRAM is free. Q5 with its built-in MTP head can need 204 MiB more

The log prints `faster Qwen4 kernels on` with the settings it added. If the file matches but the MTP head or the free VRAM doesn't, it prints `faster Qwen4 kernels off` and why. In the other cases it prints neither.

A setting you give yourself always wins, so `G9_R22_SEG=0` turns off only that one. `G9_FAST` sets `G9_R3_MOE=3`, `G9_R8_FUSE`, `G9_R9_VER`, `G9_R11_PACK` and `G9_R12_DOWN`, the three [R17 paths](#qwen4-r17-decode-paths) and all the [other decode paths](#qwen4-decode-paths) (R13, R19, R20, R22, R23, R25), `G9_MMQ_SWZ=0` for its prompt GEMMs, and on one card `G9_R27_HC` and `G9_Q6_EXACT`. It leaves out `G9_R5_ROUTER`, `G9_R6_HC`, `G9_Q6_FUSE` and `G9_Q6_STATIC_PAIR`.

The settings below come from [#53](https://github.com/G0ldd1/ruby-gfx906/pull/53) and [#58](https://github.com/G0ldd1/ruby-gfx906/pull/58). For every other model and layout they are off unless you set them. If you test one, restart the server and compare the reply hashes from [bench6.py](../bench/bench6.py) as well as the speed. The benchmark uses the second pass over six prompts and leaves out prompt processing.

| Setting | What it changes |
|---|---|
| `G9_R3_MOE=3` | Tiles the expert down projection for short batches. Use 2 for paired gate/up only or 1 for both. |
| `G9_R5_ROUTER=1` | Selects the top eight experts in parallel. |
| `G9_R6_HC=1` | Splits the hyper-connection mixer work on one card. |
| `G9_R8_FUSE=1` | Combines small attention operations. |
| `G9_R9_VER=1` | Changes the gate/up layout for 2–5 verification columns. |
| `G9_R11_PACK=1` | Repacks supported K-quant experts at load. Packed experts take precedence over R3 and R9. |
| `G9_R12_DOWN=1` | With `G9_R11_PACK=1`, stages the packed expert down projection for 2–5 columns. Other widths keep the existing path. |
| `G9_R27_HC=1` | Stream-ordered inject mixer for 1 to 3 columns. On with `G9_FAST` on one card. |
| `G9_Q6_EXACT=1` | With `G9_R11_PACK=1` on one card: fuses the experts of the all-Q6_K layers (32 to 39 of UD-Q5_K_XL) with the stock sum order and rounding, so the output does not change. On with `G9_FAST` on one card. |

Avoid combining R5 and R6 on Q5. A long rewrite stalled with both enabled. The older Q6_K fusion changed greedy output and remains disabled even with `G9_Q6_FUSE=1`. The [fixed-layout HIP launch](#q6_k-gate-and-up-projections) is a separate experiment.

## Attention and KV cache

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_KV` | f16 | The KV cache format on the Qwen models and Muse Glimmer (same as `--kv`). Muse Glimmer also takes `f16-q8_0` (only the values in 8 bits) and has no `tq4`. `q8_0` takes about half the memory. `tq4` (4-bit, since 2.2.3) takes about a quarter: use it only when you need the room, because it is less exact. | A long context, or several slots on a small card. | opt-in |
| `G9_ATTNQ_Q8` | unset | With a q8_0 KV cache: MTP verify runs the query tokens through one multi-query attention launch instead of one launch a token. With k_attn_split2 it is slower: UD MTP 1 at 131K 28.5 -> 27.6, at 258K 21.8 -> 20.5 tok/s (same output). | Comparing the two verify paths. | debug |
| `G9_ATTN2` | 2 | Qwen attention (gqa 6): `2` k_attn_split2: V read 4 dims a lane, K . q by dot2 (f16 KV) / dot4 with int8 q (q8_0 KV); decode, MTP verify, --check-n, prefill groups and parallel slots share its per-row math (bit-identical). `0`: the old kernels. UD at 258K: f16 15.0 -> 18.8, q8_0 11.9 -> 20.6 tok/s; MTP 1 on q8_0 11.6 -> 21.8. | Comparing against the old kernels. | debug |
| `G9_ATTN_NCH` | 256 | Qwen attention: the most KV chunks one head is split into (1..1024; chunk length is a multiple of 32). UD at 258K tg64 (before the combine rework): 128 chunks 19.0 / 20.8, 256 18.9 / 20.6, 512 17.6 / 19.1, 1024 15.4 / 16.4 tok/s (f16 / q8_0 KV); other values change the summation order, so the text can differ from the default. | Tuning the split. | debug |
| `G9_ATTN_CW` | 4 | Qwen attention combine, launches of more than 48 rows (q8_0 prefill groups, MTP verify of 3+ tokens): `16` / `4` / `1` waves a 64-dim quarter block, `0` a block a row. Same output for every value. q8_0 prefill of 6288 tokens, combine kernel time: 4 waves 932 ms, a block a row 1045, 16 waves 1579. | Tuning the combine. | debug |
| `G9_ATTN_OLD` | unset | The old one-block-a-head decode attention kernel (forced automatically for other head shapes). | A/B. | debug |
| `G9_ATTN_PERTOK` | unset | MTP verify: attention one token at a time instead of the multi-query kernel. | A/B. | debug |
| `G9_ATTN_PF_OLD` | unset | Prefill: the old attention path instead of the f16 GEMM attention. | A/B. | debug |
| `G9_ATTN_PF_MB` | `512` | MiB budget for the prefill attention scores + probabilities (sets query tiles a pass). | Lower it if a long prefill runs out of memory. | opt-in |
| `G9_KV_HOST` | unset | For Qwen4 on g9-server, set `G9_KV_HOST=1` (Docker `-e G9_KV_HOST=1 --ulimit memlock=-1`) to keep the full K/V (and the raw indexer keys) in pinned host RAM. VRAM holds a ring of the newest rows and a cache of `G9_KV_SLOTS` selected blocks a layer; attention reads only the selected blocks. Same output as the in-VRAM path. Requires active QSA. Host KV stays off in the dense range or with `G9_QSA=0`. Context up to 1,048,576 on one MI50 (24 GB host RAM at 1M). See [qwen4-long-context.md](qwen4-long-context.md). | Qwen4 contexts that do not fit in VRAM. | opt-in |
| `G9_KV_HOST_MOVABLE` | 0 | Qwen4 host KV: `1` keeps it out of the driver's pool of pinned memory (half of the RAM, all cards and programs). By default only what does not fit the pool is outside it, and the log says how much. The server pins that part itself (`G9_KV_HOST_PIN`). | Two engines with large host KV on one machine. | debug |
| `G9_KV_SLOTS` | 8192, or 4096 for a multi-slot Qwen4 server using host KV | Qwen4 host KV: cached blocks a layer in VRAM (minimum 4096; one block is 4 tokens). | Tuning the host-KV cache. | debug |
| `G9_ADAPTER` | unset | Qwen models: a LoRA adapter GGUF added to the weights while they load (same as `--adapter`, or `ADAPTER` in Docker). Q8_0 matrices keep their type, smaller ones become Q8_0; an adapter that would add more than 1 GB is refused. `tools/adapter/peft_to_gguf.py` converts a PEFT adapter. | An adapter trained for your coding agent. | opt-in |
| `G9_ADAPTER_BESIDE` | auto | With `G9_ADAPTER` on Qwen3.8-27B: matrices below 8 bits stay as they are and the adapter is multiplied beside them. `1`: every matrix that can; `0`: none, smaller ones become Q8_0 whatever that needs. | Tests. | opt-in |
| `G9_LORA` | unset | Comma-separated local PEFT directories, safetensors with adjacent adapter_config.json, or LoRA GGUFs. Append `:scale` to an item. Repeat `--lora PATH[:SCALE]` or `--lora-scaled PATH SCALE` on g9-server or g9-gen to replace the environment list. One card without DFlash. Cannot be combined with `--adapter`. | Stack up to eight adapters. | opt-in |
| `G9_ADAPTER_SCALE` | `1` | With `G9_ADAPTER`: how strongly the adapter is added (same as `--adapter-scale`). | A/B. | opt-in |
| `G9_DFLASH` | unset | Qwen4-35B-A3B: a DFlash2 drafter GGUF, up to 7 drafts a pass for a reply that writes alone, beside the MTP head (same as `--dflash`; needs `--mtp` on). Replies are the same as without it. One card, `--cards` or the row split; not with the layer split. | Code, edits and tool calls with one chat. | opt-in |
| `G9_DFLASH_SWITCH` | `1` | With `G9_DFLASH`: use the MTP head or DFlash2, whichever made more tokens a second lately in this reply. `0`: DFlash2 only. | A/B. | debug |
| `G9_DFLASH_LOOKUP` | `1` | With `G9_DFLASH`: take the prompt-lookup drafts when they start like the drafter's and go further. `0`: off. | A/B. | debug |
| `G9_DFLASH_W` | unset | With `G9_DFLASH`: always check this many drafts (1 to 7) instead of the number expected to pay. | A/B. | debug |
| `G9_KV_HOST_PIN` | 1 | Qwen4 host KV: the part outside the driver's pool is pinned by the server itself, as buffers registered with an io_uring (no I/O is done with it). Otherwise Linux can move those pages (low or fragmented memory), and the driver stops the GPU each time, at times for seconds. In Docker it needs `--ulimit memlock=-1` and `--security-opt seccomp=unconfined`; without them the pages stay movable and the log says why. `0`: off. Same output. | Comparing. | default |
| `G9_PLE_LOCK` | 0 | Qwen4: `1` reads the n-gram table (11.5 GB for UD-Q4_K_XL) into RAM at the start and locks it there, so no prompt waits for the disk after other programs have filled the memory. In Docker it needs `--ulimit memlock=-1`. Same output. | Machines with RAM to spare that also do other work. | opt-in |
| `G9_PLE_PF` | `1` | Qwen4: before each decode step, ask the kernel to read the n-gram table rows the step needs (`madvise(MADV_WILLNEED)`), so a row that has left the page cache is read in parallel. `0` skips the call. Same output. | ZFS hosts, or any host where `madvise` is slow and RAM holds the table (11.5 GB for UD-Q4_K_XL): `0` gave +2 to 5 % decode there (found by wlatic in PR 14). Keep `1` if RAM is tight: a table that has left RAM then costs up to 5 ms a token. | opt-in |
| `G9_PLE_AHEAD` | 1 | Qwen4: when a prompt's reading starts, a host thread asks the kernel for all its n-gram table rows at once, so rows that are not in RAM are read from the disk in parallel and ahead of the GPU. `0`: each is read when it is needed. Same output. Needs `G9_PLE_PF`. | Comparing. | default |
| `G9_QSA` | `1` | Qwen4: `0` turns off the QSA block selection past 2051 tokens (the old behaviour: long prompts stop with an error). | A/B. | debug |
| `G9_VERIFY_B` | 1 | Qwen4: a draft check reads the mixer and router weights once for all its columns, as several slots' steps do (same numbers). `0`: once a column. | A/B only. | default |
| `G9_ATTN_COLS` | 1 | Qwen4, 2 to 8 columns: a draft check's attention (short contexts, f16 KV in VRAM) runs all columns in one launch (same numbers). `0`: two launches a column. | A/B only. | default |
| `G9_GDN_COLS` | 2 | Qwen4 and Qwen3.8-27B draft checks of this many columns or more: the GDN head runs as a prompt chunk's three launches over many blocks, not one block a head (same numbers). `0`: off. | A/B only. | default |
| `G9_MV_WIDE` | 1 | 5 to 8 columns of a matrix in one launch where that measured faster, and the 2-bit types at 8 columns as 4 + 4 (same numbers). `0`: split as before. | A/B only. | default |
| `G9_MV_KQ` | 1 | Dense Q4_K and Q5_K matrices (Qwen3.8-27B Q4_K_M: `ffn_down`, `attn_gate`) use their own readers, 1 to 4 columns a launch. Same bits. One run each on one MI50: 32.7 to 33.8 tok/s, with MTP 48.8 to 54.7. | `0`: as in 2.2.2. | default |
| `G9_MV_KQ_NC` | 4 | Most columns a launch of those readers, 1 to 4. | A/B only. | debug |
| `G9_MMQK_SHARE` | 1 | Prompts, Q4_K / Q5_K / Q6_K expert matrices: four row groups of an item read its activations once, into LDS (same numbers, bit for bit). Micro-test on real Qwen4 expert tensors, 1024 tokens, time a launch against the eight-row reader: packed (`G9_R11_PACK`) Q4_K -23 %, Q5_K -43 %, Q6_K -12 to -15 %; not packed -12, -23 to -27, -17 %. The four-row reader of `G9_R23_TAIL4` is already as fast for Q5_K and faster for Q6_K down, so it stays there; Q4_K at 16 rows is -7 % against it. `0`: each row group reads them itself. | Whole prompts of 12,000 tokens, two runs each, same text: Q4 1488 / 1495 to 1674 / 1670 tok/s, Q5 1572 / 1558 to 1631 / 1622. | default |
| `G9_MV_Q4KN` | 1 | Q4_K in the v4 layout: two columns a launch with one decode of the weights (same numbers). `0`: off. | A/B only. | default |
| `G9_HC_FN` | 3 | Qwen4 draft checks of 2 up to this many columns: the hyper-connection mixer in one launch that reads each weight once (same numbers). `0`: off (norm, down and up launches). Above 3 columns the launches are faster. | A/B only. | default |
| `G9_QSA_QG` | `64` | Qwen4 QSA prefill: query tokens scored and selected per group. | Tuning prefill memory. | debug |
| `G9_QSA_RD` | `512` (`0` on `q8_0` and `tq4`) | Qwen4 prompts past 2K tokens: queries a launch of the attention kernels that keep no partial results (same numbers on f16). `0`: the older pair of kernels. | Comparing the two. | debug |
| `G9_QSA_RD_Q8` | 0 | `1`: the same kernels on a `q8_0` or `tq4` KV cache. Checked on `q8_0`: on 12K tokens it stayed inside my limits against the same KV type without it (KLD 0.0178 against 0.0183). Experimental on `tq4`, where it went over them (0.0279 against 0.0273). | A/B. | experimental |
| `G9_QSA_Q8_DOT4` | 0 | With `G9_QSA_RD_Q8`: `1` also stores the queries in 8 bits and uses the int8 dot product. This changes the numbers, and it went over my quality limits on both KV types. | A/B. | experimental |
| `G9_ATTN_PF_Q8` | 0 | Prompts of up to 4,096 tokens on a `q8_0` or `tq4` KV cache: `1` unpacks the keys and values to fp16 and runs the f16 attention on them (about 2 MB on Qwen4). This changes the numbers. Checked on `q8_0`: on 12K tokens it stayed inside my limits (KLD 0.0180 against 0.0183). Experimental on `tq4`, where it went over them (0.0280 against 0.0273). `0`: one launch a token. | A/B. | experimental |
| `G9_ATTN_PF_MAX` | `4096` | With `G9_ATTN_PF_Q8`: the prompt position up to which the q8_0 / tq4 unpack path runs (tokens; `pbase + nt <= N`). The default is where the first quality check of the path stopped, not a memory bound: the score buffers follow `G9_ATTN_PF_MB`, and only the two unpack buffers grow with the context, 512 bytes a key row. The later 12K-token check of `G9_ATTN_PF_Q8` stayed inside the limits. `0`: no cap; raise past 4096 on `q8_0` only, `tq4` was already over them at 4K. Qwen3.8-27B, two MI50s, GEMM prefill: 4007-token prompt 661.8 tok/s with the switch against 530.1 without, and prompts past 4,096 fell back to the per-token launches without it. | A/B; long prompts on a `q8_0` cache. | experimental |
| `G9_ATTN2_Q4` | 0 | Qwen4 with a `q8_0` KV cache, one token at a time in short contexts: `1` uses the int8 attention kernel of Qwen3.8-27B. No speed figure yet. | A/B. | experimental |
| `G9_QSA_SC` | `1` | Qwen4 prompts past 2K: the indexer scores without LDS (same bits). `0`: the kernel decoding uses. With host KV, against `0`: 1 % faster at 43K tokens, 2 to 3 % at 77K and 117K. | Comparing the two. | debug |
| `G9_QSA_FAST` | 1 | Qwen4 sparse-attention selection (decode, MTP verify, prompt groups): k_qsa_topk2 and k_qs_score instead of k_qsa_topk and k_qsa_score, exact equivalents (the same picks, the same bits). Rows of more than 32K blocks keep k_qsa_topk; inside a Q4 HIP graph (positions on the card) and with `G9_QSA_SC_C`, and for prompt groups with `G9_QSA_TK=1`, the kernels those choose run instead. `0`: the old kernels. | A/B. | default |
| `G9_QSA_AUDIT` | unset | With `G9_QSA_FAST`: also runs the old selection kernels every step and counts differing scores and list entries (stderr). Slow. | Checking. | debug |
| `G9_ATTN_H` | 1 | Qwen4 decode and MTP verify attention over the selected blocks: k_attn_sel_h, half a KV head's query heads a block and a verify's queries along grid y; each head's arithmetic is k_attn_sel's (same bits). `0`: k_attn_sel. | A/B. | default |
| `G9_QSV_ASM` | 1 | Qwen4 prompt attention past 2K (`G9_PF_ATT`): k_qs_v6, k_qs_v2's chunk loop as generated asm (`src/models/qwen4-35b-a3b/qsv_asm.py`, V a chunk ahead, softmax values double-buffered). Same bits. Used without a host KV map, with 2 KV heads and KB % 8 == 0, else k_qs_v2. `0`: k_qs_v2. | A/B. | default |

## Prefill (GEMM path)

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_DENSE_PACK` | 1 | Pack compatible dense feed-forward activations for multi-token verification. | Set to 0 to use the earlier path. `2`: single tokens too, where gate and up differ in type (one launch instead of two, same numbers). | default |
| `G9_DIRECT_COMBO` | 1 | Write eligible top-1 and top-2 results directly to mapped memory and compute only the final Qwen4 row when possible. | Set to 0 to disable both. | default |
| `G9_LAYER_HC` | 0 | Allow the fused Qwen4 head-combination path on eligible layer splits. | Set to 1 to opt in. | opt-in |
| `G9_Q4_FIT_CHUNK` | `1` | Qwen4 single-card, one slot with VRAM KV and no drafter reserves 1024 MiB beyond estimated prompt buffers. Set to `0` to restore 1536 MiB. | Automatic chunk sizing near the VRAM limit. | default |
| `G9_PCHUNK` | `1024` (halved until it fits) | Prefill chunk in tokens. Set exactly, there is no automatic shrink. `0` or ≤ 5 turns off GEMM prefill. | Memory-tight setups, or chunk-size experiments. | opt-in |
| `G9_PF_MIN` | `26` | Prompts (or prompt pieces) shorter than this many tokens prefill with forward_n chunks (~16 ms a token) instead of the GEMM path, which converts every weight to int8 first and has a ~0.42 s floor. The two cross at 24-26 tokens on UD and Q4_K_M. `0`: always GEMM. | Tune the short-prompt cutover. | default |
| `G9_GEMM_I8` | on | `0` turns off the int8 (dot4) GEMM and uses fp16 dequant + rocBLAS. | A/B, or a type the int8 path gets wrong. | debug |
| `G9_GEMM_V3` | on | Int8 GEMM groups whose types all have a per-superblock scale (the 256-weight K-quants and IQ types) keep int8 per-16 sub-scales plus one fp32 scale a superblock instead of fp32 per-16 scales (less to write while converting weights, less to read in the GEMM). `0`: the fp32 per-16 path. | A/B. | debug |
| `G9_MMQ_LD` | 1 | Int8 prefill GEMMs (k_mmq, k_mmq3): every global load of a 128-k slice (weights, activations, scales) is issued before the LDS stores; the copy loops waited on each load in turn (~9 dependent round trips a step). Qwen UD pp512 299.8 -> 316.5 tok/s alone (3 rounds). Same results. `0`: the copy loops. | A/B. | default |
| `G9_MMQ_SWZ` | 1 | Int8 prefill GEMMs: 1-D grid with the token tiles fastest, so the resident blocks share weight rows (weights read ~once from HBM a GEMM instead of once a token tile). With `G9_MMQ_LD`: Qwen UD pp512 299.8 -> 329.6, pp8192 +9-10 % (3 / 2 rounds). Same results. `0`: row tiles fastest (`G9_FAST` sets it for Qwen4-35B-A3B: its resident blocks then write different HBM channels, pp8192 +8 % at 190 W). | A/B. | default |
| `G9_PF_MMQ` | 1 | Int8 prefill GEMM on Q8_0 v4 weights (k_mmq<1, true, true> -> k_mmq_pf, src/kernels/mmq_pf.inc): the next 128-k slice's global loads are issued before this slice's dot4 loop and stored to LDS after it, so the L2/HBM round trip overlaps compute (2 waves a SIMD hid little). Same tiles, LDS, split-K and order: bit-identical. `0`: k_mmq<1, true, true>. | micro --prefill. | default |
| `G9_PF_ATT` | 1 | Qwen4 prompt attention past 2K, f16 KV (qwen4_qsread.inc): k_qs_e<11> / k_qs_v<4> -> k_qs_e2 / k_qs_v2. k_qs_e2 reads each key row a 64-byte line at a time (the four parts that share a line summed side by side), so a line comes from L2 once instead of four times; k_qs_v2 puts 2 dims on a lane (half2 loads) with the next 4 keys in flight. Same products, sums and order: bit-identical. Prefill only; no extra VRAM. `0`: k_qs_e<11> / k_qs_v<4>. | micro --prefill. | default |
| `G9_Q8W_STG` | 1 | Int8 GEMM weight conversion (k_q8w): a block first stages its ggml blocks (R4: superblocks) in LDS, one load a word, then decodes from LDS (each of the 8 threads of a superblock read all of it before, and v4 matrices went through a 64-bit division a word into scratch). Qwen UD pp512 dequant 205 -> 149 ms (G9_GEMM_PROF), pp512 329.5 -> 335.4 tok/s (3 rounds). Same results. `0`: per-thread reads. | A/B. | default |
| `G9_GEMM_NOFUSE` | unset | Does not group the matrices that share an input (q/k/v, gate/up) into one GEMM call. | A/B. | debug |
| `G9_GEMM_OUT` | unset | `f32`: fp32 GEMM output (also turns off grouping). | Precision checks. | debug |
| `G9_GEMM_NT` | unset | fp16 path: weights as [N][K] (T,N GEMM) instead of [K][N]. | A/B. | debug |
| `G9_GEMM_SYNC` | unset | Turns off the dequant / GEMM two-stream pipeline (serialises them). | A/B. | debug |
| `G9_GEMM_PROF` | unset | Prints a prefill time split (dequant vs GEMM); serialises like `G9_GEMM_SYNC`. | Profiling. | debug |
| `G9_DQ_UNTILED` | unset | The untiled dequant kernel for every type (Q3_K always uses it). | A/B, correctness. | debug |
| `G9_GDN_SOPT` | 1 | Qwen prompts: the GDN recurrence keeps a lane's keys and queries together in local memory and takes each token's exponential once (same bits). `0`: as before. | A/B. | default |
| `G9_QSA_TK` | 0 | Qwen4 prompts past 2K: the blocks to read are picked from one read of each score row (same picks). `0`: three reads, `1`: one; no steady gain at 16K to 100K tokens. `2`: both, compared. | A/B. | experimental |
| `G9_PLE_PIPE` | 0 | Qwen4 prompts: the next chunk's n-gram rows are gathered while this chunk runs (same rows); no steady gain. `0`: gathered when needed. | A/B. | experimental |
| `G9_GDN_PF_OLD` | unset | Prefill: the old GDN recurrence kernel. | A/B. | debug |
| `G9_GDN_SCAN2` | 1 | Qwen GDN prefill scan (state block 256, DPP on): k_gdn_pf_scan_c2, the old kernel's math in the same order in fewer instructions (exp(g) once a token, k and q staged lane-major, the DPP adds folded, a full 8-token chunk unrolled). Goes before `G9_GDN_SOPT`, which does the first two of these. Bit-identical output and state. `0`: k_gdn_pf_scan_c (with `G9_GDN_SOPT`). | A/B. | default |
| `G9_GDN_PRE3_AB` | 1 | Qwen GDN prefill (k_gdn_pf_pre3): the alpha / beta dots read each weight row once for a block's 8 tokens, the q8_1 rows staged in LDS. Q8_0 alpha / beta weights; BF16 and F32 ones (`G9_GDN_PRE3_BF`) already read each row once. Same bits. `0`: one dot at a time. | A/B. | default |
| `G9_HC_PQ` | 1 | Qwen4 prompt chunks, int8 GEMM path: the hc mixers write the next GEMM's int8 rows and scales themselves, so its k_qx launches go. Same bits. Decode, verify and row splits unchanged. `0`: k_hc_post_norm / k_hc_mix and k_qx. | A/B. | default |
| `G9_PF_ASM` | 1 | k_mmq_pf (`G9_PF_MMQ`) with its k loop as one generated inline-asm block (`src/kernels/mmq_pf_asm.py`): the same arithmetic per output, scheduled so LDS and global loads overlap the dot4s. Bit-identical. `0`: the compiled loop. | A/B. | default |
| `G9_TAIL4_WB` | 4 | k_r23_tail4 (`G9_R23_TAIL4`): waves a block; an item's 4 row groups share one CU's scalar cache for the token columns. `1`: a wave a block. Same bits. | A/B. | default |
| `G9_TAIL4_ASM` | 1 | k_r23_tail4, Q4_K and Q5_K: the token loop as generated inline asm (`src/kernels/tail4_asm.py`) that loads the next 2 tokens' q8_1 words while 2 compute. Same bits. `0`: the C++ loop. | A/B. | default |
| `G9_MOE_GLUE` | 1 | Qwen4 prompt chunks: the router GEMM on 64 x 64 tiles, the expert row offsets by a wave scan, routing a wave a token and the expert sum in float4. Same bits (an expert's rows in atomic order, as before). `0`: the old kernels. | A/B. | default |
| `G9_HC_MIX4` | 1 | With `G9_HC_PQ`, 4 hc streams: k_hc_mix_pq4, every stream's loads issued before the sums. Same bits. `0`: k_hc_mix_pq. | A/B. | default |
| `G9_GDN_SCAN9` | 1 | With `G9_GDN_SCAN2`: k_gdn_pf_scan_c9, every full 8-token chunk as one generated asm block (`src/models/qwen3.8-27b/scan9_asm.py`; two LDS buffers, one barrier a chunk, no bank conflicts), the same instructions per step. Same bits. `0`: k_gdn_pf_scan_c2. | A/B. | default |
| `G9_MMQ_SG` | 1 | Q8_0 v4 prompt GEMMs with N >= 2048 and no split-K (with `G9_PF_MMQ` and `G9_PF_ASM`): k_mmq_sg, lane = row and the activations in SGPRs, no LDS (`src/kernels/mmq_sg_asm.py`). k_mmq_pf's arithmetic per output, same bits; less energy per output, so faster at a power cap. `0`: k_mmq_pf. | A/B. | default |

## Inkling 2 Mini

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| G9_INK_GROUP_MASK | 0 | Inkling batched decode, 2 to 8 writers. Exact values 1 group gate/up, 2 down, 3 both. Other values disable reuse. | NVFP4 and Q8_0 with 8 of 128 experts. | opt-in |
| G9_INK_GROUP | auto | Optional group size 2 or 4. Other values use pairs for two writers and up to four otherwise. | Requires grouping enabled. | debug |
| `G9_INK_CHECK` | unset | On the first token of a sequence, runs each selected expert alone (`mv_q8`, one launch each) next to the grouped launch (`mv_q8_ids`) and prints the max difference of the gate_up and down outputs for every layer and slot. Syncs the host. | Checking the grouped expert kernels on a new file or type. Expected 0 except where `G9_IDS_RULE` changes the wave count (GSQ IQ gate_up): there small float differences from the other sum order (`G9_IDS_RULE=0` for 0). | debug |
| `G9_INK_UB` | 1024 | The most tokens an Inkling forward takes: the prompt chunk in g9-gen and g9-server and the --prefill chunk in g9-kld. Larger chunks fill the MoE items (rows of an expert) and the attention grid; every chunk size gives the same logits (UD 4ch prefill KLD identical at 128 .. 2048). UD prefill 1.5K / 6.2K tok/s (3 rounds, before k_attn_pf): 128 424 / 440, 256 500 / 522, 512 533 / 558, 1024 565 / 577, 2048 587 / 594; g9-gen VRAM 18.3 / 18.6 / 19.2 / 20.4 / 23.0 GB (logits then a row a token). 1 = the prompt token by token through the decode path. | Prefill speed against VRAM (2048: +3-4 %, +2.6 GB); comparing prefill with decode (1: close but not identical logits, other kernels and sum orders). | debug |
| `G9_INK_MOE_LOOP` | unset | Inkling prefill: the experts one launch each (mv_q8 multi-column) instead of the grouped item launch. | Checking mv_q8_items on a new file or type (the KLD must not change). | debug |
| `G9_GRAPH` | 1 | Decode steps as captured hipGraphs, replayed each token (src/core/dgraph.h; one graph a batch size and kernel variant; per-token values in a device step struct). All engines that use it (Inkling so far). `0`: plain launches. | A/B, debugging. See docs/dev/decode-graphs.md. | default |
| `G9_INK_GRAPH` | 1 | Inkling only: as `G9_GRAPH` (either at 0 turns Inkling decode graphs off). `G9_INK_CHECK` turns it off. | A/B. | default |
| `G9_INK_MVMULTI` | 1 | Inkling decode: the fp32 matvecs that share an input in one launch (k_mv_f32_multi). `0`: a launch each. | A/B. | default |
| `G9_INK_SMALL` | 1 | Inkling decode: k_ctl_out16 (16 outputs a 64-thread block) for the loop controls. `0`: k_ctl_out (same results). | A/B. | default |
| `G9_INK_FUSE` | 1 | Inkling decode merged launches: q + gate and k + v matvec pairs, k_kvqr, attention writing the q8_1 input of attn_output. `0`: separate launches (same results). | A/B. | default |
| `G9_INK_CONVF` | 1 | Inkling decode: post convs computed inside the next depth-mix dot kernel. `0`: separate k_conv launches (same results). | A/B. | default |
| `G9_INK_MOESF` | 1 | Inkling decode: the expert sum computed by the next depth-mix blocks with the post conv (no k_moe_sum launch). Needs `G9_INK_CONVF` on (off with it). `0`: k_moe_sum (same results). | A/B. | default |
| `G9_ATT_SPLIT` | 8 | Inkling decode attention: blocks a head once the context passes `G9_ATT_SMIN` keys (default 2048; chosen on the host, a second decode graph); the last block merges. Changes the sums past the threshold (KLD at 16K 0.003335 -> 0.003428); shorter contexts run the unsplit kernel. UD decode at 12K +7 %. `1`: off. | A/B. | default |
| `G9_ATT_SMIN` | 2048 | Inkling decode: the key count past which `G9_ATT_SPLIT` splits a head (full-attention layers; SWA layers only when the window is larger). Decode only (one token a forward). | Tuning the split threshold. | debug |
| `G9_INK_KV` | f16 | Inkling: `q8_0` stores the KV cache as q8_0 (int8 + an f16 scale a 32 values: ~0.53x the f16 bytes). Same as `--kv q8_0` in g9-gen / g9-server. KLD UD 4ch 0.006276 (f16 0.005823), 16K 0.003967 (f16 0.003428), GSQ 16K 0.003618 (int8 q.k). UD decode 12K +3 % (69.5 vs 67.4 avg), short unchanged. | Long contexts, or more context in the same VRAM. | opt-in |
| `G9_INK_KV_DOT` | f32 | With the q8_0 Inkling KV cache: `int8` quantizes q too and sums with sdot4 (KLD 4ch 0.005826, 16K 0.004110; short decode -2 %, 12K +2 %). Default: q.k in f32 on the int8 K. | A/B. | debug |
| `G9_INK_MMQ` | 1 | Inkling prefill: NVFP4 / Q8_0 expert matrices through the MMQ kernel (weights decoded once an item of up to `G9_MMQ_NC` rows of one expert). UD prefill +5 % (1.5K 369 -> 387, 6.2K 372 -> 391 tok/s). Changes the sums: UD 4ch prefill KLD 0.005855 / 96.37 % (0.005823 / 97.35 %), 16K 0.003388. Other expert types (GSQ IQ) keep the items kernel. `0`: the items kernel. | A/B. | default |
| `G9_MMQ_K` | 1 | K-quant and IQ3 expert matrices through MMQ in prefill. Inkling IQ3 uses the items matvec's integer scale and split-K reduction order. Dense Inkling projections are controlled separately. `0`: the items matvec. | A/B. | default |
| `G9_MMQ_NC` | 16 | MMQ rows (tokens) an item: 8, 16, 32 or 64. Measured UD prefill: 16 best, 8 -2 %, 32 -5 %, 64 -16 %. Same results for every value. | Tuning. | debug |
| `G9_INK_DMMQ` | 1 | Inkling prefill: the dense Q8_0 / NVFP4 projections (attention q / gate / k / v / output, the logits) through the MMQ kernel, one matrix with items of up to `G9_MMQ_NC` token rows (the 8-column matvec read each weight 16 times a 128-token chunk). UD prefill 1.5K 387 -> 409, 6.2K 395 -> 423 tok/s (3 rounds). Changes the sums: UD 4ch prefill KLD 0.005916 / 96.18 % (0.005855 / 96.37 %). ROW (K-quant) and float projections keep their kernels. `0`: the matvec. | A/B. | default |
| `G9_INK_PFA` | 1 | Inkling prefill attention (f16 cache, 3 q heads a kv head): k_attn_pf, a block 8 tokens of a kv head, 32-key tiles of K and V through LDS shared by its 3 q heads, q.k in f16 dot2 (attnlab: 2.3x / 3.5x the k_attn grid at 128 / 512 tokens, SWA; 2.4x / 3.9x full at 6K). UD prefill 1.5K 566 -> 656, 6.2K 578 -> 767 tok/s (chunk 1024, 3 rounds). Changes the sums (q rounded to f16): UD 4ch prefill KLD 0.005701 / 96.67 % (0.005916 / 96.18 %). q8_0 cache: k_attn. `0`: k_attn (grid H x T). | A/B. | default |
| `G9_INK_MOE_DEV` | 1 | Inkling prefill MoE with MMQ for both expert matrices: rows and items built on the device (k_moe_group), the kernels launched for the most rows / items a chunk can have; no ids readback and stream sync a layer. Same logits (UD 4ch KLD identical); UD prefill 1.5K 422 -> 425, 6.2K 439 -> 440 tok/s (chunk 128, 3 rounds). `0`: the host build. Off with G9_INK_MMQ_CHECK. | A/B. | default |
| `G9_INK_F32R` | 4 | Inkling prefill: rows a block of the fp32 projections (rel, sink, conv taps, router): the 8 tokens' activations read once for that many rows. Bit-identical for every value. UD prefill 1.5K 408 -> 424, 6.2K 423 -> 439 tok/s (3 rounds); 8 rows slower (391 / 405). `1`: one row a block (the old launch). | Tuning. | debug |
| `G9_INK_F32G` | 1 | Inkling prefill: fp32 projections of 256+ rows (the relative-position r, 384) at 32+ tokens through k_gemm_f32, a 64 x 64 (tokens x rows) tile, K through LDS: each weight row read once a group of 64 tokens (k_mv_f32_blk8: of 8). Narrow ones (router 128, sink 24, conv taps) keep k_mv_f32_blk8: too few blocks (measured slower). UD prefill 1.5K 668 -> 694, 6.2K 789 -> 822 tok/s (with G9_INK_CTLG, 3 rounds). Changes the sums: KLD-gated. `0`: k_mv_f32_blk8. | A/B. | default |
| `G9_INK_CTLG` | 1 | Inkling prefill loop control pass 1 (rank 64): k_ctl_down_g, a block a (control, 16 tokens), x / m and the 64 down rows through LDS 32 columns a step, the norms once a token (k_ctl_down4 re-read each token's x and m once a rank row and redid both norms 64 times). UD prefill 1.5K 677 -> 694, 6.2K 800 -> 822 tok/s (with G9_INK_F32G, 3 rounds). Changes the sums: KLD-gated. `0`: k_ctl_down4. | A/B. | default |
| `G9_INK_RTBL` | 1 | Inkling prefill relative-position table: k_qr writes the clipped r, k_rtbl the table, a block a (head, 8 tokens), each bias row read once (float4) for the 8 tokens (k_qr read it once a token). Same sums: logits identical. UD prefill 1.5K 695 -> 710, 6.2K 822 -> 854 tok/s (3 rounds). `0`: k_qr's table. | A/B. | default |
| `G9_INK_DA` | 1 | Inkling decode attention (f16 cache, 3 q heads a kv head) past `G9_INK_DA_MIN` keys: k_attn_dec, a block a (kv head, key split), each thread issuing all its K / V rows of a 64-key chunk at once (one memory round trip a chunk; k_attn waits one a 64-key step), splits 1 / 2 / 4 / 8 / 15 by key count chosen on the device (one decode graph), the last block merging them. UD tg128 (3 rounds): 786-token prompt 75.8 -> 78.9, 1.5K 74.4 -> 78.5, 6.2K 72.3 -> 76.9 tok/s, 12.4K 69.3 -> 75.3 (the build with a graph a split level). q rounded to f16 (fdot2): KLD-gated. `0`: k_attn. | A/B. | default |
| `G9_INK_DA_MIN` | 384 | Decode steps with at most this many keys run k_attn (as fast or faster there in the engine: short prompt 84.4 vs 83.3, 319-token prompt 81.1 vs 81.0 tok/s). | Tuning. | default |
| `G9_INK_MMQ_CHECK` | unset | Each MMQ launch again through the items kernel; prints the max difference a launch (syncs). | Checking MMQ on a new file or type (expected: rounding only, ~1e-6 relative). | debug |

## Muse Glimmer

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_DFL_COMPACT` | 1 | Compact DFlash-2 body and head, packing only the drafted rows. | A/B. | default |

## NemoChonk and Nemotron Cascade-3

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_CASCADE_GEMM` | 0 | Cascade-3: the faster prompt kernels for runs of 16 tokens and more. They round differently from decode. | 0: every prompt row bit for bit as decode computes it. | opt-in |
| `G9_NEMO_UB` | 512 | NemoChonk: prompt tokens a pass, 64 to 1,024. Above 64 the faster prompt kernels run. A nearly full card uses smaller passes by itself. | 64: the prompt kernels up to 2.2.4, which use about 0.7 GB less. | default |
| `G9_GEMM_SKINNY` | 0 | Any model: `1` reads a few prompt tokens at a time with fused kernels, from [#114](https://github.com/G0ldd1/ruby-gfx906/pull/114). | New, no gain measured yet. | optional |

## Generation tools (g9-gen, g9-server)

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_LOGIT_HASH` | off | For Qwen, set to `1` with `g9-gen --check-n` to print one hash over all decode logit rows. | Compare runs with the same model, prompt and settings. | debug |
| `G9_PREFILL_N` | unset | Prefill with forward_n chunks (5 tokens) instead of the GEMM path. | A/B, bit-identity checks against decode. | debug |
| `G9_PREFILL_1` | unset | g9-gen: prefill one token at a time with decode(). | Reference runs. | debug |
| `G9_MTP_PROF` | unset | g9-gen `--mtp`: GPU time a cycle by phase (draft body, draft lm_head, top-k, verify body, verify lm_head, commit + host). Syncs every phase. | Profiling MTP. | debug |
| `G9_MTP_FILL` | 1 | Prompts and lookup runs with MTP loaded: the draft head only writes its cache rows for tokens nobody drafts from. `0`: it runs its whole layer. Replies and drafts are the same. | Comparison. | on |
| `G9_MTP_VOCAB` | unset | g9-gen and g9-server `--mtp` (as `--draft-vocab N`): the draft head scores only token ids 0 .. N-1 (BPE merge order ≈ frequency). Rounded up to 64 on the v4 layout. A flag wins over it; it wins over a head file's `ruby.mtp.draft_vocab` ([mtp-head.md](mtp-head.md)). | Reduced-vocab draft experiments. | experimental |
| `G9_SPEC_ADAPT` | 1 on Qwen4, else 0 | g9-gen and g9-server at `--mtp 2` or more (src/core/spec_ctl.h): the speculation controller. It picks depth 1 or 2 per request from the running acceptance of the first draft (up at ≥ `G9_SPEC_UP` 0.85, down below `G9_SPEC_DOWN` 0.75) and takes prompt-lookup drafts. Output unchanged: greedy is plain decode's text, sampled keeps the distribution. `0`: fixed depth, no lookup. | Per-request speculation without picking a depth by hand. See docs/mtp-head.md. | experimental |
| `G9_NGRAM` | 3 with the controller, else 0 | The controller's prompt lookup. The tokens that followed the latest earlier occurrence of the last 4..k tokens are the drafts (up to 4). They are taken when their first token is the MTP head's draft 0 (`G9_NGRAM_AGREE=0`: always) and while the running lookup acceptance is ≥ `G9_NGRAM_GATE` (0.4; below it, one cycle in 8). Below `G9_NGRAM_FULL` (0.7), at most 2 a cycle. `0`: no lookup. | Edits, rewrites, tool calls: text the reply copies from the context. | experimental |
| `G9_LOOKUP` | 1 | g9-server, Qwen4 and Qwen3.8-27B with `--mtp`, one reply writing: when the end of the text repeats an earlier stretch of 6 or more tokens, the up to 7 tokens that followed there are the drafts wherever that measures faster than the MTP head's own drafts. On Qwen3.8-27B 0, 3, 4 or 7 of them, by how often copies broke off in this reply. Same replies. `0`: off. `G9_LOOKUP_LOG=1` prints both speeds. | File edits and rewrites. | default |
| `G9_LOOKUP_RUN` | 1 | g9-server, Qwen4 with `--mtp`: after a cycle that took a long lookup's 7 drafts and kept them all, the next 7-token match is checked without the MTP head (its draft 0 only confirmed the match). The pairs wait in the slot's rows and the head reads them in one pass when the run ends (past 32 pairs on the prefill GEMMs). Not within 9 tokens of a host KV copy. One MI50, UD-Q4_K_XL, against `0` with `G9_LOOKUP_STRIP=0`: edit 303 -> 310 tok/s, code 235 -> 232, Chinese 118 -> 115 (it makes copying look faster than it is, so lookups are picked a little too often). Same replies. `0`: off. | Edit and copy replies; `0` for A/B. | default |
| `G9_LOOKUP_STRIP` | 2 | g9-server, Qwen4 and Qwen3.8-27B with `--mtp` and `G9_LOOKUP` on: on each request's HTTP thread, strips consecutive line-number prefixes (3 or more lines numbered `n, n+1, ...` matching `<spaces><digits>→` as in Claude Code `Read` or `%6d\t` as in `cat -n`) and re-tokenizes those runs as a second shadow array (separated by `-1`) for long lookups (`LookupCtl::find_in`). `2`: also `grep -n` prefixes (`12:`, `12-`, `path:12:`) and the hunks of unified diffs. `1`: numbered lines only (the default with `G9_LOOKUP_TRAIL=0`). Same replies. `0`: off. `G9_LOOKUP_LOG=1` logs the shadow token count and strip time per request. | Coding agents that show numbered files (`Read` / `cat -n`) before edits; `0` for A/B. One MI50, UD-Q4_K_XL, with `G9_LOOKUP_RUN`: edits of numbered files 253-270 -> 281-296 tok/s. | default |
| `G9_LOOKUP_TRAIL` | 1 | g9-server, long lookups (`G9_LOOKUP`): on Qwen4 a copy that broke off (the reply changed something) goes on as soon as 2 tokens match near the break, not 6; what the reply wrote there is used in the copies that follow, so a rename breaks the copy once or twice, not at every use; of two matches of the same length the one without line numbers is taken. All Qwen models: matches are found by an index of the text, not a scan (host memory, 16 bytes a token of context). Same replies. `0`: as 2.2.2. | Edits and rewrites; `0` for A/B. | default |
| `G9_LOOKUP_ANCHOR`, `G9_LOOKUP_SUBST`, `G9_LOOKUP_TIE` | 1 | The three parts of `G9_LOOKUP_TRAIL`. `ANCHOR` takes a number of tokens (`1` means 2; `0`: off), the others `0` or `1`. Same replies. | A/B only. | debug |
| `G9_SPEC_TRACE` | unset | g9-server: a file that gets each request's prompt tokens and each draft cycle: drafts, times, tokens kept. It holds the text of the chats as token ids. | Tuning the draft rules off the GPU. | debug |
| `G9_LOOKUP_IMG` | 1 | g9-server with `--mtp` and image prompts: the n-gram and long lookups never offer an image's rows as drafts (in the slot's tokens they are negative ids, which the verify cannot embed: the reply ended in an error). `0`: as 2.1.2. Output unchanged. | A/B. | debug |
| `G9_MTP_CLAMP` | 1 | g9-server: `--mtp 8` or more becomes 7, the most drafts one verify checks (g9-gen already refuses more). `0`: as 2.1.2, where a fixed depth of 8 or more failed every MTP cycle. | A/B. | debug |
| `G9_SLOW_MS` | 250 | g9-server, Qwen: a step of the engine thread that takes longer is logged with what it waited for (n-gram table, page faults, the driver stopping the GPU queues, disk, memory). `0`: off. | Looking for pauses. | default |
| `ROC_ACTIVE_WAIT_TIMEOUT` | 2000 (set by Ruby) | ROCm's own setting, in microseconds: how long the host polls for a finished step before it sleeps. Qwen4 Q4 in one run each: 131.7 to 139.5 tok/s, with MTP 194.5 to 204.2. Keeps one CPU core busy while replies are written. | `0`: sleep at once, as in 2.2.2. | default |
| `HSA_USERPTR_FOR_PAGED_MEM` | 0 (set by Ruby) | ROCm's own setting. `0`: the runtime's host buffers are pinned, so Linux can't move or swap them. ROCm's default (`1`) leaves them movable, and each time Linux moves one the driver stops the GPU for a moment: pauses of up to seconds while other programs read large files. Pinned memory comes from one pool for all cards and programs, about half of the RAM; Ruby leaves ROCm's default on when less than 1.5 GB of it is free at the start. | Pauses. | default |
| `HSA_SVM_FOR_PAGED_MEM` | 0 when selecting driver-backed memory outside ROCr 1.18 | Ruby sets this before USERPTR. It leaves SVM alone for an executable ROCr 1.18 mapping. An unknown runtime uses the paired policy. | Explicit values win. An explicit SVM opt-in leaves unset USERPTR alone on the paired path. | default |
| `G9_SPEC_VOCAB` | 98304 with the controller | The controller's draft vocab when none is fixed (`--draft-vocab`, `G9_MTP_VOCAB`, the head file): the draft lm_head scores ids below it while under 5 % of the recent tokens are at or above it (else the full vocab: CJK text). `0`: always the full vocab. | Qwen4: +2 to +4 % on English chat / code / tools, Chinese unchanged. | experimental |
| `G9_DRAFT_SPECIAL` | 1 | g9-gen and g9-server `--mtp`, one card: a draft head cut to part of the vocabulary (`G9_SPEC_VOCAB`, `--draft-vocab`, `G9_MTP_VOCAB`, the head file) also scores the 64-row groups with the model's special tokens past the cut (Qwen4 and Qwen3.8: ids 248000 .. 248127, with `<tool_call>`, `</think>` and `<\|im_end\|>`), so they can be drafted. One small launch a draft, no extra VRAM. It only picks drafts: the replies are the same. Off by itself on a layer, row or tensor split, and when the special tokens span more than 4 groups. `0`: the cut alone, as 2.2.2. | A/B. | default |
| `G9_DRAFT_SHORTLIST` | 0 | g9-gen and g9-server `--mtp`, one card, Qwen3.8-27B and Qwen4-35B-A3B files with a Q4_K, Q5_K, Q6_K, Q8_0 or IQ4_XS lm head: `1` scores the whole draft vocabulary by the signs of its weights alone (1 bit a weight, the head input cut to 4 bits), keeps the 2 best of each group of 256 ids and computes only those exactly. A vocabulary cut to 98304 ids or fewer (`G9_SPEC_VOCAB`, `--draft-vocab`, `G9_MTP_VOCAB`) scores the first 98304 and the special tokens (`G9_DRAFT_SPECIAL`), any other cut the full vocabulary. Extra VRAM: 153 MiB (27B), 62 MiB (Qwen4); off by itself when under 512 MiB would stay free, on a split, and for replies with repetition penalties. It only picks drafts: the replies are the same. | No steady gain on Qwen4 (code faster, tool calls slower), and Qwen3.8-27B is not timed yet; `g9-shortlist-test MODEL.gguf` times it alone. | experimental |
| `G9_MTP_GAP` | unset | g9-gen and g9-server `--mtp D` (as `--mtp-gap G`): adaptive depth. Draft k+1 is made only while draft k's top-1 logit leads its top-2 by ≥ the gap. A flag wins over it; it wins over a head file's `ruby.mtp.gap`. Unset with no head-file gap: 2 on Qwen3.8-27B at `--mtp 3` or more (UD-IQ3_XXS, 5 prompts: +1.0 to +4.4 % over the best fixed depth, same text), else off. | Deeper MTP without paying for unconfident drafts. | experimental |
| `G9_ENGINE` | `auto` | g9-server (same as `--engine`): engines written for one model file and card ([engine-slot.md](engine-slot.md)). `auto`: those that are on by default; a name: that one; `off`: Ruby's own. This release has none, so nothing changes. | Trying a plugged-in engine, or going back to Ruby's own. | default |
| `G9_ENGINE_LOOP` | off | g9-server with `--engine NAME --slots 1`: 1 lets a plugged-in engine that has [its own generation loop](engine-slot.md#an-engine-with-its-own-generation-loop) run it for greedy requests. Other requests, engines and start options keep the ordinary loop, and the log says when the switch is not used. Tested on the CPU only. | Writing an engine for Ruby. | experimental |
| `G9_EDIT_CHECKPOINT` | unset | g9-server (`--edit-checkpoint`, Qwen and Inkling, including multiple slots). For long text prompts each slot saves an extra checkpoint 128–255 tokens before the final token. An edit can reuse that checkpoint if the prefix through the cut still matches. Multi-slot Inkling keeps its image-end checkpoint for image prompts and uses the editable cut for text-only prompts. When the replaced message is longer than about 128 tokens, nothing is reused and the prompt is read as usual. Off, replies are unchanged; on, Qwen4's greedy text can differ in a few tokens, because prefill is split at the checkpoint. By @AIndoria (#17, #30). | Agents that edit or replace the last message of a long prompt. | opt-in |
| `G9_TOOL_CHECKPOINT` | 2 on Qwen3.5 4B and 9B, else 0 | `1`: Qwen3.5 and Qwen3.8 on one card, requests with thinking off and at least 256 prompt tokens: also keeps the state just before the empty thinking block, which the next turn leaves out, so the next turn reads only what is new instead of the whole chat. Up to 2.2.3 for requests with tools only. It is taken while the prompt is read as usual: that reply keeps every bit. The next one can differ in wording where two words are nearly tied, against reading everything again. `2`, Qwen3.5 4B and 9B only: prompts are cut at fixed places (every 1,024 tokens) and the state is kept at the last of them, so the next turn reads up to 1,023 tokens more than with `1` but its reply is the same, bit for bit, as after reading everything again. Against `0` the moved cuts can change a word in prompts past 1,024 tokens. A system checkpoint takes precedence. | `0`: the wording of 2.2.4. `1`: the fewest tokens read again, where that is worth the odd changed word. | default (2), experimental (1) |
| `G9_SYS_CHECKPOINT` | unset | When unset, single-card, single-slot dense Qwen3.5 4B/9B with an explicit `--mmproj` can save the first text turn’s system boundary for later image turns. This uses the existing checkpoint pool and can change prefill rounding. It requires a system prefix of at least 256 tokens and at most 32 remaining tokens, just system and user messages, explicit thinking off, no tools, schema, reasoning effort, edit checkpoint or DFlash. Set to 0 to disable this automatic split. With 1, g9-server, Qwen models (same as `--sys-checkpoint`): a prompt's prefill also keeps a checkpoint where the system prompt and tools end (found by rendering the chat template again with the first other message changed; only when that part is at least 256 tokens). A new conversation with the same system prompt and tools then restores there and reads only its own messages, even when its first message is long. Off, replies are unchanged; on, Qwen4's greedy text can differ in a few tokens from an unsplit prefill, because prefill is split at that point; every request with that system prompt splits there, so a restored reply equals a cold one on the same server. Text prompts only. Works with `G9_EDIT_CHECKPOINT`. | Agents and apps that start many conversations with one long system prompt and tool list. | opt-in |
| `G9_SLOT_SCHED` | 1 | g9-server, Qwen models, `--slots` > 1: while one slot reads its prompt the others keep decoding, and MTP stays on when slots share the GPU. Replies are the same either way. `0`: a prompt holds every slot until it is read, and a request that shared a step decodes without MTP to its end. | A/B. | debug |
| `G9_DECODE_SHARE` | 0.5, Muse Glimmer 0.35 | The share of the GPU time the decoding slots get while another slot reads its prompt (0 to 0.95). Higher: running replies stream faster, new prompts take longer. | Tuning several agents on one card. | opt-in |
| `G9_OVERLAP` | 1 on Qwen4, else 0 | g9-server, one card, `--slots` > 1: a prompt of 64 tokens or more is read by a second instance (the same weights, its own buffers and stream) while the other slots decode. Replies are the same either way. Off by itself when the VRAM left is too small (logged at start). `0`: prompts are read in turns with decode (`G9_DECODE_SHARE`). Qwen3.8-27B: `1` makes reading faster and the running reply slower by as much. | Less VRAM; A/B. | default |
| `G9_READER_SPARE_MB` | 384 | With `G9_OVERLAP`: VRAM that must stay free beside the reader (it needs about 1.3 GB itself). Less free: prompts are read in turns with the replies. The log says which. | A large `CTX` with several slots. | debug |
| `G9_READ_CUS` | 40 | With `G9_OVERLAP`: compute units the reading may use while other slots decode (8 to 60). Fewer: running replies stream faster, prompts take longer. | Tuning several agents on one card. | opt-in |
| `G9_MTP_BATCH` | 1 | g9-server, Qwen4 on one card: when exactly two slots decode with MTP, one draft each is checked in one pass, while that measures faster than the alternatives. Output unchanged. `0`: off. | A/B. | debug |
| `G9_MTP_BUDGET` | 0 | Qwen4 with three or four eligible text writers on one card, at any MTP depth of 2 or more (`--mtp auto` included). They share up to eight target rows in one pass, with at least one draft per writer; the long lookup's copied tokens are used as in a single reply's cycle. Requires three or four configured slots, q8_0 device KV, the slot scheduler, `G9_MTP_BATCH` and warm-up; with any of them missing, or on a split over cards, the log says why it is off. The release scheduler, at the configured depth, handles one or two writers, concurrent prompt reads and batches with grammar, penalties or images. Output unchanged. | Compare overlapping replies. Completion times can spread out as acceptance rates differ. | experimental |
| `G9_PAIR_TRY` | `1` | g9-server, Qwen4, two replies writing: times 24 shared draft passes before it compares them with plain steps, and keeps trying them while they are close. `0`: 4 passes, then rarely. Output unchanged. | A/B. | debug |
| `G9_PAIR_GAP` | `1` | g9-server, Qwen4: in a pass shared by two slots, a slot gets a second draft when its first one's best logit leads the next by this much. `-1`: one draft a slot. Output unchanged. | A/B. | debug |
| `G9_CKPT_HOST_MB` | 4096 | g9-server: pinned host RAM, in MiB, for the checkpoints that let a slot go back to an earlier point of its chat. The engine divides this budget among its slots. With `--cards`, each engine has its own budget. When it is full the oldest checkpoint goes, and the log says so. On top of host KV and chat resume. | Raise it when long chats are read again and the log says `host budget full`. | default |
| `G9_GL_CKPT` | 1 | g9-server, Muse Glimmer: keeps checkpoints of the chat in pinned host RAM (within `G9_CKPT_HOST_MB`), so a prompt that changes near its end is not read from the start again. The log prints the size of one. | `0`: none. | default |
| `G9_GL_PASS_REWIND` | 1 | A Muse Glimmer prompt that shares part of the last one goes on from the start of the read pass the change falls in, so its reply is a fresh read's. `0`: from the change itself. | Up to one read pass (512 tokens) less to read after an edit; the last places of the logits then differ. | default |
| `G9_GL_CKPT_MIN` | 512 | Shortest prompt, in tokens, whose end gets a Muse Glimmer checkpoint. | Tuning memory use. | default |
| `G9_GL_CKPT_VRAM` | 0 | How many Muse Glimmer checkpoints stay in VRAM, one card only. | Spare VRAM. | experimental |
| `G9_GL_W4_DOT4` | 1 | Muse Glimmer decode and draft checks: the kernel that multiplies four int8 pairs in one step (same sums). `0`: the 2.2.2 kernel. | A/B. | default |
| `G9_GL_BATCH_COLS` | the most the engine takes | Muse Glimmer with several slots: the most columns (chats and their drafts) in one shared pass. | Tuning. | debug |
| `G9_GL_BATCH_Q8_ATTN` | 0 | Muse Glimmer, one card: `1` lets chats share a pass on files with Q8_0 attention and Q4_K feed-forward matrices, such as Q4_K_M. Without it, such a file gives each chat a pass in turn. | Several chats on the Q4_K_M file. Off because its speed is not measured yet. | experimental |
| `G9_CHAT_RESUME_MB` | 0 (off) | g9-server, Qwen models and, since 2.2.3, Muse Glimmer (same as `--chat-resume MB`): pinned host RAM, in MiB, for conversations a slot lets go. When a request leaves a slot's conversation, the slot's checkpoints past the shared part (normally the end of that conversation's last prompt) are copied to host RAM with the KV rows they need. A later request that continues the conversation restores them on any slot instead of reading the whole conversation again. The least recently used conversation goes first when the budget is spent; pinned memory is taken in 32 MiB chunks as needed and kept (at most the budget). Each kept conversation costs its KV rows plus one recurrent state a checkpoint (the server logs both sizes). For example about 1.4 GB for a 16K-token Qwen3.8-27B conversation and about 0.8 GB for a 26K-token Qwen4 one; size the budget for the number of chats you switch between, since the oldest is dropped first. Off with `G9_KV_HOST=1`, a split over two cards (layer split: see `G9_SPLIT_RESUME`) or image prompts. On one card, restoring a text checkpoint preserves the saved prefix. Layer-split resume can change replies slightly. Before 2.2.2, a Qwen4 slot that had read an image stopped saving text chats until a restart ([#82](https://github.com/G0ldd1/ruby-gfx906/pull/82)). | Several chats (or agents) taking turns on fewer slots. | opt-in |
| `G9_CHAT_RESUME_MIN` | 512 | g9-server with `G9_CHAT_RESUME_MB`: keep a conversation only when its checkpoint holds at least this many tokens past what the new request shares with it (short ones are cheap to read again). | Tuning. | experimental |
| `G9_SYS_CHECKPOINT_LOG` | unset | g9-server with `G9_SYS_CHECKPOINT`: log where each prompt's system part ends and how long finding it took. | Checking the boundary. | debug |
| `G9_WARMUP` | 1 | g9-server (Qwen models): a dummy prefill at load, so the first request pays no one-time kernel loading. `0` skips it. | Faster load. | default |
| `G9_SSE_PING` | 15 | g9-server, streamed replies: seconds of silence (a long prompt being read, or waiting behind another request) before an SSE comment line is sent (`/v1/responses`: a `keepalive` event, over WebSocket too), so clients do not time out. `0` off. | A client that dislikes comment lines. | default |
| `G9_NO_SMTP` | unset | g9-server: no sampled MTP when temperature > 0 (plain sampling instead). | A/B. | debug |
| `G9_SRV_PROF` | unset | g9-server: each request log line adds the plain decode steps since the last one (mean width, ms a step in decode / pick / emit). Syncs after every decode step. | Profiling the slot scheduler. | debug |
| `G9_VRAM_LIMIT_GB` | unset | g9-gen / g9-server: set the rest of the card aside first, so it behaves like an N GB card (GiB, like a card's nominal size); the fit check and every allocation then see only N GB. | Testing 16 GB cards on a 32 GB one. | debug |
| `G9_PROMPT_WHOLE` | 1 | Tokenize rendered chat history together. Special-token text supplied by the user stays separate. | Set to 0 for per-part tokenization in both text and vision requests. | default |
| `G9_PARALLEL_DEFAULT` | 1 | Use the template default when the client omits `parallel_tool_calls`. | Set to 0 to default to one call. | default |
| `G9_ARGS_SET_MAX` | 8 | For Qwen Coder tool grammar, track the argument names used and enforce required names. Above the limit only the required set is tracked if it fits. | Set to 0 for the earlier grammar. | default |
| `G9_THINK_ROOM` | unset | Reserve space for the answer on Qwen and Muse Glimmer. Set to 1 to enable, 0 to disable. When unset, enabled for 4B structured JSON with thinking, and for explicit client budgets (`reasoning_budget_tokens` / `thinking.budget_tokens`) on Muse Glimmer. The automatic reserve starts at 128 available output tokens. | [Thinking budgets](clients.md#thinking-budgets) | default |
| `G9_THINK_WRAP` | unset | Default sentence to end reasoning when the budget is reached. A request can override it with `reasoning_budget_message`. | With the thinking reserve enabled | opt-in |
| `G9_TOOL_GRAMMAR` | 1 | g9-server, requests with tools (`tool_choice` auto): the template's tool-call grammar on the sampler, so a call can only name one of the request's tools and is well formed. `0`: off. | A/B, or if a client relies on free-form calls. | default |
| `G9_GRAMMAR_FULL` | 1 | g9-server, tools or `response_format`: when the grammar refuses the sampler's pick, the next one is drawn from every token the grammar allows. It matters with penalties, or with `top_k` 0 or above 64; other requests get the same reply either way. 0: only from the 64 likeliest, as in 2.2.3 |
| `G9_CUT_CALL` | 1 | g9-server: a reply that reaches `max_tokens` inside a tool call ends as `length` (Anthropic `max_tokens`, Ollama `done_reason` length) and the half-written call is not given as a call. `0`: as 2.1.2 (the call went out with `finish_reason` `tool_calls` / `stop_reason` `tool_use` and cut arguments). | A/B. | default |
| `G9_CTX_400` | 1 | g9-server: a prompt longer than the context is refused with a 400 in each API's own format (OpenAI `context_length_exceeded`, Anthropic `prompt is too long`), before a stream starts. `0`: as 2.1.2 (a 500, or an error event inside a stream). | A/B. | default |
| `G9_CTX_ROOM` | 0 | g9-server, with `G9_CTX_400`: a prompt that leaves fewer than N tokens for the reply (or fewer than its `max_tokens`, when that is smaller) gets the same 400, so an agent compacts its chat instead of getting replies cut by the context inside their thinking. Held to half the context. | Agents with long chats (Claude Code, Codex): 4096 to 8192. | opt-in |
| `G9_TOOL_BATCH` | 0 | g9-server, `/v1/chat/completions` and `/v1/responses`: `1` holds a reply's tool calls until it has ended and sends them all or none. See [tool-batches.md](tool-batches.md). | A client that starts tools before the reply has ended, where half a batch would do harm. | opt-in |
| `G9_STRICT_TOOLS` | 0 | g9-server, the same two APIs: `1` holds tools with `strict: true` to their schema (a call that does not match is an error, not a call); a schema it cannot enforce runs as an ordinary tool. See [strict-tools.md](strict-tools.md). | Clients that rely on strict arguments. | opt-in |
| `G9_RESPONSES_STATE` | 0 | g9-server: `1` keeps Responses in RAM for 15 minutes for `previous_response_id`. Needs an API key and a session header; not through `ruby serve`. See [responses-state.md](responses-state.md). | Your own client that sends only the new messages. | opt-in |
| `G9_RESPONSES_WS` | 0 | g9-server: `1` serves `/v1/responses` over WebSocket too. Needs an API key; not through `ruby serve`. See [responses-websocket.md](responses-websocket.md). | A client that wants one open socket. | opt-in |
| `G9_RESPONSES_COMPACT` | 0 | g9-server, Qwen text models, a build with OpenSSL: `1` answers `context_management`, `compaction_trigger` and `/v1/responses/compact` with excerpts of old tool output (no model pass). Needs an API key; not through `ruby serve`. See [responses-compaction.md](responses-compaction.md). | A client that asks the server for compaction and has none of its own. | experimental |
| `G9_PEN_ONCE` | 1 | Sampler: the penalties count each reply token once. `0`: as 2.1.2, which counted it twice (`frequency_penalty` twice as strong, `repeat_last_n` half as long). | A/B. | default |
| `G9_PEN_MTP` | 1 | Qwen: requests with penalties keep MTP and read only a row's top logits when those are enough, else the whole row. The text is the same as without. `0`: no MTP and whole rows, as in 2.2.2. Thanks to @aberthondeleo ([#64](https://github.com/G0ldd1/ruby-gfx906/pull/64)). | A/B. | default |
| `G9_PEN_DRAFT` | 1 | With it: the penalties count when a draft is picked, so more drafts are kept. The text is the same. `0`: the draft head ignores them. | A/B. | default |
| `G9_VISION_GPU` | Muse Glimmer: GPU, Qwen: CPU | g9-server with `--mmproj` (Qwen, Muse Glimmer): where the image and video encoder runs. `0`: the CPU. Qwen: unset is the CPU too. `1`: always the GPU (needs a build with `-DGGML_HIP=ON`, as the Docker image is; 2-9x faster per image, but its replies are worded differently from the CPU encoder's and it is not yet checked numerically). `auto`: the GPU when, after the model is loaded, the free VRAM holds the projector file plus about 2 GB, else the CPU with a note in the log. Muse Glimmer: anything but `0` runs its image encoder on the first card, or on the CPU when there is no room. See [qwen4-vision.md](qwen4-vision.md). | GPU: time to first token on an image 4 to 15 times shorter (MI50, 512² to 1080p). | default |
| `G9_CHAT_TEMPLATE` | unset | Override the model's embedded Jinja chat template (same as `--chat-template` / Docker `CHAT_TEMPLATE`). Accepts a file path, inline Jinja, or a llama.cpp built-in template name. | Overriding the GGUF chat template without rewriting the model file. | opt-in |
| `G9_CHAT_TEMPLATE_FILE` | unset | Path to an external Jinja chat template file (same as `--chat-template-file` / Docker `CHAT_TEMPLATE_FILE`). Takes precedence over `G9_CHAT_TEMPLATE`; fails fast at startup if unreadable. | External `.jinja` templates such as Qwen4 Sharp. | opt-in |
| `G9_CHAT_TEMPLATE_KWARGS` | unset | Default JSON object merged into `chat_template_kwargs` on every request (same as `--chat-template-kwargs` / Docker `CHAT_TEMPLATE_KWARGS`), e.g. `{"terse":false}`. Per-request `chat_template_kwargs` override individual keys. | Configuring template switches like `terse`, `preserve_thinking`, or `escape_special_tokens`. | opt-in |
| `G9_VISION_FA72` | unset | With the encoder on the GPU: gfx906 Flash Attention kernel for the encoder's head size 72 on large images (4096+ patches). | A few % off image encoding. | opt-in |
| `G9_VISION_RESIDENT` | automatic | Muse Glimmer with the encoder on the GPU: `1` keeps the whole image encoder in VRAM, `0` copies it layer by layer for each image. By itself it stays in VRAM when there is room. | Little free VRAM. | opt-in |
| `G9_VISION_SPARE_MB` | 1024 | With it: VRAM, in MiB, that has to stay free for the encoder to stay loaded. | Tuning. | debug |
| `G9_NO_TOPK` | unset | Sampler: no GPU top-k shortcut (the full vocabulary goes to the host). | Sampler correctness checks. | debug |
| `G9_ARCH_TAIL` | 1 | g9-server with `G9_CHAT_RESUME_MB`: a prompt that keeps all of the slot's last prompt (but its last token) and leaves the slot's tokens only inside the reply just written does not archive the conversation to host RAM first (the client replaced that reply). `0`: archive it. | A/B. | default |
| `G9_REUSE_LOG` | unset | g9-server: logs where a prompt leaves the slot's tokens, 16 tokens either side. It prints user text. | Diagnosing prefix reuse. | debug |
| `G9_INPUT_QUICK` | 1 | g9-server: a user or tool message part without the text of a control token is tokenized once as part of its run, not twice more to look for literal special tokens. Same tokens. `0`: as before. | A/B. | default |
| `G9_SYS_CACHE` | 1 | g9-server with `G9_SYS_CHECKPOINT`: the system-prompt boundary is kept (16 entries, keyed by the system messages, the tools, the first other message, the template settings and, for templates that print it, the date) and reused when the prompt's tokens up to just past it match, instead of rendering and tokenizing the conversation again every turn. `0`: found again every turn. | A/B. | default |
| `G9_TOK_CACHE` | 16 | g9-server: the last N chat prompts tokenized are kept; a prompt that shares a prefix with one takes its tokens up to a control token before the point where they differ and tokenizes only the rest (exact: llama.cpp tokenizes the text between special tokens piece by piece). `0`: off. | A/B. | default |
| `G9_TOK_CACHE_CHECK` | unset | With `G9_TOK_CACHE`: compares every cached result with a whole tokenization (a mismatch prints, and the whole one is used). | Checking. | debug |

## Two GPUs

See [multi-gpu.md](multi-gpu.md). With Docker, pass them with `-e`.

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_FAST_SPLIT` | 1 | A Qwen4 layer split (`G9_SPLIT`) uses the faster kernels of `G9_FAST` too, except the fused commit, the copied draft head, `G9_R25_ASM`, `G9_R27_HC` and `G9_Q6_EXACT`. Same replies. One run each on two MI50s: Q4 writing 101.7 to 111.7 tok/s, with MTP 163.3 to 185.3; Q5 100 to 104. | `0`: as in 2.2.2. | default |
| `G9_SPLIT` | unset | Layer split: `far,home` or `far,home:K`. Card `far` holds layers 0 to K-1, card `home` the rest and the output head; without `K` Ruby picks it from the free memory of both cards. Replies are identical to one card. Qwen3.8 and Qwen4. | Two cards: a model or context that does not fit one, long prompts, several chats at once. Two 16 GB cards. | opt-in |
| `G9_SPLIT_P2P` | off | Layer split: `1` sends the hop (the residual crossing between the cards) as one peer copy instead of a device-to-host plus host-to-device pair through pinned memory. It falls back to that pair when peer access is refused, a probe copy fails, or a copy fails later on. The tensor split's 16 GB BAR record (one side segfaults peer copies) has not been tested for the hop: such a box may crash on the startup probe. | Experimental: measure before keeping it on. | experimental |
| `G9_TSPLIT` | unset | Set `a,b` to split tensors over two cards for Qwen3.8-27B or [Muse Glimmer](muse-glimmer.md). Qwen4 refuses tensor split. Qwen3.8-27B supports up to four slots and no separate MTP head file. Excludes `G9_SPLIT` and `G9_RSPLIT`. | Faster single-chat decode on Qwen3.8-27B with two cards. | opt-in |
| `G9_TSPLIT_CANCEL` | 1 | g9-server, Qwen3.8-27B with `G9_TSPLIT`: a prompt whose client left stops being read at the start of its next chunk, on both cards, and what was read is kept (`G9_READ_KEEP`). Same replies. `0`: it is read to its end, as in 2.2.2. | Clients that give up on long prompts. | default |
| `G9_RS_HC`, `G9_RS_HC_FN` | off | Experimental single-column and multi-column Qwen4 mixers. Ignored outside row split. | Leave unset unless testing row split. | experimental |
| `G9_RSPLIT` | unset | Row split, Qwen4 only: `a,b`, half of the attention and GDN heads, of every expert's rows and of the output head on each card, the halves exchanged whole. Replies are identical to one card. Works with `--mtp-file`, multiple slots and the DFlash2 drafter (`--dflash` with MTP enabled). Incompatible with `G9_SPLIT`, `G9_TSPLIT` and `--cards`. | One chat on two cards (docs/multi-gpu.md has the measured figures). | opt-in |
| `G9_RS_BAL` | 0 | Row split, `1`: the two cards' host threads wait for each other spinning on the CPU instead of yielding it, so the second card's work does not wait for a free core. Same numbers. | A/B only. | experimental |
| `G9_RS_DMA` | 128 | Row split: exchanges from this many KiB go through the copy engine, smaller ones through a kernel. `0`: always a kernel. Same numbers. | A/B only. | default |
| `G9_RS_OUT` | 0 | Split eligible attention and GDN output projections by row instead of computing every row on both cards. | Qwen4 row split only. | experimental |
| `G9_RS_FFN3` | 0 | Request the alternate expert kernel before the default FFN5 selection on supported layouts. | Qwen4 row split only. | experimental |
| `G9_RS_TAG` | 1 | Row split, Qwen4 MoE layer: the two cards' exchanged values carry the exchange number, so no separate flag is waited for (same values). Q4 on two MI50s, two runs each: writing 142 to 147 tok/s, with MTP 249 to 251. `0`: the separate flag. | 40 minutes of mixed load, every probe identical. | default |
| `G9_RS_FFN5` | 1 | Row split, Qwen4 MoE layer (`k_ffn`): `k_ffn5`, the same arithmetic in the same order with fewer VGPR spills (wave index and expert ids wave-uniform, so row bases are SGPRs; the shared expert's down loop unrolled by 2, not 4). Same numbers. `0`: `k_ffn`. | A/B only. | default |
| `G9_RS_FFN6` | 0 | Row split, Qwen4 MoE layer with Q4_K / Q5_K / Q6_K experts (Q8_0 keeps the kernel chosen above): `k_ffn6`, the arithmetic of `k_ffn5` in the same order, with the 8-bit activations read by scalar loads instead of staged in LDS, so fewer VGPRs. Same numbers. Two MI50 16 GB at 170 W, UD-Q4_K_XL with MTP, 83 replayed requests, two runs each: 177.8 to 181.5 tok/s, all replies identical. | Qwen4 row split only. | opt-in |
| `G9_RS_I8` | 1 | Row split, prompt reading: the halves of the head outputs are exchanged as int8 (the form the next GEMM takes), not floats. Same numbers. `0`: floats. | A/B only. | default |
| `G9_RS_P2P` | 1 (Qwen), 2 (Glimmer) | Qwen row and tensor splits use one peer direction when available. One card writes its half of the exchange and its flags directly into the other card’s VRAM. The reverse exchange uses host memory. Glimmer tensor split tries both directions at `2` and one at `1`. Without peer access, both use host memory. Set `0` to force the host path. | A/B only. | default |
| `G9_RS_PF` | 0 | Row split, prompt reading. `G9_RS_DMA=0` disables this path even with `G9_RS_PF=1`. With `G9_RS_PF=1` and a positive threshold, an exchange of `G9_RS_DMA` KiB or more (up to 8 MiB a card) is cut in pieces (`G9_RS_PF_K`, by default one per MiB rounded up, clamped to 2–8); one stream sends this card's pieces out while a second brings the other card's in, instead of out and in one after the other. Same numbers. `0`: the 2.1 exchange. | A/B only. | experimental |
| `G9_PARTS` | unset | `1`: prints where a pass spends its time (mixers, GDN, attention, FFN, exchange), by columns — `q4_body`, and the dense prefill's layer loop (one pass a chunk). The dump reaches the light of day three ways: at exit (an `atexit` handler, since the old destructor print never ran — g9-server dies on SIGTERM's default disposition, g9-lab quits through `exit()`), on `SIGUSR1` (prints and keeps running: a mid-run flush, `kill -USR1 <pid>`), and on `SIGTERM` (prints, then the process stops as before). The handlers install when the first event fires, so nothing changes without the switch. Slows the pass a little (an event a part, and a stream sync a pass). | Measuring only. | debug |
| `G9_SPLIT_PIPE` | `1` | Layer split with 2 or more active requests: two groups in flight, so both cards work at once. `0`: off. | A/B only. | default |
| `G9_READ_BOUND` | 1 | `--slots` > 1, prompts read in turns with the replies (little free VRAM, or two cards): shorter prompts go ahead of a long one that is being read only until they have read as many tokens as it has, and 8192 more; then only prompts of one chunk do. Replies are the same either way. | `0`: no bound, as before (a 50K prompt could take 10 to 18 minutes beside busy chats). A/B. | default |
| `G9_PIPE_MTP` | 1 | g9-server, Qwen4 on a layer split, 2 to 8 replies writing with MTP: the two groups in flight draft too, up to two drafts a reply with one or two replies in a group and one draft with three or four. While a reply with penalties or images is among them, and with host KV or `G9_SPLIT_PIPE=0`, the usual rounds run. Output unchanged. About 10 MiB more VRAM on card `far` (the log says how much). Q4, one run each, all replies together: 2 chats 248 to 298 tok/s, 4 chats 367 to 404, 8 chats 519 to 542. `0`: the usual rounds. | 40 minutes of mixed load, every probe identical. | default |
| `G9_SPLIT_FIFO` | 1 | Layer split, `--slots` > 1: the oldest waiting prompt is read first instead of the shortest, except while chats wait for a slot (then shortest first, so a chat keeps the slot that holds its context). Replies are the same either way. Measured on two 16 GB cards (Qwen4-35B-A3B, against `0`): 4 agents 52.3 s instead of 59.0 s, a long reply beside 3 agents 95.5 instead of 77.4 tok/s; 6 agents on 4 slots and 4 sessions on 2 slots as fast as with `0`. No extra VRAM. | `0`: 2.1.2's order (shortest first), A/B. | default |
| `G9_SPLIT_RESUME` | 0 | Layer split with `--chat-resume MB`: chat resume works on a split too (each card's rows kept). Measured: 6 agents on 4 slots 54.1 s instead of 94.8 s, 4 sessions on 2 slots 96.0 s instead of 184.6 s. The replies are those of a chat that kept its slot, which differ slightly from a re-read of the same chat and can vary from run to run. No extra VRAM; host RAM as `--chat-resume`. | More agents than slots on two cards. | opt-in |
| `G9_SPLIT_HOP` | 0 | Layer split, Qwen4, `--slots` > 1: the other slots step in at each chunk's hand-off between the cards instead of between chunks. Replies are the same either way. A lone 36K read beside a reply 22.5 s instead of 25.2 s, but 4 agents slower (56.6 s instead of 52.4 s with `G9_SPLIT_FIFO=1`). | A/B. | debug |
| `G9_READ_TRAIN` | 0 | Layer split, `--slots` > 1: up to 4 short prompts (under 2048 tokens) read back to back before the other slots get their share. No gain measured. | A/B. | debug |
| `G9_SHARE_GRACE_MS` | 0 | Layer split: the decoding slots' share starts only after they waited this many ms; `auto`: they wait for the reads when all will be done within `G9_SHARE_GRACE_MAX` ms (1500). No gain measured. | A/B. | debug |
| `G9_WARM` | 0 (off) | Layer split: each card waits while the other one works, and its first layers after the wait run slower. `G9_WARM=N` keeps a small random-read kernel (N iterations a launch) queued on both cards during decode and prompt reading. It has its own stream and buffers (16 MB a card), so the output does not change. `10000` is the measured value. | Decode-bound chats on a layer split. It adds power and heat: watch both on your cards first. | opt-in |
| `G9_CARDS` | unset | `a,b`: the whole model on each of these cards, each with its share of the slots; a request runs on one card. Same as `--cards`. Excludes `G9_SPLIT`, `G9_TSPLIT` and `G9_RSPLIT`. | Two cards, several chats or agents at once, a model that fits one card. | opt-in |
| `G9_CARDS_SHARE` | `3000` | `--cards`: how many prompt tokens a request already running on a card counts for when the next one is placed. Higher: chats move to the free card sooner. | Tuning. | debug |
| `G9_PIPE_STEPS` | `16` | Decode steps one pipelined call runs before it returns (half as many checks a group with `G9_PIPE_MTP`). | Tuning. | debug |
| `G9_MOE_DEV` | on for the files `G9_FAST` covers and with a layer split, off otherwise | Qwen4 MoE prefill can group expert rows on the device to avoid a readback per layer. Set `0` to disable or `1` to request it for supported layouts. Row split always uses the shared row order, even with `G9_MOE_DEV=1`. | A/B only. | default |

## Launch cost (gfx906, any model)

Off by default and read once. The results do not change. With two cards, both use it.

| Variable | Default | What it does | When to use it | Status |
|---|---|---|---|---|
| `G9_R23_KARG` | 0 | Copies each launch's arguments to CPU-visible VRAM before the doorbell. | 1 turns it on. | opt-in |
| `G9_R23_COHERENT` | 1 | Asks for coherent VRAM for those arguments, and does without it where the driver refuses. | 0 never asks, for tests. | default |
| `G9_R23_CODE` | 0 | A stub in front of each kernel loads its code with a few wide reads. | 1 turns it on. | opt-in |

## Loading

| Variable | Default | What it does | When to change | Status |
|---|---|---|---|---|
| `G9_GGUF_PARTS` | `1` | A Qwen4 file 1 whose other part (only the n-gram table) is not next to it still opens; the table is then looked for with `G9_PLE`. Any other missing part is an error. `0`: every part must be there, as 2.1.2. | Comparing with 2.1.2. | default |
| `G9_LOAD_CHECK` | `1` | Checks at load for crafted or mismatched files: the n-gram table holds every row the model reads, at most 64 table heads, no zero head counts, `output.weight` as wide as the vocabulary, every matrix type has a decode and a prefill kernel (Qwen), an MTP head file's shapes match the model. A failed check stops the load with the reason. `0`: off, as 2.1.2. | Loading a file the checks refuse, to see what happens. | default |
| `G9_FIT_TSPLIT` | `1` | Qwen3.8-27B with `G9_TSPLIT`: the VRAM fit counts what each card holds, half of every split matrix and half the KV cache, and the output matrix on the first card. `0`: the whole model on one card, as up to 2.2.3. | Comparing with 2.2.3's fit lines. | default |
| `G9_LOAD_STAGE_MB` | `64` | Host memory pinned while the weights load, in MiB. Larger matrices go up in pieces. | A computer with little RAM. | default |
| `G9_FIT_QSA` | `1` | Qwen4: the VRAM fit counts the QSA attention partials (about 75 MB), which 2.1.2 left out. `0`: as 2.1.2. | Comparing with 2.1.2's fit lines. | default |

## Script variables (scripts/run.sh)

| Variable | Default | What it does |
|---|---|---|
| `G9_ENV` | empty | Extra `docker run` arguments, normally `-e G9_X=...` to pass the variables above into the container. |
| `G9_IMAGE` | run.sh: `mixa3607/rocm-gfx906:7.14-complete` (the Dockerfile's base); build.sh: `ruby-dev` (the Dockerfile's dev stage: toolchain plus ccache, built on first use) | The container image. build.sh needs one with cmake and ninja. |
| `G9_BUILD_IMAGE` | unset | build.sh's image, ahead of `G9_IMAGE` (e.g. run in one image, build in ruby-dev). |
| `G9_CCACHE` | 1 | build.sh: compile through ccache when the image has it (ruby-dev does); 0: off. Objects are keyed on paths relative to `G9_MOUNT`, so worktrees and fresh checkouts share them (a warm rebuild of a fresh checkout: 14 s instead of ~14 min). Binaries differ from a no-ccache build only in embedded source-path strings (relative); the GPU code is byte-identical. |
| `G9_CCACHE_DIR` | `~/.cache/ruby-ccache` | The cache directory (`G9_CCACHE_SIZE`, default 20G, caps it). |

<a id="qwen4-r17-decode-paths-experimental"></a>

## Qwen4 R17 decode paths

`G9_FAST` turns these on for the files it covers. Elsewhere each switch uses 1 to opt in. Unsupported shapes and layouts use the existing path.
Enable only one switch when checking numerical parity.

| Variable | Scope |
|---|---|
| G9_R17_COMMIT | One-card recurrent, convolution and PLE commit for 1–8 accepted positions with the supported Qwen4 layout. |
| G9_R17_KV | One-card paired Q8 K/V projection for 2–8 columns with the supported matrix layout. |
| G9_R17_ATTN | One-card dense attention combine and output quantization for 6–8 columns with f16 KV. QSA selection and R8 are independent. |

The R17 HC path is disabled because its workgroups can wait without a bound
for other workgroups on the same grid.

<a id="qwen4-decode-paths-opt-in"></a>

## Qwen4 decode paths

`G9_FAST` turns these on for the files it covers (see [above](#faster-qwen4-kernels)). Elsewhere they are off, and `1` requests one. Dispatch depends on the model, layout and other settings. Check replies for your workload before relying on a combination. Bitwise agreement across all configurations is not guaranteed.

| Variable | What it does | Needs |
|---|---|---|
| `G9_R13_ATTN`, `G9_R13_GDN` | Unrolled Q staging in batch attention; the verify scan of the recurrent layers in one chunk. | |
| `G9_R19_CAP` | Asks for more LDS at launch, so fewer groups are resident, on the kernels that read HBM faster that way. | |
| `G9_R19_IC` | Smaller code for the recurrent prep, router, attention prep and one-column gate/up. | |
| `G9_R19_HEAD` | Earlier loads in the Q8_0 head, and a copy of the MTP draft rows in read order (204 MiB, only if 268 MiB are free). | |
| `G9_R22_SEG` | Q8_0 projections: the next bank of weights is requested before the current one is used. | |
| `G9_R23_QGRID` | Q, K, V and the index key in one launch. | `G9_R8_FUSE` |
| `G9_R23_TAIL4` | Prompt reading: experts padded to four rows instead of eight. | |
| `G9_R20_ATTN`, `G9_R20_GDN` | Qwen4's fixed sizes folded into the attention and recurrent verify kernels. | `G9_R8_FUSE` for `ATTN`, `G9_R13_GDN` for part of `GDN` |
| `G9_R25_ASM` | Q6_K expert down projection in assembly, 1 to 6 columns. | `G9_R11_PACK` |

### Q6_K gate and up projections

`G9_Q6_STATIC_PAIR=1` requests a fixed-layout HIP launch (off by default). It requires an explicitly empty `G9_TUNE` (Docker `-e G9_TUNE=`). Leaving it unset does not enable the launch.

Only single-slot Qwen4 on one card qualifies, without a split, shared decode, a parallel reader or DFlash. Layers 32–39 must have separate, unpacked gate and up matrices in the standard Q6_K V4 layout (2,048 inputs, 512 outputs, 256 experts, eight selected per token). The launch handles 1–8 tokens. Other layouts, incompatible strides, tuning overrides and stream capture use the regular path.

## Two-card drafting (2.2.3)

On by default for Qwen4 on a layer split, while one reply is being written. Replies are the same.

| Variable | Default | What it does | From |
|---|---|---|---|
| `G9_PNXT_A` | 2 | The first card starts on the next drafts while the second still checks the last ones. `0`: off | @urani-dev, [#86](https://github.com/G0ldd1/ruby-gfx906/discussions/86) |
| `G9_PNXT_A_GAP`, `G9_PNXT_C_GAP` | 2.0 | How sure the draft head has to be to start early, and to add another draft | |
| `G9_PNXT_A_HIT` | 0.25 | No early start while fewer than this share of them turn out right. `0`: always | |

## Added in 2.2.3, off by default

Set one at a time and compare your own replies and speeds before you keep it.

| Variable | Default | What it does | Why it's off | From |
|---|---|---|---|---|
| `G9_PLE_IO` | off | Qwen4: `direct` reads the n-gram table from the SSD past the page cache, so it doesn't fill the system RAM. Not used together with `G9_PLE_LOCK=1` | It saves RAM, not time. Use it when RAM is short | @glock2how, [#94](https://github.com/G0ldd1/ruby-gfx906/pull/94) |
| `G9_PLE_CACHE_MB` | 512 | With it: RAM for rows that were read before, in MiB | | |
| `G9_PLE_THREADS`, `G9_PLE_URING` | 8, 1 | With it: reading threads (1 to 16), and io_uring (`0`: plain reads) | | |
| `G9_Q4_GRAPH`, `G9_MTP_GRAPH` | off | `1`: records the launches of a Qwen4 decode step, or of the MTP head, once and replays them as a HIP graph. The text was the same in 8 of 8 test runs, with short and long prompts and MTP on | New. The speed gain isn't confirmed yet | #94 |
| `G9_SUFFIX` | off | Qwen4: `1` finds repeated text for prompt lookup with an index. `G9_SUFFIX_MIN` (4) is the shortest match, and `G9_SUFFIX_SKIP_MTP=1` leaves the MTP head out on a long one | New. No gain measured yet | #94 |
| `G9_IQ4_FUSE` | off | Qwen4 UD-IQ4_XS, one card, one chat: `1` runs the expert steps in one combined kernel. The output is bit-identical to the normal path | New. The speed isn't measured yet | #94 |
| `G9_MMQ_K32`, `G9_GDN_PRE3_BF`, `G9_QSA_SC_C`, `G9_TOPK_FAST`, `G9_QSA_TQ4_FAST` | off | Other Qwen4 kernels: Q3_K and Q2_K experts, the recurrent layers, block scores, top-k, and block reads on a `tq4` cache | New. The speed isn't measured yet | #94 |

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
