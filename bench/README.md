# Benchmarks

| Results | What they cover |
|---|---|
| [This branch](results.csv) | Muse Glimmer on the unified engine, and Nemotron-Labs-Cascade-3 and NemoChonk, on one MI50 |
| [Ruby 2.2.2](2.2.2.md) | Qwen4-35B-A3B on six tasks, against 2.2.1 |
| [Ruby 2.2.0](2.2.0.md) | One and two cards, against 2.1.3 |
| [Ruby against llama.cpp](../README.md#speed-on-the-mi50) | The current comparison, on one MI50 |

Logs for one model at a time: [Qwen4-35B-A3B](../models/qwen4-35b-a3b/bench-mi50.txt), [Qwen3.8-27B](../models/qwen3.8-27b/bench-mi50.txt) and
[Inkling 2 Mini](../models/inkling-2-mini/bench-mi50.txt).

[`results.csv`](results.csv) holds every recorded run from 30 November 2026 through `b89fff6`, with its date, commit, context, mean KLD and
power: Qwen4, Qwen3.8, Qwen3.5, Inkling, Muse Glimmer, Nemotron-Labs-Cascade-3 and NemoChonk. Each row is keyed to the commit it was measured
on, so read that column before comparing a row with a number on this page or on a model's page — a row from an older commit is not evidence
about the current one. It also holds the two baselines for the current Muse Glimmer work, both measured on the same card in the same sessions as
the `b89fff6` rows: upstream `Glimmer` at `f1cfe90`, and same-day `llama.cpp` `llama-bench` at `a08d6ab` in the `llama_tok_s` column. The
`f1cfe90` rows measure that build's own engine. `f1cfe90` shipped `g9-kld` without a `Glimmer` dispatch, so scoring a Glimmer model there needed
one switch added to `tools/g9-kld.cpp` in a throwaway worktree with only that target rebuilt; `src/` is byte-identical to the commit, verified by
hashing all 1338 tracked files against it. Three of four configurations then came out bit-identical to `b89fff6`, which is what shows the shim
dispatches Glimmer rather than falling through to another engine.

The Muse Glimmer rows at `b89fff6` were measured on one MI50 (GPU-2): `INT4-Q4_K` 38.7 bare on `f16` KV and 38.9–39.2 on `q8_0` KV, 53.1 prose
and 66.6 code with adaptive DFlash-2, 314.9 at pp512 and 283.8 at pp8192; `UD-IQ2_XXS` 38.7 bare, 39.6 prose and 44.1 code, 354.5 at pp512 and
319.2 at pp8192. Their `power_w` is blank because power was not sampled inside those runs. A later session re-measured the same commit under the
idle protocol below, with power sampled, and reported each of its two runs rather than a mean: 39.400 bare on `f16` KV and 39.000 on `q8_0`,
317.625 at pp512 and 284.725 at pp8192 on `INT4-Q4_K`; 39.150 and 39.050, 354.425 and 317.825 on `UD-IQ2_XXS`. Bare decode and prefill agree with
the rows above to 0.02–1.8 %, so on those the second session is a replication rather than a change. The DFlash-2 legs do not agree, because the
published rows left the sampling state unstated while the later ones fix it at `--temp 0`, and on the same `f16` KV at adaptive depth prose reads
55.8 against the published 53.1 on `INT4-Q4_K` but 35.7 against 39.6 on `UD-IQ2_XXS` — 9.8 % below, and against that quant's own 39.15 bare the
drafter is an 8.8 % loss where the published row reads a gain. That is the one figure the README does not carry over. The same later session added
the KLD and depth-policy rows and the `f1cfe90` pair. Read the
depth policy and the sampling state in a row's notes before comparing two DFlash-2 rows: `decode_dflash2` rows are adaptive depth, which is what
ships, and `decode_dflash2_fixed15` rows force `--dflash-n-max 15` to line up with what `f1cfe90` shipped.

The Cascade-3 and NemoChonk rows were added by
`67def43` and are keyed to `f95844f`, where power was sampled: Cascade-3 `IQ4_NL` 150.1 decode and 600.5 at pp2048, NemoChonk `UD-IQ2_XXS`
73.2 bare and 93.1 with MTP. Neither has a llama.cpp baseline.

## Method

- Idle GPU, 120 s cool-down, one warm-up run, then two measured runs (see [CONTRIBUTING.md](../CONTRIBUTING.md)).
- Long prefill on the MI50 is power-bound, so 8K prefill is reported from the second, warmed-up run.
- MTP numbers depend on the text, because a draft is accepted more often on some prompts than others. Each result names its prompt.
- Repeatability, measured on this work: 0.8 % within a session, 1.8 % between sessions, 0.02 % for prefill inside one session. Treat a delta
  under about 2 % as unresolved, and never compare a number across sessions when a paired measurement exists in one.
- Every speed row states its depth policy and its sampling state, because the two are not interchangeable. At `--temp 0` a DFlash-2 leg repeats
  to 0.0 % and its acceptance accounting is fixed; without it the same leg generated 38 passes of text on one run and 53 on the next, so the two
  runs were different texts and their mean is not a measurement. Rows that differ only by sampling state carry different metric names.
- `power_w` on the Muse Glimmer rows is a mean over busy 1 Hz samples, with the sample count in the row's notes. The card regulates its
  sustained average to the 178 W cap, so a window can average above it. Row 462's 127.4 W is a different definition and belongs in no column
  beside these.
- A mean KLD is not noisy: repeat runs print the same value to six decimals. The `±` figure `g9-kld` prints is the spread across the 1020 scored
  positions, not an error bar on the mean, so never judge a KLD delta against it.
- Quote ms a draft beside drafts a pass. The figure is stable to 1.9 % at fixed depth and moves 17 % on adaptive depth, because adaptive depth
  changes what a draft costs.
