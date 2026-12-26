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
about the current one.

The Muse Glimmer rows at `b89fff6` were measured on one MI50 (GPU-2): `INT4-Q4_K` 38.7 bare on `f16` KV and 38.9–39.2 on `q8_0` KV, 53.1 prose
and 66.6 code with adaptive DFlash-2, 314.9 at pp512 and 283.8 at pp8192; `UD-IQ2_XXS` 38.7 bare, 39.6 prose and 44.1 code, 354.5 at pp512 and
319.2 at pp8192. Their `power_w` is blank because power was not sampled inside those runs. The Cascade-3 and NemoChonk rows were added by
`67def43` and are keyed to `f95844f`, where power was sampled: Cascade-3 `IQ4_NL` 150.1 decode and 600.5 at pp2048, NemoChonk `UD-IQ2_XXS`
73.2 bare and 93.1 with MTP.

## Method

- Idle GPU, 120 s cool-down, one warm-up run, then two measured runs (see [CONTRIBUTING.md](../CONTRIBUTING.md)).
- Long prefill on the MI50 is power-bound, so 8K prefill is reported from the second, warmed-up run.
- MTP numbers depend on the text, because a draft is accepted more often on some prompts than others. Each result names its prompt.
