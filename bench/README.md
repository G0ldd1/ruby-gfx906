# Benchmarks

| Results | What they cover |
|---|---|
| [Ruby 2.2.2](2.2.2.md) | Qwen4-35B-A3B on six tasks, against 2.2.1 |
| [Ruby 2.2.0](2.2.0.md) | One and two cards, against 2.1.3 |
| [Ruby against llama.cpp](../README.md#speed-on-the-mi50) | The current comparison, on one MI50 |

Logs for one model at a time: [Qwen4-35B-A3B](../models/qwen4-35b-a3b/bench-mi50.txt), [Qwen3.8-27B](../models/qwen3.8-27b/bench-mi50.txt) and
[Inkling 2 Mini](../models/inkling-2-mini/bench-mi50.txt). [`results.csv`](results.csv) has the recorded runs up to Ruby 2.1.3, with their dates, commits and power caps.

## Method

- Idle GPU, 120 s cool-down, one warm-up run, then two measured runs (see [CONTRIBUTING.md](../CONTRIBUTING.md)).
- Long prefill on the MI50 is power-bound, so 8K prefill is reported from the second, warmed-up run.
- MTP numbers depend on the text, because a draft is accepted more often on some prompts than others. Each result names its prompt.
