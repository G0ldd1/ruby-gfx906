# Models

[Muse Glimmer 1.5 30B](../docs/muse-glimmer.md) supports text, tools and still images. One engine runs it now, on the upstream `Glimmer` path:
it takes a quantized KV cache (`--kv f16|f16-q8_0|q8_0`, or `G9_KV`), decodes through HIP graphs with the speculative verify in `forward_n`, and
drafts with a compact DFlash-2 drafter whose depth adapts between 3 and 15. Its setup guide covers the projector, the drafter and the two-card
tensor split.

## Experimental ports

- **[Flint 40B](flint/README.md)** runs one chat on one card. Thanks to @aberthondeleo for the forward pass and server in [#45](https://github.com/G0ldd1/ruby-gfx906/pull/45). The experimental port missed the accuracy targets and can repeat tool calls.
- **[Clef-2](clef-2/README.md)** scores a list of choices through `/v1/systemone` on one card. Thanks to @tolylee for the [prototype and reference adapter](https://github.com/G0ldd1/ruby-gfx906/discussions/46). This is a decision service, separate from chat.
- **Nemotron-Labs-Cascade-3-30B-A3B** runs one text chat on one card: `g9-server` refuses more than one slot, a quantized KV cache, MTP, a
  projector or a drafter. `IQ4_NL` holds 18.3 GB of a 32 GB card.
- **NemoChonk-Nano-95B-A7B** runs one text chat on one card: `g9-server` refuses more than one slot, anything but `--kv f16`, a second card or
  a split, a projector or checkpoint options, and `--mtp-file` at any depth but 1. `UD-IQ2_XXS` holds 26.7 GB of a 32 GB card.

Both are built into `g9-server` but neither is in [`manifest.json`](manifest.json), so `ruby pull` does not fetch them: put the file in your
model folder and pass its path.

Of the models on this page, `muse-glimmer`, `nemotron-cascade3` and `nemochonk` have no folder here. Their notes are in
[`docs/muse-glimmer.md`](../docs/muse-glimmer.md), [the changelog](../CHANGELOG.md#unreleased-fork) and their own source folders
([`src/models/muse-glimmer/`](../src/models/muse-glimmer), [`src/models/nemotron-cascade3/`](../src/models/nemotron-cascade3),
[`src/models/nemochonk/`](../src/models/nemochonk)).

## Chat benchmarks

[Ruby 2.2.0 measurements](../bench/2.2.0.md) cover five models, including quality checks for Inkling.
The first four rows below are Ruby 2.2.2 against upstream llama.cpp at 150 W, and the pages they link to have older measurements, with their
dates. The next two are this branch at `b89fff6` on one MI50 against same-day `llama-bench` at `a08d6ab` on the same card. The last two, at
`f95844f`, have no llama.cpp baseline, so only Ruby's own number is shown;
[`bench/results.csv`](../bench/results.csv) holds the runs behind them.

| Model | Decode, Ruby vs llama.cpp | Folder |
|---|--:|---|
| Qwen3.5 9B and 4B (IQ4_XS) | 104 vs 85.8 tok/s (1.2×) and 164 vs 115 tok/s (1.4×) | [qwen3.5](qwen3.5/README.md) |
| Qwen4-35B-A3B (UD-Q4_K_XL; 7 quants on its page) | 139 vs 69.4 tok/s (2.0×); 257 with MTP (3.7×) | [qwen4-35b-a3b](qwen4-35b-a3b) |
| Qwen3.8-27B (UD-IQ3_XXS) | 36.7 vs 18.9 tok/s (1.9×); 58.8 with MTP (3.1×) | [qwen3.8-27b](qwen3.8-27b) |
| Inkling 2 Mini (UD-Q4_K_XL) | 92.4 vs 42.2 tok/s (2.2×) | [inkling-2-mini](inkling-2-mini) |
| Muse Glimmer 1.5 30B (INT4-Q4_K) | 39.4 vs 29.6 tok/s (1.3×); 55.8 prose and 67.5 code with DFlash-2 | [source](../src/models/muse-glimmer) |
| Muse Glimmer 1.5 30B (UD-IQ2_XXS) | 39.2 vs 19.5 tok/s (2.0×); 44.1 code with DFlash-2 (prose 35.7, slower than bare) | [source](../src/models/muse-glimmer) |
| Nemotron-Labs-Cascade-3-30B-A3B (IQ4_NL) | 150.1 tok/s; 600.5 at pp2048 | [source](../src/models/nemotron-cascade3) |
| NemoChonk-Nano-95B-A7B (UD-IQ2_XXS) | 73.2 tok/s; 93.1 with MTP | [source](../src/models/nemochonk) |

[`kld.sh`](kld.sh) is the quality gate for any file; each folder's `bench.sh` runs its speed comparison. The
benchmark results are in [bench/](../bench/README.md). Model files are not in this repository: each folder links to where
its file is published.

## Quality

Mean KL divergence of Ruby's next-token distribution against llama.cpp's on the same file, with how often both pick
the same top token. 0 is identical. The gate is a KLD of at most 0.01 and the same top token at least 95 % of the
time; every file below passes. Qwen4-35B-A3B's own quantisation noise is
larger (llama.cpp differs from itself by 0.018), so its gate is relative to that noise; see [its page](qwen4-35b-a3b). The two Nemotron
families are qualified by [`tests/models_qualify.py`](../tests/models_qualify.py) against their own bounds instead of 0.01:
Nemotron-Labs-Cascade-3 at 0.02 and NemoChonk at 0.05.
Decode feeds one token at a time, prefill a whole prompt at once.

| Model | File | Decode KLD (same top) | Prefill KLD (same top) | 128K decode KLD (same top) | 128K prefill KLD (same top) |
|---|---|--:|--:|--:|--:|
| Qwen4-35B-A3B | [unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 0.01641 (96.1 %) | 0.01757 (96.0 %) | | |
| Qwen3.8-27B | [unsloth UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | 0.00052 (98.0 %) | 0.00049 (98.4 %) | 0.00311 (98.9 %) | 0.00315 (98.6 %) |
| Qwen3.8-27B | [GSQ-RCO IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | 0.00033 (98.8 %) | 0.00034 (99.1 %) | | |
| Qwen3.8-27B | [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | 0.00045 (98.0 %) | 0.00045 (98.3 %) | | |
| Qwen3.8-27B | Huihui abliterated UD-DW-Q4_K_M | 0.00045 (99.2 %) | 0.00047 (98.7 %) | | |
| Inkling 2 Mini | [unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 0.00589 (97.2 %) | 0.00541 (97.1 %) | 0.00278 (99.1 %) | 0.00284 (99.2 %) |
| Inkling 2 Mini | [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) | 0.00532 (96.4 %) | 0.00479 (96.8 %) | | |
| Muse Glimmer 1.5 30B | INT4-Q4_K | 0.001539 (98.4 %) | 0.001616 (98.1 %) | | |
| Muse Glimmer 1.5 30B | UD-IQ2_XXS | 0.002688 (97.7 %) | 0.002619 (97.7 %) | | |
| NemoChonk-Nano-95B-A7B | UD-IQ2_XXS | 0.003119 (98.1 %) | | | |

Short context is 4 × 512 tokens; 128K is one 131,072-token window, scored at its end. Both Muse Glimmer rows are the blessed gate rows in
[`tests/gate.conf`](../tests/gate.conf), which sets their bounds at 0.001816 and 0.003022; NemoChonk's is the same four-chunk fixture and passes
its family's 0.05 bound. Both Muse rows were measured at `b89fff6` on the same frozen base as before, and the `UD-IQ2_XXS` decode figure is
7.6 % above what upstream `Glimmer` measured on that base (0.002498). The cause is measured, not assumed: rerunning the same leg with
`G9_GL_IQ2_ROW=0 G9_GL_IQ3_LM_V4=0` returns 0.002498 and loads 11.39 GB instead of 11.25 GB, so the whole difference is the two weight-layout
switches that read IQ2 and IQ3 matrices over several columns at a time. That trade buys 140 MB of VRAM and 4.7 % to 6.3 % on quantized
multi-column verify, and leaves the same file's prefill KLD unchanged at 0.002619. Nemotron-Labs-Cascade-3 is not in the table because its
checks are not comparable: they ran on `g9-cascade3-test` over one
545-token prompt with 8 top-1 positions scored, and read 0.005419 against a llama.cpp CPU reference at `5db20ea` and 0.012367 at `f95844f`.
Both sit inside its 0.02 bound, but on a far smaller sample than any row above.

Fine-tunes that pass the same checks: [docs/fine-tunes.md](../docs/fine-tunes.md).
